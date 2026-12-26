import base64
import collections
import concurrent.futures
import hashlib
import hmac
import io
import json
import os
import queue
import re
import secrets
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import modal

APP_NAME = "paracelsus-studio"
APP_VERSION = "1.2.0"
APP_BUILD_DATE = "2026-12-26"
E4B_MODEL_ID = "google/medgemma-2-E4B-it"
MOE_MODEL_ID = "google/medgemma-2-26B-A4B-it"

E4B_GGUF_REPO = "unsloth/medgemma-2-E4B-it-GGUF"
E4B_GGUF_FILE = "medgemma-2-E4B-it-UD-Q4_K_XL.gguf"
MOE_GGUF_REPO = "unsloth/medgemma-2-26B-A4B-it-GGUF"
MOE_GGUF_FILE = "medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf"
MMPROJ_FILE = "mmproj-F16.gguf"
LLAMA_CPP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-ubuntu-x64.tar.gz"
)

# Keep containers warm longer to avoid repeated cold starts between messages
SCALEDOWN_WINDOW_S = 600

# Enable GPU worker classes (L4 / A100-80GB) by default; set ENABLE_GPU=0 to force CPU-only deploy
ENABLE_GPU = os.environ.get("ENABLE_GPU", "1").strip().lower() not in ("0", "false", "no", "off")

app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name("medgemma2-hf-cache", create_if_missing=True)
HF_CACHE_DIR = "/root/.cache/huggingface"
vllm_cache_vol = modal.Volume.from_name("medgemma2-vllm-cache", create_if_missing=True)
VLLM_CACHE_DIR = "/root/.cache/vllm"
static_vol = modal.Volume.from_name("paracelsus-static-live", create_if_missing=True)
STATIC_LIVE_DIR = "/data/static_live"
warmup_dict = modal.Dict.from_name("medgemma2-warmup-status", create_if_missing=True)
version_dict = modal.Dict.from_name("paracelsus-version-state", create_if_missing=True)


def _is_stale_cpu_entry(model_key: str, data: dict[str, Any] | None) -> bool:
    """Return True if a GPU model key has a stale CPU entry left from a previous ENABLE_GPU=0 run."""
    if not ENABLE_GPU or model_key not in ("e4b", "26b") or not isinstance(data, dict):
        return False
    gpu_label = str(data.get("gpu") or "")
    return bool(
        re.search(r"\bcpu\b", gpu_label, re.I) and not re.search(r"\bgpu\b", gpu_label, re.I)
    )


def _default_compute_label(model_key: str) -> str:
    """Return expected compute hardware label for a model key."""
    key = str(model_key or "").lower()
    if key == "e4b" and ENABLE_GPU:
        return "GPU L4"
    if key == "26b" and ENABLE_GPU:
        return "GPU A100-80GB"
    if key in ("26b-cpu", "26b"):
        return "CPU / RAM (16 vCPU)"
    return "CPU / RAM (8 vCPU)"


def _warmup_step_for_progress(progress: float) -> tuple[int, int]:
    """Map warmup progress percentage to a 4-step lifecycle indicator."""
    if progress < 10:
        return 1, 4
    if progress < 45:
        return 2, 4
    if progress < 80:
        return 3, 4
    return 4, 4


def _build_warmup_payload(
    model_key: str,
    state: str,
    progress: float,
    stage: str,
    detail: str,
    prev: Any,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Build normalized warmup payload with preserved started_at, step info, and monotonic progress."""
    now = time.time()
    pct = max(0, min(100, round(float(progress))))
    prev_dict = prev if isinstance(prev, dict) and not _is_stale_cpu_entry(model_key, prev) else {}
    prev_state = prev_dict.get("state")
    prev_updated = float(prev_dict.get("updated_at") or 0)
    prev_fresh_warming = prev_state == "warming" and (now - prev_updated) < 480

    # Preserve started_at across steps of the same warming run; initialize on entering warming
    if state == "warming":
        if prev_fresh_warming:
            started_at = float(prev_dict.get("started_at") or prev_updated or now)
        else:
            started_at = float(extra.get("started_at") or now)
    elif state in ("ready", "error"):
        started_at = float(
            extra.get("started_at") or prev_dict.get("started_at") or prev_updated or now
        )
    else:
        started_at = None

    # Never roll progress backwards during an active warming run (e.g. delayed 6% over 12%/52%/90%)
    if state == "warming" and prev_fresh_warming:
        prev_pct = int(prev_dict.get("progress") or 0)
        if pct < prev_pct:
            merged = dict(prev_dict)
            merged["model"] = model_key
            merged["state"] = "warming"
            merged["started_at"] = started_at
            merged["updated_at"] = max(prev_updated, now)
            if extra.get("call_id") and not merged.get("call_id"):
                merged["call_id"] = extra["call_id"]
            if not merged.get("gpu"):
                merged["gpu"] = extra.get("gpu") or _default_compute_label(model_key)
            step, total_steps = _warmup_step_for_progress(merged.get("progress", prev_pct))
            merged["step"] = step
            merged["total_steps"] = total_steps
            return merged

    step, total_steps = _warmup_step_for_progress(pct)
    payload: dict[str, Any] = {
        "model": model_key,
        "state": state,
        "progress": pct,
        "stage": stage,
        "detail": detail,
        "updated_at": now,
        "gpu": extra.get("gpu") or prev_dict.get("gpu") or _default_compute_label(model_key),
    }
    if started_at is not None:
        payload["started_at"] = started_at
    if state in ("warming", "ready"):
        payload["step"] = step
        payload["total_steps"] = total_steps

    if (
        state == "warming"
        and "call_id" not in extra
        and prev_fresh_warming
        and prev_dict.get("call_id")
    ):
        payload["call_id"] = prev_dict["call_id"]

    payload.update(extra)
    if state == "warming" and started_at is not None:
        payload["started_at"] = started_at
    return payload


def _set_warmup_status(
    model_key: str,
    state: str,
    progress: float,
    stage: str,
    detail: str = "",
    **extra: Any,
) -> None:
    """Safely publish container warmup progress into shared modal.Dict."""
    try:
        prev = warmup_dict.get(model_key) or {}
        payload = _build_warmup_payload(model_key, state, progress, stage, detail, prev, extra)
        warmup_dict[model_key] = payload
    except Exception as exc:
        print(f"[warmup_dict] update warning: {exc}", flush=True)


async def _aset_warmup_status(
    model_key: str,
    state: str,
    progress: float,
    stage: str,
    detail: str = "",
    **extra: Any,
) -> dict[str, Any]:
    """Async variant of _set_warmup_status for FastAPI routes to avoid Modal AsyncUsageWarning."""
    try:
        prev = await warmup_dict.get.aio(model_key) or {}
        payload = _build_warmup_payload(model_key, state, progress, stage, detail, prev, extra)
        await warmup_dict.put.aio(model_key, payload)
        return payload
    except Exception as exc:
        print(f"[warmup_dict] async update warning: {exc}", flush=True)
        return _build_warmup_payload(model_key, state, progress, stage, detail, {}, extra)


def _make_tqdm_progress_cls(
    model_key: str,
    stage_prefix: str,
    p_start: float,
    p_end: float,
):
    """Build a tqdm-compatible class that reports real download bytes to warmup_dict."""

    class _WarmupTqdm:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.total = kwargs.get("total") or 0
            self.n = kwargs.get("initial") or 0
            self.disable = bool(kwargs.get("disable", False))
            self.desc = kwargs.get("desc") or ""
            self.postfix = ""
            self.last_print_t = time.monotonic()
            self._last_report = 0.0
            if self.total:
                self._emit(force=True)

        def update(self, n: int = 1) -> None:
            self.n += n
            self._emit()

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            if desc is not None:
                self.desc = desc

        def set_description_str(self, desc: str | None = None, refresh: bool = True) -> None:
            if desc is not None:
                self.desc = desc

        def set_postfix(self, *args: Any, **kwargs: Any) -> None:
            pass

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            self.postfix = s or ""

        def refresh(self, nolock: bool = False, lock_args: Any = None) -> None:
            self._emit()

        def reset(self, total: int | float | None = None) -> None:
            self.n = 0
            if total is not None:
                self.total = total

        def clear(self, nolock: bool = False) -> None:
            pass

        def display(self, msg: str | None = None, pos: int | None = None) -> bool:
            return True

        @staticmethod
        def write(s: str, *args: Any, **kwargs: Any) -> None:
            pass

        def close(self) -> None:
            self._emit(force=True)

        def __enter__(self) -> "_WarmupTqdm":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

        def _emit(self, force: bool = False) -> None:
            now = time.monotonic()
            if not force and (now - self._last_report) < 0.8:
                return
            self._last_report = now
            if self.total and self.total > 0:
                ratio = min(1.0, max(0.0, self.n / self.total))
                pct = p_start + (p_end - p_start) * ratio
                mb_done = self.n / (1024 * 1024)
                mb_total = self.total / (1024 * 1024)
                detail = f"{mb_done:.0f} / {mb_total:.0f} МБ ({ratio * 100:.0f}%)"
                _set_warmup_status(model_key, "warming", pct, stage_prefix, detail)
            else:
                _set_warmup_status(model_key, "warming", p_start, stage_prefix, "")

    return _WarmupTqdm


hf_secrets = [
    modal.Secret.from_name("hf-token"),
    modal.Secret.from_name("huggingface"),
]
auth_secret = modal.Secret.from_name("medgemma-auth")

# Fast-transfer & persistent compiler caches enabled on vLLM image
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "curl")
    .uv_pip_install(
        "vllm[audio]>=0.19.1",
        "transformers>=5.10.1",
        "huggingface_hub[hf_transfer]",
        "hf_xet",
        "httpx",
        "pillow",
        "soundfile",
        "librosa",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            "VLLM_CACHE_ROOT": VLLM_CACHE_DIR,
            "TORCHINDUCTOR_CACHE_DIR": f"{VLLM_CACHE_DIR}/inductor",
            "TRITON_CACHE_DIR": f"{VLLM_CACHE_DIR}/triton",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "ENABLE_GPU": "1" if ENABLE_GPU else "0",
        }
    )
)

def _resolve_local_static_dir() -> Path:
    root = Path(__file__).parent
    for candidate in (root / "dist", root / "static"):
        if candidate.exists() and (candidate / "index.html").exists():
            return candidate
    fallback = root / "static"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "pydicom",
        "numpy",
        "pillow",
    )
    .env({"ENABLE_GPU": "1" if ENABLE_GPU else "0"})
    .add_local_dir(_resolve_local_static_dir(), remote_path="/app/static", copy=True)
)

# Image for 1-click self-updating Upgrade (pulls repo, builds Vite dist into static_vol, optional modal deploy)
upgrade_builder_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "git")
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
        "apt-get install -y nodejs",
        "node -v && npm -v",
    )
    .uv_pip_install("modal")
    .env({"ENABLE_GPU": "1" if ENABLE_GPU else "0"})
)

# Enable hf_transfer on CPU image for faster initial GGUF downloads
cpu_llama_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "libgomp1", "tar")
    .run_commands(
        "mkdir -p /opt/llama",
        f"curl -L --fail --retry 3 '{LLAMA_CPP_URL}' -o /tmp/llama.tar.gz",
        "tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1",
        "rm /tmp/llama.tar.gz",
        "ls -la /opt/llama/llama-server",
    )
    .uv_pip_install("huggingface_hub[hf_transfer]", "httpx")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
)

# Lightweight CPU-only Whisper STT image for universal voice dictation across all browsers
whisper_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("faster-whisper>=1.1.0", "huggingface_hub[hf_transfer]")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
)


def normalize_hf_env() -> None:
    """Normalize Hugging Face token environment variables and enable fast transfer."""
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HOME"] = HF_CACHE_DIR
    os.environ["VLLM_CACHE_ROOT"] = VLLM_CACHE_DIR
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{VLLM_CACHE_DIR}/inductor"
    os.environ["TRITON_CACHE_DIR"] = f"{VLLM_CACHE_DIR}/triton"


def _ensure_local_hf_snapshot(model_id: str, model_key: str) -> tuple[str, bool]:
    """
    Ensure a model snapshot is materialized on hf_cache_vol in a stable local path.
    Returns (local_dir, was_already_cached).
    When already cached, skips all Hugging Face Hub network round-trips.
    """
    from huggingface_hub import snapshot_download

    local_dir = Path(HF_CACHE_DIR) / "local_snapshots" / model_id.replace("/", "__")
    marker = local_dir / ".paracelsus_complete"

    if marker.exists() and (local_dir / "config.json").exists():
        print(f"[Cache] Using cached local snapshot: {local_dir}", flush=True)
        return str(local_dir), True

    local_dir.mkdir(parents=True, exist_ok=True)
    _set_warmup_status(model_key, "warming", 12, "Загрузка весов в кэш...", "Ускоренная передача")
    print(f"[Cache] Downloading {model_id} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        max_workers=16,
    )
    marker.write_text(str(time.time()), encoding="utf-8")
    try:
        hf_cache_vol.commit()
    except Exception as exc:
        print(f"[Volume] hf commit warning: {exc}", flush=True)
    return str(local_dir), False


class _VllmRunnerMixin:
    """Shared lifecycle and streaming logic for fast-boot vLLM Paracelsus workers."""

    model_key: str
    model_id: str
    gpu_name: str
    supports_audio: bool
    max_model_len: int
    limit_mm: str
    startup_timeout_s: int

    def _start_vllm(self) -> None:
        import httpx

        normalize_hf_env()
        self._log_tail: collections.deque[str] = collections.deque(maxlen=120)
        _set_warmup_status(
            self.model_key, "warming", 10, "Запуск ассистента...", "Проверка локального кэша"
        )

        # Materialize / reuse local snapshot to eliminate HF Hub API overhead on cold boot
        local_model_dir, was_cached = _ensure_local_hf_snapshot(self.model_id, self.model_key)
        start_pct = 45.0 if was_cached else 52.0
        _set_warmup_status(
            self.model_key,
            "warming",
            start_pct,
            "Загрузка весов в GPU...",
            "Из локального кэша" if was_cached else "Инициализация",
        )

        # --enforce-eager skips 60-140s torch.compile + CUDA graph capture on serverless cold boots
        cmd = [
            "vllm",
            "serve",
            local_model_dir,
            "--served-model-name",
            self.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--load-format",
            "safetensors",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            "0.90",
            "--reasoning-parser",
            "gemma4",
            "--limit-mm-per-prompt",
            self.limit_mm,
            "--enforce-eager",
            "--disable-log-requests",
        ]

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        print(f"[{self.gpu_name}] Launching fast-boot vLLM: {' '.join(cmd)}", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        progress_state: dict[str, Any] = {
            "pct": float(start_pct),
            "last_emit": time.monotonic(),
            "stage": "Загрузка весов в GPU...",
            "detail": "Из локального кэша" if was_cached else "Веса готовы",
        }
        startup_done = threading.Event()
        re_shard = re.compile(r"Loading\s+safetensors\s+checkpoint\s+shards:\s*(\d+)%", re.I)

        def _read_gpu_vram_mb() -> tuple[float, float] | None:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=1.5,
                    stderr=subprocess.DEVNULL,
                ).strip()
                first_line = out.splitlines()[0] if out else ""
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    return float(parts[0]), float(parts[1])
            except Exception:
                return None
            return None

        def _parse_vllm_line(line: str) -> None:
            if startup_done.is_set():
                return
            low = line.lower()
            now = time.monotonic()
            new_pct = progress_state["pct"]
            stage = None
            detail = ""

            m_shard = re_shard.search(line)
            if m_shard:
                frac = int(m_shard.group(1)) / 100.0
                new_pct = max(new_pct, 54.0 + 28.0 * frac)
                stage = "Загрузка весов в GPU..."
                detail = f"Шарды модели: {m_shard.group(1)}%"
            elif "vllm api server" in low or "starting vllm" in low:
                new_pct = max(new_pct, 47.0)
                stage = "Запуск движка GPU..."
                detail = "Инициализация сервера"
            elif "resolved architecture" in low or "initializing a v1" in low or "initializing an llm" in low:
                new_pct = max(new_pct, 49.0)
                stage = "Инициализация архитектуры..."
                detail = "Подготовка мультимодального графа"
            elif "starting worker" in low or "cuda" in low or "multiprocess" in low:
                new_pct = max(new_pct, 51.0)
                stage = "Подготовка GPU-воркера..."
                detail = "Инициализация CUDA"
            elif "loading weights" in low or "starting to load model" in low:
                new_pct = max(new_pct, 54.0)
                stage = "Загрузка весов в GPU..."
                detail = "Чтение тензоров в VRAM"
            elif "model loading took" in low:
                new_pct = max(new_pct, 84.0)
                stage = "Веса загружены в VRAM"
                detail = "Настройка памяти"
            elif "memory profiling" in low or "profiling" in low:
                new_pct = max(new_pct, 87.0)
                stage = "Профилирование памяти GPU..."
                detail = "Расчёт буферов"
            elif "init engine" in low or "kv cache" in low:
                new_pct = max(new_pct, 91.0)
                stage = "Выделение KV-кэша..."
                detail = "Подготовка контекста"
            elif "application startup complete" in low or "uvicorn running" in low:
                new_pct = max(new_pct, 97.0)
                stage = "Финальная проверка..."
                detail = "Почти готово"

            if stage and not startup_done.is_set() and (
                new_pct > progress_state["pct"] or (now - progress_state["last_emit"]) > 1.0
            ):
                progress_state["pct"] = new_pct
                progress_state["last_emit"] = now
                progress_state["stage"] = stage
                progress_state["detail"] = detail
                _set_warmup_status(self.model_key, "warming", new_pct, stage, detail)

        def _pump_logs() -> None:
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                line_stripped = line.rstrip("\n")
                self._log_tail.append(line_stripped)
                print(f"[vLLM] {line_stripped}", flush=True)
                if not startup_done.is_set():
                    _parse_vllm_line(line_stripped)

        self._log_thread = threading.Thread(target=_pump_logs, daemon=True)
        self._log_thread.start()

        boot_started = time.monotonic()
        last_vram_poll = boot_started
        deadline = boot_started + self.startup_timeout_s
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    startup_done.set()
                    tail = "\n".join(self._log_tail)
                    _set_warmup_status(
                        self.model_key,
                        "error",
                        progress_state["pct"],
                        "Ошибка запуска ассистента",
                        f"Код выхода {self._proc.returncode}",
                    )
                    raise RuntimeError(
                        f"vLLM exited early with code {self._proc.returncode}.\n{tail}"
                    )
                try:
                    r = client.get("http://127.0.0.1:8000/health")
                    if r.status_code == 200:
                        startup_done.set()
                        print(f"[{self.gpu_name}] vLLM is ready.", flush=True)
                        _set_warmup_status(
                            self.model_key,
                            "ready",
                            100,
                            "Ассистент готов",
                            "",
                            gpu=self.gpu_name,
                        )
                        return
                except Exception:
                    pass

                now_mono = time.monotonic()
                if (now_mono - last_vram_poll) >= 2.2 and not startup_done.is_set():
                    last_vram_poll = now_mono
                    vram = _read_gpu_vram_mb()
                    elapsed_boot = int(now_mono - boot_started)
                    cur_pct = float(progress_state["pct"])
                    stage_now = str(progress_state["stage"])
                    detail_now = str(progress_state["detail"])

                    if vram and vram[1] > 0:
                        used_mb, total_mb = vram
                        used_gb = used_mb / 1024.0
                        total_gb = total_mb / 1024.0
                        if used_mb >= 400:
                            # Map VRAM fill ratio (up to ~88% target util) smoothly onto 52%..93%
                            fill_ratio = min(1.0, used_mb / max(1.0, total_mb * 0.85))
                            vram_pct = 52.0 + 38.0 * fill_ratio
                            if vram_pct > cur_pct and cur_pct < 95.0:
                                cur_pct = min(94.0, vram_pct)
                            if cur_pct < 84.0:
                                stage_now = "Загрузка весов в GPU..."
                            elif cur_pct < 95.0:
                                stage_now = "Подготовка памяти GPU..."
                            detail_now = f"VRAM {used_gb:.1f} / {total_gb:.0f} ГБ"
                        else:
                            # Pre-VRAM Python / CUDA engine init
                            if cur_pct < 52.0:
                                cur_pct = min(52.0, max(cur_pct, 45.0 + min(6.0, elapsed_boot * 0.25)))
                            stage_now = "Инициализация движка GPU..."
                            detail_now = f"Запуск CUDA · {elapsed_boot} с"
                    else:
                        if cur_pct < 52.0:
                            cur_pct = min(52.0, max(cur_pct, 45.0 + min(6.0, elapsed_boot * 0.2)))
                        detail_now = f"Идёт инициализация · {elapsed_boot} с"

                    progress_state["pct"] = cur_pct
                    progress_state["last_emit"] = now_mono
                    progress_state["stage"] = stage_now
                    progress_state["detail"] = detail_now
                    _set_warmup_status(self.model_key, "warming", cur_pct, stage_now, detail_now)

                time.sleep(0.35)

        startup_done.set()
        tail = "\n".join(self._log_tail)
        self._stop_vllm()
        _set_warmup_status(
            self.model_key,
            "error",
            progress_state["pct"],
            "Превышено время ожидания",
            f"Более {self.startup_timeout_s}с",
        )
        raise TimeoutError(
            f"vLLM failed to become ready within {self.startup_timeout_s}s.\n{tail}"
        )

    def _ensure_restored_ready(self) -> None:
        """Verify vLLM server after GPU memory snapshot restore; fall back to cold boot if needed."""
        import httpx

        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            deadline = time.monotonic() + 15.0
            with httpx.Client(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    try:
                        r = client.get("http://127.0.0.1:8000/health")
                        if r.status_code == 200:
                            print(f"[{self.gpu_name}] Restored from GPU snapshot and ready.", flush=True)
                            _set_warmup_status(
                                self.model_key,
                                "ready",
                                100,
                                "Ассистент готов",
                                "",
                                gpu=self.gpu_name,
                            )
                            return
                    except Exception:
                        pass
                    time.sleep(0.3)

        print(f"[{self.gpu_name}] Snapshot health check missed; launching fresh vLLM.", flush=True)
        self._stop_vllm()
        self._start_vllm()

    def _stop_vllm(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model": self.model_key,
            "gpu": self.gpu_name,
            "supports_audio": self.supports_audio,
        }

    def _stream_chat(self, payload: dict[str, Any]):
        import httpx

        req_payload = dict(payload)
        req_payload["model"] = self.model_id
        req_payload["stream"] = True

        timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8000/v1/chat/completions",
                    json=req_payload,
                ) as resp:
                    if resp.status_code != 200:
                        err_body = resp.read().decode("utf-8", errors="replace")
                        yield {
                            "type": "error",
                            "message": f"Ошибка ассистента HTTP {resp.status_code}: {err_body[:1000]}",
                        }
                        return

                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        if not raw_line.startswith("data: "):
                            continue
                        data_str = raw_line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if "usage" in chunk and chunk["usage"]:
                            yield {"type": "usage", "usage": chunk["usage"]}

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        if reasoning:
                            yield {"type": "thinking", "delta": reasoning}

                        content = delta.get("content")
                        if content:
                            yield {"type": "content", "delta": content}

            yield {"type": "done"}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}


if ENABLE_GPU:

    @app.cls(
        gpu="L4",
        cpu=8,
        memory=24576,
        image=vllm_image,
        volumes={HF_CACHE_DIR: hf_cache_vol, VLLM_CACHE_DIR: vllm_cache_vol},
        secrets=hf_secrets,
        scaledown_window=900,
        timeout=600,
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )
    @modal.concurrent(max_inputs=8)
    class MedGemmaE4B(_VllmRunnerMixin):
        model_key = "e4b"
        model_id = E4B_MODEL_ID
        gpu_name = "GPU L4"
        supports_audio = True
        max_model_len = 8192
        limit_mm = '{"image": 2, "audio": 2}'
        startup_timeout_s = 540

        @modal.enter(snap=True)
        def enter_snap(self) -> None:
            self._start_vllm()

        @modal.enter(snap=False)
        def enter_restore(self) -> None:
            self._ensure_restored_ready()

        @modal.exit()
        def exit(self) -> None:
            self._stop_vllm()

        @modal.method()
        def health(self) -> dict[str, Any]:
            return self._health()

        @modal.method(is_generator=True)
        def stream_chat(self, payload: dict[str, Any]):
            yield from self._stream_chat(payload)

    @app.cls(
        gpu="A100-80GB",
        cpu=8,
        memory=32768,
        image=vllm_image,
        volumes={HF_CACHE_DIR: hf_cache_vol, VLLM_CACHE_DIR: vllm_cache_vol},
        secrets=hf_secrets,
        scaledown_window=SCALEDOWN_WINDOW_S,
        timeout=900,
    )
    @modal.concurrent(max_inputs=8)
    class MedGemma26B(_VllmRunnerMixin):
        model_key = "26b"
        model_id = MOE_MODEL_ID
        gpu_name = "GPU A100-80GB"
        supports_audio = False
        max_model_len = 32768
        limit_mm = '{"image": 4}'
        startup_timeout_s = 840

        @modal.enter()
        def enter(self) -> None:
            self._start_vllm()

        @modal.exit()
        def exit(self) -> None:
            self._stop_vllm()

        @modal.method()
        def health(self) -> dict[str, Any]:
            return self._health()

        @modal.method(is_generator=True)
        def stream_chat(self, payload: dict[str, Any]):
            yield from self._stream_chat(payload)

else:
    MedGemmaE4B = None
    MedGemma26B = None


class _LlamaCpuMixin:
    """Shared lifecycle and streaming logic for fast-boot CPU/RAM llama.cpp workers."""

    model_key: str
    hf_repo: str
    gguf_file: str
    mmproj_file: str
    model_label: str
    cpu_threads: int
    ctx_size: int
    startup_timeout_s: int

    def _ensure_gguf_files(self, local_dir: Path) -> tuple[str, str]:
        """Return cached local GGUF + mmproj paths immediately, or download in parallel with hf_transfer."""
        from huggingface_hub import hf_hub_download

        model_local = local_dir / self.gguf_file
        mmproj_local = local_dir / self.mmproj_file
        marker = local_dir / f".ready_{self.gguf_file}"

        # Fast path: zero Hugging Face Hub network calls when already cached on volume
        if (
            marker.exists()
            and model_local.exists()
            and mmproj_local.exists()
            and model_local.stat().st_size > 100_000_000
            and mmproj_local.stat().st_size > 1_000_000
        ):
            print(f"[CPU] Cache hit (0 network calls): {model_local}", flush=True)
            _set_warmup_status(
                self.model_key, "warming", 66, "Веса найдены в кэше", "Мгновенная загрузка"
            )
            return str(model_local), str(mmproj_local)

        _set_warmup_status(
            self.model_key, "warming", 10, "Загрузка весов (ускоренный режим)...", ""
        )

        def _dl_model() -> str:
            model_tqdm = _make_tqdm_progress_cls(self.model_key, "Загрузка весов...", 10, 58)
            return hf_hub_download(
                repo_id=self.hf_repo,
                filename=self.gguf_file,
                local_dir=str(local_dir),
                tqdm_class=model_tqdm,
            )

        def _dl_mmproj() -> str:
            return hf_hub_download(
                repo_id=self.hf_repo,
                filename=self.mmproj_file,
                local_dir=str(local_dir),
            )

        # Download main GGUF and mmproj simultaneously
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_model = pool.submit(_dl_model)
            f_mmproj = pool.submit(_dl_mmproj)
            model_path = f_model.result()
            mmproj_path = f_mmproj.result()

        marker.write_text(str(time.time()), encoding="utf-8")
        try:
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[Volume] commit warning: {exc}", flush=True)

        return model_path, mmproj_path

    def _start_llama(self) -> None:
        import httpx

        normalize_hf_env()
        self._log_tail: collections.deque[str] = collections.deque(maxlen=120)

        local_dir = Path(HF_CACHE_DIR) / "gguf" / self.hf_repo.replace("/", "__")
        local_dir.mkdir(parents=True, exist_ok=True)

        model_path, mmproj_path = self._ensure_gguf_files(local_dir)
        _set_warmup_status(self.model_key, "warming", 68, "Загрузка весов в RAM...", "")

        # llama.cpp b13718 rejects --no-mmap; launch with standard supported flags
        server_bin = "/opt/llama/llama-server"
        cmd = [
            server_bin,
            "-m",
            model_path,
            "--mmproj",
            mmproj_path,
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.cpu_threads),
            "-tb",
            str(self.cpu_threads),
            "--jinja",
            "--reasoning-format",
            "deepseek",
            "--alias",
            self.model_label,
        ]
        attempts = [cmd]

        progress_state = {"pct": 68.0, "last_emit": 0.0}
        startup_done = threading.Event()

        def _parse_llama_line(line: str) -> None:
            if startup_done.is_set():
                return
            low = line.lower()
            now = time.monotonic()
            new_pct = progress_state["pct"]
            stage = None

            if "loaded meta data" in low or "loading model" in low:
                new_pct = max(new_pct, 74.0)
                stage = "Чтение структуры весов..."
            elif "load_tensors" in low or "loaded tensors" in low:
                new_pct = max(new_pct, 82.0)
                stage = "Загрузка весов в RAM..."
            elif "kv self size" in low or "create_memory" in low or "llama_context" in low:
                new_pct = max(new_pct, 88.0)
                stage = "Подготовка памяти..."
            elif "clip_model_load" in low or "mmproj" in low or "mtmd" in low:
                new_pct = max(new_pct, 93.0)
                stage = "Подключение модуля снимков..."
            elif "server is listening" in low or "model loaded" in low or "http server" in low:
                new_pct = max(new_pct, 97.0)
                stage = "Финальная проверка..."

            if stage and not startup_done.is_set() and (
                new_pct > progress_state["pct"] or (now - progress_state["last_emit"]) > 1.0
            ):
                progress_state["pct"] = new_pct
                progress_state["last_emit"] = now
                _set_warmup_status(self.model_key, "warming", new_pct, stage, "")

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = "/opt/llama:" + env.get("LD_LIBRARY_PATH", "")
        gpu_label = f"CPU / RAM ({self.cpu_threads} vCPU)"
        last_error_summary = ""

        for idx, cmd in enumerate(attempts):
            self._log_tail.clear()
            print(f"[CPU] Launching llama-server (attempt {idx + 1}): {' '.join(cmd)}", flush=True)
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )

            def _pump_logs(proc=self._proc) -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line_stripped = line.rstrip("\n")
                    self._log_tail.append(line_stripped)
                    print(f"[llama] {line_stripped}", flush=True)
                    if not startup_done.is_set():
                        _parse_llama_line(line_stripped)

            self._log_thread = threading.Thread(target=_pump_logs, daemon=True)
            self._log_thread.start()

            deadline = time.monotonic() + self.startup_timeout_s
            exited_early = False
            with httpx.Client(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if self._proc.poll() is not None:
                        exited_early = True
                        break
                    try:
                        r = client.get("http://127.0.0.1:8080/health")
                        if r.status_code == 200:
                            startup_done.set()
                            print(f"[CPU] llama-server is ready ({self.model_label}).", flush=True)
                            _set_warmup_status(
                                self.model_key,
                                "ready",
                                100,
                                "Ассистент готов",
                                "",
                                gpu=gpu_label,
                            )
                            return
                    except Exception:
                        pass
                    time.sleep(0.5)

            if exited_early:
                self._log_thread.join(timeout=2.0)
                non_empty = [ln for ln in self._log_tail if ln.strip()]
                last_error_summary = (
                    non_empty[-1][:180] if non_empty else f"Код выхода {self._proc.returncode}"
                )
                print(
                    f"[CPU] Attempt {idx + 1} exited ({self._proc.returncode}): {last_error_summary}",
                    flush=True,
                )
                if idx + 1 < len(attempts):
                    continue
                startup_done.set()
                tail = "\n".join(self._log_tail)
                _set_warmup_status(
                    self.model_key,
                    "error",
                    progress_state["pct"],
                    "Ошибка запуска ассистента",
                    last_error_summary,
                )
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}.\n{tail}"
                )

            startup_done.set()
            tail = "\n".join(self._log_tail)
            self._stop_llama()
            _set_warmup_status(
                self.model_key,
                "error",
                progress_state["pct"],
                "Превышено время ожидания",
                f"Более {self.startup_timeout_s}с",
            )
            raise TimeoutError(
                f"llama-server failed to become ready within {self.startup_timeout_s}s.\n{tail}"
            )

    def _stop_llama(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model": self.model_label,
            "gpu": f"CPU / RAM ({self.cpu_threads} vCPU)",
            "supports_audio": False,
        }

    def _stream_chat(self, payload: dict[str, Any]):
        import httpx

        req_payload = dict(payload)
        req_payload["model"] = self.model_label
        req_payload["stream"] = True

        cleaned_msgs = []
        for msg in req_payload.get("messages") or []:
            content = msg.get("content")
            if isinstance(content, list):
                content = [p for p in content if p.get("type") != "audio_url"]
                if not content:
                    continue
            cleaned_msgs.append({**msg, "content": content})
        req_payload["messages"] = cleaned_msgs

        if not any(m.get("role") == "user" for m in cleaned_msgs):
            yield {
                "type": "content",
                "delta": (
                    "Аудиозапись получена, но текущий CPU-режим не поддерживает прямое "
                    "распознавание аудиофайлов. Используйте кнопку **«Диктовка»** для перевода "
                    "речи в текст или включите GPU (`ENABLE_GPU=1`) для анализа аудиозаписей."
                ),
            }
            yield {"type": "done"}
            return

        timeout = httpx.Timeout(connect=15.0, read=600.0, write=30.0, pool=15.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8080/v1/chat/completions",
                    json=req_payload,
                ) as resp:
                    if resp.status_code != 200:
                        err_body = resp.read().decode("utf-8", errors="replace")
                        yield {
                            "type": "error",
                            "message": f"Ошибка ассистента HTTP {resp.status_code}: {err_body[:1000]}",
                        }
                        return

                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.startswith("data: "):
                            continue
                        data_str = raw_line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if "usage" in chunk and chunk["usage"]:
                            yield {"type": "usage", "usage": chunk["usage"]}

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        if reasoning:
                            yield {"type": "thinking", "delta": reasoning}

                        content = delta.get("content")
                        if content:
                            yield {"type": "content", "delta": content}

            yield {"type": "done"}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}


@app.cls(
    cpu=8,
    memory=16384,
    image=cpu_llama_image,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    scaledown_window=SCALEDOWN_WINDOW_S,
    timeout=900,
)
@modal.concurrent(max_inputs=4)
class MedGemmaE4BCPU(_LlamaCpuMixin):
    model_key = "e4b-cpu"
    hf_repo = E4B_GGUF_REPO
    gguf_file = E4B_GGUF_FILE
    mmproj_file = MMPROJ_FILE
    model_label = "paracelsus-standard-cpu"
    cpu_threads = 8
    ctx_size = 8192
    startup_timeout_s = 600

    @modal.enter()
    def enter(self) -> None:
        self._start_llama()

    @modal.exit()
    def exit(self) -> None:
        self._stop_llama()

    @modal.method()
    def health(self) -> dict[str, Any]:
        return self._health()

    @modal.method(is_generator=True)
    def stream_chat(self, payload: dict[str, Any]):
        yield from self._stream_chat(payload)


@app.cls(
    cpu=16,
    memory=40960,
    image=cpu_llama_image,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    scaledown_window=SCALEDOWN_WINDOW_S,
    timeout=1200,
)
@modal.concurrent(max_inputs=2)
class MedGemma26BCPU(_LlamaCpuMixin):
    model_key = "26b-cpu"
    hf_repo = MOE_GGUF_REPO
    gguf_file = MOE_GGUF_FILE
    mmproj_file = MMPROJ_FILE
    model_label = "paracelsus-expert-cpu"
    cpu_threads = 16
    ctx_size = 8192
    startup_timeout_s = 900

    @modal.enter()
    def enter(self) -> None:
        self._start_llama()

    @modal.exit()
    def exit(self) -> None:
        self._stop_llama()

    @modal.method()
    def health(self) -> dict[str, Any]:
        return self._health()

    @modal.method(is_generator=True)
    def stream_chat(self, payload: dict[str, Any]):
        yield from self._stream_chat(payload)


@app.cls(
    cpu=4,
    memory=4096,
    image=whisper_image,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    scaledown_window=SCALEDOWN_WINDOW_S,
    timeout=300,
)
@modal.concurrent(max_inputs=4)
class WhisperSTT:
    """Fast CPU-only Russian/multilingual speech-to-text worker (no GPU required)."""

    model_size = os.environ.get("WHISPER_MODEL_SIZE", "small")

    @modal.enter()
    def enter(self) -> None:
        from faster_whisper import WhisperModel

        download_root = Path(HF_CACHE_DIR) / "whisper"
        download_root.mkdir(parents=True, exist_ok=True)
        print(f"[WhisperSTT] Loading faster-whisper ({self.model_size}, int8 CPU)...", flush=True)
        self._model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            download_root=str(download_root),
        )
        try:
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[WhisperSTT] volume commit warning: {exc}", flush=True)

    @modal.method()
    def transcribe(self, wav_bytes: bytes, language: str = "ru") -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            segments, info = self._model.transcribe(
                tmp.name,
                language=language or None,
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return {
            "text": text,
            "language": getattr(info, "language", language),
            "duration_sec": round(float(getattr(info, "duration", 0.0)), 2),
        }


@app.function(
    image=cpu_llama_image,
    cpu=8,
    memory=8192,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    secrets=hf_secrets,
    timeout=1800,
)
def prefetch_models(targets: str = "all") -> dict[str, Any]:
    """
    One-time fast pre-downloader: populates hf_cache_vol so cold starts never download from HF.
    Run once via: modal run modal_app.py::prefetch_models
    """
    from huggingface_hub import hf_hub_download

    normalize_hf_env()
    requested = (
        {"e4b-cpu", "26b-cpu", "e4b", "26b"}
        if targets == "all"
        else {t.strip().lower() for t in targets.split(",") if t.strip()}
    )
    results: dict[str, Any] = {}

    if "e4b-cpu" in requested:
        d = Path(HF_CACHE_DIR) / "gguf" / E4B_GGUF_REPO.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id=E4B_GGUF_REPO, filename=E4B_GGUF_FILE, local_dir=str(d))
        hf_hub_download(repo_id=E4B_GGUF_REPO, filename=MMPROJ_FILE, local_dir=str(d))
        (d / f".ready_{E4B_GGUF_FILE}").write_text(str(time.time()), encoding="utf-8")
        results["e4b-cpu"] = "cached"

    if "26b-cpu" in requested:
        d = Path(HF_CACHE_DIR) / "gguf" / MOE_GGUF_REPO.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id=MOE_GGUF_REPO, filename=MOE_GGUF_FILE, local_dir=str(d))
        hf_hub_download(repo_id=MOE_GGUF_REPO, filename=MMPROJ_FILE, local_dir=str(d))
        (d / f".ready_{MOE_GGUF_FILE}").write_text(str(time.time()), encoding="utf-8")
        results["26b-cpu"] = "cached"

    if "e4b" in requested:
        _ensure_local_hf_snapshot(E4B_MODEL_ID, "e4b")
        results["e4b"] = "cached"

    if "26b" in requested:
        _ensure_local_hf_snapshot(MOE_MODEL_ID, "26b")
        results["26b"] = "cached"

    hf_cache_vol.commit()
    return results


SESSION_COOKIE = "medgemma_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600
MAX_IMAGE_DIM = 1536

DEFAULT_SYSTEM_PROMPT = (
    "Ты — Парацельс, специализированный медицинский AI-ассистент. "
    "Отвечай на русском языке, структурированно, ясно и клинически точно. "
    "Анализируй текст, лабораторные показатели, медицинские изображения (включая рентген, КТ, МРТ, дерматологию, гистологию) и аудиозаписи. "
    "Всегда указывай ограничения анализа и напоминай, что итоговое решение принимает лечащий врач."
)

AUDIO_DIAGNOSTIC_SYSTEM_ADDON = (
    " У тебя активирован встроенный нативный аудио-энкодер: прикреплённые аудиозаписи "
    "(кашель, хрипы, свистящее дыхание, стридор, одышка, голос, звуки аускультации) "
    "передаются тебе напрямую как аудиосигнал. НИКОГДА не говори, что ты «текстовый AI» "
    "и не можешь прослушивать аудио. НЕ ограничивайся расшифровкой слов в текст — "
    "анализируй сами акустические признаки записи для помощи в постановке диагноза: "
    "1) опиши услышанные характеристики звука (сухой/влажный/лающий/приступообразный кашель, "
    "свистящие или влажные хрипы, стридор, тембр/осиплость голоса, ритм и тяжесть дыхания); "
    "2) перечисли вероятные клинические причины (дифференциальный диагноз); "
    "3) укажи «красные флаги», требующие срочной помощи; "
    "4) предложи уточняющие вопросы и обследования для очного врача."
)

DEFAULT_AUDIO_ONLY_PROMPT = (
    "Прослушай прикреплённую медицинскую аудиозапись и выполни её клинический "
    "акустический анализ для помощи в диагностике (не просто расшифровывай речь): "
    "опиши акустический характер услышанных звуков (тип кашля, наличие хрипов, свиста, "
    "стридора, особенности дыхания или голоса), предложи возможные причины "
    "(дифференциальный ряд), укажи «красные флаги» и какие уточнения/обследования важны для врача."
)


def _audio_data_url_to_oai_part(aud_url: str) -> dict[str, Any]:
    """Convert a data:audio/<fmt>;base64,<b64> URI into OpenAI/vLLM input_audio content part."""
    url = str(aud_url or "").strip()
    m = re.match(r"^data:audio/([a-z0-9.+-]+)(?:;[^,]*)?;base64,(.+)$", url, re.I | re.S)
    if m:
        raw_fmt = m.group(1).lower()
        fmt_map = {
            "x-wav": "wav",
            "wave": "wav",
            "mpeg": "mp3",
            "mp4": "mp4",
            "x-m4a": "m4a",
            "ogg": "ogg",
            "webm": "webm",
            "flac": "flac",
        }
        fmt = fmt_map.get(raw_fmt, raw_fmt)
        return {
            "type": "input_audio",
            "input_audio": {
                "data": m.group(2).strip(),
                "format": fmt,
            },
        }
    return {"type": "audio_url", "audio_url": {"url": url}}


def _sign_session(secret_key: str) -> str:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    nonce = secrets.token_hex(12)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_session(cookie_val: str | None, secret_key: str) -> bool:
    if not cookie_val:
        return False
    parts = cookie_val.split(".")
    if len(parts) != 3:
        return False
    exp_str, nonce, sig = parts
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    payload = f"{exp_str}.{nonce}"
    expected_sig = hmac.new(
        secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def _process_dicom_bytes(raw: bytes) -> tuple[bytes, int, int, dict[str, Any]]:
    import numpy as np
    import pydicom
    from PIL import Image

    ds = pydicom.dcmread(io.BytesIO(raw), force=True)
    arr = ds.pixel_array.astype(np.float32)

    if arr.ndim == 4:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim == 3 and arr.shape[2] not in (3, 4):
        arr = arr[arr.shape[0] // 2]

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        if isinstance(wc, pydicom.multival.MultiValue):
            wc = wc[0]
        if isinstance(ww, pydicom.multival.MultiValue):
            ww = ww[0]
        wc_f = float(wc)
        ww_f = max(float(ww), 1.0)
        low = wc_f - ww_f / 2.0
        high = wc_f + ww_f / 2.0
    else:
        low, high = np.percentile(arr, [1.0, 99.0])
        if high <= low:
            low, high = float(arr.min()), float(arr.max())

    if high > low:
        arr = np.clip((arr - low) / (high - low), 0.0, 1.0) * 255.0
    else:
        arr = np.zeros_like(arr)

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = 255.0 - arr

    uint8_arr = arr.astype(np.uint8)
    img = Image.fromarray(uint8_arr).convert("RGB")
    if max(img.size) > MAX_IMAGE_DIM:
        img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")

    meta = {
        "modality": str(getattr(ds, "Modality", "UNKNOWN")),
        "body_part": str(getattr(ds, "BodyPartExamined", "")),
        "rows": int(getattr(ds, "Rows", img.height)),
        "columns": int(getattr(ds, "Columns", img.width)),
        "slice_thickness": str(getattr(ds, "SliceThickness", "")),
    }
    return buf.getvalue(), img.width, img.height, meta


def _process_standard_image(raw: bytes) -> tuple[bytes, int, int]:
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_IMAGE_DIM:
        img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.width, img.height


@app.function(
    image=upgrade_builder_image,
    cpu=4,
    memory=8192,
    volumes={STATIC_LIVE_DIR: static_vol},
    secrets=[auth_secret],
    timeout=600,
)
def upgrade_from_source(repo_url: str, branch: str = "main") -> dict[str, Any]:
    """
    Pull latest code from GitHub (synced from AI Studio), build Vite frontend into static_vol,
    and optionally redeploy modal_app.py when Modal credentials are configured in secrets.
    """
    import shutil

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    clone_url = repo_url.strip()
    if token and clone_url.startswith("https://") and "@" not in clone_url:
        clone_url = clone_url.replace("https://", f"https://x-access-token:{token}@", 1)

    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = Path(tmpdir) / "repo"
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, clone_url, str(repo_dir)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git clone failed: {proc.stderr[-300:]}")

        sha_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        commit_sha = sha_proc.stdout.strip() or "latest"

        built_dir: Path | None = None
        if (repo_dir / "package.json").exists():
            install_cmd = (
                ["npm", "ci", "--no-audit", "--no-fund"]
                if (repo_dir / "package-lock.json").exists()
                else ["npm", "install", "--no-audit", "--no-fund"]
            )
            p_inst = subprocess.run(
                install_cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=240
            )
            if p_inst.returncode != 0:
                raise RuntimeError(f"npm install failed: {p_inst.stderr[-300:]}")
            p_build = subprocess.run(
                ["npm", "run", "build"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if p_build.returncode != 0:
                raise RuntimeError(f"npm run build failed: {p_build.stderr[-300:]}")
            if (repo_dir / "dist" / "index.html").exists():
                built_dir = repo_dir / "dist"
        elif (repo_dir / "static" / "index.html").exists():
            built_dir = repo_dir / "static"

        if built_dir is None:
            raise RuntimeError("В репозитории не найден index.html после сборки")

        live_path = Path(STATIC_LIVE_DIR)
        live_path.mkdir(parents=True, exist_ok=True)
        for child in list(live_path.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        for child in built_dir.iterdir():
            dest = live_path / child.name
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
        static_vol.commit()

        # Auto-redeploy backend only when modal_app.py actually changed and Modal tokens are configured
        backend_redeployed = False
        backend_error = ""
        modal_file = repo_dir / "modal_app.py"
        if (
            modal_file.exists()
            and os.environ.get("MODAL_TOKEN_ID")
            and os.environ.get("MODAL_TOKEN_SECRET")
        ):
            new_sha = hashlib.sha256(modal_file.read_bytes()).hexdigest()
            prev_sha = ""
            try:
                prev_sha = str(version_dict.get("modal_app_sha256") or "")
            except Exception:
                prev_sha = ""
            if new_sha != prev_sha:
                deploy_env = os.environ.copy()
                deploy_env.setdefault("ENABLE_GPU", "1")
                p_dep = subprocess.run(
                    ["modal", "deploy", "modal_app.py"],
                    cwd=str(repo_dir),
                    capture_output=True,
                    text=True,
                    timeout=300,
                    env=deploy_env,
                )
                backend_redeployed = p_dep.returncode == 0
                if backend_redeployed:
                    try:
                        version_dict["modal_app_sha256"] = new_sha
                    except Exception:
                        pass
                else:
                    backend_error = (p_dep.stderr or p_dep.stdout)[-300:].strip()
                    print(f"[Upgrade] modal deploy warning: {backend_error}", flush=True)

        return {
            "commit": commit_sha,
            "frontend_updated": True,
            "backend_redeployed": backend_redeployed,
            "backend_error": backend_error,
        }


@app.function(
    image=web_image,
    cpu=2,
    memory=2048,
    volumes={STATIC_LIVE_DIR: static_vol},
    scaledown_window=SCALEDOWN_WINDOW_S,
    timeout=600,
    secrets=[auth_secret],
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def web_app():
    from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
    from fastapi.responses import FileResponse, StreamingResponse

    api = FastAPI(title="Парацельс Studio")
    baked_static_dir = Path("/app/static")
    live_static_dir = Path(STATIC_LIVE_DIR)
    static_sync_state = {"rev": "", "checked_at": 0.0}

    async def _active_static_dir() -> Path:
        now = time.monotonic()
        if now - static_sync_state["checked_at"] > 3.0:
            static_sync_state["checked_at"] = now
            try:
                latest_rev = str(await version_dict.get.aio("static_rev") or "")
                if latest_rev and latest_rev != static_sync_state["rev"]:
                    await static_vol.reload.aio()
                    static_sync_state["rev"] = latest_rev
            except Exception:
                pass
        if (live_static_dir / "index.html").exists():
            return live_static_dir
        return baked_static_dir

    def require_auth(request: Request) -> None:
        secret_key = os.environ["SESSION_SECRET"]
        if not _verify_session(request.cookies.get(SESSION_COOKIE), secret_key):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @api.get("/")
    async def index():
        return FileResponse(
            (await _active_static_dir()) / "index.html", headers={"Cache-Control": "no-store"}
        )

    @api.get("/api/auth/status")
    async def auth_status(request: Request):
        secret_key = os.environ["SESSION_SECRET"]
        return {
            "authenticated": _verify_session(request.cookies.get(SESSION_COOKIE), secret_key),
            "gpu_enabled": ENABLE_GPU,
        }

    async def _get_version_state() -> dict[str, Any]:
        try:
            saved = await version_dict.get.aio("current")
            if isinstance(saved, dict) and saved.get("currentVersion"):
                return dict(saved)
        except Exception:
            pass
        now_ms = int(time.time() * 1000)
        initial = {
            "currentVersion": APP_VERSION,
            "buildDate": APP_BUILD_DATE,
            "lastUpgradedAt": None,
            "history": [
                {
                    "version": APP_VERSION,
                    "appliedAt": now_ms,
                    "notes": "Медицинский интерфейс, 36 направлений, 4 темы, ускоренная загрузка моделей",
                }
            ],
        }
        try:
            await version_dict.put.aio("current", initial)
        except Exception:
            pass
        return initial

    def _bump_patch(ver: str) -> str:
        parts = ver.split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"
        return "1.2.1"

    @api.get("/api/version")
    async def get_version(request: Request):
        require_auth(request)
        return await _get_version_state()

    def _effective_model_key(model_key: str) -> str:
        key = str(model_key or "e4b-cpu").lower()
        if key not in ("e4b-cpu", "26b-cpu", "e4b", "26b"):
            return "e4b-cpu"
        if not ENABLE_GPU:
            if key == "26b":
                return "26b-cpu"
            if key == "e4b":
                return "e4b-cpu"
        return key

    @api.post("/api/upgrade")
    async def upgrade_one_click(request: Request):
        require_auth(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        eff_key = _effective_model_key(str(body.get("model", "e4b-cpu")))

        state = await _get_version_state()
        next_version = _bump_patch(str(state.get("currentVersion", APP_VERSION)))
        now_ms = int(time.time() * 1000)

        reload_required = False
        upgrade_notes = f"Прогрев и проверка v{next_version} (UPGRADE_REPO_URL не задан)"
        ui_message = f"v{next_version} · UPGRADE_REPO_URL не задан в Modal"

        # Real 1-click self-update from GitHub repository without manual file transfers
        repo_url = os.environ.get("UPGRADE_REPO_URL", "").strip()
        repo_branch = os.environ.get("UPGRADE_REPO_BRANCH", "main").strip() or "main"
        if repo_url:
            try:
                build_res = await upgrade_from_source.remote.aio(repo_url, repo_branch)
                await static_vol.reload.aio()
                new_rev = f"{build_res.get('commit', 'latest')}-{now_ms}"
                static_sync_state["rev"] = new_rev
                try:
                    await version_dict.put.aio("static_rev", new_rev)
                except Exception:
                    pass
                reload_required = bool(build_res.get("frontend_updated"))
                sha = build_res.get("commit", "latest")
                if build_res.get("backend_redeployed"):
                    upgrade_notes = f"Полное автообновление из репозитория ({sha}): UI + сервер"
                    ui_message = f"Обновлено до v{next_version} ({sha}) — перезагрузка..."
                elif build_res.get("backend_error"):
                    err_short = str(build_res.get("backend_error"))[:120]
                    upgrade_notes = f"UI обновлён ({sha}), ошибка автообновления сервера: {err_short}"
                    ui_message = f"UI обновлён до v{next_version} ({sha}), перезагрузка..."
                else:
                    upgrade_notes = f"Автообновление интерфейса из репозитория ({sha})"
                    ui_message = f"Интерфейс обновлён до v{next_version} ({sha}) — перезагрузка..."
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Ошибка автообновления из репозитория: {str(exc)[:220]}",
                )

        # Ensure active worker is warm without racing on hf_cache_vol or resetting an already-ready worker
        try:
            existing = await warmup_dict.get.aio(eff_key) or {}
            if _is_stale_cpu_entry(eff_key, existing):
                try:
                    await warmup_dict.pop.aio(eff_key, None)
                except Exception:
                    pass
                existing = {}
            age = time.time() - float(existing.get("updated_at") or 0)
            already_warming = existing.get("state") == "warming" and age < 480
            if not already_warming:
                worker = _get_worker(eff_key)
                call = await worker.health.spawn.aio()
                try:
                    info = await call.get.aio(timeout=1.5)
                    gpu_name = info.get("gpu", "Ассистент") if isinstance(info, dict) else "Ассистент"
                    await _aset_warmup_status(
                        eff_key,
                        "ready",
                        100,
                        "Ассистент готов",
                        "",
                        gpu=gpu_name,
                    )
                except TimeoutError:
                    latest = await warmup_dict.get.aio(eff_key) or {}
                    if latest.get("state") != "ready":
                        await _aset_warmup_status(
                            eff_key,
                            "warming",
                            8,
                            "Запуск ассистента...",
                            "Ожидание готовности контейнера",
                            call_id=call.object_id,
                        )
        except Exception as exc:
            print(f"[Upgrade] warmup check warning: {exc}", flush=True)

        history = list(state.get("history") or [])
        history.insert(
            0,
            {
                "version": next_version,
                "appliedAt": now_ms,
                "notes": upgrade_notes,
            },
        )
        updated = {
            "currentVersion": next_version,
            "buildDate": time.strftime("%Y-%m-%d"),
            "lastUpgradedAt": now_ms,
            "history": history[:20],
            "reload_required": reload_required,
            "message": ui_message,
        }
        try:
            await version_dict.put.aio(
                "current",
                {k: v for k, v in updated.items() if k not in ("reload_required", "message")},
            )
        except Exception as exc:
            print(f"[Upgrade] version_dict write warning: {exc}", flush=True)
        return updated

    @api.post("/api/login")
    async def login(request: Request, response: Response):
        body = await request.json()
        password = str(body.get("password", ""))
        expected = os.environ["APP_PASSWORD"]
        if not hmac.compare_digest(password, expected):
            raise HTTPException(status_code=401, detail="Неверный PIN-код или пароль")
        token = _sign_session(os.environ["SESSION_SECRET"])
        response.set_cookie(
            key=SESSION_COOKIE,
            value=token,
            httponly=True,
            samesite="lax",
            secure=True,
            path="/",
            max_age=SESSION_TTL_SECONDS,
        )
        return {"ok": True}

    @api.post("/api/logout")
    async def logout(response: Response):
        response.delete_cookie(key=SESSION_COOKIE, path="/")
        return {"ok": True}

    @api.post("/api/profile/check-password")
    async def check_profile_password(request: Request):
        require_auth(request)
        body = await request.json()
        password = str(body.get("password", ""))
        expected = os.environ["APP_PASSWORD"]
        return {"is_login_password": hmac.compare_digest(password, expected)}

    @api.post("/api/upload/image")
    async def upload_image(request: Request, file: UploadFile = File(...)):
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой файл")
        filename = (file.filename or "").lower()
        is_dicom = filename.endswith(".dcm") or raw[128:132] == b"DICM"

        try:
            if is_dicom:
                png_bytes, width, height, dicom_meta = _process_dicom_bytes(raw)
            else:
                png_bytes, width, height = _process_standard_image(raw)
                dicom_meta = None
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Ошибка обработки изображения: {exc}")

        b64 = base64.b64encode(png_bytes).decode("ascii")
        return {
            "data_url": f"data:image/png;base64,{b64}",
            "width": width,
            "height": height,
            "dicom_meta": dicom_meta,
        }

    def _convert_audio_to_wav(raw: bytes, filename: str) -> tuple[bytes, float]:
        suffix = Path(filename or "audio.webm").suffix or ".webm"
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / f"in{suffix}"
            out_path = Path(tmpdir) / "out.wav"
            in_path.write_bytes(raw)

            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(in_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-sample_fmt",
                    "s16",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0 or not out_path.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Ошибка конвертации аудио: {proc.stderr[-300:]}",
                )

            wav_bytes = out_path.read_bytes()
            with wave.open(io.BytesIO(wav_bytes), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                duration_sec = round(frames / float(rate), 2) if rate else 0.0
        return wav_bytes, duration_sec

    @api.post("/api/transcribe")
    async def transcribe_audio(request: Request, file: UploadFile = File(...)):
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")

        wav_bytes, duration_sec = _convert_audio_to_wav(raw, file.filename or "audio.webm")
        try:
            result = await WhisperSTT().transcribe.remote.aio(wav_bytes, "ru")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка расшифровки речи: {str(exc)[:240]}")

        return {
            "text": str(result.get("text") or "").strip(),
            "duration_sec": result.get("duration_sec", duration_sec),
            "language": result.get("language", "ru"),
        }

    @api.post("/api/upload/audio")
    async def upload_audio(request: Request, file: UploadFile = File(...)):
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")

        wav_bytes, duration_sec = _convert_audio_to_wav(raw, file.filename or "audio.webm")
        transcript = ""
        if not ENABLE_GPU:
            try:
                res = await WhisperSTT().transcribe.remote.aio(wav_bytes, "ru")
                transcript = str(res.get("text") or "").strip()
            except Exception as exc:
                print(f"[upload_audio] auto-transcribe warning: {exc}", flush=True)

        b64 = base64.b64encode(wav_bytes).decode("ascii")
        return {
            "data_url": f"data:audio/wav;base64,{b64}",
            "duration_sec": duration_sec,
            "transcript": transcript,
        }

    def _get_worker(model_key: str):
        if model_key == "26b-cpu":
            return MedGemma26BCPU()
        if model_key == "e4b-cpu":
            return MedGemmaE4BCPU()
        if model_key == "26b":
            return MedGemma26B() if ENABLE_GPU and MedGemma26B is not None else MedGemma26BCPU()
        return MedGemmaE4B() if ENABLE_GPU and MedGemmaE4B is not None else MedGemmaE4BCPU()

    @api.post("/api/warmup")
    async def warmup(request: Request):
        require_auth(request)
        body = await request.json()
        eff_key = _effective_model_key(str(body.get("model", "e4b-cpu")))

        try:
            existing = await warmup_dict.get.aio(eff_key)
        except Exception:
            existing = None

        if _is_stale_cpu_entry(eff_key, existing):
            try:
                await warmup_dict.pop.aio(eff_key, None)
            except Exception:
                pass
            existing = None

        if existing and existing.get("state") == "warming":
            age = time.time() - float(existing.get("updated_at") or 0)
            if age < 480:
                enriched = dict(existing)
                if not enriched.get("started_at"):
                    enriched["started_at"] = float(enriched.get("updated_at") or time.time())
                if not enriched.get("gpu"):
                    enriched["gpu"] = _default_compute_label(eff_key)
                step, total_steps = _warmup_step_for_progress(float(enriched.get("progress") or 0))
                enriched.setdefault("step", step)
                enriched.setdefault("total_steps", total_steps)
                return enriched

        await _aset_warmup_status(
            eff_key,
            "warming",
            4,
            "Выделение контейнера...",
            "Подготовка ресурсов",
            call_id="",
            gpu=_default_compute_label(eff_key),
        )
        worker = _get_worker(eff_key)
        call = await worker.health.spawn.aio()
        try:
            info = await call.get.aio(timeout=1.5)
            gpu_name = info.get("gpu", "Ассистент") if isinstance(info, dict) else "Ассистент"
            return await _aset_warmup_status(
                eff_key, "ready", 100, "Ассистент готов", "", gpu=gpu_name
            )
        except TimeoutError:
            pass
        except Exception as exc:
            return await _aset_warmup_status(
                eff_key, "error", 0, "Ошибка запуска", str(exc)[:240]
            )

        # If worker already finished or progressed past 6% during the 1.5s check, preserve that state
        try:
            latest = await warmup_dict.get.aio(eff_key)
        except Exception:
            latest = None
        if isinstance(latest, dict) and latest.get("state") == "ready" and not _is_stale_cpu_entry(eff_key, latest):
            return dict(latest)

        return await _aset_warmup_status(
            eff_key,
            "warming",
            6,
            "Выделение контейнера...",
            "Ожидание старта контейнера",
            call_id=call.object_id,
            gpu=_default_compute_label(eff_key),
        )

    @api.get("/api/warmup/status")
    async def warmup_status(request: Request, model: str = "e4b-cpu"):
        require_auth(request)
        eff_key = _effective_model_key(model)
        try:
            raw_data = await warmup_dict.get.aio(eff_key)
        except Exception:
            raw_data = None

        if _is_stale_cpu_entry(eff_key, raw_data):
            try:
                await warmup_dict.pop.aio(eff_key, None)
            except Exception:
                pass
            raw_data = None

        data = dict(raw_data or {})

        if not data:
            return {
                "model": eff_key,
                "state": "idle",
                "progress": 0,
                "stage": "Ассистент в ожидании",
                "detail": "",
                "gpu": _default_compute_label(eff_key),
            }

        call_id = data.get("call_id")
        if data.get("state") == "warming":
            now = time.time()
            age = now - float(data.get("updated_at") or 0)
            if call_id:
                try:
                    fc = modal.FunctionCall.from_id(call_id)
                    info = await fc.get.aio(timeout=0)
                    gpu_name = info.get("gpu", "Ассистент") if isinstance(info, dict) else "Ассистент"
                    return await _aset_warmup_status(
                        eff_key,
                        "ready",
                        100,
                        "Ассистент готов",
                        "",
                        gpu=gpu_name,
                    )
                except TimeoutError:
                    if age > 600:
                        return await _aset_warmup_status(
                            eff_key,
                            "error",
                            data.get("progress", 0),
                            "Превышено время запуска",
                            "Нажмите «Прогреть ассистента» повторно",
                        )
                except Exception as exc:
                    err_name = type(exc).__name__
                    if "Expired" in err_name or "NotFound" in err_name:
                        return await _aset_warmup_status(
                            eff_key, "idle", 0, "Ассистент в ожидании", ""
                        )
                    return await _aset_warmup_status(
                        eff_key,
                        "error",
                        data.get("progress", 0),
                        "Ошибка запуска",
                        str(exc)[:240],
                    )
            elif age > 300:
                return await _aset_warmup_status(
                    eff_key, "idle", 0, "Ассистент в ожидании", ""
                )

            started_at = float(data.get("started_at") or data.get("updated_at") or now)
            data["started_at"] = started_at
            if not data.get("gpu"):
                data["gpu"] = _default_compute_label(eff_key)
            pct = float(data.get("progress") or 0)
            step, total_steps = _warmup_step_for_progress(pct)
            data["step"] = int(data.get("step") or step)
            data["total_steps"] = int(data.get("total_steps") or total_steps)
            if pct < 10 and (now - started_at) >= 60:
                if eff_key in ("e4b", "26b") and ENABLE_GPU:
                    data["detail"] = "Ожидание свободной карты в Modal — контейнер ещё не запущен"
                else:
                    data["detail"] = "Ожидание запуска контейнера в Modal — ресурсы выделяются"

        return data

    @api.post("/api/chat/stream")
    async def chat_stream(request: Request):
        require_auth(request)
        body = await request.json()
        model_key = str(body.get("model", "e4b-cpu")).lower()
        enable_thinking = bool(body.get("enable_thinking", True))
        temperature = float(body.get("temperature", 0.3))
        max_tokens_cap = 16384 if (model_key == "26b" and ENABLE_GPU and MedGemma26B is not None) else 4096
        max_tokens = max(128, min(int(body.get("max_tokens", 2048)), max_tokens_cap))
        system_prompt = DEFAULT_SYSTEM_PROMPT.strip()
        raw_messages = body.get("messages") or []

        native_audio_ok = model_key == "e4b" and ENABLE_GPU and MedGemmaE4B is not None
        has_any_audio = any(bool(m.get("audios")) for m in raw_messages if m.get("role", "user") != "assistant")
        if native_audio_ok and has_any_audio:
            system_prompt = (system_prompt + AUDIO_DIAGNOSTIC_SYSTEM_ADDON).strip()

        oai_messages: list[dict[str, Any]] = []
        if system_prompt:
            oai_messages.append({"role": "system", "content": system_prompt})

        last_user_dropped_audio = False

        for msg in raw_messages:
            role = msg.get("role", "user")
            if role == "assistant":
                oai_messages.append({"role": "assistant", "content": str(msg.get("text", ""))})
                continue

            parts: list[dict[str, Any]] = []
            for img_url in msg.get("images") or []:
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
            raw_audios = msg.get("audios") or []
            dropped_here = False
            if native_audio_ok:
                for aud_url in raw_audios:
                    parts.append(_audio_data_url_to_oai_part(aud_url))
            elif raw_audios:
                dropped_here = True
            text_val = str(msg.get("text", "")).strip()
            if native_audio_ok and raw_audios and not text_val:
                text_val = DEFAULT_AUDIO_ONLY_PROMPT
            if text_val:
                parts.append({"type": "text", "text": text_val})

            if len(parts) == 1 and parts[0]["type"] == "text":
                oai_messages.append({"role": "user", "content": text_val})
                last_user_dropped_audio = False
            elif parts:
                oai_messages.append({"role": "user", "content": parts})
                last_user_dropped_audio = False
            elif dropped_here:
                last_user_dropped_audio = True

        if last_user_dropped_audio:

            def _audio_notice_gen():
                msg_text = (
                    "Аудиозапись получена, но сейчас сервер работает в **CPU-режиме** "
                    "(`ENABLE_GPU=0`), который не поддерживает прямое распознавание аудиофайлов.\n\n"
                    "Чтобы продиктовать жалобы и сразу получить разбор, нажмите кнопку "
                    "**«Диктовка»** — речь преобразуется в текст в поле ввода и отправится "
                    "любой модели. Для прямого анализа аудиофайлов (кашель, дыхание, хрипы) "
                    "нужно включить GPU (`ENABLE_GPU=1`) и выбрать **«Эксперт с аудио (кашель, хрипы...)»**."
                )
                yield f"data: {json.dumps({'type': 'content', 'delta': msg_text}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                _audio_notice_gen(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        payload = {
            "messages": oai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

        worker = _get_worker(model_key)
        conn_text = "Загрузка базы знаний..."

        def _format_warmup_text(info: dict[str, Any] | None) -> str | None:
            if not info:
                return None
            st = info.get("state")
            if st == "warming":
                stage = str(info.get("stage") or "Запуск ассистента...").strip()
                pct = info.get("progress")
                detail = str(info.get("detail") or "").strip()
                parts = [stage]
                if pct is not None:
                    parts[0] = f"{stage} ({pct}%)"
                if detail:
                    parts.append(detail)
                return " — ".join(parts)
            if st == "ready":
                return "Ожидание ответа ассистента..."
            if st == "error":
                stage = str(info.get("stage") or "Ошибка запуска").strip()
                detail = str(info.get("detail") or "").strip()
                return f"{stage}: {detail}" if detail else stage
            return None

        def event_generator():
            last_status = conn_text
            yield f"data: {json.dumps({'type': 'status', 'text': last_status}, ensure_ascii=False)}\n\n"

            out_q: queue.Queue[tuple[str, Any]] = queue.Queue()

            def _pump_remote() -> None:
                try:
                    for chunk in worker.stream_chat.remote_gen(payload):
                        out_q.put(("chunk", chunk))
                except Exception as exc:
                    out_q.put(("error", str(exc)))
                finally:
                    out_q.put(("eof", None))

            t = threading.Thread(target=_pump_remote, daemon=True)
            t.start()

            got_first_chunk = False
            while True:
                if not got_first_chunk:
                    try:
                        kind, val = out_q.get(timeout=1.2)
                    except queue.Empty:
                        try:
                            eff_key = _effective_model_key(model_key)
                            info = warmup_dict.get(eff_key)
                            if _is_stale_cpu_entry(eff_key, info):
                                info = None
                        except Exception:
                            info = None
                        new_status = _format_warmup_text(info)
                        if new_status and new_status != last_status:
                            last_status = new_status
                            yield f"data: {json.dumps({'type': 'status', 'text': last_status}, ensure_ascii=False)}\n\n"
                        continue
                else:
                    kind, val = out_q.get()

                if kind == "eof":
                    break
                if kind == "error":
                    yield f"data: {json.dumps({'type': 'error', 'message': val}, ensure_ascii=False)}\n\n"
                    break

                got_first_chunk = True
                yield f"data: {json.dumps(val, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @api.get("/{full_path:path}")
    async def serve_spa_or_asset(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        base_dir = (await _active_static_dir()).resolve()
        candidate = (base_dir / full_path).resolve()
        if candidate.is_file() and str(candidate).startswith(str(base_dir)):
            return FileResponse(candidate)
        return FileResponse(base_dir / "index.html", headers={"Cache-Control": "no-store"})

    return api
