import base64
import collections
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
E4B_MODEL_ID = "google/medgemma-2-E4B-it"
MOE_MODEL_ID = "google/medgemma-2-26B-A4B-it"

E4B_GGUF_REPO = "unsloth/medgemma-2-E4B-it-GGUF"
E4B_GGUF_FILE = "medgemma-2-E4B-it-UD-Q4_K_XL.gguf"
MOE_GGUF_REPO = "unsloth/medgemma-2-26B-A4B-it-GGUF"
MOE_GGUF_FILE = "medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf"
MMPROJ_FILE = "mmproj-F16.gguf"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-ubuntu-x64.tar.gz"

app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name("medgemma2-hf-cache", create_if_missing=True)
HF_CACHE_DIR = "/root/.cache/huggingface"
vllm_cache_vol = modal.Volume.from_name("medgemma2-vllm-cache", create_if_missing=True)
VLLM_CACHE_DIR = "/root/.cache/vllm"
warmup_dict = modal.Dict.from_name("medgemma2-warmup-status", create_if_missing=True)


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
        payload: dict[str, Any] = {
            "model": model_key,
            "state": state,
            "progress": max(0, min(100, round(float(progress)))),
            "stage": stage,
            "detail": detail,
            "updated_at": time.time(),
        }
        if state == "warming" and "call_id" not in extra and prev.get("call_id"):
            payload["call_id"] = prev["call_id"]
        payload.update(extra)
        warmup_dict[model_key] = payload
    except Exception as exc:
        print(f"[warmup_dict] update warning: {exc}", flush=True)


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

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "curl")
    .uv_pip_install(
        "vllm[audio]>=0.19.1",
        "transformers>=5.10.1",
        "huggingface_hub[hf_transfer]",
        "httpx",
        "pillow",
        "soundfile",
        "librosa",
    )
)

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
    .add_local_dir(Path(__file__).parent / "static", remote_path="/app/static", copy=True)
)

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
    .uv_pip_install("huggingface_hub", "httpx")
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


class _VllmRunnerMixin:
    """Shared lifecycle and streaming logic for vLLM-backed Paracelsus workers."""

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
            self.model_key, "warming", 10, "Запуск ассистента...", "Инициализация"
        )

        cmd = [
            "vllm",
            "serve",
            self.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            "0.90",
            "--reasoning-parser",
            "gemma4",
            "--limit-mm-per-prompt",
            self.limit_mm,
        ]

        print(f"[{self.gpu_name}] Launching: {' '.join(cmd)}", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        progress_state = {"pct": 10.0, "last_emit": 0.0}
        re_pct = re.compile(r"(\d{1,3})%")
        re_shard = re.compile(r"Loading\s+safetensors\s+checkpoint\s+shards:\s*(\d+)%", re.I)
        re_fetch = re.compile(r"Fetching\s+\d+\s+files?:\s*(\d+)%", re.I)

        def _parse_vllm_line(line: str) -> None:
            low = line.lower()
            now = time.monotonic()
            new_pct = progress_state["pct"]
            stage = None
            detail = ""

            m_fetch = re_fetch.search(line)
            m_shard = re_shard.search(line)
            if m_fetch:
                frac = int(m_fetch.group(1)) / 100.0
                new_pct = max(new_pct, 12.0 + 38.0 * frac)
                stage = "Загрузка весов..."
                detail = f"{m_fetch.group(1)}%"
            elif m_shard:
                frac = int(m_shard.group(1)) / 100.0
                new_pct = max(new_pct, 52.0 + 23.0 * frac)
                stage = "Загрузка весов..."
                detail = f"{m_shard.group(1)}%"
            elif "downloading" in low or ".safetensors" in low:
                m = re_pct.search(line)
                if m:
                    frac = min(100, int(m.group(1))) / 100.0
                    new_pct = max(new_pct, 12.0 + 38.0 * frac)
                    stage = "Загрузка весов..."
                    detail = f"{m.group(1)}%"
            elif "loading weights" in low or "starting to load model" in low:
                new_pct = max(new_pct, 52.0)
                stage = "Загрузка весов..."
            elif "model loading took" in low:
                new_pct = max(new_pct, 76.0)
                stage = "Веса загружены"
            elif "torch.compile" in low or "compiling" in low or "triton" in low:
                new_pct = max(new_pct, 82.0)
                stage = "Настройка нейронных связей..."
            elif "capturing cuda graphs" in low or "cuda graph" in low:
                m = re_pct.search(line)
                if m:
                    frac = min(100, int(m.group(1))) / 100.0
                    new_pct = max(new_pct, 84.0 + 10.0 * frac)
                    detail = f"{m.group(1)}%"
                else:
                    new_pct = max(new_pct, 88.0)
                stage = "Настройка нейронных связей..."
            elif "init engine" in low or "kv cache" in low:
                new_pct = max(new_pct, 80.0)
                stage = "Подготовка памяти..."
            elif "application startup complete" in low or "uvicorn running" in low:
                new_pct = max(new_pct, 96.0)
                stage = "Финальная проверка..."

            if stage and (new_pct > progress_state["pct"] or (now - progress_state["last_emit"]) > 1.2):
                progress_state["pct"] = new_pct
                progress_state["last_emit"] = now
                _set_warmup_status(self.model_key, "warming", new_pct, stage, detail)

        def _pump_logs() -> None:
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                line_stripped = line.rstrip("\n")
                self._log_tail.append(line_stripped)
                print(f"[vLLM] {line_stripped}", flush=True)
                _parse_vllm_line(line_stripped)

        self._log_thread = threading.Thread(target=_pump_logs, daemon=True)
        self._log_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        with httpx.Client(timeout=3.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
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
                        print(f"[{self.gpu_name}] vLLM is ready.", flush=True)
                        try:
                            hf_cache_vol.commit()
                        except Exception as exc:
                            print(f"[Volume] hf commit warning: {exc}", flush=True)
                        try:
                            vllm_cache_vol.commit()
                        except Exception as exc:
                            print(f"[Volume] vllm commit warning: {exc}", flush=True)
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
                time.sleep(2.0)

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
            "model": self.model_id,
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
                            "message": f"vLLM HTTP {resp.status_code}: {err_body[:1000]}",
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


@app.cls(
    gpu="L4",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_cache_vol, VLLM_CACHE_DIR: vllm_cache_vol},
    secrets=hf_secrets,
    scaledown_window=300,
    timeout=600,
)
@modal.concurrent(max_inputs=8)
class MedGemmaE4B(_VllmRunnerMixin):
    model_key = "e4b"
    model_id = E4B_MODEL_ID
    gpu_name = "L4"
    supports_audio = True
    max_model_len = 16384
    limit_mm = '{"image": 4, "audio": 2}'
    startup_timeout_s = 540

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


@app.cls(
    gpu="A100-80GB",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_cache_vol, VLLM_CACHE_DIR: vllm_cache_vol},
    secrets=hf_secrets,
    scaledown_window=300,
    timeout=900,
)
@modal.concurrent(max_inputs=8)
class MedGemma26B(_VllmRunnerMixin):
    model_key = "26b"
    model_id = MOE_MODEL_ID
    gpu_name = "A100-80GB"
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


class _LlamaCpuMixin:
    """Shared lifecycle and streaming logic for CPU/RAM llama.cpp workers."""

    model_key: str
    hf_repo: str
    gguf_file: str
    mmproj_file: str
    model_label: str
    cpu_threads: int
    ctx_size: int
    startup_timeout_s: int

    def _start_llama(self) -> None:
        import httpx
        from huggingface_hub import hf_hub_download

        os.environ["HF_HOME"] = HF_CACHE_DIR
        self._log_tail: collections.deque[str] = collections.deque(maxlen=120)

        local_dir = Path(HF_CACHE_DIR) / "gguf" / self.hf_repo.replace("/", "__")
        local_dir.mkdir(parents=True, exist_ok=True)

        _set_warmup_status(self.model_key, "warming", 10, "Проверка базы знаний...", "")
        print(f"[CPU] Ensuring {self.hf_repo}/{self.gguf_file} ...", flush=True)
        model_tqdm = _make_tqdm_progress_cls(self.model_key, "Загрузка весов...", 10, 55)
        model_path = hf_hub_download(
            repo_id=self.hf_repo,
            filename=self.gguf_file,
            local_dir=str(local_dir),
            tqdm_class=model_tqdm,
        )

        _set_warmup_status(self.model_key, "warming", 55, "Проверка модуля зрения...", "")
        print(f"[CPU] Ensuring {self.hf_repo}/{self.mmproj_file} ...", flush=True)
        mmproj_tqdm = _make_tqdm_progress_cls(self.model_key, "Загрузка модуля зрения...", 55, 65)
        mmproj_path = hf_hub_download(
            repo_id=self.hf_repo,
            filename=self.mmproj_file,
            local_dir=str(local_dir),
            tqdm_class=mmproj_tqdm,
        )
        try:
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[Volume] commit warning: {exc}", flush=True)

        _set_warmup_status(self.model_key, "warming", 68, "Запуск ассистента...", "")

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
        print(f"[CPU] Launching: {' '.join(cmd)}", flush=True)
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = "/opt/llama:" + env.get("LD_LIBRARY_PATH", "")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        progress_state = {"pct": 68.0, "last_emit": 0.0}

        def _parse_llama_line(line: str) -> None:
            low = line.lower()
            now = time.monotonic()
            new_pct = progress_state["pct"]
            stage = None

            if "loaded meta data" in low or "loading model" in low:
                new_pct = max(new_pct, 72.0)
                stage = "Чтение структуры весов..."
            elif "load_tensors" in low or "loaded tensors" in low:
                new_pct = max(new_pct, 78.0)
                stage = "Загрузка весов..."
            elif "kv self size" in low or "create_memory" in low or "llama_context" in low:
                new_pct = max(new_pct, 85.0)
                stage = "Подготовка памяти..."
            elif "clip_model_load" in low or "mmproj" in low or "mtmd" in low:
                new_pct = max(new_pct, 90.0)
                stage = "Настройка нейронных связей..."
            elif "server is listening" in low or "model loaded" in low or "http server" in low:
                new_pct = max(new_pct, 96.0)
                stage = "Финальная проверка..."

            if stage and (new_pct > progress_state["pct"] or (now - progress_state["last_emit"]) > 1.2):
                progress_state["pct"] = new_pct
                progress_state["last_emit"] = now
                _set_warmup_status(self.model_key, "warming", new_pct, stage, "")

        def _pump_logs() -> None:
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                line_stripped = line.rstrip("\n")
                self._log_tail.append(line_stripped)
                print(f"[llama] {line_stripped}", flush=True)
                _parse_llama_line(line_stripped)

        self._log_thread = threading.Thread(target=_pump_logs, daemon=True)
        self._log_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        gpu_label = f"CPU / RAM ({self.cpu_threads} vCPU)"
        with httpx.Client(timeout=3.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = "\n".join(self._log_tail)
                    _set_warmup_status(
                        self.model_key,
                        "error",
                        progress_state["pct"],
                        "Ошибка запуска ассистента",
                        f"Код выхода {self._proc.returncode}",
                    )
                    raise RuntimeError(
                        f"llama-server exited early with code {self._proc.returncode}.\n{tail}"
                    )
                try:
                    r = client.get("http://127.0.0.1:8080/health")
                    if r.status_code == 200:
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
                time.sleep(1.5)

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

        # Strip audio_url parts on CPU llama.cpp workers to avoid unsupported modality errors
        cleaned_msgs = []
        for msg in req_payload.get("messages") or []:
            content = msg.get("content")
            if isinstance(content, list):
                content = [p for p in content if p.get("type") != "audio_url"]
            cleaned_msgs.append({**msg, "content": content})
        req_payload["messages"] = cleaned_msgs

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
                            "message": f"llama-server HTTP {resp.status_code}: {err_body[:1000]}",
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
    scaledown_window=300,
    timeout=900,
)
@modal.concurrent(max_inputs=4)
class MedGemmaE4BCPU(_LlamaCpuMixin):
    model_key = "e4b-cpu"
    hf_repo = E4B_GGUF_REPO
    gguf_file = E4B_GGUF_FILE
    mmproj_file = MMPROJ_FILE
    model_label = "medgemma-2-E4B-it-Q4-CPU"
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
    memory=32768,
    image=cpu_llama_image,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    scaledown_window=300,
    timeout=1200,
)
@modal.concurrent(max_inputs=2)
class MedGemma26BCPU(_LlamaCpuMixin):
    model_key = "26b-cpu"
    hf_repo = MOE_GGUF_REPO
    gguf_file = MOE_GGUF_FILE
    mmproj_file = MMPROJ_FILE
    model_label = "medgemma-2-26B-A4B-it-Q4-CPU"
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


SESSION_COOKIE = "medgemma_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600
MAX_IMAGE_DIM = 1536

DEFAULT_SYSTEM_PROMPT = (
    "Ты — Парацельс, специализированный медицинский AI-ассистент. "
    "Отвечай на русском языке, структурированно, ясно и клинически точно. "
    "Анализируй текст, лабораторные показатели, медицинские изображения (включая рентген, КТ, МРТ, дерматологию, гистологию) и аудиозаписи. "
    "Всегда указывай ограничения анализа и напоминай, что итоговое решение принимает лечащий врач."
)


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
    image=web_image,
    cpu=2,
    memory=2048,
    scaledown_window=300,
    timeout=600,
    secrets=[auth_secret],
)
@modal.asgi_app()
def web_app():
    from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(title="Парацельс Studio")
    static_dir = Path("/app/static")

    def require_auth(request: Request) -> None:
        secret_key = os.environ["SESSION_SECRET"]
        if not _verify_session(request.cookies.get(SESSION_COOKIE), secret_key):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @api.get("/")
    async def index():
        return FileResponse(static_dir / "index.html", headers={"Cache-Control": "no-store"})

    @api.get("/api/auth/status")
    async def auth_status(request: Request):
        secret_key = os.environ["SESSION_SECRET"]
        return {"authenticated": _verify_session(request.cookies.get(SESSION_COOKIE), secret_key)}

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

    @api.post("/api/upload/audio")
    async def upload_audio(request: Request, file: UploadFile = File(...)):
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")

        suffix = Path(file.filename or "audio.webm").suffix or ".webm"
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

        b64 = base64.b64encode(wav_bytes).decode("ascii")
        return {
            "data_url": f"data:audio/wav;base64,{b64}",
            "duration_sec": duration_sec,
        }

    def _get_worker(model_key: str):
        if model_key == "26b-cpu":
            return MedGemma26BCPU()
        if model_key == "e4b-cpu":
            return MedGemmaE4BCPU()
        if model_key == "26b":
            return MedGemma26B()
        return MedGemmaE4B()

    @api.post("/api/warmup")
    async def warmup(request: Request):
        require_auth(request)
        body = await request.json()
        model_key = str(body.get("model", "e4b-cpu")).lower()
        if model_key not in ("e4b-cpu", "26b-cpu", "e4b", "26b"):
            model_key = "e4b-cpu"

        # If a warmup call is already active and recent, return it instead of spawning another
        try:
            existing = warmup_dict.get(model_key)
        except Exception:
            existing = None

        if existing and existing.get("state") == "warming":
            age = time.time() - float(existing.get("updated_at") or 0)
            if age < 900:
                return existing

        _set_warmup_status(
            model_key,
            "warming",
            4,
            "Пробуждение ассистента...",
            "Подготовка ресурсов",
        )
        worker = _get_worker(model_key)
        call = worker.health.spawn()
        _set_warmup_status(
            model_key,
            "warming",
            6,
            "Пробуждение ассистента...",
            "Ожидание старта ассистента",
            call_id=call.object_id,
        )
        return warmup_dict.get(model_key) or {
            "model": model_key,
            "state": "warming",
            "progress": 6,
            "stage": "Пробуждение ассистента...",
            "detail": "",
            "call_id": call.object_id,
        }

    @api.get("/api/warmup/status")
    async def warmup_status(request: Request, model: str = "e4b-cpu"):
        require_auth(request)
        model_key = model.lower()
        try:
            data = dict(warmup_dict.get(model_key) or {})
        except Exception:
            data = {}

        if not data:
            return {
                "model": model_key,
                "state": "idle",
                "progress": 0,
                "stage": "Ассистент в ожидании",
                "detail": "",
            }

        call_id = data.get("call_id")
        if data.get("state") == "warming" and call_id:
            try:
                fc = modal.FunctionCall.from_id(call_id)
                info = fc.get(timeout=0)
                gpu_name = info.get("gpu", "Ассистент") if isinstance(info, dict) else "Ассистент"
                _set_warmup_status(
                    model_key,
                    "ready",
                    100,
                    "Ассистент готов",
                    "",
                    gpu=gpu_name,
                )
                return dict(warmup_dict.get(model_key) or {"state": "ready", "progress": 100, "gpu": gpu_name})
            except TimeoutError:
                # Still running
                pass
            except Exception as exc:
                _set_warmup_status(
                    model_key,
                    "error",
                    data.get("progress", 0),
                    "Ошибка запуска",
                    str(exc)[:240],
                )
                return dict(warmup_dict.get(model_key) or {"state": "error", "progress": 0, "stage": "Ошибка запуска"})

        return data

    @api.post("/api/chat/stream")
    async def chat_stream(request: Request):
        require_auth(request)
        body = await request.json()
        model_key = str(body.get("model", "e4b-cpu")).lower()
        enable_thinking = bool(body.get("enable_thinking", True))
        temperature = float(body.get("temperature", 0.3))
        max_tokens = int(body.get("max_tokens", 2048))
        system_prompt = DEFAULT_SYSTEM_PROMPT.strip()
        raw_messages = body.get("messages") or []

        oai_messages: list[dict[str, Any]] = []
        if system_prompt:
            oai_messages.append({"role": "system", "content": system_prompt})

        for msg in raw_messages:
            role = msg.get("role", "user")
            if role == "assistant":
                oai_messages.append({"role": "assistant", "content": str(msg.get("text", ""))})
                continue

            parts: list[dict[str, Any]] = []
            for img_url in msg.get("images") or []:
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
            if model_key == "e4b":
                for aud_url in msg.get("audios") or []:
                    parts.append({"type": "audio_url", "audio_url": {"url": aud_url}})
            text_val = str(msg.get("text", "")).strip()
            if text_val:
                parts.append({"type": "text", "text": text_val})

            if len(parts) == 1 and parts[0]["type"] == "text":
                oai_messages.append({"role": "user", "content": text_val})
            elif parts:
                oai_messages.append({"role": "user", "content": parts})

        payload = {
            "messages": oai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

        if model_key == "26b-cpu":
            worker = MedGemma26BCPU()
            conn_text = "Загрузка базы знаний..."
        elif model_key == "e4b-cpu":
            worker = MedGemmaE4BCPU()
            conn_text = "Загрузка базы знаний..."
        elif model_key == "26b":
            worker = MedGemma26B()
            conn_text = "Загрузка базы знаний..."
        else:
            worker = MedGemmaE4B()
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
                return "Ожидание ответа модели..."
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
                        kind, val = out_q.get(timeout=1.5)
                    except queue.Empty:
                        try:
                            info = warmup_dict.get(model_key)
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

    api.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    return api
