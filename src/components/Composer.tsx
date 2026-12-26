import { useCallback, useEffect, useRef, useState, type ChangeEvent, type KeyboardEvent } from 'react';
import {
  AudioLines,
  Brain,
  Check,
  ChevronDown,
  Cpu,
  FileAudio,
  ImagePlus,
  Loader2,
  Mic,
  MicOff,
  Send,
  Square,
  X,
} from 'lucide-react';
import { MODEL_OPTIONS, resolveModelOption } from '../data/specialties';
import { transcribePcmWithBrowserWhisper } from '../services/browserWhisper';
import {
  listAudioInputDevices,
  startPcmRecording,
  type ActivePcmSession,
  type AudioInputDeviceOption,
  type LiveMicMetrics,
} from '../services/pcmRecorder';
import {
  transcribeMedicalAudio,
  uploadMedicalAudio,
  uploadMedicalImage,
} from '../services/paracelsusApi';
import type { AudioAttachment, ImageAttachment, ModelKey, WarmupStatus } from '../types';

const STORAGE_MIC_DEVICE_KEY = 'paracelsus_mic_device_v1';

function loadSavedMicDeviceId(): string {
  try {
    return localStorage.getItem(STORAGE_MIC_DEVICE_KEY) || '';
  } catch {
    return '';
  }
}

function saveMicDeviceId(id: string): void {
  try {
    if (id) {
      localStorage.setItem(STORAGE_MIC_DEVICE_KEY, id);
    } else {
      localStorage.removeItem(STORAGE_MIC_DEVICE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

function formatDuration(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Не удалось прочитать аудиозапись'));
    reader.readAsDataURL(blob);
  });
}

function levelToBarPercent(peak: number): number {
  if (peak <= 0.0002) return 2;
  // Logarithmic visual curve so quiet speech (0.002-0.02) still moves the meter visibly
  const db = 20 * Math.log10(Math.min(1, peak));
  const norm = Math.max(0, Math.min(1, (db + 64) / 60));
  return Math.max(4, Math.round(norm * 100));
}

interface ComposerProps {
  modelKey: ModelKey;
  enableThinking: boolean;
  backendConnected: boolean;
  gpuEnabled?: boolean;
  warmupStatus?: WarmupStatus | null;
  isStreaming: boolean;
  placeholder?: string;
  onChangeModel: (model: ModelKey) => void;
  onToggleThinking: () => void;
  onSend: (payload: {
    text: string;
    images: ImageAttachment[];
    audios: AudioAttachment[];
  }) => void;
  onStop: () => void;
}

export function Composer({
  modelKey,
  enableThinking,
  backendConnected,
  gpuEnabled = false,
  warmupStatus = null,
  isStreaming,
  placeholder = 'Опишите симптомы, вставьте результаты анализов или прикрепите снимок (DICOM, PNG, JPG)...',
  onChangeModel,
  onToggleThinking,
  onSend,
  onStop,
}: ComposerProps) {
  const [text, setText] = useState('');
  const [images, setImages] = useState<ImageAttachment[]>([]);
  const [audios, setAudios] = useState<AudioAttachment[]>([]);
  const [uploading, setUploading] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [transcribeStatus, setTranscribeStatus] = useState('Расшифровка речи...');
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [recordingMode, setRecordingMode] = useState<'dictation' | 'audio' | null>(null);
  const recording = recordingMode !== null;
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [liveMetrics, setLiveMetrics] = useState<LiveMicMetrics>({ peak: 0, rms: 0, maxPeak: 0 });
  const [activeMicLabel, setActiveMicLabel] = useState('');
  const [activeTrackMuted, setActiveTrackMuted] = useState(false);

  const [micDevices, setMicDevices] = useState<AudioInputDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>(loadSavedMicDeviceId);
  const [micPickerOpen, setMicPickerOpen] = useState(false);
  const [modelPickerOpen, setModelPickerOpen] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const modelPickerRef = useRef<HTMLDivElement>(null);
  const pcmSessionRef = useRef<ActivePcmSession | null>(null);
  const timerRef = useRef<number | null>(null);

  const resolvedModels = MODEL_OPTIONS.map((opt) =>
    resolveModelOption(
      opt,
      gpuEnabled,
      opt.key === modelKey && warmupStatus?.model === opt.key ? warmupStatus.gpu : undefined,
    ),
  );
  const selectedModel = resolvedModels.find((m) => m.key === modelKey) || resolvedModels[0];
  const nativeAudioSupported = selectedModel.supportsAudio && (!backendConnected || gpuEnabled);
  const isBusy = uploading || transcribing;
  const canSend =
    (text.trim().length > 0 || images.length > 0 || (nativeAudioSupported && audios.length > 0)) &&
    !isBusy &&
    !recording;

  useEffect(() => {
    if (!modelPickerOpen) return;
    const handleOutsideClick = (e: MouseEvent) => {
      if (modelPickerRef.current && !modelPickerRef.current.contains(e.target as Node)) {
        setModelPickerOpen(false);
      }
    };
    const handleEsc = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') setModelPickerOpen(false);
    };
    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [modelPickerOpen]);

  useEffect(() => {
    if (!nativeAudioSupported) {
      if (audios.length > 0) {
        setAudios([]);
      }
      if (recordingMode === 'audio') {
        if (timerRef.current) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        pcmSessionRef.current?.cancel().catch(() => {});
        pcmSessionRef.current = null;
        setRecordingMode(null);
      }
    }
  }, [nativeAudioSupported, audios.length, recordingMode]);

  const refreshDevices = useCallback(async () => {
    const list = await listAudioInputDevices();
    setMicDevices(list);
    return list;
  }, []);

  useEffect(() => {
    refreshDevices();
    const md = navigator?.mediaDevices;
    if (!md || typeof md.addEventListener !== 'function') return;
    const onChange = () => {
      refreshDevices();
    };
    md.addEventListener('devicechange', onChange);
    return () => {
      md.removeEventListener('devicechange', onChange);
    };
  }, [refreshDevices]);

  const stopTimer = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const appendRecognizedText = (spoken: string) => {
    const clean = spoken.trim();
    if (!clean) return;
    setText((prev) => {
      const base = prev.trimEnd();
      return base ? `${base} ${clean}` : clean;
    });
    textareaRef.current?.focus();
  };

  useEffect(() => {
    return () => {
      stopTimer();
      const session = pcmSessionRef.current;
      pcmSessionRef.current = null;
      if (session) {
        session.cancel().catch(() => {});
      }
    };
  }, []);

  const handleSelectMicDevice = (nextDeviceId: string) => {
    setSelectedDeviceId(nextDeviceId);
    saveMicDeviceId(nextDeviceId);
    setUploadError(null);
  };

  const handleSend = () => {
    if (!canSend || isStreaming) return;
    onSend({
      text: text.trim(),
      images,
      audios,
    });
    setText('');
    setImages([]);
    setAudios([]);
    setUploadError(null);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleImageChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    if (!files.length) return;
    setUploading(true);
    setUploadError(null);
    try {
      const remaining = Math.max(0, 4 - images.length);
      const batch = files.slice(0, remaining);
      const uploaded = await Promise.all(
        batch.map((f) => uploadMedicalImage(f, backendConnected)),
      );
      setImages((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setUploadError((err as Error).message || 'Не удалось обработать изображение');
    } finally {
      setUploading(false);
    }
  };

  const handleAudioChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    if (!files.length || !nativeAudioSupported) return;
    setUploading(true);
    setUploadError(null);
    try {
      const remaining = Math.max(0, 2 - audios.length);
      const batch = files.slice(0, remaining);
      const uploaded = await Promise.all(
        batch.map((f) => uploadMedicalAudio(f, backendConnected)),
      );
      setAudios((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setUploadError((err as Error).message || 'Не удалось обработать аудиофайл');
    } finally {
      setUploading(false);
    }
  };

  const finishRecording = async (mode: 'dictation' | 'audio') => {
    stopTimer();
    setRecordingMode(null);

    const session = pcmSessionRef.current;
    pcmSessionRef.current = null;
    if (!session) return;

    if (mode === 'audio') {
      setUploading(true);
    } else {
      setTranscribing(true);
      setTranscribeStatus('Подготовка аудиосигнала...');
    }
    setUploadError(null);

    try {
      const rec = await session.stop();
      setActiveTrackMuted(rec.trackMuted);

      if (rec.durationSec < 0.35 || rec.samples16k.length < 4000) {
        setUploadError(
          mode === 'audio'
            ? 'Запись звука слишком короткая. Запишите хотя бы 1–2 секунды.'
            : 'Запись слишком короткая. Говорите хотя бы 1–2 секунды.',
        );
        return;
      }

      if (rec.peak < 0.0004) {
        setMicPickerOpen(true);
        await refreshDevices();
        const muteNote = rec.trackMuted ? ' Микрофон выключен (muted) в системе.' : '';
        setUploadError(
          `С микрофона «${rec.deviceLabel}» пришла тишина (peak ${rec.peak.toFixed(4)}, RMS ${rec.rms.toFixed(4)}).${muteNote} Выберите другой микрофон выше и попробуйте снова.`,
        );
        return;
      }

      if (mode === 'audio') {
        const dataUrl = await blobToDataUrl(rec.wavBlob);
        const stamp = new Date().toLocaleTimeString('ru-RU', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        });
        const clip: AudioAttachment = {
          id: crypto.randomUUID(),
          name: `Запись ${stamp}.wav`,
          dataUrl,
          durationSec: Number(rec.durationSec.toFixed(1)),
        };
        setAudios((prev) => [...prev, clip].slice(0, 2));
        return;
      }

      let recognized = '';
      if (backendConnected) {
        setTranscribeStatus('Расшифровка речи...');
        try {
          const wavFile = new File([rec.wavBlob], `диктовка_${Date.now()}.wav`, {
            type: 'audio/wav',
          });
          const res = await transcribeMedicalAudio(wavFile);
          if (!res.endpointMissing) {
            recognized = res.text;
          }
        } catch {
          // Smooth fallback to direct-PCM in-browser Whisper
        }
      }

      if (!recognized) {
        recognized = await transcribePcmWithBrowserWhisper(
          rec.samples16k,
          { deviceLabel: rec.deviceLabel, trackMuted: rec.trackMuted },
          (label) => setTranscribeStatus(label),
        );
      }

      if (recognized) {
        appendRecognizedText(recognized);
      } else {
        setMicPickerOpen(true);
        setUploadError(
          `Речь не распознана (микрофон «${rec.deviceLabel}», peak ${rec.peak.toFixed(4)}, RMS ${rec.rms.toFixed(4)}). Попробуйте говорить чётче или выбрать другой микрофон.`,
        );
      }
    } catch (err) {
      setMicPickerOpen(true);
      setUploadError(
        (err as Error).message ||
          (mode === 'audio' ? 'Не удалось сохранить аудиозапись.' : 'Не удалось расшифровать запись.'),
      );
    } finally {
      setUploading(false);
      setTranscribing(false);
    }
  };

  const toggleRecording = async (mode: 'dictation' | 'audio') => {
    if (recordingMode) {
      if (recordingMode === mode) {
        await finishRecording(mode);
      }
      return;
    }

    if (mode === 'audio' && (!nativeAudioSupported || audios.length >= 2)) {
      return;
    }

    setUploadError(null);

    if (typeof window !== 'undefined' && !window.isSecureContext) {
      setUploadError('Запись с микрофона работает только по защищённому соединению HTTPS.');
      return;
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      setUploadError(
        'Браузер не предоставляет доступ к микрофону. Используйте современный Chrome, Edge, Firefox или Safari.',
      );
      return;
    }

    try {
      setLiveMetrics({ peak: 0, rms: 0, maxPeak: 0 });
      const session = await startPcmRecording({
        deviceId: selectedDeviceId || undefined,
        onLevel: (metrics) => setLiveMetrics(metrics),
      });

      pcmSessionRef.current = session;
      setActiveMicLabel(session.deviceLabel);
      setActiveTrackMuted(session.isTrackMuted());
      setRecordSeconds(0);
      stopTimer();
      timerRef.current = window.setInterval(() => {
        setRecordSeconds((s) => s + 1);
        if (pcmSessionRef.current) {
          setActiveTrackMuted(pcmSessionRef.current.isTrackMuted());
        }
      }, 1000);
      setRecordingMode(mode);

      // Permission is now granted — refresh device list so full OS microphone names appear
      const list = await refreshDevices();
      if (!selectedDeviceId && session.deviceId && list.some((d) => d.deviceId === session.deviceId)) {
        setSelectedDeviceId(session.deviceId);
      }
    } catch (err) {
      const name = (err as DOMException)?.name || '';
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        setUploadError('Доступ к микрофону запрещён. Разрешите микрофон в адресной строке браузера.');
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        setUploadError('Микрофон не обнаружен. Подключите микрофон и повторите попытку.');
      } else {
        setUploadError(
          (err as Error).message || 'Не удалось получить доступ к микрофону. Проверьте настройки браузера.',
        );
      }
    }
  };

  const handleOpenMicPicker = async () => {
    const next = !micPickerOpen;
    setMicPickerOpen(next);
    if (next) {
      await refreshDevices();
    }
  };

  return (
    <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 sm:px-8 pt-3 pb-3.5 shrink-0">
      <div className="max-w-[920px] mx-auto">
        {/* Attachment Previews */}
        {(images.length > 0 || audios.length > 0) && (
          <div className="mb-2.5 flex flex-wrap gap-2">
            {images.map((img) => (
              <div
                key={img.id}
                className="relative flex items-center gap-2 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-1.5 pr-7 max-w-[220px]"
              >
                <img
                  src={img.dataUrl}
                  alt={img.name}
                  referrerPolicy="no-referrer"
                  className="w-10 h-10 rounded-lg object-cover bg-[#0F2430] shrink-0"
                />
                <div className="min-w-0">
                  <div className="text-[12px] font-medium text-[var(--text-primary)] truncate">
                    {img.name}
                  </div>
                  <div className="text-[11px] font-mono text-[var(--text-muted)] truncate">
                    {img.dicomMeta
                      ? `DICOM · ${img.dicomMeta.modality}`
                      : img.width && img.height
                        ? `${img.width}×${img.height}`
                        : 'Изображение'}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setImages((prev) => prev.filter((item) => item.id !== img.id))}
                  aria-label={`Удалить ${img.name}`}
                  className="absolute right-1.5 top-1.5 w-5 h-5 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}

            {audios.map((aud) => (
              <div
                key={aud.id}
                className="relative flex flex-col gap-1.5 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl px-2.5 py-2 pr-7 max-w-[270px]"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <FileAudio className="w-4 h-4 text-[var(--accent)] shrink-0" strokeWidth={1.75} />
                  <div className="min-w-0">
                    <div className="text-[12px] font-medium text-[var(--text-primary)] truncate">
                      {aud.name}
                    </div>
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">
                      {aud.durationSec != null ? `${aud.durationSec} с` : 'Аудио'}
                    </div>
                  </div>
                </div>
                <audio
                  controls
                  preload="metadata"
                  src={aud.dataUrl}
                  className="h-7 w-[220px] max-w-full"
                />
                <button
                  type="button"
                  onClick={() => setAudios((prev) => prev.filter((item) => item.id !== aud.id))}
                  aria-label={`Удалить ${aud.name}`}
                  className="absolute right-1.5 top-1.5 w-5 h-5 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}

        {/* Microphone Selector Drawer (shown on demand or after silence warning) */}
        {micPickerOpen && (
          <div className="mb-2 flex flex-wrap items-center gap-2 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-3 py-2 text-[12px]">
            <label
              htmlFor="paracelsus-mic-select"
              className="flex items-center gap-1.5 text-[var(--text-secondary)] font-medium shrink-0"
            >
              <Mic className="w-3.5 h-3.5 text-[var(--accent)]" strokeWidth={1.75} />
              <span>Микрофон:</span>
            </label>
            <select
              id="paracelsus-mic-select"
              value={selectedDeviceId}
              disabled={recording || transcribing}
              onChange={(e) => handleSelectMicDevice(e.target.value)}
              className="flex-1 min-w-[180px] h-7 px-2 rounded-lg bg-[var(--bg-muted-panel)] border border-[var(--border-subtle)] text-[12px] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)] disabled:opacity-55"
            >
              <option value="">По умолчанию (система / браузер)</option>
              {micDevices.map((d) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => setMicPickerOpen(false)}
              aria-label="Скрыть выбор микрофона"
              className="w-6 h-6 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Live PCM Recording Telemetry: duration, visual meter, real peak/RMS, active mic */}
        {recording && (
          <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-[var(--accent-soft-text)]">
            <span className="font-medium text-[var(--text-primary)]">
              {recordingMode === 'audio' ? 'Запись звука (WAV)' : 'Диктовка'}
            </span>
            <span className="font-mono tabular-nums font-semibold">
              {formatDuration(recordSeconds)}
            </span>
            <span
              aria-hidden="true"
              className="w-24 h-1.5 rounded-full bg-[var(--border-subtle)] overflow-hidden shrink-0"
            >
              <span
                className="block h-full bg-[var(--accent)] transition-[width] duration-75"
                style={{ width: `${levelToBarPercent(liveMetrics.peak)}%` }}
              />
            </span>
            <span className="font-mono tabular-nums text-[11.5px] text-[var(--text-secondary)]">
              peak {liveMetrics.peak.toFixed(4)} · max {liveMetrics.maxPeak.toFixed(4)} · RMS{' '}
              {liveMetrics.rms.toFixed(4)}
            </span>
            {activeMicLabel && (
              <span className="text-[11.5px] text-[var(--text-muted)] truncate max-w-[240px]">
                · {activeMicLabel}
              </span>
            )}
            {activeTrackMuted && (
              <span className="inline-flex items-center gap-1 text-[11.5px] font-medium text-[var(--danger-text)]">
                <MicOff className="w-3.5 h-3.5" />
                <span>Микрофон отключён (mute)</span>
              </span>
            )}
          </div>
        )}

        {transcribing && (
          <div className="mb-2 flex items-center gap-2 text-[12.5px] text-[var(--accent-soft-text)]">
            <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
            <span>{transcribeStatus}</span>
          </div>
        )}

        {uploadError && (
          <div role="alert" className="mb-2 text-[12.5px] text-[var(--danger-text)] leading-snug">
            {uploadError}
          </div>
        )}

        {/* Clinical Composer Box */}
        <div className="bg-[var(--bg-surface)] border border-[var(--border-strong)] focus-within:border-[var(--accent)] focus-within:ring-2 focus-within:ring-[var(--accent-ring)] rounded-2xl p-2.5 transition-all">
          <textarea
            ref={textareaRef}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={2}
            placeholder={placeholder}
            aria-label="Текст клинического запроса"
            className="w-full resize-none bg-transparent px-2 py-1 text-[14.5px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-placeholder)] focus:outline-none max-h-40"
          />

          <div className="mt-1.5 pt-2 border-t border-[var(--border-soft)] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1 flex-wrap">
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*,.dcm"
                multiple
                onChange={handleImageChange}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => imageInputRef.current?.click()}
                disabled={isBusy || images.length >= 4}
                title="Прикрепить снимок, фото или DICOM (.dcm)"
                className="h-9 px-2.5 rounded-lg text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45 flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer"
              >
                <ImagePlus className="w-4 h-4 text-[var(--accent)]" strokeWidth={1.75} />
                <span className="hidden sm:inline">Снимок / DICOM</span>
              </button>

              {nativeAudioSupported && (
                <>
                  <input
                    ref={audioInputRef}
                    type="file"
                    accept="audio/*"
                    onChange={handleAudioChange}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => audioInputRef.current?.click()}
                    disabled={isBusy || recording || audios.length >= 2}
                    title="Загрузить аудиофайл (кашель, хрипы, дыхание)"
                    className="h-9 px-2.5 rounded-lg text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40 flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer"
                  >
                    <FileAudio className="w-4 h-4 text-[var(--accent)]" strokeWidth={1.75} />
                    <span className="hidden sm:inline">Аудио</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => toggleRecording('audio')}
                    disabled={
                      isBusy ||
                      recordingMode === 'dictation' ||
                      (recordingMode !== 'audio' && audios.length >= 2)
                    }
                    title={
                      recordingMode === 'audio'
                        ? 'Остановить запись и прикрепить аудио для анализа'
                        : 'Записать звук с микрофона напрямую для анализа (кашель, хрипы, дыхание)'
                    }
                    className={`h-9 px-2.5 rounded-lg text-[12.5px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors disabled:opacity-40 cursor-pointer ${
                      recordingMode === 'audio'
                        ? 'bg-[var(--danger-bg)] text-[var(--danger-text)]'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'
                    }`}
                  >
                    <AudioLines
                      className={`w-4 h-4 ${recordingMode === 'audio' ? '' : 'text-[var(--accent)]'}`}
                      strokeWidth={1.75}
                    />
                    <span className="hidden md:inline">
                      {recordingMode === 'audio' ? 'Стоп' : 'Запись звука'}
                    </span>
                  </button>
                </>
              )}

              {/* Dictation + compact Microphone device selector */}
              <div className="inline-flex items-center rounded-lg">
                <button
                  type="button"
                  onClick={() => toggleRecording('dictation')}
                  disabled={isBusy || recordingMode === 'audio'}
                  title={
                    recordingMode === 'dictation'
                      ? 'Остановить запись и расшифровать речь'
                      : 'Голосовая диктовка (прямая PCM-запись и перевод в текст)'
                  }
                  className={`h-9 px-2.5 rounded-l-lg text-[12.5px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors disabled:opacity-40 cursor-pointer ${
                    recordingMode === 'dictation'
                      ? 'bg-[var(--danger-bg)] text-[var(--danger-text)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'
                  }`}
                >
                  {transcribing ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Mic className="w-4 h-4" strokeWidth={1.75} />
                  )}
                  <span className="hidden md:inline">
                    {recordingMode === 'dictation'
                      ? 'Стоп'
                      : transcribing
                        ? 'Расшифровка...'
                        : 'Диктовка'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={handleOpenMicPicker}
                  disabled={isBusy}
                  aria-expanded={micPickerOpen}
                  aria-label="Выбрать микрофон"
                  title="Выбрать микрофон"
                  className={`h-9 px-1.5 rounded-r-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40 flex items-center justify-center transition-colors cursor-pointer ${
                    micPickerOpen ? 'bg-[var(--bg-subtle)] text-[var(--text-primary)]' : ''
                  }`}
                >
                  <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} />
                </button>
              </div>

              <span
                aria-hidden="true"
                className="hidden sm:inline-block h-4 w-px bg-[var(--border-subtle)] mx-0.5"
              />

              <button
                type="button"
                aria-pressed={enableThinking}
                onClick={onToggleThinking}
                title={
                  enableThinking
                    ? 'Клиническое рассуждение включено — пошаговый анализ перед ответом'
                    : 'Клиническое рассуждение выключено — быстрый прямой ответ'
                }
                className={`h-9 px-2.5 rounded-lg text-[12.5px] font-medium flex items-center gap-1.5 whitespace-nowrap border transition-colors cursor-pointer ${
                  enableThinking
                    ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent-soft-text)]'
                    : 'bg-transparent border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'
                }`}
              >
                <Brain className="w-4 h-4 shrink-0" strokeWidth={1.75} />
                <span className="hidden sm:inline">Клиническое рассуждение</span>
                <span className="sm:hidden">Рассуждение</span>
              </button>
            </div>

            <div className="flex items-center gap-1.5 shrink-0 ml-auto">
              {/* Inline Model / Mode Selector */}
              <div ref={modelPickerRef} className="relative">
                <button
                  type="button"
                  onClick={() => setModelPickerOpen((v) => !v)}
                  aria-haspopup="listbox"
                  aria-expanded={modelPickerOpen}
                  aria-label={`Режим Парацельс: ${selectedModel.label}`}
                  title={`${selectedModel.label} · ${selectedModel.compute}`}
                  className={`h-9 px-2.5 rounded-xl border text-[12.5px] font-medium flex items-center gap-1.5 max-w-[205px] sm:max-w-[240px] transition-colors cursor-pointer ${
                    modelPickerOpen
                      ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent-soft-text)]'
                      : 'bg-[var(--bg-muted-panel)] border-[var(--border-subtle)] hover:border-[var(--border-strong)] text-[var(--text-primary)]'
                  }`}
                >
                  <Cpu className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" strokeWidth={1.75} />
                  <span className="truncate">{selectedModel.shortLabel}</span>
                  <ChevronDown
                    className={`w-3.5 h-3.5 text-[var(--text-muted)] shrink-0 transition-transform ${
                      modelPickerOpen ? 'rotate-180' : ''
                    }`}
                    strokeWidth={1.75}
                  />
                </button>

                {modelPickerOpen && (
                  <div
                    role="listbox"
                    aria-label="Выбор режима Парацельс"
                    className="absolute right-0 bottom-full mb-2 w-[300px] sm:w-[320px] rounded-xl bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-xl p-1.5 z-40 space-y-0.5"
                  >
                    <div className="px-2.5 py-1.5 text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                      Режим Парацельс
                    </div>
                    {resolvedModels.map((opt) => {
                      const active = opt.key === modelKey;
                      return (
                        <button
                          key={opt.key}
                          type="button"
                          role="option"
                          aria-selected={active}
                          onClick={() => {
                            onChangeModel(opt.key);
                            setModelPickerOpen(false);
                          }}
                          className={`w-full text-left px-2.5 py-2 rounded-lg transition-colors flex items-start justify-between gap-2 cursor-pointer ${
                            active
                              ? 'bg-[var(--accent-soft)] text-[var(--accent-soft-text)]'
                              : 'hover:bg-[var(--bg-subtle)] text-[var(--text-primary)]'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="text-[13px] font-semibold leading-snug">
                              {opt.label}
                            </div>
                            <div className="text-[11px] font-mono text-[var(--text-muted)] mt-0.5">
                              {opt.compute}
                            </div>
                            <div className="text-[11.5px] text-[var(--text-secondary)] leading-snug mt-0.5">
                              {opt.description}
                            </div>
                          </div>
                          {active && (
                            <Check
                              className="w-4 h-4 text-[var(--accent)] shrink-0 mt-0.5"
                              strokeWidth={2}
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={onStop}
                  className="h-9 px-4 rounded-xl bg-[var(--text-primary)] text-[var(--bg-surface)] text-[13px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-opacity hover:opacity-90 cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  <span>Остановить</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleSend}
                  disabled={!canSend}
                  className="h-9 px-4 rounded-xl bg-[var(--accent)] hover:bg-[var(--accent-hover)] disabled:opacity-45 text-[var(--accent-contrast)] text-[13px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer"
                >
                  <Send className="w-3.5 h-3.5" strokeWidth={2} />
                  <span>
                    {uploading ? 'Загрузка...' : transcribing ? 'Расшифровка...' : 'Отправить'}
                  </span>
                </button>
              )}
            </div>
          </div>
        </div>

        <p className="mt-2 text-center text-[11.5px] text-[var(--text-muted)]">
          Парацельс предоставляет справочный клинический анализ · Итоговое решение принимает лечащий
          врач
        </p>
      </div>
    </div>
  );
}
