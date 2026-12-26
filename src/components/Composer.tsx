import { useEffect, useRef, useState, type ChangeEvent, type KeyboardEvent } from 'react';
import { Brain, FileAudio, ImagePlus, Loader2, Mic, Send, Square, X } from 'lucide-react';
import { MODEL_OPTIONS } from '../data/specialties';
import { transcribeWithBrowserWhisper } from '../services/browserWhisper';
import {
  transcribeMedicalAudio,
  uploadMedicalAudio,
  uploadMedicalImage,
} from '../services/paracelsusApi';
import type { AudioAttachment, ImageAttachment, ModelKey } from '../types';

function pickSupportedRecorderMime(): { mimeType: string; ext: string } {
  if (typeof MediaRecorder === 'undefined') {
    return { mimeType: '', ext: 'webm' };
  }
  const candidates: Array<{ mimeType: string; ext: string }> = [
    { mimeType: 'audio/webm;codecs=opus', ext: 'webm' },
    { mimeType: 'audio/webm', ext: 'webm' },
    { mimeType: 'audio/mp4', ext: 'mp4' },
    { mimeType: 'audio/ogg;codecs=opus', ext: 'ogg' },
    { mimeType: 'audio/ogg', ext: 'ogg' },
  ];
  for (const c of candidates) {
    if (
      typeof MediaRecorder.isTypeSupported === 'function' &&
      MediaRecorder.isTypeSupported(c.mimeType)
    ) {
      return c;
    }
  }
  return { mimeType: '', ext: 'webm' };
}

function formatDuration(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

interface ComposerProps {
  modelKey: ModelKey;
  enableThinking: boolean;
  backendConnected: boolean;
  gpuEnabled?: boolean;
  isStreaming: boolean;
  placeholder?: string;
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
  isStreaming,
  placeholder = 'Опишите симптомы, вставьте результаты анализов или прикрепите снимок (DICOM, PNG, JPG)...',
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
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const timerRef = useRef<number | null>(null);
  const meterRafRef = useRef<number | null>(null);
  const meterCtxRef = useRef<AudioContext | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);

  const selectedModel = MODEL_OPTIONS.find((m) => m.key === modelKey) || MODEL_OPTIONS[0];
  // Native raw audio attachments work only on the multimodal GPU worker when GPU is enabled
  const nativeAudioSupported = selectedModel.supportsAudio && (!backendConnected || gpuEnabled);
  const isBusy = uploading || transcribing;
  const canSend =
    (text.trim().length > 0 || images.length > 0 || audios.length > 0) &&
    !isBusy &&
    !recording;

  const stopTimer = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const stopMicMeter = () => {
    if (meterRafRef.current !== null) {
      window.cancelAnimationFrame(meterRafRef.current);
      meterRafRef.current = null;
    }
    if (meterCtxRef.current) {
      meterCtxRef.current.close().catch(() => {});
      meterCtxRef.current = null;
    }
    setMicLevel(0);
  };

  const startMicMeter = (stream: MediaStream) => {
    stopMicMeter();
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    try {
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      meterCtxRef.current = ctx;
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteTimeDomainData(buf);
        let peak = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = Math.abs(buf[i] - 128) / 128;
          if (v > peak) peak = v;
        }
        setMicLevel(Math.min(1, peak * 2.2));
        meterRafRef.current = window.requestAnimationFrame(tick);
      };
      meterRafRef.current = window.requestAnimationFrame(tick);
    } catch {
      // meter is purely informational
    }
  };

  const releaseMicStream = () => {
    stopMicMeter();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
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
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          // ignore cleanup error
        }
      }
      releaseMicStream();
    };
  }, []);

  const transcribeBlobAuto = async (blob: Blob, file: File): Promise<string> => {
    if (backendConnected) {
      setTranscribeStatus('Расшифровка речи...');
      try {
        const res = await transcribeMedicalAudio(file);
        if (!res.endpointMissing) {
          return res.text;
        }
      } catch {
        // Fall back smoothly to in-browser Whisper if server STT fails
      }
    }
    return transcribeWithBrowserWhisper(blob, (label) => setTranscribeStatus(label));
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
    if (!files.length) return;
    setUploading(true);
    setUploadError(null);
    try {
      const remaining = Math.max(0, 2 - audios.length);
      const batch = files.slice(0, remaining);
      if (!nativeAudioSupported) {
        setTranscribing(true);
        for (const f of batch) {
          const recognized = await transcribeBlobAuto(f, f);
          if (recognized) {
            appendRecognizedText(recognized);
          } else {
            setUploadError('В аудиофайле не удалось распознать речь.');
          }
        }
      } else {
        const uploaded = await Promise.all(
          batch.map((f) => uploadMedicalAudio(f, backendConnected)),
        );
        for (const item of uploaded) {
          if (item.transcript && !nativeAudioSupported) {
            appendRecognizedText(item.transcript);
          } else {
            setAudios((prev) => [...prev, item]);
          }
        }
      }
    } catch (err) {
      setUploadError((err as Error).message || 'Не удалось обработать аудиофайл');
    } finally {
      setUploading(false);
      setTranscribing(false);
    }
  };

  const stopRecording = () => {
    stopTimer();
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        releaseMicStream();
      }
    } else {
      releaseMicStream();
    }
    setRecording(false);
  };

  const toggleRecording = async () => {
    if (recording) {
      stopRecording();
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

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      const name = (err as DOMException)?.name || '';
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        setUploadError('Доступ к микрофону запрещён. Разрешите микрофон в адресной строке браузера.');
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        setUploadError('Микрофон не обнаружен. Подключите микрофон и повторите попытку.');
      } else {
        setUploadError('Не удалось получить доступ к микрофону. Проверьте настройки браузера.');
      }
      return;
    }

    streamRef.current = stream;
    const { mimeType, ext } = pickSupportedRecorderMime();
    let recorder: MediaRecorder;
    try {
      recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    } catch {
      releaseMicStream();
      setUploadError('Не удалось инициализировать запись аудио в этом браузере.');
      return;
    }

    chunksRef.current = [];
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
    };
    recorder.onerror = () => {
      stopTimer();
      releaseMicStream();
      setRecording(false);
      setUploadError('Ошибка записи аудио. Попробуйте снова.');
    };
    recorder.onstop = async () => {
      stopTimer();
      releaseMicStream();
      mediaRecorderRef.current = null;

      const blobType = recorder.mimeType || mimeType || 'audio/webm';
      const blob = new Blob(chunksRef.current, { type: blobType });
      chunksRef.current = [];

      if (blob.size < 200) {
        setUploadError('Запись слишком короткая или пустая. Говорите хотя бы 1–2 секунды.');
        return;
      }

      const file = new File([blob], `диктовка_${Date.now()}.${ext}`, { type: blobType });
      setTranscribing(true);
      setTranscribeStatus('Расшифровка речи...');
      setUploadError(null);
      try {
        const recognized = await transcribeBlobAuto(blob, file);
        if (recognized) {
          appendRecognizedText(recognized);
        } else {
          setUploadError('Речь не распознана. Попробуйте говорить ближе к микрофону.');
        }
      } catch (err) {
        setUploadError((err as Error).message || 'Не удалось расшифровать запись.');
      } finally {
        setTranscribing(false);
      }
    };

    mediaRecorderRef.current = recorder;
    startMicMeter(stream);
    setRecordSeconds(0);
    stopTimer();
    timerRef.current = window.setInterval(() => {
      setRecordSeconds((s) => s + 1);
    }, 1000);
    recorder.start(250);
    setRecording(true);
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
                className="relative flex items-center gap-2 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl px-2.5 py-2 pr-7 max-w-[220px]"
              >
                <FileAudio className="w-4 h-4 text-[var(--accent)] shrink-0" strokeWidth={1.75} />
                <div className="min-w-0">
                  <div className="text-[12px] font-medium text-[var(--text-primary)] truncate">
                    {aud.name}
                  </div>
                  <div className="text-[11px] font-mono text-[var(--text-muted)]">
                    {aud.durationSec != null ? `${aud.durationSec} с` : 'Аудио'}
                  </div>
                </div>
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

        {/* Live Dictation / Transcription Status */}
        {recording && (
          <div className="mb-2 flex items-center gap-2.5 text-[12.5px] text-[var(--accent-soft-text)]">
            <span className="font-mono tabular-nums font-medium">{formatDuration(recordSeconds)}</span>
            <span
              aria-hidden="true"
              className="w-20 h-1.5 rounded-full bg-[var(--border-subtle)] overflow-hidden shrink-0"
            >
              <span
                className="block h-full bg-[var(--accent)] transition-[width] duration-75"
                style={{ width: `${Math.max(4, Math.round(micLevel * 100))}%` }}
              />
            </span>
            <span>Идёт запись — говорите и нажмите «Стоп»</span>
          </div>
        )}

        {transcribing && (
          <div className="mb-2 flex items-center gap-2 text-[12.5px] text-[var(--accent-soft-text)]">
            <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
            <span>{transcribeStatus}</span>
          </div>
        )}

        {uploadError && (
          <div role="alert" className="mb-2 text-[12.5px] text-[var(--danger-text)]">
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

          <div className="mt-1.5 pt-2 border-t border-[var(--border-soft)] flex items-center justify-between gap-2">
            <div className="flex items-center gap-1">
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
                disabled={isBusy || audios.length >= 2}
                title={
                  nativeAudioSupported
                    ? 'Загрузить аудиофайл'
                    : 'Загрузить аудиофайл и расшифровать речь в текст'
                }
                className="h-9 px-2.5 rounded-lg text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40 flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer"
              >
                <FileAudio className="w-4 h-4 text-[var(--accent)]" strokeWidth={1.75} />
                <span className="hidden sm:inline">Аудио</span>
              </button>

              <button
                type="button"
                onClick={toggleRecording}
                disabled={isBusy}
                title={
                  recording
                    ? 'Остановить запись и расшифровать речь'
                    : 'Голосовая диктовка (перевод речи в текст)'
                }
                className={`h-9 px-2.5 rounded-lg text-[12.5px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors disabled:opacity-40 cursor-pointer ${
                  recording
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
                  {recording ? 'Стоп' : transcribing ? 'Расшифровка...' : 'Диктовка'}
                </span>
              </button>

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
                <span>{uploading ? 'Загрузка...' : transcribing ? 'Расшифровка...' : 'Отправить'}</span>
              </button>
            )}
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
