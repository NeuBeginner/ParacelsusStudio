import { resampleLinear } from './pcmRecorder';

type ProgressInfo = {
  status?: string;
  progress?: number;
  file?: string;
};

type WhisperDtypeMap = {
  encoder_model: 'fp32' | 'fp16' | 'q8' | 'q4';
  decoder_model_merged: 'fp32' | 'fp16' | 'q8' | 'q4';
};

type AsrPipeline = (
  audio: Float32Array,
  options?: {
    language?: string;
    task?: string;
    chunk_length_s?: number;
    stride_length_s?: number;
    return_timestamps?: boolean;
  },
) => Promise<{ text?: string }>;

type TransformersModule = {
  pipeline: (
    task: string,
    model: string,
    options?: {
      dtype?: WhisperDtypeMap;
      progress_callback?: (info: ProgressInfo) => void;
    },
  ) => Promise<AsrPipeline>;
  env?: {
    allowLocalModels?: boolean;
  };
};

const TRANSFORMERS_CDN_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';
// Keep encoder at full fp32 precision to prevent q8 quantization hallucinations on Russian speech
const WHISPER_MODEL_ID = 'onnx-community/whisper-base';

// Only reject true digital silence; quiet real microphones (0.0004–0.004) are auto-amplified cleanly
const DIGITAL_SILENCE_PEAK = 0.0004;

let cachedTranscriberPromise: Promise<AsrPipeline> | null = null;
let lastProgressCb: ((label: string) => void) | null = null;

async function getBrowserTranscriber(onProgress?: (label: string) => void): Promise<AsrPipeline> {
  lastProgressCb = onProgress || null;
  if (cachedTranscriberPromise) {
    return cachedTranscriberPromise;
  }

  cachedTranscriberPromise = (async () => {
    lastProgressCb?.('Подключение модуля распознавания речи...');
    const mod = (await import(/* @vite-ignore */ TRANSFORMERS_CDN_URL)) as TransformersModule;

    if (mod.env) {
      mod.env.allowLocalModels = false;
    }

    const transcriber = await mod.pipeline('automatic-speech-recognition', WHISPER_MODEL_ID, {
      dtype: {
        encoder_model: 'fp32',
        decoder_model_merged: 'q8',
      },
      progress_callback: (info) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          lastProgressCb?.(`Загрузка модели речи: ${Math.round(info.progress)}%`);
        } else if (info.status === 'initiate') {
          lastProgressCb?.('Подготовка модели распознавания речи...');
        }
      },
    });

    return transcriber;
  })();

  try {
    return await cachedTranscriberPromise;
  } catch (err) {
    cachedTranscriberPromise = null;
    throw err;
  }
}

interface PreparedPcmStats {
  samples: Float32Array;
  durationSec: number;
  peak: number;
  rms: number;
}

function prepare16kPcm(rawSamples: Float32Array): PreparedPcmStats {
  const samples = new Float32Array(rawSamples);
  const len = samples.length;
  const durationSec = len / 16000;

  let mean = 0;
  for (let i = 0; i < len; i++) {
    mean += samples[i];
  }
  mean /= len || 1;

  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const v = samples[i] - mean;
    samples[i] = v;
    const abs = Math.abs(v);
    if (abs > peak) peak = abs;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / (len || 1));

  // Amplify quiet microphones cleanly so Whisper receives healthy speech dynamics
  if (peak >= DIGITAL_SILENCE_PEAK && peak < 0.45) {
    const gain = Math.min(45, 0.72 / peak);
    for (let i = 0; i < len; i++) {
      samples[i] = Math.max(-1, Math.min(1, samples[i] * gain));
    }
  }

  return { samples, durationSec, peak, rms };
}

async function decodeBlobTo16kMono(blob: Blob): Promise<PreparedPcmStats> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('Браузер не поддерживает декодирование аудио.');
  }

  const audioCtx = new AudioCtx();
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await audioCtx.decodeAudioData(arrayBuffer.slice(0));

    const numChannels = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);

    if (numChannels === 1) {
      mono.set(decoded.getChannelData(0));
    } else {
      const chEnergies: number[] = [];
      for (let ch = 0; ch < numChannels; ch++) {
        const data = decoded.getChannelData(ch);
        let sumSq = 0;
        for (let i = 0; i < len; i += 4) {
          sumSq += data[i] * data[i];
        }
        chEnergies.push(sumSq);
      }
      const maxEnergy = Math.max(...chEnergies, 0);
      const activeChannels: Float32Array[] = [];
      for (let ch = 0; ch < numChannels; ch++) {
        if (maxEnergy === 0 || chEnergies[ch] >= maxEnergy * 0.1) {
          activeChannels.push(decoded.getChannelData(ch));
        }
      }
      const denom = activeChannels.length || 1;
      for (const data of activeChannels) {
        for (let i = 0; i < len; i++) {
          mono[i] += data[i] / denom;
        }
      }
    }

    const resampled = resampleLinear(mono, decoded.sampleRate, 16000);
    return prepare16kPcm(resampled);
  } finally {
    await audioCtx.close().catch(() => {});
  }
}

const KNOWN_SILENCE_HALLUCINATIONS = new Set([
  'время',
  'субтитры',
  'продолжение следует',
  'редактор субтитров',
  'спасибо за просмотр',
  'подписывайтесь на канал',
]);

async function runWhisperOnPrepared(
  prepared: PreparedPcmStats,
  meta: { deviceLabel?: string; trackMuted?: boolean } = {},
  onProgress?: (label: string) => void,
): Promise<string> {
  const { samples, durationSec, peak, rms } = prepared;

  if (durationSec < 0.35 || samples.length < 4000) {
    throw new Error('Запись слишком короткая. Говорите хотя бы 1–2 секунды.');
  }

  if (peak < DIGITAL_SILENCE_PEAK) {
    const devPart = meta.deviceLabel ? ` («${meta.deviceLabel}»)` : '';
    const muteHint = meta.trackMuted ? ' Микрофон отключён аппаратно или в системе.' : '';
    throw new Error(
      `С микрофона${devPart} пришла цифровая тишина (peak ${peak.toFixed(4)}, RMS ${rms.toFixed(4)}).${muteHint} Выберите другой микрофон в списке рядом с кнопкой «Диктовка».`,
    );
  }

  const transcriber = await getBrowserTranscriber(onProgress);
  onProgress?.('Расшифровка речи...');

  const options: {
    language: string;
    task: string;
    chunk_length_s?: number;
    stride_length_s?: number;
    return_timestamps?: boolean;
  } = {
    language: 'russian',
    task: 'transcribe',
    return_timestamps: false,
  };

  // Only enable chunking for long recordings (>28s) to avoid edge artifacts on short dictations
  if (durationSec > 28) {
    options.chunk_length_s = 30;
    options.stride_length_s = 5;
  }

  const result = await transcriber(samples, options);
  const text = String(result?.text || '').trim();
  const normalized = text.toLowerCase().replace(/[.!?,…]+$/g, '').trim();

  if (rms < 0.0015 && KNOWN_SILENCE_HALLUCINATIONS.has(normalized)) {
    throw new Error(
      `Речь слишком тихая (peak ${peak.toFixed(4)}, RMS ${rms.toFixed(4)}). Выберите другой микрофон или поднимите уровень входа.`,
    );
  }

  return text;
}

export async function transcribePcmWithBrowserWhisper(
  samples16k: Float32Array,
  meta?: { deviceLabel?: string; trackMuted?: boolean },
  onProgress?: (label: string) => void,
): Promise<string> {
  onProgress?.('Подготовка аудиосигнала...');
  const prepared = prepare16kPcm(samples16k);
  return runWhisperOnPrepared(prepared, meta, onProgress);
}

export async function transcribeWithBrowserWhisper(
  blob: Blob,
  onProgress?: (label: string) => void,
): Promise<string> {
  onProgress?.('Декодирование аудиофайла...');
  const prepared = await decodeBlobTo16kMono(blob);
  return runWhisperOnPrepared(prepared, {}, onProgress);
}
