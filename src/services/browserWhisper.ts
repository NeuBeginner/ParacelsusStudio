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

function resampleLinear(input: Float32Array, srcRate: number, dstRate: number): Float32Array {
  if (srcRate === dstRate || input.length === 0) {
    return input;
  }
  const ratio = srcRate / dstRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcIdx = i * ratio;
    const i0 = Math.floor(srcIdx);
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = srcIdx - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

interface DecodedAudioStats {
  samples: Float32Array;
  durationSec: number;
  peak: number;
  rms: number;
}

async function decodeBlobTo16kMono(blob: Blob): Promise<DecodedAudioStats> {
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

    // Measure per-channel energy so a silent stereo channel cannot halve or cancel the active mic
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

    // Pure-JS linear resampling avoids OfflineAudioContext zero-buffer quirks in some browsers
    const samples = resampleLinear(mono, decoded.sampleRate, 16000);

    // Remove DC offset and compute peak / RMS
    let mean = 0;
    for (let i = 0; i < samples.length; i++) {
      mean += samples[i];
    }
    mean /= samples.length || 1;

    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i] - mean;
      samples[i] = v;
      const abs = Math.abs(v);
      if (abs > peak) peak = abs;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / (samples.length || 1));

    // Gently normalize quiet microphone recordings so Whisper captures clear Russian speech
    if (peak >= 0.004 && peak < 0.45) {
      const gain = Math.min(12, 0.7 / peak);
      for (let i = 0; i < samples.length; i++) {
        samples[i] = Math.max(-1, Math.min(1, samples[i] * gain));
      }
    }

    return {
      samples,
      durationSec: decoded.duration,
      peak,
      rms,
    };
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

export async function transcribeWithBrowserWhisper(
  blob: Blob,
  onProgress?: (label: string) => void,
): Promise<string> {
  onProgress?.('Проверка аудиосигнала...');
  const { samples, durationSec, peak, rms } = await decodeBlobTo16kMono(blob);

  if (durationSec < 0.35 || samples.length < 4000) {
    throw new Error('Запись слишком короткая. Говорите хотя бы 1–2 секунды.');
  }

  if (peak < 0.004) {
    throw new Error(
      'С микрофона пришла почти полная тишина. Проверьте, не выключен ли микрофон в системе или браузере.',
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

  if (rms < 0.008 && KNOWN_SILENCE_HALLUCINATIONS.has(normalized)) {
    throw new Error(
      'Голос слишком тихий для распознавания. Попробуйте говорить ближе к микрофону или увеличить его громкость.',
    );
  }

  return text;
}
