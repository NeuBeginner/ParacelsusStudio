export interface AudioInputDeviceOption {
  deviceId: string;
  label: string;
}

export interface LiveMicMetrics {
  peak: number;
  rms: number;
  maxPeak: number;
}

export interface PcmRecordingResult {
  samples16k: Float32Array;
  wavBlob: Blob;
  durationSec: number;
  peak: number;
  rms: number;
  sampleRate: number;
  deviceLabel: string;
  deviceId: string;
  trackMuted: boolean;
}

export function resampleLinear(
  input: Float32Array,
  srcRate: number,
  dstRate: number,
): Float32Array {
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

export function encodeWav16kMono(samples16k: Float32Array): Blob {
  const sampleRate = 16000;
  const numChannels = 1;
  const bitsPerSample = 16;
  const dataBytes = samples16k.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, (sampleRate * numChannels * bitsPerSample) / 8, true);
  view.setUint16(32, (numChannels * bitsPerSample) / 8, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < samples16k.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples16k[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export async function listAudioInputDevices(): Promise<AudioInputDeviceOption[]> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.enumerateDevices !== 'function'
  ) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter((d) => d.kind === 'audioinput');
    return inputs.map((d, idx) => ({
      deviceId: d.deviceId,
      label: d.label?.trim() || (d.deviceId === 'default' ? 'Микрофон по умолчанию' : `Микрофон ${idx + 1}`),
    }));
  } catch {
    return [];
  }
}

const WORKLET_PROCESSOR_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const len = input[0] ? input[0].length : 0;
    if (len === 0) return true;

    const mono = new Float32Array(len);
    if (input.length === 1) {
      mono.set(input[0]);
    } else {
      let bestCh = 0;
      let bestEnergy = -1;
      for (let ch = 0; ch < input.length; ch++) {
        const data = input[ch];
        let e = 0;
        for (let i = 0; i < len; i++) e += data[i] * data[i];
        if (e > bestEnergy) {
          bestEnergy = e;
          bestCh = ch;
        }
      }
      mono.set(input[bestCh]);
    }

    this.port.postMessage(mono, [mono.buffer]);
    return true;
  }
}
registerProcessor('paracelsus-pcm-capture', PcmCaptureProcessor);
`;

export interface ActivePcmSession {
  deviceLabel: string;
  deviceId: string;
  sampleRate: number;
  isTrackMuted: () => boolean;
  stop: () => Promise<PcmRecordingResult>;
  cancel: () => Promise<void>;
}

function stripDefaultLabelPrefix(label: string): string {
  const trimmed = label.trim();
  const dashIdx = trimmed.indexOf(' - ');
  if (dashIdx !== -1) {
    return trimmed.slice(dashIdx + 3).trim();
  }
  const emDashIdx = trimmed.indexOf(' — ');
  if (emDashIdx !== -1) {
    return trimmed.slice(emDashIdx + 3).trim();
  }
  return trimmed;
}

async function resolvePhysicalDeviceId(requestedDeviceId?: string): Promise<string | undefined> {
  const req = (requestedDeviceId || '').trim();
  if (req && req !== 'default' && req !== 'communications') {
    return req;
  }

  if (
    typeof navigator === 'undefined' ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.enumerateDevices !== 'function'
  ) {
    return req || undefined;
  }

  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter((d) => d.kind === 'audioinput');
    const physical = inputs.filter(
      (d) => d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications',
    );
    if (physical.length === 0) {
      return req || undefined;
    }

    const defaultEntry = inputs.find((d) => d.deviceId === 'default');
    if (defaultEntry) {
      const rawDefaultLabel = defaultEntry.label?.trim() || '';
      const strippedDefaultLabel = stripDefaultLabelPrefix(rawDefaultLabel).toLowerCase();

      // 1. Primary match: exact or suffix label match against physical devices
      if (strippedDefaultLabel) {
        const exactMatch = physical.find(
          (d) => d.label.trim().toLowerCase() === strippedDefaultLabel,
        );
        if (exactMatch) return exactMatch.deviceId;

        const rawLower = rawDefaultLabel.toLowerCase();
        const suffixMatch = physical.find((d) => {
          const lbl = d.label.trim().toLowerCase();
          return Boolean(lbl) && (rawLower.endsWith(lbl) || lbl.includes(strippedDefaultLabel));
        });
        if (suffixMatch) return suffixMatch.deviceId;
      }

      // 2. Secondary match: same hardware groupId as the system default entry
      if (defaultEntry.groupId) {
        const groupMatch = physical.find((d) => d.groupId === defaultEntry.groupId);
        if (groupMatch) return groupMatch.deviceId;
      }
    }

    return req === 'default' ? 'default' : undefined;
  } catch {
    return req || undefined;
  }
}

async function openExactDeviceStream(
  targetDeviceId: string,
  baseAudioConstraints: MediaTrackConstraints,
): Promise<MediaStream | null> {
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        ...baseAudioConstraints,
        deviceId: { exact: targetDeviceId },
      },
    });
  } catch (err) {
    const name = (err as DOMException)?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      throw err;
    }
    // Retry with exact deviceId alone if browser rejected audio processing constraints
    try {
      return await navigator.mediaDevices.getUserMedia({
        audio: { deviceId: { exact: targetDeviceId } },
      });
    } catch (err2) {
      const name2 = (err2 as DOMException)?.name || '';
      if (name2 === 'NotAllowedError' || name2 === 'PermissionDeniedError') {
        throw err2;
      }
      return null;
    }
  }
}

async function openMicStream(deviceId?: string): Promise<MediaStream> {
  const baseAudioConstraints: MediaTrackConstraints = {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: true,
  };

  const resolvedId = await resolvePhysicalDeviceId(deviceId);
  if (resolvedId) {
    const exactStream = await openExactDeviceStream(resolvedId, baseAudioConstraints);
    if (exactStream) {
      return exactStream;
    }
  }

  let fallbackStream: MediaStream;
  try {
    fallbackStream = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
  } catch (err) {
    const name = (err as DOMException)?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      throw err;
    }
    fallbackStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  }

  // First-time permission grant: labels are now unlocked, so re-resolve default physical mic
  if (!resolvedId || resolvedId === 'default') {
    const postGrantPhysicalId = await resolvePhysicalDeviceId(deviceId);
    const currentTrackId = fallbackStream.getAudioTracks()[0]?.getSettings?.().deviceId || '';
    if (
      postGrantPhysicalId &&
      postGrantPhysicalId !== 'default' &&
      postGrantPhysicalId !== 'communications' &&
      postGrantPhysicalId !== currentTrackId
    ) {
      fallbackStream.getTracks().forEach((t) => t.stop());
      const swapped = await openExactDeviceStream(postGrantPhysicalId, baseAudioConstraints);
      if (swapped) {
        return swapped;
      }
      return navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
    }
  }

  return fallbackStream;
}

export async function startPcmRecording(options: {
  deviceId?: string;
  onLevel?: (metrics: LiveMicMetrics) => void;
}): Promise<ActivePcmSession> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('Браузер не поддерживает Web Audio API для записи.');
  }

  const stream = await openMicStream(options.deviceId);
  const track = stream.getAudioTracks()[0];
  const deviceLabel = track?.label?.trim() || 'Микрофон по умолчанию';
  const resolvedDeviceId = track?.getSettings?.().deviceId || options.deviceId || 'default';

  const audioCtx = new AudioCtx();
  if (audioCtx.state === 'suspended') {
    await audioCtx.resume();
  }

  const source = audioCtx.createMediaStreamSource(stream);
  const silentSink = audioCtx.createGain();
  silentSink.gain.value = 0;
  silentSink.connect(audioCtx.destination);

  const chunks: Float32Array[] = [];
  let totalSamples = 0;
  let maxPeak = 0;
  let lastEmitTs = 0;
  let closed = false;

  const pushPcmFrame = (frame: Float32Array) => {
    if (closed || frame.length === 0) return;
    chunks.push(frame);
    totalSamples += frame.length;

    let framePeak = 0;
    let sumSq = 0;
    for (let i = 0; i < frame.length; i++) {
      const v = frame[i];
      const abs = Math.abs(v);
      if (abs > framePeak) framePeak = abs;
      sumSq += v * v;
    }
    if (framePeak > maxPeak) maxPeak = framePeak;

    const now = performance.now();
    if (options.onLevel && now - lastEmitTs >= 60) {
      lastEmitTs = now;
      const rms = Math.sqrt(sumSq / frame.length);
      options.onLevel({ peak: framePeak, rms, maxPeak });
    }
  };

  let workletNode: AudioWorkletNode | null = null;
  let scriptNode: ScriptProcessorNode | null = null;

  // Prefer AudioWorkletNode for glitch-free direct PCM capture; fall back cleanly to ScriptProcessorNode
  let attachedWorklet = false;
  if (audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
    const blob = new Blob([WORKLET_PROCESSOR_CODE], { type: 'application/javascript' });
    const moduleUrl = URL.createObjectURL(blob);
    try {
      await audioCtx.audioWorklet.addModule(moduleUrl);
      workletNode = new AudioWorkletNode(audioCtx, 'paracelsus-pcm-capture', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
      });
      workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
        if (ev.data instanceof Float32Array) {
          pushPcmFrame(ev.data);
        }
      };
      source.connect(workletNode);
      workletNode.connect(silentSink);
      attachedWorklet = true;
    } catch {
      attachedWorklet = false;
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
  }

  if (!attachedWorklet) {
    // Capture up to 2 channels so a USB mic routing audio to the right channel isn't missed
    scriptNode = audioCtx.createScriptProcessor(4096, 2, 1);
    scriptNode.onaudioprocess = (ev: AudioProcessingEvent) => {
      const inBuf = ev.inputBuffer;
      const len = inBuf.length;
      if (len === 0) return;

      let bestCh = 0;
      let bestEnergy = -1;
      for (let ch = 0; ch < inBuf.numberOfChannels; ch++) {
        const data = inBuf.getChannelData(ch);
        let e = 0;
        for (let i = 0; i < len; i += 2) e += data[i] * data[i];
        if (e > bestEnergy) {
          bestEnergy = e;
          bestCh = ch;
        }
      }
      const copy = new Float32Array(len);
      copy.set(inBuf.getChannelData(bestCh));
      pushPcmFrame(copy);
    };
    source.connect(scriptNode);
    scriptNode.connect(silentSink);
  }

  const cleanup = async () => {
    if (closed) return;
    closed = true;
    try {
      source.disconnect();
    } catch {
      // ignore
    }
    if (workletNode) {
      workletNode.port.onmessage = null;
      try {
        workletNode.disconnect();
      } catch {
        // ignore
      }
    }
    if (scriptNode) {
      scriptNode.onaudioprocess = null;
      try {
        scriptNode.disconnect();
      } catch {
        // ignore
      }
    }
    try {
      silentSink.disconnect();
    } catch {
      // ignore
    }
    stream.getTracks().forEach((t) => t.stop());
    await audioCtx.close().catch(() => {});
  };

  return {
    deviceLabel,
    deviceId: resolvedDeviceId,
    sampleRate: audioCtx.sampleRate,
    isTrackMuted: () => Boolean(track?.muted),
    cancel: async () => {
      await cleanup();
      chunks.length = 0;
    },
    stop: async () => {
      const trackMuted = Boolean(track?.muted);
      const srcRate = audioCtx.sampleRate;
      await cleanup();

      const merged = new Float32Array(totalSamples);
      let offset = 0;
      for (const c of chunks) {
        merged.set(c, offset);
        offset += c.length;
      }
      chunks.length = 0;

      const samples16k = resampleLinear(merged, srcRate, 16000);
      const durationSec = samples16k.length / 16000;

      // Remove DC offset and compute true peak / RMS
      let mean = 0;
      for (let i = 0; i < samples16k.length; i++) mean += samples16k[i];
      mean /= samples16k.length || 1;

      let peak = 0;
      let sumSq = 0;
      for (let i = 0; i < samples16k.length; i++) {
        const v = samples16k[i] - mean;
        samples16k[i] = v;
        const abs = Math.abs(v);
        if (abs > peak) peak = abs;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / (samples16k.length || 1));

      // Normalize a copy for WAV export if signal is present but quiet
      const wavSamples = new Float32Array(samples16k);
      if (peak >= 0.0004 && peak < 0.45) {
        const gain = Math.min(45, 0.72 / peak);
        for (let i = 0; i < wavSamples.length; i++) {
          wavSamples[i] = Math.max(-1, Math.min(1, wavSamples[i] * gain));
        }
      }

      return {
        samples16k,
        wavBlob: encodeWav16kMono(wavSamples),
        durationSec,
        peak,
        rms,
        sampleRate: srcRate,
        deviceLabel,
        deviceId: resolvedDeviceId,
        trackMuted,
      };
    },
  };
}
