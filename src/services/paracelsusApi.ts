import type {
  AudioAttachment,
  ChatMessage,
  DicomMeta,
  ImageAttachment,
  ModelKey,
  ModelSettings,
  TokenUsage,
  VersionState,
  WarmupStatus,
} from '../types';
import { SPECIALTY_BY_ID } from '../data/specialties';
import {
  APP_BUILD_DATE,
  bumpPatchVersion,
  getInitialVersionState,
  saveLocalVersionState,
} from '../data/version';

export interface BackendModeResult {
  connected: boolean;
  authenticated: boolean;
  gpuEnabled: boolean;
}

export async function checkBackendAuth(): Promise<BackendModeResult> {
  try {
    const res = await fetch('/api/auth/status', {
      method: 'GET',
      credentials: 'include',
      headers: { Accept: 'application/json' },
    });
    const contentType = res.headers.get('content-type') || '';
    if (!res.ok || !contentType.includes('application/json')) {
      return { connected: false, authenticated: true, gpuEnabled: false };
    }
    const data = await res.json();
    if (typeof data.authenticated === 'boolean') {
      return {
        connected: true,
        authenticated: data.authenticated,
        gpuEnabled: Boolean(data.gpu_enabled),
      };
    }
    return { connected: false, authenticated: true, gpuEnabled: false };
  } catch {
    return { connected: false, authenticated: true, gpuEnabled: false };
  }
}

export async function loginWithPassword(password: string): Promise<{ ok: boolean; error?: string }> {
  try {
    const res = await fetch('/api/login', {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password }),
    });
    if (res.ok) {
      return { ok: true };
    }
    const err = await res.json().catch(() => ({ detail: 'Неверный пароль' }));
    return { ok: false, error: err.detail || 'Неверный PIN-код или пароль' };
  } catch {
    return { ok: false, error: 'Не удалось связаться с сервером' };
  }
}

export async function logoutSession(): Promise<void> {
  try {
    await fetch('/api/logout', { method: 'POST', credentials: 'include' });
  } catch {
    // ignore in standalone mode
  }
}

export async function triggerWarmup(
  model: ModelKey,
  backendConnected: boolean,
): Promise<WarmupStatus> {
  if (!backendConnected) {
    return {
      model,
      state: 'ready',
      progress: 100,
      stage: 'Демо-режим готов',
      detail: 'Подключите сервер для работы ассистента Парацельс',
      gpu: model.includes('cpu') ? 'CPU Preview' : 'GPU Preview',
    };
  }
  const res = await fetch('/api/warmup', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model }),
  });
  if (!res.ok) {
    throw new Error(`Ошибка запуска прогрева (${res.status})`);
  }
  return res.json();
}

export async function fetchWarmupStatus(
  model: ModelKey,
  backendConnected: boolean,
): Promise<WarmupStatus> {
  if (!backendConnected) {
    return {
      model,
      state: 'idle',
      progress: 0,
      stage: 'Ожидание подключения Modal API',
      detail: '',
    };
  }
  const res = await fetch(`/api/warmup/status?model=${encodeURIComponent(model)}`, {
    method: 'GET',
    credentials: 'include',
  });
  if (!res.ok) {
    throw new Error(`Ошибка статуса прогрева (${res.status})`);
  }
  return res.json();
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Не удалось прочитать файл'));
    reader.readAsDataURL(file);
  });
}

export async function uploadMedicalImage(
  file: File,
  backendConnected: boolean,
): Promise<ImageAttachment> {
  const id = crypto.randomUUID();
  const isDicom = file.name.toLowerCase().endsWith('.dcm');

  if (backendConnected) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/upload/image', {
      method: 'POST',
      credentials: 'include',
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Ошибка загрузки изображения' }));
      throw new Error(err.detail || 'Ошибка обработки изображения');
    }
    const data: {
      data_url: string;
      width: number;
      height: number;
      dicom_meta?: DicomMeta | null;
    } = await res.json();
    return {
      id,
      name: file.name,
      dataUrl: data.data_url,
      width: data.width,
      height: data.height,
      dicomMeta: data.dicom_meta || null,
    };
  }

  // Standalone browser preview fallback
  if (isDicom) {
    // Render a crisp clinical DICOM placeholder canvas locally so user can preview attachment chip
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#0F2430';
      ctx.fillRect(0, 0, 256, 256);
      ctx.strokeStyle = '#0D7A72';
      ctx.lineWidth = 2;
      ctx.strokeRect(16, 16, 224, 224);
      ctx.fillStyle = '#E9F5F4';
      ctx.font = '600 22px monospace';
      ctx.textAlign = 'center';
      ctx.fillText('DICOM', 128, 120);
      ctx.fillStyle = '#9BB4C0';
      ctx.font = '13px monospace';
      ctx.fillText(file.name.slice(0, 22), 128, 148);
    }
    return {
      id,
      name: file.name,
      dataUrl: canvas.toDataURL('image/png'),
      width: 512,
      height: 512,
      dicomMeta: {
        modality: 'DICOM',
        body_part: 'Предпросмотр',
        rows: 512,
        columns: 512,
        slice_thickness: '',
      },
    };
  }

  const dataUrl = await readFileAsDataUrl(file);
  return {
    id,
    name: file.name,
    dataUrl,
    dicomMeta: null,
  };
}

export async function transcribeMedicalAudio(
  file: File,
): Promise<{ text: string; durationSec: number; endpointMissing?: boolean }> {
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch('/api/transcribe', {
    method: 'POST',
    credentials: 'include',
    body: fd,
  });
  if (res.status === 404 || res.status === 405) {
    return { text: '', durationSec: 0, endpointMissing: true };
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Ошибка расшифровки речи' }));
    throw new Error(err.detail || 'Ошибка расшифровки речи');
  }
  const data: { text?: string; duration_sec?: number } = await res.json();
  return {
    text: String(data.text || '').trim(),
    durationSec: Number(data.duration_sec || 0),
  };
}

export async function uploadMedicalAudio(
  file: File,
  backendConnected: boolean,
): Promise<AudioAttachment & { transcript?: string }> {
  const id = crypto.randomUUID();
  if (backendConnected) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/upload/audio', {
      method: 'POST',
      credentials: 'include',
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Ошибка конвертации аудио' }));
      throw new Error(err.detail || 'Ошибка конвертации аудио');
    }
    const data: { data_url: string; duration_sec: number; transcript?: string } = await res.json();
    return {
      id,
      name: file.name,
      dataUrl: data.data_url,
      durationSec: data.duration_sec,
      transcript: data.transcript ? String(data.transcript).trim() : '',
    };
  }

  const dataUrl = await readFileAsDataUrl(file);
  return {
    id,
    name: file.name,
    dataUrl,
  };
}

export interface StreamCallbacks {
  onStatus: (text: string) => void;
  onThinking: (delta: string) => void;
  onContent: (delta: string) => void;
  onUsage: (usage: TokenUsage) => void;
  onError: (message: string) => void;
  onDone: () => void;
}

export async function streamConsultationChat(params: {
  messages: ChatMessage[];
  specialtyId: string | null;
  settings: ModelSettings;
  backendConnected: boolean;
  signal?: AbortSignal;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const { messages, specialtyId, settings, backendConnected, signal, callbacks } = params;
  const specialty = specialtyId ? SPECIALTY_BY_ID[specialtyId] : null;

  if (!backendConnected) {
    await runStandaloneClinicalPreview({
      messages,
      specialtyName: specialty?.name || 'Общая клиническая консультация',
      specialtyHint: specialty?.intakeHint || '',
      enableThinking: settings.enableThinking,
      signal,
      callbacks,
    });
    return;
  }

  const serializedMessages = messages.map((m, idx) => {
    const isFirstUser = idx === 0 && m.role === 'user';
    const prefix =
      isFirstUser && specialty
        ? `[Медицинский профиль: ${specialty.name}]\n\n`
        : '';
    return {
      role: m.role,
      text: `${prefix}${m.text}`,
      images: (m.images || []).map((img) => img.dataUrl),
      audios: (m.audios || []).map((aud) => aud.dataUrl),
    };
  });

  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      model: settings.model,
      enable_thinking: settings.enableThinking,
      temperature: settings.temperature,
      max_tokens: settings.maxTokens,
      messages: serializedMessages,
    }),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    callbacks.onError(
      res.status === 401
        ? 'Сессия истекла. Пожалуйста, выполните вход повторно.'
        : `Ошибка сервера (${res.status}): ${errText.slice(0, 240)}`,
    );
    callbacks.onDone();
    return;
  }

  const reader = res.body?.getReader();
  if (!reader) {
    callbacks.onError('Сервер не вернул поток данных.');
    callbacks.onDone();
    return;
  }

  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split('\n\n');
      buffer = events.pop() || '';

      for (const rawEvent of events) {
        const line = rawEvent
          .split('\n')
          .find((l) => l.startsWith('data: '));
        if (!line) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;
        try {
          const ev = JSON.parse(jsonStr);
          if (ev.type === 'status' && ev.text) {
            callbacks.onStatus(String(ev.text));
          } else if (ev.type === 'thinking' && ev.delta) {
            callbacks.onThinking(String(ev.delta));
          } else if (ev.type === 'content' && ev.delta) {
            callbacks.onContent(String(ev.delta));
          } else if (ev.type === 'usage' && ev.usage) {
            callbacks.onUsage(ev.usage);
          } else if (ev.type === 'error') {
            callbacks.onError(String(ev.message || 'Ошибка генерации ответа'));
          } else if (ev.type === 'done') {
            callbacks.onDone();
            return;
          }
        } catch {
          // ignore malformed SSE fragment
        }
      }
    }
    callbacks.onDone();
  } catch (err) {
    if ((err as Error).name !== 'AbortError') {
      callbacks.onError((err as Error).message || 'Поток ответа прерван');
    }
    callbacks.onDone();
  }
}

async function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(timer);
        reject(new DOMException('Aborted', 'AbortError'));
      },
      { once: true },
    );
  });
}

async function runStandaloneClinicalPreview(params: {
  messages: ChatMessage[];
  specialtyName: string;
  specialtyHint: string;
  enableThinking: boolean;
  signal?: AbortSignal;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const { messages, specialtyName, specialtyHint, enableThinking, signal, callbacks } = params;
  const lastUser = [...messages].reverse().find((m) => m.role === 'user');
  const attachedImgCount = lastUser?.images?.length || 0;
  const attachedAudCount = lastUser?.audios?.length || 0;

  try {
    callbacks.onStatus('Подготовка клинического контекста...');
    await sleep(320, signal);

    if (enableThinking) {
      const thoughtChunks = [
        `Профиль консультации: ${specialtyName}.\n`,
        'Оцениваю поступившие жалобы и проверяю полноту анамнеза.\n',
        attachedImgCount > 0
          ? `Обнаружено прикреплённых медицинских изображений: ${attachedImgCount} (при подключении сервера Парацельс выполнит визуальный разбор).\n`
          : '',
        attachedAudCount > 0
          ? `Обнаружено аудиозаписей: ${attachedAudCount} (поддерживается в режиме «Эксперт с аудио (кашель, хрипы...)»).\n`
          : '',
        'Формирую структурированный клинический план разбора и перечень уточняющих вопросов.',
      ].filter(Boolean);

      for (const chunk of thoughtChunks) {
        callbacks.onThinking(chunk);
        await sleep(140, signal);
      }
    }

    const answer = [
      `### Предварительный клинический разбор · ${specialtyName}`,
      '',
      'Запрос принят в интерфейсе **Парацельс Studio**. В текущем предпросмотре веб-интерфейс работает без активного сервера **Modal (`modal_app.py`)**, поэтому ниже показан формат структурированного ответа ассистента:',
      '',
      '#### 1. Что важно уточнить для точной оценки',
      `- **Длительность и динамика:** как давно появились симптомы и усиливаются ли они со временем.`,
      `- **Сопутствующие факторы:** температура, давление, принимаемые препараты и хронические диагнозы.`,
      specialtyHint ? `- **Рекомендуемые данные по профилю:** ${specialtyHint}` : '',
      '',
      '#### 2. Подготовка к подключению сервера Парацельс',
      'При развёртывании этой сборки в папке `static/` вашего `modal_app.py` запросы автоматически пойдут в `POST /api/chat/stream` с полной поддержкой DICOM, фотографий, аудио и прогрева ассистента.',
      '',
      '---',
      '*Информация носит справочно-аналитический характер и не заменяет очный осмотр. Итоговый диагноз и план лечения определяет лечащий врач.*',
    ]
      .filter((line) => line !== undefined)
      .join('\n');

    const words = answer.split(/(\s+)/);
    for (let i = 0; i < words.length; i += 4) {
      callbacks.onContent(words.slice(i, i + 4).join(''));
      await sleep(24, signal);
    }

    callbacks.onUsage({
      prompt_tokens: 148,
      completion_tokens: 176,
      total_tokens: 324,
    });
    callbacks.onDone();
  } catch {
    callbacks.onDone();
  }
}

export async function fetchVersionState(backendConnected: boolean): Promise<VersionState> {
  if (backendConnected) {
    try {
      const res = await fetch('/api/version', {
        method: 'GET',
        credentials: 'include',
        headers: { Accept: 'application/json' },
      });
      if (res.ok) {
        const data = (await res.json()) as VersionState;
        if (data && typeof data.currentVersion === 'string') {
          saveLocalVersionState(data);
          return data;
        }
      }
    } catch {
      // fall back to local version state
    }
  }
  return getInitialVersionState();
}

export interface UpgradeResult {
  state: VersionState;
  reloadRequired?: boolean;
  message?: string;
}

export async function runOneClickUpgrade(
  currentState: VersionState,
  model: ModelKey,
  backendConnected: boolean,
): Promise<UpgradeResult> {
  if (backendConnected) {
    const res = await fetch('/api/upgrade', {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    });
    if (res.ok) {
      const payload = (await res.json()) as VersionState & {
        reload_required?: boolean;
        message?: string;
      };
      const nextState: VersionState = {
        currentVersion: payload.currentVersion,
        buildDate: payload.buildDate,
        lastUpgradedAt: payload.lastUpgradedAt,
        history: payload.history || currentState.history,
      };
      saveLocalVersionState(nextState);
      return {
        state: nextState,
        reloadRequired: Boolean(payload.reload_required),
        message: payload.message,
      };
    }
    const errBody = await res.json().catch(() => ({ detail: `Ошибка обновления (${res.status})` }));
    throw new Error(errBody.detail || `Ошибка обновления (${res.status})`);
  }

  // Standalone instant 1-click upgrade: bump version, clear stale browser caches, record version log
  if (typeof window !== 'undefined' && 'caches' in window) {
    try {
      const keys = await window.caches.keys();
      await Promise.all(keys.map((k) => window.caches.delete(k)));
    } catch {
      // ignore cache API errors
    }
  }

  await new Promise((r) => setTimeout(r, 420));

  const nextVersion = bumpPatchVersion(currentState.currentVersion);
  const now = Date.now();
  const updated: VersionState = {
    currentVersion: nextVersion,
    buildDate: new Date(now).toISOString().slice(0, 10) || APP_BUILD_DATE,
    lastUpgradedAt: now,
    history: [
      {
        version: nextVersion,
        appliedAt: now,
        notes: 'Обновление системы, очистка кэша и синхронизация клинических профилей',
      },
      ...currentState.history,
    ].slice(0, 20),
  };
  saveLocalVersionState(updated);
  return {
    state: updated,
    reloadRequired: false,
    message: `Обновлено до v${nextVersion}`,
  };
}

