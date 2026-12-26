import type { VersionState } from '../types';

export const APP_VERSION = '1.2.0';
export const APP_BUILD_DATE = '2026-12-26';

const STORAGE_VERSION_KEY = 'paracelsus_version_state_v1';

export function bumpPatchVersion(version: string): string {
  const parts = version.split('.').map((n) => parseInt(n, 10));
  if (parts.length !== 3 || parts.some((n) => Number.isNaN(n))) {
    return '1.2.1';
  }
  return `${parts[0]}.${parts[1]}.${parts[2] + 1}`;
}

export function getInitialVersionState(): VersionState {
  try {
    const raw = localStorage.getItem(STORAGE_VERSION_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as VersionState;
      if (parsed && typeof parsed.currentVersion === 'string' && Array.isArray(parsed.history)) {
        return parsed;
      }
    }
  } catch {
    // ignore storage errors
  }

  return {
    currentVersion: APP_VERSION,
    buildDate: APP_BUILD_DATE,
    lastUpgradedAt: null,
    history: [
      {
        version: APP_VERSION,
        appliedAt: Date.now(),
        notes: 'Медицинский интерфейс, 36 направлений, 4 темы, ускоренная загрузка моделей',
      },
      {
        version: '1.1.0',
        appliedAt: Date.now() - 86400_000,
        notes: 'Каталог клинических профилей и мультимодальный ввод DICOM/аудио',
      },
      {
        version: '1.0.0',
        appliedAt: Date.now() - 2 * 86400_000,
        notes: 'Базовый запуск Парацельс Studio',
      },
    ],
  };
}

export function saveLocalVersionState(state: VersionState): void {
  try {
    localStorage.setItem(STORAGE_VERSION_KEY, JSON.stringify(state));
  } catch {
    // ignore
  }
}
