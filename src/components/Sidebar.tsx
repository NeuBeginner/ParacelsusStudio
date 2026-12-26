import { useEffect, useRef, useState } from 'react';
import {
  ArrowUpCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  History,
  LayoutGrid,
  Loader2,
  LogOut,
  MessageSquare,
  Plus,
  SlidersHorizontal,
  Trash2,
  X,
} from 'lucide-react';
import { ALL_SPECIALTIES, MODEL_OPTIONS, resolveModelOption } from '../data/specialties';
import type {
  ConsultationSession,
  ModelKey,
  ModelSettings,
  ThemeId,
  VersionState,
  WarmupStatus,
} from '../types';
import { ParacelsusMedallion } from './ParacelsusMedallion';
import { ThemeSwitcher } from './ThemeSwitcher';

const WARMUP_TOTAL_STEPS = 4;

function getWarmupStepInfo(progress: number, isGpu: boolean, explicitStep?: number) {
  const step =
    explicitStep && explicitStep >= 1 && explicitStep <= WARMUP_TOTAL_STEPS
      ? explicitStep
      : progress < 10
        ? 1
        : progress < 45
          ? 2
          : progress < 80
            ? 3
            : 4;

  const titles = isGpu
    ? [
        'Выделение контейнера / GPU',
        'Проверка / загрузка весов',
        'Загрузка весов в GPU / VRAM',
        'Прогрев памяти / KV-кэш',
      ]
    : [
        'Выделение контейнера / CPU',
        'Проверка / загрузка весов',
        'Загрузка весов в RAM',
        'Прогрев памяти / KV-кэш',
      ];

  return {
    step,
    totalSteps: WARMUP_TOTAL_STEPS,
    title: titles[step - 1],
  };
}

function formatElapsedTimer(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function formatFreshness(secondsAgo: number): string {
  const safe = Math.max(0, Math.floor(secondsAgo));
  if (safe < 2) return 'только что';
  if (safe < 60) return `${safe} с назад`;
  const mins = Math.floor(safe / 60);
  const rem = safe % 60;
  return rem > 0 ? `${mins} мин ${rem} с назад` : `${mins} мин назад`;
}

function compactDeviceBadge(rawLabel?: string, fallbackCompute?: string): string {
  const src = (rawLabel || fallbackCompute || '').trim();
  if (!src) return 'CPU';
  if (/a100/i.test(src)) return 'GPU A100-80GB';
  if (/\bl4\b/i.test(src)) return 'GPU L4';
  if (/\bgpu\b/i.test(src)) return src;
  if (/\bcpu\b/i.test(src)) return 'CPU';
  return src;
}

interface SidebarProps {
  sessions: ConsultationSession[];
  activeSessionId: string | null;
  showingCatalog: boolean;
  settings: ModelSettings;
  theme: ThemeId;
  versionState: VersionState;
  isUpgrading: boolean;
  upgradeNotice: string | null;
  warmupStatus: WarmupStatus | null;
  backendConnected: boolean;
  gpuEnabled?: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onOpenCatalog: () => void;
  onNewConsultation: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onChangeSettings: (next: ModelSettings) => void;
  onChangeTheme: (theme: ThemeId) => void;
  onUpgrade: () => void;
  onWarmup: () => void;
  onLogout: () => void;
}

export function Sidebar({
  sessions,
  activeSessionId,
  showingCatalog,
  settings,
  theme,
  versionState,
  isUpgrading,
  upgradeNotice,
  warmupStatus,
  backendConnected,
  gpuEnabled = false,
  mobileOpen,
  onCloseMobile,
  onOpenCatalog,
  onNewConsultation,
  onSelectSession,
  onDeleteSession,
  onChangeSettings,
  onChangeTheme,
  onUpgrade,
  onWarmup,
  onLogout,
}: SidebarProps) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [versionLogOpen, setVersionLogOpen] = useState(false);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const fallbackStartRef = useRef<{ model: string; ts: number } | null>(null);

  const resolvedModels = MODEL_OPTIONS.map((opt) =>
    resolveModelOption(
      opt,
      gpuEnabled,
      opt.key === settings.model && warmupStatus?.model === opt.key
        ? warmupStatus.gpu
        : undefined,
    ),
  );
  const selectedModel =
    resolvedModels.find((m) => m.key === settings.model) || resolvedModels[0];
  const isWarming = warmupStatus?.state === 'warming';
  const isReady = warmupStatus?.state === 'ready';
  const isError = warmupStatus?.state === 'error';

  useEffect(() => {
    if (!isWarming) {
      fallbackStartRef.current = null;
      return;
    }
    if (!fallbackStartRef.current || fallbackStartRef.current.model !== settings.model) {
      fallbackStartRef.current = { model: settings.model, ts: Date.now() / 1000 };
    }
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => {
      setNowSec(Date.now() / 1000);
    }, 1000);
    return () => window.clearInterval(id);
  }, [isWarming, settings.model]);

  const warmupDeviceBadge = compactDeviceBadge(warmupStatus?.gpu, selectedModel.compute);
  const isGpuWarmup = /\bgpu\b/i.test(warmupDeviceBadge);
  const warmupStep = getWarmupStepInfo(
    warmupStatus?.progress ?? 0,
    isGpuWarmup,
    warmupStatus?.step,
  );
  const warmupStartedAt =
    warmupStatus?.started_at ??
    fallbackStartRef.current?.ts ??
    warmupStatus?.updated_at ??
    nowSec;
  const elapsedWarmupSec = isWarming ? Math.max(0, nowSec - warmupStartedAt) : 0;
  const updatedAgoSec =
    isWarming && warmupStatus?.updated_at ? Math.max(0, nowSec - warmupStatus.updated_at) : 0;
  const isLongColdStartWait = isWarming && (warmupStatus?.progress ?? 0) < 10 && elapsedWarmupSec >= 60;
  const rawDetail = (warmupStatus?.detail || '').trim();
  const warmupDetailText = isLongColdStartWait
    ? isGpuWarmup
      ? 'Ожидание свободной карты в Modal — контейнер ещё не запущен'
      : 'Ожидание запуска контейнера в Modal — ресурсы выделяются'
    : !rawDetail
      ? warmupStep.title
      : rawDetail.length <= 28 && !rawDetail.toLowerCase().includes(warmupStep.title.toLowerCase())
        ? `${warmupStep.title} · ${rawDetail}`
        : rawDetail;

  const content = (
    <aside className="h-full w-[276px] bg-[var(--bg-surface)] border-r border-[var(--border-subtle)] flex flex-col select-none">
      {/* Brand Crest: Stylized Paracelsus Medallion */}
      <div className="relative px-4 pt-5 pb-4 border-b border-[var(--border-subtle)] flex items-center justify-center shrink-0">
        <button
          type="button"
          onClick={() => {
            onOpenCatalog();
            onCloseMobile();
          }}
          aria-label="Парацельс — перейти к направлениям клиники"
          className="group flex flex-col items-center cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] rounded-2xl px-2 py-1"
        >
          <ParacelsusMedallion size="sidebar" />
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Закрыть меню"
          className="lg:hidden absolute right-3 top-3 w-8 h-8 rounded-lg flex items-center justify-center text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Primary Workspace Actions */}
      <div className="p-3 space-y-1.5 border-b border-[var(--border-subtle)] shrink-0">
        <button
          type="button"
          onClick={() => {
            onNewConsultation();
            onCloseMobile();
          }}
          className="w-full h-10 px-3.5 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-[var(--accent-contrast)] text-[13.5px] font-medium flex items-center justify-center gap-2 transition-colors cursor-pointer"
        >
          <Plus className="w-4 h-4" strokeWidth={2} />
          <span className="whitespace-nowrap">Новая консультация</span>
        </button>

        <button
          type="button"
          onClick={() => {
            onOpenCatalog();
            onCloseMobile();
          }}
          className={`w-full h-9 px-3 rounded-lg text-[13.5px] font-medium flex items-center gap-2.5 transition-colors cursor-pointer ${
            showingCatalog
              ? 'bg-[var(--accent-soft)] text-[var(--accent-soft-text)]'
              : 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]'
          }`}
        >
          <LayoutGrid className="w-4 h-4 shrink-0" strokeWidth={1.75} />
          <span className="truncate">Направления клиники</span>
          <span className="ml-auto text-xs tabular-nums opacity-75">{ALL_SPECIALTIES.length}</span>
        </button>
      </div>

      {/* Consultation History */}
      <div className="flex-1 overflow-y-auto px-3 py-3">
        <div className="px-2 mb-2 flex items-center justify-between text-[12px] font-medium text-[var(--text-muted)]">
          <span>История консультаций</span>
          <span className="tabular-nums">{sessions.length}</span>
        </div>

        {sessions.length === 0 ? (
          <div className="px-2 py-4 text-[13px] text-[var(--text-muted)] leading-relaxed">
            Выберите направление в каталоге или задайте вопрос, чтобы начать первую клиническую
            консультацию.
          </div>
        ) : (
          <ul className="space-y-1">
            {sessions.map((session) => {
              const isActive = !showingCatalog && activeSessionId === session.id;
              return (
                <li key={session.id} className="group relative">
                  <button
                    type="button"
                    onClick={() => {
                      onSelectSession(session.id);
                      onCloseMobile();
                    }}
                    className={`w-full text-left px-2.5 py-2 pr-8 rounded-lg transition-colors cursor-pointer ${
                      isActive
                        ? 'bg-[var(--accent-soft)] text-[var(--accent-soft-text)]'
                        : 'text-[var(--text-body)] hover:bg-[var(--bg-subtle)]'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <MessageSquare
                        className={`w-3.5 h-3.5 shrink-0 ${
                          isActive ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'
                        }`}
                        strokeWidth={1.75}
                      />
                      <span className="text-[13px] font-medium truncate">{session.title}</span>
                    </div>
                    {session.specialtyName && (
                      <div className="mt-0.5 pl-5.5 text-[11.5px] text-[var(--text-muted)] truncate">
                        {session.specialtyName}
                      </div>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteSession(session.id);
                    }}
                    aria-label={`Удалить консультацию ${session.title}`}
                    className="opacity-0 group-hover:opacity-100 focus:opacity-100 absolute right-1.5 top-2 w-6 h-6 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--danger-text)] hover:bg-[var(--bg-surface)] transition-all cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* Theme Switcher & Model Drawer */}
      <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-muted-panel)] p-3 space-y-3 shrink-0">
        <ThemeSwitcher theme={theme} onChange={onChangeTheme} />

        <div className="pt-2.5 border-t border-[var(--border-subtle)]">
          <button
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            className="w-full flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg text-left hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
          >
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-[var(--text-primary)]">
                <SlidersHorizontal
                  className="w-3.5 h-3.5 text-[var(--accent)] shrink-0"
                  strokeWidth={1.75}
                />
                <span className="truncate">{selectedModel.shortLabel}</span>
              </div>
              <div className="text-[11.5px] text-[var(--text-muted)] truncate mt-0.5">
                {isWarming
                  ? `${warmupStatus.stage} (${warmupStatus.progress}%)`
                  : isReady
                    ? `Готов · ${warmupStatus.gpu || selectedModel.compute}`
                    : isError
                      ? 'Ошибка запуска'
                      : selectedModel.compute}
              </div>
            </div>
            {settingsOpen ? (
              <ChevronDown className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
            ) : (
              <ChevronUp className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
            )}
          </button>

          {isWarming && (
            <div className="mt-2 px-2 space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="font-medium text-[var(--text-primary)] whitespace-nowrap">
                    Шаг {warmupStep.step}/{warmupStatus.total_steps || warmupStep.totalSteps}
                  </span>
                  <span aria-hidden="true" className="text-[var(--text-muted)]">
                    ·
                  </span>
                  <span className="text-[var(--text-muted)] truncate">{warmupDeviceBadge}</span>
                </div>
                <span className="font-mono tabular-nums text-[var(--text-primary)] shrink-0">
                  {formatElapsedTimer(elapsedWarmupSec)}
                </span>
              </div>

              <div className="h-1.5 w-full rounded-full bg-[var(--border-subtle)] overflow-hidden">
                <div
                  className="h-full bg-[var(--accent)] warmup-bar-shimmer transition-all duration-500"
                  style={{ width: `${Math.max(6, warmupStatus.progress)}%` }}
                />
              </div>

              <div
                className="grid grid-cols-4 gap-1"
                aria-label={`Этап прогрева ${warmupStep.step} из ${warmupStep.totalSteps}: ${warmupStep.title}`}
              >
                {[1, 2, 3, 4].map((idx) => (
                  <div
                    key={idx}
                    className={`h-[2.5px] rounded-full transition-colors ${
                      idx < warmupStep.step
                        ? 'bg-[var(--accent)]'
                        : idx === warmupStep.step
                          ? 'bg-[var(--accent)]/60 animate-pulse'
                          : 'bg-[var(--border-subtle)]'
                    }`}
                  />
                ))}
              </div>

              <div
                className={`text-[11px] leading-snug ${
                  isLongColdStartWait
                    ? 'text-[var(--accent-soft-text)]'
                    : 'text-[var(--text-muted)]'
                }`}
              >
                {warmupDetailText}
              </div>

              {warmupStatus.updated_at && (
                <div className="text-[10.5px] font-mono tabular-nums text-[var(--text-muted)]/85">
                  Обновлено {formatFreshness(updatedAgoSec)}
                </div>
              )}
            </div>
          )}

          {isError && warmupStatus?.detail && (
            <div className="mt-1.5 px-2 text-[11px] text-[var(--danger-text)] leading-snug break-words">
              {warmupStatus.detail}
            </div>
          )}

          {settingsOpen && (
            <div className="mt-3 pt-3 border-t border-[var(--border-subtle)] space-y-3 px-1">
              <div>
                <label
                  htmlFor="model-select"
                  className="block text-[12px] font-medium text-[var(--text-secondary)] mb-1"
                >
                  Режим Парацельс
                </label>
                <select
                  id="model-select"
                  value={settings.model}
                  onChange={(e) =>
                    onChangeSettings({ ...settings, model: e.target.value as ModelKey })
                  }
                  className="w-full h-9 px-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[12.5px] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
                >
                  {resolvedModels.map((opt) => (
                    <option key={opt.key} value={opt.key}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[11.5px] text-[var(--text-muted)] leading-snug">
                  {selectedModel.description}
                </p>
              </div>

              <button
                type="button"
                onClick={onWarmup}
                disabled={isWarming}
                className="w-full h-8 px-3 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] hover:border-[var(--accent)] text-[12.5px] font-medium text-[var(--text-primary)] flex items-center justify-center gap-1.5 transition-colors disabled:opacity-60 cursor-pointer"
              >
                <Cpu className="w-3.5 h-3.5 text-[var(--accent)]" strokeWidth={1.75} />
                <span>{isWarming ? 'Прогрев выполняется...' : 'Прогреть ассистента'}</span>
              </button>

              <label className="flex items-center justify-between gap-2 text-[12.5px] text-[var(--text-body)] cursor-pointer">
                <span>Клиническое рассуждение</span>
                <input
                  type="checkbox"
                  checked={settings.enableThinking}
                  onChange={(e) =>
                    onChangeSettings({ ...settings, enableThinking: e.target.checked })
                  }
                  className="w-4 h-4 accent-[var(--accent)] rounded"
                />
              </label>

              <div>
                <div className="flex items-center justify-between text-[12px] text-[var(--text-secondary)] mb-1">
                  <span>Температура</span>
                  <span className="font-mono tabular-nums">{settings.temperature.toFixed(1)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.1}
                  value={settings.temperature}
                  onChange={(e) =>
                    onChangeSettings({ ...settings, temperature: Number(e.target.value) })
                  }
                  className="w-full accent-[var(--accent)]"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-[12px] text-[var(--text-secondary)] mb-1">
                  <span>Макс. длина ответа</span>
                  <span className="font-mono tabular-nums">{settings.maxTokens}</span>
                </div>
                <select
                  value={settings.maxTokens}
                  onChange={(e) =>
                    onChangeSettings({ ...settings, maxTokens: Number(e.target.value) })
                  }
                  className="w-full h-8 px-2 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[12px] font-mono tabular-nums text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
                >
                  <option value={1024}>1024 токенов</option>
                  <option value={2048}>2048 токенов</option>
                  <option value={4096}>4096 токенов</option>
                </select>
              </div>
            </div>
          )}

          {backendConnected && (
            <button
              type="button"
              onClick={onLogout}
              className="mt-2 w-full h-8 px-2 rounded-lg text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] flex items-center gap-2 transition-colors cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" strokeWidth={1.75} />
              <span>Выйти из сессии</span>
            </button>
          )}
        </div>

        {/* Version Number, Accounting & 1-Click Upgrade */}
        <div className="pt-2.5 border-t border-[var(--border-subtle)]">
          <div className="flex items-center justify-between gap-2 px-1">
            <button
              type="button"
              onClick={() => setVersionLogOpen((v) => !v)}
              title="Показать журнал версий"
              className="flex items-center gap-1.5 text-[12px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer min-w-0"
            >
              <History className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" strokeWidth={1.75} />
              <span className="font-mono tabular-nums font-medium">
                v{versionState.currentVersion}
              </span>
              <span className="text-[11px] text-[var(--text-muted)] tabular-nums truncate">
                · {versionState.history.length} зап.
              </span>
            </button>

            <button
              type="button"
              onClick={onUpgrade}
              disabled={isUpgrading}
              className="h-7 px-2.5 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] disabled:opacity-60 text-[var(--accent-contrast)] text-[12px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            >
              {isUpgrading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <ArrowUpCircle className="w-3.5 h-3.5" strokeWidth={2} />
              )}
              <span>{isUpgrading ? 'Upgrade...' : 'Upgrade'}</span>
            </button>
          </div>

          {upgradeNotice && (
            <div className="mt-1.5 px-1 flex items-center gap-1.5 text-[11.5px] text-[var(--accent-soft-text)]">
              <Check className="w-3.5 h-3.5 shrink-0" strokeWidth={2} />
              <span className="truncate">{upgradeNotice}</span>
            </div>
          )}

          {versionLogOpen && (
            <div className="mt-2 pt-2 border-t border-[var(--border-soft)] max-h-36 overflow-y-auto space-y-1.5 px-1">
              <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                <span>Учёт версий</span>
                <span className="font-mono tabular-nums">{versionState.buildDate}</span>
              </div>
              {versionState.history.map((rec, idx) => (
                <div
                  key={`${rec.version}-${rec.appliedAt}-${idx}`}
                  className="text-[11.5px] leading-snug text-[var(--text-secondary)]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono tabular-nums font-medium text-[var(--text-primary)]">
                      v{rec.version}
                    </span>
                    <span className="font-mono tabular-nums text-[10.5px] text-[var(--text-muted)]">
                      {new Date(rec.appliedAt).toLocaleDateString('ru-RU', {
                        day: '2-digit',
                        month: '2-digit',
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </span>
                  </div>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5">{rec.notes}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop Fixed Sidebar */}
      <div className="hidden lg:block h-full shrink-0">{content}</div>

      {/* Mobile Overlay Drawer */}
      {mobileOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div
            className="fixed inset-0 bg-black/45 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full">{content}</div>
        </div>
      )}
    </>
  );
}
