import { useCallback, useEffect, useRef, useState } from 'react';
import { LayoutGrid, Menu, Plus } from 'lucide-react';
import { Composer } from './components/Composer';
import { ConsultationView } from './components/ConsultationView';
import { LoginView } from './components/LoginView';
import { Sidebar } from './components/Sidebar';
import { SpecialtyCatalog } from './components/SpecialtyCatalog';
import { PROFILE_BY_ID } from './data/specialties';
import { getInitialVersionState } from './data/version';
import {
  checkBackendAuth,
  fetchVersionState,
  fetchWarmupStatus,
  logoutSession,
  runOneClickUpgrade,
  streamConsultationChat,
  triggerWarmup,
} from './services/paracelsusApi';
import type {
  AudioAttachment,
  ChatMessage,
  ConsultationSession,
  ImageAttachment,
  MedicalSpecialty,
  ModelSettings,
  ThemeId,
  VersionState,
  WarmupStatus,
} from './types';

const STORAGE_SESSIONS_KEY = 'paracelsus_sessions_v2';
const STORAGE_SETTINGS_KEY = 'paracelsus_settings_v2';
const STORAGE_THEME_KEY = 'paracelsus_theme_v1';

const DEFAULT_SETTINGS: ModelSettings = {
  model: 'e4b-cpu',
  enableThinking: true,
  temperature: 0.3,
  maxTokens: 2048,
};

function loadSessions(): ConsultationSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_SESSIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadSettings(): ModelSettings {
  try {
    const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function loadTheme(): ThemeId {
  try {
    const raw = localStorage.getItem(STORAGE_THEME_KEY);
    if (raw === 'teal' || raw === 'blue' || raw === 'gray' || raw === 'dark') {
      return raw;
    }
  } catch {
    // ignore
  }
  return 'teal';
}

export default function App() {
  const [authChecked, setAuthChecked] = useState(false);
  const [backendConnected, setBackendConnected] = useState(false);
  const [gpuEnabled, setGpuEnabled] = useState(false);
  const [authenticated, setAuthenticated] = useState(true);

  const [sessions, setSessions] = useState<ConsultationSession[]>(loadSessions);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [showingCatalog, setShowingCatalog] = useState(true);
  const [settings, setSettings] = useState<ModelSettings>(loadSettings);
  const [theme, setTheme] = useState<ThemeId>(loadTheme);
  const [versionState, setVersionState] = useState<VersionState>(getInitialVersionState);
  const [isUpgrading, setIsUpgrading] = useState(false);
  const [upgradeNotice, setUpgradeNotice] = useState<string | null>(null);
  const [warmupStatus, setWarmupStatus] = useState<WarmupStatus | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(STORAGE_THEME_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  useEffect(() => {
    let active = true;
    checkBackendAuth().then(async (res) => {
      if (!active) return;
      setBackendConnected(res.connected);
      setGpuEnabled(res.gpuEnabled);
      setAuthenticated(res.authenticated);
      setAuthChecked(true);
      if (res.authenticated) {
        const ver = await fetchVersionState(res.connected);
        if (active) setVersionState(ver);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SESSIONS_KEY, JSON.stringify(sessions.slice(0, 40)));
    } catch {
      // storage quota full
    }
  }, [sessions]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(settings));
    } catch {
      // ignore
    }
  }, [settings]);

  // Initial check + automatic background warmup when model changes or auth completes
  useEffect(() => {
    if (!backendConnected || !authenticated) return;
    let cancelled = false;

    const initCheck = async () => {
      try {
        let status = await fetchWarmupStatus(settings.model, true);
        if (cancelled) return;
        if (status.state === 'idle') {
          status = await triggerWarmup(settings.model, true);
          if (cancelled) return;
        }
        setWarmupStatus(status);
      } catch {
        // ignore transient initial check errors
      }
    };

    initCheck();
    return () => {
      cancelled = true;
    };
  }, [backendConnected, authenticated, settings.model]);

  // Continuous resilient polling whenever warmupStatus is in 'warming' state (from initial boot, Warmup, or Upgrade)
  const warmupState = warmupStatus?.state;
  useEffect(() => {
    if (!backendConnected || !authenticated || warmupState !== 'warming') return;
    let cancelled = false;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const next = await fetchWarmupStatus(settings.model, true);
        if (cancelled) return;
        setWarmupStatus(next);
        if (next.state === 'warming') {
          timer = window.setTimeout(poll, 1800);
        }
      } catch {
        // Retry on transient network hiccups instead of freezing forever
        if (!cancelled) {
          timer = window.setTimeout(poll, 2800);
        }
      }
    };

    timer = window.setTimeout(poll, 1400);
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [backendConnected, authenticated, settings.model, warmupState]);

  const activeSession = sessions.find((s) => s.id === activeSessionId) || null;

  const handleWarmup = useCallback(async () => {
    try {
      const st = await triggerWarmup(settings.model, backendConnected);
      setWarmupStatus(st);
    } catch (err) {
      setWarmupStatus({
        model: settings.model,
        state: 'error',
        progress: 0,
        stage: 'Ошибка предзагрузки',
        detail: (err as Error).message,
      });
    }
  }, [settings.model, backendConnected]);

  const handleUpgrade = useCallback(async () => {
    if (isUpgrading) return;
    setIsUpgrading(true);
    setUpgradeNotice(null);
    try {
      const result = await runOneClickUpgrade(versionState, settings.model, backendConnected);
      setVersionState(result.state);
      setUpgradeNotice(result.message || `Обновлено до v${result.state.currentVersion}`);
      if (result.reloadRequired) {
        if ('caches' in window) {
          try {
            const keys = await window.caches.keys();
            await Promise.all(keys.map((k) => window.caches.delete(k)));
          } catch {
            // ignore
          }
        }
        window.setTimeout(() => window.location.reload(), 700);
        return;
      }
      window.setTimeout(() => setUpgradeNotice(null), 5000);
      if (backendConnected) {
        const [authRes, st] = await Promise.all([
          checkBackendAuth(),
          fetchWarmupStatus(settings.model, true),
        ]);
        setGpuEnabled(authRes.gpuEnabled);
        setWarmupStatus(st);
      }
    } catch (err) {
      setUpgradeNotice((err as Error).message || 'Не удалось обновить');
    } finally {
      setIsUpgrading(false);
    }
  }, [isUpgrading, versionState, settings.model, backendConnected]);

  const handleSelectSpecialty = useCallback((specialty: MedicalSpecialty) => {
    const profile = PROFILE_BY_ID[specialty.profileId];
    const newSession: ConsultationSession = {
      id: crypto.randomUUID(),
      title: specialty.name,
      specialtyId: specialty.id,
      specialtyName: specialty.name,
      profileTitle: profile?.title || null,
      messages: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    setSessions((prev) => [newSession, ...prev]);
    setActiveSessionId(newSession.id);
    setShowingCatalog(false);
  }, []);

  const handleNewConsultation = useCallback(() => {
    setShowingCatalog(true);
    setActiveSessionId(null);
  }, []);

  const handleSelectSession = useCallback((id: string) => {
    setActiveSessionId(id);
    setShowingCatalog(false);
  }, []);

  const handleDeleteSession = useCallback(
    (id: string) => {
      setSessions((prev) => prev.filter((s) => s.id !== id));
      if (activeSessionId === id) {
        setActiveSessionId(null);
        setShowingCatalog(true);
      }
    },
    [activeSessionId],
  );

  const handleStopStream = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }, []);

  const sendMessage = useCallback(
    async (payload: {
      text: string;
      images: ImageAttachment[];
      audios: AudioAttachment[];
    }) => {
      let targetSession = activeSession;
      let targetId: string;

      if (!targetSession || showingCatalog) {
        const titleFromText =
          payload.text.slice(0, 48) ||
          payload.images[0]?.name ||
          payload.audios[0]?.name ||
          'Клиническая консультация';
        const created: ConsultationSession = {
          id: crypto.randomUUID(),
          title: titleFromText,
          specialtyId: null,
          specialtyName: null,
          profileTitle: null,
          messages: [],
          createdAt: Date.now(),
          updatedAt: Date.now(),
        };
        targetSession = created;
        targetId = created.id;
        setSessions((prev) => [created, ...prev]);
        setActiveSessionId(created.id);
        setShowingCatalog(false);
      } else {
        targetId = targetSession.id;
      }

      const userMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'user',
        text: payload.text,
        images: payload.images,
        audios: payload.audios,
        createdAt: Date.now(),
      };

      const assistantMsgId = crypto.randomUUID();
      const assistantPlaceholder: ChatMessage = {
        id: assistantMsgId,
        role: 'assistant',
        text: '',
        thinking: '',
        createdAt: Date.now(),
        isStreaming: true,
        statusText: 'Подключение к ассистенту...',
      };

      const conversationHistory = [...targetSession.messages, userMsg];
      const nextTitle =
        targetSession.messages.length === 0 && payload.text
          ? payload.text.slice(0, 52)
          : targetSession.title;

      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                title: nextTitle,
                updatedAt: Date.now(),
                messages: [...s.messages, userMsg, assistantPlaceholder],
              }
            : s,
        ),
      );

      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === targetId
              ? {
                  ...s,
                  updatedAt: Date.now(),
                  messages: s.messages.map((m) => (m.id === assistantMsgId ? updater(m) : m)),
                }
              : s,
          ),
        );
      };

      await streamConsultationChat({
        messages: conversationHistory,
        specialtyId: targetSession.specialtyId,
        settings,
        backendConnected,
        signal: controller.signal,
        callbacks: {
          onStatus: (statusText) => updateAssistant((m) => ({ ...m, statusText })),
          onThinking: (delta) =>
            updateAssistant((m) => ({
              ...m,
              thinking: (m.thinking || '') + delta,
            })),
          onContent: (delta) =>
            updateAssistant((m) => ({
              ...m,
              text: m.text + delta,
            })),
          onUsage: (usage) => updateAssistant((m) => ({ ...m, usage })),
          onError: (error) => updateAssistant((m) => ({ ...m, error, isStreaming: false })),
          onDone: () => {
            updateAssistant((m) => ({ ...m, isStreaming: false, statusText: undefined }));
            setIsStreaming(false);
            abortRef.current = null;
          },
        },
      });
    },
    [activeSession, showingCatalog, settings, backendConnected],
  );

  const handleLogout = async () => {
    await logoutSession();
    setAuthenticated(false);
  };

  if (!authChecked) {
    return (
      <div className="min-h-screen bg-[var(--bg-canvas)] flex items-center justify-center text-[14px] text-[var(--text-secondary)]">
        Загрузка клинической среды...
      </div>
    );
  }

  if (backendConnected && !authenticated) {
    return (
      <LoginView
        theme={theme}
        onChangeTheme={setTheme}
        onSuccess={() => setAuthenticated(true)}
      />
    );
  }

  return (
    <div className="h-screen w-screen overflow-hidden flex bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        showingCatalog={showingCatalog}
        settings={settings}
        theme={theme}
        versionState={versionState}
        isUpgrading={isUpgrading}
        upgradeNotice={upgradeNotice}
        warmupStatus={warmupStatus}
        backendConnected={backendConnected}
        gpuEnabled={gpuEnabled}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onOpenCatalog={() => setShowingCatalog(true)}
        onNewConsultation={handleNewConsultation}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
        onChangeSettings={setSettings}
        onChangeTheme={setTheme}
        onUpgrade={handleUpgrade}
        onWarmup={handleWarmup}
        onLogout={handleLogout}
      />

      {/* Main Clinical Workspace */}
      <div className="flex-1 min-w-0 h-full flex flex-col">
        {/* Clean Single-Row Top Bar */}
        <header className="h-14 px-4 sm:px-8 bg-[var(--bg-surface)] border-b border-[var(--border-subtle)] flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Открыть навигацию"
              className="lg:hidden w-9 h-9 rounded-lg flex items-center justify-center text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] shrink-0 cursor-pointer"
            >
              <Menu className="w-5 h-5" strokeWidth={1.75} />
            </button>

            <nav aria-label="Текущий раздел" className="flex items-center gap-2 text-[14px] min-w-0">
              <span className="font-semibold text-[var(--text-primary)] whitespace-nowrap">
                Парацельс Studio
              </span>
              <span aria-hidden="true" className="text-[var(--text-muted)]">
                /
              </span>
              <span className="text-[var(--text-secondary)] truncate">
                {showingCatalog
                  ? 'Медицинские направления'
                  : activeSession?.specialtyName || activeSession?.title || 'Консультация'}
              </span>
            </nav>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {showingCatalog ? (
              <button
                type="button"
                onClick={() => {
                  const created: ConsultationSession = {
                    id: crypto.randomUUID(),
                    title: 'Общая консультация',
                    specialtyId: null,
                    specialtyName: null,
                    profileTitle: null,
                    messages: [],
                    createdAt: Date.now(),
                    updatedAt: Date.now(),
                  };
                  setSessions((prev) => [created, ...prev]);
                  setActiveSessionId(created.id);
                  setShowingCatalog(false);
                }}
                className="h-9 px-3.5 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-[var(--accent-contrast)] text-[13px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              >
                <Plus className="w-4 h-4" strokeWidth={2} />
                <span>Свободный запрос</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setShowingCatalog(true)}
                className="h-9 px-3.5 rounded-lg border border-[var(--border-subtle)] hover:border-[var(--accent)] text-[var(--text-primary)] text-[13px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              >
                <LayoutGrid className="w-3.5 h-3.5 text-[var(--accent)]" strokeWidth={1.75} />
                <span>Все направления</span>
              </button>
            )}
          </div>
        </header>

        {/* Scrollable Viewport with Persistent Paracelsus Watermark Backdrop */}
        <div className="relative flex-1 min-h-0 flex flex-col overflow-hidden">
          <div
            aria-hidden="true"
            className="pointer-events-none select-none absolute inset-0 flex items-center justify-center overflow-hidden z-0"
          >
            <img
              src="/src/assets/images/paracelsus_engraving_1798281326325.jpg"
              alt=""
              referrerPolicy="no-referrer"
              className="w-[460px] max-w-[78vw] max-h-[72vh] object-contain paracelsus-watermark-img"
            />
          </div>

          <main className="relative z-10 flex-1 overflow-y-auto">
            {showingCatalog || !activeSession ? (
              <SpecialtyCatalog onSelectSpecialty={handleSelectSpecialty} />
            ) : (
              <ConsultationView
                session={activeSession}
                onSelectStarterPrompt={(prompt) =>
                  sendMessage({ text: prompt, images: [], audios: [] })
                }
                onBackToCatalog={() => setShowingCatalog(true)}
              />
            )}
          </main>
        </div>

        {/* Persistent Clinical Multimodal Composer */}
        <Composer
          modelKey={settings.model}
          enableThinking={settings.enableThinking}
          backendConnected={backendConnected}
          gpuEnabled={gpuEnabled}
          warmupStatus={warmupStatus}
          isStreaming={isStreaming}
          placeholder={
            !showingCatalog && activeSession?.specialtyName
              ? `Задайте вопрос по профилю «${activeSession.specialtyName}» или приложите анализы / снимки...`
              : 'Опишите симптомы, вставьте результаты анализов или прикрепите снимок (DICOM, PNG, JPG)...'
          }
          onChangeModel={(model) => setSettings((prev) => ({ ...prev, model }))}
          onToggleThinking={() =>
            setSettings((prev) => ({ ...prev, enableThinking: !prev.enableThinking }))
          }
          onSend={sendMessage}
          onStop={handleStopStream}
        />
      </div>
    </div>
  );
}
