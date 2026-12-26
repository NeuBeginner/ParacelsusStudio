import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowLeft,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileText,
  Loader2,
} from 'lucide-react';
import { PROFILE_BY_ID, SPECIALTY_BY_ID } from '../data/specialties';
import type { ChatMessage, ConsultationSession } from '../types';
import { ClinicalMarkdown } from './ClinicalMarkdown';
import { SpecialtyIcon } from './SpecialtyIcon';

interface ConsultationViewProps {
  session: ConsultationSession;
  onSelectStarterPrompt: (prompt: string) => void;
  onBackToCatalog: () => void;
}

function formatElapsedClock(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function parseStreamStatus(raw: string): {
  stage: string;
  progress: number | null;
  detail: string;
  step: number | null;
} {
  const [leftPart, ...rest] = raw.split(' — ');
  const detail = rest.join(' — ').trim();
  const pctMatch = leftPart.match(/\((\d+(?:\.\d+)?)%\)/);
  const progress = pctMatch ? Math.min(100, Math.max(0, Math.round(Number(pctMatch[1])))) : null;
  const stage = leftPart.replace(/\s*\(\d+(?:\.\d+)?%\)\s*/, '').trim() || raw.trim();
  const step =
    progress == null
      ? null
      : progress < 10
        ? 1
        : progress < 45
          ? 2
          : progress < 80
            ? 3
            : 4;
  return { stage, progress, detail, step };
}

function LiveStreamStatus({
  statusText,
  startedAtMs,
}: {
  statusText: string;
  startedAtMs: number;
}) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [stageChangedAtMs, setStageChangedAtMs] = useState(() => Date.now());

  useEffect(() => {
    setStageChangedAtMs(Date.now());
  }, [statusText]);

  useEffect(() => {
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const parsed = parseStreamStatus(statusText);
  const elapsedSec = Math.max(0, Math.floor((nowMs - startedAtMs) / 1000));
  const stageAgeSec = Math.max(0, Math.floor((nowMs - stageChangedAtMs) / 1000));

  const activityHint =
    stageAgeSec >= 6
      ? `процесс активен · ${stageAgeSec} с на этапе`
      : 'процесс активен';

  return (
    <div className="mb-3.5 rounded-xl bg-[var(--bg-muted-panel)] border border-[var(--border-subtle)] px-3.5 py-3 space-y-2">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)] shrink-0" />
          <span className="text-[13px] font-medium text-[var(--text-primary)] truncate">
            {parsed.stage}
          </span>
          {parsed.progress != null && (
            <span className="text-[12px] font-mono tabular-nums font-semibold text-[var(--accent)] shrink-0">
              {parsed.progress}%
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0 text-[11.5px] font-mono tabular-nums text-[var(--text-muted)]">
          {parsed.step != null && (
            <span className="hidden sm:inline text-[var(--text-secondary)]">
              Шаг {parsed.step}/4
            </span>
          )}
          <span className="text-[var(--text-primary)]">{formatElapsedClock(elapsedSec)}</span>
        </div>
      </div>

      {/* Animated Progress Bar */}
      <div className="h-1.5 w-full rounded-full bg-[var(--border-subtle)] overflow-hidden">
        {parsed.progress != null ? (
          <div
            className="h-full bg-[var(--accent)] warmup-bar-shimmer transition-all duration-700"
            style={{ width: `${Math.max(8, parsed.progress)}%` }}
          />
        ) : (
          <div className="h-full rounded-full bg-[var(--accent)] warmup-bar-indeterminate" />
        )}
      </div>

      {/* Step Segments + Live Activity Detail */}
      <div className="flex items-center justify-between gap-3 text-[11.5px] text-[var(--text-muted)]">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            aria-hidden="true"
            className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse shrink-0"
          />
          <span className="truncate">
            {parsed.detail ? `${parsed.detail} · ${activityHint}` : activityHint}
          </span>
        </div>

        {parsed.step != null && (
          <div className="flex items-center gap-1 shrink-0" aria-hidden="true">
            {[1, 2, 3, 4].map((idx) => (
              <span
                key={idx}
                className={`h-1 w-3.5 rounded-full transition-colors ${
                  idx < parsed.step!
                    ? 'bg-[var(--accent)]'
                    : idx === parsed.step
                      ? 'bg-[var(--accent)]/60 animate-pulse'
                      : 'bg-[var(--border-subtle)]'
                }`}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function AssistantMessageCard({
  message,
  onPauseAutoScroll,
}: {
  message: ChatMessage;
  onPauseAutoScroll?: () => void;
}) {
  const [thinkingOpen, setThinkingOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <article className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-5 sm:p-6">
      {/* Assistant Header */}
      <div className="flex items-center justify-between gap-3 mb-3.5 pb-3 border-b border-[var(--border-soft)]">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden="true"
            className="w-7 h-7 rounded-lg bg-[var(--accent-soft)] text-[var(--accent-soft-text)] flex items-center justify-center shrink-0"
          >
            <svg viewBox="0 0 24 24" className="w-3.5 h-3.5" fill="none" stroke="currentColor" strokeWidth="2.4">
              <path d="M12 5v14M5 12h14" strokeLinecap="round" />
            </svg>
          </span>
          <div className="flex items-center gap-2 text-[13px]">
            <span className="font-semibold text-[var(--text-primary)]">Парацельс</span>
            <span aria-hidden="true" className="text-[var(--text-muted)]">
              ·
            </span>
            <span className="text-[var(--text-muted)] tabular-nums">
              {new Date(message.createdAt).toLocaleTimeString('ru-RU', {
                hour: '2-digit',
                minute: '2-digit',
              })}
            </span>
          </div>
        </div>

        {message.text && !message.isStreaming && (
          <button
            type="button"
            onClick={handleCopy}
            className="px-2.5 py-1 rounded-lg text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-[var(--accent)]" />
                <span>Скопировано</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" strokeWidth={1.75} />
                <span>Копировать</span>
              </>
            )}
          </button>
        )}
      </div>

      {/* Live Warmup / Stream Status */}
      {message.isStreaming && message.statusText && !message.text && (
        <LiveStreamStatus statusText={message.statusText} startedAtMs={message.createdAt} />
      )}

      {/* Collapsible Clinical Reasoning */}
      {message.thinking && (
        <div className="mb-4 rounded-xl bg-[var(--bg-muted-panel)] border border-[var(--border-subtle)]">
          <button
            type="button"
            onClick={() => setThinkingOpen((v) => !v)}
            className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 text-left text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <span className="flex items-center gap-2">
              {thinkingOpen ? (
                <ChevronDown className="w-3.5 h-3.5 text-[var(--accent)]" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5 text-[var(--accent)]" />
              )}
              <span>Ход клинического рассуждения</span>
            </span>
            <span className="text-[11.5px] font-mono tabular-nums text-[var(--text-muted)]">
              {message.isStreaming && !message.text ? 'анализ...' : `${message.thinking.length} симв.`}
            </span>
          </button>
          {thinkingOpen && (
            <div
              onMouseDown={(e) => {
                if (e.button === 0) onPauseAutoScroll?.();
              }}
              className="px-3.5 pb-3 pt-1 border-t border-[var(--border-soft)] text-[13px] leading-relaxed text-[var(--text-secondary)] whitespace-pre-wrap"
            >
              {message.thinking}
            </div>
          )}
        </div>
      )}

      {/* Main Clinical Answer */}
      {message.text && (
        <div
          onMouseDown={(e) => {
            if (e.button === 0) onPauseAutoScroll?.();
          }}
        >
          <ClinicalMarkdown content={message.text} />
        </div>
      )}

      {/* Error State */}
      {message.error && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2.5 rounded-xl bg-[var(--danger-bg)] border border-[var(--danger-border)] px-3.5 py-3 text-[13px] text-[var(--danger-text)]"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{message.error}</span>
        </div>
      )}

      {/* Quiet Token Usage Metadata */}
      {message.usage && !message.isStreaming && (
        <div className="mt-4 pt-3 border-t border-[var(--border-soft)] flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] font-mono tabular-nums text-[var(--text-muted)]">
          {message.usage.prompt_tokens != null && (
            <span>Вход: {message.usage.prompt_tokens} ток.</span>
          )}
          {message.usage.completion_tokens != null && (
            <>
              <span aria-hidden="true">·</span>
              <span>Ответ: {message.usage.completion_tokens} ток.</span>
            </>
          )}
        </div>
      )}
    </article>
  );
}

export function ConsultationView({
  session,
  onSelectStarterPrompt,
  onBackToCatalog,
}: ConsultationViewProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const autoScrollPausedRef = useRef(false);
  const prevMessageCountRef = useRef(session.messages.length);
  const [autoScrollPaused, setAutoScrollPaused] = useState(false);

  const specialty = session.specialtyId ? SPECIALTY_BY_ID[session.specialtyId] : null;
  const profile = specialty ? PROFILE_BY_ID[specialty.profileId] : null;
  const lastMessage = session.messages[session.messages.length - 1];
  const isStreaming = Boolean(lastMessage?.isStreaming);

  const getScrollContainer = useCallback((): HTMLElement | null => {
    return (rootRef.current?.closest('main') as HTMLElement | null) ?? null;
  }, []);

  const pauseAutoScroll = useCallback(() => {
    if (!autoScrollPausedRef.current) {
      autoScrollPausedRef.current = true;
      setAutoScrollPaused(true);
    }
    const container = getScrollContainer();
    if (container) {
      // Immediately cancel any ongoing smooth scroll animation
      container.scrollTop = container.scrollTop;
    }
  }, [getScrollContainer]);

  const resumeAutoScroll = useCallback(() => {
    autoScrollPausedRef.current = false;
    setAutoScrollPaused(false);
    const container = getScrollContainer();
    if (container) {
      container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
    } else {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [getScrollContainer]);

  // Reset pause when switching consultations
  useEffect(() => {
    autoScrollPausedRef.current = false;
    setAutoScrollPaused(false);
    prevMessageCountRef.current = session.messages.length;
  }, [session.id]);

  // Pause auto-scroll on mouse wheel (down or up) or touch drag
  useEffect(() => {
    const container = getScrollContainer();
    if (!container) return;

    const handleWheel = (e: WheelEvent) => {
      if (e.deltaY !== 0) {
        pauseAutoScroll();
      }
    };
    const handleTouchMove = () => {
      pauseAutoScroll();
    };

    container.addEventListener('wheel', handleWheel, { passive: true });
    container.addEventListener('touchmove', handleTouchMove, { passive: true });
    return () => {
      container.removeEventListener('wheel', handleWheel);
      container.removeEventListener('touchmove', handleTouchMove);
    };
  }, [getScrollContainer, pauseAutoScroll]);

  // Resume following automatically when a new message is added (e.g., user sends a prompt)
  useEffect(() => {
    if (session.messages.length > prevMessageCountRef.current) {
      autoScrollPausedRef.current = false;
      setAutoScrollPaused(false);
      const container = getScrollContainer();
      if (container) {
        container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
      } else {
        bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
      }
    }
    prevMessageCountRef.current = session.messages.length;
  }, [session.messages.length, getScrollContainer]);

  // Follow streamed tokens only while auto-scroll is not paused by user
  useEffect(() => {
    if (autoScrollPausedRef.current) return;
    const container = getScrollContainer();
    if (container) {
      container.scrollTop = container.scrollHeight;
    } else {
      bottomRef.current?.scrollIntoView({ behavior: 'auto' });
    }
  }, [lastMessage?.text, lastMessage?.thinking, getScrollContainer]);

  return (
    <div ref={rootRef} className="w-full max-w-[920px] mx-auto px-5 sm:px-8 pt-6 pb-8">
      {/* Specialty Clinical Context Panel */}
      {specialty && (
        <section className="mb-6 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-5 sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-start gap-3.5 min-w-0">
              <div
                aria-hidden="true"
                className="w-11 h-11 rounded-xl bg-[var(--accent-soft)] text-[var(--accent-soft-text)] flex items-center justify-center shrink-0 mt-0.5"
              >
                <SpecialtyIcon name={specialty.iconName} className="w-5 h-5" />
              </div>
              <div className="min-w-0">
                {profile && (
                  <div className="text-[12px] font-medium text-[var(--text-muted)] mb-1">
                    {profile.number}. {profile.title}
                  </div>
                )}
                <h1 className="text-[20px] sm:text-[22px] font-bold text-[var(--text-primary)] leading-snug">
                  {specialty.name}
                </h1>
                <p className="mt-1.5 text-[14px] text-[var(--text-secondary)] leading-relaxed">
                  {specialty.description}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onBackToCatalog}
              className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] text-[12.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Сменить профиль</span>
            </button>
          </div>

          <div className="mt-4 pt-4 border-t border-[var(--border-soft)] flex items-start gap-2.5 text-[13px] text-[var(--text-secondary)]">
            <FileText className="w-4 h-4 text-[var(--accent)] shrink-0 mt-0.5" strokeWidth={1.75} />
            <span>
              <strong className="font-medium text-[var(--text-primary)]">Что полезно приложить: </strong>
              {specialty.intakeHint}
            </span>
          </div>

          {/* Starter Prompts */}
          {session.messages.length === 0 && (
            <div className="mt-5 pt-4 border-t border-[var(--border-soft)]">
              <div className="text-[12px] font-medium text-[var(--text-muted)] mb-2.5">
                Типовые клинические запросы
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                {specialty.starterPrompts.map((prompt, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onSelectStarterPrompt(prompt)}
                    className="group text-left p-3.5 rounded-xl bg-[var(--bg-muted-panel)] hover:bg-[var(--accent-soft)] border border-[var(--border-subtle)] hover:border-[var(--accent-border)] transition-colors flex flex-col justify-between gap-2 cursor-pointer"
                  >
                    <span className="text-[13px] leading-snug text-[var(--text-body)] group-hover:text-[var(--accent-soft-text)]">
                      {prompt}
                    </span>
                    <ArrowUpRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--accent)] self-end" />
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Empty general consultation state */}
      {!specialty && session.messages.length === 0 && (
        <section className="mb-6 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-6">
          <h1 className="text-[20px] font-bold text-[var(--text-primary)]">
            Общая клиническая консультация
          </h1>
          <p className="mt-1.5 text-[14px] text-[var(--text-secondary)] leading-relaxed">
            Опишите жалобы, прикрепите анализы, медицинский снимок (PNG/JPEG/DICOM) или выберите
            направление из каталога клиники.
          </p>
          <button
            type="button"
            onClick={onBackToCatalog}
            className="mt-4 px-3.5 py-2 rounded-lg bg-[var(--accent-soft)] hover:bg-[var(--accent-soft-hover)] text-[var(--accent-soft-text)] text-[13px] font-medium transition-colors cursor-pointer"
          >
            Выбрать медицинское направление
          </button>
        </section>
      )}

      {/* Messages Thread */}
      <div className="space-y-4">
        {session.messages.map((msg) =>
          msg.role === 'user' ? (
            <div key={msg.id} className="flex justify-end">
              <div className="max-w-[85%] bg-[var(--user-bubble-bg)] border border-[var(--user-bubble-border)] rounded-2xl px-4.5 py-3.5 text-[var(--text-primary)]">
                {msg.images && msg.images.length > 0 && (
                  <div className="flex flex-wrap gap-2 mb-2.5">
                    {msg.images.map((img) => (
                      <figure
                        key={img.id}
                        className="rounded-xl overflow-hidden border border-[var(--user-bubble-border)] bg-[var(--bg-surface)] max-w-[200px]"
                      >
                        <img
                          src={img.dataUrl}
                          alt={img.name}
                          referrerPolicy="no-referrer"
                          className="w-full max-h-[160px] object-cover"
                        />
                        <figcaption className="px-2 py-1 text-[11px] font-mono text-[var(--text-secondary)] truncate">
                          {img.dicomMeta
                            ? `${img.dicomMeta.modality} · ${img.width}×${img.height}`
                            : img.name}
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                )}

                {msg.audios && msg.audios.length > 0 && (
                  <div className="space-y-2 mb-2.5">
                    {msg.audios.map((aud) => (
                      <div
                        key={aud.id}
                        className="rounded-xl bg-[var(--bg-surface)] border border-[var(--user-bubble-border)] p-2.5"
                      >
                        <div className="text-[11.5px] text-[var(--text-secondary)] mb-1 truncate">
                          {aud.name}
                          {aud.durationSec != null ? ` · ${aud.durationSec} с` : ''}
                        </div>
                        <audio controls src={aud.dataUrl} className="h-8 w-full max-w-[260px]" />
                      </div>
                    ))}
                  </div>
                )}

                {msg.text && (
                  <p className="text-[14.5px] leading-[1.6] whitespace-pre-wrap">{msg.text}</p>
                )}
              </div>
            </div>
          ) : (
            <AssistantMessageCard
              key={msg.id}
              message={msg}
              onPauseAutoScroll={msg.isStreaming ? pauseAutoScroll : undefined}
            />
          ),
        )}
      </div>

      {isStreaming && autoScrollPaused && (
        <div className="sticky bottom-4 mt-3 flex justify-end pointer-events-none z-20">
          <button
            type="button"
            onClick={resumeAutoScroll}
            className="pointer-events-auto h-8 px-3 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] hover:border-[var(--accent)] shadow-md text-[12px] font-medium text-[var(--text-primary)] flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            <ArrowDown className="w-3.5 h-3.5 text-[var(--accent)]" strokeWidth={2} />
            <span>К концу ответа</span>
          </button>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
