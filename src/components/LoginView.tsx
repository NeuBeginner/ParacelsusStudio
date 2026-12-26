import { useState, type FormEvent } from 'react';
import { Lock } from 'lucide-react';
import { loginWithPassword } from '../services/paracelsusApi';
import type { ThemeId } from '../types';
import { ParacelsusMedallion } from './ParacelsusMedallion';
import { ThemeSwitcher } from './ThemeSwitcher';

interface LoginViewProps {
  theme: ThemeId;
  onChangeTheme: (theme: ThemeId) => void;
  onSuccess: () => void;
}

export function LoginView({ theme, onChangeTheme, onSuccess }: LoginViewProps) {
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!password.trim() || loading) return;
    setLoading(true);
    setError(null);
    const result = await loginWithPassword(password);
    setLoading(false);
    if (result.ok) {
      onSuccess();
    } else {
      setError(result.error || 'Неверный PIN-код или пароль');
    }
  };

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] flex items-center justify-center p-6">
      <div className="w-full max-w-[400px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-7">
        <div className="flex flex-col items-center text-center mb-6">
          <ParacelsusMedallion size="login" />
          <p className="mt-2.5 text-[12.5px] text-[var(--text-muted)]">
            Клинический AI-ассистент
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label
              htmlFor="clinic-password"
              className="block text-[13px] font-medium text-[var(--text-body)] mb-1.5"
            >
              Код доступа или пароль
            </label>
            <div className="relative">
              <Lock
                className="w-4 h-4 text-[var(--text-muted)] absolute left-3.5 top-1/2 -translate-y-1/2"
                strokeWidth={1.75}
              />
              <input
                id="clinic-password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoFocus
                placeholder="Введите пароль сессии"
                className="w-full h-11 pl-10 pr-3.5 rounded-xl bg-[var(--bg-muted-panel)] border border-[var(--border-subtle)] text-[14px] text-[var(--text-primary)] placeholder:text-[var(--text-placeholder)] focus:outline-none focus:border-[var(--accent)] focus:bg-[var(--bg-surface)] focus:ring-2 focus:ring-[var(--accent-ring)] transition-colors"
              />
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="text-[13px] text-[var(--danger-text)] bg-[var(--danger-bg)] border border-[var(--danger-border)] rounded-lg px-3.5 py-2.5"
            >
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading || !password.trim()}
            className="w-full h-11 rounded-xl bg-[var(--accent)] hover:bg-[var(--accent-hover)] disabled:opacity-50 text-[var(--accent-contrast)] text-[14px] font-medium transition-colors cursor-pointer"
          >
            {loading ? 'Проверка доступа...' : 'Войти в рабочую среду'}
          </button>
        </form>

        <div className="mt-5 pt-5 border-t border-[var(--border-soft)]">
          <ThemeSwitcher theme={theme} onChange={onChangeTheme} />
        </div>

        <p className="mt-4 text-[12px] text-[var(--text-muted)] leading-relaxed">
          Доступ защищён подписанной сессией. Материалы консультации носят справочный характер и не
          заменяют очный приём врача.
        </p>
      </div>
    </div>
  );
}
