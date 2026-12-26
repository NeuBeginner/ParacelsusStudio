import type { ThemeId } from '../types';

export interface ThemeOption {
  id: ThemeId;
  label: string;
  swatch: string;
}

export const THEME_OPTIONS: ThemeOption[] = [
  { id: 'teal', label: 'Бирюзовая', swatch: '#0D7A72' },
  { id: 'blue', label: 'Синяя', swatch: '#1B5FA7' },
  { id: 'gray', label: 'Серая', swatch: '#4B5563' },
  { id: 'dark', label: 'Тёмная', swatch: '#0D1419' },
];

interface ThemeSwitcherProps {
  theme: ThemeId;
  onChange: (theme: ThemeId) => void;
}

export function ThemeSwitcher({ theme, onChange }: ThemeSwitcherProps) {
  return (
    <div>
      <div className="text-[11.5px] font-medium text-[var(--text-muted)] mb-1.5 px-0.5">
        Тема оформления
      </div>
      <div
        role="radiogroup"
        aria-label="Выбор темы оформления"
        className="grid grid-cols-2 gap-1.5"
      >
        {THEME_OPTIONS.map((opt) => {
          const active = theme === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => onChange(opt.id)}
              className={`h-8 px-2.5 rounded-lg text-[12px] font-medium flex items-center gap-2 border transition-colors cursor-pointer whitespace-nowrap ${
                active
                  ? 'bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--accent-soft-text)]'
                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
              }`}
            >
              <span
                aria-hidden="true"
                className="w-3 h-3 rounded-full shrink-0 border border-black/15"
                style={{ backgroundColor: opt.swatch }}
              />
              <span className="truncate">{opt.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
