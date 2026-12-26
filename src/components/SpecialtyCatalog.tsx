import { useMemo, useState } from 'react';
import { ArrowRight, Search, X } from 'lucide-react';
import { ALL_SPECIALTIES, MEDICAL_PROFILES } from '../data/specialties';
import type { MedicalSpecialty, ProfileCategoryId } from '../types';
import { SpecialtyIcon } from './SpecialtyIcon';

interface SpecialtyCatalogProps {
  onSelectSpecialty: (specialty: MedicalSpecialty) => void;
}

function pluralizeSpecialties(count: number): string {
  const mod10 = count % 10;
  const mod100 = count % 100;
  if (mod10 === 1 && mod100 !== 11) return `${count} направление`;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return `${count} направления`;
  return `${count} направлений`;
}

export function SpecialtyCatalog({ onSelectSpecialty }: SpecialtyCatalogProps) {
  const [activeProfile, setActiveProfile] = useState<'all' | ProfileCategoryId>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const normalizedQuery = searchQuery.trim().toLowerCase();

  const visibleProfiles = useMemo(() => {
    return MEDICAL_PROFILES.filter(
      (profile) => activeProfile === 'all' || profile.id === activeProfile,
    )
      .map((profile) => {
        if (!normalizedQuery) return profile;
        const filtered = profile.specialties.filter((spec) => {
          const hay = [spec.name, spec.description, ...spec.keywords]
            .join(' ')
            .toLowerCase();
          return hay.includes(normalizedQuery);
        });
        return { ...profile, specialties: filtered };
      })
      .filter((profile) => profile.specialties.length > 0);
  }, [activeProfile, normalizedQuery]);

  const totalMatches = useMemo(
    () => visibleProfiles.reduce((acc, p) => acc + p.specialties.length, 0),
    [visibleProfiles],
  );

  return (
    <div className="w-full max-w-[1160px] mx-auto px-5 sm:px-8 pt-7 pb-12">
      {/* Clinical Intro Header */}
      <div className="mb-7">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs font-medium text-[var(--text-muted)] mb-2">
          <span>Клиническая навигация</span>
          <span aria-hidden="true">·</span>
          <span className="tabular-nums">{ALL_SPECIALTIES.length} направлений</span>
          <span aria-hidden="true">·</span>
          <span>Текст, анализы, DICOM и аудио</span>
        </div>
        <h1 className="text-2xl sm:text-[28px] font-bold tracking-[-0.02em] text-[var(--text-primary)] leading-tight">
          Выберите медицинское направление
        </h1>
        <p className="mt-2 text-[15px] text-[var(--text-secondary)] max-w-3xl leading-relaxed">
          Укажите клинический профиль для структурированного разбора симптомов, лабораторных
          анализов и медицинских снимков — или сразу опишите задачу в строке ввода ниже.
        </p>
      </div>

      {/* Search & Profile Filter Bar */}
      <div className="flex flex-col gap-3.5 mb-8">
        <div className="relative max-w-xl">
          <Search
            className="w-4 h-4 text-[var(--text-muted)] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
            strokeWidth={1.75}
          />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Поиск направления, органа или обследования (например: ЭКГ, щитовидная, кожа, МРТ)..."
            aria-label="Поиск медицинского направления"
            className="w-full h-11 pl-10 pr-10 rounded-xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[14px] text-[var(--text-primary)] placeholder:text-[var(--text-placeholder)] focus:outline-none focus:border-[var(--accent)] focus:ring-2 focus:ring-[var(--accent-ring)] transition-colors"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery('')}
              aria-label="Очистить поиск"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 w-7 h-7 flex items-center justify-center rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Interactive Profile Filter Controls */}
        <div
          role="tablist"
          aria-label="Фильтр по медицинскому профилю"
          className="flex items-center gap-1.5 overflow-x-auto pb-1 -mx-1 px-1"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeProfile === 'all'}
            onClick={() => setActiveProfile('all')}
            className={`px-3.5 py-2 rounded-lg text-[13px] font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              activeProfile === 'all'
                ? 'bg-[var(--accent)] text-[var(--accent-contrast)]'
                : 'bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
            }`}
          >
            Все профили ({ALL_SPECIALTIES.length})
          </button>

          {MEDICAL_PROFILES.map((profile) => {
            const isSelected = activeProfile === profile.id;
            return (
              <button
                key={profile.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => setActiveProfile(profile.id)}
                className={`px-3.5 py-2 rounded-lg text-[13px] font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-[var(--accent)] text-[var(--accent-contrast)]'
                    : 'bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
                }`}
              >
                <span className="tabular-nums opacity-75 mr-1.5">{profile.number}.</span>
                {profile.shortLabel}
                <span className="tabular-nums opacity-75 ml-1.5">
                  ({profile.specialties.length})
                </span>
              </button>
            );
          })}
        </div>

        {normalizedQuery && (
          <div className="text-xs text-[var(--text-muted)] tabular-nums">
            Найдено: {pluralizeSpecialties(totalMatches)} по запросу «{searchQuery.trim()}»
          </div>
        )}
      </div>

      {/* Empty Search Result */}
      {visibleProfiles.length === 0 ? (
        <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-8 text-center">
          <p className="text-[15px] font-medium text-[var(--text-primary)]">
            По запросу «{searchQuery.trim()}» направления не найдены
          </p>
          <p className="mt-1.5 text-[13.5px] text-[var(--text-secondary)]">
            Попробуйте другое ключевое слово или сбросьте фильтр, чтобы просмотреть все{' '}
            {ALL_SPECIALTIES.length} направлений клиники.
          </p>
          <button
            type="button"
            onClick={() => {
              setSearchQuery('');
              setActiveProfile('all');
            }}
            className="mt-4 px-4 py-2 rounded-lg bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-[var(--accent-contrast)] text-[13px] font-medium transition-colors cursor-pointer"
          >
            Показать все направления
          </button>
        </div>
      ) : (
        <div className="space-y-10">
          {visibleProfiles.map((profile) => (
            <section key={profile.id} aria-labelledby={`profile-${profile.id}`}>
              {/* Profile Section Header */}
              <div className="pb-3.5 mb-4 border-b border-[var(--border-subtle)]">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2
                    id={`profile-${profile.id}`}
                    className="text-[18px] sm:text-[19px] font-semibold text-[var(--text-primary)] tracking-[-0.01em]"
                  >
                    <span className="font-mono tabular-nums text-[var(--accent)] text-[15px] mr-2.5">
                      {profile.number}.
                    </span>
                    {profile.title}
                  </h2>
                  <span className="text-xs font-medium text-[var(--text-muted)] tabular-nums whitespace-nowrap">
                    {pluralizeSpecialties(profile.specialties.length)}
                  </span>
                </div>
                <p className="mt-1.5 text-[14px] text-[var(--text-secondary)] leading-relaxed max-w-4xl">
                  {profile.description}
                </p>
              </div>

              {/* Clean Clinical Specialty Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3.5">
                {profile.specialties.map((specialty) => (
                  <button
                    key={specialty.id}
                    type="button"
                    onClick={() => onSelectSpecialty(specialty)}
                    className="group text-left bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-5 flex flex-col justify-between gap-3.5 hover:border-[var(--accent-border)] hover:bg-[var(--bg-surface-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] transition-all duration-150 cursor-pointer"
                  >
                    <div className="flex flex-col gap-2.5">
                      <div className="flex items-start justify-between gap-3">
                        <h3 className="text-[15px] font-semibold text-[var(--text-primary)] group-hover:text-[var(--accent)] leading-snug transition-colors">
                          {specialty.name}
                        </h3>
                        <span
                          aria-hidden="true"
                          className="w-8 h-8 rounded-lg bg-[var(--accent-soft)] text-[var(--accent-soft-text)] flex items-center justify-center shrink-0 group-hover:bg-[var(--accent)] group-hover:text-[var(--accent-contrast)] transition-colors"
                        >
                          <SpecialtyIcon name={specialty.iconName} className="w-4 h-4" />
                        </span>
                      </div>
                      <p className="text-[13.5px] leading-[1.55] text-[var(--text-secondary)]">
                        {specialty.description}
                      </p>
                    </div>

                    <div className="pt-2.5 border-t border-[var(--border-soft)] flex items-center justify-between text-[12.5px] font-medium text-[var(--text-muted)] group-hover:text-[var(--accent)] transition-colors">
                      <span>Открыть консультацию</span>
                      <ArrowRight
                        className="w-3.5 h-3.5 transition-transform duration-150 group-hover:translate-x-0.5"
                        strokeWidth={1.75}
                      />
                    </div>
                  </button>
                ))}
              </div>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
