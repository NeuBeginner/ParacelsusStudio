interface ParacelsusMedallionProps {
  size?: 'sidebar' | 'login';
  className?: string;
}

export function ParacelsusMedallion({
  size = 'sidebar',
  className = '',
}: ParacelsusMedallionProps) {
  const isLogin = size === 'login';

  return (
    <div className={`flex flex-col items-center text-center select-none ${className}`}>
      {/* Outer dashed concentric ring */}
      <div
        className={`relative rounded-full border border-dashed border-[var(--medallion-ring-outer)] flex items-center justify-center transition-colors duration-200 group-hover:border-[var(--medallion-ring-inner)] ${
          isLogin ? 'w-[126px] h-[126px] p-[6px]' : 'w-[136px] h-[136px] p-[7px]'
        }`}
      >
        {/* Inner solid concentric ring */}
        <div className="w-full h-full rounded-full border border-[var(--medallion-ring-inner)] p-[5px] flex items-center justify-center">
          {/* Luminous radial medallion disc & masked copperplate engraving */}
          <div className="w-full h-full rounded-full paracelsus-medallion-disc overflow-hidden flex items-center justify-center">
            <img
              src="/src/assets/images/paracelsus_engraving_1798281326325.jpg"
              alt="Парацельс (1493 — 1541)"
              referrerPolicy="no-referrer"
              className="w-[92%] h-[92%] object-contain object-center translate-y-[2%] paracelsus-medallion-img"
            />
          </div>
        </div>
      </div>

      {/* Classical serif title & historical dates */}
      <span
        className={`font-[family-name:var(--font-serif)] font-bold uppercase tracking-[0.26em] pl-[0.26em] text-[var(--medallion-title)] leading-none ${
          isLogin ? 'mt-3 text-[13.5px]' : 'mt-3.5 text-[13.5px]'
        }`}
      >
        PARACELSUS
      </span>
      <span
        className={`font-[family-name:var(--font-serif)] font-normal tracking-[0.14em] pl-[0.14em] text-[var(--medallion-dates)] leading-none tabular-nums ${
          isLogin ? 'mt-1.5 text-[11px]' : 'mt-2 text-[11.5px]'
        }`}
      >
        1493 — 1541
      </span>
    </div>
  );
}
