// Hand-written SVG / CSS-grid charts. Server-renderable, no libraries.

export function LineChart({
  title, series, yMin, yMax, yTicks, format,
}: {
  title: string;
  series: { name: string; values: number[]; color: string; width?: number; dash?: string }[];
  yMin: number; yMax: number; yTicks: number[]; format: (v: number) => string;
}) {
  const W = 520, H = 250, L = 52, R = 14, T = 12, B = 36;
  const n = series[0].values.length;
  const x = (i: number) => L + (i / (n - 1)) * (W - L - R);
  const y = (v: number) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
  const xt = [1, 5, 10, 15, 20, 25, 30].filter((t) => t <= n);
  return (
    <figure>
      <figcaption className="label mb-1">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}. ${series.map((s) => `${s.name} ends at ${format(s.values[n - 1])}`).join(", ")}.`} className="h-auto w-full">
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="#d6cfbf" strokeWidth="1" />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" fontSize="15" fill="#5c574e" fontFamily="var(--font-jetbrains)">{format(t)}</text>
          </g>
        ))}
        {xt.map((t) => (
          <text key={t} x={x(t - 1)} y={H - 14} textAnchor="middle" fontSize="15" fill="#5c574e" fontFamily="var(--font-jetbrains)">{t}</text>
        ))}
        <text x={W - R} y={H - 1} textAnchor="end" fontSize="13" fill="#5c574e" fontFamily="var(--font-jetbrains)">epoch</text>
        {series.map((s) => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash}
            strokeLinejoin="round" points={s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} />
        ))}
      </svg>
      <div className="num mt-1 flex gap-5 text-xs">
        {series.map((s) => (
          <span key={s.name} className="flex items-center gap-1.5">
            <svg width="22" height="6" aria-hidden><line x1="0" x2="22" y1="3" y2="3" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} /></svg>
            {s.name}
          </span>
        ))}
      </div>
    </figure>
  );
}

/** Confusion matrix as a flat grid. Diagonal = ink, mistakes = accent. */
export function ConfusionGrid({
  matrix, labels, caption, cell = "2rem", head = "1.2rem",
}: { matrix: number[][]; labels: string[]; caption: string; cell?: string; head?: string }) {
  const n = matrix.length;
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <figure>
      <figcaption className="label mb-2">{caption}</figcaption>
      <div className="flex gap-2">
        <p className="label [writing-mode:vertical-rl] rotate-180 self-center">True</p>
        <div>
          <div className="grid" style={{ gridTemplateColumns: `${head} repeat(${n}, minmax(0, ${cell}))` }} role="table" aria-label={caption}>
            <div role="row" className="contents">
              <span role="columnheader" aria-hidden />
              {labels.map((l) => <span role="columnheader" key={l} className="num pb-1 text-center text-[0.6875rem] text-mute">{l}</span>)}
            </div>
            {matrix.map((row, i) => (
              <div key={i} role="row" className="contents">
                <span role="rowheader" className="num flex items-center text-[0.6875rem] text-mute">{labels[i]}</span>
                {row.map((v, j) => {
                  const frac = rowTotals[i] ? v / rowTotals[i] : 0;
                  const diag = i === j;
                  const style = v === 0
                    ? { background: "transparent" }
                    : diag
                      ? { background: `rgba(22,22,26,${0.12 + 0.88 * frac})`, color: frac > 0.45 ? "#f4f1ea" : "#16161a" }
                      : { background: "#c13a22", color: "#fff" };
                  return (
                    <span key={j} role="cell" style={{ ...style, aspectRatio: "1" }}
                      className="num flex items-center justify-center border border-rule text-[0.6875rem] sm:text-xs">
                      {v === 0 ? <span className="text-rule-strong">·</span> : v}
                    </span>
                  );
                })}
              </div>
            ))}
          </div>
          <p className="label mt-1 text-center">Predicted</p>
        </div>
      </div>
    </figure>
  );
}

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="border-t border-ink pt-2">
      <p className="label">{label}</p>
      <p className="num mt-1 text-3xl font-medium">{value}</p>
      {note && <p className="mt-0.5 text-xs text-mute">{note}</p>}
    </div>
  );
}
