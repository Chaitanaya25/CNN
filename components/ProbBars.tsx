// Flat horizontal bars for the ten class probabilities. Widths animate over 200ms.
export function ProbBars({ probs, winner, emphasize }: { probs: ArrayLike<number>; winner: number; emphasize: boolean }) {
  return (
    <ol className="space-y-1" aria-label="Probability for each digit">
      {Array.from({ length: 10 }, (_, d) => {
        const p = probs[d];
        const win = d === winner;
        return (
          <li key={d} className="flex items-center gap-3">
            <span className={`num w-3 text-sm ${win ? "font-bold" : "text-mute"}`}>{d}</span>
            <span className="relative h-3 flex-1 bg-wash">
              <span
                className={`bar-fill absolute inset-y-0 left-0 ${win ? (emphasize ? "bg-accent" : "bg-ink") : "bg-rule-strong"}`}
                style={{ width: `${Math.max(p * 100, p > 0 ? 0.6 : 0)}%` }}
              />
            </span>
            <span className={`num w-14 text-right text-sm ${win ? "font-bold" : "text-mute"}`}>{(p * 100).toFixed(1)}%</span>
          </li>
        );
      })}
    </ol>
  );
}
