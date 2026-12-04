import { CLASS_ORDER, formatPercent } from "../utils/classes";

export function ProbabilityBars({ probabilities }) {
  const rows = CLASS_ORDER.map((name) => ({
    name,
    value: Number(probabilities?.[name] ?? 0),
  }));
  return (
    <ul className="space-y-2">
      {rows.map((row) => (
        <li key={row.name}>
          <div className="mb-1 flex justify-between text-sm">
            <span>{row.name}</span>
            <span className="tabular-nums text-stone-600">{formatPercent(row.value)}</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-stone-200">
            <div
              className="h-full rounded-full bg-tide-700"
              style={{ width: `${Math.max(0, Math.min(1, row.value)) * 100}%` }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}
