export function StatCard({ label, value, hint }) {
  return (
    <div className="card">
      <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">{label}</p>
      <p className="mt-2 font-display text-3xl text-tide-900">{value}</p>
      {hint ? <p className="mt-1 text-sm text-stone-600">{hint}</p> : null}
    </div>
  );
}
