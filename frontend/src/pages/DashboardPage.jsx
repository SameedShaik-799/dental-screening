import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../services/api";
import { StatCard } from "../components/StatCard";
import { ScreeningThumb } from "../components/ScreeningThumb";
import { formatPercent, formatWhen } from "../utils/classes";

export function DashboardPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.dashboard().then(setData).catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!data) return <p className="text-sm text-stone-600">Loading dashboard…</p>;

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-4xl">Dashboard</h1>
          <p className="text-sm text-stone-600">Counts are from your own screenings.</p>
        </div>
        <Link to="/upload" className="btn-primary">New screening</Link>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        <StatCard label="Total screenings" value={data.total_screenings} />
        <StatCard label="Average confidence" value={formatPercent(data.average_confidence)} />
        <StatCard label="Predicted classes" value={data.class_counts.length} hint="Distinct labels in your history" />
      </div>
      <section className="card">
        <h2 className="font-display text-2xl">Counts per predicted class</h2>
        <ul className="mt-3 grid gap-2 sm:grid-cols-2">
          {data.class_counts.length === 0 ? <li className="text-sm text-stone-600">No screenings yet.</li> : null}
          {data.class_counts.map((row) => (
            <li key={row.class_name} className="flex justify-between rounded-lg bg-stone-50 px-3 py-2 text-sm">
              <span>{row.class_name}</span>
              <span className="font-semibold">{row.count}</span>
            </li>
          ))}
        </ul>
      </section>
      <section className="card">
        <h2 className="font-display text-2xl">Recent screenings</h2>
        <ul className="mt-3 divide-y divide-stone-100">
          {data.recent_screenings.map((item) => (
            <li key={item.id} className="flex items-center gap-3 py-3">
              <ScreeningThumb imageUrl={item.image_url} alt={item.predicted_class} />
              <div className="min-w-0 flex-1">
                <p className="font-semibold">{item.predicted_class}</p>
                <p className="text-sm text-stone-600">{formatPercent(item.confidence)} · {formatWhen(item.created_at)}</p>
              </div>
              <Link className="text-sm font-semibold text-tide-800" to={`/results/${item.id}`}>View</Link>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
