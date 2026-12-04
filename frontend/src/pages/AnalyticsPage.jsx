import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api";

export function AnalyticsPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.dashboard().then(setData).catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!data) return <p className="text-sm text-stone-600">Loading analytics…</p>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-4xl">Analytics</h1>
        <p className="text-sm text-stone-600">Charts use only the screenings stored on your account.</p>
      </div>
      <section className="card h-80">
        <h2 className="mb-3 font-display text-2xl">Class distribution</h2>
        <ResponsiveContainer width="100%" height="85%">
          <BarChart data={data.class_counts}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="class_name" />
            <YAxis allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" fill="#0f766e" />
          </BarChart>
        </ResponsiveContainer>
      </section>
      <section className="card h-80">
        <h2 className="mb-3 font-display text-2xl">Confidence distribution</h2>
        <ResponsiveContainer width="100%" height="85%">
          <BarChart data={data.confidence_histogram}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="bucket" />
            <YAxis allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" fill="#115e59" />
          </BarChart>
        </ResponsiveContainer>
      </section>
      <section className="card h-80">
        <h2 className="mb-3 font-display text-2xl">Screenings over time</h2>
        <ResponsiveContainer width="100%" height="85%">
          <LineChart data={data.screenings_over_time}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="date" />
            <YAxis allowDecimals={false} />
            <Tooltip />
            <Line type="monotone" dataKey="count" stroke="#134e4a" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </section>
    </div>
  );
}
