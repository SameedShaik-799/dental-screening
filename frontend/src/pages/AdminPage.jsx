import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api";
import { StatCard } from "../components/StatCard";
import { formatPercent, formatWhen } from "../utils/classes";

export function AdminPage() {
  const [users, setUsers] = useState([]);
  const [stats, setStats] = useState(null);
  const [activity, setActivity] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");

  function load() {
    Promise.all([api.adminUsers(), api.adminStats(), api.adminPredictions(), api.metrics()])
      .then(([userData, statData, activityData, metricData]) => {
        setUsers(userData.users);
        setStats(statData);
        setActivity(activityData.predictions);
        setMetrics(metricData);
      })
      .catch((err) => setError(err.message));
  }

  useEffect(load, []);

  async function toggle(user) {
    try {
      await api.setUserActive(user.id, !user.is_active);
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  async function remove(user) {
    if (!window.confirm(`Delete ${user.email} and their screenings?`)) return;
    try {
      await api.deleteUser(user.id);
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!stats) return <p className="text-sm text-stone-600">Loading admin view…</p>;

  const classRows = Object.entries(stats.class_counts || {}).map(([class_name, count]) => ({ class_name, count }));
  const metricRows = metrics?.metrics?.length
    ? metrics.metrics
    : metrics?.results?.models
      ? Object.values(metrics.results.models).map((model) => ({
          model_name: model.display_name,
          accuracy: model.accuracy_mean,
          macro_f1: model.macro_f1_mean,
        }))
      : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-4xl">Admin</h1>
        <p className="text-sm text-stone-600">
          Aggregate activity only. Other users’ images are not shown. Model status: {stats.model_loaded ? `loaded (${stats.model_version})` : "not loaded"}.
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        <StatCard label="Users" value={stats.users} hint={`${stats.active_users} active`} />
        <StatCard label="Total screenings" value={stats.total_screenings} />
        <StatCard label="Application" value={stats.model_loaded ? "Model ready" : "API only"} />
      </div>
      <section className="card h-72">
        <h2 className="mb-2 font-display text-2xl">Class distribution</h2>
        <ResponsiveContainer width="100%" height="85%">
          <BarChart data={classRows}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="class_name" />
            <YAxis allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" fill="#0f766e" />
          </BarChart>
        </ResponsiveContainer>
      </section>
      <section className="card overflow-x-auto">
        <h2 className="font-display text-2xl">Model metrics</h2>
        {metricRows.length === 0 ? (
          <p className="mt-2 text-sm text-stone-600">{metrics?.message || "No evaluated model scores yet."}</p>
        ) : (
          <table className="mt-3 w-full text-left text-sm">
            <thead className="text-xs uppercase text-stone-500"><tr><th className="py-2">Model</th><th>Accuracy</th><th>Macro-F1</th></tr></thead>
            <tbody>
              {metricRows.map((row) => (
                <tr key={row.model_name || row.run_name} className="border-t border-stone-100">
                  <td className="py-2">{row.model_name}</td>
                  <td>{row.accuracy == null ? "—" : Number(row.accuracy).toFixed(3)}</td>
                  <td>{row.macro_f1 == null ? "—" : Number(row.macro_f1).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      <section className="card overflow-x-auto">
        <h2 className="font-display text-2xl">Users</h2>
        <table className="mt-3 w-full min-w-[720px] text-left text-sm">
          <thead className="text-xs uppercase text-stone-500">
            <tr><th className="py-2">Name</th><th>Email</th><th>Role</th><th>Active</th><th>Screenings</th><th /></tr>
          </thead>
          <tbody>
            {users.map((user) => (
              <tr key={user.id} className="border-t border-stone-100">
                <td className="py-2">{user.name}</td>
                <td>{user.email}</td>
                <td>{user.role}</td>
                <td>{user.is_active ? "Yes" : "No"}</td>
                <td>{user.screening_count}</td>
                <td className="space-x-3 text-right">
                  <button type="button" className="font-semibold text-tide-800" onClick={() => toggle(user)}>
                    {user.is_active ? "Deactivate" : "Activate"}
                  </button>
                  <button type="button" className="font-semibold text-rose-700" onClick={() => remove(user)}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="card overflow-x-auto">
        <h2 className="font-display text-2xl">Recent activity</h2>
        <table className="mt-3 w-full text-left text-sm">
          <thead className="text-xs uppercase text-stone-500">
            <tr><th className="py-2">When</th><th>Class</th><th>Confidence</th><th>User id</th></tr>
          </thead>
          <tbody>
            {activity.map((row) => (
              <tr key={row.id} className="border-t border-stone-100">
                <td className="py-2">{formatWhen(row.created_at)}</td>
                <td>{row.predicted_class}</td>
                <td>{formatPercent(row.confidence)}</td>
                <td className="font-mono text-xs">{row.user_id}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
