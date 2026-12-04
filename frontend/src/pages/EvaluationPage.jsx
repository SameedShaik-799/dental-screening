import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api";
import { meanStd } from "../utils/classes";

function percent(value) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(2)}%`;
}

export function EvaluationPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.metrics().then(setData).catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!data) return <p className="text-sm text-stone-600">Loading evaluation files…</p>;

  const protocol = data.protocol || {};
  const models = data.results?.models ? Object.values(data.results.models) : [];
  const recipe = models.find((model) => String(model.display_name || "").toLowerCase().includes("recipe")) || models[0];
  const f1Rows = recipe?.seed_averaged_ensemble?.per_class
    ? Object.entries(recipe.seed_averaged_ensemble.per_class).map(([name, stats]) => ({
        name,
        f1: Number(stats.f1 || 0),
      }))
    : [];
  const leakRows = recipe?.leak_bin_summary
    ? Object.entries(recipe.leak_bin_summary).map(([bin, stats]) => ({
        bin,
        accuracy: Number(stats.accuracy_mean || 0),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-4xl">Model evaluation</h1>
        <p className="text-sm text-stone-600">
          Audit and split figures come from the files produced by the data pipeline. Model scores appear only after
          <code className="mx-1">results.json</code> exists.
        </p>
      </div>
      {!data.available ? (
        <p className="card text-sm">{data.message}</p>
      ) : null}
      <section className="grid gap-4 md:grid-cols-3">
        <article className="card">
          <h2 className="font-display text-xl">Audit</h2>
          <ul className="mt-2 space-y-1 text-sm">
            <li>Raw images: {protocol.raw_images ?? "—"}</li>
            <li>Exact redundant copies: {protocol.exact_redundant_copies ?? "—"}</li>
            <li>After MD5 dedup: {protocol.remaining_after_md5 ?? "—"}</li>
            <li>Near-duplicate images: {protocol.near_duplicate_images ?? "—"}</li>
            <li>Cross-class near pairs: {protocol.cross_class_near_duplicate_pairs ?? "—"}</li>
          </ul>
        </article>
        <article className="card">
          <h2 className="font-display text-xl">Split</h2>
          <p className="mt-2 text-sm">Groups: {protocol.total_groups ?? "—"}</p>
          <p className="text-sm">Largest group: {protocol.largest_group_size ?? "—"}</p>
          <p className="text-sm">Test images with any train similarity ≥ 0.95: {percent(protocol.test_any_train_sim_ge_095_share)}</p>
          <SubsetCounts counts={protocol.subset_class_counts} />
        </article>
        <article className="card">
          <h2 className="font-display text-xl">Resolution shortcut</h2>
          <p className="mt-2 text-sm">
            Decision tree: {protocol.resolution_shortcut?.decision_tree_cv_accuracy_mean ?? "—"}
          </p>
          <p className="text-sm">
            Majority baseline: {protocol.resolution_shortcut?.majority_baseline_cv_accuracy_mean ?? "—"}
          </p>
          <p className="mt-2 text-xs text-stone-600">{protocol.resolution_shortcut?.note}</p>
        </article>
      </section>
      {models.length ? (
        <section className="card overflow-x-auto">
          <h2 className="font-display text-2xl">Test metrics from results.json</h2>
          <table className="mt-3 w-full min-w-[640px] text-left text-sm">
            <thead className="text-xs uppercase text-stone-500">
              <tr>
                <th className="py-2">Model</th>
                <th>Seeds</th>
                <th>Accuracy</th>
                <th>Macro-F1</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.display_name} className="border-t border-stone-100">
                  <td className="py-2">{model.display_name}</td>
                  <td>{(model.seeds || []).join(", ")}</td>
                  <td>{meanStd(model.accuracy_mean, model.accuracy_std)}</td>
                  <td>{meanStd(model.macro_f1_mean, model.macro_f1_std)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      ) : null}
      {f1Rows.length ? (
        <section className="card h-80">
          <h2 className="mb-2 font-display text-2xl">Per-class F1</h2>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={f1Rows}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Bar dataKey="f1" fill="#0f766e" />
            </BarChart>
          </ResponsiveContainer>
        </section>
      ) : null}
      {leakRows.length ? (
        <section className="card h-72">
          <h2 className="mb-2 font-display text-2xl">Leak-bin accuracy</h2>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={leakRows}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="bin" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Bar dataKey="accuracy" fill="#115e59" />
            </BarChart>
          </ResponsiveContainer>
        </section>
      ) : null}
    </div>
  );
}

function SubsetCounts({ counts }) {
  if (!counts) return null;
  return (
    <ul className="mt-2 space-y-1 text-xs text-stone-700">
      {Object.entries(counts).map(([split, classes]) => (
          <li key={split}>
            {split}: {classes.total ?? "—"}
          </li>
        ))}
    </ul>
  );
}
