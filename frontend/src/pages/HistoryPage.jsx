import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../services/api";
import { ScreeningThumb } from "../components/ScreeningThumb";
import { formatPercent, formatWhen } from "../utils/classes";

export function HistoryPage() {
  const navigate = useNavigate();
  const [rows, setRows] = useState(null);
  const [error, setError] = useState("");

  function load() {
    api.predictions().then((data) => setRows(data.predictions)).catch((err) => setError(err.message));
  }

  useEffect(load, []);

  async function remove(id) {
    if (!window.confirm("Delete this screening and its image?")) return;
    try {
      await api.deletePrediction(id);
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!rows) return <p className="text-sm text-stone-600">Loading history…</p>;

  return (
    <div className="space-y-4">
      <h1 className="font-display text-4xl">History</h1>
      <div className="card overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-sm">
          <thead className="text-xs uppercase tracking-wide text-stone-500">
            <tr>
              <th className="py-2">Image</th>
              <th>Class</th>
              <th>Confidence</th>
              <th>When</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={5} className="py-6 text-stone-600">
                  No screenings yet. <Link className="font-semibold text-tide-800" to="/upload">Upload a photo</Link>
                </td>
              </tr>
            ) : null}
            {rows.map((row) => (
              <tr key={row.id} className="border-t border-stone-100">
                <td className="py-2"><ScreeningThumb imageUrl={row.image_url} alt="" /></td>
                <td>{row.predicted_class}{row.low_confidence ? " (low confidence)" : ""}</td>
                <td>{formatPercent(row.confidence)}</td>
                <td>{formatWhen(row.created_at)}</td>
                <td className="space-x-3 text-right">
                  <button type="button" className="font-semibold text-tide-800" onClick={() => navigate(`/results/${row.id}`)}>View</button>
                  <button type="button" className="font-semibold text-rose-700" onClick={() => remove(row.id)}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
