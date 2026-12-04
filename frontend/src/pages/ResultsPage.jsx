import { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api } from "../services/api";
import { Disclaimer } from "../components/Disclaimer";
import { ProbabilityBars } from "../components/ProbabilityBars";
import { useAuthedImage } from "../hooks/useAuthedImage";
import { formatPercent, formatWhen } from "../utils/classes";

export function ResultsPage() {
  const { id } = useParams();
  const location = useLocation();
  const [record, setRecord] = useState(location.state || null);
  const [error, setError] = useState("");
  const [gradcam, setGradcam] = useState(location.state?.gradcam || "");
  const [note, setNote] = useState(location.state?.gradcam_note || "");
  const [busy, setBusy] = useState(false);
  const imagePath = record?.image_url || (id ? `/predictions/${id}/image` : "");
  const { src } = useAuthedImage(imagePath);

  useEffect(() => {
    if (location.state?.prediction_id) return;
    api.prediction(id).then((data) => setRecord(data.prediction)).catch((err) => setError(err.message));
  }, [id, location.state]);

  async function loadGradcam() {
    setBusy(true);
    setError("");
    try {
      const data = await api.gradcam(id);
      setGradcam(data.gradcam);
      setNote(data.gradcam_note);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  if (error && !record) return <p className="text-rose-700">{error}</p>;
  if (!record) return <p className="text-sm text-stone-600">Loading screening…</p>;

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,280px)_1fr]">
      <div className="space-y-3">
        {src ? <img src={src} alt="Uploaded intraoral photograph" className="w-full rounded-2xl border border-stone-200 object-cover" /> : <div className="h-64 animate-pulse rounded-2xl bg-stone-200" />}
        {gradcam ? <img src={gradcam} alt="Grad-CAM attention overlay" className="w-full rounded-2xl border border-stone-200" /> : null}
      </div>
      <div className="card space-y-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">Screening report</p>
        <h1 className="font-display text-4xl">{record.predicted_class}</h1>
        <p className="text-sm text-stone-600">
          Confidence {formatPercent(record.confidence)} · {record.model || "ConvNeXt-Tiny-Recipe"} · version {record.model_version || "—"} · {formatWhen(record.created_at)}
        </p>
        {record.low_confidence ? (
          <p className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-900">
            Low confidence. The top probability is below the configured threshold. Do not treat this as a firm screening result.
          </p>
        ) : null}
        <ProbabilityBars probabilities={record.class_probabilities} />
        <button type="button" className="btn-ghost" onClick={loadGradcam} disabled={busy}>
          {busy ? "Building map…" : gradcam ? "Refresh attention map" : "Show Grad-CAM attention aid"}
        </button>
        {note ? <p className="text-xs text-stone-600">{note}</p> : null}
        {error ? <p className="text-sm text-rose-700">{error}</p> : null}
        <Disclaimer text={record.disclaimer} />
        <Link to="/history" className="text-sm font-semibold text-tide-800">Back to history</Link>
      </div>
    </div>
  );
}
