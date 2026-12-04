import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../services/api";
import { Disclaimer } from "../components/Disclaimer";

const CONSENT_KEY = "dental_screening_consent_v1";

export function UploadPage() {
  const navigate = useNavigate();
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [consent, setConsent] = useState(() => localStorage.getItem(CONSENT_KEY) === "yes");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview);
  }, [preview]);

  function choose(next) {
    setError("");
    if (!next) {
      setFile(null);
      return;
    }
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    if (next.type && !allowed.includes(next.type)) {
      setError("Choose a JPG, PNG, or WebP image.");
      return;
    }
    if (next.size > 5 * 1024 * 1024) {
      setError("The file must be 5 MB or smaller.");
      return;
    }
    setFile(next);
    setPreview(URL.createObjectURL(next));
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (!file) {
      setError("Choose an image first.");
      return;
    }
    if (!consent) {
      setError("Consent is required before the first upload.");
      return;
    }
    localStorage.setItem(CONSENT_KEY, "yes");
    setBusy(true);
    setError("");
    try {
      const result = await api.predict(file);
      navigate(`/results/${result.prediction_id}`, { state: result });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={onSubmit} className="mx-auto max-w-2xl space-y-4">
      <h1 className="font-display text-4xl">Upload</h1>
      <p className="text-sm text-stone-600">One intraoral photograph. The server checks file content, size, and that the image can be decoded.</p>
      <label
        className="card block cursor-pointer border-dashed text-center"
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          choose(event.dataTransfer.files?.[0]);
        }}
      >
        <input
          className="sr-only"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          onChange={(event) => choose(event.target.files?.[0])}
        />
        <p className="font-semibold">Drop a photo here or click to browse</p>
        <p className="mt-1 text-sm text-stone-600">JPG, PNG, or WebP, up to 5 MB, at least 64 px on each side.</p>
        {preview ? <img src={preview} alt="Selected preview" className="mx-auto mt-4 max-h-72 rounded-lg object-contain" /> : null}
      </label>
      <label className="flex items-start gap-2 text-sm">
        <input
          type="checkbox"
          className="mt-1"
          checked={consent}
          onChange={(event) => setConsent(event.target.checked)}
        />
        <span>
          I consent to storing this image and the screening record on my account. I can delete both later.
          This is not a clinical diagnosis.
        </span>
      </label>
      <Disclaimer />
      {error ? <p className="text-sm text-rose-700">{error}</p> : null}
      <button className="btn-primary" type="submit" disabled={busy || !file}>
        {busy ? "Analyzing…" : "Analyze"}
      </button>
    </form>
  );
}
