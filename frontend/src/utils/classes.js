export const CLASS_ORDER = [
  "Calculus",
  "Caries",
  "Discoloration",
  "Gingivitis",
  "Hypodontia",
  "Ulcer",
];

export const DISCLAIMER =
  "Screening aid only, not a diagnosis; consult a dentist. This tool does not replace a clinical examination.";

export function formatPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${(number * 100).toFixed(1)}%`;
}

export function formatWhen(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleString();
}

export function meanStd(mean, std) {
  if (mean == null) return "—";
  const base = Number(mean).toFixed(3);
  if (std == null) return base;
  return `${base} ± ${Number(std).toFixed(3)}`;
}
