import { DISCLAIMER } from "../utils/classes";

export function Disclaimer({ text = DISCLAIMER }) {
  return (
    <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-950">
      {text}
    </p>
  );
}
