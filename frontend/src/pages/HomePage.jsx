import { Link } from "react-router-dom";
import { Disclaimer } from "../components/Disclaimer";
import { PublicLayout } from "../layouts/PublicLayout";

export function HomePage() {
  return (
    <PublicLayout>
      <section className="mx-auto grid max-w-6xl gap-10 px-4 py-14 md:grid-cols-[1.3fr_0.7fr] md:items-end">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.18em] text-tide-800">
            B.Tech research implementation
          </p>
          <h1 className="mt-3 font-display text-5xl leading-tight text-ink">
            Leakage-aware screening of intraoral photographs.
          </h1>
          <p className="mt-4 max-w-xl text-lg text-stone-700">
            Upload one photograph. A ConvNeXt-Tiny model, trained with a group-aware split,
            returns six-class probabilities. The result is a screening aid for study and demonstration.
          </p>
          <div className="mt-6 flex gap-3">
            <Link to="/register" className="btn-primary">
              Create an account
            </Link>
            <Link to="/login" className="btn-ghost">
              Log in
            </Link>
          </div>
        </div>
        <Disclaimer />
      </section>
      <section className="mx-auto grid max-w-6xl gap-4 px-4 pb-16 md:grid-cols-2">
        <article className="card">
          <h2 className="font-display text-2xl">What it does</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-stone-700">
            <li>Classifies one JPG, PNG, or WebP into Calculus, Caries, Discoloration, Gingivitis, Hypodontia, or Ulcer.</li>
            <li>Shows all six probabilities, a low-confidence warning, and the model version.</li>
            <li>Stores your own history so you can review or delete it.</li>
            <li>Reports evaluation by leak-score bin once training results exist.</li>
          </ul>
        </article>
        <article className="card">
          <h2 className="font-display text-2xl">What it does not do</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-stone-700">
            <li>It does not diagnose disease or replace a dentist.</li>
            <li>It does not take symptoms, book appointments, or triage urgency.</li>
            <li>It does not follow a patient across visits.</li>
            <li>Labels come from a public photo collection and are not clinically verified.</li>
          </ul>
        </article>
      </section>
    </PublicLayout>
  );
}
