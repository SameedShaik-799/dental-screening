"""Insert model_metrics documents from ai/evaluation/results.json. Refuses to invent numbers."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import load_settings  # noqa: E402
from app.services.database import connect_database, utcnow  # noqa: E402
from app.services.metrics_loader import load_results_file, metrics_documents_from_results  # noqa: E402


def main() -> None:
    settings = load_settings()
    results = load_results_file(settings)
    if not results or not results.get("models"):
        raise SystemExit(
            "results.json is missing or has no models. Run python -m ai.evaluation.evaluate_all first."
        )
    db = connect_database(settings)
    docs = metrics_documents_from_results(results)
    for doc in docs:
        doc["imported_at"] = utcnow()
        db.model_metrics.update_one({"run_name": doc["run_name"]}, {"$set": doc}, upsert=True)
    print(f"Upserted {len(docs)} model_metrics documents from results.json.")


if __name__ == "__main__":
    main()
