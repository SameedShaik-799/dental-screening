# Oral Screen

Leakage-aware screening of intraoral photographs, with a Flask API and a React dashboard. The classifier is ConvNeXt-Tiny trained with EMA weights, CutMix, and stochastic depth. The application is a screening aid. It is not a diagnostic device.

## Completed research pipeline

Phases 1 and 2 have been run on the local Oral Diseases folders. The write-up is `docs/data_report.md`.

- 12,320 class-folder images, YOLO folder excluded
- 1,664 redundant exact copies; 10,264 images after MD5 cleaning
- DINOv2 conflict filter leaves 10,091 images in 2,537 similarity groups
- Split seed 42: train 7,203 / validation 1,439 / test 1,449

Phases 3 and 4 are also complete. All baselines, three-seed ConvNeXt runs, and the matched-schedule ablations were trained and evaluated. Actual metrics, calibration, group-bootstrap confidence intervals, CSV tables, and plots are in `ai/evaluation/`; the paper comparison is in `docs/results_summary.md`. The deployed ConvNeXt recipe artifacts are in `ai/checkpoints/deployed/`.

The backend tests pass (12 tests), the frontend production build succeeds, and the deployed model was loaded for an inference smoke check. Persistent MongoDB import requires a configured `MONGODB_URI`; without one, the documented local demo uses mongomock, which does not persist between processes.

## Layout

```text
frontend/     React, Tailwind, Recharts
backend/      Flask blueprints, tests, admin seed, metrics import
ai/           audit, embeddings, splits, training, evaluation, inference
docs/         SRS, data report, architecture, API, results
```

Datasets, the embedding cache, checkpoints, and `.env` stay out of Git.

## Run the API locally

Python 3.10 or newer. From the project root, with the existing virtual environment:

```powershell
copy .env.example .env
```

For a demo without Atlas, set these in `.env` (the trained model is already included locally):

```text
USE_MONGOMOCK=true
REQUIRE_MODEL=true
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=choose-a-private-password-at-least-8-characters
```

In this demo mode, the API seeds the configured admin account when it starts. Log in with that email/password to view the admin dashboard. User registrations and screenings are shared with the admin while this API process is running, but they are erased when the API restarts. Do not use this in-memory mode for a public deployment where data must persist.

Then:

```powershell
.\.venv\Scripts\python -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python app.py
```

Health check: `http://localhost:5000/api/health`.

For persistent MongoDB use, create or update the first admin with:

```powershell
..\.venv\Scripts\python scripts\create_admin.py
```

`ADMIN_EMAIL` and `ADMIN_PASSWORD` come from `.env`. Registration on the website cannot create an admin.

## Run the website

```powershell
cd frontend
copy .env.example .env
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Register, upload a JPG/PNG/WebP, and open History, Analytics, and Model evaluation.

The deployed ConvNeXt artifact is present at `ai/checkpoints/deployed/`. Keep `REQUIRE_MODEL=true` and set `MODEL_ARTIFACTS_DIR=../ai/checkpoints/deployed` to enable predictions. For a local database-free demo, set `USE_MONGOMOCK=true`; its records are in memory and disappear when the API process stops.

## Train and evaluate

To reproduce the completed training on a Colab T4, open `ai/notebooks/colab_training.ipynb`. It runs:

```text
python -m ai.training.run_all_experiments
python -m ai.evaluation.evaluate_all
```

Seeds are 0, 1, and 2 for ConvNeXt runs. The split seed is 42. Evaluation writes tables and plots under `ai/evaluation/`, exports EMA weights, and rewrites `docs/results_summary.md` from the actual run.

Load those metrics into MongoDB:

```powershell
cd backend
..\.venv\Scripts\python scripts\import_metrics.py
```

## Tests

```powershell
cd backend
..\.venv\Scripts\python -m pytest
```

Tests use an in-memory database and a fake predictor. They cover registration, login, bad credentials, upload rejection, history, deletion, cross-user access, admin 403, logout, and the rule that missing `results.json` does not invent scores.

## Deploy

- Frontend: Vercel, root directory `frontend`. Set `VITE_API_BASE_URL` to the public API origin plus `/api`. `vercel.json` rewrites client routes to `index.html`.
- Backend: Render, using `render.yaml`. The demo blueprint uses in-memory mongomock so no Atlas account is needed; user and screening records are lost when the service restarts. The deployed model checkpoint is tracked with Git LFS and pulled during the Render build. Use a 2 GB Render instance for model inference; the 512 MB free instance is too small for the loaded model. Render generates the deployment admin password, which is separate from the local demo password.
- Frontend: Set Vercel's `VITE_API_BASE_URL` to the Render service URL ending in `/api`, and set Render's `CORS_ORIGINS` to the Vercel site URL. The local `.env` and `guide.md` are excluded from Git; the latter contains local demo credentials.
- Persistent database (optional for the demo): To retain users and screenings across restarts, configure MongoDB Atlas by setting `USE_MONGOMOCK=false` and providing `MONGODB_URI`; the default Render demo mode is not persistent.

## Disclaimer

Every screening response includes: screening aid only, not a diagnosis; consult a dentist.
