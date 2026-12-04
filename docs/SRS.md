# SOFTWARE REQUIREMENTS SPECIFICATION (SRS) v1.0
## AI-Based Dental Screening from Intraoral Photographs: Leakage-Aware Evaluation and a Stable ConvNeXt

- **Project type:** B.Tech CSE major project (research implementation + web application)
- **Model:** ConvNeXt-Tiny with the stable training recipe (EMA weights + CutMix + stochastic depth)
- **Stack:** Python, PyTorch, timm, scikit-learn, Flask, React.js, Tailwind CSS, MongoDB Atlas

---

## 0. Build Phases & Engineering Rules
- Build in order; finish and verify each phase before the next:
  - **Phase 1:** Dataset audit (exact and near duplicates, label conflicts, resolution shortcut check).
  - **Phase 2:** Group-aware split from DINOv2 embeddings, leak scores, leak bins.
  - **Phase 3:** Model training (baselines, plain ConvNeXt-Tiny, recipe, ablations) as scripts plus one Google Colab-ready notebook.
  - **Phase 4:** Evaluation (all metrics, tables, plots saved to `ai/evaluation/`).
  - **Phase 5:** Flask backend (auth, predict, history, admin) loading saved model artifacts at startup.
  - **Phase 6:** React frontend (all pages in Section 12).
  - **Phase 7:** MongoDB integration, tests, README, deployment config.
- Never hardcode metrics from the paper; every reported number must come from an actual run.
- Use seeds `0, 1, 2` for model runs and seed `42` for the split; log library versions.
- Do not guess folder names, image counts or class names; inspect the dataset first and document findings in `docs/data_report.md`.
- Write verification scripts for all "verify" checkpoints and record results.
- Keep code modular, typed where practical, and secrets only in `.env`.
- Screening decision-support tool only, not a diagnostic device; display disclaimer on every result.

## 1. Introduction
### 1.1 Purpose
- Classify an intraoral photograph into one of six oral conditions.
- Reproduce the leakage-aware evaluation protocol as a reusable pipeline.
- Deliver an interactive web app for upload, prediction, history, analytics, evaluation reporting, and admin monitoring.
- Store users, uploads, predictions, and model metrics in MongoDB.

### 1.2 Scope & Intended Users
- **Input:** One intraoral photograph (JPG/PNG/WebP, <= 5 MB, >= 64 px min side).
- **Output:** Predicted class, six-class probabilities, confidence, low-confidence flag, model version, disclaimer.
- **Out of scope:** Clinical diagnosis, symptoms input, follow-up image analysis, triage rules, appointment booking, real clinical deployment.
- **Intended users:** Students/researchers, general users (preliminary screening), dentists (demo role), system administrators.

## 2. Dataset & Data Protocol
- **Source:** Kaggle "Oral Diseases" (`salmansajid05/oral-diseases`). Separate YOLO-annotated folder (mixed conditions) is NOT used.
- **Fixed Class Index Order (`label_map.json`):** `0 = Calculus`, `1 = Caries`, `2 = Discoloration`, `3 = Gingivitis`, `4 = Hypodontia`, `5 = Ulcer`.
- **Duplicate & Conflict Audit:** MD5 exact duplicates (remove cross-class exact duplicates completely, keep one copy of same-class exact duplicates); 64-bit pHash near-duplicates (Hamming distance <= 6).
- **DINOv2 Embedding Similarity:** DINOv2 ViT-S/14 at 224x224, L2-normalized; similarity = max cosine over 5 views (identity, hflip, vflip, rot90, rot270). Cross-class pairs >= 0.95 removed.
- **Group-Aware Split:** Within each class, average-linkage agglomerative clustering at cosine similarity threshold `0.88` (distance threshold `0.12`). `StratifiedGroupKFold(k=7, random_state=42)` (1 fold test, 1 fold val, 5 folds train).
- **Leak Score & Bins:** Highest same-class training similarity for val/test images; bins: low (< 0.85), mid (0.85–0.90), high (>= 0.90).
- **Resolution Shortcut Check:** Shallow decision tree on `(width, height, aspect_ratio)` with grouped CV vs majority-class baseline; cache resized `256x256` RGB images prior to training.

## 3. Model Specification & Evaluation
- **Models:** ResNet50, EfficientNet-B2, ConvNeXt-Tiny (plain: 12 epochs, LR 3e-4, seeds 0,1,2; recipe: CutMix 50%, stochastic depth 0.1, EMA decay 0.998, 15 epochs, LR 2e-4, seeds 0,1,2).
- **Matched-Schedule Ablation:** 15 epochs, LR 2e-4, seeds 0,1,2 for: `plain`, `+EMA only`, `+CutMix only`, `+stochastic depth only`, `full recipe`; plus `plain` at 12 epochs / 3e-4 vs 15 epochs / 2e-4.
- **Common Setup:** AdamW (wd 0.05), OneCycleLR (10% warmup), CrossEntropyLoss (label smoothing 0.1, class weights proportional to `sqrt(1 / class_freq)`), best val macro-F1 checkpoint, mixed precision, effective batch size 64.
- **Calibration:** 10-bin ECE on seed-averaged probabilities; temperature scaling fit on validation set only.
- **Evaluation:** Accuracy, macro-F1, per-class P/R/F1, row-normalized confusion matrices, leak-bin accuracy & macro-F1, OvR ROC AUC, ECE, group-resampled 95% bootstrap CIs, plots in `ai/evaluation/`, results in `ai/evaluation/results.json` and `docs/results_summary.md`.

## 4. Web Application & Deployment
- **Backend:** Flask REST API blueprints, JWT auth, bcrypt, rate limiting, EXIF stripping, private image storage, MongoDB Atlas (`dental_screening` DB: `users`, `screenings`, `model_metrics`), inference via `ai/inference/`.
- **Frontend:** React + Vite + Tailwind CSS + Recharts. Pages: Home, Login/Register, Dashboard, Upload, Results (with optional Grad-CAM toggle), Analytics, History, Model Evaluation, Profile, Admin Dashboard.
- **Deployment:** Frontend on Vercel, Backend on Render (or equivalent), Database on MongoDB Atlas.
