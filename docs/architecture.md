# Architecture

Oral Screen is a screening decision-support web application. It classifies one intraoral photograph into six public-dataset classes and stores the result for the signed-in user. It is not a diagnostic device.

## Layers

```text
React (Vite, Tailwind, Recharts)
        |  HTTPS JSON + multipart, JWT bearer
Flask API (blueprints, validation, rate limits)
        |                |
        |                +-- PyTorch / timm predictor (loaded once)
        |
MongoDB Atlas (or mongomock in tests)
private image files on the API host
```

The API never retrains. Training and evaluation are offline scripts under `ai/`.

## Request path for a screening

1. The user logs in. The API returns a JWT. Public registration always stores `role=user`.
2. The upload page sends `multipart/form-data` field `image`.
3. The API checks content type from the bytes, size (5 MB), decodability, and a minimum side of 64 px, then strips EXIF and stores a JPEG under `backend/storage/images`.
4. The predictor resizes to 224×224, applies ImageNet normalization, and returns six softmax probabilities. Temperature scaling uses the value fitted on validation only.
5. The screening document is inserted in MongoDB. The user sees class, probabilities, confidence, model version, a low-confidence warning when the top probability is below 0.60, and the disclaimer.
6. Image bytes are returned only to the owner through an authenticated URL. Admin activity lists omit image references.

## Data protocol (offline)

Phase 1 hashes the Kaggle Oral Diseases folders, removes cross-label exact duplicates, and logs perceptual near-duplicates. Phase 2 embeds the cleaned images with DINOv2, removes cross-class conflicts at cosine similarity 0.95, clusters within class at 0.88, and assigns groups with `StratifiedGroupKFold` (k=7, seed 42). Leak scores compare each validation or test image with same-class training images.

Observed counts are in `docs/data_report.md`. They differ from the paper’s published counts and are the numbers this project reports.

## Model artifacts

The deployed directory `ai/checkpoints/deployed/` must contain:

- `convnext_recipe.pt` (EMA weights)
- `label_map.json`
- `training_config.json`
- `temperature.json`
- `model_version.txt`

If any file is missing and `REQUIRE_MODEL=true`, the API refuses to start. Set `REQUIRE_MODEL=false` to run the rest of the API before training finishes. `/api/predict` then returns HTTP 503.

## Roles

| Role | How it is created | Landing page |
|---|---|---|
| user | `POST /api/auth/register` | `/dashboard` |
| admin | `backend/scripts/create_admin.py` | `/admin` |

`/api/admin/*` returns 403 for a non-admin token. Password hashes are never included in JSON responses.
