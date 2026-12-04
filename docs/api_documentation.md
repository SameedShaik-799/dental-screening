# API documentation

Base URL in local development: `http://localhost:5000`.

Protected routes require `Authorization: Bearer <jwt>`.

Success responses include `"success": true` plus the fields below. Errors are `{"success": false, "error": "<message>"}` with the HTTP status named in each route.

## Authentication

| Method | Path | Auth | Body | Result |
|---|---|---|---|---|
| POST | `/api/auth/register` | no | `name`, `email`, `password`, `confirm_password` | 201 `token`, `user` |
| POST | `/api/auth/login` | no | `email`, `password` | 200 `token`, `user` |
| POST | `/api/auth/logout` | yes | none | Revokes the token `jti` |
| GET | `/api/auth/me` | yes | none | Current public user |

Registration rejects invalid email, short passwords, mismatched confirmation, and duplicate email (409). Login returns 401 for bad credentials and 403 for a deactivated account. Public registration always sets `role` to `user`.

## Screening

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/dashboard` | Totals, class counts, average confidence, histogram, time series, recent rows |
| POST | `/api/predict` | Multipart field `image`. Optional query `gradcam=1` |
| GET | `/api/predictions` | Owner history, newest first |
| GET | `/api/predictions/:id` | Owner detail |
| GET | `/api/predictions/:id/image` | Owner JPEG. EXIF is empty |
| DELETE | `/api/predictions/:id` | Deletes the record and the stored file |
| POST | `/api/predictions/:id/gradcam` | Base64 PNG attention overlay |

`POST /api/predict` success fields: `prediction_id`, `predicted_class`, `class_probabilities`, `confidence`, `low_confidence`, `model`, `model_version`, `disclaimer`, `image_url`.

Upload failures return 400 (missing, wrong type, corrupt, or smaller than 64 px) or 413 (over 5 MB). A missing model returns 503. Another user’s id returns 404.

Grad-CAM is labeled as an unvalidated attention aid.

## Profile and metrics

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/profile` | Current profile |
| PUT | `/api/profile` | Update `name` and/or `email`. Password change also needs `current_password`, `new_password`, `confirm_password` |
| GET | `/api/model/metrics` | Audit/split protocol plus `results.json` or `model_metrics` documents |
| GET | `/api/health` | Database ping and whether the predictor loaded |

`/api/model/metrics` does not invent accuracy. If `ai/evaluation/results.json` is absent and the collection is empty, `available` is false and `metrics` is an empty list. Protocol fields still come from the audit and split files.

Import evaluated rows with:

```text
python backend/scripts/import_metrics.py
```

## Administration

All of these return 403 unless the token belongs to `role=admin`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/admin/users` | Users without password hashes, plus screening counts |
| PUT | `/api/admin/users/:id` | Body `{ "is_active": true/false }` |
| DELETE | `/api/admin/users/:id` | Deletes the user, their screenings, and their image files |
| GET | `/api/admin/stats` | User counts, screening total, class counts, model status |
| GET | `/api/admin/predictions` | Recent activity without image fields |

An admin cannot deactivate or delete their own account through these routes.

## Rate limits

Registration, login, prediction, and Grad-CAM are rate limited when `ENABLE_RATE_LIMIT` is true. Tests disable the limiter. Exceeding a limit returns 429.
