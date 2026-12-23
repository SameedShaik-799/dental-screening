# Oral Screen — Setup and Project Guide

This guide describes the current dental screening application, how its parts work together, how to run it locally, and where its deployed settings live. It contains no passwords, database connection strings, or API tokens.

## 1. Project at a glance

**Oral Screen** is a web application for preliminary screening of intraoral photographs. A user can register, sign in, upload an image, view an AI-generated screening result, and review previous screenings. An administrator can view user and screening activity.

The model assigns one of six labels: Calculus, Caries, Discoloration, Gingivitis, Hypodontia, or Ulcer. These are model predictions, not confirmed diagnoses. The app is an educational screening aid and does not replace an examination by a dentist.

## 2. Current deployment

The frontend and API are separate Vercel projects that use the same GitHub repository.

| Part | Current project / address |
|---|---|
| Frontend | Vercel project `dental-screening`; stable site: <https://dental-screening-six.vercel.app> |
| Backend API | Vercel project `dental-screening-1vnt`; stable API base: <https://dental-screening-1vnt.vercel.app/api> |
| Health check | <https://dental-screening-1vnt.vercel.app/api/health> |
| Database | MongoDB Atlas, configured privately through `MONGODB_URI` |
| Uploaded images | Private Vercel Blob store, configured through `BLOB_READ_WRITE_TOKEN` |

Open the stable frontend address above when using the app. A temporary Vercel deployment URL can have a different origin and may be rejected by the API’s CORS rules. The frontend setting `VITE_API_BASE_URL` must point to the backend API base above, including `/api`. The backend setting `CORS_ORIGINS` must contain the frontend origin only: `https://dental-screening-six.vercel.app` (no `/api` and no trailing slash).

## 3. Technology stack

| Layer | Tools | What they do |
|---|---|---|
| Frontend | React 18, JavaScript, Vite 6, React Router 6 | Builds the browser app and handles page navigation |
| UI and charts | Tailwind CSS 3, Recharts 2, PostCSS | Styles pages and displays dashboard/evaluation charts |
| Backend | Python 3.12+, Flask 3, Flask-CORS, Flask-Limiter | Provides the JSON API, CORS support, and request limits |
| Authentication | bcrypt, PyJWT | Hashes passwords and issues signed access tokens |
| Database | MongoDB with PyMongo | Stores accounts, roles, screening results, and related metadata |
| Image storage | Private Vercel Blob in deployment; local filesystem in development | Stores uploaded images; private access is mediated by the API |
| Production inference | ONNX Runtime, NumPy, Pillow | Loads the compact exported model and scores uploaded images |
| Training/local research | PyTorch, Torchvision, timm | Trains/evaluates ConvNeXt and supports local inference |
| Hosting | Vercel | Hosts the static frontend and Python API functions |
| Tests | pytest, mongomock | Exercises API behavior with an in-memory test database |

Dependency lists are in `frontend/package.json`, `pyproject.toml`, `requirements.txt`, `backend/requirements.txt`, and `ai/requirements.txt`.

## 4. AI model

The project uses a **ConvNeXt-Tiny** image classifier created with `timm` and trained with PyTorch. The deployed model is exported to ONNX so the Vercel API does not need the much larger PyTorch runtime.

- Model name/version: ConvNeXt-Tiny-Recipe, `1.0.0`
- Input: RGB image resized to 224 × 224 and normalized with ImageNet mean/std
- Output labels: Calculus, Caries, Discoloration, Gingivitis, Hypodontia, Ulcer
- Saved calibration temperature: `0.621921`
- Low-confidence threshold: `0.60`
- Main Vercel artifact: `ai/checkpoints/deployed/convnext_recipe.onnx`
- Supporting metadata: `label_map.json`, `training_config.json`, `temperature.json`, `model_version.txt`
- ONNX model file is stored using Git LFS. The backend Vercel project must have Git LFS downloads enabled.

The live API loads the saved model; it does not train on submitted images. Grad-CAM is not available in the lightweight ONNX deployment. Training and evaluation notebooks/results are under `ai/` and `docs/`.

## 5. How a screening moves through the app

```mermaid
flowchart LR
    U[User in React app] -->|HTTPS request| F[Flask API on Vercel]
    U -->|Register / sign in| A[Authentication and JWT]
    A --> F
    F -->|Validate image| P[Image preprocessing]
    P --> M[ConvNeXt-Tiny ONNX model]
    M --> R[Class scores and confidence]
    R --> F
    F <--> D[(MongoDB Atlas)]
    F <--> B[(Private Vercel Blob)]
    F -->|Result / history| U
```

1. The frontend sends registration or login details to the API over HTTPS.
2. The API validates inputs and stores a password hash, never a plain-text password. Login returns a JWT for protected requests.
3. For a screening, the API checks the uploaded image, preprocesses it, and runs the ONNX model.
4. The API stores result metadata in MongoDB and the image in private Blob storage.
5. The user can view their result and history. The API checks ownership before returning protected result/image data.

## 6. Main pages and API routes

Frontend pages include home, register, login, dashboard, upload/screening, screening history and details, profile, analytics/model evaluation, and administrator views. Routes are defined in `frontend/src/App.jsx`.

| API area | Purpose |
|---|---|
| `GET /api/health` | Checks that the API, database, and model are available |
| `/api/auth/*` | Register, log in/out, and get the current user |
| `POST /api/predict` | Upload and screen an image |
| `/api/predictions/*` | List and view a user’s screening results and images |
| `/api/dashboard` | User dashboard summaries |
| `/api/profile` | Read or update user profile |
| `/api/model/metrics` | Return available model evaluation metrics |
| `/api/admin/*` | Administrator-only user and screening management |

Protected routes use `Authorization: Bearer <JWT>`. Public registration always creates a normal user; it cannot create an administrator.

## 7. Local setup on Windows

### Requirements

- Git
- Python 3.12 or newer
- Node.js and npm
- The repository files, including the deployed model artifact

### First-time setup

Open Command Prompt or PowerShell in the `dental-screening` project folder. Keep the root `.env` file private and do not commit it.

```powershell
copy .env.example .env
```

Edit `.env` for a local demo. Set a private admin password, and use:

```dotenv
USE_MONGOMOCK=true
REQUIRE_MODEL=true
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=replace-with-a-private-password-of-at-least-8-characters
CORS_ORIGINS=http://localhost:5173
```

For a local demo, `mongomock` keeps data in memory. Accounts and screenings disappear when the API process stops. For persistent records, use a MongoDB connection string in `MONGODB_URI` and set `USE_MONGOMOCK=false`.

Install backend packages and start Flask:

```powershell
python -m pip install -r backend\requirements.txt
Set-Location backend
python app.py
```

In a second terminal, open the same project folder, then run:

```powershell
Set-Location frontend
copy .env.example .env
npm install
npm run dev
```

Open the local URL printed by Vite (normally <http://localhost:5173>). The backend health check is <http://localhost:5000/api/health>.

## 8. Vercel configuration and redeployment

### Backend project

The backend project uses the repository root as its Root Directory. `vercel.json` and `backend/wsgi.py` configure the Flask Python function. Required production environment variables are set in Vercel **Settings → Environment Variables**:

| Variable | Purpose / expected setup |
|---|---|
| `FLASK_ENV` | `production` |
| `USE_MONGOMOCK` | `false` |
| `MONGODB_URI` | Private MongoDB connection string; keep as Secret |
| `MONGODB_DB_NAME` | Database name, normally `dental_screening` |
| `REQUIRE_MODEL` | `true` |
| `MODEL_ARTIFACTS_DIR` | `../ai/checkpoints/deployed` |
| `CORS_ORIGINS` | `https://dental-screening-six.vercel.app` |
| `ADMIN_EMAIL` | Email used for administrator login |
| `ADMIN_PASSWORD` | Private administrator password; keep as Secret |
| `SECRET_KEY` | Private Flask secret; keep as Secret |
| `JWT_SECRET_KEY` | Different private JWT signing secret; keep as Secret |
| `BLOB_READ_WRITE_TOKEN` | Private token supplied by the connected Blob store; keep as Secret |
| `MAX_UPLOAD_MB` | Upload size limit; currently `4` |

Never put actual values for secrets in this guide, GitHub, screenshots, or chat. A Vercel secret cannot be revealed after saving. If an admin password is forgotten, it must be reset in the database using the project’s admin script with the same MongoDB settings; changing only `ADMIN_PASSWORD` in Vercel does not update an existing admin record.

### Frontend project

The frontend Vercel project uses `frontend` as its Root Directory. Its environment variable is:

```text
VITE_API_BASE_URL=https://dental-screening-1vnt.vercel.app/api
```

This URL is embedded in browser JavaScript during the frontend build, so it is public and should be stored as a Vercel **Config** value, not as a secret. After changing it, redeploy the frontend project `dental-screening`. Redeploy the backend separately when its own variables or code change.

### Deployment verification

1. Open <https://dental-screening-1vnt.vercel.app/api/health>. A healthy response has `success`, `database`, and `model_loaded` set to `true`.
2. Open the stable frontend at <https://dental-screening-six.vercel.app>. Avoid a generated per-deployment Vercel URL: its origin may not be allowed by CORS.
3. Register a normal test account, sign in, upload a JPG/PNG/WebP within the configured limit, and check that a result and history entry appear.
4. Sign in separately with the configured administrator account to check admin views.

## 9. Common issues

| Symptom | What to check |
|---|---|
| “Failed to fetch” / CORS warning | Use the stable frontend domain above. Check that backend `CORS_ORIGINS` exactly equals `https://dental-screening-six.vercel.app`, and that frontend `VITE_API_BASE_URL` points to the stable backend URL with `/api`. Redeploy the project whose variable changed. |
| Health check says database is false or fails | Check private `MONGODB_URI`, Atlas database user credentials, and Atlas network access. Never share the URI. |
| Health check says model is not loaded | Check the backend runtime logs, Git LFS setup, ONNX file, and `MODEL_ARTIFACTS_DIR`. |
| Registration succeeds but login fails | Check the email/password carefully. Admin and normal user accounts are distinct roles. |
| Admin password changed in Vercel but old password still works | Updating the environment variable alone does not alter an existing database record. Run `backend/scripts/create_admin.py` with the new password and the same MongoDB settings to update it. |
| Image upload fails | Confirm private Blob is connected to the backend project and `BLOB_READ_WRITE_TOKEN` is set. Check the upload size limit and backend logs. |
| A temporary Vercel URL fails but stable site works | This is an origin/CORS mismatch. Use the stable frontend domain or explicitly add the preview origin to `CORS_ORIGINS` if that preview must be tested. |

## 10. Repository map

```text
dental-screening/
├── frontend/                  React pages, state, API client, styles
├── backend/                   Flask API, auth, model integration, storage, tests, scripts
├── ai/                        Model inference/export, training, evaluation, artifacts
├── docs/                      SRS, architecture, API documentation, research results
├── .env.example               Safe local environment template (no real secrets)
├── pyproject.toml             Python project metadata and Vercel entrypoint
├── requirements.txt           Lightweight production Python dependencies
├── vercel.json                Vercel Python function and model file configuration
├── GUIDE.md                   This setup and project guide
├── PROJECT_OVERVIEW.md        Detailed model/research overview
└── VERCEL_DEPLOYMENT.md       Backend deployment notes
```

The actual `.env`, Python virtual environment, local uploads, and credentials must remain private. The ONNX deployment artifact is tracked with Git LFS; large raw datasets and private credentials must not be pushed.

## 11. Research and model evaluation

The project also contains offline dataset preparation and model-training work. See `docs/data_report.md`, `docs/results_summary.md`, `docs/architecture.md`, and `ai/` for methodology and results. Research metrics describe the project’s dataset and evaluation process; they do not establish clinical accuracy or guarantee performance for other cameras or populations.

## 12. Safety and privacy

- Treat results as preliminary screening information, not diagnosis or treatment advice.
- Do not upload real patient images unless the project has the required consent, privacy controls, and organizational approval.
- Use non-sensitive demo data for student presentations.
- Keep database, JWT, Flask, and Blob credentials private and rotate any credential exposed in a screenshot or repository.
- Verify current hosting/database plan limits and costs before relying on the application for ongoing or high-volume use.
