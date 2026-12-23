# Oral Screen — Project Overview

**Project:** AI-Based Dental / Oral Image Screening  
**Application name:** Oral Screen  
**Model artifact version:** 1.0.0  
**Purpose:** Educational and preliminary screening support. The system does not diagnose disease and is not a substitute for examination by a dentist.

## 1. What the project does

Oral Screen is a web application where a person can create an account, sign in, upload an intraoral photograph, and receive a machine-learning screening result. It also provides screening history and account dashboards. An administrator can view user and screening activity through a protected admin area.

The classifier predicts one of six image labels: **Calculus, Caries, Discoloration, Gingivitis, Hypodontia,** or **Ulcer**. These are model classes, not confirmed medical diagnoses. Image quality, lighting, camera angle, and training data can affect a result. Users should consult a dental professional about symptoms or concerns.

## 2. Main capabilities

- Public user registration and login; public registration creates ordinary user accounts.
- JWT-based authentication for protected API requests.
- Image upload, validation, screening, and result display.
- Screening history, individual result details, and image access subject to ownership checks.
- Dashboard, profile, analytics/evaluation views, and administrator views.
- Optional Grad-CAM visualization as an experimental attention aid; it is not a validated explanation of a diagnosis.
- Rate limits on sensitive endpoints such as login, registration, prediction, and Grad-CAM.
- Model evaluation reports and research artifacts kept separately from live inference.

## 3. Technology stack

| Area | Technologies in the project | Role |
|---|---|---|
| Frontend | React 18, JavaScript/ES modules, Vite 6, React Router 6 | Browser application and page navigation |
| UI and charts | Tailwind CSS 3, PostCSS, Autoprefixer, Recharts 2 | Styling and dashboard/evaluation charts |
| Backend API | Python, Flask 3, Flask-CORS, Flask-Limiter | HTTP API, cross-origin access, request limits |
| Authentication | PyJWT, bcrypt | Signed access tokens and password hashing |
| Image handling | Pillow, NumPy | Image decoding, validation, and preprocessing |
| Machine learning/training | PyTorch, Torchvision, timm | Train/evaluate ConvNeXt and export the saved weights |
| Vercel model inference | ONNX Runtime, NumPy, Pillow | Run the exported ConvNeXt model without bundling PyTorch |
| Persistent database option | PyMongo / MongoDB | User and screening records when configured with a MongoDB URI |
| Local/demo database option | mongomock | In-memory MongoDB-compatible data for local demos/tests; data is temporary |
| Vercel image storage | Vercel Blob Python SDK | Private persistent image storage for a Vercel deployment |
| Research/evaluation | scikit-learn, pandas, SciPy, ImageHash, Matplotlib, Seaborn, tqdm, nbformat | Dataset preparation, experiments, metrics, plots, and notebooks |
| Production API process | Gunicorn | Runs the Flask app in a hosted Linux environment |
| Frontend hosting | Vercel (deployed frontend URL reported in this project: `https://dental-screening-six.vercel.app`) | Serves the built React site |
| Backend hosting | Render was attempted | The current model process exceeds the reported Render Free 512 MiB memory limit; see deployment status below |

The exact Python dependency pins/ranges are in `backend/requirements.txt` and `ai/requirements.txt`. Frontend dependency versions are in `frontend/package.json`.

## 4. AI model used

The trained model is **ConvNeXt-Tiny-Recipe**, implemented with the `convnext_tiny` architecture through `timm` and PyTorch. It is a six-class image classifier. Vercel deployments load an ONNX export of these same trained weights through ONNX Runtime, avoiding PyTorch in the serverless function. Local development and training can continue to use the original PyTorch checkpoint.

### Model configuration in the checked-in deployment metadata

- Architecture: `convnext_tiny` (ConvNeXt-Tiny)
- Model version: `1.0.0`
- Classes: 6 (listed above)
- Input size: 224 × 224 pixels
- Normalization: ImageNet mean `[0.485, 0.456, 0.406]`, standard deviation `[0.229, 0.224, 0.225]`
- Training recipe metadata: 15 epochs, peak learning rate `0.0002`, drop-path rate `0.1`, CutMix probability `0.5`
- Exponential moving average (EMA): enabled, decay `0.998`
- Selected training seed: `1`; best epoch in saved metadata: `9`
- Validation-fitted temperature scaling: temperature `0.621921`
- Low-confidence warning threshold: `0.60`
- Main training checkpoint: `ai/checkpoints/deployed/convnext_recipe.pt` (about 111 MB)
- Vercel inference artifact: `ai/checkpoints/deployed/convnext_recipe.onnx` (about 111 MB)
- Supporting files: `training_config.json`, `temperature.json`, `label_map.json`, and `model_version.txt` in the same deployed-checkpoint directory

The predictor validates and preprocesses an uploaded image, runs the model, applies the saved temperature calibration to its scores, and returns class probabilities and a screening result. Low confidence should be interpreted as uncertainty, not reassurance that no condition exists.

## 5. Dataset and evaluation

The repository’s research notes describe an image-cleaning and leakage-aware evaluation workflow. The documented pipeline began with 12,320 class-folder images (excluding a YOLO folder), removed 1,664 exact duplicate copies, then applied a DINOv2 similarity/conflict filtering stage. The resulting documented dataset had 10,091 images in 2,537 similarity groups. A group-aware split with seed 42 produced 7,203 training, 1,439 validation, and 1,449 test images.

The results summary reports the three-seed **ConvNeXt-Tiny Recipe** evaluation as:

- Accuracy: **0.9526 ± 0.0076**
- Macro-F1: **0.9361 ± 0.0125**
- Average expected calibration error (ECE): **0.0819 before** and **0.0149 after** temperature scaling

These are results on the project’s dataset and evaluation protocol. They do not establish clinical accuracy or performance on every camera, population, or real-world setting. See `docs/results_summary.md`, `ai/evaluation/`, and the dataset/methodology documents for details and other model comparisons.

## 6. How a screening request moves through the system

```mermaid
flowchart LR
    U[User in React browser] -->|HTTPS / JSON or multipart image + JWT| F[Flask API]
    F --> V[Validate and preprocess image]
    V --> M[PyTorch + timm ConvNeXt-Tiny]
    M --> C[Calibrate scores and form result]
    C --> F
    F -->|Result and history| U
    F <--> D[(MongoDB when configured<br/>or temporary mongomock demo database)]
    F --> S[Image storage on API filesystem]
```

Training and evaluation are offline project workflows; the web API loads a saved model and does not train it on user uploads.

## 7. Main application pages and API areas

The React app includes routes for the home page, login, registration, dashboard, upload, result detail, history, analytics, evaluation, profile, and admin area. API routes are grouped around:

- `/api/auth/` — register, login, logout, and current-user details.
- `/api/predict` — submit an image for screening.
- `/api/dashboard`, `/api/profile` — user dashboard and profile data.
- Screening history/result/image and Grad-CAM endpoints — retrieve a user’s prior results and related views.
- `/api/model/metrics` — reports available model evaluation information.
- `/api/admin/` — administrator-only user, statistics, and screening activity operations.
- `/api/health` — service health check.

See `docs/api_documentation.md` for exact request bodies, response examples, and authentication requirements. Protected requests use a bearer JWT in the `Authorization` header. Normal registration cannot grant admin privileges; admin seeding/configuration is handled separately by the backend.

## 8. Data, accounts, and security notes

- Admin email is configured by `ADMIN_EMAIL` (the project’s documented example is `admin@example.com`). The actual admin password is supplied via `ADMIN_PASSWORD` in a local ignored `.env` file or the hosting provider’s secret environment settings. **Do not put the password, JWT secret, or other credentials in this document, Git, screenshots, or a public repository.**
- Use a unique strong admin password. If a real password has appeared in a screenshot, chat, committed file, or public repository, rotate it in the deployment environment.
- `USE_MONGOMOCK=true` is useful for a quick local/demo setup but stores records in process memory. User accounts and screening records disappear when the backend restarts. It is not a shared permanent database across deployments or laptops.
- Uploaded images are stored on the backend filesystem according to the configured storage path. Temporary/free hosting filesystems may be erased on redeploy or restart. Durable shared records and image retention require a properly configured persistent database and object storage.
- A MongoDB URI can be configured through environment variables for persistent records. MongoDB Atlas is optional for local mock mode, but persistent multi-user deployment needs a persistent data service of some kind.
- Never treat this educational screening software as a medical device or use it as the sole basis for treatment decisions.

## 9. Running the project locally (Windows quick reference)

Run commands from the project folder unless a step says otherwise. Python and Node.js must be installed.

1. Configure the root `.env` using `.env.example` as a reference. For a temporary local demo, set `USE_MONGOMOCK=true`, set `REQUIRE_MODEL=true`, set a strong `ADMIN_PASSWORD`, and use local CORS origin `http://localhost:5173`. Keep `.env` private.
2. Install backend dependencies using the project’s Python environment, for example: `\.venv\Scripts\python -m pip install -r backend\requirements.txt`.
3. Start the backend from the `backend` directory: `..\.venv\Scripts\python app.py`. The local health endpoint is `http://localhost:5000/api/health`.
4. In a second terminal, enter `frontend`, install packages with `npm install`, and start Vite with `npm run dev`.
5. Open the local Vite URL (normally `http://localhost:5173`), register a normal user, and test image screening. Use the configured admin email/password for the admin login.

If the model checkpoint is absent, the backend cannot perform model inference. Check the required artifact files under `ai/checkpoints/deployed/` and the backend startup output.

## 10. Deployment status and what is not yet implemented

- **Frontend:** the Vercel site URL above has been reported as deployed.
- **Backend:** Render successfully built the dependencies and started Gunicorn in an earlier attempt, but subsequent logs showed an out-of-memory crash on the Free instance. A browser message such as “Failed to fetch” means the frontend could not reach a working API; a live frontend alone does not make login or screening work.
- **Vercel backend preparation:** root Python/Vercel configuration and private Blob support are now in the working folder. The backend is not deployed yet. It still needs a MongoDB connection, a connected private Blob store, Vercel environment variables, Git LFS enabled, and a successful Vercel build/runtime check. See `VERCEL_DEPLOYMENT.md`.
- **Vercel bundle adjustment:** the first Vercel build exceeded the 500 MB function limit because of PyTorch. The inference code now uses ONNX Runtime on Vercel and excludes the PyTorch checkpoint from the function bundle. Grad-CAM remains available in the PyTorch version but is disabled in the lightweight Vercel runtime.
- **Database:** `mongomock` mode is temporary, not persistent production storage. A permanent shared account/history database must be configured before relying on deployed registration and screening records.
- **AWS:** a serverless AWS design (for example API Gateway + Lambda, with persistent database and image storage) is only a proposed alternative in the conversation. This repository has not been migrated to or configured for that AWS architecture. Creating an AWS account alone does not deploy the application, and cloud services may incur charges.
- Therefore, do not claim the full app is production-ready or that deployed login/screening is working until the backend is reachable, model memory fits the chosen runtime, CORS/API URL are configured, and persistent data/image storage is selected and verified.

## 11. Project folder map

```text
dental-screening/
├── frontend/                  React/Vite user interface
├── backend/                   Flask API, auth, prediction, admin, storage
├── ai/                        Dataset tooling, training, evaluation, inference
│   ├── checkpoints/deployed/  Model checkpoint and inference metadata
│   └── evaluation/            Evaluation outputs and reports
├── docs/                      SRS, architecture, API and results documents
├── render.yaml                Render service configuration
├── README.md                  Project start and development notes
├── guide.md                   Earlier deployment/user guide
└── PROJECT_OVERVIEW.md        This overview
```

## 12. Useful project references

- `README.md` — project setup and development workflow
- `docs/architecture.md` — architecture and design decisions
- `docs/api_documentation.md` — API endpoint reference
- `docs/results_summary.md` — experiment results and comparisons
- `backend/requirements.txt`, `ai/requirements.txt`, `frontend/package.json` — dependency declarations
- `ai/checkpoints/deployed/training_config.json` — deployed model configuration
- `ai/checkpoints/deployed/temperature.json` — calibration metadata
- `ai/checkpoints/deployed/label_map.json` — output class mapping
