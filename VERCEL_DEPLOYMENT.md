# Deploy the backend to Vercel

This guide is for the Flask API in this repository. The React frontend remains its own Vercel project with Root Directory `frontend`.

## Before you begin

The backend code is prepared to run as a Vercel Python Function. It uses MongoDB for shared accounts and screening records, and a private Vercel Blob store for uploaded images. The local in-memory `mongomock` database is not suitable for a deployed serverless app because requests may run on different instances and data is temporary.

You need:

1. Your GitHub repository connected to Vercel.
2. A MongoDB database and its connection string. The current code expects MongoDB; MongoDB Atlas is one hosted option. If you do not want MongoDB, the backend must be migrated to another database before this setup can work.
3. A private Vercel Blob store for dental images.
4. The deployed model checkpoint in Git LFS. Vercel must be configured to download Git LFS files.

Vercel's normal Python function bundle limit is 500 MB. PyTorch and the model can exceed that limit. If Vercel reports a bundle-size error, enable Large Functions for the backend project if your Vercel account is eligible. Vercel Hobby functions have 2 GB of memory; the model still needs to fit within the function's memory while it is loaded. Vercel's current function limits and account eligibility apply.

## A. Push the prepared files to GitHub

Open Command Prompt in the `dental-screening` folder and run:

```bat
git status
git add PROJECT_OVERVIEW.md VERCEL_DEPLOYMENT.md README.md pyproject.toml requirements.txt vercel.json backend/wsgi.py backend/app/__init__.py backend/app/routes/predict.py backend/app/services/image_storage.py backend/app/services/screening.py
git commit -m "Prepare Flask backend for Vercel"
git push origin main
```

If Git says there is nothing to commit, continue to the next section. If `git push` reports an error, copy the complete message and check that the files are committed before trying to deploy.

## B. Create the image store

1. Sign in to Vercel and open the **Storage** area.
2. Create a **Blob** store and choose **Private** access.
3. Connect the store to the backend Vercel project in the next section.
4. Make sure Vercel adds the store's read/write token to the backend project's environment as `BLOB_READ_WRITE_TOKEN`.

The backend checks image ownership before reading or deleting a private image. Do not change the store to public.

## C. Create a separate backend project in Vercel

1. In Vercel, choose **Add New → Project** and import `SameedShaik-799/dental-screening` from GitHub.
2. Name the project something like `dental-screening-api`.
3. Set **Root Directory** to the repository root (`./`). Do not choose `backend` because the model files are in the sibling `ai` folder.
4. Use the **Other** framework preset if Vercel asks. Leave the build and output directory fields empty.
5. Before deploying, open the project's **Settings → Git** and enable **Git LFS** support. The model checkpoint is stored with Git LFS.
6. Add the environment variables below under **Settings → Environment Variables**. Select Production and Preview as needed.

### Environment variables

| Name | Value |
|---|---|
| `FLASK_ENV` | `production` |
| `USE_MONGOMOCK` | `false` |
| `MONGODB_URI` | Your private MongoDB connection string |
| `MONGODB_DB_NAME` | `dental_screening` |
| `REQUIRE_MODEL` | `true` |
| `MODEL_ARTIFACTS_DIR` | `../ai/checkpoints/deployed` |
| `CONFIDENCE_THRESHOLD` | `0.60` |
| `MAX_UPLOAD_MB` | `4` |
| `CORS_ORIGINS` | `https://dental-screening-six.vercel.app` |
| `ADMIN_NAME` | `System Administrator` (or your preferred admin display name) |
| `ADMIN_EMAIL` | The email address you will use to sign in as administrator |
| `ADMIN_PASSWORD` | A new private password of at least 8 characters |
| `SECRET_KEY` | A long random secret generated for this project |
| `JWT_SECRET_KEY` | A different long random secret generated for this project |
| `BLOB_READ_WRITE_TOKEN` | Added when you connect the private Blob store |

Do not put any of these secret values in GitHub or in this file. The `BLOB_READ_WRITE_TOKEN` value should be supplied by Vercel when the store is connected. Do not set `USE_MONGOMOCK=true` for a deployed site.

7. Select **Deploy**. Vercel should detect the Python/Flask entry point from the root `pyproject.toml` and install the root `requirements.txt`.
8. If Vercel reports a missing model file, open **Settings → Git**, confirm Git LFS is enabled, then redeploy.
9. If Vercel reports the Python bundle is over 500 MB, open **Settings → Environment Variables**, add `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`, and redeploy. This option is available only on eligible Vercel configurations. If the project is not eligible, the Torch model needs a smaller inference runtime or another host with suitable limits.
10. Copy the backend's production URL from the Vercel project page. Open `<backend-url>/api/health`. The response should show `"success": true`, `"database": true`, and `"model_loaded": true`.

The configured administrator account is created in MongoDB when the API starts. Set the email and password environment variables before the first deployment. If you change the admin password later, update the existing admin account using the backend's `backend/scripts/create_admin.py` script with the same MongoDB connection string and new password.

## D. Connect the existing frontend project

1. Open the existing Vercel frontend project. Confirm its Root Directory is `frontend`.
2. Open **Settings → Environment Variables**.
3. Add or update `VITE_API_BASE_URL` to the backend URL followed by `/api`. Example: `https://dental-screening-api-yourname.vercel.app/api`.
4. Set this variable for Production and Preview.
5. Redeploy the frontend. A Vite environment variable is included at build time, so changing it requires a new frontend deployment.

## E. Test the complete website

1. Open the frontend's production URL.
2. Register a new normal user and sign out.
3. Sign in with the administrator email and password configured on the backend.
4. Sign in as the normal user, upload a JPG, PNG, or WebP image no larger than 4 MB, and confirm that a result appears.
5. Refresh the page and check History. The result and image should still be there because MongoDB and private Blob storage are persistent.
6. Sign in as admin and confirm the user and screening activity appears.

If the website says **Failed to fetch**, open the backend's `/api/health` URL first, then check the backend project's Runtime Logs and confirm that `CORS_ORIGINS` exactly matches the frontend production URL.

## What the Vercel deployment does

- Vercel runs the Flask backend as a Python function; there is no Gunicorn server process to start.
- MongoDB stores accounts, screening results, and admin data.
- Private Vercel Blob stores uploaded images.
- The model is loaded by the Python function from `ai/checkpoints/deployed/`.
- The frontend and backend are separate Vercel projects from the same GitHub repository.

Vercel function, Blob, and database usage may have plan limits or charges. Check the current usage page in your accounts before relying on this for many users.
