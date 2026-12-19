# Deployment notes (not deployed yet)

This project has **not** been deployed anywhere. These notes describe what was verified locally and what to decide before putting it on the internet.

## What was verified (local Docker, Windows 11, Docker 29.10.1)

- The [Dockerfile](Dockerfile) builds an image that takes about **743 MB on disk** once unpacked (`python:3.14-slim` + pinned requirements + `app/` + the saved model). Docker also showed 171 MB right after the first build, probably the compressed size; I did not verify that separately. Most of the size is the Python libraries (scikit-learn, SciPy, pandas, NumPy).
- The first build took over 10 minutes on this machine (downloading the base image and libraries). Later builds reuse Docker's cache and are much faster unless `requirements.txt` changes.
- A container from that image became ready about **17 seconds** after `docker run` on this machine, served the web page and every API route, ran as a **non-root user** (`appuser`), and reported **healthy** to Docker's health check.
- It used about **330 MiB of memory** while idle after a few requests. A host plan with less than roughly 512 MB may struggle (this is a measurement from one machine, not a guarantee).
- The container's `/predict` gave the same answer as the local server (Punjab, Amritsar, Wheat, Rabi: 4.22 t/ha).

## Build and run locally

The image **copies the saved model**; it does not train inside Docker (the raw CSV is deliberately kept out of the image). So build the model first:

```powershell
.\.venv\Scripts\python.exe -m scripts.save_model
```

```powershell
docker build -t crop-yield-advisor .
```

```powershell
docker run --rm -p 8080:8000 crop-yield-advisor
```

Open <http://127.0.0.1:8080/>. Press Ctrl+C to stop it. (Port 8080 on your machine; the container listens on 8000 inside. If 8080 is busy, change the first number.)

## What any host must provide

- Run a Docker image, or run `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
- Tell the app its port through the `PORT` environment variable (the image defaults to 8000).
- Health check path: `GET /health` returns `{"status": "ok"}`.
- At least about 512 MB of memory; one worker process (the model and history table are loaded into memory per worker, about 3 seconds at startup).
- HTTPS is normally provided by the host, not by this app.

Services that can run a Docker image include Render, Fly.io, Google Cloud Run, Railway and Hugging Face Spaces. I have not tried any of them, and plans, free-tier limits and prices change, so check each one's current documentation.

## Decisions to make before deploying

1. **How does the model file reach the host?** `models/` is git-ignored, so a deploy straight from a git repository would have no model. Pick one:
   - **Build the image locally and push it to a container registry**, then tell the host to run that image. The model never enters git.
   - **Commit `models/yield_model.joblib` and `models/metrics.json`** (about 2 MB) by removing the `models/*` lines from `.gitignore`, then let the host build from the repository.
2. **Data licence.** The saved model file contains the *cleaned yield history* of the dataset (state, district, crop, season, year, yield), because the app needs it to chart past years and build features. Publishing the model or the image therefore republishes derived data. Confirm the dataset's licence allows that before making anything public. As of now it is **unresolved**: the Kaggle page lists the licence as "Other (specified in description)" with no licence text, and the data came from a data.world dataset whose licence has not been checked (see the README's Data section). Until that is settled, do not publish the model file or the Docker image; the code alone can be shared.
3. **Old data.** The app predicts for 2015 from 1997-2014 data. The page and README say so; keep that wording visible on any public site.
4. **Internet dependence.** The page loads Chart.js 4.6.3 from the jsDelivr CDN. If you need it to work offline or without a third-party request, download that file into `app/static/` and change the `<script>` tag.
5. **No login or rate limiting.** The API is open to anyone with the link. That is fine for a demo; add limits before anything heavier.
6. **Cold starts.** Hosts that stop idle containers will take a few seconds (about 17 on this machine) to wake up.

## Cleaning up Docker on your machine

```powershell
docker rmi crop-yield-advisor
```

This removes only this project's image.
