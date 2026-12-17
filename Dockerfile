# Crop Yield Advisor: API + web page in one container.
# Build from the project folder AFTER running scripts.save_model, because the image
# copies the saved model (models/yield_model.joblib) instead of training inside Docker.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# Install libraries first: Docker caches this layer until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the running app needs (see .dockerignore for what is left out).
COPY app ./app
COPY models/yield_model.joblib models/metrics.json ./models/

# Do not run as root inside the container.
RUN useradd --create-home appuser
USER appuser

# Many hosts tell the container which port to use through $PORT; default to 8000.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
