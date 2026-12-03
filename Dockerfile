# syntax=docker/dockerfile:1

# --- Stage 1: Build React Frontend ---
FROM node:20-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: FastAPI Backend + Static Frontend (Hugging Face Docker Spaces) ---
FROM python:3.12-slim

RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860 \
    SERVE_FRONTEND=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

COPY cleaned_data/ ./cleaned_data/
COPY saved_models/ ./saved_models/
COPY ml-pipeline/ ./ml-pipeline/
COPY backend/ ./backend/
COPY --from=frontend-build /frontend/dist ./frontend/dist

RUN chown -R user:user /app /home/user
USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
