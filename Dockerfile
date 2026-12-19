# One image for the API, the worker and the web app (the command picks the role).
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build -- --outDir dist

FROM python:3.12-slim

# upgrade: the slim base lags Debian security fixes (glibc, OpenSSL, zstd)
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_TELEMETRY=true HF_HOME=/home/app/.cache/huggingface
WORKDIR /app

# CPU-only torch first (the default wheel bundles CUDA, ~2 GB more)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
COPY pyproject.toml README.md ./
COPY src ./src
COPY --from=web /web/dist ./src/triagecrew/web_dist
COPY models ./models
# the model scores correctly only with the library versions it was trained with
RUN pip install ".[guard]" -c models/phase1/requirements-lock.txt

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown app /app/data
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:7860/api/healthz || exit 1
CMD ["python", "-m", "triagecrew.serve"]
