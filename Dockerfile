# One image for api, worker and console (the command picks the role).
FROM python:3.12-slim

# upgrade: the slim base lags Debian security fixes (glibc, OpenSSL, zstd)
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_TELEMETRY=true HF_HOME=/home/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app

# CPU-only torch first (the default wheel bundles CUDA, ~2 GB more)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[guard]"
COPY models ./models

RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown app /app/data
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/healthz || exit 1
CMD ["uvicorn", "--factory", "triagecrew.api.app:from_env", "--host", "0.0.0.0", "--port", "8000"]
