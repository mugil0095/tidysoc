#!/bin/bash
# Container entry point.
#   ROLE=all (default): API + worker + console in one container (Hugging Face Space, one public port).
#   ROLE=api: the API alone (Compose runs worker and console as their own services).
set -euo pipefail
if [ "${ROLE:-all}" = api ]; then
  exec uvicorn --factory triagecrew.api.app:from_env --host 0.0.0.0 --port 8000
fi
if [ -n "${HF_DATA_REPO:-}" ] && [ ! -f data/processed/evidence_live.parquet ]; then
  python -c "import os; from huggingface_hub import snapshot_download as d; d(os.environ['HF_DATA_REPO'], repo_type='dataset', local_dir='data')"
fi
if [ -n "${DATABASE_URL:-}" ]; then  # create tables once, before three processes race to create them
  python -c "import os; from triagecrew.crew.store import CaseStore; from triagecrew.crew.graph import _checkpointer; u = os.environ['DATABASE_URL']; CaseStore(u); _checkpointer(u)"
fi
uvicorn --factory triagecrew.api.app:from_env --host 127.0.0.1 --port 8000 & pids=($!)
streamlit run src/triagecrew/console/app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" & pids+=($!)
if [ -f data/processed/evidence_live.parquet ]; then
  python -m triagecrew.worker & pids+=($!)
  if [ -n "${REPLAY_LIMIT:-}" ]; then  # feed test incidents slowly; already-queued ones are skipped
    python -m triagecrew.replay --limit "$REPLAY_LIMIT" --speed "${REPLAY_SPEED:-0.05}" &
  fi
fi
wait -n "${pids[@]}"   # if the API, console or worker stops, stop the container so the platform restarts it
exit 1
