"""One-time: uploads the GUIDE evidence the worker needs to a PRIVATE Hugging Face dataset.

  python scripts/upload_data.py <your-hf-name>/triagecrew-evidence      # asks for a WRITE token (hidden)
"""

import getpass
import os
import sys

from huggingface_hub import HfApi

FILES = {"data/processed/evidence_live.parquet": "processed/evidence_live.parquet",
         "data/processed/evidence_history.parquet": "processed/evidence_history.parquet",
         "data/attack/enterprise-attack.json": "attack/enterprise-attack.json"}

if __name__ == "__main__":
    repo = sys.argv[1]
    token = os.environ.get("HF_TOKEN") or getpass.getpass("Paste your Hugging Face WRITE token (hidden), then Enter: ")
    api = HfApi(token=token.strip())
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for local, remote in FILES.items():
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo, repo_type="dataset")
        print("uploaded", remote)
