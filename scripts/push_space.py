"""Publishes the app to a Hugging Face Docker Space and waits until it runs (used by the deploy workflow).

  HF_TOKEN=<write token> HF_SPACE=<user>/<space> python scripts/push_space.py
"""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

FILES = ["Dockerfile", ".dockerignore", "pyproject.toml", "deploy/start.sh"]
DIRS = ["src", "models"]
CARD = """---
title: triagecrew
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent security alert triage with human approval
---
"""

if __name__ == "__main__":
    space, api = os.environ["HF_SPACE"], HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in FILES:
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, stage / f)
        for d in DIRS:
            shutil.copytree(d, stage / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        (stage / "README.md").write_text(CARD + Path("README.md").read_text(encoding="utf-8"), encoding="utf-8")
        commit = api.upload_folder(folder_path=stage, repo_id=space, repo_type="space",
                                   delete_patterns=["src/**", "models/**", "deploy/**"],
                                   commit_message=f"deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}")
    print("pushed", commit.oid[:7])
    start, built = time.time(), False  # the Space builds the image itself (torch included)
    while time.time() < start + 45 * 60:
        rt = api.get_space_runtime(space)
        print(time.strftime("%H:%M:%S"), rt.stage, flush=True)
        built = built or rt.stage in ("BUILDING", "APP_STARTING", "RUNNING_BUILDING", "RUNNING_APP_STARTING")
        # right after a push the old build may still say RUNNING; with no file changes there is no new build
        if rt.stage == "RUNNING" and (built or time.time() > start + 180):
            sys.exit(0)
        if rt.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            sys.exit(f"Space failed: {rt.stage}")
        time.sleep(30)
    sys.exit("Space did not reach RUNNING in 45 minutes")
