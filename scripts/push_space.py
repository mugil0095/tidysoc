"""Publishes the app to a Hugging Face Gradio Space (ZeroGPU hardware) and waits until it runs.

  HF_TOKEN=<write token> HF_SPACE=<user>/<space> python scripts/push_space.py      (the deploy workflow runs this)
"""

import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from huggingface_hub import HfApi

GRADIO = "6.33.1"  # the Space's Gradio; keep in step with pyproject
CARD = f"""---
title: TidySOC
sdk: gradio
sdk_version: {GRADIO}
python_version: "3.12"
app_file: app.py
hf_oauth: true
pinned: false
short_description: Multi-agent security alert triage with human approval
---
"""


def requirements() -> str:
    """Runtime dependencies for the Space: the package's own plus the guard's; Gradio comes from sdk_version."""
    meta = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = meta["dependencies"] + meta["optional-dependencies"]["guard"]
    pins = {p.split("==")[0].lower(): p for p in Path("models/phase1/requirements-lock.txt").read_text().split()}

    def name(dep: str) -> str:
        return re.split(r"[\[<>=!~ ]", dep, maxsplit=1)[0].lower()
    out = [pins.pop(name(d), d) for d in deps if name(d) != "gradio"]  # training versions replace loose ones
    return "\n".join(out + sorted(pins.values())) + "\n"


def stage(to: Path) -> None:
    if not Path("src/triagecrew/web_dist/index.html").exists():
        sys.exit("the web app is not built: npm ci && npm run build, in web/")
    shutil.copy("deploy/space_app.py", to / "app.py")
    for d in ("src", "models"):
        shutil.copytree(d, to / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    (to / "requirements.txt").write_text(requirements(), encoding="utf-8")
    (to / "packages.txt").write_text("libgomp1\n", encoding="utf-8")  # LightGBM's OpenMP runtime
    (to / "README.md").write_text(CARD + Path("README.md").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    space, api = os.environ["HF_SPACE"], HfApi(token=os.environ["HF_TOKEN"])
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        commit = api.upload_folder(folder_path=tmp, repo_id=space, repo_type="space",
                                   delete_patterns=["src/**", "models/**"],
                                   commit_message=f"deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}")
    print("pushed", commit.oid[:7])
    start, built = time.time(), False
    while time.time() < start + 45 * 60:
        rt = api.get_space_runtime(space)
        print(time.strftime("%H:%M:%S"), rt.stage, flush=True)
        built = built or rt.stage in ("BUILDING", "APP_STARTING", "RUNNING_BUILDING", "RUNNING_APP_STARTING")
        # right after a push the old build may still say RUNNING; with no file changes there is no new build
        if rt.stage == "RUNNING" and (built or time.time() > start + 180):
            sys.exit(0)
        if rt.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            sys.exit(f"Space failed: {rt.stage}: {(rt.raw or {}).get('errorMessage')}")
        time.sleep(30)
    sys.exit("Space did not reach RUNNING in 45 minutes")
