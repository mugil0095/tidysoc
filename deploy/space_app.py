"""Hugging Face Space entry point (Gradio SDK on ZeroGPU), published as app.py: API at /api, web app at /."""

import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("PUBLIC_DEMO", "1")  # visitors who are not signed in can look around, read-only
os.environ.setdefault("GUARD_DEVICE", "cpu")  # ZeroGPU's GPU exists only inside @spaces.GPU calls; the guard uses CPU

try:
    import spaces  # ZeroGPU: import before torch

    @spaces.GPU
    def gpu_available() -> bool:  # ZeroGPU Spaces declare a GPU function; the crew itself needs none
        import torch

        return torch.cuda.is_available()
except ImportError:  # not on a ZeroGPU Space
    pass

from triagecrew.serve import main  # noqa: E402

main()
