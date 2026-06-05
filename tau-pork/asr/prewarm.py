"""Pre-warm the vLLM torch.compile cache so the Docker image ships with
already-compiled kernels.

The libcuda.so.1 error in the offline test environment happens during
torch.compile's Triton initialization. If the compile cache is already
populated (from a previous run on this same GPU + vLLM version), vLLM
loads the cached kernels at startup and never invokes Triton — so the
libcuda lookup never happens.

USAGE (run once on the build instance with GPU + libcuda available):

    cd ~/til-26/asr/JON
    rm -rf /root/.cache/vllm
    python prewarm.py

    # Then copy the populated cache into your build context:
    mkdir -p jon_src/.cache_vllm
    cp -r /root/.cache/vllm/* jon_src/.cache_vllm/
    du -sh jon_src/.cache_vllm/      # expect a few hundred MB

After that, rebuild the Docker image. The Dockerfile copies .cache_vllm
into /root/.cache/vllm inside the container.
"""
import os
import sys

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Support both layouts:
#   - host:      ~/til-26/asr/JON/prewarm.py imports from jon_src/
#   - container: /workspace/prewarm.py imports from /workspace/
_HERE = os.path.dirname(os.path.abspath(__file__))
_JON_SRC = os.path.join(_HERE, "jon_src")
if os.path.isdir(_JON_SRC):
    sys.path.insert(0, _JON_SRC)
    os.chdir(_JON_SRC)
else:
    sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

from asr_manager import ASRManager  # noqa: E402


def main():
    print("=" * 60)
    print("vLLM compile-cache pre-warm")
    print("=" * 60)

    print("\n[1/2] Initializing ASRManager (loads merged model into vLLM)...")
    m = ASRManager()

    print("\n[2/2] Running warmup batches at sizes 1, 4, 8 to lock in")
    print("       cache entries for the batch shapes used in production...")
    dummy = np.zeros(16000, dtype=np.float32)
    for bs in (1, 4, 8):
        audio = [(dummy, 16000)] * bs
        m.model.transcribe(audio=audio, context="", language=None)
        print(f"  batch_size={bs} done")

    print("\nCache populated at /root/.cache/vllm/")
    print("Next step:")
    print("  mkdir -p jon_src/.cache_vllm")
    print("  cp -r /root/.cache/vllm/* jon_src/.cache_vllm/")
    print("  du -sh jon_src/.cache_vllm/")


if __name__ == "__main__":
    main()
