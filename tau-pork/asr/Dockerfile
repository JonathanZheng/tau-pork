FROM nvcr.io/nvidia/pytorch:25.11-py3

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/workspace/.cache/huggingface
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# Tell Triton exactly where libcuda lives so it skips its directory-search
# heuristic entirely. This is the PRIMARY defense against the
# "AssertionError: libcuda.so cannot found!" error from triton/backends/
# nvidia/driver.py. The path is hardcoded because the nvcr base image
# always ships /usr/local/cuda/compat/lib as the compat-mode location.
ENV TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib/libcuda.so.1

# Linker search path. Compat first so nvidia-container-toolkit's
# host-mounted libcuda is overlaid on top if/when present.
ENV LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Tell the nvidia container runtime what we need mounted in.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace

RUN pip install -U pip
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# flash-attn isn't used here and emits noisy import errors on sm_75
RUN pip uninstall -y flash-attn || true

# Application code + LoRA adapter. Expects src/ to contain:
#   asr_server.py
#   asr_manager.py
#   postprocess.py
#   qwen_asr/             (Qwen3-ASR backend package)
#   best/                 (LoRA adapter)
#   slang.txt
#   (optional) merged_model/  if you pre-merged offline
COPY src /workspace

# Entrypoint creates the libcuda.so symlink at *runtime* (host-driver
# mount happens after image build) and prints heavy diagnostics so we
# can debug submission-only failures.
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 5001
CMD ["/entrypoint.sh"]
