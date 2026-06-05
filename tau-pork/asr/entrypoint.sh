#!/bin/sh
# Runs before uvicorn starts. Two jobs:
#   1) Find wherever the host mounted libcuda.so.1 and create libcuda.so
#      (no version suffix) next to it — Triton's nvidia driver demands
#      this exact name and refuses to start vLLM without it.
#   2) Print enough diagnostics that, if libcuda is STILL not found,
#      we know exactly which paths were searched.

set -e

echo "================ libcuda diagnostics =================="
echo "[entrypoint] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "[entrypoint] TRITON_LIBCUDA_PATH=${TRITON_LIBCUDA_PATH:-<unset>}"
echo "[entrypoint] NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-<unset>}"
echo "[entrypoint] NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-<unset>}"

# Discover every libcuda.so* on the filesystem
echo "[entrypoint] Searching for libcuda.so* ..."
FOUND=$(find /usr /lib /opt -maxdepth 6 -name "libcuda.so*" 2>/dev/null || true)
if [ -z "$FOUND" ]; then
    echo "[entrypoint] FATAL: no libcuda.so* found anywhere on disk."
    echo "[entrypoint] This means the host's NVIDIA driver was not mounted into the container."
    echo "[entrypoint] Check that the container was started with --gpus all (or equivalent)."
    # Don't exit — let vLLM emit its own error so we capture both
else
    echo "[entrypoint] libcuda candidates:"
    echo "$FOUND" | sed 's/^/    /'
fi

# Symlink libcuda.so -> libcuda.so.1 wherever .1 lives (Triton hunts in
# multiple directories; we hit them all to be safe).
for SO1 in $FOUND; do
    case "$SO1" in
        */libcuda.so.1)
            DIR=$(dirname "$SO1")
            if [ ! -e "$DIR/libcuda.so" ]; then
                ln -sf "$SO1" "$DIR/libcuda.so" 2>/dev/null \
                    && echo "[entrypoint] ln -sf $SO1 $DIR/libcuda.so" \
                    || echo "[entrypoint] WARN: could not create $DIR/libcuda.so"
            fi
            ;;
    esac
done

# Make sure /usr/lib/x86_64-linux-gnu has the symlink even if libcuda.so.1
# doesn't live there — some loaders only check this path.
GLIBC_PATH=/usr/lib/x86_64-linux-gnu/libcuda.so
if [ ! -e "$GLIBC_PATH" ]; then
    for SO1 in $FOUND; do
        case "$SO1" in
            */libcuda.so.1)
                ln -sf "$SO1" "$GLIBC_PATH" 2>/dev/null \
                    && echo "[entrypoint] ln -sf $SO1 $GLIBC_PATH" \
                    && break
                ;;
        esac
    done
fi

# Refresh the linker cache so dlopen("libcuda.so") finds the new symlink
ldconfig 2>/dev/null || echo "[entrypoint] ldconfig returned non-zero (often benign)"

# Final sanity: try to load libcuda from Python directly
python3 -c "
import ctypes, glob, os
for name in ('libcuda.so', 'libcuda.so.1'):
    try:
        ctypes.CDLL(name)
        print(f'[entrypoint][py] CDLL(\"{name}\") OK')
    except OSError as e:
        print(f'[entrypoint][py] CDLL(\"{name}\") FAILED: {e}')
print('[entrypoint][py] libcuda glob:', glob.glob('/usr/**/libcuda.so*', recursive=True)[:8])
"

echo "======================================================="
echo "[entrypoint] Starting uvicorn..."
exec uvicorn asr_server:app --port 5001 --host 0.0.0.0
