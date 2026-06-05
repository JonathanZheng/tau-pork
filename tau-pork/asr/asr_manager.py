"""Manages the ASR model with vLLM backend.

Pipeline:
- On startup: load base model with transformers, merge LoRA adapter,
  save merged checkpoint to disk, then load it with vLLM.
- Inference: Qwen3ASRModel.transcribe() handles everything (prompt building,
  audio encoding, generation, output parsing).
- All audio instances in one request are batched.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor

from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

# Register the model so AutoModel / AutoProcessor can find it
AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

from postprocess import postprocess  # noqa: E402

SAMPLE_RATE = 16000

# Resolve paths relative to this file so it works inside the container
_HERE = Path(__file__).resolve().parent
BASE_MODEL_NAME = "knoveleng/polyglot-lion-0.6b"
ADAPTER_PATH    = _HERE / "best"
SLANG_PATH      = _HERE / "slang.txt"
# vLLM needs a full model directory on disk; we materialize the merged
# (base + adapter) weights here at startup.
MERGED_PATH     = _HERE / "merged_model"


class ASRManager:

    MAX_NEW_TOKENS = 800     # covers Tamil (longest observed: 787 tokens)
    BATCH_SIZE     = 8       # max inference batch size (passed to vLLM)
    GPU_MEM_UTIL   = 0.9     # Conservative — works on T4 even with ~10GB free

    def __init__(self):
        # vLLM uses `spawn` multiprocessing to start its engine worker. The
        # child re-imports asr_server.py, which would re-instantiate this
        # class and recursively spawn more workers. If we're in a child
        # process, skip all initialization — the child has its own vLLM
        # internal entry point and doesn't need ASRManager state.
        import multiprocessing
        if multiprocessing.current_process().name != "MainProcess":
            print(f"[ASRManager] Skipping init in child process "
                  f"({multiprocessing.current_process().name})",
                  flush=True, file=sys.stderr)
            return

        # ── Context prompt from slang list ───────────────────────────────
        self.context = ""
        if SLANG_PATH.exists():
            terms = [
                l.strip() for l in SLANG_PATH.read_text().splitlines()
                if l.strip() and not l.startswith("#")
            ]
            if terms:
                self.context = (
                    "The following English terms may appear regardless of "
                    "the spoken language. Always transcribe them in English "
                    "exactly as listed: " + ", ".join(terms)
                )

        # ── Stage 1: merge LoRA adapter using transformers backend ───────
        # vLLM doesn't support PEFT adapters at runtime in a way that
        # works for this custom model, so we merge the adapter into the
        # base weights once at startup, save to disk, then point vLLM at
        # the merged checkpoint.
        if not (MERGED_PATH / "config.json").exists():
            print("[MERGE] Merged checkpoint not found — building it now.",
                  flush=True, file=sys.stderr)
            self._build_merged_checkpoint()
        else:
            print(f"[MERGE] Reusing existing merged checkpoint at {MERGED_PATH}",
                  flush=True, file=sys.stderr)

        # ── libcuda preflight (diagnostics for submission failures) ──────
        # The submission environment has hit "libcuda.so cannot found!" from
        # Triton at vLLM startup. We probe libcuda accessibility before
        # vLLM init so if it fails, the logs tell us *exactly* what went
        # wrong rather than burying it in a vLLM traceback.
        self._libcuda_preflight()

        # ── Stage 2: load merged model with vLLM via Qwen3ASRModel.LLM ───
        print(f"[VLLM] Loading merged model from {MERGED_PATH}",
              flush=True, file=sys.stderr)
        self.model = Qwen3ASRModel.LLM(
            model=str(MERGED_PATH),
            max_inference_batch_size=self.BATCH_SIZE,
            max_new_tokens=self.MAX_NEW_TOKENS,
            gpu_memory_utilization=self.GPU_MEM_UTIL,
            dtype="float16",
            max_model_len=2048,
            enforce_eager=True,   # skip torch.compile (~30s faster startup, ~20% slower per-request)
            max_num_seqs=8,      # T4 can't afford vLLM's default 256 sampler buffers
        )
        print("[VLLM] Model loaded.", flush=True, file=sys.stderr)

        # ── Warmup ───────────────────────────────────────────────────────
        print("Warming up model...", flush=True, file=sys.stderr)
        dummy = np.zeros(SAMPLE_RATE, dtype=np.float32)
        try:
            self.model.transcribe(audio=[(dummy, SAMPLE_RATE)],
                                  context=self.context, language=None)
            print("Warmup complete.", flush=True, file=sys.stderr)
        except Exception as e:
            print(f"Warmup failed (non-fatal): {e}", flush=True, file=sys.stderr)

    # ── libcuda preflight (heavy diagnostics) ────────────────────────────
    def _libcuda_preflight(self):
        import ctypes
        import glob

        def log(msg):
            print(f"[libcuda] {msg}", flush=True, file=sys.stderr)

        log(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '<unset>')}")
        log(f"TRITON_LIBCUDA_PATH={os.environ.get('TRITON_LIBCUDA_PATH', '<unset>')}")
        log(f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES', '<unset>')}")

        # Look at common locations + anything reachable via the linker
        candidates = sorted(set(
            glob.glob("/usr/**/libcuda.so*", recursive=True)
            + glob.glob("/lib/**/libcuda.so*", recursive=True)
            + glob.glob("/opt/**/libcuda.so*", recursive=True)
        ))
        log(f"libcuda candidates on disk: {candidates or '<none found>'}")

        # Triton specifically looks for `libcuda.so` with no .1 suffix —
        # this is the failure mode in submission. Make sure the symlink
        # is in place; if not, create it now (defense-in-depth on top of
        # entrypoint.sh in case the container is run with a custom CMD).
        so1_paths = [p for p in candidates if p.endswith("libcuda.so.1")]
        for so1 in so1_paths:
            so = so1[:-2]  # strip ".1"
            if not os.path.exists(so):
                try:
                    os.symlink(so1, so)
                    log(f"created symlink {so} -> {so1}")
                except OSError as e:
                    log(f"WARN: could not create symlink {so}: {e}")

        # Try to load libcuda by both names from Python
        for name in ("libcuda.so", "libcuda.so.1"):
            try:
                ctypes.CDLL(name)
                log(f"CDLL({name!r}) OK")
            except OSError as e:
                log(f"CDLL({name!r}) FAILED: {e}")

        # nvidia-smi (if available) tells us whether the driver itself is reachable
        try:
            import subprocess
            out = subprocess.run(
                ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5
            )
            log(f"nvidia-smi -L: {out.stdout.strip() or out.stderr.strip()}")
        except Exception as e:
            log(f"nvidia-smi probe failed: {e}")

        log("preflight complete.")

    # ── One-time adapter merge → saves to MERGED_PATH ────────────────────
    def _build_merged_checkpoint(self):
        # Lazy import so the container doesn't require peft when the merged
        # model is pre-baked into the image (peft is only needed for the
        # one-time merge).
        from peft import PeftModel

        adapter_cfg = ADAPTER_PATH / "adapter_config.json"
        if not adapter_cfg.exists():
            raise FileNotFoundError(
                f"No adapter at {ADAPTER_PATH}. Cannot build merged checkpoint."
            )

        print(f"[MERGE] Loading base model {BASE_MODEL_NAME}",
              flush=True, file=sys.stderr)
        base = Qwen3ASRForConditionalGeneration.from_pretrained(
            BASE_MODEL_NAME, dtype=torch.float16
        )
        processor = AutoProcessor.from_pretrained(BASE_MODEL_NAME)

        print(f"[MERGE] Loading LoRA adapter from {ADAPTER_PATH}",
              flush=True, file=sys.stderr)
        base.thinker.model = PeftModel.from_pretrained(
            base.thinker.model, str(ADAPTER_PATH)
        )
        base.thinker.model = base.thinker.model.merge_and_unload()
        print("[MERGE] Adapter merged.", flush=True, file=sys.stderr)

        MERGED_PATH.mkdir(parents=True, exist_ok=True)
        base.save_pretrained(str(MERGED_PATH), safe_serialization=True)
        processor.save_pretrained(str(MERGED_PATH))
        print(f"[MERGE] Saved merged checkpoint to {MERGED_PATH}",
              flush=True, file=sys.stderr)

        # Free the transformers-side model so vLLM has full VRAM
        del base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Audio loading ────────────────────────────────────────────────────
    def _load_audio(self, audio_bytes: bytes):
        """Returns (waveform, sr) tuple or None on failure.
        Qwen3ASRModel.transcribe accepts (np.ndarray, sr) tuples directly."""
        try:
            audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32",
                                always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            return (audio, sr)
        except Exception:
            return None

    # ── Server-facing single-audio entry point ───────────────────────────
    def asr(self, audio_bytes: bytes) -> str:
        return self.batch_asr([audio_bytes])[0]

    # ── Batch entry point ────────────────────────────────────────────────
    def batch_asr(self, audio_bytes_list: list[bytes]) -> list[str]:
        results = [""] * len(audio_bytes_list)

        # Load all audio; collect valid ones with their original indices
        audios = []
        valid_indices = []
        for i, audio_bytes in enumerate(audio_bytes_list):
            wav_sr = self._load_audio(audio_bytes)
            if wav_sr is not None:
                audios.append(wav_sr)
                valid_indices.append(i)

        if not audios:
            return results

        # vLLM batches internally up to max_inference_batch_size
        transcriptions = self.model.transcribe(
            audio=audios,
            context=self.context,
            language=None,
        )

        for orig_idx, transcript_obj in zip(valid_indices, transcriptions):
            # ASRTranscription has .text and .language attributes
            text = getattr(transcript_obj, "text", "") or ""
            lang = (getattr(transcript_obj, "language", "") or "").lower()

            # Fallback language detection from script for postprocess routing
            if not lang and text:
                if any('一' <= c <= '鿿' for c in text):
                    lang = "chinese"
                elif any('஀' <= c <= '௿' for c in text):
                    lang = "tamil"

            results[orig_idx] = postprocess(text, lang)

        return results
