"""
vLLM-backed transcribe script — mirrors the pipeline used in asr_manager.py.

Validates that vLLM produces predictions of similar accuracy to the
transformers backend (transcribe.py). Run this on the pod BEFORE building
the Docker image to confirm vLLM works.

Usage:
    python transcribe_vllm.py
    python transcribe_vllm.py --limit 20
    python transcribe_vllm.py --input val_clean.jsonl
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoProcessor

from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

from postprocess import postprocess  # noqa: E402
from evaluate import score_dataframe, LANGUAGES, METRIC_LABEL  # noqa: E402

SAMPLE_RATE = 16000

ASR_DIR  = Path(os.path.expanduser("~/tau-pork/asr/asr"))
WORK_DIR = Path(os.path.expanduser("~/tau-pork/asr"))

parser = argparse.ArgumentParser()
parser.add_argument("--adapter",        default=str(WORK_DIR / "epoch_3"))
parser.add_argument("--base-model",     default="knoveleng/polyglot-lion-0.6b")
parser.add_argument("--merged-dir",     default=str(WORK_DIR / "merged_model_3"),
                    help="Directory where the merged checkpoint is/will be saved")
parser.add_argument("--input",          default=str(WORK_DIR / "val_clean.jsonl"))
parser.add_argument("--output",         default=str(WORK_DIR / "predictions_vllm.jsonl"))
parser.add_argument("--audio-dir",      default=str(ASR_DIR))
parser.add_argument("--max-new-tokens", type=int, default=800)
parser.add_argument("--batch-size",     type=int, default=8,
                    help="max_inference_batch_size passed to vLLM backend")
parser.add_argument("--limit",          type=int, default=None)
parser.add_argument("--no-context",     action="store_true")
parser.add_argument("--ground-truth",   default=str(ASR_DIR / "asr.jsonl"))
parser.add_argument("--no-eval",        action="store_true")
parser.add_argument("--gpu-mem-util",   type=float, default=0.9)
parser.add_argument("--force-rebuild",  action="store_true",
                    help="Rebuild merged checkpoint even if one exists")
args = parser.parse_args()


def build_context():
    if args.no_context:
        return ""
    slang_file = WORK_DIR / "slang.txt"
    if not slang_file.exists():
        return ""
    terms = [l.strip() for l in slang_file.read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    return (
        "The following English terms may appear regardless of the spoken language. "
        "Always transcribe them in English exactly as listed: "
        + ", ".join(terms)
    )


def build_merged_checkpoint(base_model_name, adapter_path, merged_path):
    """Load base + LoRA, merge, save to disk."""
    adapter_cfg = Path(adapter_path) / "adapter_config.json"
    if not adapter_cfg.exists():
        raise FileNotFoundError(f"No adapter at {adapter_path}")

    print(f"[MERGE] Loading base model {base_model_name}...", flush=True)
    base = Qwen3ASRForConditionalGeneration.from_pretrained(
        base_model_name, dtype=torch.float16
    )
    processor = AutoProcessor.from_pretrained(base_model_name)

    print(f"[MERGE] Loading LoRA adapter from {adapter_path}...", flush=True)
    base.thinker.model = PeftModel.from_pretrained(base.thinker.model, str(adapter_path))
    base.thinker.model = base.thinker.model.merge_and_unload()
    print("[MERGE] Adapter merged.", flush=True)

    Path(merged_path).mkdir(parents=True, exist_ok=True)
    base.save_pretrained(str(merged_path), safe_serialization=True)
    processor.save_pretrained(str(merged_path))
    print(f"[MERGE] Saved merged checkpoint to {merged_path}", flush=True)

    del base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_audio(path):
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return (audio, sr)
    except Exception as e:
        print(f"Error loading {path}: {e}", file=sys.stderr)
        return None


# ── Main transcription loop ──────────────────────────────────────────────
def main():
    # vLLM uses `spawn` multiprocessing — keep heavy work inside main() so
    # it doesn't re-execute when the child process re-imports this module.
    CONTEXT = build_context()

    # Build merged checkpoint if missing
    merged_path = Path(args.merged_dir)
    if args.force_rebuild or not (merged_path / "config.json").exists():
        print("[INIT] Building merged checkpoint...", flush=True)
        build_merged_checkpoint(args.base_model, args.adapter, merged_path)
    else:
        print(f"[INIT] Reusing existing merged checkpoint at {merged_path}", flush=True)

    # Load with vLLM
    print(f"[VLLM] Loading merged model from {merged_path}...", flush=True)
    model = Qwen3ASRModel.LLM(
        model=str(merged_path),
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="float16",
        max_model_len=2048,
        enforce_eager=False,
    )
    print("[VLLM] Model loaded.\n", flush=True)

    with open(args.input, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    if args.limit:
        entries = entries[:args.limit]
        print(f"Limited to {args.limit} samples.")

    # Load all audio up front
    audios = []
    valid_entries = []
    for entry in tqdm(entries, desc="Loading audio"):
        wav_sr = load_audio(Path(args.audio_dir) / entry["audio"])
        if wav_sr is not None:
            audios.append(wav_sr)
            valid_entries.append(entry)
        else:
            entry["prediction"] = ""

    # Single batched vLLM call (vLLM handles internal chunking)
    print(f"\nTranscribing {len(audios)} clips via vLLM (batch={args.batch_size})...",
          flush=True)
    transcriptions = model.transcribe(
        audio=audios, context=CONTEXT, language=None,
    )

    predictions = []
    for entry, transcript_obj in zip(valid_entries, transcriptions):
        text = getattr(transcript_obj, "text", "") or ""
        # Postprocess using the ground-truth language from the JSONL
        # (matches transcribe.py behavior for apples-to-apples comparison)
        entry["prediction"] = postprocess(text, entry["language"])
        predictions.append(entry)

    # Add the failed-to-load entries back with empty predictions
    for entry in entries:
        if "prediction" in entry and entry not in predictions:
            predictions.append(entry)

    # Save
    with open(args.output, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(predictions)} predictions → {args.output}")

    # ── Evaluation ───────────────────────────────────────────────────────
    if not args.no_eval and Path(args.ground_truth).exists():
        gt_df   = pd.read_json(args.ground_truth, lines=True)
        pred_df = pd.DataFrame(predictions)
        df = gt_df.merge(pred_df[["key", "prediction"]], on="key", how="inner")
        scores, error_rates = score_dataframe(df)

        width = 55
        print(f"\n{'=' * width}")
        print(f"  Backend      : vLLM")
        print(f"  Ground truth : {Path(args.ground_truth).name}")
        print(f"  Predictions  : {Path(args.output).name}  ({len(df)} samples)")
        print(f"{'=' * width}")
        for lang in LANGUAGES:
            er  = error_rates.get(lang)
            acc = scores.get(lang)
            if er is None:
                continue
            label = METRIC_LABEL[lang]
            bar   = "█" * int((acc or 0) * 40)
            print(f"  {lang:8s}  {label}={er:.4f}  acc={acc:.4f}"
                  f"  n={len(df[df['language']==lang]):4d}  {bar}")
        print(f"  {'─' * (width - 2)}")
        bar = "█" * int(scores["macro_avg"] * 40)
        print(f"  {'macro_avg':8s}                acc={scores['macro_avg']:.4f}  {bar}")
        print(f"{'=' * width}")
        print(f"\nCompetition score: {scores['macro_avg']:.4f}")


if __name__ == "__main__":
    main()
