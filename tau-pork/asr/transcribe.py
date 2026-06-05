import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from tqdm import tqdm
from postprocess import postprocess
from evaluate import score_dataframe, LANGUAGES, METRIC_LABEL

from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)
from qwen_asr.inference.utils import parse_asr_output
from transformers import AutoConfig, AutoModel, AutoProcessor as HFAutoProcessor
from peft import PeftModel

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
HFAutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

SAMPLE_RATE = 16000

ASR_DIR  = Path(os.path.expanduser("~/tau-pork/asr/asr"))
WORK_DIR = Path(os.path.expanduser("~/tau-pork/asr"))

parser = argparse.ArgumentParser()
parser.add_argument("--model",          default=str(WORK_DIR / "epoch_3"))
parser.add_argument("--base-model",     default="knoveleng/polyglot-lion-0.6b")
parser.add_argument("--input",          default=str(WORK_DIR / "val_clean_mini.jsonl"))
parser.add_argument("--output",         default=str(WORK_DIR / "predictions.jsonl"))
parser.add_argument("--audio-dir",      default=str(ASR_DIR))
parser.add_argument("--batch-size",     type=int, default=8)
parser.add_argument("--max-new-tokens", type=int, default=800)
parser.add_argument("--no-context",     action="store_true")
parser.add_argument("--limit",          type=int, default=None)
parser.add_argument("--ground-truth",   default=str(ASR_DIR / "asr.jsonl"))
parser.add_argument("--no-eval",        action="store_true")
args = parser.parse_args()

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ── Context prompt (plain string — processor.apply_chat_template handles wrapping) ──
CONTEXT = ""
if not args.no_context:
    slang_file = WORK_DIR / "slang.txt"
    if slang_file.exists():
        terms = [l.strip() for l in slang_file.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        CONTEXT = (
            "The following English terms may appear regardless of the spoken language. "
            "Always transcribe them in English exactly as listed: "
            + ", ".join(terms)
        )


def load_audio(path):
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        return audio
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


# ── Load model + adapter ──────────────────────────────────────────────────
print(f"\n[1/3] Loading base model: {args.base_model} on {DEVICE}...")
processor = HFAutoProcessor.from_pretrained(args.base_model)

model = Qwen3ASRForConditionalGeneration.from_pretrained(
    args.base_model, dtype=MODEL_DTYPE
).to(DEVICE)

abs_model_path = str(Path(args.model).expanduser().resolve())
if os.path.exists(os.path.join(abs_model_path, "adapter_config.json")):
    print(f"[2/3] Fusing LoRA weights from: {abs_model_path}")
    model.thinker.model = PeftModel.from_pretrained(model.thinker.model, abs_model_path)
    model.thinker.model = model.thinker.model.merge_and_unload()
    print("      -> LoRA weights merged.")
else:
    print(f"[2/3] No adapter at {abs_model_path} — running base model.")

model.config.use_cache = True
model.thinker.config.use_cache = True
model.eval()
print("[3/3] Model ready.\n")


def transcribe_batch(waveforms, context, max_new_tokens):
    """Run the canonical Qwen3-ASR inference pipeline on a batch."""
    # Use the processor's own apply_chat_template, NOT the tokenizer's.
    # It builds the right text with audio placeholders that get substituted by __call__.
    prompts = []
    for _ in waveforms:
        messages = [
            {"role": "system", "content": context},
            {"role": "user",   "content": [{"type": "audio", "audio": ""}]},
        ]
        prompts.append(processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        ))

    inputs = processor(text=prompts, audio=waveforms,
                       return_tensors="pt", padding=True)
    inputs = inputs.to(DEVICE).to(MODEL_DTYPE)

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)

    sequences = out.sequences if hasattr(out, "sequences") else out
    gen = sequences[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(
        gen, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    hyps = []
    for text in decoded:
        _lang, transcript = parse_asr_output(text, user_language=None)
        hyps.append(transcript or "")
    return hyps


def main():
    with open(args.input, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    if args.limit:
        entries = entries[:args.limit]
        print(f"Limited to {args.limit} samples.")

    predictions = []

    for i in tqdm(range(0, len(entries), args.batch_size), desc="Transcribing"):
        batch_entries = entries[i:i + args.batch_size]

        valid_entries, waveforms = [], []
        for entry in batch_entries:
            wav = load_audio(Path(args.audio_dir) / entry["audio"])
            if wav is not None:
                valid_entries.append(entry)
                waveforms.append(wav)
            else:
                entry["prediction"] = ""
                predictions.append(entry)

        if not waveforms:
            continue

        hyps = transcribe_batch(waveforms, CONTEXT, args.max_new_tokens)

        for entry, hyp in zip(valid_entries, hyps):
            entry["prediction"] = postprocess(hyp, entry["language"])
            predictions.append(entry)

    with open(args.output, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(predictions)} predictions → {args.output}")

    if not args.no_eval and Path(args.ground_truth).exists():
        gt_df   = pd.read_json(args.ground_truth, lines=True)
        pred_df = pd.DataFrame(predictions)
        df = gt_df.merge(pred_df[["key", "prediction"]], on="key", how="inner")
        scores, error_rates = score_dataframe(df)

        width = 55
        print(f"\n{'=' * width}")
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
    elif not args.no_eval:
        print(f"\nSkipping eval: ground truth not found at {args.ground_truth}")


if __name__ == "__main__":
    main()
