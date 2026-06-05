import argparse
import difflib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from tqdm import tqdm

from transformers import AutoProcessor, SeamlessM4TForSpeechToText
from peft import PeftModel

from postprocess import postprocess
from evaluate import score_dataframe, LANGUAGES, METRIC_LABEL

SAMPLE_RATE = 16_000

LANG_CODE = {
    "english": "eng",
    "chinese": "cmn",
    "malay":   "zsm",
    "tamil":   "tam",
}

ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))

parser = argparse.ArgumentParser()
parser.add_argument("--model",          default=str(WORK_DIR / "checkpoints_seamless" / "best"))
parser.add_argument("--base-model",     default="facebook/hf-seamless-m4t-medium")
parser.add_argument("--input",          default=str(WORK_DIR / "val_clean.jsonl"))
parser.add_argument("--output",         default=str(WORK_DIR / "predictions_seamless.jsonl"))
parser.add_argument("--audio-dir",      default=str(ASR_DIR))
parser.add_argument("--batch-size",     type=int, default=8)
parser.add_argument("--max-new-tokens", type=int, default=800)
parser.add_argument("--num-beams",      type=int, default=4)
parser.add_argument("--max-audio-sec",  type=float, default=45.0)
parser.add_argument("--limit",          type=int, default=None)
parser.add_argument("--ground-truth",   default=str(ASR_DIR / "asr.jsonl"))
parser.add_argument("--no-eval",        action="store_true")
parser.add_argument("--translit-map",   default=None,
                    help="Optional path to translit_map.json (from build_translit_map.py). "
                         "Applies cleanup substitutions on Tamil/Chinese/Malay predictions.")
args = parser.parse_args()


# Load and compile the optional transliteration cleanup map.
_TRANSLIT = {}
if args.translit_map:
    raw = json.loads(Path(args.translit_map).read_text())
    # Pre-sort patterns by length descending so longer phrases match first
    # (avoids "Haven" eating a token of "North Haven").
    for lang, entries in raw.items():
        pairs = sorted(entries.items(), key=lambda kv: -len(kv[0]))
        _TRANSLIT[lang] = [(re.compile(re.escape(k)), v["target"]) for k, v in pairs]
    total = sum(len(v) for v in _TRANSLIT.values())
    print(f"Loaded {total} translit cleanup entries from {args.translit_map}")


def apply_translit(text: str, language: str) -> str:
    if language not in _TRANSLIT:
        return text
    for pat, target in _TRANSLIT[language]:
        text = pat.sub(target, text)
    return text

if torch.cuda.is_available():
    DEVICE, MODEL_DTYPE = "cuda", torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE, MODEL_DTYPE = "mps", torch.float16
else:
    DEVICE, MODEL_DTYPE = "cpu", torch.float32
print(f"Using device={DEVICE}  dtype={MODEL_DTYPE}")

MAX_SAMPLES = int(args.max_audio_sec * SAMPLE_RATE)


def load_audio(path):
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]
        return audio
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


print(f"\n[1/3] Loading base model: {args.base_model} on {DEVICE}...")
processor = AutoProcessor.from_pretrained(args.base_model)
model = SeamlessM4TForSpeechToText.from_pretrained(args.base_model, dtype=MODEL_DTYPE).to(DEVICE)

abs_model_path = str(Path(args.model).expanduser().resolve())
if os.path.exists(os.path.join(abs_model_path, "adapter_config.json")):
    print(f"[2/3] Fusing LoRA weights from: {abs_model_path}")
    model = PeftModel.from_pretrained(model, abs_model_path)
    model = model.merge_and_unload()
    print("      -> LoRA weights merged.")
else:
    print(f"[2/3] No adapter at {abs_model_path} — running base model.")

model.eval()
print("[3/3] Model ready.\n")


@torch.inference_mode()
def transcribe_batch(waveforms, language):
    """Transcribe a list of waveforms that all share the same target language."""
    tgt = LANG_CODE.get(language, "eng")
    inputs = processor(
        audios=waveforms,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    input_features = inputs["input_features"].to(DEVICE, dtype=MODEL_DTYPE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    gen = model.generate(
        input_features=input_features,
        attention_mask=attention_mask,
        tgt_lang=tgt,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        do_sample=False,
    )
    # SeamlessM4TForSpeechToText.generate returns LongTensor of token ids.
    if hasattr(gen, "sequences"):
        gen = gen.sequences
    return processor.batch_decode(gen, skip_special_tokens=True)


def main():
    with open(args.input, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        entries = entries[: args.limit]
        print(f"Limited to {args.limit} samples.")

    # Load audio and bucket entries by language so each generate() call has a
    # single tgt_lang. Preserve original order via the index.
    by_lang = defaultdict(list)
    failed  = []
    print("Loading audio...")
    for idx, entry in enumerate(tqdm(entries)):
        wav = load_audio(Path(args.audio_dir) / entry["audio"])
        if wav is None:
            entry["prediction"] = ""
            failed.append((idx, entry))
        else:
            by_lang[entry["language"]].append((idx, entry, wav))

    results = [None] * len(entries)
    for idx, entry in failed:
        results[idx] = entry

    for lang, items in by_lang.items():
        print(f"\nTranscribing {lang}: {len(items)} samples")
        for i in tqdm(range(0, len(items), args.batch_size), desc=lang):
            chunk = items[i : i + args.batch_size]
            waveforms = [w for _, _, w in chunk]
            hyps = transcribe_batch(waveforms, lang)
            for (idx, entry, _), hyp in zip(chunk, hyps):
                cleaned = apply_translit(hyp or "", entry["language"])
                entry["prediction"] = postprocess(cleaned, entry["language"])
                results[idx] = entry

    predictions = [r for r in results if r is not None]
    with open(args.output, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(predictions)} predictions → {args.output}")

    if args.no_eval or not Path(args.ground_truth).exists():
        if not args.no_eval:
            print(f"\nSkipping eval: ground truth not found at {args.ground_truth}")
        return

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


if __name__ == "__main__":
    main()
