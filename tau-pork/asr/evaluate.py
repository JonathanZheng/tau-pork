"""
Evaluate transcription predictions against ground truth using competition metrics.

Usage:
    python evaluate.py
    python evaluate.py --predictions output/preds_knoveleng__polyglot-lion-0.6b_ctx.jsonl
    python evaluate.py --language tamil   # score one language only
"""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────
ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))

# ── Exact competition transforms ──────────────────────────────────────────
wer_transforms = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.SubstituteRegexes({"-": " ", "—": " ", "–": " "}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

cer_transforms = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.SubstituteRegexes({"-": "", "—": "", "–": ""}),
    jiwer.RemoveWhiteSpace(replace_by_space=False),
    jiwer.RemovePunctuation(),
    jiwer.ReduceToListOfListOfChars(),
])

LANGUAGES = ["english", "chinese", "malay", "tamil"]
METRIC_LABEL = {"english": "WER", "malay": "WER", "tamil": "WER", "chinese": "CER"}


def score_dataframe(df: pd.DataFrame):
    buckets = {
        lang: {
            "hypothesis": [],
            "reference": [],
            "scorer": (
                partial(jiwer.cer,
                        reference_transform=cer_transforms,
                        hypothesis_transform=cer_transforms)
                if lang == "chinese" else
                partial(jiwer.wer,
                        reference_transform=wer_transforms,
                        hypothesis_transform=wer_transforms)
            ),
        }
        for lang in LANGUAGES
    }

    for _, row in df.iterrows():
        pred = row.get("prediction", "")
        ref  = row.get("transcript", "")
        if not ref:   # skip empty ground truth (keys 1979, 3096)
            continue
        if not pred or pred == "[ERROR]":
            pred = ""
        lang = row["language"]
        buckets[lang]["hypothesis"].append(str(pred))
        buckets[lang]["reference"].append(str(ref))

    error_rates = {}
    for lang, d in buckets.items():
        if not d["hypothesis"]:
            error_rates[lang] = None
            continue
        error_rates[lang] = d["scorer"](d["reference"], d["hypothesis"])

    scores = {
        lang: (max(0.0, 1.0 - er) if er is not None else None)
        for lang, er in error_rates.items()
    }
    valid = [v for v in scores.values() if v is not None]
    scores["macro_avg"] = float(np.mean(valid)) if valid else 0.0
    return scores, error_rates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ground-truth",
        default=str(ASR_DIR / "asr.jsonl"),
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Path to predictions JSONL. Auto-discovers latest if omitted.",
    )
    parser.add_argument("--language", default=None,
                        help="Filter to one language for quick checks.")
    args = parser.parse_args()

    # Load ground truth
    gt_df = pd.read_json(args.ground_truth, lines=True)

    # Auto-discover predictions if not specified
    if args.predictions is None:
        output_dir = WORK_DIR / "output"
        candidates = sorted(output_dir.glob("preds_*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            print("No prediction files found in output/. Run transcribe.py first.")
            return
        pred_path = candidates[-1]
        print(f"Using latest predictions: {pred_path.name}")
    else:
        pred_path = Path(args.predictions)

    pred_df = pd.read_json(pred_path, lines=True)

    # Merge on key — inner join so only samples with predictions are scored
    df = gt_df.merge(pred_df[["key", "prediction"]], on="key", how="inner")

    if args.language:
        df = df[df["language"] == args.language]
        print(f"Evaluating {args.language} only ({len(df)} samples)")

    scores, error_rates = score_dataframe(df)

    # Pretty print
    width = 55
    print(f"\n{'=' * width}")
    print(f"  Predictions : {pred_path.name}")
    print(f"  Ground truth: {Path(args.ground_truth).name}")
    print(f"{'=' * width}")
    for lang in LANGUAGES:
        er    = error_rates.get(lang)
        acc   = scores.get(lang)
        if er is None:
            continue
        label   = METRIC_LABEL[lang]
        bar     = "█" * int((acc or 0) * 40)
        er_str  = f"{er:.4f}"
        acc_str = f"{acc:.4f}"
        n       = len(df[df["language"] == lang])
        print(f"  {lang:8s}  {label}={er_str}  acc={acc_str}  n={n:4d}  {bar}")
    print(f"  {'─' * (width - 2)}")
    bar = "█" * int(scores["macro_avg"] * 40)
    print(f"  {'macro_avg':8s}                acc={scores['macro_avg']:.4f}  {bar}")
    print(f"{'=' * width}")
    print(f"\nCompetition score: {scores['macro_avg']:.4f}")


if __name__ == "__main__":
    main()