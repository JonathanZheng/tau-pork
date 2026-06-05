"""
Measure how many tokens each ground-truth transcript needs, so we can set
--max-new-tokens safely without truncating long clips.

Uses the same tokenizer the model uses for generation, so the counts reflect
what the model actually produces (including language-tag prefix and EOS).

Usage:
    python check_token_lengths.py
    python check_token_lengths.py --input val_clean.jsonl
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer

WORK_DIR = Path(os.path.expanduser("~/tau-pork/asr"))

parser = argparse.ArgumentParser()
parser.add_argument("--input", default=str(WORK_DIR / "val.jsonl"),
                    help="JSONL with transcripts to measure")
parser.add_argument("--model", default="knoveleng/polyglot-lion-0.6b",
                    help="Model whose tokenizer to use")
args = parser.parse_args()

LANG_CAP = {"english": "English", "chinese": "Chinese",
            "malay": "Malay", "tamil": "Tamil"}

print(f"Loading tokenizer from {args.model}...")
tok = AutoTokenizer.from_pretrained(args.model)

# Each generated sequence is: "language X<asr_text>{transcript}<eos>"
# Count tokens for the full sequence, since that's what max_new_tokens budgets.
by_lang = defaultdict(list)

with open(args.input) as f:
    for line in f:
        if not line.strip():
            continue
        e = json.loads(line)
        lang = e["language"]
        lang_name = LANG_CAP.get(lang, lang.capitalize())
        full = f"language {lang_name}<asr_text>{e['transcript']}{tok.eos_token}"
        n = len(tok(full, add_special_tokens=False)["input_ids"])
        by_lang[lang].append(n)

print(f"\nGenerated-token-length statistics per language")
print(f"(includes 'language X<asr_text>' prefix and EOS — same as model output)")
print(f"{'─' * 72}")
print(f"{'lang':10s}  {'n':>4s}  {'mean':>6s}  {'median':>6s}  {'min':>5s}  {'p95':>5s}  {'p99':>5s}  {'max':>5s}")
print(f"{'─' * 72}")

all_lens = []
for lang in ["english", "chinese", "malay", "tamil"]:
    if lang not in by_lang:
        continue
    lens = sorted(by_lang[lang])
    all_lens.extend(lens)
    p95 = lens[int(0.95 * len(lens))] if lens else 0
    p99 = lens[int(0.99 * len(lens))] if lens else 0
    print(f"{lang:10s}  {len(lens):4d}  {mean(lens):6.0f}  {median(lens):6.0f}  "
          f"{min(lens):5d}  {p95:5d}  {p99:5d}  {max(lens):5d}")

print(f"{'─' * 72}")
all_lens = sorted(all_lens)
if all_lens:
    p95 = all_lens[int(0.95 * len(all_lens))]
    p99 = all_lens[int(0.99 * len(all_lens))]
    print(f"{'TOTAL':10s}  {len(all_lens):4d}  {mean(all_lens):6.0f}  "
          f"{median(all_lens):6.0f}  {min(all_lens):5d}  {p95:5d}  {p99:5d}  {max(all_lens):5d}")

# Recommendation
print(f"\nRecommendation:")
buffer = 1.15  # 15% safety margin for ASR errors that lengthen output
suggested = int(max(all_lens) * buffer)
print(f"  Max observed:  {max(all_lens)} tokens")
print(f"  p99:           {p99} tokens")
print(f"  Safe setting:  --max-new-tokens {suggested}  (max × 1.15 buffer)")
print(f"  Tight setting: --max-new-tokens {int(p99 * buffer)}  (p99 × 1.15, faster, may clip <1% of long clips)")
