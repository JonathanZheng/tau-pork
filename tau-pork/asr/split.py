"""
Train/validation split for ASR fine-tuning.

Stratifies by language so each split has the same language distribution.
Writes train.jsonl and val.jsonl to the working directory.

Usage:
    python split.py                      # default 90/10 split
    python split.py --val-ratio 0.1
    python split.py --seed 42
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input",     default="/workspace/asr/asr/asr.jsonl")
parser.add_argument("--train-out", default="/workspace/asr/train.jsonl")
parser.add_argument("--val-out",   default="/workspace/asr/val.jsonl")
parser.add_argument("--val-ratio", type=float, default=0.1)
parser.add_argument("--seed",      type=int,   default=42)
args = parser.parse_args()

random.seed(args.seed)

entries = []
with open(args.input) as f:
    for line in f:
        e = json.loads(line)
        if e.get("transcript", "").strip():   # skip the 2 empty-transcript entries
            entries.append(e)

# Group by language, shuffle each group, then split
by_lang = defaultdict(list)
for e in entries:
    by_lang[e["language"]].append(e)

train_set, val_set = [], []
for lang, group in by_lang.items():
    random.shuffle(group)
    n_val = max(1, int(len(group) * args.val_ratio))
    val_set.extend(group[:n_val])
    train_set.extend(group[n_val:])

# Shuffle the final sets so languages are interleaved during training
random.shuffle(train_set)
random.shuffle(val_set)

for path, data in [(Path(args.train_out), train_set),
                   (Path(args.val_out),   val_set)]:
    with open(path, "w") as f:
        for e in data:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"Wrote {len(data):4d} samples → {path}")

from collections import Counter
print(f"\nTrain language dist: {dict(Counter(e['language'] for e in train_set))}")
print(f"Val   language dist: {dict(Counter(e['language'] for e in val_set))}")
