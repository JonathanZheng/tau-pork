"""
Filter train/val sets to Tamil-only clips between MIN_SECONDS and MAX_SECONDS.
Outputs train_clean_tamil.jsonl and val_clean_tamil.jsonl for isolated
Tamil fine-tuning experiments.
"""
import json
import soundfile as sf
import os
from pathlib import Path
from tqdm import tqdm

# ── Paths ──
ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))

MIN_SECONDS = 20.0
MAX_SECONDS = 45.0
TARGET_LANG = "tamil"


def filter_tamil(input_path, output_path):
    if not input_path.exists():
        print(f"File not found: {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # Pre-filter by language so we only sniff audio for Tamil clips
    tamil_entries = [e for e in entries if e.get("language") == TARGET_LANG]

    print(f"\n{'='*60}")
    print(f"FILTERING TAMIL: {input_path.name}")
    print(f"  Tamil entries in input: {len(tamil_entries)}/{len(entries)}")
    print(f"{'='*60}")

    kept = []
    dropped_short = 0
    dropped_long  = 0
    dropped_error = 0

    for entry in tqdm(tamil_entries, desc="Scanning"):
        audio_path = ASR_DIR / entry["audio"]
        try:
            duration = sf.info(str(audio_path)).duration
            if duration > MAX_SECONDS:
                dropped_long += 1
            elif duration < MIN_SECONDS:
                dropped_short += 1
            else:
                kept.append(entry)
        except Exception as e:
            print(f"  [ERROR] {entry['audio']}: {e}")
            dropped_error += 1

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in kept:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"\nSaved {output_path.name}")
    print(f" ├─ Kept: {len(kept)} Tamil clips")
    print(f" ├─ Dropped (> {MAX_SECONDS}s):  {dropped_long}")
    print(f" ├─ Dropped (< {MIN_SECONDS}s):  {dropped_short}")
    print(f" └─ Dropped (read error): {dropped_error}")


if __name__ == "__main__":
    filter_tamil(WORK_DIR / "train.jsonl", WORK_DIR / "train_clean_tamil.jsonl")
    filter_tamil(WORK_DIR / "val.jsonl",   WORK_DIR / "val_clean_tamil.jsonl")
