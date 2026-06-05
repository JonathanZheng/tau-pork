import argparse
import json
import soundfile as sf
import os
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

# ── Paths ──
ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))

# The optimal boundaries based on your dataset distribution
MIN_SECONDS = 20.0
MAX_SECONDS = 45.0

def inspect_and_clean(input_path, output_path, mini=None):
    if not input_path.exists():
        print(f"File not found: {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f if line.strip()]

    cleaned_entries = []
    dropped_short = 0
    dropped_long = 0

    print(f"\n{'='*60}")
    print(f"AUDITING: {input_path.name}")
    print(f"{'='*60}")

    for entry in tqdm(entries, desc="Scanning"):
        audio_path = ASR_DIR / entry["audio"]
        try:
            duration = sf.info(str(audio_path)).duration

            # Print suspicious short files for manual review
            if duration <= 3.0:
                print(f"\n[SHORT AUDIO] {entry['audio']}")
                print(f" ├─ Duration: {duration:.2f} seconds")
                print(f" └─ Text    : '{entry['transcript']}'")

            # Apply the dual boundaries
            if duration > MAX_SECONDS:
                dropped_long += 1
            elif duration < MIN_SECONDS:
                dropped_short += 1
            else:
                cleaned_entries.append(entry)

        except Exception:
            dropped_short += 1  # Drop unreadable/corrupted files

    # Save the full clean file
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in cleaned_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"\nSaved {output_path.name}")
    print(f" ├─ Kept: {len(cleaned_entries)} files")
    print(f" ├─ Dropped (Too Long > {MAX_SECONDS}s): {dropped_long}")
    print(f" └─ Dropped (Too Short < {MIN_SECONDS}s): {dropped_short}")

    # Optionally write a stratified mini subset
    if mini is not None:
        by_lang = defaultdict(list)
        for entry in cleaned_entries:
            by_lang[entry["language"]].append(entry)

        mini_entries = []
        for lang, group in by_lang.items():
            taken = group[:mini]
            mini_entries.extend(taken)
            print(f"   mini [{lang}]: {len(taken)} clips")

        mini_path = output_path.with_stem(output_path.stem + "_mini")
        with open(mini_path, 'w', encoding='utf-8') as f:
            for entry in mini_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"Saved {mini_path.name}  ({len(mini_entries)} total clips)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini", type=int, default=None,
                        help="If set, also write a mini subset with this many clips per language")
    args = parser.parse_args()

    inspect_and_clean(WORK_DIR / "train.jsonl", WORK_DIR / "train_clean.jsonl", mini=args.mini)
    inspect_and_clean(WORK_DIR / "val.jsonl",   WORK_DIR / "val_clean.jsonl",   mini=args.mini)
