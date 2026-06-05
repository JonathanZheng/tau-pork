import json
import soundfile as sf
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

# ── Paths ──
ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))

def analyze_durations(jsonl_filename):
    jsonl_path = ASR_DIR / jsonl_filename
    if not jsonl_path.exists():
        print(f"File not found: {jsonl_path}")
        return

    # Load JSONL entries
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f if line.strip()]

    durations = []
    
    # Read headers to get durations
    for entry in tqdm(entries, desc=f"Scanning {jsonl_filename}"):
        audio_path = ASR_DIR / entry["audio"]
        try:
            # sf.info reads just the header, making it lightning fast
            info = sf.info(str(audio_path))
            durations.append(info.duration)
        except Exception as e:
            print(f"\nCould not read {audio_path}: {e}")

    if not durations:
        print("No valid audio files found.")
        return

    # Calculate statistics
    dur_array = np.array(durations)
    max_dur = np.max(dur_array)
    min_dur = np.min(dur_array)
    mean_dur = np.mean(dur_array)
    p95 = np.percentile(dur_array, 95)
    p99 = np.percentile(dur_array, 99)

    # Print Report
    print(f"\n{'='*40}")
    print(f"📊 Audio Duration Report: {jsonl_filename}")
    print(f"{'='*40}")
    print(f"Total Files Analyzed : {len(durations):,}")
    print(f"Absolute Maximum     : {max_dur:.2f} seconds")
    print(f"Absolute Minimum     : {min_dur:.2f} seconds")
    print(f"Average (Mean)       : {mean_dur:.2f} seconds")
    print(f"{'-'*40}")
    print(f"95% of files are under: {p95:.2f} seconds")
    print(f"99% of files are under: {p99:.2f} seconds")
    print(f"{'-'*40}")
    print(f"Files > 20s : {np.sum(dur_array > 20):,}")
    print(f"Files > 30s : {np.sum(dur_array > 30):,}")
    print(f"Files > 40s : {np.sum(dur_array > 40):,}")
    print(f"{'='*40}\n")

if __name__ == "__main__":
    analyze_durations(WORK_DIR / "train.jsonl")
    analyze_durations(WORK_DIR / "val.jsonl")