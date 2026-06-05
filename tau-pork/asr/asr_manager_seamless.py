"""SeamlessM4T-based ASR manager (no vLLM, no libcuda dance).

Drop-in for asr_server.py. Uses native PyTorch transformers. SeamlessM4T's
generate() requires a target language; since the submission API doesn't
provide one, we use Whisper-tiny to detect language per audio clip.

Pipeline per request:
    audio bytes -> waveform -> Whisper-tiny (lang ID)
                            -> SeamlessM4T  (transcription with tgt_lang)
                            -> postprocess (number normalization, opencc)
"""
import io
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
import librosa

from transformers import (
    AutoProcessor,
    SeamlessM4TForSpeechToText,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from peft import PeftModel

from postprocess import postprocess


SAMPLE_RATE   = 16_000
MAX_AUDIO_SEC = 45
MAX_SAMPLES   = MAX_AUDIO_SEC * SAMPLE_RATE

# Map Whisper's ISO-639-1 output to our internal labels and to SeamlessM4T's
# ISO-639-3 codes.
WHISPER_TO_LANG = {"en": "english", "zh": "chinese", "ms": "malay", "ta": "tamil"}
LANG_CODE       = {"english": "eng", "chinese": "cmn", "malay": "zsm", "tamil": "tam"}

# Paths (overridable via env so the docker image can mount different locations).
BASE_MODEL_PATH = os.environ.get("SEAMLESS_BASE_MODEL", "facebook/hf-seamless-m4t-medium")
ADAPTER_PATH    = os.environ.get("SEAMLESS_ADAPTER",    "/workspace/best")
WHISPER_PATH    = os.environ.get("WHISPER_MODEL",       "openai/whisper-tiny")

# Generation knobs. num_beams=1 (greedy) is meaningfully faster on T4; flip
# to 4 if accuracy outweighs latency for your evaluation.
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 800))
NUM_BEAMS      = int(os.environ.get("NUM_BEAMS", 1))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True


class ASRManager:
    def __init__(self):
        print(f"[ASRManager] Loading on {DEVICE} ({DTYPE})")

        # ── 1) Whisper-tiny for language identification ──────────────────
        print(f"[ASRManager] Loading Whisper-tiny from {WHISPER_PATH} ...")
        self.whisper_proc = WhisperProcessor.from_pretrained(WHISPER_PATH)
        self.whisper = WhisperForConditionalGeneration.from_pretrained(
            WHISPER_PATH, dtype=DTYPE
        ).to(DEVICE).eval()

        # ── 2) SeamlessM4T + merged LoRA ────────────────────────────────
        print(f"[ASRManager] Loading SeamlessM4T from {BASE_MODEL_PATH} ...")
        self.processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH)
        model = SeamlessM4TForSpeechToText.from_pretrained(
            BASE_MODEL_PATH, dtype=DTYPE
        ).to(DEVICE)

        adapter_dir = Path(ADAPTER_PATH)
        if (adapter_dir / "adapter_config.json").exists():
            print(f"[ASRManager] Merging LoRA adapter from {adapter_dir}")
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            model = model.merge_and_unload()
        else:
            print(f"[ASRManager] No adapter at {adapter_dir} — using base model only.")
        self.model = model.eval()

        print("[ASRManager] Ready.")

    # ── audio I/O ────────────────────────────────────────────────────────

    def _decode_audio(self, audio_bytes: bytes) -> np.ndarray:
        audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]
        return audio

    # ── language detection ──────────────────────────────────────────────

    @torch.inference_mode()
    def _detect_language(self, audio_list):
        """Per-audio language label drawn from {english, chinese, malay, tamil}."""
        inputs = self.whisper_proc(
            audio_list, return_tensors="pt", sampling_rate=SAMPLE_RATE
        )
        feats = inputs.input_features.to(DEVICE, dtype=DTYPE)
        # Generate a few tokens — Whisper prefixes the output with the
        # language tag (e.g. "<|zh|>"). 4 tokens is enough to capture it.
        gen = self.whisper.generate(feats, max_new_tokens=4)
        decoded = self.whisper_proc.batch_decode(gen, skip_special_tokens=False)

        out = []
        for d in decoded:
            m = re.search(r"<\|(\w{2})\|>", d)
            code = m.group(1) if m else "en"
            out.append(WHISPER_TO_LANG.get(code, "english"))
        return out

    # ── transcription ───────────────────────────────────────────────────

    @torch.inference_mode()
    def _transcribe(self, audio_list, language: str):
        tgt = LANG_CODE.get(language, "eng")
        inputs = self.processor(
            audio=audio_list,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        input_features = inputs["input_features"].to(DEVICE, dtype=DTYPE)
        attention_mask = inputs["attention_mask"].to(DEVICE)

        gen = self.model.generate(
            input_features=input_features,
            attention_mask=attention_mask,
            tgt_lang=tgt,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            do_sample=False,
        )
        if hasattr(gen, "sequences"):
            gen = gen.sequences
        return self.processor.batch_decode(gen, skip_special_tokens=True)

    # ── public API ──────────────────────────────────────────────────────

    def batch_asr(self, audio_bytes_list):
        if not audio_bytes_list:
            return []

        audios = [self._decode_audio(b) for b in audio_bytes_list]

        # 1) Detect language per clip (batched)
        languages = self._detect_language(audios)

        # 2) Group by language so each generate() call uses one tgt_lang.
        by_lang = defaultdict(list)
        for idx, (audio, lang) in enumerate(zip(audios, languages)):
            by_lang[lang].append((idx, audio))

        results = [""] * len(audios)
        for lang, items in by_lang.items():
            idxs  = [i for i, _ in items]
            wavs  = [a for _, a in items]
            preds = self._transcribe(wavs, lang)
            for i, pred in zip(idxs, preds):
                results[i] = postprocess(pred or "", lang)

        return results
