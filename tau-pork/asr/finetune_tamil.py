import argparse
import json
import os
from pathlib import Path

# Reduce VRAM fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from functools import partial
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
from tqdm import tqdm
import jiwer

# Fast audio loading. torchaudio.load now routes through torchcodec which
# may not be installed; we keep soundfile + librosa as the always-available
# fallback and probe torchaudio at import to disable it cleanly if broken.
import soundfile as sf
import librosa

HAS_TORCHAUDIO = False
try:
    import torchaudio
    HAS_TORCHAUDIO = True
except ImportError:
    pass

from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)
from transformers import AutoConfig, AutoModel, AutoProcessor as HFAutoProcessor

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
HFAutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

LANGUAGES = ["english", "chinese", "malay", "tamil"]

# ── Paths ─────────────────────────────────────────────────────────────────
ASR_DIR  = Path(os.path.expanduser("~/tau-pork/asr/asr"))
WORK_DIR = Path(os.path.expanduser("~/tau-pork/asr"))

# ── CLI ───────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",       default="knoveleng/polyglot-lion-0.6b")
parser.add_argument("--train",       default=str(WORK_DIR / "train_clean.jsonl"))
parser.add_argument("--val",         default=str(WORK_DIR / "val_clean.jsonl"))
parser.add_argument("--audio-dir",   default=str(ASR_DIR))
parser.add_argument("--output-dir",  default=str(WORK_DIR / "checkpoints"))
parser.add_argument("--epochs",      type=int,   default=6)

# Optimal for Tesla T4 with 45s audio
parser.add_argument("--batch-size",  type=int,   default=2)
parser.add_argument("--grad-accum",  type=int,   default=16)

parser.add_argument("--lr",          type=float, default=5e-5)
parser.add_argument("--lora-r",      type=int,   default=32)
parser.add_argument("--lora-alpha",  type=int,   default=64)
parser.add_argument("--lora-dropout",type=float, default=0.05)

parser.add_argument("--max-audio-sec", type=float, default=45.0)

parser.add_argument("--no-context",    action="store_true")
parser.add_argument("--no-grad-ckpt",  action="store_true")
parser.add_argument("--save-every",    type=int,   default=1)
parser.add_argument("--patience",      type=int,   default=3)

# Fast-track training enabled by default
parser.add_argument("--skip-decode", action="store_true", default=True)
parser.add_argument("--decode", dest="skip_decode", action="store_false")

parser.add_argument("--num-workers",   type=int,   default=4)

# ── Tamil-focused continuation (phase 2) ──
parser.add_argument("--tamil-weight",        type=float, default=1.0,
                    help="WeightedRandomSampler weight on Tamil samples. 1.0 = no oversampling. "
                         "Try 3.0 for Tamil-focused continuation training.")
parser.add_argument("--audio-augment-tamil", action="store_true",
                    help="Apply random speed perturbation (0.9x / 1.1x, 50%% probability) to "
                         "Tamil clips. Use with --tamil-weight to avoid memorizing replays.")
parser.add_argument("--resume",              type=str, default=None,
                    help="Path to a saved LoRA adapter directory (e.g. checkpoints/best) to "
                         "continue training from. Optimizer + LR schedule reset; only adapter "
                         "weights are reused.")
args = parser.parse_args()

AUDIO_DIR   = Path(args.audio_dir)
OUTPUT_DIR  = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = OUTPUT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
SAMPLE_RATE = 16_000

# ── Context prompt ────────────────────────────────────────────────────────
CONTEXT = ""
if not args.no_context:
    slang_file = WORK_DIR / "slang.txt"
    if slang_file.exists():
        terms = [l.strip() for l in slang_file.read_text().splitlines() if l.strip() and not l.startswith("#")]
        CONTEXT = "The following English terms may appear regardless of the spoken language. Always transcribe them in English exactly as listed: " + ", ".join(terms)

# ── Dataset ───────────────────────────────────────────────────────────────
def load_jsonl(path):
    with open(path) as f: return [json.loads(l) for l in f if l.strip()]

class ASRDataset(Dataset):
    def __init__(self, entries, audio_dir, processor, context, max_audio_sec,
                 augment_tamil=False, training=True):
        self.entries        = entries
        self.audio_dir      = Path(audio_dir)
        self.processor      = processor
        self.context        = context
        self.max_samples    = int(max_audio_sec * SAMPLE_RATE)
        self.augment_tamil  = augment_tamil
        self.training       = training

    def __len__(self): return len(self.entries)

    def _speed_perturb(self, audio):
        """Random speed perturbation, librosa time-stretch. Returns audio at
        the same sample rate but with a different effective duration. We
        apply this only to Tamil clips (during training) so the model sees
        a different signal each time a Tamil clip is replayed by the
        WeightedRandomSampler — preventing memorization of specific clips."""
        if np.random.random() > 0.5:
            return audio
        rate = float(np.random.choice([0.9, 1.1]))
        try:
            return librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)
        except Exception:
            return audio

    def __getitem__(self, idx):
        e = self.entries[idx]
        audio_path = self.audio_dir / e["audio"]

        audio = None
        if HAS_TORCHAUDIO:
            try:
                waveform, sr = torchaudio.load(str(audio_path))
                if sr != SAMPLE_RATE:
                    waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                audio = waveform.squeeze(0).numpy()
            except (ImportError, RuntimeError):
                audio = None

        if audio is None:
            audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if len(audio.shape) > 1 and audio.shape[1] > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        # Tamil-only audio augmentation, applied BEFORE the max-length cap
        # so the post-stretch audio respects the same upper bound.
        if self.training and self.augment_tamil and e["language"] == "tamil":
            audio = self._speed_perturb(audio)

        if len(audio) > self.max_samples:
            audio = audio[:self.max_samples]

        return {"audio": audio, "transcript": e["transcript"], "language": e["language"]}

def collate_fn(batch, processor, context):
    audios      = [b["audio"] for b in batch]
    languages   = [b["language"] for b in batch]
    transcripts = [b["transcript"] for b in batch]

    # Build prompts WITHOUT language hint — the model must learn to emit
    # "language X<asr_text>transcript" itself. This strengthens its language
    # ID capability at inference; baking the hint into the prompt at train
    # time caused inference-time collapse on Tamil (model assumed English
    # when its own language ID was weak).
    lang_cap = {"english": "English", "chinese": "Chinese",
                "malay": "Malay", "tamil": "Tamil"}
    prompts = []
    targets = []
    for lang, transcript in zip(languages, transcripts):
        lang_name = lang_cap.get(lang, lang.capitalize())
        messages = [
            {"role": "system", "content": context or ""},
            {"role": "user",   "content": [{"type": "audio", "audio": ""}]},
        ]
        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        # Target is the model's native output format. Language tag is now
        # part of what we train it to predict, not part of the prompt.
        target = f"language {lang_name}<asr_text>{transcript}" + processor.tokenizer.eos_token
        prompts.append(prompt)
        targets.append(prompt + target)

    # Tokenize the full sequence (prompt + target) with audio
    inputs = processor(
        text=targets, audio=audios,
        return_tensors="pt", padding=True,
    )

    # Mask everything up to and including the assistant generation header,
    # so the model is trained on the full target including "language X<asr_text>".
    # The processor's chat template ends the prompt with "<|im_start|>assistant\n".
    assistant_header_ids = processor.tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )

    input_ids = inputs["input_ids"]
    labels    = input_ids.clone()

    for i in range(labels.shape[0]):
        ids = labels[i].tolist()
        found = -1
        for j in range(len(ids) - len(assistant_header_ids), -1, -1):
            if ids[j:j+len(assistant_header_ids)] == assistant_header_ids:
                found = j + len(assistant_header_ids)
                break
        if found != -1:
            labels[i, :found] = -100
        else:
            print(f"WARNING: assistant header not found in sample {i} — masking entire sequence")
            labels[i] = -100

    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"] = labels
    return inputs

def batch_to_device(batch, device, dtype):
    result = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            result[k] = v.to(device=device, dtype=dtype).contiguous() if v.is_floating_point() else v.to(device=device)
        else: result[k] = v
    return result

def main():
    # ── Load model ────────────────────────────────────────────────────────
    print(f"Loading {args.model} ...")
    processor = HFAutoProcessor.from_pretrained(args.model)

    if not getattr(processor.tokenizer, "chat_template", None):
        processor.tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'system' and message['content'] %}<|im_start|>system\n{{ message['content'] }}<|im_end|>\n{% endif %}{% endfor %}{% for message in messages %}{% if message['role'] == 'user' %}<|im_start|>user\n{{ message['content'] }}<|im_end|>\n{% elif message['role'] == 'assistant' %}<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.model, dtype=MODEL_DTYPE).to(DEVICE)

    # Freeze audio tower
    for param in model.thinker.audio_tower.parameters(): param.requires_grad = False

    # ── Apply LoRA ────────────────────────────────────────────────────────
    if args.resume:
        resume_path = str(Path(args.resume).expanduser().resolve())
        if not (Path(resume_path) / "adapter_config.json").exists():
            raise SystemExit(f"--resume {resume_path} has no adapter_config.json")
        print(f"Resuming from LoRA adapter at: {resume_path}")
        model.thinker.model = PeftModel.from_pretrained(
            model.thinker.model, resume_path, is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model.thinker.model = get_peft_model(model.thinker.model, lora_config)

    if not args.no_grad_ckpt:
        model.config.use_cache = False
        model.thinker.config.use_cache = False
        if hasattr(model.thinker.model, "gradient_checkpointing_enable"):
            model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.thinker.model, "enable_input_require_grads"):
            model.thinker.model.enable_input_require_grads()

    # ── Data loaders ──────────────────────────────────────────────────────
    train_entries = load_jsonl(args.train)
    val_entries   = load_jsonl(args.val)

    train_dataset = ASRDataset(train_entries, AUDIO_DIR, processor, CONTEXT, args.max_audio_sec,
                               augment_tamil=args.audio_augment_tamil, training=True)
    val_dataset   = ASRDataset(val_entries,   AUDIO_DIR, processor, CONTEXT, args.max_audio_sec,
                               augment_tamil=False, training=False)

    # partial (not lambda) so DataLoader workers can pickle it under spawn.
    _collate = partial(collate_fn, processor=processor, context=CONTEXT)

    if args.tamil_weight != 1.0:
        # Additive oversampling: every clip is seen once per epoch (full
        # non-Tamil coverage guaranteed), then extra Tamil copies are
        # appended. This avoids WeightedRandomSampler's flaw of dropping
        # ~11% of non-Tamil clips each epoch.
        base_indices  = list(range(len(train_entries)))
        tamil_indices = [i for i, e in enumerate(train_entries)
                         if e["language"] == "tamil"]

        extra        = args.tamil_weight - 1.0        # e.g. 1.5 -> 0.5
        full_copies  = int(extra)                     # whole extra passes
        frac         = extra - full_copies            # fractional remainder

        expanded = list(base_indices)
        expanded += tamil_indices * full_copies
        if frac > 0:
            k = int(round(frac * len(tamil_indices)))
            expanded += list(np.random.choice(tamil_indices, size=k, replace=False))

        n_tamil_eff = len(tamil_indices) + len(tamil_indices) * full_copies + \
                      (int(round(frac * len(tamil_indices))) if frac > 0 else 0)
        print(f"Tamil oversampling (additive): weight={args.tamil_weight}  "
              f"Tamil {len(tamil_indices)}->{n_tamil_eff} per epoch, "
              f"non-Tamil {len(base_indices) - len(tamil_indices)} (all kept). "
              f"Epoch size {len(base_indices)}->{len(expanded)}.")

        sampler = SubsetRandomSampler(expanded)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, sampler=sampler,
            collate_fn=_collate, num_workers=args.num_workers, pin_memory=True,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            collate_fn=_collate, num_workers=args.num_workers, pin_memory=True,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            collate_fn=_collate, num_workers=args.num_workers,
                            pin_memory=True,
                            prefetch_factor=2 if args.num_workers > 0 else None)

    # ── Optimiser + scheduler ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total_steps  = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler    = get_cosine_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    # ── Training loop ─────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=str(LOG_DIR))
    best_score = -float("inf")
    no_improve = 0

    start_epoch = 1
    if args.resume:
        existing = [int(p.name.split("_")[1]) for p in OUTPUT_DIR.glob("epoch_*")
                    if p.is_dir() and p.name.split("_")[1].isdigit()]
        if existing:
            start_epoch = max(existing) + 1
            print(f"Resume detected — continuing from epoch {start_epoch}")

    end_epoch = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        model.thinker.audio_tower.eval()

        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} train")):
            batch = batch_to_device(batch, DEVICE, MODEL_DTYPE)
            outputs = model.thinker(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            train_loss += outputs.loss.item()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        if len(train_loader) % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch} val"):
                batch = batch_to_device(batch, DEVICE, MODEL_DTYPE)
                outputs = model.thinker(**batch)
                val_loss += outputs.loss.item()

        avg_val = val_loss / len(val_loader)
        current_score = -avg_val
        print(f"\nEpoch {epoch}  train_loss={avg_train:.4f}  val_loss={avg_val:.4f} (Decode skipped)")

        if epoch % args.save_every == 0:
            epoch_dir = OUTPUT_DIR / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            model.thinker.model.save_pretrained(epoch_dir)
            processor.save_pretrained(epoch_dir)
            print(f"Epoch checkpoint saved → {epoch_dir}")

        if current_score > best_score:
            best_score = current_score
            no_improve = 0
            best_dir = OUTPUT_DIR / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.thinker.model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"New best model and adapter saved → {best_dir}")
        else:
            no_improve += 1
            print(f"No improvement for {no_improve}/{args.patience} epochs")
            if no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    writer.close()


if __name__ == "__main__":
    main()
