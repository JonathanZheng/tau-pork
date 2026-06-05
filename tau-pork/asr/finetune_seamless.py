import argparse
import json
import os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "1"
# Some SeamlessM4T ops aren't implemented for MPS; let them fall back to CPU
# rather than crash. Harmless on CUDA/CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoProcessor,
    SeamlessM4TForSpeechToText,
    get_cosine_schedule_with_warmup,
)
from tqdm import tqdm

import soundfile as sf
import librosa

HAS_TORCHAUDIO = False
try:
    import torchaudio
    HAS_TORCHAUDIO = True
except ImportError:
    pass

# SeamlessM4T uses ISO-639-3 codes; map our dataset's language labels.
LANG_CODE = {
    "english": "eng",
    "chinese": "cmn",
    "malay":   "zsm",
    "tamil":   "tam",
}
LANGUAGES = list(LANG_CODE.keys())

ASR_DIR  = Path(os.path.expanduser("~/advanced/asr"))
WORK_DIR = Path(os.path.expanduser("~/til-26/asr/JON"))
parser = argparse.ArgumentParser()
parser.add_argument("--model",       default="facebook/hf-seamless-m4t-medium")
parser.add_argument("--train",       default=str(WORK_DIR / "train_clean.jsonl"))
parser.add_argument("--val",         default=str(WORK_DIR / "val_clean.jsonl"))
parser.add_argument("--audio-dir",   default=str(ASR_DIR))
parser.add_argument("--output-dir",  default=str(WORK_DIR / "checkpoints_seamless"))
parser.add_argument("--epochs",      type=int,   default=8)

parser.add_argument("--batch-size",  type=int,   default=8)
parser.add_argument("--grad-accum",  type=int,   default=4)

parser.add_argument("--lr",          type=float, default=5e-5)
parser.add_argument("--lora-r",      type=int,   default=32)
parser.add_argument("--lora-alpha",  type=int,   default=64)
parser.add_argument("--lora-dropout",type=float, default=0.05)

parser.add_argument("--max-audio-sec", type=float, default=45.0)
parser.add_argument("--max-target-len", type=int, default=256)

parser.add_argument("--no-grad-ckpt",  action="store_true")
parser.add_argument("--save-every",    type=int,   default=1)
parser.add_argument("--patience",      type=int,   default=3)

parser.add_argument("--num-workers",   type=int,   default=8)
parser.add_argument("--use-4bit",      action="store_true",
                    help="Load base model in 4-bit (QLoRA). CUDA only.")
parser.add_argument("--limit",         type=int, default=None,
                    help="Truncate train/val datasets to N samples each (for smoke tests).")
parser.add_argument("--resume",        type=str, default=None,
                    help="Path to a previously saved LoRA adapter dir (e.g. checkpoints_seamless/best) "
                         "to continue training from. Optimizer + LR schedule reset; only adapter "
                         "weights are reused.")
args = parser.parse_args()

AUDIO_DIR   = Path(args.audio_dir)
OUTPUT_DIR  = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = OUTPUT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Device auto-detect: CUDA (T4) > MPS (Apple Silicon) > CPU.
# fp16 on both CUDA and MPS — Apple Silicon handles fp16 in matmul natively
# and it ~halves activation memory, which is the binding constraint on MPS.
# CPU stays fp32 (no fp16 matmul kernel).
if torch.cuda.is_available():
    DEVICE      = "cuda"
    MODEL_DTYPE = torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE      = "mps"
    MODEL_DTYPE = torch.float16
else:
    DEVICE      = "cpu"
    MODEL_DTYPE = torch.float32

IS_CUDA = DEVICE == "cuda"
SAMPLE_RATE = 16_000
# Only print from the main process — spawn workers re-import this module.
if __name__ == "__main__":
    print(f"Using device={DEVICE}  dtype={MODEL_DTYPE}")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class ASRDataset(Dataset):
    def __init__(self, entries, audio_dir, max_audio_sec):
        self.entries     = entries
        self.audio_dir   = Path(audio_dir)
        self.max_samples = int(max_audio_sec * SAMPLE_RATE)

    def __len__(self):
        return len(self.entries)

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
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        if len(audio) > self.max_samples:
            audio = audio[:self.max_samples]

        return {
            "audio":      audio.astype(np.float32),
            "transcript": e["transcript"],
            "language":   e["language"],
        }


class Collator:
    """Module-level callable so DataLoader workers can pickle it under the
    'spawn' start method (macOS / Python 3.12+). Closures cannot be pickled."""

    def __init__(self, processor, max_target_len):
        self.processor      = processor
        self.max_target_len = max_target_len

    def __call__(self, batch):
        tokenizer = self.processor.tokenizer
        feat      = self.processor.feature_extractor

        audios      = [b["audio"] for b in batch]
        transcripts = [b["transcript"] for b in batch]
        languages   = [b["language"] for b in batch]

        audio_inputs = feat(
            audios,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )

        label_ids_list = []
        for text, lang in zip(transcripts, languages):
            tgt = LANG_CODE.get(lang, "eng")
            ids = tokenizer(
                text,
                tgt_lang=tgt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_target_len,
            ).input_ids[0]
            label_ids_list.append(ids)

        max_len = max(t.size(0) for t in label_ids_list)
        pad_id  = tokenizer.pad_token_id
        labels  = torch.full((len(label_ids_list), max_len), pad_id, dtype=torch.long)
        for i, ids in enumerate(label_ids_list):
            labels[i, :ids.size(0)] = ids

        labels_for_loss = labels.clone()
        labels_for_loss[labels_for_loss == pad_id] = -100

        return {
            "input_features": audio_inputs["input_features"],
            "attention_mask": audio_inputs["attention_mask"],
            "labels":         labels_for_loss,
        }


def batch_to_device(batch, device, dtype):
    out = {}
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        if v.is_floating_point():
            out[k] = v.to(device=device, dtype=dtype).contiguous()
        else:
            out[k] = v.to(device=device)
    return out


def main():
    print(f"Loading {args.model} ...")
    processor = AutoProcessor.from_pretrained(args.model)

    model_kwargs = {"dtype": MODEL_DTYPE}
    if args.use_4bit:
        if not IS_CUDA:
            raise SystemExit("--use-4bit requires CUDA; current device is " + DEVICE)
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs.pop("dtype")

    model = SeamlessM4TForSpeechToText.from_pretrained(args.model, **model_kwargs)
    if not args.use_4bit:
        model = model.to(DEVICE)

    for p in model.speech_encoder.parameters():
        p.requires_grad = False

    if args.resume:
        resume_path = str(Path(args.resume).expanduser().resolve())
        if not Path(resume_path, "adapter_config.json").exists():
            raise SystemExit(f"--resume {resume_path} does not contain adapter_config.json")
        print(f"Resuming from LoRA adapter at: {resume_path}")
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            bias="none",
            task_type="SEQ_2_SEQ_LM",
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if not args.no_grad_ckpt:
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    train_entries = load_jsonl(args.train)
    val_entries   = load_jsonl(args.val)
    if args.limit:
        train_entries = train_entries[:args.limit]
        val_entries   = val_entries[:max(1, args.limit // 10)]
        print(f"--limit {args.limit}: truncated to {len(train_entries)} train / {len(val_entries)} val")

    train_dataset = ASRDataset(train_entries, AUDIO_DIR, args.max_audio_sec)
    val_dataset   = ASRDataset(val_entries,   AUDIO_DIR, args.max_audio_sec)

    _collate = Collator(processor, args.max_target_len)

    _loader_kwargs = dict(
        collate_fn=_collate,
        num_workers=args.num_workers,
        pin_memory=IS_CUDA,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  **_loader_kwargs)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, **_loader_kwargs)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    writer = SummaryWriter(log_dir=str(LOG_DIR))
    best_score = -float("inf")
    no_improve = 0

    # When resuming, continue epoch numbering past the highest existing
    # epoch_N directory so we don't clobber prior checkpoints.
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
        model.base_model.model.speech_encoder.eval()

        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} train")):
            batch = batch_to_device(batch, DEVICE, MODEL_DTYPE)
            outputs = model(**batch)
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
                outputs = model(**batch)
                val_loss += outputs.loss.item()

        avg_val = val_loss / len(val_loader)
        current_score = -avg_val

        print(f"\nEpoch {epoch}  train_loss={avg_train:.4f}  val_loss={avg_val:.4f}")
        writer.add_scalar("loss/train", avg_train, epoch)
        writer.add_scalar("loss/val",   avg_val,   epoch)

        if epoch % args.save_every == 0:
            epoch_dir = OUTPUT_DIR / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(epoch_dir)
            processor.save_pretrained(epoch_dir)
            print(f"Epoch checkpoint saved → {epoch_dir}")

        if current_score > best_score:
            best_score = current_score
            no_improve = 0
            best_dir = OUTPUT_DIR / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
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
