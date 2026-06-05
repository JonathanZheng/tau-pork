__version__ = "1.0.0"  # bumped when public API (parse_args / build_context / train_phase*) changes

import argparse, json, os, numpy as np, torch
import soundfile as sf, librosa
from pathlib import Path
from functools import partial
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoConfig, AutoModel, AutoProcessor as HFAutoProcessor, get_cosine_schedule_with_warmup
from tqdm import tqdm

from qwen_asr.core.transformers_backend import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "1"

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
HFAutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

# ── CLI ───────────────────────────────────────────────────────────────────
# Notebook usage:
#   from finetuning_custom import parse_args, build_context, train_phase1, train_phase2
#   args = parse_args(["--output-dir", "checkpoints_v3", "--p1-lr", "2e-5"])
#   ctx  = build_context(args)        # cell 1: heavy setup (load model, build loaders)
#   train_phase1(args, ctx)           # cell 2+: training, re-runnable
#   train_phase2(args, ctx)
def _build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",          default="knoveleng/polyglot-lion-0.6b")
    parser.add_argument("--train",          default=os.path.expanduser("~/til-26/asr/JON/train_clean.jsonl"))
    parser.add_argument("--val",            default=os.path.expanduser("~/til-26/asr/JON/val_clean.jsonl"))
    parser.add_argument("--audio-dir",      default=os.path.expanduser("~/advanced/asr"))
    parser.add_argument("--output-dir",     default=os.path.expanduser("~/til-26/asr/train/checkpoints_v3"))
    # ── Phase 1 ──
    parser.add_argument("--p1-epochs",      type=int,   default=5)
    parser.add_argument("--p1-lr",          type=float, default=2e-5)
    # ── Phase 2 ──
    parser.add_argument("--p2-epochs",      type=int,   default=5)
    parser.add_argument("--p2-lr",          type=float, default=5e-6)
    parser.add_argument("--p2-tamil-weight",     type=float, default=1.5,
                        help="Oversample Tamil by this factor in phase 2")
    parser.add_argument("--p2-tamil-loss-scale", type=float, default=1.0,
                        help="Per-sample loss weight for Tamil in phase 2")
    # ── Shared ──
    parser.add_argument("--batch-size",     type=int,   default=2)
    parser.add_argument("--grad-accum",     type=int,   default=16)
    parser.add_argument("--lora-r",         type=int,   default=32)
    parser.add_argument("--lora-alpha",     type=int,   default=64)
    parser.add_argument("--lora-dropout",   type=float, default=0.05)
    parser.add_argument("--max-audio-sec",  type=float, default=45.0)
    parser.add_argument("--no-context",     action="store_true")
    parser.add_argument("--no-grad-ckpt",   action="store_true")
    parser.add_argument("--save-every",     type=int,   default=1)
    parser.add_argument("--patience",       type=int,   default=4,
                        help="Early stopping patience (applied per phase)")
    parser.add_argument("--num-workers",    type=int,   default=4)
    parser.add_argument("--audio-augment-tamil", action="store_true")
    parser.add_argument("--resume",         type=str,   default=None)

    # ── Operational / regularization knobs ─────────────────────────────────
    parser.add_argument("--skip-phase1",    action="store_true",
                        help="Skip phase 1 (uniform). Useful when you already have a good "
                             "uniform-trained checkpoint and only want phase-2 Tamil tuning. "
                             "Combine with --resume <path>.")
    parser.add_argument("--skip-phase2",    action="store_true",
                        help="Skip phase 2 (Tamil-focused). Useful for a clean uniform-only baseline.")
    parser.add_argument("--weight-decay",   type=float, default=0.01,
                        help="AdamW weight decay (regularization). Bump (0.05/0.1) if model overfits.")
    parser.add_argument("--p2-stop-metric", default="tamil",
                        choices=["macro", "tamil", "balanced"],
                        help="Early-stopping metric for phase 2. "
                             "macro=natural-distribution val_loss (dominated by en/zh/ms), "
                             "tamil=Tamil val_loss only (recommended for Tamil-focused phase), "
                             "balanced=mean of per-language val_losses (each lang weighted equally).")
    parser.add_argument("--loss-sanity-check", action="store_true",
                        help="On the first training batch, print manual loss vs outputs.loss. "
                             "They should match to ~1e-4 — diagnostic for the custom loss path.")
    return parser


def parse_args(argv=None):
    """Parse args from argv (list of strings). Pass None for sys.argv (CLI use)
    or a list like ['--p1-lr', '2e-5'] for notebook use.

    Jupyter/Colab: when argv=None and we detect we're running inside a Jupyter
    kernel, sys.argv contains the kernel launcher's `-f kernel-xxx.json` args
    which argparse can't recognise — so we silently substitute an empty list
    (= all defaults). The user can still pass an explicit list to override."""
    import sys as _sys
    if argv is None:
        in_jupyter = (
            "ipykernel" in _sys.modules
            or any(a.endswith(".json") and "kernel-" in a for a in _sys.argv[1:])
        )
        if in_jupyter:
            argv = []
    return _build_parser().parse_args(argv)


# Device/dtype don't depend on args — safe to compute at import time.
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ── Tamil augmentation ────────────────────────────────────────────────────
def augment_audio_tamil(audio: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng()
    if rng.random() > 0.3:
        rate = float(rng.uniform(0.85, 1.15))
        audio = librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)
    if rng.random() > 0.5:
        n_steps = float(rng.choice([-2, -1, 1, 2]))
        audio = librosa.effects.pitch_shift(audio, sr=16000, n_steps=n_steps).astype(np.float32)
    if rng.random() > 0.4:
        noise_level = rng.uniform(0.001, 0.005)
        audio = (audio + noise_level * rng.standard_normal(len(audio))).astype(np.float32)
    if rng.random() > 0.6:
        decay  = rng.uniform(0.1, 0.3)
        ir_len = int(rng.uniform(800, 2400))
        ir = np.exp(-decay * np.arange(ir_len) / 16000).astype(np.float32)
        audio = np.convolve(audio, ir / ir.sum(), mode="full")[:len(audio)].astype(np.float32)
    peak = np.abs(audio).max()
    if peak > 0.95:
        audio = (audio * 0.95 / peak).astype(np.float32)
    return audio


# ── Dataset ───────────────────────────────────────────────────────────────
class ASRDataset(Dataset):
    def __init__(self, entries, audio_dir, max_audio_sec, augment_tamil=False, training=True):
        self.entries, self.audio_dir = entries, audio_dir
        self.max_samples = int(max_audio_sec * 16000)
        self.augment_tamil, self.training = augment_tamil, training

    def __len__(self): return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        audio, sr = sf.read(str(self.audio_dir / e["audio"]), dtype="float32", always_2d=False)
        if audio.ndim > 1: audio = audio.mean(axis=1)
        if sr != 16000:    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        if self.training and self.augment_tamil and e["language"] == "tamil":
            audio = augment_audio_tamil(audio)
        return {"audio": audio[:self.max_samples], "transcript": e["transcript"], "language": e["language"]}


# ── Collator ──────────────────────────────────────────────────────────────
def collate_fn(batch, processor, context, tamil_loss_scale=1.0):
    lang_cap = {"english": "English", "chinese": "Chinese", "malay": "Malay", "tamil": "Tamil"}
    prompts, targets, audios = [], [], [b["audio"] for b in batch]

    for b in batch:
        lang_name = lang_cap.get(b["language"], b["language"].capitalize())
        msg = [{"role": "system", "content": context},
               {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
        prompt = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        prompts.append(prompt)
        targets.append(f"{prompt}language {lang_name}<asr_text>{b['transcript']}{processor.tokenizer.eos_token}")

    inputs = processor(text=targets, audio=audios, return_tensors="pt", padding=True)
    labels  = inputs["input_ids"].clone()
    hdr_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    for i, ids in enumerate(labels.tolist()):
        idx = next((j for j in range(len(ids) - len(hdr_ids), -1, -1)
                    if ids[j:j+len(hdr_ids)] == hdr_ids), -1)
        labels[i, :idx + len(hdr_ids) if idx != -1 else len(ids)] = -100

    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"]       = labels
    inputs["loss_weights"] = torch.tensor(
        [tamil_loss_scale if b["language"] == "tamil" else 1.0 for b in batch],
        dtype=torch.float32,
    )
    inputs["languages"] = [b["language"] for b in batch]
    return inputs


# ── Train one epoch ───────────────────────────────────────────────────────
def run_train_epoch(model, loader, optimizer, scheduler, epoch, writer, args,
                    sanity_check=False):
    model.train()
    model.thinker.audio_tower.eval()
    total_loss = 0.0
    sanity_done = False

    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch} train")):
        loss_weights = batch.pop("loss_weights").to(DEVICE)
        batch.pop("languages")

        batch = {
            k: v.to(DEVICE, dtype=MODEL_DTYPE).contiguous()
               if isinstance(v, torch.Tensor) and v.is_floating_point()
               else (v.to(DEVICE) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        outputs      = model.thinker(**batch)
        shift_logits = outputs.logits[..., :-1, :].contiguous()
        shift_labels = batch["labels"][..., 1:].contiguous()

        per_token_loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.shape)

        valid_mask      = (shift_labels != -100).float()
        per_sample_loss = (per_token_loss * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
        loss = (per_sample_loss * loss_weights).mean() / args.grad_accum

        # One-time correctness check: compare our manual cross-entropy against
        # the model's built-in loss. They should match closely when all
        # loss_weights are 1.0; any large divergence means the model is
        # masking/shifting differently than we assume.
        if sanity_check and not sanity_done:
            with torch.no_grad():
                builtin = outputs.loss
                manual_unweighted = per_sample_loss.mean()
                weight_summary = f"weights min={loss_weights.min().item():.2f} max={loss_weights.max().item():.2f}"
                print(
                    f"\n[sanity] outputs.loss={builtin.item():.6f}  "
                    f"manual_unweighted={manual_unweighted.item():.6f}  "
                    f"diff={(builtin - manual_unweighted).abs().item():.2e}  ({weight_summary})"
                )
                if (builtin - manual_unweighted).abs().item() > 1e-2:
                    print("[sanity] WARNING: manual loss diverges from outputs.loss. "
                          "Investigate before trusting per-sample weighting.")
            sanity_done = True

        loss.backward()
        total_loss += loss.item() * args.grad_accum

        if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    avg = total_loss / len(loader)
    writer.add_scalar("loss/train", avg, epoch)
    return avg


# ── Val one epoch ─────────────────────────────────────────────────────────
def run_val_epoch(model, loader, epoch, writer):
    model.eval()
    total_loss = 0.0
    lang_losses: dict[str, list[float]] = {}

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Epoch {epoch} val"):
            languages = batch.pop("languages")
            batch.pop("loss_weights")

            batch = {
                k: v.to(DEVICE, dtype=MODEL_DTYPE).contiguous()
                   if isinstance(v, torch.Tensor) and v.is_floating_point()
                   else (v.to(DEVICE) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            outputs      = model.thinker(**batch)
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = batch["labels"][..., 1:].contiguous()

            per_token_loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)

            valid_mask      = (shift_labels != -100).float()
            per_sample_loss = (per_token_loss * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

            for lang, s_loss in zip(languages, per_sample_loss.tolist()):
                lang_losses.setdefault(lang, []).append(s_loss)
            total_loss += per_sample_loss.mean().item()

    avg_val = total_loss / len(loader)
    writer.add_scalar("loss/val", avg_val, epoch)
    print(f"  val_loss={avg_val:.4f}")
    per_lang = {}
    for lang, losses in lang_losses.items():
        if losses:
            lang_avg = sum(losses) / len(losses)
            per_lang[lang] = lang_avg
            writer.add_scalar(f"val_loss/{lang}", lang_avg, epoch)
            print(f"  {lang:8s}: val_loss={lang_avg:.4f}  (n={len(losses)})")
    # Balanced = each language weighted equally (vs `avg_val` which is
    # natural-distribution weighted, dominated by en/zh/ms).
    balanced = sum(per_lang.values()) / len(per_lang) if per_lang else avg_val
    writer.add_scalar("loss/val_balanced", balanced, epoch)
    return avg_val, per_lang, balanced


# ── Build DataLoader ──────────────────────────────────────────────────────
def make_loader(dataset, entries, tamil_weight, collator, args, shuffle=True):
    """Return a DataLoader, with optional Tamil oversampling."""
    loader_kwargs = {
        "batch_size":     args.batch_size,
        "collate_fn":     collator,
        "num_workers":    args.num_workers,
        "pin_memory":     True,
        "prefetch_factor": 2 if args.num_workers > 0 else None,
    }
    if tamil_weight != 1.0 and shuffle:
        tamil_idx = [i for i, e in enumerate(entries) if e["language"] == "tamil"]
        extra     = tamil_weight - 1.0
        expanded  = list(range(len(entries))) + tamil_idx * int(extra)
        if (frac := extra - int(extra)) > 0:
            expanded += list(np.random.choice(tamil_idx,
                                              size=int(round(frac * len(tamil_idx))),
                                              replace=False))
        return DataLoader(dataset, sampler=SubsetRandomSampler(expanded), **loader_kwargs)
    return DataLoader(dataset, shuffle=shuffle, **loader_kwargs)


# ── Optimizer + scheduler for a phase ────────────────────────────────────
def make_optimizer_scheduler(model, lr, n_steps, weight_decay=0.01):
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr, weight_decay=weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, n_steps // 10, n_steps)
    return optimizer, scheduler


def _select_stop_metric(avg_val, per_lang, balanced, metric_name):
    """Map the user's --p2-stop-metric choice to a scalar to minimize."""
    if metric_name == "tamil":
        return per_lang.get("tamil", avg_val)
    if metric_name == "balanced":
        return balanced
    return avg_val   # "macro" (natural distribution)


def build_context(args):
    """Heavy one-time setup: load processor + model, build datasets and loaders,
    open TensorBoard writer. Returns a dict (ctx) consumed by train_phase1
    and train_phase2. In a notebook, call this once in cell 1 and keep ctx
    in your namespace; subsequent training cells can re-run without reloading
    the model."""

    audio_dir  = Path(args.audio_dir)
    output_dir = Path(args.output_dir)
    log_dir    = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    # ── Context prompt from slang.txt ────────────────────────────────────
    context_str = ""
    slang_file = Path(args.train).parent / "slang.txt"
    if not args.no_context and slang_file.exists():
        terms = [l.strip() for l in slang_file.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        context_str = "Always transcribe these English terms exactly as listed: " + ", ".join(terms)

    # ── Processor & model ────────────────────────────────────────────────
    processor = HFAutoProcessor.from_pretrained(args.model)
    if not getattr(processor.tokenizer, "chat_template", None):
        processor.tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' and message['content'] %}"
            "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
            "{% endif %}{% endfor %}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
            "{% elif message['role'] == 'assistant' %}<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )

    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.model, dtype=MODEL_DTYPE).to(DEVICE)
    for param in model.thinker.audio_tower.parameters():
        param.requires_grad = False

    if args.resume:
        model.thinker.model = PeftModel.from_pretrained(
            model.thinker.model, args.resume, is_trainable=True)
    else:
        model.thinker.model = get_peft_model(model.thinker.model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        ))

    if not args.no_grad_ckpt:
        model.config.use_cache = model.thinker.config.use_cache = False
        if hasattr(model.thinker.model, "gradient_checkpointing_enable"):
            model.thinker.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.thinker.model.enable_input_require_grads()

    # ── Data ─────────────────────────────────────────────────────────────
    train_entries = [json.loads(l) for l in open(args.train) if l.strip()]
    val_entries   = [json.loads(l) for l in open(args.val)   if l.strip()]

    train_ds_p1 = ASRDataset(train_entries, audio_dir, args.max_audio_sec,
                             augment_tamil=False, training=True)
    train_ds_p2 = ASRDataset(train_entries, audio_dir, args.max_audio_sec,
                             augment_tamil=args.audio_augment_tamil, training=True)
    val_ds = ASRDataset(val_entries, audio_dir, args.max_audio_sec,
                        augment_tamil=False, training=False)

    collate_uniform = partial(collate_fn, processor=processor,
                              context=context_str, tamil_loss_scale=1.0)
    collate_tamil   = partial(collate_fn, processor=processor,
                              context=context_str, tamil_loss_scale=args.p2_tamil_loss_scale)

    loader_p1  = make_loader(train_ds_p1, train_entries,
                             tamil_weight=1.0, collator=collate_uniform, args=args)
    loader_p2  = make_loader(train_ds_p2, train_entries,
                             tamil_weight=args.p2_tamil_weight, collator=collate_tamil, args=args)
    val_loader = make_loader(val_ds, val_entries,
                             tamil_weight=1.0, collator=collate_uniform, args=args, shuffle=False)

    writer = SummaryWriter(log_dir=str(log_dir))

    return {
        "processor":   processor,
        "model":       model,
        "loader_p1":   loader_p1,
        "loader_p2":   loader_p2,
        "val_loader":  val_loader,
        "writer":      writer,
        "output_dir":  output_dir,
        "log_dir":     log_dir,
        "audio_dir":   audio_dir,
        "context":     context_str,
        # mutable counters that train_phase1 / train_phase2 update
        "global_epoch": 0,
    }


def train_phase1(args, ctx):
    """Phase 1: uniform 4-language training. Stop on macro val_loss.

    Notebook usage: just call this. Re-running it continues from the *current*
    model state — so calling twice in a row trains for 2× epochs. To get a
    fresh start, rebuild ctx with build_context(args)."""
    if args.skip_phase1:
        print("[skip] Phase 1 skipped (--skip-phase1).")
        return

    model      = ctx["model"]
    processor  = ctx["processor"]
    loader_p1  = ctx["loader_p1"]
    val_loader = ctx["val_loader"]
    writer     = ctx["writer"]
    output_dir = ctx["output_dir"]

    print("\n" + "="*60)
    print("PHASE 1 — Uniform training (all languages equal)")
    print(f"  lr={args.p1_lr}  weight_decay={args.weight_decay}  "
          f"epochs={args.p1_epochs}  patience={args.patience}")
    print("="*60)

    p1_steps = (len(loader_p1) // args.grad_accum) * args.p1_epochs
    optimizer, scheduler = make_optimizer_scheduler(
        model, args.p1_lr, p1_steps, weight_decay=args.weight_decay)

    best_val, no_improve = float("inf"), 0

    for ep in range(1, args.p1_epochs + 1):
        ctx["global_epoch"] += 1
        gep = ctx["global_epoch"]
        print(f"\n[P1] Epoch {ep}/{args.p1_epochs}  (global {gep})")

        avg_train = run_train_epoch(
            model, loader_p1, optimizer, scheduler, gep, writer, args,
            sanity_check=args.loss_sanity_check and ep == 1,
        )
        avg_val, per_lang, balanced = run_val_epoch(model, val_loader, gep, writer)
        print(f"  train_loss={avg_train:.4f}")
        print(f"  balanced_val={balanced:.4f}")

        if ep % args.save_every == 0:
            ckpt = output_dir / f"p1_epoch_{ep}"
            model.thinker.model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)

        if avg_val < best_val:
            best_val, no_improve = avg_val, 0
            model.thinker.model.save_pretrained(output_dir / "p1_best")
            processor.save_pretrained(output_dir / "p1_best")
            print("  ✓ new best (phase 1)")
        else:
            no_improve += 1
            print(f"  no improvement ({no_improve}/{args.patience})")
            if no_improve >= args.patience:
                print(f"  Early stopping phase 1 at epoch {ep}")
                break


def train_phase2(args, ctx):
    """Phase 2: Tamil-focused fine-tuning. Stop metric configurable.

    By default loads best phase-1 checkpoint before starting so phase 2 begins
    from the best generalised state, not whatever was last. Pass
    skip_load_p1_best=True via ctx to disable that behavior."""
    if args.skip_phase2:
        print("[skip] Phase 2 skipped (--skip-phase2).")
        return

    model      = ctx["model"]
    processor  = ctx["processor"]
    loader_p2  = ctx["loader_p2"]
    val_loader = ctx["val_loader"]
    writer     = ctx["writer"]
    output_dir = ctx["output_dir"]

    # Load the best phase-1 weights so phase 2 starts from the best
    # generalised checkpoint, not whatever happened to be last.
    p1_best_path = output_dir / "p1_best"
    if p1_best_path.exists() and not ctx.get("skip_load_p1_best", False):
        print(f"\nLoading best phase-1 checkpoint from {p1_best_path} …")
        model.thinker.model.load_adapter(str(p1_best_path), adapter_name="default")

    print("\n" + "="*60)
    print("PHASE 2 — Tamil-focused fine-tuning")
    print(f"  tamil_weight={args.p2_tamil_weight}  "
          f"loss_scale={args.p2_tamil_loss_scale}  lr={args.p2_lr}  "
          f"weight_decay={args.weight_decay}")
    print(f"  stop_metric={args.p2_stop_metric}  patience={args.patience}")
    print("="*60)

    p2_steps = (len(loader_p2) // args.grad_accum) * args.p2_epochs
    optimizer, scheduler = make_optimizer_scheduler(
        model, args.p2_lr, p2_steps, weight_decay=args.weight_decay)

    best_metric, no_improve = float("inf"), 0

    for ep in range(1, args.p2_epochs + 1):
        ctx["global_epoch"] += 1
        gep = ctx["global_epoch"]
        print(f"\n[P2] Epoch {ep}/{args.p2_epochs}  (global {gep})")

        avg_train = run_train_epoch(
            model, loader_p2, optimizer, scheduler, gep, writer, args,
            sanity_check=args.loss_sanity_check and args.skip_phase1 and ep == 1,
        )
        avg_val, per_lang, balanced = run_val_epoch(model, val_loader, gep, writer)
        print(f"  train_loss={avg_train:.4f}")
        print(f"  balanced_val={balanced:.4f}")

        if ep % args.save_every == 0:
            ckpt = output_dir / f"p2_epoch_{ep}"
            model.thinker.model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)

        metric_val = _select_stop_metric(avg_val, per_lang, balanced, args.p2_stop_metric)
        print(f"  stop_metric ({args.p2_stop_metric})={metric_val:.4f}  "
              f"best={best_metric:.4f}")

        if metric_val < best_metric:
            best_metric, no_improve = metric_val, 0
            model.thinker.model.save_pretrained(output_dir / "best")
            processor.save_pretrained(output_dir / "best")
            print(f"  ✓ new best (phase 2, by {args.p2_stop_metric})")
        else:
            no_improve += 1
            print(f"  no improvement ({no_improve}/{args.patience})")
            if no_improve >= args.patience:
                print(f"  Early stopping phase 2 at epoch {ep}")
                break


def main(argv=None):
    """CLI entry point. Pass argv=None to use sys.argv (normal CLI) or a list
    of strings to invoke programmatically."""
    args = parse_args(argv)
    ctx  = build_context(args)
    try:
        train_phase1(args, ctx)
        train_phase2(args, ctx)
    finally:
        ctx["writer"].close()
        print("\nDone. Best checkpoint → ", ctx["output_dir"] / "best")


if __name__ == "__main__":
    main()