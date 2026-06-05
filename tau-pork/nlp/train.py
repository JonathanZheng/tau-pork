"""
QLoRA fine-tuning for the Clairos QA task.

Default model is now Qwen/Qwen2.5-1.5B-Instruct (selected via A/B testing:
~2x faster than Phi-4-mini at comparable accuracy; fine-tuning recovers the
L4/L5 gap that the zero-shot base showed).

Override the model with the MODEL env var, e.g.:
    MODEL=Qwen/Qwen2.5-3B-Instruct python train_phi4.py
    MODEL=microsoft/Phi-4-mini-instruct python train_phi4.py

Output goes to a model-specific dir so adapters don't clobber each other.

Features:
  - Smart per-doc context truncation within MAX_SEQ_LEN
  - Stratified train/val split by difficulty (L4/L5 appear in val)
  - Difficulty + compound-question oversampling
  - System prompt MUST match eval_vllm.py / run_ab.py exactly

Expected runtime on T4: ~2 hours for the 1.5B model.

Usage:
    cd ~/til-26/nlp/pls
    python train.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ===================================================================
# Config
# ===================================================================
MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

HOME       = Path.home()
DATA_DIR   = HOME / "advanced" / "nlp"
DOCS_DIR   = DATA_DIR / "documents"
JSONL_PATH = DATA_DIR / "nlp.jsonl"

WORK_DIR   = HOME / "til-26" / "nlp" / "pls"
# Model-specific output dir so adapters for different bases don't clobber.
_MODEL_SLUG = MODEL_NAME.split("/")[-1].lower()
OUTPUT_DIR = WORK_DIR / "outputs" / f"{_MODEL_SLUG}-qlora"

SEED          = 42
MAX_SEQ_LEN   = 2560
VAL_FRAC      = 0.08         # ~80 examples; with stratification ~6 of each class minimum
PROMPT_OVERHEAD_TOKENS = 460 # reserves room for the (longer) FORMAT-RULES system prompt + question + chat template + answer tokens. New system prompt is ~265 tokens by itself.

# Oversampling — repeats hard difficulties to fight imbalance.
# Rationale from step-352 eval:
#   - L4/L5 saturated at 1.00 / 0.98 -> reduce weights to stop pulling
#     the model toward UNANSWERABLE for borderline answerable items.
#   - L3 regressed to 0.72 (multi-part answers truncated) -> increase weight.
# Set to {} to disable.
OVERSAMPLE_WEIGHTS = {"L1": 1, "L2": 1, "L3": 5, "L4": 3, "L5": 4}

# Question-pattern oversampling — adds extra copies of items whose question
# matches a compound pattern. From data analysis, "between X and Y" Qs pass
# at 19%, "by how many" at 45%, vs ~85% on 1-3 word references. The model
# treats compound questions as single-fact ones; more exposure helps.
COMPOUND_QUESTION_PATTERNS = [
    re.compile(r"\bbetween\b.*\band\b", re.I),
    re.compile(r"\bby how (many|much)\b", re.I),
    re.compile(r"\b(ratio|percentage|percent|difference|gap)\b", re.I),
    re.compile(r"\b(and how|, how)\b", re.I),
    re.compile(r"\bhow (many|much).*\band\b.*\b(what|how|when|which)\b", re.I),
]
COMPOUND_EXTRA_COPIES = 2  # added on top of difficulty oversampling

def is_compound_question(q: str) -> bool:
    return any(p.search(q or "") for p in COMPOUND_QUESTION_PATTERNS)

# LoRA
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]

# Training
# 3 epochs landed near the sweet spot for Phi-4; keep it. Still eval every
# checkpoint and pick the best by AE score (eval_loss is an unreliable proxy).
NUM_EPOCHS    = 3
LR            = 2e-4
# Qwen2.5-1.5B is ~2.5x smaller than Phi-4 -> room for a bigger micro-batch.
# Effective batch kept at 16 (BS*ACCUM). Larger BS = better GPU use = faster.
PER_DEVICE_BS = int(os.environ.get("PER_DEVICE_BS", "2"))
GRAD_ACCUM    = int(os.environ.get("GRAD_ACCUM", "8"))
WARMUP_RATIO  = 0.05
WEIGHT_DECAY  = 0.01

# ===================================================================
# SYSTEM_PROMPT — MUST match eval_vllm.py exactly. The model is graded by
# an answer-equivalence (AE) classifier with a strict 0.9 threshold over
# the first 64 tokens of the candidate. Verbose-but-correct answers are
# penalised. Multi-part questions must be answered completely.
# ===================================================================
SYSTEM_PROMPT = (
    "You answer questions about the fictional Clairos corpus using ONLY the provided context.\n"
    "FORMAT RULES — your answer is scored against a short reference answer by an "
    "automated equivalence classifier that truncates your response to 64 tokens. "
    "Follow these rules exactly:\n"
    "1. Output ONLY the answer. No preamble, no explanation, no restating the question, no quotes, "
    "no trailing parenthetical breakdowns or math.\n"
    "2. Be minimal but COMPLETE: give the answer in the most direct form possible, but ALWAYS "
    "include the noun/unit being counted or measured. 'How many vessels?' -> '74 vessels' "
    "(not '74'). 'How far?' -> '47 km' (not '47'). Drop only true filler — no preamble, "
    "no explanation, no context the question did not ask for.\n"
    "3. COMPOUND QUESTIONS: if the question contains 'between X and Y', 'by how many', "
    "'ratio', 'percentage', 'difference', 'gap', or asks for two or more facts joined by 'and', "
    "your answer MUST include EVERY part separated by commas or semicolons. "
    "Giving only one side counts as wrong.\n"
    "4. NOTATION: copy the context's exact form. Years end in 'PCE' if the context does. "
    "Currency is 'Phi Credits' (not '$' or 'USD'). Units use the form in the context "
    "('km' if context says 'km', 'kilometers' if it says 'kilometers'). "
    "Use digits if the context uses digits ('5,000' not 'five thousand').\n"
    "5. If the answer is not in the context, OR the question's premise contradicts the context, "
    "OR no context is provided, output exactly one word: UNANSWERABLE\n"
    "   Do NOT explain why. Do NOT say 'Not applicable' or 'There is no...'. Just: UNANSWERABLE"
)
UNANSWERABLE_TOKEN = "UNANSWERABLE"

set_seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===================================================================
# Data
# ===================================================================
def load_documents() -> dict[str, str]:
    return {fp.stem: fp.read_text(encoding="utf-8").strip()
            for fp in sorted(DOCS_DIR.glob("DOC-*.txt"))}


def load_qa_items() -> list[dict]:
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_context_within_budget(src_ids, docs, tokenizer, budget):
    """
    Build a context string from source docs, fitting within `budget` tokens.
    Each doc gets an equal share. If a doc is longer than its share, truncate
    from the right (keep the start, which usually has the key info / title).
    """
    available = [(d, docs[d]) for d in src_ids if d in docs]
    if not available:
        return None
    if budget <= 0:
        return ""

    per_doc_budget = budget // len(available)

    chunks = []
    for doc_id, text in available:
        toks = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(toks) > per_doc_budget:
            toks_kept = toks[:per_doc_budget]
            text_kept = tokenizer.decode(toks_kept, skip_special_tokens=True)
            chunks.append(f"[{doc_id}] (truncated)\n{text_kept}")
        else:
            chunks.append(f"[{doc_id}]\n{text}")
    return "\n\n".join(chunks)


def build_messages(item, docs, tokenizer):
    q = item["question"]
    answer = item["answer"] if item.get("answerable", True) else UNANSWERABLE_TOKEN
    src_ids = item.get("source_docs") or []

    if not src_ids:
        # L4 case
        user_msg = f"Question: {q}"
    else:
        context_budget = MAX_SEQ_LEN - PROMPT_OVERHEAD_TOKENS
        context = build_context_within_budget(src_ids, docs, tokenizer, context_budget)
        if context is None:
            user_msg = f"Question: {q}"
        else:
            user_msg = f"Context:\n{context}\n\nQuestion: {q}"

    return [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": user_msg},
        {"role": "assistant", "content": answer},
    ]


def tokenize_with_label_mask(messages, tokenizer):
    """Tokenize chat and mask prompt tokens with -100 (loss only on assistant)."""
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_ids   = tokenizer(full_text,   add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Safety fallback for the rare case context budgeting still overshoots
    if len(full_ids) > MAX_SEQ_LEN:
        drop = len(full_ids) - MAX_SEQ_LEN
        if drop < len(prompt_ids):
            prompt_ids = prompt_ids[drop:]
            full_ids   = full_ids[drop:]
        else:
            full_ids   = full_ids[:MAX_SEQ_LEN]
            prompt_ids = prompt_ids[: min(len(prompt_ids), MAX_SEQ_LEN)]

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {
        "input_ids":      full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels":         labels,
        "length":         len(full_ids),
    }


def build_dataset(tokenizer):
    docs  = load_documents()
    items = load_qa_items()
    print(f"  Loaded {len(docs)} docs and {len(items)} QA pairs")

    # Difficulty histogram (before oversampling)
    from collections import Counter
    diff_counts = Counter(it["difficulty"] for it in items)
    print(f"  Difficulty distribution: {dict(sorted(diff_counts.items()))}")

    # Optional oversampling of hard classes
    if OVERSAMPLE_WEIGHTS:
        items = [it for it in items
                 for _ in range(OVERSAMPLE_WEIGHTS.get(it["difficulty"], 1))]
        print(f"  After difficulty oversampling: {len(items)} examples")
        print(f"  Distribution: {dict(sorted(Counter(it['difficulty'] for it in items).items()))}")

    # Compound-question oversampling — applies AFTER difficulty oversample
    # so we hit the actual failure-mode bucket harder.
    if COMPOUND_EXTRA_COPIES > 0:
        compound_items = [it for it in items if is_compound_question(it["question"])]
        items = items + compound_items * COMPOUND_EXTRA_COPIES
        print(f"  After compound oversampling: {len(items)} (+{len(compound_items)*COMPOUND_EXTRA_COPIES})")
        print(f"  Distribution: {dict(sorted(Counter(it['difficulty'] for it in items).items()))}")

    rows, skipped = [], 0
    for item in items:
        try:
            msgs = build_messages(item, docs, tokenizer)
            row  = tokenize_with_label_mask(msgs, tokenizer)
            row["difficulty"] = item["difficulty"]
            rows.append(row)
        except Exception as e:
            skipped += 1
    if skipped:
        print(f"  Skipped {skipped} malformed examples")

    ds = Dataset.from_list(rows)
    ds = ds.class_encode_column("difficulty")
    split = ds.train_test_split(
        test_size=VAL_FRAC, seed=SEED, stratify_by_column="difficulty"
    )
    return split["train"], split["test"]


# ===================================================================
# Model
# ===================================================================
def load_model_and_tokenizer():
    print(f"Loading {MODEL_NAME} in 4-bit NF4 ...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    # trust_remote_code=False: the hub-hosted modeling_phi3.py imports
    # `LossKwargs` from transformers.utils, which was removed in 4.50+.
    # Phi-4-mini-instruct has native Phi3 support in transformers >= 4.45,
    # so we use the built-in implementation instead.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side    = "right"
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=False,
        attn_implementation="sdpa",
        dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


# ===================================================================
# Train
# ===================================================================
def main():
    model, tokenizer = load_model_and_tokenizer()

    print("Building dataset ...")
    train_ds, val_ds = build_dataset(tokenizer)
    print(f"  Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding="longest",
        pad_to_multiple_of=8, label_pad_token_id=-100,
    )

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BS,
        per_device_eval_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=1.0,
        fp16=True, bf16=False,
        eval_strategy="steps", eval_steps=25,
        save_strategy="steps", save_steps=25, save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=10,
        report_to="none",
        dataloader_num_workers=2, dataloader_pin_memory=True,
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, data_collator=collator,
    )

    print("Starting training ...")
    trainer.train()

    final_dir = OUTPUT_DIR / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved LoRA adapter + tokenizer to: {final_dir}")


if __name__ == "__main__":
    main()