"""
Local evaluation v3 — vLLM-based generation.

Changes from v2:
  - Generation runs through vLLM (5-10x faster than HF generate)
  - LoRA adapter loaded via vLLM LoRARequest (no merge step needed)
  - Base model switched to microsoft/Phi-4-mini-instruct (non-reasoning)
  - End-of-run transcript: prints every Q / reference / prediction / score
  - AE classifier still uses HF transformers (it's a small ModernBERT)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from string import printable

import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ===================================================================
# Config
# ===================================================================
MODEL_NAME      = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
HOME            = Path.home()
DATA_DIR        = HOME / "advanced" / "nlp"
DOCS_DIR        = DATA_DIR / "documents"
JSONL_PATH      = DATA_DIR / "nlp.jsonl"
WORK_DIR        = HOME / "til-26" / "nlp" / "pls"
# Adapter dir derives from the model slug (matches train_phi4.py).
_MODEL_SLUG     = MODEL_NAME.split("/")[-1].lower()
DEFAULT_ADAPTER = WORK_DIR / "outputs" / f"{_MODEL_SLUG}-qlora" / "final"
EVAL_MODEL_DIR  = WORK_DIR / "test" / "models" / "nlp_eval_512"
TEAM_TRACK      = os.getenv("TEAM_TRACK", "advanced")
EVAL_MODEL_ZIP  = Path(f"/home/jupyter/{TEAM_TRACK}/nlp/models/nlp_eval_512.zip")

GEN_MAX_NEW_TOKENS = 96
MAX_INPUT_TOKENS   = 2560
PROMPT_OVERHEAD_TOKENS = 460  # must match train_phi4.py — system prompt is ~265 tokens, leaves room for it + question + template + a short answer.

RETRIEVAL_ONLY_SCORE       = 0.4
MAX_CANDIDATE_TOKEN_LENGTH = 64

# MUST match train_phi4.py exactly — any drift means the LoRA sees a
# different conditioning at eval time and quality drops.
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


# ===================================================================
# Output cleaning
# ===================================================================
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
PREAMBLE_PATTERNS = [
    r"^based on the (provided )?context,?\s*",
    r"^according to the (provided )?context,?\s*",
    r"^the answer is[:\s]*",
    r"^answer[:\s]*",
]
PREAMBLE_RES = [re.compile(p, re.IGNORECASE) for p in PREAMBLE_PATTERNS]

# L5 / L4 leakage: model produces a "no, actually..." paragraph instead of
# returning UNANSWERABLE. If the start of the answer matches one of these
# disclaimers, normalise to UNANSWERABLE (empty after cleanup).
UNANSWERABLE_LEAK_RES = [
    re.compile(p, re.IGNORECASE) for p in [
        r"^not applicable\b",
        r"^there (is|are) no\b",
        r"^the (given|provided) (context|text|information) (does not|doesn'?t)\b",
        r"^this (question )?(cannot|can'?t) be answered\b",
        r"^no .* (is|are) mentioned\b",
        r"^none(;| of| was|;)",
    ]
]


TRAILING_MATH_PAREN_RE = re.compile(
    # Trailing parenthetical containing math operators, calculation words,
    # or explanation cue-words. Allow trailing punctuation after the
    # close-paren since the model often closes with a period.
    r"\s*\((?:[^()]*?"
    r"(?:=|×|x|/|-|\+|difference|total|approximately|approx|threshold|"
    r"while|i\.e\.|namely|calculated|equals?|"
    r"divided|minus|plus|subtracted|subtract|multiplied|multiply|times)"
    r"[^()]*?)\)[.,;!?]*\s*$",
    re.IGNORECASE,
)


def clean_output(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    for pat in PREAMBLE_RES:
        text = pat.sub("", text, count=1)
    text = text.strip().strip('"').strip("'").strip()
    # Strip trailing "(math breakdown)" / "(approximately N)" — these are
    # explanatory parentheticals the AE classifier penalises.
    text = TRAILING_MATH_PAREN_RE.sub("", text).strip()
    # Catch L5/L4 leakage: explain-why-unanswerable paragraphs become "".
    stripped = text.lstrip()
    for pat in UNANSWERABLE_LEAK_RES:
        if pat.match(stripped):
            return UNANSWERABLE_TOKEN
    return text


def approximate_candidate_after_truncation(text, ae_tokenizer):
    printable_text = "".join(c for c in text if c in printable)
    toks = ae_tokenizer.tokenize(
        printable_text, max_length=MAX_CANDIDATE_TOKEN_LENGTH, truncation=True
    )
    return ae_tokenizer.convert_tokens_to_string(toks)


# ===================================================================
# AE evaluator
# ===================================================================
@dataclass
class AEResult:
    index: int
    score: float
    equivalent: bool
    prob_equivalent: float


class AnswerEquivalenceEvaluator:
    def __init__(self, model_path, threshold=0.9, device=None, max_length=512):
        self.threshold  = threshold
        self.max_length = max_length
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_path = Path(model_path)
        if not model_path.exists():
            if not EVAL_MODEL_ZIP.exists():
                raise FileNotFoundError(
                    f"Eval model not found at {model_path} or {EVAL_MODEL_ZIP}"
                )
            model_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(EVAL_MODEL_ZIP, "r") as zf:
                zf.extractall(model_path.parent)
            logger.info(f"Extracted eval model to {model_path.parent}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path)
        ).to(self.device).eval()

    def _format_input(self, question, reference, candidate):
        printable_cand = "".join(c for c in candidate if c in printable)
        toks = self.tokenizer.tokenize(
            printable_cand, max_length=MAX_CANDIDATE_TOKEN_LENGTH, truncation=True
        )
        candidate = self.tokenizer.convert_tokens_to_string(toks)
        return f"Question: {question} Reference: {reference} Candidate: {candidate}"

    @torch.no_grad()
    def batch_evaluate(self, data, batch_size=64):
        empty_results, kept = [], []
        for i, (gt_docs, pred_docs, q, r, c) in enumerate(data):
            overlap = len(set(gt_docs).intersection(set(pred_docs))) >= 1
            if len(gt_docs) == 0 and len(pred_docs) == 0 and r == "" and c == "":
                empty_results.append(AEResult(i, 1.0, True, 1.0))
            elif (r == "" or c == "") and overlap:
                eq = r == c
                empty_results.append(AEResult(
                    i, 1.0 if eq else RETRIEVAL_ONLY_SCORE, eq, 1.0 if eq else 0.0
                ))
            elif overlap:
                kept.append((i, q, r, c))
            else:
                empty_results.append(AEResult(i, 0.0, False, 0.0))

        texts = [(i, self._format_input(q, r, c)) for i, q, r, c in kept]
        all_results = []
        for i in trange(0, len(texts), batch_size, desc="AE scoring"):
            idxs, btexts = zip(*texts[i : i + batch_size])
            enc = self.tokenizer(
                list(btexts), max_length=self.max_length,
                padding="longest", truncation=True, return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs  = F.softmax(logits, dim=-1)
            for j, p in enumerate(probs):
                pe = p[1].item()
                eq = pe >= self.threshold
                all_results.append(AEResult(
                    idxs[j], 1.0 if eq else RETRIEVAL_ONLY_SCORE, eq, pe
                ))
        all_results.extend(empty_results)
        all_results.sort(key=lambda r: r.index)
        return all_results


# ===================================================================
# vLLM generation
# ===================================================================
def build_context_within_budget(src_ids, docs, tokenizer, budget):
    """Mirrors train_phi4.py: per-doc fair-share, keep doc head."""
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


def build_prompt_messages(item, docs, tokenizer, max_seq_len):
    q   = item["question"]
    src = item.get("source_docs") or []
    if not src:
        user = f"Question: {q}"
    else:
        budget = max_seq_len - PROMPT_OVERHEAD_TOKENS
        context = build_context_within_budget(src, docs, tokenizer, budget)
        user = f"Context:\n{context}\n\nQuestion: {q}" if context else f"Question: {q}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user},
    ]


def generate_with_vllm(items, docs, adapter_path, max_model_len, gpu_mem_util):
    logger.info(f"Loading vLLM with {MODEL_NAME} (max_model_len={max_model_len})")
    llm = LLM(
        model=MODEL_NAME,
        dtype="float16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_lora=adapter_path is not None,
        max_lora_rank=16,
        trust_remote_code=True,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()

    # Detect Qwen3-style enable_thinking support; disable thinking if present.
    try:
        tok.apply_chat_template([{"role": "user", "content": "x"}],
                                tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
        _tmpl_kw = {"tokenize": False, "add_generation_prompt": True,
                    "enable_thinking": False}
    except TypeError:
        _tmpl_kw = {"tokenize": False, "add_generation_prompt": True}

    prompts = [
        tok.apply_chat_template(
            build_prompt_messages(it, docs, tok, MAX_INPUT_TOKENS), **_tmpl_kw
        )
        for it in items
    ]
    # Defensive: hard-truncate any prompt that still exceeds budget after
    # chat-template overhead, so vLLM never rejects an input.
    safe = []
    hard_cap = MAX_INPUT_TOKENS
    n_clipped = 0
    for p in prompts:
        ids = tok(p, add_special_tokens=False)["input_ids"]
        if len(ids) > hard_cap:
            ids = ids[:hard_cap]
            p = tok.decode(ids, skip_special_tokens=False)
            n_clipped += 1
        safe.append(p)
    if n_clipped:
        logger.warning(f"Hard-clipped {n_clipped} prompts to {hard_cap} tokens")
    prompts = safe

    sp = SamplingParams(
        temperature=0.0,
        max_tokens=GEN_MAX_NEW_TOKENS,
        repetition_penalty=1.1,
    )

    lora_req = None
    if adapter_path is not None:
        lora_req = LoRARequest("qlora", 1, str(adapter_path))
        logger.info(f"Using LoRA adapter at {adapter_path}")

    outputs = llm.generate(prompts, sp, lora_request=lora_req)
    # vLLM returns in input order but be defensive
    raw_outputs = [o.outputs[0].text for o in outputs]
    cleaned = []
    for txt in raw_outputs:
        c = clean_output(txt)
        if c.strip().upper() == UNANSWERABLE_TOKEN:
            c = ""
        cleaned.append(c)

    # Release vLLM GPU memory before loading AE classifier
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return raw_outputs, cleaned


# ===================================================================
# Main
# ===================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=str(DEFAULT_ADAPTER))
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=MAX_INPUT_TOKENS + GEN_MAX_NEW_TOKENS)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--show-transcript", type=int, default=-1,
                    help="Print this many examples in the transcript. -1 = all, 0 = none.")
    ap.add_argument("--out", type=str, default=str(WORK_DIR / "local_eval_results.json"))
    ap.add_argument("--use-cached-gens", action="store_true",
                    help="Skip generation and reuse <out>.generations.json from a prior run.")
    args = ap.parse_args()

    adapter_path = None if args.no_adapter else Path(args.adapter)
    if adapter_path is not None and not adapter_path.exists():
        logger.warning(f"Adapter not found at {adapter_path}; running base model only")
        adapter_path = None

    docs  = {fp.stem: fp.read_text(encoding="utf-8").strip()
             for fp in DOCS_DIR.glob("DOC-*.txt")}
    items = [json.loads(l) for l in open(JSONL_PATH) if l.strip()]
    if args.limit:
        items = items[: args.limit]
    logger.info(f"Loaded {len(docs)} docs, {len(items)} QAs")

    gen_cache = Path(args.out).with_suffix(".generations.json")
    if args.use_cached_gens and gen_cache.exists():
        logger.info(f"Loading cached generations from {gen_cache}")
        cached = json.loads(gen_cache.read_text())
        raw_outs = cached["raw"]
        # Always re-run cleaner on raw outputs — lets regex updates take
        # effect without paying for re-generation.
        answers = []
        for txt in raw_outs:
            c = clean_output(txt)
            if c.strip().upper() == UNANSWERABLE_TOKEN:
                c = ""
            answers.append(c)
        logger.info("Re-cleaned %d cached generations with current regex", len(answers))
    else:
        raw_outs, answers = generate_with_vllm(
            items, docs, adapter_path,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
        )
        gen_cache.write_text(json.dumps({"raw": raw_outs, "cleaned": answers}))
        logger.info(f"Cached generations -> {gen_cache}")

    evaluator = AnswerEquivalenceEvaluator(
        model_path=EVAL_MODEL_DIR, threshold=0.9, max_length=512,
    )

    # Truncation diagnostic
    print("\n" + "=" * 60)
    print("TRUNCATION DIAGNOSTIC (what the AE classifier sees)")
    print("=" * 60)
    n_truncated, n_empty = 0, 0
    for ans in answers:
        if not ans:
            n_empty += 1
            continue
        seen = approximate_candidate_after_truncation(ans, evaluator.tokenizer)
        if len(seen.strip()) < len(ans.strip()) - 2:
            n_truncated += 1
    print(f"  Total predictions:         {len(answers)}")
    print(f"  Empty (UNANSWERABLE):      {n_empty}")
    print(f"  Truncated by 64-token cap: {n_truncated}  "
          f"({100*n_truncated/max(len(answers)-n_empty,1):.1f}% of non-empty)")

    # Score (perfect-retrieval assumption)
    data = []
    for item, pred_ans in zip(items, answers):
        gt_docs   = item.get("source_docs") or []
        pred_docs = gt_docs[:]
        ref_ans   = item["answer"] if item.get("answerable", True) else ""
        data.append((gt_docs, pred_docs, item["question"], ref_ans or "", pred_ans))

    results = evaluator.batch_evaluate(data)

    by_diff = defaultdict(list)
    for item, res in zip(items, results):
        by_diff[item["difficulty"]].append(res.score)

    print("\n" + "=" * 60)
    print("RESULTS  (assuming perfect retrieval)")
    print("=" * 60)
    overall = sum(r.score for r in results) / len(results)
    print(f"Overall accuracy: {overall:.4f}  ({len(results)} questions)\n")
    print("Per-difficulty:")
    for diff in sorted(by_diff):
        scores = by_diff[diff]
        print(f"  {diff}: {sum(scores)/len(scores):.4f}  ({len(scores)} questions)")

    # Transcript
    n_show = len(items) if args.show_transcript < 0 else args.show_transcript
    if n_show > 0:
        print("\n" + "=" * 60)
        print(f"TRANSCRIPT  (first {min(n_show, len(items))} of {len(items)})")
        print("=" * 60)
        for it, raw, ans, res in list(zip(items, raw_outs, answers, results))[:n_show]:
            ref = it["answer"] if it.get("answerable", True) else ""
            mark = "[OK]" if res.equivalent else ("[RET]" if res.score == RETRIEVAL_ONLY_SCORE else "[X]")
            print(f"\n--- {it['key']}  diff={it['difficulty']}  score={res.score:.2f} "
                  f"p_eq={res.prob_equivalent:.3f}  {mark}")
            print(f"Q:    {it['question']}")
            print(f"REF:  {ref!r}")
            print(f"PRED: {ans!r}")
            if raw.strip() != ans.strip():
                print(f"RAW:  {raw!r}")

    out_data = {
        "overall": overall,
        "per_difficulty": {d: sum(s)/len(s) for d, s in by_diff.items()},
        "truncation": {
            "predictions":              len(answers),
            "empty":                    n_empty,
            "truncated_by_64_token_cap": n_truncated,
        },
        "examples": [
            {
                "key":             it["key"],
                "difficulty":      it["difficulty"],
                "question":        it["question"],
                "reference":       it["answer"] if it.get("answerable", True) else "",
                "predicted":       ans,
                "raw_generation":  raw,
                "score":           res.score,
                "prob_equivalent": res.prob_equivalent,
            }
            for it, raw, ans, res in zip(items, raw_outs, answers, results)
        ],
    }
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nDetailed results -> {args.out}")


if __name__ == "__main__":
    main()
