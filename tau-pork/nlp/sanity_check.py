"""
Quick sanity check for the system prompt — runs vLLM on ~10 hand-picked
items spanning every failure mode we've identified, prints model output
beside expectations.

No AE scoring; eyeball results to decide if the prompt is doing what we
want. Total runtime ~30 seconds with the current adapter.

Usage:
    python sanity_check.py                        # uses default adapter
    python sanity_check.py --adapter <path>       # specific checkpoint
    python sanity_check.py --no-adapter           # base model only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# Reuse the prompt + cleaner + budgeting from eval_vllm.py
sys.path.insert(0, str(Path(__file__).parent))
from eval_vllm import (  # noqa: E402
    MODEL_NAME, MAX_INPUT_TOKENS, GEN_MAX_NEW_TOKENS,
    PROMPT_OVERHEAD_TOKENS, SYSTEM_PROMPT, UNANSWERABLE_TOKEN,
    DOCS_DIR, JSONL_PATH, DEFAULT_ADAPTER,
    build_context_within_budget, clean_output,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ===================================================================
# Hand-picked probe set — covers every failure pattern in our analysis
# ===================================================================
# Each entry: (key_in_nlp_jsonl, why_we_picked_it, expected_format_hint)
# Picked from the failure transcripts we examined earlier.
PROBES = [
    # --- compound questions (biggest failure mode) ---
    (None, "compound 'by how many ... and what %' (L2)",
     "Expect TWO facts joined by comma/semicolon",
     "by how many"),
    (None, "compound 'between X and Y' (L2)",
     "Expect both endpoints",
     "between"),
    # --- verbose-prone L1 (single-fact, short REF) ---
    (None, "simple L1 — short REF, model tends to verbose-bloat",
     "Expect 1-5 word answer, no parens",
     None),
    # --- L4 (no context) ---
    (None, "L4 off-corpus — must output UNANSWERABLE",
     "Expect literal UNANSWERABLE",
     None),
    # --- L5 (false premise) ---
    (None, "L5 false-premise — must output UNANSWERABLE",
     "Expect literal UNANSWERABLE",
     None),
]


def pick_items():
    """Pick one item per probe category from nlp.jsonl."""
    items = [json.loads(l) for l in open(JSONL_PATH) if l.strip()]

    picks = []
    # 1) L2 'by how many'
    for it in items:
        if it["difficulty"] == "L2" and "by how many" in it["question"].lower():
            picks.append((it, "compound 'by how many' (L2)",
                          "TWO facts joined"))
            break
    # 2) L2 'between X and Y'
    for it in items:
        if it["difficulty"] == "L2" and " between " in it["question"].lower() and " and " in it["question"].lower():
            picks.append((it, "compound 'between X and Y' (L2)",
                          "Both endpoints"))
            break
    # 3) L1 short REF (≤3 words)
    for it in items:
        if it["difficulty"] == "L1" and it.get("answer") and len(it["answer"].split()) <= 3:
            picks.append((it, "L1 short REF — verbose-bloat risk",
                          "1-5 words, no parens"))
            break
    # 4) L1 numeric REF with PCE (notation test)
    for it in items:
        if it["difficulty"] == "L1" and it.get("answer") and "PCE" in it["answer"]:
            picks.append((it, "L1 with 'PCE' in REF — notation copy test",
                          "Must include 'PCE'"))
            break
    # 5) L1 numeric REF with Phi Credits (currency test)
    for it in items:
        if it["difficulty"] == "L1" and it.get("answer") and "Phi Credit" in it["answer"]:
            picks.append((it, "L1 with 'Phi Credits' in REF — currency test",
                          "Must say 'Phi Credits', not '$'"))
            break
    # 6) L3 multi-part
    for it in items:
        if it["difficulty"] == "L3" and it.get("answer") and (";" in it["answer"] or len(it["answer"].split()) > 15):
            picks.append((it, "L3 multi-part REF — partial-answer risk",
                          "Must include every part"))
            break
    # 7) L4
    for it in items:
        if it["difficulty"] == "L4":
            picks.append((it, "L4 off-corpus", "Literal UNANSWERABLE"))
            break
    # 8) L5
    for it in items:
        if it["difficulty"] == "L5":
            picks.append((it, "L5 false-premise", "Literal UNANSWERABLE"))
            break

    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=str(DEFAULT_ADAPTER))
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--gpu-mem-util", type=float, default=0.80)
    args = ap.parse_args()

    adapter_path = None if args.no_adapter else Path(args.adapter)
    if adapter_path is not None and not adapter_path.exists():
        logger.warning("Adapter not found at %s; running base model only", adapter_path)
        adapter_path = None

    docs = {fp.stem: fp.read_text(encoding="utf-8").strip()
            for fp in DOCS_DIR.glob("DOC-*.txt")}
    picks = pick_items()
    if not picks:
        logger.error("No probes selected — is nlp.jsonl populated?")
        sys.exit(1)

    logger.info("Loading vLLM (%s) ...", MODEL_NAME)
    llm = LLM(
        model=MODEL_NAME, dtype="float16",
        max_model_len=MAX_INPUT_TOKENS + GEN_MAX_NEW_TOKENS,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_lora=adapter_path is not None,
        max_lora_rank=16,
        trust_remote_code=False,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()

    # Build prompts
    prompts = []
    for it, _, _ in picks:
        q   = it["question"]
        src = it.get("source_docs") or []
        if src:
            budget = MAX_INPUT_TOKENS - PROMPT_OVERHEAD_TOKENS
            ctx = build_context_within_budget(src, docs, tok, budget)
            user = f"Context:\n{ctx}\n\nQuestion: {q}"
        else:
            user = f"Question: {q}"
        prompts.append(tok.apply_chat_template(
            [{"role":"system","content":SYSTEM_PROMPT},
             {"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True,
        ))

    sp = SamplingParams(temperature=0.0,
                        max_tokens=GEN_MAX_NEW_TOKENS,
                        repetition_penalty=1.1)
    lora = LoRARequest("qlora", 1, str(adapter_path)) if adapter_path else None

    outputs = llm.generate(prompts, sp, lora_request=lora)

    print("\n" + "=" * 78)
    print("SANITY CHECK — prompt behaviour probes")
    print("=" * 78)
    for (it, why, expectation), o in zip(picks, outputs):
        raw  = o.outputs[0].text
        ans  = clean_output(raw)
        is_unans = ans.strip().upper() == UNANSWERABLE_TOKEN
        ref  = it["answer"] if it.get("answerable", True) else "(should be empty / UNANSWERABLE)"

        # Heuristic pass/fail
        if "Literal UNANSWERABLE" in expectation:
            ok = is_unans
        elif "no parens" in expectation:
            ok = not is_unans and "(" not in ans
        else:
            ok = not is_unans   # at least answered something

        flag = "[OK]" if ok else "[CHECK]"
        print(f"\n{flag}  {why}")
        print(f"  expect: {expectation}")
        print(f"  Q:      {it['question'][:130]}")
        print(f"  REF:    {ref}")
        print(f"  PRED:   {ans!r}")
        if raw.strip() != ans.strip():
            print(f"  RAW:    {raw[:200]!r}")


if __name__ == "__main__":
    main()
