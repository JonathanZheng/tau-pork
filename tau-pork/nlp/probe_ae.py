"""
Probe the AE (answer-equivalence) classifier to discover its tolerance
boundary.

Given a (question, reference) pair, we synthesise candidate variations
of the reference and score each one through the AE classifier. The output
tells you:

    - which surface transformations the classifier considers equivalent
      (>= 0.9 prob),
    - which it rejects, and
    - by how much (the p_eq value).

Use these findings to guide prompt engineering / output post-processing.

Usage:
    python probe_ae.py                         # uses ~/advanced/nlp/nlp.jsonl
    python probe_ae.py --sample 50             # only 50 random items
    python probe_ae.py --difficulty L1         # only L1 questions
    python probe_ae.py --out probe_results.json
    python probe_ae.py --jsonl path/to/nlp.jsonl
    python probe_ae.py --fallback-results local_eval_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from string import printable

import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

HOME           = Path.home()
DATA_DIR       = HOME / "advanced" / "nlp"
JSONL_PATH     = DATA_DIR / "nlp.jsonl"
WORK_DIR       = HOME / "til-26" / "nlp" / "pls"
EVAL_MODEL_DIR = WORK_DIR / "test" / "models" / "nlp_eval_512"
TEAM_TRACK     = os.getenv("TEAM_TRACK", "advanced")
EVAL_MODEL_ZIP = Path(f"/home/jupyter/{TEAM_TRACK}/nlp/models/nlp_eval_512.zip")

MAX_CANDIDATE_TOKEN_LENGTH = 64
THRESHOLD                  = 0.9


# ===================================================================
# Variation generators
# Each takes the reference string and returns (variation_name, new_string)
# or None if the transform doesn't apply.
# ===================================================================

# Map full unit -> abbrev and vice versa
UNIT_FULL_TO_SHORT = {
    "kilometers": "km", "kilometer": "km",
    "kilometres": "km", "kilometre":  "km",
    "kilograms":  "kg", "kilogram":  "kg",
    "grams":      "g",  "gram":      "g",
    "meters":     "m",  "meter":     "m",
    "metres":     "m",  "metre":     "m",
    "seconds":    "s",  "second":    "s",
    "minutes":    "min","minute":    "min",
    "hours":      "h",  "hour":      "h",
    "percent":    "%",
    "years":      "yr", "year":      "yr",
}
UNIT_SHORT_TO_FULL = {
    "km":  "kilometers",
    "kg":  "kilograms",
    "m":   "meters",
    "min": "minutes",
    "hr":  "hours",
    "yr":  "years",
    "%":   "percent",
}

NUM_WORDS = {
    "one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,
    "eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,"twenty":20,
    "thirty":30,"forty":40,"fifty":50,
}
DIGIT_TO_WORD = {v: k for k, v in NUM_WORDS.items()}


def v_identity(ref):
    return [("identity", ref)]


def v_unit_short(ref):
    """kilometers -> km (only if a long unit appears)."""
    out = ref
    changed = False
    for long, short in UNIT_FULL_TO_SHORT.items():
        pat = re.compile(rf"\b{long}\b", re.I)
        if pat.search(out):
            out = pat.sub(short, out)
            changed = True
    return [("unit_short", out)] if changed else []


def v_unit_long(ref):
    """km -> kilometers (only if a short unit appears)."""
    out = ref
    changed = False
    # Order matters: km before m (avoid replacing 'k' part of 'km' to 'kilometers')
    for short in sorted(UNIT_SHORT_TO_FULL, key=len, reverse=True):
        long = UNIT_SHORT_TO_FULL[short]
        # word-boundary on both sides, allow numeric prefix attached
        pat = re.compile(rf"(?<![A-Za-z]){re.escape(short)}\b", re.I)
        if pat.search(out):
            out = pat.sub(long, out)
            changed = True
    return [("unit_long", out)] if changed else []


def v_drop_approx(ref):
    pat = re.compile(r"\b(approximately|approx|roughly|about|around|nearly|circa)\s*", re.I)
    out = pat.sub("", ref).strip()
    return [("drop_approx", out)] if out != ref else []


def v_add_approx(ref):
    if re.search(r"\b(approximately|approx|roughly|about|around|nearly|circa)\b", ref, re.I):
        return []
    return [("add_approx", "Approximately " + ref)]


def v_digits_to_words(ref):
    """Replace single-digit numbers 1-12 with words."""
    out = ref
    changed = False
    def sub_num(m):
        nonlocal changed
        n = int(m.group(0))
        if n in DIGIT_TO_WORD:
            changed = True
            return DIGIT_TO_WORD[n]
        return m.group(0)
    out = re.sub(r"\b\d+\b", sub_num, out)
    return [("digits_to_words", out)] if changed else []


def v_words_to_digits(ref):
    out = ref
    changed = False
    for word, num in NUM_WORDS.items():
        pat = re.compile(rf"\b{word}\b", re.I)
        if pat.search(out):
            out = pat.sub(str(num), out)
            changed = True
    return [("words_to_digits", out)] if changed else []


def v_strip_commas(ref):
    out = re.sub(r"(\d),(\d)", r"\1\2", ref)
    return [("strip_commas", out)] if out != ref else []


def v_add_commas(ref):
    def sub_num(m):
        n = m.group(0)
        if len(n) >= 4:
            return f"{int(n):,}"
        return n
    out = re.sub(r"\b\d{4,}\b", sub_num, ref)
    return [("add_commas", out)] if out != ref else []


def v_currency_dollar(ref):
    """Phi Credits -> $."""
    pat = re.compile(r"\bPhi\s*Credits?\b", re.I)
    if not pat.search(ref):
        return []
    # Try to find "<num> Phi Credits" and convert to "$<num>"
    out = re.sub(r"(\d[\d,]*)\s*Phi\s*Credits?", r"$\1", ref, flags=re.I)
    out = pat.sub("$", out)  # any leftover
    return [("currency_dollar", out)] if out != ref else []


def v_currency_creds(ref):
    """$X -> X credits (or X Phi Credits)."""
    out = re.sub(r"\$(\d[\d,\.]*)", r"\1 Phi Credits", ref)
    return [("currency_creds", out)] if out != ref else []


def v_strip_pce(ref):
    out = re.sub(r"\s*\bPCE\b", "", ref).strip()
    return [("strip_pce", out)] if out != ref else []


def v_lowercase(ref):
    out = ref.lower()
    return [("lowercase", out)] if out != ref else []


def v_uppercase(ref):
    if not ref:
        return []
    out = ref.upper()
    return [("uppercase", out)] if out != ref else []


def v_add_trailing_period(ref):
    if ref.endswith("."):
        return []
    return [("add_period", ref + ".")]


def v_strip_trailing_punct(ref):
    out = re.sub(r"[.;,!?]+\s*$", "", ref)
    return [("strip_trail_punct", out)] if out != ref else []


def v_strip_parentheticals(ref):
    out = re.sub(r"\s*\([^)]*\)\s*", " ", ref).strip()
    return [("strip_parens", out)] if out != ref else []


def v_quoted(ref):
    return [("quoted", f'"{ref}"')]


def v_add_prefix_the_answer(ref):
    return [("prefix_the_answer", f"The answer is {ref}")]


def v_add_prefix_based(ref):
    return [("prefix_based", f"Based on the context, {ref}")]


def v_extra_paren_math(ref):
    if not re.search(r"\d", ref):
        return []
    return [("extra_paren_math", ref + " (calculated as derived from the context)")]


def v_append_clause(ref):
    return [("append_clause", ref + " — this is consistent with what the context reports.")]


def v_prepend_yes(ref):
    return [("prepend_yes", "Yes — " + ref)]


def v_truncate_half(ref):
    """Drop everything after a comma/semicolon — tests subset_answer style."""
    m = re.search(r"[,;]", ref)
    if not m:
        return []
    out = ref[:m.start()].strip()
    if not out:
        return []
    return [("truncate_at_comma", out)]


def v_swap_synonym_dash(ref):
    """Replace en-dash with hyphen."""
    out = ref.replace("–", "-").replace("—", "-")
    return [("dash_to_hyphen", out)] if out != ref else []


VARIATIONS = [
    v_identity,
    v_unit_short, v_unit_long,
    v_drop_approx, v_add_approx,
    v_digits_to_words, v_words_to_digits,
    v_strip_commas, v_add_commas,
    v_currency_dollar, v_currency_creds,
    v_strip_pce,
    v_lowercase, v_uppercase,
    v_add_trailing_period, v_strip_trailing_punct,
    v_strip_parentheticals,
    v_quoted,
    v_add_prefix_the_answer, v_add_prefix_based,
    v_extra_paren_math, v_append_clause, v_prepend_yes,
    v_truncate_half,
    v_swap_synonym_dash,
]


# ===================================================================
# AE evaluator (mirrors local_eval / eval_vllm)
# ===================================================================
@dataclass
class AEResult:
    score: float
    prob_equivalent: float
    equivalent: bool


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
    def batch_score(self, triples, batch_size=64):
        texts = [self._format_input(q, r, c) for q, r, c in triples]
        out = []
        for i in trange(0, len(texts), batch_size, desc="AE"):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch, max_length=self.max_length, padding="longest",
                truncation=True, return_tensors="pt",
            ).to(self.device)
            probs = F.softmax(self.model(**enc).logits, dim=-1)
            for p in probs:
                pe = p[1].item()
                out.append(AEResult(1.0 if pe>=self.threshold else 0.4,
                                    pe, pe>=self.threshold))
        return out


# ===================================================================
# Main
# ===================================================================
def load_qa_items(args):
    if args.jsonl and Path(args.jsonl).exists():
        path = Path(args.jsonl)
    elif JSONL_PATH.exists():
        path = JSONL_PATH
    elif args.fallback_results and Path(args.fallback_results).exists():
        logger.info("nlp.jsonl not found; falling back to %s", args.fallback_results)
        data = json.loads(Path(args.fallback_results).read_text())
        items = []
        for ex in data["examples"]:
            items.append({
                "key":         ex["key"],
                "question":    ex["question"],
                "answer":      ex["reference"],
                "difficulty":  ex["difficulty"],
                "answerable":  bool(ex["reference"]),
            })
        return items
    else:
        raise FileNotFoundError(
            "Need either nlp.jsonl or a results JSON via --fallback-results"
        )
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, default=None)
    ap.add_argument("--fallback-results", type=str, default=None,
                    help="Use a local_eval_results.json file if nlp.jsonl is unavailable.")
    ap.add_argument("--sample", type=int, default=200,
                    help="How many QAs to probe (default 200). 0 = all.")
    ap.add_argument("--difficulty", type=str, default=None,
                    help="Restrict to a single difficulty (L1/L2/L3/L4/L5).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=str,
                    default=str(WORK_DIR / "probe_ae_results.json"))
    args = ap.parse_args()

    items = load_qa_items(args)
    items = [it for it in items if it.get("answerable", True) and it.get("answer")]
    if args.difficulty:
        items = [it for it in items if it["difficulty"] == args.difficulty]
    if args.sample and len(items) > args.sample:
        random.seed(args.seed)
        items = random.sample(items, args.sample)
    logger.info("Probing %d items", len(items))

    # Build (question, ref, candidate, variation_name) tuples
    probes = []  # list of dicts
    for it in items:
        q   = it["question"]
        ref = it["answer"]
        for vf in VARIATIONS:
            try:
                results = vf(ref)
            except Exception:
                continue
            for name, cand in results:
                probes.append({
                    "key":           it["key"],
                    "difficulty":    it["difficulty"],
                    "question":      q,
                    "reference":     ref,
                    "variation":     name,
                    "candidate":     cand,
                })
    logger.info("Generated %d (Q,REF,candidate) probes", len(probes))

    evaluator = AnswerEquivalenceEvaluator(
        model_path=EVAL_MODEL_DIR, threshold=THRESHOLD, max_length=512,
    )
    triples = [(p["question"], p["reference"], p["candidate"]) for p in probes]
    scores  = evaluator.batch_score(triples, batch_size=args.batch_size)
    for p, s in zip(probes, scores):
        p["prob_equivalent"] = round(s.prob_equivalent, 4)
        p["equivalent"]      = bool(s.equivalent)

    # Aggregate by variation name
    agg = defaultdict(lambda: {"n": 0, "passes": 0, "p_sum": 0.0,
                               "min": 1.0, "max": 0.0, "examples": []})
    for p in probes:
        a = agg[p["variation"]]
        a["n"]      += 1
        a["passes"] += int(p["equivalent"])
        a["p_sum"]  += p["prob_equivalent"]
        a["min"]     = min(a["min"], p["prob_equivalent"])
        a["max"]     = max(a["max"], p["prob_equivalent"])
        if len(a["examples"]) < 3 and not p["equivalent"]:
            a["examples"].append({
                "ref": p["reference"][:80],
                "cand": p["candidate"][:80],
                "p_eq": p["prob_equivalent"],
            })

    print("\n" + "=" * 78)
    print("AE TOLERANCE PROBE — pass rate by variation")
    print("=" * 78)
    print(f"{'variation':<22} {'n':>4} {'pass%':>6} {'mean_p':>7} {'min_p':>6} {'max_p':>6}")
    rows = []
    for name, a in agg.items():
        rows.append((name, a))
    # Sort by pass rate ascending — the worst surface forms first
    rows.sort(key=lambda r: r[1]["passes"] / max(r[1]["n"], 1))
    for name, a in rows:
        pr  = 100 * a["passes"] / a["n"]
        avg = a["p_sum"] / a["n"]
        print(f"  {name:<20} {a['n']:>4} {pr:>5.1f}% {avg:>7.3f} {a['min']:>6.3f} {a['max']:>6.3f}")

    # Save detailed per-probe results
    out = {
        "config": {
            "n_items":     len(items),
            "difficulty":  args.difficulty,
            "threshold":   THRESHOLD,
        },
        "summary": {name: {k: v for k, v in a.items() if k != "examples"}
                    for name, a in agg.items()},
        "examples_failing_by_variation": {
            name: a["examples"] for name, a in agg.items() if a["examples"]
        },
        "probes": probes,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nDetailed results -> {args.out}")
    print("\nINTERPRETATION GUIDE")
    print("  pass% close to 100  -> the AE classifier is robust to this variation")
    print("  pass% < 80          -> this transformation hurts score; the model should AVOID it")
    print("  Check examples_failing_by_variation in the JSON for concrete cases.")


if __name__ == "__main__":
    main()
