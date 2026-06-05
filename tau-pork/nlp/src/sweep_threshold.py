"""
Sweep the L4 out-of-corpus threshold (`best_score < T`) for cheese.py.

The threshold decides: best_score < T  -> return {[], ""}  (correct for L4,
WRONG for anything with a real source doc); best_score >= T -> normal cheese
output (docs + magic answer, or docs + "" if the L5 detector fires).

This script:
  1. Reuses cheese's whole-doc BM25 to get best_score + top-3 + magic_answer
     per question (independent of T).
  2. Scores the "answered" decision once with the AE model (so we know the
     true 0.4/1.0 outcome per answerable/L5 question).
  3. Sweeps T over a grid and reports overall + per-difficulty score, since
     only the below/above split changes with T (pure arithmetic after step 2).

Run on the jupyter instance (clean GPU):
    python src/sweep_threshold.py
"""

import json
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from string import printable

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from cheese import NLPManager  # noqa: E402

DATA = Path(os.path.expanduser("~/advanced/nlp"))
WORK = Path(os.path.expanduser("~/til-26/nlp/pls"))
EVAL_MODEL_DIR = WORK / "test" / "models" / "nlp_eval_512"
TEAM_TRACK = os.getenv("TEAM_TRACK", "advanced")
EVAL_MODEL_ZIP = Path(f"/home/jupyter/{TEAM_TRACK}/nlp/models/nlp_eval_512.zip")
RETRIEVAL_ONLY = 0.4
MAX_CAND_TOK = 64

# Threshold grid to test
THRESHOLDS = [0, 5, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30, 35, 40]


class AE:
    def __init__(self, path, thr=0.9, max_len=512):
        self.thr, self.max_len = thr, max_len
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(EVAL_MODEL_ZIP) as zf:
                zf.extractall(path.parent)
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path)).to(self.dev).eval()

    def _fmt(self, q, r, c):
        c = "".join(ch for ch in c if ch in printable)
        t = self.tok.tokenize(c, max_length=MAX_CAND_TOK, truncation=True)
        return f"Question: {q} Reference: {r} Candidate: {self.tok.convert_tokens_to_string(t)}"

    @torch.no_grad()
    def score_one(self, gt, pd, q, r, c):
        overlap = len(set(gt) & set(pd)) >= 1
        if len(gt) == 0 and len(pd) == 0 and r == "" and c == "":
            return 1.0
        if (r == "" or c == "") and overlap:
            return 1.0 if r == c else RETRIEVAL_ONLY
        if not overlap:
            return 0.0
        enc = self.tok([self._fmt(q, r, c)], max_length=self.max_len,
                       padding="longest", truncation=True, return_tensors="pt").to(self.dev)
        p = F.softmax(self.model(**enc).logits, dim=-1)[0][1].item()
        return 1.0 if p >= self.thr else RETRIEVAL_ONLY


def main():
    items = [json.loads(l) for l in open(DATA / "nlp.jsonl") if l.strip()]
    docs = [{"id": fp.stem, "document": fp.read_text()}
            for fp in (DATA / "documents").glob("*.txt")]

    mgr = NLPManager()
    mgr.load_corpus(docs)

    # --- Per-question: best_score, top3, the "answered" prediction ---
    # Replicate cheese's BM25 scoring (whole-doc) using mgr's public state.
    def best_and_top3(question):
        q_tokens = mgr.tokenize(question)
        scored = []
        for i in range(len(mgr.doc_ids)):
            s = 0.0
            tf = mgr.doc_term_freqs[i]; dl = mgr.doc_lengths[i]
            for tok in q_tokens:
                if tok in tf:
                    f = tf[tok]
                    num = f * (mgr.k1 + 1)
                    den = f + mgr.k1 * (1 - mgr.b + mgr.b * (dl / mgr.avgdl))
                    s += mgr.idf.get(tok, 0) * (num / den)
            scored.append((s, mgr.doc_ids[i]))
        scored.sort(reverse=True, key=lambda x: x[0])
        best = scored[0][0] if scored else 0.0
        top3 = [d for _, d in scored[:3]]
        return best, top3

    ae = AE(EVAL_MODEL_DIR)

    recs = []  # (difficulty, best_score, answered_score, below_score)
    print(f"Scoring {len(items)} questions through AE (one pass) ...")
    for n, it in enumerate(items):
        q = it["question"]
        gt = it.get("source_docs") or []
        ref = it["answer"] if it.get("answerable", True) else ""
        ref = ref or ""

        best, top3 = best_and_top3(q)
        magic = "\n\n".join(mgr.doc_texts[d] for d in top3)
        # apply the L5 detector exactly as cheese.qa would (above-threshold path)
        if mgr._is_false_premise(q, magic):
            answered_pred = (top3, "")
        else:
            answered_pred = (top3, magic)

        answered_score = ae.score_one(gt, answered_pred[0], q, ref, answered_pred[1])
        below_score    = ae.score_one(gt, [], q, ref, "")   # {[], ""}

        recs.append((it["difficulty"], best, answered_score, below_score))
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(items)}")

    # --- Sweep thresholds (pure arithmetic now) ---
    diffs = ["L1", "L2", "L3", "L4", "L5"]
    print("\n" + "=" * 78)
    print("THRESHOLD SWEEP  (best_score < T -> return [],\"\")")
    print("=" * 78)
    header = f"{'T':>5} {'overall':>8}  " + "  ".join(f"{d:>6}" for d in diffs)
    print(header)
    best_overall = (-1.0, None)
    for T in THRESHOLDS:
        by = defaultdict(list)
        for diff, best, a_s, b_s in recs:
            by[diff].append(b_s if best < T else a_s)
        allscores = [s for v in by.values() for s in v]
        overall = sum(allscores) / len(allscores)
        row = f"{T:>5} {overall:>8.4f}  " + "  ".join(
            f"{(sum(by[d])/len(by[d]) if by[d] else 0):>6.3f}" for d in diffs)
        print(row)
        if overall > best_overall[0]:
            best_overall = (overall, T)

    print("=" * 78)
    print(f"BEST: T={best_overall[1]}  overall={best_overall[0]:.4f}")
    print("\nNote: raising T converts low-scoring questions to [],\"\" — good for")
    print("L4 (-> 1.0) but turns answerable/L5 with low BM25 into 0.0. The best T")
    print("is where L4 gains stop outweighing answerable losses.")


if __name__ == "__main__":
    main()
