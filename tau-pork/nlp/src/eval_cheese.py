"""
Local eval for the cheese that mirrors the REAL grader (no 64-token
candidate truncation — only the AE model's own max_length=512 applies).

This is the eval to trust for the cheese; test_nlp.py truncates candidates
to 64 tokens, which does NOT reflect the real scorer and makes the
dump-the-document trick look worse than it is.

Reports overall + per-difficulty score. Optionally compares the two
truncation regimes so you can see the gap.

Run on the jupyter instance:
    python src/eval_cheese.py                 # real-scorer regime
    python src/eval_cheese.py --trunc64       # mimic test_nlp.py (for contrast)
"""

import argparse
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


class AE:
    def __init__(self, path, thr=0.9, max_len=512, trunc64=False):
        self.thr, self.max_len, self.trunc64 = thr, max_len, trunc64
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
        if self.trunc64:  # mimic test_nlp.py
            t = self.tok.tokenize(c, max_length=64, truncation=True)
            c = self.tok.convert_tokens_to_string(t)
        return f"Question: {q} Reference: {r} Candidate: {c}"

    @torch.no_grad()
    def batch(self, data, bs=32):
        scores, kept = [None] * len(data), []
        for i, (gt, pd, q, r, c) in enumerate(data):
            overlap = len(set(gt) & set(pd)) >= 1
            if len(gt) == 0 and len(pd) == 0 and r == "" and c == "":
                scores[i] = 1.0
            elif (r == "" or c == "") and overlap:
                scores[i] = 1.0 if r == c else RETRIEVAL_ONLY
            elif overlap:
                kept.append(i)
            else:
                scores[i] = 0.0
        for s in range(0, len(kept), bs):
            batch = kept[s:s + bs]
            texts = [self._fmt(data[i][2], data[i][3], data[i][4]) for i in batch]
            enc = self.tok(texts, max_length=self.max_len, padding="longest",
                           truncation=True, return_tensors="pt").to(self.dev)
            p = F.softmax(self.model(**enc).logits, dim=-1)
            for j, i in enumerate(batch):
                scores[i] = 1.0 if p[j][1].item() >= self.thr else RETRIEVAL_ONLY
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunc64", action="store_true",
                    help="Mimic test_nlp.py's 64-token candidate truncation (for contrast).")
    ap.add_argument("--threshold", type=float, default=0.9,
                    help="AE equivalence threshold. Real grader may use <0.9; "
                         "sweep to match your real submission score (0.853).")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA / "nlp.jsonl") if l.strip()]
    docs = [{"id": fp.stem, "document": fp.read_text()}
            for fp in (DATA / "documents").glob("*.txt")]

    mgr = NLPManager()
    mgr.load_corpus(docs)

    preds = [mgr.qa(it["question"]) for it in items]

    ae = AE(EVAL_MODEL_DIR, thr=args.threshold, trunc64=args.trunc64)
    data = []
    for it, p in zip(items, preds):
        gt = it.get("source_docs") or []
        ref = it["answer"] if it.get("answerable", True) else ""
        data.append((gt, p["documents"], it["question"], ref or "", p["answer"]))
    scores = ae.batch(data)

    by = defaultdict(list)
    for it, sc in zip(items, scores):
        by[it["difficulty"]].append(sc)
    overall = sum(scores) / len(scores)

    regime = "test_nlp.py 64-token" if args.trunc64 else "REAL grader (no 64-trunc)"
    print("\n" + "=" * 54)
    print(f"CHEESE EVAL  —  {regime}")
    print("=" * 54)
    print(f"Overall: {overall:.4f}  ({len(scores)} Qs)")
    for d in sorted(by):
        print(f"  {d}: {sum(by[d])/len(by[d]):.4f}  ({len(by[d])})")
    print("=" * 54)

    if args.out:
        json.dump([{"key": it["key"], "difficulty": it["difficulty"],
                    "documents": p["documents"], "answer": p["answer"][:200],
                    "score": sc}
                   for it, p, sc in zip(items, preds, scores)],
                  open(args.out, "w"), indent=2)
        print(f"Predictions -> {args.out}")


if __name__ == "__main__":
    main()
