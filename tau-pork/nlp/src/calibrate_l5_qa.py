"""
Calibrate the L5 no-answer gate (SQuAD2 margin) in cheese.py.

Runs the gate's no-answer margin over all questions and reports the margin
distribution per difficulty, then sweeps NO_ANSWER_THRESHOLD to show the
net score impact. We want a threshold where L5 margins sit ABOVE it and
answerable (L1/L2/L3) margins sit BELOW it.

Score model (no AE model needed for the sweep — outcomes are rule-based once
the gate decision is known):
  * blanking a true L5 (docs + "")        : 0.4 -> 1.0   (+0.6)
  * blanking an answerable (docs + "")     : ~answered -> 0.4
       - if cheese would've scored 1.0 -> -0.6
       - if cheese would've scored 0.4 -> 0.0 (free)
  We don't have per-question AE here, so we report the conservative worst
  case: every answerable blank costs 0.6. Real cost is lower.

Run on the jupyter instance (clean GPU):
    python src/calibrate_l5_qa.py
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cheese  # noqa: E402
from cheese import NLPManager  # noqa: E402

DATA = Path(os.path.expanduser("~/advanced/nlp"))
THRESHOLDS = [-4, -2, 0, 1, 2, 3, 4, 5, 6, 8, 10]


def main():
    items = [json.loads(l) for l in open(DATA / "nlp.jsonl") if l.strip()]
    docs = [{"id": fp.stem, "document": fp.read_text()}
            for fp in (DATA / "documents").glob("*.txt")]

    mgr = NLPManager()
    if mgr._qa_model is None:
        print("ERROR: QA gate model failed to load — check transformers/torch "
              "and QA_MODEL env. Cannot calibrate.")
        return
    mgr.load_corpus(docs)

    # For each question: compute best_score + top1 doc, then the no-answer margin.
    # Skip L4 (best_score < OOC) — the gate never runs there.
    margins_by_diff = defaultdict(list)
    rows = []  # (difficulty, margin)  for answered set only
    print(f"Scoring no-answer margin for {len(items)} questions ...")
    for n, it in enumerate(items):
        q = it["question"]
        # replicate cheese retrieval to get best_score + top1
        q_tokens = mgr.tokenize(q)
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
        if best < cheese.OOC_THRESHOLD:
            continue  # L4 path; gate doesn't run
        top1 = scored[0][1]
        margin = mgr._no_answer_margin(q, mgr.doc_texts[top1])
        margins_by_diff[it["difficulty"]].append(margin)
        rows.append((it["difficulty"], margin))
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(items)}")

    # --- Distribution ---
    def pct(xs, p):
        xs = sorted(xs); return xs[min(int(p*len(xs)), len(xs)-1)]
    print("\n" + "=" * 78)
    print("NO-ANSWER MARGIN DISTRIBUTION (answered set; higher => more unanswerable)")
    print("=" * 78)
    print(f"{'diff':<5} {'n':>4} {'min':>7} {'p25':>7} {'p50':>7} {'p75':>7} {'p90':>7} {'max':>7}")
    for d in ["L1", "L2", "L3", "L5"]:
        xs = margins_by_diff.get(d, [])
        if not xs:
            continue
        print(f"{d:<5} {len(xs):>4} {min(xs):>7.2f} {pct(xs,.25):>7.2f} "
              f"{pct(xs,.5):>7.2f} {pct(xs,.75):>7.2f} {pct(xs,.9):>7.2f} {max(xs):>7.2f}")

    # --- Threshold sweep (conservative cost model) ---
    answerable = [m for d, m in rows if d in ("L1", "L2", "L3")]
    l5 = [m for d, m in rows if d == "L5"]
    n_total = len(items)
    print("\n" + "=" * 78)
    print("THRESHOLD SWEEP  (blank when margin > T)")
    print("=" * 78)
    print(f"{'T':>5} {'L5_caught':>10} {'ans_blanked':>12} {'net_pts(worst)':>15} {'net_overall':>12}")
    best = (-1e9, None)
    for T in THRESHOLDS:
        l5_caught = sum(1 for m in l5 if m > T)
        ans_blanked = sum(1 for m in answerable if m > T)
        net = 0.6 * l5_caught - 0.6 * ans_blanked   # worst case: every blank costs 0.6
        if net > best[0]:
            best = (net, T)
        print(f"{T:>5} {l5_caught:>4}/{len(l5):<5} {ans_blanked:>12} "
              f"{net:>+15.1f} {100*net/n_total:>+11.2f}%")
    print("=" * 78)
    print(f"BEST (worst-case net): T={best[1]}  (+{best[0]:.1f} pts)")
    print("\nNote: 'net_pts(worst)' assumes EVERY answerable blank was a 1.0 the")
    print("cheese got right (cost 0.6). Real cost is lower (answerable the cheese")
    print("already missed cost 0). So true net >= shown. Pick T at/above the")
    print("knee where ans_blanked stays tiny (precision-first).")


if __name__ == "__main__":
    main()
