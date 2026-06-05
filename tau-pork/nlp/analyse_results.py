"""
Decompose end-to-end score into retrieval vs generation failures.

Takes the docker run's output (nlp_results.json) + ground truth (nlp.jsonl)
and reports, per difficulty:
  * retrieval recall@3 (did our returned docs include a gold source_doc?)
  * given correct retrieval, how often the answer was non-empty
  * unanswerable handling (L4/L5) correctness

Run on the jupyter instance:
    python analyse_results.py --results ~/<TEAM_NAME>/nlp_results.json
"""

import argparse
import json
import os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="Path to nlp_results.json produced by test_nlp.py")
    ap.add_argument("--jsonl", default=os.path.expanduser("~/advanced/nlp/nlp.jsonl"))
    args = ap.parse_args()

    gt = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    preds = json.load(open(args.results))
    assert len(gt) == len(preds), f"length mismatch {len(gt)} vs {len(preds)}"

    # Per-difficulty tallies
    rows = defaultdict(lambda: {
        "n": 0, "ret_hit": 0, "ans_nonempty": 0,
        "ret_hit_and_answered": 0, "correct_empty": 0,
    })

    for g, p in zip(gt, preds):
        diff = g["difficulty"]
        r = rows[diff]
        r["n"] += 1

        gold_docs = set(g.get("source_docs") or [])
        pred_docs = set(p.get("documents") or [])
        pred_ans  = (p.get("answer") or "").strip()
        answerable = g.get("answerable", True)

        if answerable:
            hit = len(gold_docs & pred_docs) >= 1
            r["ret_hit"] += int(hit)
            r["ans_nonempty"] += int(bool(pred_ans))
            if hit and pred_ans:
                r["ret_hit_and_answered"] += 1
        else:
            # L4: want empty docs + empty answer; L5: want docs + empty answer
            if diff == "L4":
                r["correct_empty"] += int(not pred_docs and not pred_ans)
            else:  # L5
                r["correct_empty"] += int(bool(pred_docs) and not pred_ans)

    print(f"{'diff':<5} {'n':>4} {'retR@3':>8} {'answered':>9} {'ret&ans':>8} {'unans_ok':>9}")
    for diff in ["L1", "L2", "L3", "L4", "L5"]:
        if diff not in rows:
            continue
        r = rows[diff]
        n = r["n"]
        if diff in ("L4", "L5"):
            print(f"{diff:<5} {n:>4} {'-':>8} {'-':>9} {'-':>8} "
                  f"{r['correct_empty']:>4}/{n} ({100*r['correct_empty']/n:>3.0f}%)")
        else:
            print(f"{diff:<5} {n:>4} "
                  f"{r['ret_hit']:>3}/{n} ({100*r['ret_hit']/n:>3.0f}%) "
                  f"{100*r['ans_nonempty']/n:>7.0f}% "
                  f"{100*r['ret_hit_and_answered']/max(r['ret_hit'],1):>6.0f}% "
                  f"{'-':>9}")

    # Aggregate retrieval recall on answerable
    ans_n   = sum(rows[d]["n"] for d in ("L1", "L2", "L3") if d in rows)
    ans_hit = sum(rows[d]["ret_hit"] for d in ("L1", "L2", "L3") if d in rows)
    print(f"\nOverall answerable retrieval recall@3: {ans_hit}/{ans_n} "
          f"({100*ans_hit/max(ans_n,1):.1f}%)")
    print("\nReading guide:")
    print("  retR@3   = fraction where a gold source doc was in our top-3.")
    print("             This is the HARD CEILING — anything missed here scores 0.")
    print("  ret&ans  = of correctly-retrieved Qs, how many got a non-empty answer.")
    print("             Low here = the LLM is refusing answerable Qs (false UNANSWERABLE).")
    print("  unans_ok = L4/L5 handled correctly (empty answer, right doc-list shape).")


if __name__ == "__main__":
    main()
