"""
Validate the L5 false-premise detector in cheese.py WITHOUT a model.

Runs the cheese's BM25 retrieval + the new detector over all questions and
compares the flagged set against ground-truth `difficulty` labels.

Reports:
  * L5 recall            (true L5 correctly flagged / total L5)
  * false positives      (answerable L1/L2/L3 wrongly flagged) -- each costs 0.6
  * net score delta      0.6*(true_L5_caught) - 0.6*(answerable_flagged)

Ship only if net delta is clearly positive AND answerable_flagged ~= 0.

Run on the jupyter instance:
    python src/validate_l5.py
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# import the cheese NLPManager from the same dir
import sys
sys.path.insert(0, str(Path(__file__).parent))
from cheese import NLPManager  # noqa: E402

DATA = Path(os.path.expanduser("~/advanced/nlp"))


def main():
    items = [json.loads(l) for l in open(DATA / "nlp.jsonl") if l.strip()]
    docs = [{"id": fp.stem, "document": fp.read_text()}
            for fp in (DATA / "documents").glob("*.txt")]

    mgr = NLPManager()
    mgr.load_corpus(docs)

    # Run qa() and detect which questions got blanked (answer == "") despite
    # having retrieved docs (i.e. flagged as false premise, not L4).
    flagged_by_diff = Counter()
    total_by_diff = Counter()
    fp_examples = defaultdict(list)
    l5_caught, l5_total = 0, 0

    for it in items:
        diff = it["difficulty"]
        total_by_diff[diff] += 1
        res = mgr.qa(it["question"])
        blanked = (len(res["documents"]) > 0 and res["answer"] == "")
        if diff == "L5":
            l5_total += 1
            if blanked:
                l5_caught += 1
        if blanked:
            flagged_by_diff[diff] += 1
            if diff in ("L1", "L2", "L3"):
                fp_examples[diff].append(it["question"][:110])

    answerable_flagged = sum(flagged_by_diff[d] for d in ("L1", "L2", "L3"))
    net_delta_points = 0.6 * l5_caught - 0.6 * answerable_flagged
    net_delta_overall = net_delta_points / len(items)

    print("=" * 60)
    print("L5 DETECTOR VALIDATION")
    print("=" * 60)
    print(f"L5 recall:            {l5_caught}/{l5_total} "
          f"({100*l5_caught/max(l5_total,1):.0f}%)")
    print(f"Answerable flagged:   {answerable_flagged}  (FALSE POSITIVES — each -0.6)")
    for d in ("L1", "L2", "L3"):
        print(f"    {d}: {flagged_by_diff[d]} / {total_by_diff[d]}")
    print(f"L4 flagged (ignore):  {flagged_by_diff['L4']}")
    print(f"\nNet score delta:      +{net_delta_points:.1f} points "
          f"= +{100*net_delta_overall:.2f}% overall")
    print("=" * 60)

    if fp_examples:
        print("\nFALSE POSITIVES (answerable questions wrongly blanked):")
        for d, qs in fp_examples.items():
            for q in qs:
                print(f"  [{d}] {q}")
        print("\n=> precision-first: tighten the detector until this is empty.")
    else:
        print("\nNo false positives — safe to ship.")


if __name__ == "__main__":
    main()
