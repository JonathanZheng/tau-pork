"""
Measure how 'extractable' reference answers are from their source docs.

Strict exact-substring undercounts: it misses case/whitespace/number-format
differences and answers where the reference appends a unit. We test several
normalisation levels to find the true extractive ceiling.

Run on the jupyter instance:
    python check_verbatim.py
"""

import json
import os
import re
from collections import defaultdict

DATA = os.path.expanduser("~/advanced/nlp")
ITEMS = [json.loads(l) for l in open(f"{DATA}/nlp.jsonl") if l.strip()]

# --- Load + pre-normalise docs ONCE (the efficiency win) ---
RAW_DOCS, NORM_DOCS = {}, {}
_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s%.\-/]")


def norm(s: str) -> str:
    s = s.lower()
    s = _punct.sub(" ", s)        # drop most punctuation
    s = _ws.sub(" ", s)           # collapse whitespace
    return s.strip()


def norm_nonum(s: str) -> str:
    # additionally strip commas inside numbers: "5,000" -> "5000"
    return re.sub(r"(?<=\d),(?=\d)", "", norm(s))


for fp in os.scandir(f"{DATA}/documents"):
    if not fp.name.endswith(".txt"):
        continue
    txt = open(fp.path).read()
    did = fp.name[:-4]
    RAW_DOCS[did] = txt
    NORM_DOCS[did] = norm_nonum(txt)


# --- Token-subset test: are all answer content-tokens present in the doc? ---
def token_subset(answer_norm: str, doc_norm: str) -> bool:
    toks = [t for t in answer_norm.split() if len(t) > 1]
    if not toks:
        return False
    docset = set(doc_norm.split())
    hit = sum(1 for t in toks if t in docset)
    return hit / len(toks) >= 0.8   # 80%+ of answer tokens appear in doc


# --- Evaluate ---
levels = ["exact", "norm", "norm_nonum", "token80"]
stats = defaultdict(lambda: defaultdict(int))   # diff -> level -> count
totals = defaultdict(int)

for it in ITEMS:
    if not it.get("answerable") or not it.get("answer"):
        continue
    diff = it["difficulty"]
    totals[diff] += 1
    ans = it["answer"]
    src = it.get("source_docs") or []

    raw_text  = " ".join(RAW_DOCS.get(d, "") for d in src)
    norm_text = " ".join(NORM_DOCS.get(d, "") for d in src)

    a_exact = ans.strip()
    a_norm  = norm(ans)
    a_nonum = norm_nonum(ans)

    if a_exact and a_exact in raw_text:
        stats[diff]["exact"] += 1
    if a_norm and a_norm in norm_text:
        stats[diff]["norm"] += 1
    if a_nonum and a_nonum in norm_text:
        stats[diff]["norm_nonum"] += 1
    if token_subset(a_nonum, norm_text):
        stats[diff]["token80"] += 1

print(f"{'diff':<5} {'n':>4} " + " ".join(f"{lv:>11}" for lv in levels))
for diff in ["L1", "L2", "L3"]:
    n = totals[diff]
    if not n:
        continue
    cells = " ".join(f"{stats[diff][lv]:>4} ({100*stats[diff][lv]/n:>3.0f}%)"
                     for lv in levels)
    print(f"{diff:<5} {n:>4} {cells}")

# Aggregate over answerable
print("\nInterpretation:")
print("  exact      = reference is a literal substring of the raw doc")
print("  norm       = match after lowercasing + punctuation/whitespace normalisation")
print("  norm_nonum = additionally ignoring thousands-commas (5,000 == 5000)")
print("  token80    = >=80% of the answer's content words appear in the doc")
print("\nThe gap between 'exact' and 'norm_nonum' is what a span-extractor")
print("can recover that strict matching misses. 'token80' is the soft ceiling")
print("for extraction (answer content is present but maybe reordered).")
