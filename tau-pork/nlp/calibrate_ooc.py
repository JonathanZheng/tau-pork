"""
Calibrate the out-of-corpus (L4) threshold for the chunk-level BM25 index.

Reproduces nlp_manager's chunking + tokenisation, scores every question,
and prints the top-chunk BM25 score distribution per difficulty. We want a
threshold that puts L4 (off-corpus) BELOW it and L5/answerable ABOVE it.

Run on the jupyter instance:
    python calibrate_ooc.py
"""

import json
import os
import re
from collections import defaultdict

DATA = os.path.expanduser("~/advanced/nlp")
ITEMS = [json.loads(l) for l in open(f"{DATA}/nlp.jsonl") if l.strip()]

# --- Mirror nlp_manager.py exactly ---
_STOP = frozenset("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom
why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NONALNUM = re.compile(r"[^a-z0-9\s]")
CHUNK_SIZE, CHUNK_OVERLAP = 150, 30


def tokenize(text):
    cleaned = _NONALNUM.sub(" ", text.lower())
    toks = [t for t in cleaned.split() if t and t not in _STOP and len(t) > 1]
    return toks or cleaned.split()


def chunk_text(text):
    sents = [s for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
    chunks, buf, blen = [], [], 0
    for sent in sents:
        wlen = len(sent.split())
        if blen + wlen > CHUNK_SIZE and buf:
            chunks.append(" ".join(buf))
            ov, ol = [], 0
            for s in reversed(buf):
                sw = len(s.split())
                if ol + sw <= CHUNK_OVERLAP:
                    ov.insert(0, s); ol += sw
                else:
                    break
            buf, blen = ov + [sent], ol + wlen
        else:
            buf.append(sent); blen += wlen
    if buf:
        chunks.append(" ".join(buf))
    return chunks


from rank_bm25 import BM25Okapi

chunks, chunk_doc = [], []
for fp in os.scandir(f"{DATA}/documents"):
    if not fp.name.endswith(".txt"):
        continue
    for c in chunk_text(open(fp.path).read()):
        chunks.append(c); chunk_doc.append(fp.name[:-4])
bm25 = BM25Okapi([tokenize(c) for c in chunks])
print(f"Indexed {len(chunks)} chunks")

scores_by_diff = defaultdict(list)
for it in ITEMS:
    s = bm25.get_scores(tokenize(it["question"]))
    top = float(max(s)) if len(s) else 0.0
    scores_by_diff[it["difficulty"]].append(top)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(int(p * len(xs)), len(xs) - 1)]


print(f"\n{'diff':<5} {'n':>4} {'min':>7} {'p10':>7} {'p25':>7} {'p50':>7} {'p75':>7} {'p90':>7} {'max':>7}")
for d in ["L1", "L2", "L3", "L4", "L5"]:
    xs = scores_by_diff.get(d, [])
    if not xs:
        continue
    print(f"{d:<5} {len(xs):>4} {min(xs):>7.2f} {pct(xs,.1):>7.2f} {pct(xs,.25):>7.2f} "
          f"{pct(xs,.5):>7.2f} {pct(xs,.75):>7.2f} {pct(xs,.9):>7.2f} {max(xs):>7.2f}")

# Suggest a threshold: separate L4 (want below) from everything else (above)
l4 = sorted(scores_by_diff.get("L4", []))
others = [x for d in ("L1", "L2", "L3", "L5") for x in scores_by_diff.get(d, [])]
others.sort()
if l4:
    print(f"\nL4 scores (sorted): {[round(x,2) for x in l4]}")
    print(f"L4 max = {max(l4):.2f}   |   others p05 = {pct(others,.05):.2f}, p10 = {pct(others,.10):.2f}")
    print("\nA good threshold sits between L4's bulk and the answerable/L5 bulk.")
    print("If they overlap heavily, BM25 score alone can't separate L4 — we'd")
    print("need a different signal (e.g. fraction of question tokens found in corpus).")
