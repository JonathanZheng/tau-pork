"""Build a transliteration cleanup map from paired (ground truth, predictions).

For every slang term that appears in a non-English ground-truth sentence,
find what the model wrote *in place of* that term in the prediction, then
aggregate variants per (language, term) with frequency counts.

The result is a JSON map of the form:
    {
      "chinese": {
        "黑本": {"target": "Haven", "count": 47, "alts": [["海文", 3], ...]},
        ...
      },
      "tamil": {...},
      "malay":  {...}
    }

Apply via transcribe_seamless.py --translit-map translit_map.json.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def load_slang(slang_file: Path):
    return [l.strip() for l in slang_file.read_text().splitlines()
            if l.strip() and not l.startswith("#")]


_PUNCT_WS = re.compile(r"[\s,.;:!?'\"()\[\]、，。；：！？]+")


def _norm(s: str) -> str:
    """Strip whitespace and punctuation so anchors match across GT/pred
    formatting differences (e.g. GT has spaces around English terms but
    Chinese predictions don't)."""
    return _PUNCT_WS.sub("", s)


def extract_translit_candidates(gt: str, pred: str, term: str, ctx: int = 12):
    """For each occurrence of `term` in `gt`, return the substring of `pred`
    sitting between the term's left and right context anchors.

    Both anchors and the prediction are normalized (whitespace + punctuation
    stripped) before searching — only the *content* characters need to align.
    """
    out = []
    pat = re.compile(r'(?<![\w])' + re.escape(term) + r'(?![\w])', re.IGNORECASE)
    norm_pred = _norm(pred)
    # Build an index so we can recover the original pred substring for output.
    # orig_positions[i] = index in `pred` of the i-th non-whitespace char.
    orig_positions = [i for i, c in enumerate(pred) if not _PUNCT_WS.match(c)]

    for m in pat.finditer(gt):
        left  = _norm(gt[max(0, m.start() - ctx): m.start()])
        right = _norm(gt[m.end(): m.end() + ctx])

        for left_n in (ctx, 8, 5, 3):
            for right_n in (ctx, 8, 5, 3):
                la = left[-left_n:] if len(left) >= left_n else left
                ra = right[:right_n] if len(right) >= right_n else right
                if not la or not ra:
                    continue
                i = norm_pred.find(la)
                if i == -1:
                    continue
                j = norm_pred.find(ra, i + len(la))
                if j == -1:
                    continue
                # Map normalized indices back to original pred indices
                if i + len(la) >= len(orig_positions) or j > len(orig_positions):
                    continue
                start_orig = orig_positions[i + len(la)] if i + len(la) < len(orig_positions) else len(pred)
                end_orig   = orig_positions[j] if j < len(orig_positions) else len(pred)
                cand = pred[start_orig:end_orig].strip(" ,.;:!?'\"()[]、，。；：！？")
                if 0 < len(cand) <= 60:
                    out.append(cand)
                    break
            else:
                continue
            break
    return out


# Common Tamil case suffixes that follow nouns. Strip them so morphological
# variants of the same transliteration collapse to one entry.
TAMIL_SUFFIXES = ["ஆலே", "ஆல்", "ஓடு", "உடன்", "க்கு", "க்கான", "இல்", "இன்",
                  "ஐ", "ஓ", "ஏ", "ஆ", "உம்", "ஆம்", "ம்", "ன்", "ர்"]


def strip_tamil_suffix(s: str):
    for suf in TAMIL_SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf) + 1:
            return s[: -len(suf)], suf
    return s, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="predictions_seamless.jsonl")
    ap.add_argument("--ground-truth", default=None,
                    help="If predictions already have 'transcript' field (val_clean format), omit.")
    ap.add_argument("--slang-file",  default="slang.txt")
    ap.add_argument("--output",      default="translit_map.json")
    ap.add_argument("--min-count",   type=int, default=3,
                    help="Drop transliteration entries with fewer than N observations.")
    ap.add_argument("--min-ratio",   type=float, default=0.5,
                    help="Drop transliterations whose share of variants for a term is below this.")
    args = ap.parse_args()

    slang = load_slang(Path(args.slang_file))
    preds = [json.loads(l) for l in Path(args.predictions).read_text().splitlines() if l.strip()]

    if args.ground_truth:
        gt_rows = {r["key"]: r for r in
                   (json.loads(l) for l in Path(args.ground_truth).read_text().splitlines() if l.strip())}
        for p in preds:
            p["transcript"] = gt_rows.get(p["key"], {}).get("transcript", p.get("transcript", ""))

    # term_observations[lang][term] = Counter({translit_candidate: count})
    term_observations = defaultdict(lambda: defaultdict(Counter))
    for p in preds:
        lang = p["language"]
        if lang == "english":
            continue
        gt, pred = p.get("transcript", ""), p.get("prediction", "")
        if not gt or not pred:
            continue
        for term in slang:
            if not re.search(r'(?<![\w])' + re.escape(term) + r'(?![\w])', gt, re.IGNORECASE):
                continue
            for cand in extract_translit_candidates(gt, pred, term):
                # The candidate sometimes IS the term itself (model got it
                # right) — those aren't useful for the cleanup map.
                if cand.lower() == term.lower():
                    continue
                if lang == "tamil":
                    cand_core, _ = strip_tamil_suffix(cand)
                    term_observations[lang][term][cand_core] += 1
                else:
                    term_observations[lang][term][cand] += 1

    # Count how often each candidate ALSO appears as a legitimate form in
    # the ground truth itself. If GT sometimes uses the Tamil/Chinese
    # transliteration as its accepted form, blindly replacing it will hurt
    # other samples — so we filter those rules out.
    gt_appearance = defaultdict(lambda: defaultdict(int))  # lang -> candidate -> count
    for p in preds:
        if p["language"] == "english":
            continue
        gt = p.get("transcript", "")
        if not gt:
            continue
        for term, counter in term_observations[p["language"]].items():
            for cand in counter:
                if cand and cand in gt:
                    gt_appearance[p["language"]][cand] += 1

    # Invert: translit -> target.  Apply thresholds + safety check.
    final_map = {"chinese": {}, "tamil": {}, "malay": {}}
    diagnostic = {"chinese": {}, "tamil": {}, "malay": {}}
    rejected   = {"chinese": [], "tamil": [], "malay": []}

    for lang, terms in term_observations.items():
        for term, counter in terms.items():
            total = sum(counter.values())
            if total < args.min_count:
                continue
            best, best_count = counter.most_common(1)[0]
            if best_count < args.min_count:
                continue
            if best_count / total < args.min_ratio:
                continue
            # Safety: reject if `best` is also a legitimate GT form. A single
            # occurrence is allowed (could be one noisy GT), but more means
            # the Tamil/Chinese transliteration is sometimes the *accepted*
            # answer and we must not replace it.
            gt_uses = gt_appearance[lang].get(best, 0)
            if gt_uses >= max(2, best_count):
                rejected[lang].append(
                    f"{best!r} -> {term!r}  (would-fix={best_count}, but GT uses {best!r} {gt_uses} times)"
                )
                continue
            # Avoid colliding entries
            if best in final_map[lang] and final_map[lang][best]["target"] != term:
                if best_count <= final_map[lang][best]["count"]:
                    continue
            final_map[lang][best] = {
                "target":   term,
                "count":    best_count,
                "gt_uses":  gt_uses,
                "alts":     [[k, v] for k, v in counter.most_common() if k != best][:5],
            }
            diagnostic[lang][term] = dict(counter.most_common())

    Path(args.output).write_text(json.dumps(final_map, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    for lang in ("malay", "chinese", "tamil"):
        print(f"  {lang}: {len(final_map[lang])} cleanup entries  "
              f"({len(rejected[lang])} rejected as unsafe)")
    for lang in ("malay", "chinese", "tamil"):
        if rejected[lang]:
            print(f"\nRejected {lang} rules (translit is sometimes a legitimate GT form):")
            for r in rejected[lang][:10]:
                print(f"    {r}")

    # Also write a diagnostic file so user can review all candidates pre-filter
    diag_path = Path(args.output).with_suffix(".diagnostic.json")
    diag_path.write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2))
    print(f"Wrote {diag_path} (all observed candidates, pre-threshold)")


if __name__ == "__main__":
    main()
