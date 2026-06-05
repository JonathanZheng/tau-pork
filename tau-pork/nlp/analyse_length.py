"""
Quick check: what does the tokenized length distribution actually look like?
This tells us whether MAX_SEQ_LEN=3072 is overkill (it probably is).

Run: python analyse_lengths.py
"""

import json
from pathlib import Path

from transformers import AutoTokenizer

MODEL_NAME = "microsoft/Phi-4-mini-reasoning"
HOME       = Path.home()
DATA_DIR   = HOME / "advanced" / "nlp"
DOCS_DIR   = DATA_DIR / "documents"
JSONL_PATH = DATA_DIR / "nlp.jsonl"

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant for the Clairos corpus. "
    "Answer the question using ONLY the provided context. "
    "If the answer is not in the context, or the question contains a false "
    "premise that contradicts the context, respond with exactly: UNANSWERABLE"
)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    docs = {fp.stem: fp.read_text(encoding="utf-8").strip()
            for fp in DOCS_DIR.glob("DOC-*.txt")}
    items = [json.loads(l) for l in open(JSONL_PATH) if l.strip()]
    print(f"Docs: {len(docs)}  |  QAs: {len(items)}")

    lengths_by_diff = {}
    all_lens = []

    for item in items:
        q   = item["question"]
        ans = item["answer"] if item.get("answerable", True) else "UNANSWERABLE"
        src = item.get("source_docs") or []
        chunks = [f"[{d}]\n{docs[d]}" for d in src if d in docs]
        user = f"Context:\n{chr(10).join(chunks)}\n\nQuestion: {q}" if chunks else f"Question: {q}"

        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user},
            {"role": "assistant", "content": ans},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        all_lens.append(n)
        lengths_by_diff.setdefault(item["difficulty"], []).append(n)

    def stats(arr):
        arr = sorted(arr)
        n = len(arr)
        return {
            "n":     n,
            "mean":  sum(arr) // n,
            "p50":   arr[n // 2],
            "p90":   arr[int(n * 0.9)],
            "p95":   arr[int(n * 0.95)],
            "p99":   arr[min(int(n * 0.99), n - 1)],
            "max":   arr[-1],
        }

    print("\nOverall:")
    print(f"  {stats(all_lens)}")
    print("\nBy difficulty:")
    for diff in sorted(lengths_by_diff):
        print(f"  {diff}: {stats(lengths_by_diff[diff])}")

    print("\nFraction exceeding common budgets:")
    for cap in [1024, 1536, 2048, 2560, 3072]:
        pct = 100 * sum(1 for x in all_lens if x > cap) / len(all_lens)
        print(f"  > {cap:>4} tokens : {pct:5.1f}%")


if __name__ == "__main__":
    main()