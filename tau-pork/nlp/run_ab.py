"""
Self-contained A/B model test for the NLP task — NO dependency on
nlp_manager.py. Everything (chunking, BM25, generation, cleaning,
L4/L5 shaping, AE scoring) is inlined so you only upload THIS file.

Examples:
    python run_ab.py --model Qwen/Qwen2.5-1.5B-Instruct
    python run_ab.py --model Qwen/Qwen3-1.7B
    python run_ab.py --model Qwen/Qwen2.5-3B-Instruct
    python run_ab.py --model microsoft/Phi-4-mini-instruct --adapter ~/til-26/nlp/pls/outputs/phi4-qlora/final

Prints overall + per-difficulty accuracy and ms/question timing.
Run on a clean GPU (stop any docker container first).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from string import printable

import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# ===================================================================
# Paths / constants
# ===================================================================
DATA_DIR = Path(os.path.expanduser("~/advanced/nlp"))
WORK_DIR = Path(os.path.expanduser("~/til-26/nlp/pls"))
TEAM_TRACK = os.getenv("TEAM_TRACK", "advanced")
EVAL_MODEL_DIR = WORK_DIR / "test" / "models" / "nlp_eval_512"
EVAL_MODEL_ZIP = Path(f"/home/jupyter/{TEAM_TRACK}/nlp/models/nlp_eval_512.zip")

RETRIEVAL_ONLY_SCORE = 0.4
MAX_CANDIDATE_TOKEN_LENGTH = 64

# Retrieval / chunking
CHUNK_SIZE, CHUNK_OVERLAP = 150, 30
TOP_K_CHUNKS, TOP_K_CANDIDATES, TOP_K_DOCS = 5, 20, 3
PROMPT_OVERHEAD_TOKENS = 460
OOC_BM25_THRESHOLD = 20.0

SYSTEM_PROMPT = (
    "You answer questions about the fictional Clairos corpus using ONLY the provided context.\n"
    "FORMAT RULES — your answer is scored against a short reference answer by an "
    "automated equivalence classifier that truncates your response to 64 tokens. "
    "Follow these rules exactly:\n"
    "1. Output ONLY the answer. No preamble, no explanation, no restating the question, no quotes, "
    "no trailing parenthetical breakdowns or math.\n"
    "2. Be minimal but COMPLETE: give the answer in the most direct form possible, but ALWAYS "
    "include the noun/unit being counted or measured. 'How many vessels?' -> '74 vessels' "
    "(not '74'). 'How far?' -> '47 km' (not '47'). Drop only true filler.\n"
    "3. COMPOUND QUESTIONS: if the question contains 'between X and Y', 'by how many', "
    "'ratio', 'percentage', 'difference', 'gap', or asks for two or more facts joined by 'and', "
    "your answer MUST include EVERY part separated by commas or semicolons.\n"
    "4. NOTATION: copy the context's exact form. Years end in 'PCE' if the context does. "
    "Currency is 'Phi Credits' (not '$'). Units use the form in the context. "
    "Use digits if the context uses digits ('5,000' not 'five thousand').\n"
    "5. If the answer is not in the context, OR the question's premise contradicts the context, "
    "OR no context is provided, output exactly one word: UNANSWERABLE\n"
    "   Do NOT explain why. Just: UNANSWERABLE"
)
UNANSWERABLE_TOKEN = "UNANSWERABLE"

# ===================================================================
# Tokenisation / chunking (inlined)
# ===================================================================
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


# ===================================================================
# Output cleaning (inlined, matches nlp_manager)
# ===================================================================
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
PREAMBLE_RES = [re.compile(p, re.IGNORECASE) for p in [
    r"^based on the (provided )?context,?\s*",
    r"^according to the (provided )?context,?\s*",
    r"^the answer is[:\s]*", r"^answer[:\s]*",
]]
UNANS_LEAK_RES = [re.compile(p, re.IGNORECASE) for p in [
    r"^not applicable\b", r"^there (is|are) no\b",
    r"^the (given|provided) (context|text|information) (does not|doesn'?t)\b",
    r"^this (question )?(cannot|can'?t) be answered\b",
    r"^no .* (is|are) mentioned\b", r"^none(;| of| was|;)",
]]
TRAILING_MATH_PAREN_RE = re.compile(
    r"\s*\((?:[^()]*?"
    r"(?:=|×|x|/|-|\+|difference|total|approximately|approx|threshold|"
    r"while|i\.e\.|namely|calculated|equals?|"
    r"divided|minus|plus|subtracted|subtract|multiplied|multiply|times)"
    r"[^()]*?)\)[.,;!?]*\s*$",
    re.IGNORECASE,
)


def clean_output(text):
    text = THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    for pat in PREAMBLE_RES:
        text = pat.sub("", text, count=1)
    text = text.strip().strip('"').strip("'").strip()
    text = TRAILING_MATH_PAREN_RE.sub("", text).strip()
    for pat in UNANS_LEAK_RES:
        if pat.match(text.lstrip()):
            return UNANSWERABLE_TOKEN
    return text


# ===================================================================
# AE scorer (inlined)
# ===================================================================
class AEEvaluator:
    def __init__(self, path, threshold=0.9, max_length=512):
        self.threshold, self.max_length = threshold, max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(EVAL_MODEL_ZIP) as zf:
                zf.extractall(path.parent)
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path)).to(self.device).eval()

    def _fmt(self, q, r, c):
        c = "".join(ch for ch in c if ch in printable)
        toks = self.tok.tokenize(c, max_length=MAX_CANDIDATE_TOKEN_LENGTH, truncation=True)
        return f"Question: {q} Reference: {r} Candidate: {self.tok.convert_tokens_to_string(toks)}"

    @torch.no_grad()
    def score(self, data):
        scores, kept = [None] * len(data), []
        for i, (gt, pd, q, r, c) in enumerate(data):
            overlap = len(set(gt) & set(pd)) >= 1
            if len(gt) == 0 and len(pd) == 0 and r == "" and c == "":
                scores[i] = 1.0
            elif (r == "" or c == "") and overlap:
                scores[i] = 1.0 if r == c else RETRIEVAL_ONLY_SCORE
            elif overlap:
                kept.append(i)
            else:
                scores[i] = 0.0
        for s in range(0, len(kept), 64):
            batch = kept[s:s + 64]
            texts = [self._fmt(data[i][2], data[i][3], data[i][4]) for i in batch]
            enc = self.tok(texts, max_length=self.max_length, padding="longest",
                           truncation=True, return_tensors="pt").to(self.device)
            probs = F.softmax(self.model(**enc).logits, dim=-1)
            for j, i in enumerate(batch):
                scores[i] = 1.0 if probs[j][1].item() >= self.threshold else RETRIEVAL_ONLY_SCORE
        return scores


# ===================================================================
# Pipeline
# ===================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA dir (only for the model it was trained on)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-input-tokens", type=int, default=2560)
    ap.add_argument("--gen-max-new", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA_DIR / "nlp.jsonl") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    docs = [{"id": fp.stem, "document": fp.read_text()}
            for fp in (DATA_DIR / "documents").glob("*.txt")]

    # ---- Build chunk index ----
    chunks, chunk_doc = [], []
    for d in docs:
        for c in chunk_text(d["document"]):
            chunks.append(c); chunk_doc.append(d["id"])
    bm25 = BM25Okapi([tokenize(c) for c in chunks])
    print(f"Indexed {len(chunks)} chunks from {len(docs)} docs")

    # ---- Load model ----
    max_model_len = args.max_input_tokens + args.gen_max_new
    use_adapter = args.adapter is not None and Path(args.adapter).exists()
    print(f"=== model={args.model}  adapter={'yes' if use_adapter else 'no'} ===")
    llm = LLM(
        model=args.model, dtype="float16",
        max_model_len=max_model_len, gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.batch_size, enable_lora=use_adapter, max_lora_rank=16,
        trust_remote_code=True, enforce_eager=False, swap_space=0,
        compilation_config={"cudagraph_capture_sizes": [1, 2, args.batch_size]},
    )
    tok = llm.get_tokenizer()
    lora_req = LoRARequest("qlora", 1, str(args.adapter)) if use_adapter else None
    sampling = SamplingParams(temperature=0.0, max_tokens=args.gen_max_new, repetition_penalty=1.1)

    # detect enable_thinking support (Qwen3)
    try:
        tok.apply_chat_template([{"role": "user", "content": "x"}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        supports_thinking = True
    except TypeError:
        supports_thinking = False
    print(f"enable_thinking supported: {supports_thinking}")

    chunk_tok_lens = [len(tok(c, add_special_tokens=False)["input_ids"]) for c in chunks]

    def retrieve(q):
        scores = bm25.get_scores(tokenize(q))
        if len(scores) == 0:
            return [], [], float("-inf")
        top = float(scores.max())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        doc_best = {}
        for i in ranked[:TOP_K_CANDIDATES]:
            did = chunk_doc[i]
            if did not in doc_best or scores[i] > doc_best[did]:
                doc_best[did] = float(scores[i])
        top_docs = sorted(doc_best, key=doc_best.__getitem__, reverse=True)[:TOP_K_DOCS]
        tds = set(top_docs)
        cids = [i for i in ranked if chunk_doc[i] in tds][:TOP_K_CHUNKS]
        return cids, top_docs, top

    def build_prompt(q, cids):
        budget, kept, used = args.max_input_tokens - PROMPT_OVERHEAD_TOKENS, [], 0
        for i in cids:
            if used + chunk_tok_lens[i] > budget:
                break
            kept.append(f"[{chunk_doc[i]}]\n{chunks[i]}"); used += chunk_tok_lens[i]
        ctx = "\n\n".join(kept)
        user = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else f"Question: {q}"
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        kw = {"tokenize": False, "add_generation_prompt": True}
        if supports_thinking:
            kw["enable_thinking"] = False
        p = tok.apply_chat_template(msgs, **kw)
        ids = tok(p, add_special_tokens=False)["input_ids"]
        if len(ids) > args.max_input_tokens:
            p = tok.decode(ids[:args.max_input_tokens], skip_special_tokens=False)
        return p

    # ---- Generate ----
    questions = [it["question"] for it in items]
    t0 = time.time()
    preds = []
    for s in range(0, len(questions), args.batch_size):
        batch = questions[s:s + args.batch_size]
        meta = [retrieve(q) for q in batch]
        prompts = [build_prompt(q, m[0]) for q, m in zip(batch, meta)]
        outs = llm.generate(prompts, sampling, lora_request=lora_req)
        outs = sorted(outs, key=lambda o: int(o.request_id) if str(o.request_id).isdigit() else 0)
        for (cids, top_docs, top_score), o in zip(meta, outs):
            ans = clean_output(o.outputs[0].text)
            unans = ans.strip().upper() == UNANSWERABLE_TOKEN
            ooc = top_score < OOC_BM25_THRESHOLD or not cids
            if unans:
                preds.append({"documents": [] if ooc else top_docs, "answer": ""})
            else:
                preds.append({"documents": top_docs, "answer": ans})
    t_gen = time.time() - t0

    del llm; gc.collect(); torch.cuda.empty_cache()

    # ---- Score ----
    ev = AEEvaluator(EVAL_MODEL_DIR)
    data = []
    for it, p in zip(items, preds):
        gt = it.get("source_docs") or []
        ref = it["answer"] if it.get("answerable", True) else ""
        data.append((gt, p["documents"], it["question"], ref or "", p["answer"]))
    scores = ev.score(data)

    by = defaultdict(list)
    for it, sc in zip(items, scores):
        by[it["difficulty"]].append(sc)
    overall = sum(scores) / len(scores)

    print("\n" + "=" * 52)
    print(f"MODEL: {args.model}   adapter={'yes' if use_adapter else 'no'}")
    print(f"Overall accuracy: {overall:.4f}  ({len(scores)} Qs)")
    for d in sorted(by):
        print(f"  {d}: {sum(by[d])/len(by[d]):.4f}  ({len(by[d])})")
    print(f"\nTiming: generation={t_gen:.1f}s  ({t_gen/len(questions)*1000:.0f} ms/question)")
    print("=" * 52)

    if args.out:
        json.dump([{"key": it["key"], "difficulty": it["difficulty"],
                    "documents": p["documents"], "answer": p["answer"], "score": sc}
                   for it, p, sc in zip(items, preds, scores)],
                  open(args.out, "w"), indent=2)
        print(f"Predictions -> {args.out}")


if __name__ == "__main__":
    main()
