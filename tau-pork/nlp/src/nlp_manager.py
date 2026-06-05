"""
NLPManager — retrieval + generation for the Clairos QA task.

Architecture:
    load_corpus(docs)  -> tokenises docs, builds BM25 index
    qa(question)       -> BM25 top-K -> vLLM generate (with LoRA) -> clean

Notes on the API:
    - The server calls `load_corpus` once with a list of dicts. Each dict's
      schema isn't documented precisely, so we accept the common variants:
      {"id": ..., "text": ...} | {"doc_id": ..., "text": ...} |
      {"name": ..., "content": ...} etc.
    - `qa` must return {"documents": [doc_id, ...], "answer": str}. Only
      the first 3 docs count for retrieval scoring.

Design choices:
    - BM25 only for retrieval (no dense reranker yet). Names like "Clairos"
      and "Cary Mullin" are highly distinctive — BM25 should hit them.
    - fp16 base model, LoRA via vLLM LoRARequest (no merge step).
    - System prompt and cleaning logic mirror eval_vllm.py exactly so
      ceiling and submission behaviour match.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

# ===================================================================
# Config — MUST stay in sync with train_phi4.py / eval_vllm.py
# ===================================================================
# Model is env-selectable for A/B testing. Examples to try:
#   microsoft/Phi-4-mini-instruct   (3.8B, current fine-tuned base)
#   Qwen/Qwen2.5-1.5B-Instruct      (fast, no thinking mode — top pick)
#   Qwen/Qwen3-1.7B                 (reference-proven; thinking auto-disabled)
#   Qwen/Qwen2.5-3B-Instruct        (more accuracy, still < Phi-4 size)
BASE_MODEL    = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
# Default: apply the fine-tuned LoRA adapter at ADAPTER_DIR. Set
# USE_ADAPTER=0 to run the base model zero-shot. If USE_ADAPTER=1 but the
# dir is missing, we log a warning and fall back to base.
USE_ADAPTER   = os.environ.get("USE_ADAPTER", "1") not in ("0", "false", "False", "")
ADAPTER_DIR   = Path(os.environ.get("ADAPTER_DIR", "/workspace/adapter"))
# Lower max_model_len to shrink activation workspace. Most prompts are
# 2400-2600 tokens after per-doc truncation; cap at 2300 input + 96 gen
# to leave breathing room for the model on a 15 GB T4.
MAX_INPUT_TOKENS       = int(os.environ.get("MAX_INPUT_TOKENS", "2560"))
GEN_MAX_NEW_TOKENS     = int(os.environ.get("GEN_MAX_NEW_TOKENS", "80"))
MAX_MODEL_LEN          = MAX_INPUT_TOKENS + GEN_MAX_NEW_TOKENS
PROMPT_OVERHEAD_TOKENS = 460
MAX_LORA_RANK          = 16
# Default: 0.88 — leaves room for AE classifier locally, but uses more
# of the GPU than 0.85. In submission env, override to 0.92.
GPU_MEM_UTIL           = float(os.environ.get("VLLM_GPU_MEM_UTIL", "0.88"))
# Concurrent sequences in flight. Set to the test harness's BATCH_SIZE
# so a single /nlp request fully parallelises across vLLM.
MAX_NUM_SEQS           = int(os.environ.get("VLLM_MAX_NUM_SEQS", "4"))

# (chunk-based retrieval constants are defined below near the chunking config)
# Top-chunk BM25 score below this -> off-corpus (L4). Calibrated from the
# score distribution on chunk-level BM25: L4 max=22.7, L5 min=21.4,
# answerable mostly 22+. 20 catches 14/16 L4 while keeping all 34 L5 and
# nearly all answerable. Used ONLY to split L4 from L5 once the model
# already returned UNANSWERABLE — it does NOT gate context provision.
OOC_BM25_THRESHOLD   = float(os.environ.get("OOC_BM25_THRESHOLD", "20.0"))

UNANSWERABLE_TOKEN = "UNANSWERABLE"

SYSTEM_PROMPT = (
    "You answer questions about the fictional Clairos corpus using ONLY the provided context.\n"
    "FORMAT RULES — your answer is scored against a short reference answer by an "
    "automated equivalence classifier that truncates your response to 64 tokens. "
    "Follow these rules exactly:\n"
    "1. Output ONLY the answer. No preamble, no explanation, no restating the question, no quotes, "
    "no trailing parenthetical breakdowns or math.\n"
    "2. Be minimal but COMPLETE: give the answer in the most direct form possible, but ALWAYS "
    "include the noun/unit being counted or measured. 'How many vessels?' -> '74 vessels' "
    "(not '74'). 'How far?' -> '47 km' (not '47'). Drop only true filler — no preamble, "
    "no explanation, no context the question did not ask for.\n"
    "3. COMPOUND QUESTIONS: if the question contains 'between X and Y', 'by how many', "
    "'ratio', 'percentage', 'difference', 'gap', or asks for two or more facts joined by 'and', "
    "your answer MUST include EVERY part separated by commas or semicolons. "
    "Giving only one side counts as wrong.\n"
    "4. NOTATION: copy the context's exact form. Years end in 'PCE' if the context does. "
    "Currency is 'Phi Credits' (not '$' or 'USD'). Units use the form in the context "
    "('km' if context says 'km', 'kilometers' if it says 'kilometers'). "
    "Use digits if the context uses digits ('5,000' not 'five thousand').\n"
    "5. If the answer is not in the context, OR the question's premise contradicts the context, "
    "OR no context is provided, output exactly one word: UNANSWERABLE\n"
    "   Do NOT explain why. Do NOT say 'Not applicable' or 'There is no...'. Just: UNANSWERABLE"
)

# ===================================================================
# Output cleaning — mirrors eval_vllm.py
# ===================================================================
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
PREAMBLE_RES = [re.compile(p, re.IGNORECASE) for p in [
    r"^based on the (provided )?context,?\s*",
    r"^according to the (provided )?context,?\s*",
    r"^the answer is[:\s]*",
    r"^answer[:\s]*",
]]
UNANSWERABLE_LEAK_RES = [re.compile(p, re.IGNORECASE) for p in [
    r"^not applicable\b",
    r"^there (is|are) no\b",
    r"^the (given|provided) (context|text|information) (does not|doesn'?t)\b",
    r"^this (question )?(cannot|can'?t) be answered\b",
    r"^no .* (is|are) mentioned\b",
    r"^none(;| of| was|;)",
]]

TRAILING_MATH_PAREN_RE = re.compile(
    r"\s*\((?:[^()]*?"
    r"(?:=|×|x|/|-|\+|difference|total|approximately|approx|threshold|"
    r"while|i\.e\.|namely|calculated|equals?|"
    r"divided|minus|plus|subtracted|subtract|multiplied|multiply|times)"
    r"[^()]*?)\)[.,;!?]*\s*$",
    re.IGNORECASE,
)


def clean_output(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    for pat in PREAMBLE_RES:
        text = pat.sub("", text, count=1)
    text = text.strip().strip('"').strip("'").strip()
    text = TRAILING_MATH_PAREN_RE.sub("", text).strip()
    for pat in UNANSWERABLE_LEAK_RES:
        if pat.match(text.lstrip()):
            return UNANSWERABLE_TOKEN
    return text


# ===================================================================
# Retrieval — BM25 over chunked text with stopword filtering.
# Approach mirrors a reference implementation that hit 97% retrieval:
#   * Sentence-aware chunking (150-word chunks, 30-word overlap)
#   * Lowercase + non-alphanumeric stripped + stopword + single-char drop
#   * BM25 indexes chunks; doc-level scores = max over the doc's chunks
#   * Top-K candidate chunks -> derive top-3 docs -> keep top chunks
#     from those docs for the prompt
# ===================================================================
# Common English stopwords — inlined to avoid the nltk download step.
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
_NONALNUM   = re.compile(r"[^a-z0-9\s]")

# Chunking config — see reference implementation. 150 words / 30 overlap is
# small enough that an answer rarely spans two chunks, but big enough to
# carry useful local context.
CHUNK_SIZE     = 150
CHUNK_OVERLAP  = 30
TOP_K_CHUNKS   = 5      # chunks passed to the LLM in the prompt
TOP_K_CANDIDATES = 20   # candidates considered before doc-level filtering
TOP_K_DOCS     = 3      # how many doc IDs we return as "documents"


def tokenize(text: str) -> list[str]:
    """Aggressive tokenisation: lowercase, strip punctuation, drop stopwords
    and single-character tokens. Falls back to raw split for very short or
    all-stopword strings so BM25 always has *something* to score."""
    cleaned = _NONALNUM.sub(" ", text.lower())
    toks = [t for t in cleaned.split() if t and t not in _STOP and len(t) > 1]
    return toks or cleaned.split()


def chunk_text(text: str) -> list[str]:
    """Sentence-aware sliding window: roughly CHUNK_SIZE words per chunk
    with CHUNK_OVERLAP words of carry-over from the previous chunk."""
    sentences = [s for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
    chunks, buf, buf_len = [], [], 0
    for sent in sentences:
        wlen = len(sent.split())
        if buf_len + wlen > CHUNK_SIZE and buf:
            chunks.append(" ".join(buf))
            # Build overlap from the tail of the previous buffer.
            overlap, olen = [], 0
            for s in reversed(buf):
                sw = len(s.split())
                if olen + sw <= CHUNK_OVERLAP:
                    overlap.insert(0, s)
                    olen += sw
                else:
                    break
            buf, buf_len = overlap + [sent], olen + wlen
        else:
            buf.append(sent)
            buf_len += wlen
    if buf:
        chunks.append(" ".join(buf))
    return chunks


_TEXT_KEYS = ("document", "text", "content", "body", "doc", "data")
_ID_KEYS   = ("id", "doc_id", "name", "key", "document_id")


def normalise_doc(d: dict) -> tuple[str, str]:
    """Return (doc_id, text) tolerating multiple input schemas. The test
    harness sends {"id": ..., "document": ...}, so we accept "document"
    among the text keys."""
    doc_id = next((d[k] for k in _ID_KEYS if k in d), None)
    text   = next((d[k] for k in _TEXT_KEYS if k in d), None)
    if doc_id is None:
        # Last-resort id detection
        for k, v in d.items():
            if k not in _TEXT_KEYS and isinstance(v, str):
                doc_id = v
                break
    if doc_id is None:
        raise ValueError(f"Could not find doc id in keys {list(d.keys())}")
    if text is None:
        raise ValueError(f"Could not find doc text in keys {list(d.keys())}")
    return str(doc_id), str(text)


# ===================================================================
# Manager
# ===================================================================
class NLPManager:
    loaded = False

    def __init__(self) -> None:
        use_adapter = USE_ADAPTER and ADAPTER_DIR.exists()
        logger.info("Loading vLLM base=%s use_adapter=%s", BASE_MODEL, use_adapter)
        if USE_ADAPTER and not ADAPTER_DIR.exists():
            logger.warning("USE_ADAPTER set but %s missing — running base only", ADAPTER_DIR)

        # Capture graphs for the batch sizes we expect (server batches to 4).
        compilation_config = {"cudagraph_capture_sizes": [1, 2, 4]}

        self.llm = LLM(
            model=BASE_MODEL,
            dtype="float16",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEM_UTIL,
            max_num_seqs=MAX_NUM_SEQS,
            enable_lora=use_adapter,
            max_lora_rank=MAX_LORA_RANK,
            trust_remote_code=False,
            enforce_eager=False,           # CUDA graphs on — faster decode
            swap_space=0,                  # no CPU swap
            compilation_config=compilation_config,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling = SamplingParams(
            temperature=0.0,
            max_tokens=GEN_MAX_NEW_TOKENS,
            repetition_penalty=1.1,
        )
        self.lora_req = (
            LoRARequest("qlora", 1, str(ADAPTER_DIR)) if use_adapter else None
        )

        # Detect whether the chat template accepts `enable_thinking`
        # (Qwen3 family). If so we pass enable_thinking=False to suppress
        # the <think> blocks that would blow the 64-token answer budget.
        self.supports_thinking_flag = self._detect_thinking_flag()
        if self.supports_thinking_flag:
            logger.info("Chat template supports enable_thinking — disabling it.")

        # Populated by load_corpus — chunk-level index
        self.chunks: list[str]      = []       # chunk text
        self.chunk_doc_ids: list[str] = []     # doc id per chunk
        self.chunk_tok_lens: list[int] = []    # cached token length per chunk
        self.bm25: BM25Okapi | None = None
        logger.info("vLLM ready.")

    def _detect_thinking_flag(self) -> bool:
        """Return True if the tokenizer's chat template accepts the
        `enable_thinking` kwarg (Qwen3 family)."""
        probe = [{"role": "user", "content": "x"}]
        try:
            self.tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
            return True
        except TypeError:
            return False

    def _apply_template(self, messages: list[dict]) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self.supports_thinking_flag:
            kwargs["enable_thinking"] = False
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    # ------------------------------------------------------------------
    # Corpus — chunk all docs, then BM25 over chunks
    # ------------------------------------------------------------------
    def load_corpus(self, documents: list[dict]) -> None:
        logger.info("Chunking %d documents ...", len(documents))
        chunks, chunk_doc_ids = [], []
        for d in documents:
            doc_id, text = normalise_doc(d)
            for c in chunk_text(text):
                chunks.append(c)
                chunk_doc_ids.append(doc_id)
        if not chunks:
            sample = documents[0] if documents else {}
            raise ValueError(
                f"All {len(documents)} documents produced 0 chunks. "
                f"Likely schema mismatch — sample keys: {list(sample.keys())}. "
                f"Expected one of {_TEXT_KEYS} for the text field."
            )

        tokenised = [tokenize(c) for c in chunks]
        n_nonempty = sum(1 for toks in tokenised if toks)
        if n_nonempty == 0:
            raise ValueError("All chunks tokenised to empty — corpus is unusable.")

        self.chunks         = chunks
        self.chunk_doc_ids  = chunk_doc_ids
        # Cache token lengths so prompt-budget arithmetic is fast.
        self.chunk_tok_lens = [
            len(self.tokenizer(c, add_special_tokens=False)["input_ids"])
            for c in chunks
        ]
        self.bm25 = BM25Okapi(tokenised)
        self.loaded = True
        logger.info("Corpus indexed: %d chunks across %d unique docs.",
                    len(chunks), len(set(chunk_doc_ids)))

    # ------------------------------------------------------------------
    # Retrieval — chunk-level BM25, aggregate to doc level for return
    # ------------------------------------------------------------------
    def retrieve(self, question: str) -> tuple[list[int], list[str], float]:
        """Returns (chunk_indices_for_prompt, top_doc_ids, top_chunk_score).

        Algorithm:
          1. Score all chunks with BM25.
          2. Take the top-K candidate chunks (TOP_K_CANDIDATES).
          3. For each candidate's parent doc, keep its best chunk score.
          4. Pick top-K_DOCS docs by that doc-level score.
          5. From the *globally ranked* chunk list, keep chunks whose
             parent is in top docs, take the first TOP_K_CHUNKS.
        """
        if self.bm25 is None or not self.chunks:
            return [], [], float("-inf")
        q_tokens = tokenize(question)
        if not q_tokens:
            return [], [], float("-inf")

        scores = self.bm25.get_scores(q_tokens)
        if len(scores) == 0:
            return [], [], float("-inf")
        top_score = float(scores.max())

        # Global chunk ranking (descending score)
        all_ranked = sorted(range(len(scores)),
                            key=lambda i: scores[i], reverse=True)

        # Aggregate to doc-level using top candidates only
        doc_best: dict[str, float] = {}
        for idx in all_ranked[:TOP_K_CANDIDATES]:
            did = self.chunk_doc_ids[idx]
            s   = float(scores[idx])
            if did not in doc_best or s > doc_best[did]:
                doc_best[did] = s

        top_docs = sorted(doc_best, key=doc_best.__getitem__, reverse=True)[:TOP_K_DOCS]
        top_docs_set = set(top_docs)

        # From the global ranking, keep chunks whose parent is a top doc
        filtered = [i for i in all_ranked if self.chunk_doc_ids[i] in top_docs_set]
        chunk_ids = filtered[:TOP_K_CHUNKS]

        return chunk_ids, top_docs, top_score

    # ------------------------------------------------------------------
    # Prompt construction — uses chunks (not full docs)
    # ------------------------------------------------------------------
    def _build_prompt(self, question: str, chunk_ids: list[int]) -> str:
        # Stuff chunks into the context budget greedily, in their BM25 rank order.
        budget = MAX_INPUT_TOKENS - PROMPT_OVERHEAD_TOKENS
        kept, used = [], 0
        for idx in chunk_ids:
            tlen = self.chunk_tok_lens[idx]
            if used + tlen > budget:
                break
            kept.append(f"[{self.chunk_doc_ids[idx]}]\n{self.chunks[idx]}")
            used += tlen
        context = "\n\n".join(kept)

        user = (
            f"Context:\n{context}\n\nQuestion: {question}"
            if context else f"Question: {question}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user},
        ]
        prompt = self._apply_template(messages)
        # Defensive hard-clip
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_INPUT_TOKENS:
            prompt = self.tokenizer.decode(ids[:MAX_INPUT_TOKENS],
                                           skip_special_tokens=False)
        return prompt

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def qa(self, question: str) -> dict[str, list[str] | str]:
        """Single-question convenience wrapper around qa_batch()."""
        return self.qa_batch([question])[0]

    def qa_batch(self, questions: list[str]) -> list[dict[str, list[str] | str]]:
        """Batched QA — one vLLM call for all questions in the batch.

        ~3-4x faster than serial qa() when the server hands us a batch
        because vLLM can parallelise across sequences.
        """
        if not questions:
            return []

        # Per-question: retrieve + build prompt + remember context info.
        prompts        = []
        retrieved_ids  = []   # doc IDs (for response)
        out_of_corpus  = []
        for q in questions:
            chunk_ids, top_docs, top_score = self.retrieve(q)
            # ALWAYS provide the retrieved context — even a low BM25 score
            # is our best guess, and answerable Qs with low scores still
            # need it. `ooc` is used ONLY to split L4 (off-corpus -> [])
            # from L5 (false premise -> docs) when the model says
            # UNANSWERABLE; it must NOT suppress context.
            prompts.append(self._build_prompt(q, chunk_ids))
            retrieved_ids.append(top_docs)
            out_of_corpus.append(top_score < OOC_BM25_THRESHOLD or not chunk_ids)

        # Single batched vLLM call.
        outputs = self.llm.generate(
            prompts, self.sampling, lora_request=self.lora_req
        )

        # Outputs aren't guaranteed order-stable in older vLLM; sort by
        # request_id index just in case.
        outputs = sorted(outputs, key=lambda o: int(o.request_id) if str(o.request_id).isdigit() else 0)

        results = []
        for raw_out, docs_for_q, ooc in zip(outputs, retrieved_ids, out_of_corpus):
            raw          = raw_out.outputs[0].text
            ans          = clean_output(raw)
            unanswerable = ans.strip().upper() == UNANSWERABLE_TOKEN
            if unanswerable:
                if ooc:
                    results.append({"documents": [], "answer": ""})
                else:
                    results.append({"documents": docs_for_q, "answer": ""})
            else:
                results.append({"documents": docs_for_q, "answer": ans})
        return results
