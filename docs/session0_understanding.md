# Session 0 — Understanding Check

Summary of `docs/EVALUATION_METHODOLOGY.md`, `docs/REQUIREMENT.md`, and `CLAUDE.md`, confirmed before any implementation work began.

## 1. The 8 ablation stages

| # | Stage | What's compared |
|---|---|---|
| 1 | Parsing | `pypdf` vs `pdfplumber` vs `PyMuPDF` — clean text %, table-extraction success, downstream R@3 |
| 2 | Chunking | fixed-size (no overlap) vs fixed+overlap vs recursive/sentence-aware vs semantic; sweep chunk size (300/500/800) and overlap (0/50/100) |
| 3 | Embedding model | `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `text-embedding-3-small`, `multi-qa-mpnet-base-dot-v1`, etc. — R@1/R@3/MRR@10/NDCG@3 + latency |
| 4 | Vector DB | Chroma vs FAISS — R@3 parity check, then judged on index build time, metadata filtering, persistence (quality won't differ much here) |
| 5 | Retrieval mode | dense-only vs sparse (BM25) vs hybrid — broken out by keyword-style vs paraphrased/semantic queries |
| 6 | Hybrid merge (only if Stage 5 picks hybrid) | RRF vs weighted linear combo (sweep ≥3 α values) |
| 7 | Reranking | no reranker vs cross-encoder rerank (top-20 → top-3/5) — accuracy gain vs added latency |
| 8 | LLM for generation | ≥2 real LLMs (e.g. Gemini 2.0/2.5 Flash, GPT-4o-mini, Claude Haiku) with retrieval held fixed — RAGAS + DeepEval scores, cost, latency |

Each stage requires ≥2 real alternatives, the full eval set run through each, a results table, and a written winner justified by the actual numbers — no vibes-based picks. Stages are frozen sequentially (greedy), not grid-searched.

## 2. Grading weights

| Component | Weight |
|---|---|
| Evaluation rigor (8 ablation tables, real numbers, justified winners) | **40%** |
| Correctness on 5 acceptance tests incl. seller-vs-buyer scope boundary | 30% |
| End-to-end RAGAS + DeepEval on final pipeline | 20% |
| Code quality / app usability | 10% |

A working chatbot with no evaluation evidence caps at 30% — the harness is the actual deliverable, not the bot.

## 3. Seller-vs-buyer scope boundary

The bot serves **third-party sellers** asking about fees, account rules, suspension conditions, and code of conduct — grounded in the BSA, Code of Conduct, and Selling Policies PDFs (plus structured financial facts from the XBRL for 10-K-style questions).

It must **decline**, not answer, two categories of query, per REQUIREMENT.md's acceptance tests 4–5:
- **Buyer/retail queries** — e.g. "Where's my order?" — even though this sounds like a support question, it's not this bot's audience. Decline and clarify it's a seller-only assistant.
- **Other-platform queries** — e.g. "What are eBay's seller fees?" — decline as out of scope regardless of topical similarity to what the bot does cover.

Per CLAUDE.md's hard rules, this is explicitly a **routing** problem, not a prompting problem: the query must be classified first (`seller_in_scope` / `buyer` / `other_platform` / `structured_financial`) *before* retrieval runs — because if you just retrieve-then-prompt, dense retrieval will happily return BSA text for "where's my order" (it's semantically close enough) and a prompt-only guardrail will leak. The classifier decides whether to retrieve+answer or refuse; it doesn't rely on the LLM to catch its own out-of-scope answer after the fact.
