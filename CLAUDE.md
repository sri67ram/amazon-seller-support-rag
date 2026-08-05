# CLAUDE.md — Amazon Marketplace Seller Support Assistant (Capstone)

## What this project is

An **evaluation-driven** RAG chatbot answering third-party Amazon seller questions about
fees, account rules, and code of conduct. Grounded only in the documents in `data/raw/`.

**This is NOT a buyer-facing shopping/order-status bot.** The seller-vs-buyer scope
boundary is the specific skill being graded for this group.

## Grading weights — read before proposing any work

| Component | Weight |
|---|---|
| Evaluation rigor (8 ablation tables, real numbers, justified winners) | **40%** |
| Correctness on the 5 acceptance tests incl. scope boundary | 30% |
| End-to-end RAGAS + DeepEval on final pipeline | 20% |
| Code quality / app usability | 10% |

A chatbot that "just works" with no evaluation evidence **caps at 30%**.
Therefore: the evaluation harness is the primary deliverable. The chatbot is secondary.

Deadline is 2 days. Prefer the *minimum viable* version of every stage (2 alternatives,
not 4) over doing three stages beautifully and leaving five empty.
**Empty tables score zero.**

## Source of truth documents

- `docs/EVALUATION_METHODOLOGY.md` — the mandatory 8-stage methodology
- `docs/REQUIREMENT.md` — this group's brief
- Read both before proposing architecture changes.

## Data

| File | Type | Role |
|---|---|---|
| `Amazon_Business_Solutions_Agreement.pdf` (45pp) | PDF | Fees, IP rights, termination |
| `Amazon_Seller_Code_of_Conduct.pdf` (8pp) | PDF | Reviews, feedback, messaging rules |
| `Amazon_Selling_Policies_and_Code_of_Conduct.pdf` (3pp) | PDF | Fee schedule, policy summary |
| `Amazon_Financial_Data_XBRL.xml` + `_Labels_XBRL.xml` | XML | SEC 10-K facts |

**Do NOT embed the XBRL as text.** Parse it into a structured fact table
(concept → value → period → unit, joined to the labels file) and route financial
questions to it. Embedding raw XBRL tags produces garbage retrieval.

**Do NOT pull in the BrownBox parquet** from `_excluded_out_of_scope/` — different
company, different audience.

## Architecture rules

- **Ablation is greedy sequential**, one factor at a time, freezing the winner before
  moving to the next stage. NOT a grid search. ~20 total runs.
- **Baseline config** (everything else held constant): PyMuPDF, recursive 500/50,
  `all-MiniLM-L6-v2`, Chroma, dense-only, no rerank, gpt-4o-mini.
- **Freeze order:** parsing → chunking → embedding → vector DB → retrieval mode →
  hybrid merge → reranking → LLM.
- **Cache everything to disk** keyed by a hash of the relevant config fields.
  Parsing, chunking, embeddings, and LLM responses. Re-runs must be near-free.
- Every run appends one row to `results/ablations.csv` with the full config on the row.
  **Never overwrite that file.**

## Ground truth labelling — critical

Ground truth is a **verbatim gold text span** (document + page + distinctive sentence),
NOT a chunk index. Chunk boundaries change at every parsing and chunking config, so
chunk IDs would invalidate all downstream tables.

A retrieved chunk is a hit if it *contains* the first ~120 chars of the normalised gold
span. Truncate before matching — chunk boundaries cut long sentences in half and a strict
full-string match reports false misses that look like retrieval failures.

## Metrics

- **R@1, R@3** — binary hit on gold span, averaged over eval set
- **MRR@10** — `1 / rank_of_first_hit`, 0 if not in top 10
- **NDCG@3** — requires *graded* relevance 0–3, not binary.
  Rubric: 3 = contains gold span; 2 = same clause/section, partially answers;
  1 = same document, topically adjacent; 0 = irrelevant.
  Auto-assign 3 and 1; hand-grade the 2s only for the final chosen config.
- **Generation:** RAGAS (faithfulness, answer relevancy, context precision/recall)
  + DeepEval (hallucination, G-Eval) as a second judge.

**Noise floor:** at n=20, standard error on R@3 ≈ 0.09. Gaps under ~0.15 are not
significant. When candidates land inside the noise floor, pick on operational grounds
(speed, simplicity, persistence) and say so explicitly in the report.

## Hard rules for Claude Code

1. **Never fabricate a metric.** If a run fails or is skipped, write
   `NOT RUN — reason` in the table. Do not fill plausible-looking numbers. Ever.
2. **Never generate the eval questions.** The 20+ questions and gold spans in
   `eval/eval_set.json` are hand-written by the student against the real PDFs.
   You may validate their format and check that gold spans actually appear in the
   parsed text, but do not invent questions or spans.
3. Out-of-scope acceptance tests live in `eval/acceptance_tests.json`, separate from
   the retrieval eval set. They have no gold span and are scored on refusal behaviour.
   Never mix them into retrieval metrics.
4. Scope guardrail is a **routing** problem, not a prompting problem. Classify the query
   first (seller_in_scope / buyer / other_platform / structured_financial), then retrieve
   or refuse. A prompt-only guardrail leaks — retrieval will happily return BSA text for
   "where's my order".
5. Every answer the bot gives must cite its source document. No citation, no answer.
6. OpenAI only (Gemini free-tier quota exhausted; no billing added). Cache every LLM
   response to disk keyed by (model, sha256(prompt)). Use a hard spend cap with
   auto-recharge disabled. Point RAGAS *and* DeepEval at the same judge model
   (gpt-4o-mini) so the cross-check measures metric disagreement, not model
   disagreement — both libraries default to OpenAI, so no custom model wrapper
   is needed.

## Environment

- Windows + Git Bash (MINGW64), conda env `ecomrag`, Python 3.10
- `pip install --break-system-packages` is NOT needed here (conda env)
- Never commit: `.env`, `cache/`, `chroma_db/`, `*.faiss`, `data/parsed/`

## Repo layout

```
data/raw/          # source PDFs + XML (committed)
data/parsed/       # parser output, gitignored
eval/              # eval_set.json, acceptance_tests.json  (hand-written, do not modify)
src/               # parsers, chunkers, index, retrieval, metrics, harness
results/           # ablations.csv, ragas_scores.json (append-only)
app/               # Streamlit UI
report/            # evaluation report + PPT
cache/             # gitignored
```

## Style

- Type hints on public functions. Dataclasses for config.
- No notebook-only code in `src/` — notebooks import from `src/`.
- Prefer small pure functions that are unit-testable over one long script.
