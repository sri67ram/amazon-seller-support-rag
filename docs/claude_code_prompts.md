# Claude Code Prompt Playbook — 2-Day Capstone Build

Run these in order. One prompt per session-ish. Verify the output of each before moving on.
Anything marked **[YOU]** is manual work Claude Code must not do for you.

---

## Session 0 — Orient it (do this first, always)

```
Read EVALUATION_METHODOLOGY.md and 02_ecommerce/REQUIREMENT.md in this repo,
plus CLAUDE.md in the root. Then tell me back:
1. The 8 ablation stages and what's compared at each
2. The grading weights
3. What you understand the seller-vs-buyer scope boundary to be
Do not write any code yet.
```

**Why:** confirms it read the real spec rather than pattern-matching a generic RAG build.
If its summary is wrong, correct it now — everything downstream inherits the error.

---

## Session 1 — Scaffold + parsing (Day 1, ~1 hr)

```
Set up the repo layout described in CLAUDE.md, plus a .gitignore covering
.env, cache/, chroma_db/, *.faiss, data/parsed/, __pycache__, .ipynb_checkpoints.

Then write src/parsers.py with three functions — parse_pypdf, parse_pdfplumber,
parse_pymupdf — each taking a PDF path and returning
List[{"page": int, "text": str}].

Add a clean_text_pct(pages) function implementing this definition: a page is clean
if it yields >100 chars AND the ratio of alphanumeric-plus-whitespace characters
exceeds 0.85. Document that definition in a docstring — it goes in the report.

Add a CLI that parses every PDF in data/raw with all three parsers, writes JSON to
data/parsed/{parser}__{stem}.json, and prints a clean-text-% table.
```

**Verify:** open two or three parsed JSON files and actually read the text. Legal PDFs
produce ligature garbage (`ﬁ`, `ﬀ`) and dropped spaces. If the text is mangled, your
gold spans won't match anything later.

---

## Session 2 — Metrics module (Day 1, ~45 min)

```
Write src/metrics.py implementing:

- normalise(s): lowercase, collapse whitespace
- is_hit(chunk_text, gold_span): True if the first 120 chars of the normalised
  gold span appear in the normalised chunk text
- recall_at_k(ranked_chunks, gold_span, k)
- mrr_at_10(ranked_chunks, gold_span)
- ndcg_at_3(grades) where grades is a list of ints 0-3
- aggregate(rows) -> dict of mean R@1, R@3, MRR@10, NDCG@3

Then write tests/test_metrics.py with hand-computed expected values:
- gold span at rank 2 of 3 -> R@1=0, R@3=1, MRR@10=0.5
- gold span not present -> all zeros
- grades [2,3,0] -> NDCG@3 = 0.913 (to 3dp)
Run the tests and show me the output.
```

**Verify:** the tests must pass on the first honest run. If the metrics are subtly wrong,
all eight tables are wrong and the 40% evaporates. This is the single most important
20 minutes of the project.

---

## **[YOU]** — Write the eval set (Day 1, 5 hrs, cannot be delegated)

Read the parsed text of all three PDFs. Write 20–25 questions into
`eval/eval_set.json`, one object each:

```json
{
  "id": "q001",
  "question": "Under what conditions can Amazon suspend my seller account?",
  "query_type": "semantic",
  "gold_doc": "Amazon_Business_Solutions_Agreement.pdf",
  "gold_page": 12,
  "gold_span": "verbatim sentence copied from the parsed page text",
  "ideal_answer": "One-sentence answer, used for RAGAS scoring.",
  "route": "documents"
}
```

Rules:
- Roughly half `"query_type": "keyword"`, half `"semantic"` — Stage 5 requires the breakout
- Cover all three PDFs; minimum 3–4 questions on the 8-page and 3-page docs
- One question with `"route": "structured"` for the XBRL financial fact
- Copy gold spans **verbatim from the parsed output**, not from the PDF viewer
- Put the 5 acceptance tests (including the 2 refusals) in `eval/acceptance_tests.json`, separate file

Then have Claude Code validate it:

```
Write and run a script that loads eval/eval_set.json, checks every gold_span
actually appears in the corresponding parsed page text (using the PyMuPDF output),
and reports any that don't match. Do not modify the eval set — just report.
```

---

## Session 3 — The harness (Day 1 evening, ~2 hrs)

```
Write src/harness.py:

@dataclass Config with fields: parser, chunker, chunk_size, overlap, embed_model,
vector_db, mode (dense|sparse|hybrid), merge (rrf|weighted), alpha, rerank (bool),
top_k, llm.

Implement, each cached to cache/ by a hash of only the config fields it depends on:
- build_chunks(cfg) -> List[{"text", "doc", "page", "chunk_id"}]
  supporting fixed-size-with-overlap and recursive/sentence-aware
- build_index(cfg, chunks) supporting Chroma and FAISS.
  IMPORTANT: normalise embeddings at add time and use FAISS IndexFlatIP so the two
  DBs are genuinely comparable. If R@3 differs materially between them, that's a bug.
- retrieve(index, query, cfg) supporting dense, BM25 sparse, and hybrid.
  Hybrid merge: RRF (k=60) and weighted linear on normalised scores.
  Optional cross-encoder/ms-marco-MiniLM-L-6-v2 rerank on top-20 down to top_k.
- run(cfg, eval_set) -> dict: full metrics row including per-query-type R@3 breakout
  and mean retrieval latency, appended to results/ablations.csv with the full config.

results/ablations.csv is append-only. Never overwrite it.
Add a __main__ that runs the baseline config from CLAUDE.md and prints the row.
```

**Verify:** run the baseline once. If R@3 is near zero, the gold-span matching is broken
— fix that before running 20 configs.

---

## Session 4 — Run the ablations (Day 1 late / Day 2 early, ~2 hrs mostly waiting)

```
Write scripts/run_ablations.py that executes the greedy sequential ablation in the
freeze order from CLAUDE.md. After each stage, print the table for that stage and the
winning row, then carry that winner into the next stage's fixed config.

Given the 2-day deadline, use the minimum per stage:
- Parsing: pypdf vs PyMuPDF
- Chunking: fixed-500-0, fixed-500-50, recursive-500-50, recursive-800-100
- Embedding: all-MiniLM-L6-v2 vs bge-small-en-v1.5
- Vector DB: Chroma vs FAISS
- Retrieval: dense vs sparse vs hybrid (with keyword/semantic breakout)
- Merge: RRF vs weighted at alpha 0.3, 0.5, 0.7
- Rerank: off vs cross-encoder

Apply a noise floor of 0.15 on R@3: when the top two candidates are within it, flag
the stage as "within noise — decided on operational grounds" and pick the simpler/faster
option. Print that flag in the output.
```

---

## Session 5 — Stage 8 + end-to-end scoring (Day 2 morning, ~2 hrs)

```
With retrieval frozen to the winning config, write scripts/run_generation_eval.py:
- Compare Gemini 2.0 Flash vs a Groq-hosted Llama for generation
- Score with RAGAS (faithfulness, answer relevancy, context precision, context recall)
  and DeepEval (hallucination, G-Eval)
- Configure BOTH judges to use the same Gemini model. DeepEval defaults to OpenAI —
  override it with a custom model wrapper.
- Cache every LLM response to cache/llm/ keyed by (model, sha256(prompt)) so re-runs
  are free. Free-tier rate limits are unforgiving.
- Write results/generation_eval.json and print the Stage 8 table
```

---

## Session 6 — App + guardrails (Day 2 afternoon, ~2 hrs)

```
Write app/streamlit_app.py using the final frozen config.

Guardrail is a routing step, NOT a prompt instruction. Before retrieval, classify the
query into: seller_in_scope | buyer_question | other_platform | structured_financial.
- buyer_question -> refuse, explain this assistant serves sellers not retail customers
- other_platform -> refuse, out of scope
- structured_financial -> answer from the XBRL fact table
- seller_in_scope -> RAG path

Every RAG answer must display its source document and page. If no chunk clears the
score threshold, say the answer isn't in the provided documents rather than guessing.

Show retrieved chunks in an expander for transparency.
Then write scripts/run_acceptance_tests.py that runs the 5 tests from
eval/acceptance_tests.json and prints a pass/fail table.
```

---

## Session 7 — Report + deck (Day 2 evening, ~2 hrs)

```
Read results/ablations.csv and results/generation_eval.json. Generate
report/EVALUATION_REPORT.md containing:

1. The baseline configuration paragraph (what was held constant and why)
2. All 8 ablation tables with the real measured numbers from the CSV
3. A winner-justification sentence per stage citing the actual numbers
4. The final chosen configuration with a synthesis paragraph citing every table
5. End-to-end RAGAS + DeepEval headline scores
6. Acceptance test results table
7. "What we'd try next": (a) greedy sequential ablation finds a local optimum —
   the best chunker under MiniLM isn't necessarily best under bge-small;
   (b) at n=20 the standard error on R@3 is ~0.09, so sub-0.15 gaps are noise;
   (c) one concrete next failure mode to hunt.

Use ONLY numbers present in the results files. Any stage that wasn't run must say
"NOT RUN" — do not interpolate or estimate.
```

Then the deck:

```
Write scripts/make_deck.py using python-pptx to generate report/capstone.pptx from
the same results files. ~12 slides:
1 Title  2 Business problem + seller-vs-buyer scope  3 Architecture diagram
4 Evaluation-driven methodology (why 40% of grade)  5 The eval set + gold-span labelling
6-9 Ablation stages, table per slide, winning row highlighted
10 Final config + synthesis  11 RAGAS/DeepEval + acceptance tests  12 What we'd try next

Make slide 8 the Stage 5 keyword-vs-semantic breakout — it's the strongest evidence
that we measured rather than assumed.
```

---

## Daily hygiene

```bash
git checkout main && git fetch upstream && git merge upstream/main
git checkout <your-branch> && git merge main
# ... work ...
git add . && git commit -m "..." && git push origin <your-branch>
```

---

## The two things that will sink this project

1. **Fabricated numbers.** If Claude Code fills a table because a run failed, you cannot
   answer questions about it in review, and trainers spot suspiciously round numbers.
   `NOT RUN — ran out of time` scores better than a fake row and keeps the project
   usable as an interview artifact.
2. **Untested metrics.** Session 2's tests are not optional. Wrong metrics means all
   eight tables are wrong, which is the entire 40%.
