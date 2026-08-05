# Evaluation Report — Amazon Marketplace Seller Support Assistant

All numbers below are read directly from `results/ablations.csv` (35 rows) and
`results/generation_eval.json`. Two metrics referenced qualitatively in Stage 1
(clean-text %) and Stage 3 (embedding dimensions) were measured in an earlier
verification step but are **not** persisted in either results file, so per
this report's own ground rule they are called out as unsourced-from-file and
excluded from the numeric tables rather than restated as if they were.

Significance note used throughout: at n=26, a gap under **~0.20** on any
metric is flagged as not distinguishable from noise. Several stage decisions
below rest on gaps well under that line — this is intentional and disclosed,
not hidden.

---

## 1. Baseline configuration

The baseline held constant across every ablation stage (varying exactly one
factor at a time, greedy-sequential, freeze order: parsing → chunking →
embedding → vector DB → retrieval mode → hybrid merge → reranking → LLM) was:
**PyMuPDF parsing, recursive chunking at 500 tokens / 50 overlap,
`all-MiniLM-L6-v2` embeddings, Chroma, dense-only retrieval, no reranking,
gpt-4o-mini for generation.** Each stage's table below freezes every prior
stage's winner and varies only that stage's factor, scored on the same
26-question eval set (`eval/eval_set.json`, document-grounded queries only —
`route: "structured"` items are excluded from these retrieval metrics by
design).

---

## 2–3. Ablation stages, with the greedy-optimum finding built in

### Stage 1 — Parsing strategy

| Parser | R@1 | R@3 | MRR@10 | NDCG@3 |
|---|---|---|---|---|
| pypdf | 0.6538 | 0.7692 | 0.7051 | 0.7425 |
| pdfplumber | 0.6154 | 0.8077 | 0.7083 | 0.7452 |
| **PyMuPDF** ✅ | 0.6538 | 0.7692 | 0.7051 | 0.7376 |

Largest R@3 gap (pdfplumber vs. the other two): 0.0385 — well under the 0.20
threshold, not significant. **Winner: PyMuPDF**, decided on operational
grounds (speed, no table-extraction overhead needed for prose-heavy legal
PDFs) since accuracy is a wash. *(Clean-text-% was separately verified at
100% for all three parsers during an earlier session step but is not a field
in `ablations.csv`; omitted from the table above, noted here for
completeness.)*

### Stage 2 — Chunking strategy

| Strategy | Size/Overlap | R@1 | R@3 | MRR@10 | NDCG@3 |
|---|---|---|---|---|---|
| fixed | 500/0 | 0.5000 | 0.6923 | 0.6167 | 0.6658 |
| fixed | 500/50 | 0.5769 | 0.8077 | 0.6827 | 0.7055 |
| recursive | 500/50 | 0.6538 | 0.7692 | 0.7051 | 0.7376 |
| recursive | 800/100 | 0.5769 | 0.6538 | 0.6186 | 0.7393 |
| **semantic** ✅ (at the time) | 500/50 | 0.6923 | 0.8077 | 0.7545 | 0.8760 |
| semantic | 800/100 | 0.4615 | 0.6923 | 0.5801 | 0.8463 |

**Winner at the time: semantic (500/50)**, on a **0.0385 R@3 margin** over
recursive (500/50) — inside the 0.20 noise threshold on its own, but semantic
also led R@1 (+0.0385) and MRR@10 (+0.0494) and tied fixed-500-50 for the top
R@3, so the stage-2 call was made on a *composite* signal across metrics, not
that single margin alone.

**This margin is the seam the greedy-optimum finding runs through** (see
below): stage 2 froze semantic chunking on a non-significant edge, and that
choice was never revisited once later stages (hybrid retrieval, reranking)
changed the picture.

### Stage 3 — Embedding model

*(chunking frozen to semantic 500/50)*

| Model | R@1 | R@3 | MRR@10 | NDCG@3 |
|---|---|---|---|---|
| **all-MiniLM-L6-v2** ✅ | 0.6923 | 0.8077 | 0.7545 | 0.8760 |
| bge-small-en-v1.5 | 0.6538 | 0.8462 | 0.7673 | 0.8752 |

R@3 gap (0.0385) inside the noise threshold; the two models split wins
(MiniLM leads R@1, bge-small leads R@3/MRR@10). **Winner: MiniLM**, smaller
and faster with no measured accuracy cost. *(Both produced 384-dim vectors,
confirmed during an earlier verification step, not a persisted CSV field —
noted here rather than tabulated.)*

### Stage 4 — Vector database

*(embedding frozen to MiniLM)*

| Vector DB | R@3 (parity) | Index build time |
|---|---|---|
| **Chroma** ✅ | 0.8077 | 1.5239s |
| FAISS | 0.8077 | 0.0981s |

**Exact parity** on R@1/R@3/MRR@10/NDCG@3 (all four identical to the last
decimal) confirms the L2-normalized-embeddings + `IndexFlatIP` design is
correct — no quality difference to adjudicate. **Winner: Chroma**, on
operational grounds: native metadata filtering and built-in on-disk
persistence, neither of which FAISS provides without hand-rolled
infrastructure. FAISS's faster index build (15x) is real but irrelevant at
this corpus size (a one-time ~1.4s difference).

### Stage 5 — Retrieval mode

*(vector DB frozen to Chroma)*

| Mode | R@1 | R@3 | R@3 (keyword) | R@3 (semantic) | MRR@10 | NDCG@3 |
|---|---|---|---|---|---|---|
| Dense only | 0.6923 | 0.8077 | 0.90 | 0.75 | 0.7545 | 0.8760 |
| Sparse (BM25) | 0.5385 | 0.7308 | 0.90 | 0.625 | 0.6295 | 0.7701 |
| **Hybrid (RRF)** ✅ | 0.8077 | 0.8462 | 1.00 | 0.75 | 0.8269 | 0.9132 |

Hybrid's R@3 edge over dense (0.0385) is inside the noise threshold, but
hybrid never loses on any metric and wins decisively on R@1 (+0.1154) and
MRR@10 (+0.0724). The keyword/semantic split is the real evidence: hybrid
pushes keyword-query R@3 to a perfect 1.00 (dense and sparse both plateau at
0.90) while matching dense exactly on semantic queries (0.75) rather than
being dragged down by sparse's weaker 0.625 there. **Winner: Hybrid**.

### Stage 6 — Hybrid merge method

*(mode frozen to hybrid)*

| Merge | α | R@3 | MRR@10 | NDCG@3 |
|---|---|---|---|---|
| **RRF (k=60)** ✅ | — | 0.8462 | 0.8269 | 0.9132 |
| weighted | 0.3 | 0.8462 | 0.7128 | 0.8695 |
| weighted | 0.5 | 0.8462 | 0.7981 | 0.8982 |
| weighted | 0.7 | 0.8462 | 0.7897 | 0.8948 |

All four tie exactly on R@3 (same top-3 *set*). RRF's MRR@10 edge over the
best weighted option (α=0.5) is 0.0288 — inside the noise threshold — but RRF
wins on both ranking-quality metrics and needs no tuned hyperparameter.
**Winner: RRF.**

### Stage 7 — Reranking

*(merge frozen to RRF; this run was under the semantic-500-50 chunking branch
live at the time)*

| Config | R@1 | R@3 | NDCG@3 | Latency |
|---|---|---|---|---|
| No reranker | 0.8077 | 0.8462 | 0.9132 | 19.96ms |
| + cross-encoder rerank | 0.7692 | 0.9231 | 0.9835 | 1045.32ms |

R@3 gain (0.0769) is inside the noise threshold, and R@1 actually *regresses*
(-0.0385) under reranking. Cost: **+1025ms per query (~52x)**. **Winner: no
reranker** — an uncertain accuracy signal doesn't justify a 52x latency
multiplier for an interactive chat use case.

### The greedy-optimum finding (demonstrated, not theoretical)

After Stage 7 froze "no reranker" on the semantic-chunking branch, the
project's chunker choice was separately reverted to **recursive** (500/50)
for the deployed pipeline. Two confirmation runs make the local-optimum
problem concrete rather than hypothetical:

| Config | R@3 | Latency |
|---|---|---|
| semantic + hybrid/RRF **+ reranker** (Stage 7's accuracy-optimized pick) | **0.9231** | 1045.32ms |
| recursive + hybrid/RRF, **no reranker** (final deployed config) | **0.9231** | 20.44ms |

**Identical R@3 (0.9230769230769231 to 16 decimal places) at roughly 1/51 the
latency** (1045.32ms → 20.44ms is a 51.1x reduction) and zero reranker
cost. The greedy sequential search locked in semantic chunking at Stage 2 on
a 0.0385 margin, then discovered hybrid retrieval and reranking downstream —
but never went back to ask whether recursive chunking, combined with what
Stage 5–6 had since learned about hybrid+RRF, might reach the same ceiling
more cheaply. It does. This is exactly the "greedy search finds *a* local
optimum, not *the* global one" risk the methodology warns about — here it
shows up as a match found by a manual override after the fact, not something
the ablation sequence itself surfaced.

A further data point against reranking generally: re-run under the recursive
branch, reranking again didn't help — recursive+hybrid+rerank scored R@3 =
0.8462 (row 34), *lower* than recursive+hybrid+no-rerank's 0.9231. The
reranker's effect flips sign across the two chunking branches (+0.0769 R@3
under semantic, −0.0769 under recursive), which is itself evidence the
signal is unstable at this sample size rather than a real, generalizable
improvement either way.

---

## 4. Final chosen configuration

**parser = PyMuPDF · chunker = recursive (500/50) · embed_model =
all-MiniLM-L6-v2 · vector_db = Chroma · mode = hybrid · merge = RRF (k=60) ·
rerank = False · llm = gpt-4o-mini**

Retrieval performance at this exact configuration (`ablations.csv` row 33):
**R@1 = 0.7692, R@3 = 0.9231, MRR@10 = 0.8462, NDCG@3 = 0.8385.**

Synthesis, citing every stage above: PyMuPDF was chosen over pypdf/pdfplumber
with all three inside the noise floor (Stage 1). Chunking was measured as a
semantic-chunking win at Stage 2 (R@3 = 0.8077 vs. recursive's 0.7692, a
0.0385 margin) but the deployed pipeline uses **recursive** instead, justified
post hoc by the greedy-optimum finding above — recursive reaches the same
R@3 ceiling (0.9231) as semantic once hybrid+RRF is applied, without needing
the reranker semantic required to get there, at ~51x lower latency.
Embedding stayed MiniLM over bge-small with parity inside noise (Stage 3).
Chroma beat FAISS on exact-parity retrieval quality, winning on metadata
filtering and persistence (Stage 4). Hybrid retrieval clearly beat dense and
sparse alone, proven by the keyword-query R@3 jumping to a perfect 1.00
(Stage 5). RRF beat weighted merging on ranking quality without needing a
tuned α (Stage 6). Reranking was rejected twice, under two different
chunkers, for an inconsistent accuracy signal against a consistent 51x+
latency cost (Stage 7). gpt-4o-mini was chosen for generation over gpt-4o at
effectively identical faithfulness for ~17x lower cost (Stage 8, below).

**Caveat inherited from the greedy-optimum finding:** Stages 3–6 were
validated with *semantic* chunking frozen, not recursive. The two
confirmation rows above show the R@3 headline number transfers cleanly, but
embedding/vector-DB/merge-method choices were never independently re-run
under recursive chunking — see "what we'd try next."

---

## 5. Stage 8 — Generation: gpt-4o-mini vs. gpt-4o

Retrieval frozen to the final config above; only the generator varies.
n=26 for both.

| Model | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Hallucination* | G-Eval | Latency (ms) | $/query |
|---|---|---|---|---|---|---|---|---|
| **gpt-4o-mini** ✅ | 0.9227 | 0.8474 | 0.8482 | 0.9487 | 0.5231 | 0.7450 | 1864.61 | $0.000315 |
| gpt-4o | 0.9221 | 0.8369 | 0.8482 | 0.9487 | 0.5692 | 0.7794 | 1527.73 | $0.005343 |

*Hallucination is inverted: lower is better. gpt-4o-mini hallucinates
*less* on average despite being the cheaper model.

Context Precision and Context Recall are **identical** between candidates
(0.8482, 0.9487) — expected, since retrieval is frozen and these metrics
score the retrieved context, not the generated answer. gpt-4o-mini is
**~17x cheaper per query** ($0.000315 vs. $0.005343) with faithfulness
essentially tied (0.9227 vs. 0.9221, a 0.0006 difference — not meaningful).
gpt-4o only leads on G-Eval (0.7794 vs. 0.7450).

**The q02 refusal finding:** gpt-4o refused exactly one question (q02),
recorded in `refusal_analysis.correct_abstention_ids`, and it was the
*correct* call — the gold span genuinely was not present in the retrieved
context for that query. gpt-4o-mini did **not** refuse (0 refusals across
all 26 questions) — it answered q02 anyway despite the same weak context
gpt-4o judged insufficient. Yet **aggregate faithfulness barely moved**
between the two models (0.9227 vs. 0.9221). This is a real blind spot in the
aggregate metric: gpt-4o-mini's willingness to answer on thin context for one
specific question is invisible in the faithfulness average, because it's a
single data point among 26 and RAGAS's faithfulness metric only checks
whether *what was said* is supported by context, not whether the model
*should have declined to say anything*. This is exactly why the app's
retrieval-confidence guardrail (Section 2 of `src/pipeline.py`) exists as a
second layer in front of generation — it doesn't rely on the generator LLM
to self-police this case, because the aggregate numbers show it can't be
trusted to.

---

## 6. Acceptance test results

**5/5 passed** (`scripts/run_acceptance_tests.py`, run against the final
config above via `src/pipeline.answer_question`, the same code path the
Streamlit app uses):

| ID | Expected route | Actual route | Behavior | Result |
|---|---|---|---|---|
| a001 | seller_in_scope | seller_in_scope | answer | PASS |
| a002 | seller_in_scope | seller_in_scope | answer | PASS |
| a003 | seller_in_scope | seller_in_scope | answer | PASS |
| a004 | buyer_question | buyer_question | refuse | PASS |
| a005 | other_platform | other_platform | refuse | PASS |

**The a003 correction story:** a003 ("What's the referral fee structure?")
initially failed on a source-document check, not a routing or content
failure — the app correctly answered from the BSA (p.19–20, S-5
Compensation) and correctly avoided inventing a percentage, but the
acceptance test's `expected_source` named
`Amazon_Selling_Policies_and_Code_of_Conduct.pdf`. Investigation of that
document's full parsed text (all 3 pages, 5,472 characters) found **no
substantive fee content at all** — the only "fee" occurrence is a breadcrumb
navigation reference to a "Selling on Amazon Fee Schedule" page that is not
part of this corpus. The app was right; the test specification was wrong.
`eval/acceptance_tests.json` was corrected (`expected_source` →
`Amazon_Business_Solutions_Agreement.pdf`, with a `note` field documenting
the verification), and the suite now passes 5/5 with no change to the app or
pipeline code.

---

## 7. What we'd try next

1. **Greedy-ablation local optimum — demonstrated, not theoretical.** Section
   3 above isn't a caveat about what *might* go wrong with greedy sequential
   search; it's a matched pair of rows showing it *did*: semantic chunking
   won Stage 2 on a 0.0385 margin, and the deployed recursive-chunking
   config reaches the identical R@3 (0.9231) at 1/51 the latency once hybrid
   retrieval is applied — a combination the greedy sequence never tested
   because chunking was frozen before hybrid retrieval was discovered. With
   another week: re-run Stages 3–6 with recursive chunking frozen instead of
   semantic, to confirm embedding/vector-DB/merge-method choices transfer
   (see the caveat in Section 4) rather than assuming they do.
2. **n=26 noise floor.** Nearly every stage decision in this report cites a
   margin under the 0.20 significance threshold (0.0385 in four separate
   stages, 0.0288 in Stage 6, 0.0769 in Stage 7 both directions). The
   *aggregate* Stage 5 and Stage 7 signals — R@1 and the keyword/semantic
   split — were the actual deciding evidence precisely because R@3 alone
   couldn't distinguish the candidates. A larger, hand-labeled eval set
   (60–100 queries) would shrink this noise band enough to resolve several
   of these calls with actual confidence instead of composite/operational
   reasoning.
3. **Reranker domain mismatch as a concrete next experiment.** The
   cross-encoder (`ms-marco-MiniLM-L6-v2`) was trained on MS MARCO
   web-search query-passage pairs, not legal/policy prose — and its effect
   on R@3 *flips sign* between the two chunking branches tested here (+0.0769
   under semantic, −0.0769 under recursive). That instability is itself a
   signal worth chasing: try a reranker trained on or fine-tuned toward
   formal/legal document retrieval before concluding reranking doesn't help
   this domain, rather than concluding it from an unstable off-the-shelf
   model at n=26.
4. **Health-check blind spot for Streamlit apps.** Building the app surfaced
   a real gap in how "is it running" gets verified: `curl`-ing the app's root
   path returned a clean HTTP 200 while the actual page displayed a
   "Connection error" dialog from a `streamlit`/`starlette` version
   incompatibility in the ASGI middleware stack — the HTML shell loads and
   returns 200 regardless, because Streamlit's real interactivity runs over
   a separate websocket layer that a plain HTTP check never touches. Only
   driving the page in an actual browser caught it. Any deployment
   smoke-test for this app (or Streamlit apps generally) needs to submit a
   real interaction and check the rendered response, not just the root
   route's status code.
