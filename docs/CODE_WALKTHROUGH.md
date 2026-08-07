# Code Walkthrough — Amazon Seller Support RAG

A guide to the codebase from an implementation perspective: what each file does,
how data actually flows through the system, why it's structured this way, and
where to change things.

**Read this with the files open beside you.** Reading *about* code is far less
effective than reading code with a guide pointing at it.

**On line numbers:** function and constant names are the stable anchor — use
your editor's search. Line numbers are accurate as of writing but drift as
soon as anyone edits a file above them.

---

## How to use this document

It's ~19 minutes end to end. **Don't read it linearly.** Pick by purpose:

| If you want to... | Read | Time |
|---|---|---|
| Get the gist right now | The 60-second version below | 1 min |
| Understand how the bot answers a question | Part 1 | 5 min |
| Understand how an ablation run works | Part 2 | 4 min |
| Prep for "why did you build it that way?" | Part 3 | 3 min |
| Actually change something | Part 4 | skim, then use as reference |
| Prep for "tell me about a bug you found" | Part 5 | 4 min |
| Check whether you actually understood | Part 6 | 2 min |

### The 60-second version

There are **two independent pipelines** sharing one retrieval engine:

```
EVALUATION            harness.run(cfg, eval_set)
(how good is          → build_chunks → build_index → retrieve → score
 this config?)        → one row appended to results/ablations.csv

PRODUCT               pipeline.answer_question(client, index, question)
(what should the      → classify → retrieve → confidence check → generate
 bot say?)            → AnswerResult rendered by Streamlit
```

`harness.py` owns the first and the shared `retrieve()`. `pipeline.py` owns the
second. `metrics.py` is pure scoring functions with no project dependencies.
Everything is configured by one `Config` dataclass, and every expensive artifact
(parsed pages, chunks, embeddings, LLM responses) is cached to disk under a hash
of just the config fields it depends on — which is why 35 ablation runs were
affordable.

If you remember nothing else: **`harness.py` = measurement, `pipeline.py` =
product, and they deliberately share only retrieval.**

---

# Part 0 — The file map

~2,800 lines across 12 Python files, in four groups.

### `src/` — the library (all the real logic lives here)

| File | Lines | What it does |
|---|---|---|
| `parsers.py` | 161 | Three PDF parsers (`parse_pypdf`, `parse_pdfplumber`, `parse_pymupdf`), each returning `[{"page": int, "text": str}]`. Plus two text-quality metrics used in Stage 1 (`clean_text_pct`, `merged_word_count`) and a CLI that parses everything in `data/raw/` and prints a comparison table. The `PARSERS` dict at the bottom is what lets `harness.py` swap parsers by config string. |
| `metrics.py` | 103 | Pure metric functions: `normalise`, `is_hit`, `recall_at_k`, `mrr_at_10`, `ndcg_at_3`, `aggregate`. **Deliberately has zero project imports** — it depends only on `math` and `re`, which is why it's the one module with real unit tests. |
| `harness.py` | 580 | The ablation engine, and the biggest file. Owns the `Config` dataclass, chunking, index building, retrieval (dense/sparse/hybrid/rerank), per-query scoring, and the append to `results/ablations.csv`. Everything in Stages 1–7 runs through here. |
| `pipeline.py` | 214 | The *product* logic, as opposed to the *evaluation* logic: the two-part guardrail (route classification + retrieval confidence), the XBRL route, prompt construction, and `answer_question()` — the single entry point the app and the acceptance tests both call. |
| `xbrl.py` | 220 | Parses the SEC XBRL XML into a structured fact table (1,635 facts: concept → value → period → unit, joined to human labels), and does keyword lookup against it. Serves the `structured_financial` route. |

### `scripts/` — runnable entry points (thin wrappers over `src/`)

| File | Lines | What it does |
|---|---|---|
| `validate_eval_set.py` | 134 | Read-only check that every `gold_span` in `eval_set.json` actually appears in the parsed PDF text. Never modifies the eval set — it only reports. |
| `miss_analysis.py` | 112 | For every query the baseline gets wrong (R@3=0), prints what *was* retrieved and searches the whole corpus for the gold span, to distinguish "retrieval failed" from "the eval set is mislabelled." |
| `run_generation_eval.py` | 418 | Stage 8. Runs generation with each candidate LLM over the frozen retrieval config, scores with RAGAS + DeepEval, does the refusal analysis, writes `results/generation_eval.json`. |
| `run_acceptance_tests.py` | 89 | Runs the 6 acceptance tests through `pipeline.answer_question()` and prints pass/fail. |
| `make_deck.py` | 496 | Builds `report/capstone.pptx` from the results files. Every number is read from CSV/JSON at build time — nothing is hardcoded. |

### `app/` and `tests/`

| File | Lines | What it does |
|---|---|---|
| `streamlit_app.py` | 176 | UI only. Renders chat, the interactive config sidebar, and the retrieved-chunks expander. Contains no retrieval or guardrail logic — it calls `pipeline.answer_question()`. |
| `tests/test_metrics.py` | 106 | 12 unit tests over `metrics.py`, including hand-computed NDCG values and regression tests for two real bugs. |

**The one-sentence version:** `harness.py` answers *"how good is this configuration?"*;
`pipeline.py` answers *"what should the bot say to this user?"* They share the
retrieval code but nothing else, and that separation is deliberate.

---

# Part 1 — Trace A: a user question, end to end

Follow `"What is the referral fee structure?"` from the browser to the answer.

### 1. UI captures input — `app/streamlit_app.py`

```python
question = st.chat_input("Ask about seller fees, policies, or code of conduct...")
if question:
    ...
    start = time.perf_counter()
    result = answer_question(client, index, question, cfg=current_cfg)
    latency_ms = (time.perf_counter() - start) * 1000
```

The app's entire job in this trace is: capture text, start a timer, call one
function, render the result. `current_cfg` is built from the sidebar widgets and
defaults to `FROZEN_CONFIG`.

The index itself was built earlier and cached:

```python
@st.cache_resource(show_spinner="Building retrieval index for this configuration...")
def _build_index_cached(parser, chunker, chunk_size, overlap, embed_model, ...):
```

`@st.cache_resource` keys on the argument values, so switching config in the
sidebar and switching back is instant — the previously built index is still in
memory.

### 2. Guardrail part 1: classify — `pipeline.classify_query()`

```python
def classify_query(client: OpenAI, question: str) -> str:
    raw = _cached_chat(client, "gpt-4o-mini", CLASSIFIER_SYSTEM_PROMPT, question).strip().lower()
    for route in ROUTES:
        if route in raw:
            return route
    return "seller_in_scope"  # fail open to retrieval; part 2 is the backstop
```

This is **LLM call #1**. A cheap `gpt-4o-mini` call with a system prompt that
defines five categories and demands one word back. The loop over `ROUTES`
normalises whatever text came back into a known label. Note the fail-open
default: an unrecognised response proceeds to retrieval rather than refusing,
because refusing a legitimate question is worse than letting guardrail 2 catch
a weak one.

`_cached_chat` hashes `(system_prompt, user_prompt)` and stores responses in
`cache/llm/{model}__{hash}.json`, so re-asking the same question costs nothing.

### 3. Branch on the route — `pipeline.answer_question()`

```python
if route == "greeting":
    return AnswerResult(answer=GREETING_RESPONSE, route=route)
if route == "buyer_question":
    return AnswerResult(answer=BUYER_REFUSAL, route=route)
if route == "other_platform":
    return AnswerResult(answer=OTHER_PLATFORM_REFUSAL, route=route)
if route == "structured_financial":
    result = xbrl.answer_structured_financial(question)
    return AnswerResult(answer=result["answer"], route=route)
```

Four of the five routes **return here** — no retrieval, no second LLM call.
This is why a refusal shows no confidence value: `AnswerResult.confidence`
defaults to `None` and nothing ever set it.

Our question classifies as `seller_in_scope`, so execution falls through.

### 4. Retrieval — `harness.retrieve()` (harness.py:405)

```python
pool_k = max(cfg.top_k, RERANK_POOL_SIZE) if cfg.rerank else cfg.top_k
query_vec = _embed_texts(index.model, [query])[0] if cfg.mode in ("dense", "hybrid") else None
```

`pool_k` is the one subtle line: with reranking on, fetch a wider pool (20) so
the cross-encoder has candidates to choose from; without it, fetch exactly
`top_k`. There is no separate "RRF top-N" setting — it's derived from `top_k`.

For the deployed hybrid config:

```python
dense_c = _dense_search(index, query_vec, pool_k)      # Chroma cosine lookup
sparse_c = _sparse_search(index, query, pool_k)        # BM25 lexical lookup
candidates = _rrf_merge(dense_c, sparse_c, top_k=pool_k)
```

`_rrf_merge` (harness.py:366) is worth reading closely because it's easy to
misdescribe:

```python
for rank, (idx, _) in enumerate(dense, start=1):
    scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
```

Note `(idx, _)` — **the actual similarity scores are discarded.** RRF fuses on
*rank position only*. A chunk ranked #1 by dense search contributes
`1/(60+1)` regardless of whether its cosine similarity was 0.9 or 0.4.

Finally each result gets its fusion score attached:

```python
chunk = dict(index.chunks[idx])
chunk["score"] = float(score)
```

That `score` is what the UI's "Retrieved chunks" expander displays (values
like 0.0159) — an RRF score, not a similarity.

### 5. Guardrail part 2: confidence — `pipeline.retrieval_confidence()`

```python
query_vec = _embed_texts(model, [query])[0]
chunk_vecs = _embed_texts(model, [c["text"] for c in chunks])
return float((chunk_vecs @ query_vec).max())
```

A **fresh cosine-similarity computation**, deliberately independent of the RRF
scores above. Embeddings are L2-normalised (see `_embed_texts`), so the dot
product *is* cosine similarity. Max across the retrieved set.

Then the gate:

```python
if confidence < CONFIDENCE_THRESHOLD:      # 0.35
    return AnswerResult(answer=NO_CONFIDENT_MATCH, route=route,
                        retrieved_chunks=retrieved, confidence=confidence)
```

Note it returns the chunks even on refusal, so the expander still works and you
can see *why* it refused.

### 6. Prompt construction — `pipeline._build_rag_prompt()`

```python
context = "\n\n".join(f"[{c['doc']} p.{c['page']}]\n{c['text']}" for c in chunks)
return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer (cite the source document):"
```

Only `doc`, `page`, and `text` are used. **The `score` field is never sent to
the LLM.** Scores decide *which* chunks and *what order*; they play no further
role.

### 7. Generation — **LLM call #2**

```python
answer_text = _cached_chat(client, cfg.llm, RAG_SYSTEM_PROMPT, prompt)
sources = [{"doc": c["doc"], "page": c["page"]} for c in retrieved]
```

Same cached-chat helper as the classifier. `RAG_SYSTEM_PROMPT` is the
"answer only from context, cite the document" instruction.

### Trace A summary

```
Streamlit input
  → classify_query()          [LLM call 1]  → 4 of 5 routes return here
  → retrieve()                [embeddings + BM25 + RRF, no LLM]
  → retrieval_confidence()    [embeddings only, no LLM]  → may return here
  → _build_rag_prompt()
  → _cached_chat()            [LLM call 2]
  → AnswerResult → UI
```

Two LLM calls maximum. Retrieval and the confidence check involve no LLM at all.

---

# Part 2 — Trace B: an ablation run, end to end

This is the *evaluation* path. Entry point: `harness.run(cfg, eval_set)`.

### 1. Chunks — `build_chunks(cfg)` (harness.py:195)

```python
cache_path = CACHE_DIR / "chunks" / f"{_cfg_hash(cfg, CHUNK_FIELDS)}.json"
if cache_path.exists():
    return json.loads(cache_path.read_text(encoding="utf-8"))
```

Cache-first. The key is a hash of **only** `CHUNK_FIELDS = ["parser", "chunker",
"chunk_size", "overlap"]` — the fields that actually affect chunking. Changing
`embed_model` or `vector_db` does not invalidate chunks, which is what makes the
Stage 3–7 sweeps nearly free.

On a miss it parses (`_parse_all_docs`, itself cached to `data/parsed/`), then
dispatches to one of three chunkers, then attaches metadata:

```python
chunks.append({
    "text": chunk_text,
    "doc": doc_name,
    "page": page["page"],
    "chunk_id": f"{doc_name}::p{page['page']}::{cfg.chunker}::{i}",
})
```

All three chunkers split **within a page** — never across page boundaries — so
the `page` field stays exactly correct.

### 2. Index — `build_index(cfg, chunks)` (harness.py:281)

Embeddings are cached separately, keyed by `EMBED_FIELDS = CHUNK_FIELDS +
["embed_model"]`:

```python
embed_cache_path = CACHE_DIR / "embeddings" / f"{_cfg_hash(cfg, EMBED_FIELDS)}.npy"
```

Two cache layers with different keys, because embeddings depend on the chunks
*and* the model, but not on which database stores them.

BM25 is built unconditionally (it's cheap and pure-Python), then the dense store:

```python
start = time.perf_counter()
if cfg.vector_db == "chroma":
    ...
    chroma_collection = client.create_collection(name=collection_name,
                                                 metadata={"hnsw:space": "cosine"})
elif cfg.vector_db == "faiss":
    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
build_time_s = time.perf_counter() - start
```

**Why the DB build is deliberately not cached:** index build time is itself a
Stage 4 metric, so it's timed fresh every run.

**Why the two DBs are comparable:** `_embed_texts` L2-normalises every vector,
and FAISS uses `IndexFlatIP` (inner product). For normalised vectors, inner
product *is* cosine similarity — the same space Chroma's `hnsw:space="cosine"`
uses. This is why Stage 4 showed exact parity: it was a correctness check, not
a quality comparison.

### 3. Per-query scoring — `_process_query()` (harness.py:465)

```python
if item.get("route") != "documents" or not item.get("gold_span"):
    return None
```

The filter that keeps the structured/XBRL question out of retrieval metrics.
Returning `None` and filtering later is how 27 eval-set items become 26 scored.

```python
start = time.perf_counter()
retrieved = retrieve(index, item["question"], cfg)
latency_s = time.perf_counter() - start
```

**The timer wraps only `retrieve()`** — chunking and indexing happened once,
before the loop. This is why `mean_latency_ms` represents per-query wait, not
setup cost.

```python
grades = [_grade_chunk(c, gold_spans, item["source_doc"]) for c in retrieved[:3]]
```

`_grade_chunk` returns 3 (contains gold span), 1 (right document), or 0. Grade 2
is reserved for hand-grading and never assigned automatically.

```python
"ndcg3": ndcg_at_3(grades, ideal_grades=IDEAL_GRADES_WITH_GOLD),   # [3, 1, 1]
```

The fixed ideal is critical — see Part 5, scar #3.

### 4. Aggregate and append — `run()` (harness.py:526)

```python
agg = aggregate(rows)
keyword_rows = [r for r in rows if r["query_type"] == "keyword"]
semantic_rows = [r for r in rows if r["query_type"] == "semantic"]
```

The keyword/semantic split that produces Stage 5's breakout columns.

```python
row = {
    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    **{f: getattr(cfg, f) for f in ABLATIONS_FIELDS if hasattr(cfg, f)},
    ...
}
```

That dict comprehension writes **every config field onto the results row**, so
each CSV line is self-describing — you never have to guess which config produced
a number.

```python
def _append_ablation_row(row):
    write_header = not ABLATIONS_CSV.exists()
    with ABLATIONS_CSV.open("a", newline="", encoding="utf-8") as f:
```

Mode `"a"`. Append-only, by design — the file is never rewritten.

---

# Part 3 — The five core design decisions

Understand these and the rest is mechanics.

### 1. `Config` as a dataclass, and hash-derived cache keys

```python
@dataclass
class Config:
    parser: str = "pymupdf"
    chunker: str = "recursive"
    ...

CHUNK_FIELDS = ["parser", "chunker", "chunk_size", "overlap"]
EMBED_FIELDS = CHUNK_FIELDS + ["embed_model"]

def _cfg_hash(cfg: Config, fields: List[str]) -> str:
    payload = json.dumps({f: getattr(cfg, f) for f in fields}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
```

One object describes an entire pipeline. Cache keys hash **only the subset of
fields that affect that artifact**, which is what makes ~35 ablation runs
cheap: swapping `vector_db` reuses both chunks and embeddings.

`sort_keys=True` matters — without it, dict ordering could produce different
hashes for identical configs.

### 2. Ground truth is a text span, not a chunk ID

```python
def is_hit(chunk_text: str, gold_span: str) -> bool:
    prefix = normalise(gold_span)[:GOLD_PREFIX_LEN]     # 120
    return prefix in normalise(chunk_text)
```

Chunk IDs change every time you change chunk size — a chunk-ID ground truth
would invalidate itself at Stage 2. Matching on text content survives every
config change. The 120-char truncation handles chunk boundaries cutting a long
gold sentence in half.

### 3. `metrics.py` has zero project dependencies

It imports only `math` and `re`. No `Config`, no OpenAI client, no file paths.
That's why it can be unit-tested with hand-computed values — and why the NDCG
bug (scar #3) was fixable with a regression test rather than a full re-run to
verify.

### 4. `pipeline.py` is shared by the app *and* the acceptance tests

```python
def answer_question(client, index, question, cfg: Optional[Config] = None):
    cfg = cfg or FROZEN_CONFIG
```

`run_acceptance_tests.py` never passes `cfg`, so it always tests `FROZEN_CONFIG`
— the deployed behaviour — regardless of what's selected in the app's sidebar.
If the tests had their own copy of the guardrail logic, they'd be testing a
fiction.

### 5. Results files are append-only

`ablations.csv` opens in `"a"` mode; `run()` never deletes. Every experiment
ever run is still there, timestamped. The cost is that stale rows accumulate
(see scar #3) — the timestamp column is how you tell them apart.

---

# Part 4 — "Where do I change X?"

### Add a new chunker

1. `harness.py`: write `_chunk_<name>_page(text, chunk_size, overlap) -> List[str]`
2. `harness.py` in `build_chunks`: add an `elif cfg.chunker == "<name>"` branch
3. `harness.py`: update the `Config.chunker` comment
4. `app/streamlit_app.py`: add to `CHUNKER_OPTIONS`

**Blast radius:** none of the caches need clearing — a new chunker name produces
a new `_cfg_hash`, so it gets its own cache entries automatically.

### Add a new retrieval metric

1. `metrics.py`: write the function (pure, no project imports)
2. `tests/test_metrics.py`: hand-compute the expected value and test it
3. `harness.py` `_process_query`: add it to the returned dict
4. `harness.py` `aggregate` in `metrics.py`: add it to the mean calculation
5. `harness.py`: add the column name to `ABLATIONS_FIELDS`

**Blast radius:** existing `ablations.csv` rows won't have the column.
`csv.DictWriter` will write empty values for old rows — fine, but be aware when
reading the file back.

### Add a new guardrail route

1. `pipeline.py`: add the name to `ROUTES`
2. `pipeline.py`: add a category description to `CLASSIFIER_SYSTEM_PROMPT` (and
   ideally a one-shot example — that's what fixed both classifier bugs)
3. `pipeline.py`: add a response constant
4. `pipeline.py` `answer_question`: add the branch
5. `eval/acceptance_tests.json`: add a test case
6. `scripts/run_acceptance_tests.py`: if the behaviour isn't "answer" or
   "refuse", extend `check_test()` and `_describe_behavior()`

This is exactly the sequence the `greeting` route followed.

### Change the confidence threshold

`pipeline.py`: `CONFIDENCE_THRESHOLD = 0.35`. One constant. But read its comment
first — the value came from measured data (0.08 for nonsense, 0.34–0.69 for real
content), and all 26 eval questions score above it, so the eval set can't tell
you whether a new value is better.

### Change the deployed config

This one has the widest blast radius in the codebase — **three places**, and
they are not wired together:

1. `pipeline.py`: `FROZEN_CONFIG` (pipeline.py:47) — drives the app *and* what
   the acceptance tests validate.
2. `scripts/run_generation_eval.py`: `frozen_retrieval_config()` (line 107) — a
   deliberate duplicate, so Stage 8 can be pinned independently of the app. That
   independence is also how it can silently drift out of sync.
3. `scripts/make_deck.py`: roughly ten `find_row(...)` calls hardcode config
   values to locate the right CSV rows, e.g.

```python
recursive_norerank_row = find_row(rows, parser="pymupdf", chunker="recursive",
                                  chunk_size="500", overlap="50", ...)
```

`find_row` raises `ValueError` if nothing matches, so the deck build fails loudly
rather than silently showing wrong numbers — but it *will* fail, and you'll need
to update those filters to match the new config.

**Verify after changing:** run `run_acceptance_tests.py`, then `make_deck.py`,
and confirm both still complete.

---

# Part 5 — The scars (real bugs, and what each teaches)

These are genuinely good viva material: *"tell me about a bug you found"*.

### 1. `SSL_CERT_FILE` pointing at a nonexistent path

**Symptom:** every model load crashed with `FileNotFoundError`, even fully
cached offline ones.
**Cause:** the conda env's openssl activation script sets `SSL_CERT_FILE` to
`envs/ecomrag/ssl/cacert.pem`; on Windows conda-forge the file is actually at
`envs/ecomrag/Library/ssl/cacert.pem`. `huggingface_hub` creates an `httpx`
client before falling back to cache, and that constructor reads the variable.
**Fix** (harness.py:41):

```python
if not os.environ.get("SSL_CERT_FILE") or not Path(os.environ["SSL_CERT_FILE"]).exists():
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
```

**Lesson:** self-heal environment problems in code where you can do it portably,
rather than requiring every machine to be configured identically.

### 2. Chroma collection name collision

**Symptom:** the first config in a sweep worked; every subsequent Chroma config
died with `Collection [chunks] already exists`.
**Cause:** `chromadb.EphemeralClient()` shares process-wide state, so separate
"ephemeral" clients see each other's collections.
**Fix** (harness.py:313): `collection_name = f"chunks_{uuid.uuid4().hex}"`
**Lesson:** "ephemeral" doesn't necessarily mean isolated. This would have
taken out most of the Stage 4–7 sweep, and was only caught by smoke-testing
*every* code path rather than just the happy one.

### 3. NDCG@3 deriving its own ideal

**Symptom:** queries that retrieved nothing relevant scored `NDCG@3 = 1.0`.
**Cause:** IDCG was computed by sorting the *retrieved* grades. If all three
were grade 1, the ideal was also `[1,1,1]`, so DCG == IDCG == perfect score.
**Fix:** `ndcg_at_3(grades, ideal_grades)` now takes the ideal as a parameter;
callers pass `IDEAL_GRADES_WITH_GOLD = [3, 1, 1]`.
**Consequence:** aggregate NDCG@3 dropped from an inflated 0.878 to a correct
0.738, and **rows in `ablations.csv` before `2026-08-05T18:46:09` have wrong
NDCG values** — always filter by timestamp when reading that column.
**Lesson:** a metric that can't fail is broken. If a bad result scores
perfectly, the metric is measuring itself.

### 4. Streamlit / starlette version incompatibility

**Symptom:** `curl` returned HTTP 200; the browser showed "Connection error."
**Cause:** installed `starlette` 1.4.0 broke Streamlit's GZip middleware
(`TypeError` in ASGI), even though it satisfied Streamlit's declared
`starlette<2,>=0.46.0`.
**Fix:** downgraded to `starlette==0.46.0`.
**Lesson:** a health check that doesn't exercise the real interaction proves
nothing. Streamlit serves its HTML shell over HTTP but does everything real over
a websocket — the 200 was meaningless.

### 5. Classifier had no "none of the above"

**Symptom (twice):** `"What is the JP Amazon Site?"` → `other_platform`
(it's Amazon's own Japan marketplace, defined in the BSA). Then
`"Hello"` → `other_platform`.
**Cause:** four mutually exclusive categories with no escape hatch. Forced to
choose, the model treated `other_platform` as a catch-all.
**Fix:** explicit grounding + a one-shot example for the first; a real fifth
`greeting` route for the second.
**Lesson:** an LLM classifier only knows your taxonomy from your prompt. If your
categories don't cover the input space, it will silently force-fit — and both of
these shipped past a 5-test acceptance suite because no test covered them.

---

# Part 6 — Self-check

You should be able to answer these without looking. If not, re-read the section
in brackets.

1. How many LLM calls does one in-scope question make, and what is each for? [Part 1]
2. Why does a refusal show no confidence number in the UI? [Part 1, step 3]
3. What exactly does the number in the "Retrieved chunks" expander represent, and is it what the 0.35 threshold compares against? [Part 1, steps 4–5]
4. Why do chunks and embeddings use different cache keys? [Part 3.1]
5. Why is ground truth a text span rather than a chunk ID? [Part 3.2]
6. Why did Chroma and FAISS produce byte-identical metrics, and what would it have meant if they hadn't? [Part 2, step 2]
7. Does `mean_latency_ms` in `ablations.csv` include chunking and indexing? [Part 2, step 3]
8. What does `pool_k` do, and when does it differ from `top_k`? [Part 1, step 4]
9. Why does RRF ignore the similarity scores it's given? [Part 1, step 4]
10. Which rows in `ablations.csv` have untrustworthy NDCG@3 values, and how do you identify them? [Part 5, scar 3]
11. If you changed `FROZEN_CONFIG`, what else would you need to check? [Part 4]
12. Why do the acceptance tests import from `pipeline.py` instead of reimplementing the guardrail? [Part 3.4]

---

# Part 7 — Hands-on exercises

Reading is not understanding. Do at least the first one.

### Exercise 1 (warm-up, ~20 min): add R@5

**Goal:** add a Recall@5 metric that appears in `ablations.csv`.

**Steps:**
1. `metrics.py` already has `recall_at_k(ranked_chunks, gold_span, k)` — you
   don't need a new function, just a new call site.
2. `harness.py` `_process_query`: add `"r5": ...` alongside `"r1"` and `"r3"`.
   Mirror the existing pattern exactly (note the `any(...)` over `gold_spans`).
3. `metrics.py` `aggregate`: add `"R@5"` to the returned dict.
4. `harness.py` `run()`: add `"r5": agg["R@5"]` to the row dict.
5. `harness.py`: add `"r5"` to `ABLATIONS_FIELDS`, right after `"r3"`.
6. `tests/test_metrics.py`: add a test — the existing
   `test_gold_span_at_rank_2_of_3` is a good template.

**Run:** `python -m pytest tests/ -q` then `python -m src.harness`

**You'll know it worked when:** the printed row has an `r5` key, `r5 >= r3`
(recall can only improve with more results), and `ablations.csv` has the new
column on the new row.

**Think about:** why do older rows in the CSV now have a blank `r5`? Is that a
problem?

### Exercise 2 (main, ~1 hour): add a sentence-window chunker

**Goal:** a fourth chunker that groups a fixed number of sentences per chunk,
and measure whether it beats recursive.

**Steps:**
1. `harness.py`: write `_chunk_sentence_window_page(text, chunk_size, overlap)`.
   Reuse `_split_sentences()` — it already exists for the semantic chunker.
   Interpret `chunk_size` as *sentences per chunk* and `overlap` as *sentences
   carried forward* (deliberately different semantics from the other chunkers —
   note in a comment that you did this).
2. `build_chunks`: add the `elif` branch.
3. `Config.chunker`: update the comment.
4. `app/streamlit_app.py`: add to `CHUNKER_OPTIONS`.
5. Run an ablation against the deployed config, varying only the chunker:

```python
from src.harness import Config, run
import json
eval_set = json.load(open('eval/eval_set.json', encoding='utf-8'))
cfg = Config(chunker='sentence_window', chunk_size=5, overlap=1,
             mode='hybrid', merge='rrf', rerank=False)
print(run(cfg, eval_set))
```

**You'll know it worked when:** `cache/chunks/` has a new hash file, the run
completes, and a new row lands in `ablations.csv` with `chunker=sentence_window`.

**Then answer, honestly:** is it better than recursive's R@3 = 0.9231? Is the
difference inside the ~0.20 noise floor at n=26? If it's inside, what would you
report — and would you switch?

That last question is the whole project in miniature.
