# Capstone Cheat Sheet — Amazon Seller Support RAG

## Architecture

```
QUESTION
  → [Guardrail 1] classify: seller_in_scope | buyer_question | other_platform
                            | structured_financial | greeting        (LLM #1)
      buyer/other_platform → refuse      greeting → welcome
      structured_financial → XBRL fact table (1,635 facts)
  → retrieve: dense (MiniLM+Chroma) + sparse (BM25) → RRF merge      (no LLM)
  → [Guardrail 2] confidence = max cosine(query, chunks) ≥ 0.35?     (no LLM)
      below → refuse
  → generate from top-5 chunks, cite doc + page                      (LLM #2)
```

**Two LLM calls max.** Retrieval and the confidence check use embeddings only.

## Final config + headline numbers

| Stage | Choice | | Metric | Value |
|---|---|---|---|---|
| Parser | PyMuPDF | | R@1 | 0.7692 |
| Chunker | recursive 500/50 | | **R@3** | **0.9231** |
| Embedding | all-MiniLM-L6-v2 | | MRR@10 | 0.8462 |
| Vector DB | Chroma | | NDCG@3 | 0.8385 |
| Mode | hybrid | | Latency | ~20 ms |
| Merge | RRF (k=60) | | Eval set | 26 queries (10 kw / 16 sem) |
| Rerank | **off** | | Acceptance | **6/6 pass** |
| LLM | gpt-4o-mini | | Noise floor | ~0.20 at n=26 |

**Stage 8:** gpt-4o-mini vs gpt-4o — faithfulness 0.9227 vs 0.9221 (tied),
cost $0.000315 vs $0.005343/query (**17× cheaper**). Mini wins.

## Five design decisions

1. **One `Config` dataclass** drives everything; caches keyed by a hash of *only*
   the fields that artifact depends on → 35 ablation runs stayed cheap.
2. **Ground truth is a verbatim text span, not a chunk ID** — chunk IDs would
   invalidate themselves the moment chunk size changes.
3. **`metrics.py` has zero project imports** → genuinely unit-testable (12 tests).
4. **App and acceptance tests share `pipeline.py`** → tests validate the real
   deployed behaviour, not a reimplementation.
5. **`ablations.csv` is append-only** → every experiment ever run is still there.

## Five bugs found (and what each taught)

| Bug | Lesson |
|---|---|
| `SSL_CERT_FILE` pointed at a nonexistent path (conda/Windows) | Self-heal env problems portably in code |
| Chroma `EphemeralClient` collections collided across runs | "Ephemeral" ≠ isolated; smoke-test *every* path |
| NDCG@3 derived its own ideal → misses scored 1.0 | A metric that can't fail is broken |
| `curl` returned 200 while the app was visibly broken | Health checks must exercise the real interaction |
| Classifier had no "none of the above" → "Hello" refused | An LLM classifier only knows the taxonomy you give it |

## Hard questions → short answers

**"Stage 2 says semantic won — why is recursive deployed?"**
Semantic won Stage 2 in isolation (0.0385 margin, inside noise). Later, hybrid
retrieval was discovered — and recursive+hybrid+no-rerank hits the *identical*
R@3 (0.9231) as semantic+hybrid+**rerank**, at 1/51 the latency. Greedy search
found a local optimum; we report both honestly. → Slide 12

**"Why is reranking off if it improved R@3?"**
+0.0769 R@3 under semantic chunking but **−0.0769 under recursive** — the effect
flips sign. Unstable at n=26, and costs 52× latency. → Slide 14

**"Would your confidence guardrail have caught the q02 failure?"**
No. q02 scored 0.693 — well above 0.35. The guardrail catches *"nothing
relevant retrieved"*, not *"relevant-looking but wrong section"*. Stated openly.

**"Why compare gpt-4o-mini vs gpt-4o, not across providers?"**
Gemini's free quota was exhausted mid-project, so OpenAI was the only working
provider. Still a real cost-vs-capability axis, just narrower than ideal.

**"Only 26 questions?"**
Yes — enough for directional calls, not for resolving margins under ~0.20. It's
the #1 item in "what we'd do next."

**"Is it production-ready?"**
No, and we don't claim it is. Guardrails are real; the eval set is too small to
certify, and Stages 4/6 were never re-validated under the deployed chunker.
