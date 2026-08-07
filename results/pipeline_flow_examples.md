# Pipeline Flow — Two Worked Examples

Step-by-step trace of `src/pipeline.answer_question()` for two real questions,
using the actual outputs captured while testing this project (not simulated).

---

## Example 1: "What are eBay's seller fees?"

```
1. classify_query(client, question)
   -> LLM call #1 (gpt-4o-mini, cached)
   -> CLASSIFIER_SYSTEM_PROMPT + question sent
   -> raw output: "other_platform"
   -> matches ROUTES -> returns "other_platform"

2. answer_question() branches on route:
   if route == "other_platform":
       return AnswerResult(answer=OTHER_PLATFORM_REFUSAL, route="other_platform")
   -> RETURNS IMMEDIATELY, RIGHT HERE

   X retrieve()              -- never called
   X retrieval_confidence()  -- never called (confidence stays None)
   X generation LLM call     -- never called
```

**Result:**
```
route: other_platform
confidence: None            <- this is why the UI shows no confidence number
sources: []
retrieved_chunks: []
answer: "This assistant only covers Amazon seller policies and fees,
         grounded in Amazon's own documents -- it can't answer
         questions about other marketplaces."
```

Only **one LLM call total** happened (the classifier). No documents were ever touched.

---

## Example 2: "What is JP Amazon Site" (after the classifier prompt fix)

```
1. classify_query(client, question)
   -> LLM call #1 (gpt-4o-mini, cached)
   -> raw output: "seller_in_scope"
   -> returns "seller_in_scope"

2. answer_question() branches: not buyer/other/financial -> falls through to seller_in_scope path

3. retrieve(index, question, cfg)
   -> dense search (cosine similarity via embeddings) AND sparse search (BM25) run
   -> merged via RRF (rank-based fusion, k=60)
   -> rerank=False, so no cross-encoder step
   -> returns top 5 chunks:
       Amazon_Business_Solutions_Agreement.pdf p.11
       Amazon_Business_Solutions_Agreement.pdf p.12
       Amazon_Business_Solutions_Agreement.pdf p.12
       Amazon_Business_Solutions_Agreement.pdf p.10
       Amazon_Seller_Code_of_Conduct.pdf p.5

4. retrieval_confidence(embed_model, question, those 5 chunks)
   -> re-embeds question + 5 chunk texts with MiniLM
   -> max cosine similarity = 0.558

5. Gate check: is 0.558 >= CONFIDENCE_THRESHOLD (0.35)?
   -> YES -> proceed to generation (does NOT refuse)

6. _build_rag_prompt(question, retrieved)
   -> builds "Context:\n[doc p.page]\ntext\n\n[doc p.page]\ntext\n...\nQuestion: ..."
   -> all 5 chunks' TEXT only (no scores)

7. _cached_chat(client, "gpt-4o-mini", RAG_SYSTEM_PROMPT, prompt)
   -> LLM call #2 (generation)
   -> answer generated from the 5-chunk context
```

**Result:**
```
route: seller_in_scope
confidence: 0.558
sources: [5 doc/page pairs, listed above]
retrieved_chunks: [the 5 full chunk dicts, incl. text + RRF score, for the UI expander]
answer: "The JP Amazon Site means that website, the primary home page
         of which is identified by the url www.amazon.co.jp, and any
         successor or replacement of such website.
         (Source: Amazon_Business_Solutions_Agreement.pdf p.12)"
```

**Two LLM calls total** (classifier + generator), plus one embedding-based retrieval pass and one embedding-based confidence check -- no LLM involved in either of those last two.

---

## Side-by-side contrast

| Step | eBay question | JP Amazon Site question |
|---|---|---|
| Classification | `other_platform` | `seller_in_scope` |
| Retrieval | never runs | runs, returns 5 chunks |
| Confidence check | never runs (stays `None`) | runs -> 0.558, passes 0.35 threshold |
| Generation LLM | never runs | runs, produces cited answer |
| Total LLM calls | 1 (classifier only) | 2 (classifier + generator) |
| What you see in UI | canned refusal, no confidence, no expander | real answer, confidence shown, expander available |

The eBay example is cheap and fast precisely *because* it gets stopped at step 1 -- that's
the point of classification running first: it avoids wasting a retrieval pass and a
generation call on something you're going to refuse anyway.
