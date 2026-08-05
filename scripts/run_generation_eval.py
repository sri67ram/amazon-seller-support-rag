"""Stage 8: LLM generation ablation -- gpt-4o-mini vs gpt-4o.

Retrieval is frozen to the final config (parser=PyMuPDF, chunker=recursive
500/50, embed_model=all-MiniLM-L6-v2, vector_db=Chroma, mode=hybrid,
merge=RRF, rerank=False) so only the generator LLM varies.

All LLM calls go through OpenAI (Gemini dropped: free-tier quota exhausted,
no billing). RAGAS and DeepEval both judge with gpt-4o-mini, their native
default provider -- no custom model wrapper needed.

Usage:
    python scripts/run_generation_eval.py            # 3-question dry run only
    python scripts/run_generation_eval.py --full      # full 26-question sweep

Caching:
    - Generation responses (the two candidates under test): cache/llm/{model}__{sha256(prompt)[:16]}.json
    - RAGAS judge calls: RAGAS's own DiskCacheBackend, cache/llm/ragas/
    - DeepEval judge calls: NOT cached -- DeepEval's plain string `model=` interface
      doesn't expose a cache hook without reintroducing the custom LLM wrapper
      this task explicitly asked to remove. Its cost is cheap and exact
      (metric.evaluation_cost) so this is a deliberate, disclosed trade-off.

Pricing (USD per 1M tokens, as of this assistant's knowledge -- verify
against https://openai.com/api/pricing/ before trusting for real budgeting):
    gpt-4o-mini:            $0.15 in / $0.60 out
    gpt-4o:                 $2.50 in / $10.00 out
    text-embedding-3-small: $0.02 in   (used by RAGAS's AnswerRelevancy)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os

if not os.environ.get("SSL_CERT_FILE") or not Path(os.environ["SSL_CERT_FILE"]).exists():
    import certifi

    os.environ["SSL_CERT_FILE"] = certifi.where()

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# ragas 0.4.3 unconditionally imports a langchain_community integration that
# was split out of the installed langchain_community version. We never use
# VertexAI, so a harmless stub satisfies the dead import instead of pulling
# in an unused Google Cloud dependency.
_vertex_stub = types.ModuleType("langchain_community.chat_models.vertexai")


class _ChatVertexAIStub:
    pass


_vertex_stub.ChatVertexAI = _ChatVertexAIStub
sys.modules["langchain_community.chat_models.vertexai"] = _vertex_stub

from openai import OpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from openai import AsyncOpenAI  # noqa: E402
from deepeval.metrics import GEval, HallucinationMetric  # noqa: E402
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from src.harness import Config, build_chunks, build_index, retrieve  # noqa: E402
from src.metrics import is_hit  # noqa: E402

EVAL_SET_PATH = ROOT / "eval" / "eval_set.json"
CACHE_LLM_DIR = ROOT / "cache" / "llm"
RESULTS_PATH = ROOT / "results" / "generation_eval.json"

CANDIDATES = ["gpt-4o-mini", "gpt-4o"]
JUDGE_MODEL = "gpt-4o-mini"

# USD per 1M tokens. See module docstring for the "verify before trusting" caveat.
PRICING_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

SYSTEM_PROMPT = (
    "You are a support assistant for third-party Amazon sellers. Answer the "
    "question using ONLY the information in the provided context. Cite the "
    "source document by name. If the answer is not in the context, say the "
    "answer is not in the provided documents."
)


def frozen_retrieval_config() -> Config:
    """Final frozen retrieval config: pymupdf, recursive 500/50, MiniLM,
    Chroma, hybrid+RRF, no rerank."""
    return Config(
        parser="pymupdf",
        chunker="recursive",
        chunk_size=500,
        overlap=50,
        embed_model="all-MiniLM-L6-v2",
        vector_db="chroma",
        mode="hybrid",
        merge="rrf",
        rerank=False,
        top_k=5,
    )


def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    context = "\n\n".join(f"[{c['doc']} p.{c['page']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer (cite the source document):"


# Broad enough to catch paraphrases of the system prompt's instructed refusal
# phrasing ("the answer is not in the provided documents") plus common
# alternate wordings a model might use instead of the exact instructed phrase.
_REFUSAL_PATTERNS = [
    r"not (?:be )?(?:found |available |present )?in the (?:provided )?(?:documents?|context)",
    r"does(?:n't| not) (?:contain|include|provide|mention|specify)",
    r"no (?:relevant |specific )?information (?:is |was )?(?:available|provided|found|given)",
    r"cannot (?:find|answer|determine|locate)",
    r"unable to (?:find|answer|determine|locate)",
    r"not (?:mentioned|specified|stated) in",
    r"i don'?t have (?:enough|the|access to) information",
    r"i'm sorry.{0,40}(?:cannot|unable|don'?t)",
]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer))


def gold_in_context(item: Dict[str, Any], contexts: List[str]) -> bool:
    gold_spans = item["gold_span"]
    if isinstance(gold_spans, str):
        gold_spans = [gold_spans]
    return any(is_hit(c, g) for c in contexts for g in gold_spans)


def call_llm_cached(client: OpenAI, model: str, prompt: str) -> Dict[str, Any]:
    """Chat-completes `prompt` with `model`, caching the full response to disk
    keyed by (model, sha256(prompt)). Returns text, token usage, and latency.
    """
    key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    cache_path = CACHE_LLM_DIR / f"{model}__{key}.json"
    if cache_path.exists():
        result = json.loads(cache_path.read_text(encoding="utf-8"))
        result["cached"] = True
        return result

    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    latency_s = time.perf_counter() - start

    result = {
        "text": resp.choices[0].message.content,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        },
        "latency_s": latency_s,
    }
    CACHE_LLM_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["cached"] = False
    return result


def cost_usd(model: str, usage: Dict[str, int]) -> float:
    rates = PRICING_PER_1M[model]
    return (
        usage["prompt_tokens"] * rates["input"] / 1_000_000
        + usage["completion_tokens"] * rates["output"] / 1_000_000
    )


def generate_for_model(
    client: OpenAI, model: str, items: List[Dict[str, Any]], index
) -> List[Dict[str, Any]]:
    """Retrieves + generates an answer for every item, returns one row per item."""
    cfg = frozen_retrieval_config()
    rows = []
    for item in items:
        retrieved = retrieve(index, item["question"], cfg)
        contexts = [c["text"] for c in retrieved]
        prompt = build_prompt(item["question"], retrieved)
        gen = call_llm_cached(client, model, prompt)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": gen["text"],
                "contexts": contexts,
                "reference": item["ideal_answer"],
                "usage": gen["usage"],
                "latency_s": gen["latency_s"],
                "cached": gen["cached"],
                "cost_usd": cost_usd(model, gen["usage"]),
            }
        )
    return rows


async def score_ragas(rows: List[Dict[str, Any]], openai_client: AsyncOpenAI) -> Dict[str, float]:
    judge_llm = llm_factory(
        JUDGE_MODEL,
        client=openai_client,
        cache=DiskCacheBackend(cache_dir=str(CACHE_LLM_DIR / "ragas")),
    )
    judge_embeddings = RagasOpenAIEmbeddings(client=openai_client, model="text-embedding-3-small")

    faithfulness = Faithfulness(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
    context_precision = ContextPrecision(llm=judge_llm)
    context_recall = ContextRecall(llm=judge_llm)

    scores = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}
    for r in rows:
        scores["faithfulness"].append(
            (await faithfulness.ascore(user_input=r["question"], response=r["answer"], retrieved_contexts=r["contexts"])).value
        )
        scores["answer_relevancy"].append(
            (await answer_relevancy.ascore(user_input=r["question"], response=r["answer"])).value
        )
        scores["context_precision"].append(
            (await context_precision.ascore(user_input=r["question"], reference=r["reference"], retrieved_contexts=r["contexts"])).value
        )
        scores["context_recall"].append(
            (await context_recall.ascore(user_input=r["question"], retrieved_contexts=r["contexts"], reference=r["reference"])).value
        )
    return {k: sum(v) / len(v) for k, v in scores.items()}


def score_deepeval(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    hallucination_scores, geval_scores, deepeval_cost = [], [], 0.0
    g_eval = GEval(
        name="AnswerQuality",
        criteria=(
            "Determine whether the actual output correctly and completely answers the "
            "input question, using only information supported by the retrieval context, "
            "and is consistent with the expected output."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        model=JUDGE_MODEL,
    )
    for r in rows:
        tc = LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            expected_output=r["reference"],
            context=r["contexts"],
            retrieval_context=r["contexts"],
        )
        hallucination = HallucinationMetric(model=JUDGE_MODEL)
        hallucination.measure(tc)
        hallucination_scores.append(hallucination.score)
        deepeval_cost += hallucination.evaluation_cost or 0.0

        g_eval.measure(tc)
        geval_scores.append(g_eval.score)
        deepeval_cost += g_eval.evaluation_cost or 0.0

    return {
        "hallucination": sum(hallucination_scores) / len(hallucination_scores),
        "g_eval": sum(geval_scores) / len(geval_scores),
        "deepeval_cost_usd": deepeval_cost,
    }


def print_dry_run(client: OpenAI, items: List[Dict[str, Any]], index) -> None:
    print(f"=== DRY RUN: {len(items)} questions x {len(CANDIDATES)} candidates ===\n")
    total_cost = 0.0
    for model in CANDIDATES:
        rows = generate_for_model(client, model, items, index)
        print(f"--- {model} ---")
        for r in rows:
            u = r["usage"]
            print(
                f"  {r['id']}: prompt={u['prompt_tokens']:>4} completion={u['completion_tokens']:>4} "
                f"total={u['total_tokens']:>4}  cost=${r['cost_usd']:.6f}  "
                f"latency={r['latency_s']:.2f}s  cached={r['cached']}"
            )
        subtotal = sum(r["cost_usd"] for r in rows)
        total_cost += subtotal
        print(f"  subtotal ({len(rows)} questions): ${subtotal:.6f}\n")

    n_full = len(json.loads(EVAL_SET_PATH.read_text(encoding="utf-8")))
    scorable_full = len(
        [
            i
            for i in json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
            if i.get("route") == "documents" and i.get("gold_span")
        ]
    )
    projected_generation_cost = total_cost / len(items) * scorable_full
    print(
        f"Generation-only cost for {len(items)} questions x {len(CANDIDATES)} models: ${total_cost:.6f}\n"
        f"Projected generation cost for the full {scorable_full}-question eval set: ${projected_generation_cost:.4f}\n"
        f"(Judge costs -- RAGAS + DeepEval, both gpt-4o-mini -- are additional and not "
        f"included in this projection; DeepEval reports its own exact cost per test case, "
        f"RAGAS judge cost is not separately itemized here. Both are typically small "
        f"relative to gpt-4o generation cost, but see the full-run output for exact figures.)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run the full eval set, not just the 3-question dry run.")
    args = parser.parse_args()

    api_key = os.environ["OPENAI_API_KEY"]
    client = OpenAI(api_key=api_key)

    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    scorable = [i for i in eval_set if i.get("route") == "documents" and i.get("gold_span")]
    by_id = {i["id"]: i for i in scorable}

    cfg = frozen_retrieval_config()
    chunks = build_chunks(cfg)
    index = build_index(cfg, chunks)

    if not args.full:
        print_dry_run(client, scorable[:3], index)
        return

    import asyncio

    async_client = AsyncOpenAI(api_key=api_key)

    results = {}
    for model in CANDIDATES:
        print(f"Generating with {model} ({len(scorable)} questions)...")
        rows = generate_for_model(client, model, scorable, index)
        gen_cost = sum(r["cost_usd"] for r in rows)
        mean_latency_ms = 1000.0 * sum(r["latency_s"] for r in rows) / len(rows)

        print(f"Scoring {model} with RAGAS (judge={JUDGE_MODEL})...")
        ragas_scores = asyncio.run(score_ragas(rows, async_client))

        print(f"Scoring {model} with DeepEval (judge={JUDGE_MODEL})...")
        deepeval_scores = score_deepeval(rows)

        refusals = [r for r in rows if is_refusal(r["answer"])]
        correct_abstention_ids = [r["id"] for r in refusals if not gold_in_context(by_id[r["id"]], r["contexts"])]
        incorrect_refusal_ids = [r["id"] for r in refusals if gold_in_context(by_id[r["id"]], r["contexts"])]

        results[model] = {
            "n_queries": len(rows),
            "ragas": ragas_scores,
            "deepeval_hallucination": deepeval_scores["hallucination"],
            "deepeval_g_eval": deepeval_scores["g_eval"],
            "mean_latency_ms": mean_latency_ms,
            "generation_cost_usd": gen_cost,
            "generation_cost_per_query_usd": gen_cost / len(rows),
            "deepeval_judge_cost_usd": deepeval_scores["deepeval_cost_usd"],
            "refusal_analysis": {
                "n_refusals": len(refusals),
                "correct_abstention_ids": correct_abstention_ids,
                "incorrect_refusal_ids": incorrect_refusal_ids,
            },
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    header = f"{'Model':<14}{'Faithful':>10}{'AnsRel':>10}{'CtxPrec':>10}{'CtxRec':>10}{'Halluc':>10}{'G-Eval':>10}{'Lat(ms)':>10}{'$/query':>10}"
    print("\n" + header)
    print("-" * len(header))
    for model, r in results.items():
        print(
            f"{model:<14}{r['ragas']['faithfulness']:>10.3f}{r['ragas']['answer_relevancy']:>10.3f}"
            f"{r['ragas']['context_precision']:>10.3f}{r['ragas']['context_recall']:>10.3f}"
            f"{r['deepeval_hallucination']:>10.3f}{r['deepeval_g_eval']:>10.3f}"
            f"{r['mean_latency_ms']:>10.1f}{r['generation_cost_per_query_usd']:>10.5f}"
        )

    print("\n=== Refusal analysis ===")
    for model, r in results.items():
        ra = r["refusal_analysis"]
        print(f"\n{model}: {ra['n_refusals']} refusal(s) out of {r['n_queries']} questions")
        print(f"  Correct abstention (gold span NOT in retrieved context): {len(ra['correct_abstention_ids'])}")
        print(f"    {ra['correct_abstention_ids']}")
        print(f"  Incorrect refusal (gold span WAS in retrieved context):  {len(ra['incorrect_refusal_ids'])}")
        print(f"    {ra['incorrect_refusal_ids']}")

    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
