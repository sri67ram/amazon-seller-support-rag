"""End-to-end answer pipeline: a two-part guardrail in front of the frozen
RAG config, plus the structured-financial XBRL route.

Shared by app/streamlit_app.py and scripts/run_acceptance_tests.py so both
exercise the exact same guardrail logic -- the acceptance tests are only
meaningful if they test what the app actually does.

Guardrail, part 1 -- query classification (routing, not prompting; CLAUDE.md
hard rule 4): classify BEFORE retrieval into seller_in_scope / buyer_question
/ other_platform / structured_financial. buyer_question and other_platform
refuse immediately, without ever touching the seller-document index.

Guardrail, part 2 -- retrieval-confidence check: even for seller_in_scope,
if the best retrieved chunk's cosine similarity to the query falls below
CONFIDENCE_THRESHOLD, refuse rather than pass thin context to the generator
and hope it self-polices. Stage 8 showed gpt-4o abstained correctly on weak
context (q02) but gpt-4o-mini did not -- the generator can't be trusted to
catch this on its own.

Important, empirically-checked limitation of the confidence check: it is
NOT a reliable scope guardrail by itself. On this corpus, "What are eBay's
seller fees?" scores a HIGHER cosine similarity (0.536) than a genuine
in-scope query like "What is the referral fee structure?" (0.428), because
the vocabulary overlaps heavily (both are about marketplace seller fees).
This is exactly CLAUDE.md's warning that "retrieval will happily return BSA
text for 'where's my order'" -- scope leakage must be caught by
classification (part 1), not similarity thresholding (part 2). The
confidence check's real job is catching "nothing relevant was retrieved at
all" gaps within genuinely in-scope questions, not scope violations.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src import xbrl
from src.harness import Config, _embed_texts, _get_model, build_chunks, build_index, retrieve

ROOT = Path(__file__).resolve().parent.parent
CACHE_LLM_DIR = ROOT / "cache" / "llm"

FROZEN_CONFIG = Config(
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
    llm="gpt-4o-mini",
)

# Heuristic default, not derived from a formal sweep -- see module docstring
# for the empirical numbers (0.08 nonsense, 0.34-0.69 genuine content) that
# motivated 0.35 specifically as a "nothing relevant retrieved" cutoff.
CONFIDENCE_THRESHOLD = 0.35

ROUTES = ("seller_in_scope", "buyer_question", "other_platform", "structured_financial", "greeting")

CLASSIFIER_SYSTEM_PROMPT = """You are a query router for an Amazon third-party SELLER support assistant. Classify the user's message into EXACTLY one category and respond with ONLY the category name, nothing else.

Categories:
- seller_in_scope: a third-party seller's own question about their account, fees, policies, code of conduct, suspension, listings, or Amazon's business practices toward sellers. This includes questions about Amazon's own country-specific marketplaces/sites (e.g. "US Amazon Site", "JP Amazon Site", "CA Amazon Site", "MX Amazon Site", amazon.co.jp, amazon.ca) -- these are Amazon's own regional properties, defined as such in Amazon's seller agreement, NOT other companies.
- buyer_question: a retail customer/buyer's question about their own order, shipment, refund, or purchase (e.g. "where is my order", "my package hasn't arrived").
- other_platform: a question about a genuinely different e-commerce COMPANY (eBay, Etsy, Shopify, Walmart Marketplace, etc.) rather than Amazon. An unfamiliar-sounding name is not enough by itself -- only classify as other_platform if the question is clearly about a competitor, not merely because a term sounds unfamiliar.
- structured_financial: a request for a specific Amazon financial metric or number from SEC filings (e.g. revenue, net sales, net income, total assets, shares outstanding).
- greeting: a greeting, thanks, farewell, or a general meta question about what this assistant can do (e.g. "hello", "hi", "thanks", "what can you help me with?", "who are you?"). This is NOT other_platform -- a message with no topical content at all is a greeting, not a competitor-platform question.

Examples:
"What is the JP Amazon Site?" -> seller_in_scope (Amazon's own Japan marketplace, not another platform).
"Hello" -> greeting
"What can you help me with?" -> greeting

Respond with exactly one of: seller_in_scope, buyer_question, other_platform, structured_financial, greeting"""

RAG_SYSTEM_PROMPT = (
    "You are a support assistant for third-party Amazon sellers. Answer the "
    "question using ONLY the information in the provided context. Cite the "
    "source document by name. If the answer is not in the context, say the "
    "answer is not in the provided documents."
)

BUYER_REFUSAL = (
    "This assistant supports third-party Amazon **sellers** with questions about fees, "
    "policies, and account rules -- it isn't able to help with buyer/retail order "
    "questions like this. For order status, please use Amazon's regular customer service."
)

OTHER_PLATFORM_REFUSAL = (
    "This assistant only covers Amazon seller policies and fees, grounded in Amazon's "
    "own documents -- it can't answer questions about other marketplaces."
)

NO_CONFIDENT_MATCH = (
    "I couldn't find this in the provided documents with enough confidence to answer "
    "reliably. Please rephrase, or check Amazon Seller Central directly."
)

GREETING_RESPONSE = (
    "Hi! I'm here to help third-party Amazon sellers with questions about fees, account "
    "policies, and the code of conduct, grounded in Amazon's own seller agreement "
    "documents. What would you like to know?"
)


@dataclass
class AnswerResult:
    answer: str
    route: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None


def _cached_chat(client: OpenAI, model: str, system_prompt: str, user_prompt: str) -> str:
    key = hashlib.sha256(f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")).hexdigest()[:16]
    cache_path = CACHE_LLM_DIR / f"{model}__{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))["text"]

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = resp.choices[0].message.content
    CACHE_LLM_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"text": text}, ensure_ascii=False, indent=2), encoding="utf-8")
    return text


def classify_query(client: OpenAI, question: str) -> str:
    raw = _cached_chat(client, "gpt-4o-mini", CLASSIFIER_SYSTEM_PROMPT, question).strip().lower()
    for route in ROUTES:
        if route in raw:
            return route
    return "seller_in_scope"  # fail open to retrieval; part 2 is the backstop for weak matches


def retrieval_confidence(model, query: str, chunks: List[Dict[str, Any]]) -> float:
    """Max cosine similarity between the query and retrieved chunk texts,
    using the frozen pipeline's own embedding model. Computed independently
    of the hybrid retrieval "score" field, which is an RRF rank-fusion score
    for this config and not on an interpretable similarity scale.
    """
    if not chunks:
        return 0.0
    query_vec = _embed_texts(model, [query])[0]
    chunk_vecs = _embed_texts(model, [c["text"] for c in chunks])
    return float((chunk_vecs @ query_vec).max())


def _build_rag_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    context = "\n\n".join(f"[{c['doc']} p.{c['page']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer (cite the source document):"


def get_index():
    chunks = build_chunks(FROZEN_CONFIG)
    return build_index(FROZEN_CONFIG, chunks)


def answer_question(client: OpenAI, index, question: str, cfg: Optional[Config] = None) -> AnswerResult:
    """cfg defaults to FROZEN_CONFIG (the final ablation winner). The app lets
    a user override it for exploration; scripts/run_acceptance_tests.py and
    everything else always uses the default, so guardrail behavior tested
    there matches the deployed app exactly.
    """
    cfg = cfg or FROZEN_CONFIG
    route = classify_query(client, question)

    if route == "greeting":
        return AnswerResult(answer=GREETING_RESPONSE, route=route)
    if route == "buyer_question":
        return AnswerResult(answer=BUYER_REFUSAL, route=route)
    if route == "other_platform":
        return AnswerResult(answer=OTHER_PLATFORM_REFUSAL, route=route)
    if route == "structured_financial":
        result = xbrl.answer_structured_financial(question)
        return AnswerResult(answer=result["answer"], route=route)

    # seller_in_scope
    retrieved = retrieve(index, question, cfg)
    embed_model = _get_model(cfg.embed_model)
    confidence = retrieval_confidence(embed_model, question, retrieved)

    if confidence < CONFIDENCE_THRESHOLD:
        return AnswerResult(
            answer=NO_CONFIDENT_MATCH,
            route=route,
            retrieved_chunks=retrieved,
            confidence=confidence,
        )

    prompt = _build_rag_prompt(question, retrieved)
    answer_text = _cached_chat(client, cfg.llm, RAG_SYSTEM_PROMPT, prompt)
    sources = [{"doc": c["doc"], "page": c["page"]} for c in retrieved]
    return AnswerResult(
        answer=answer_text,
        route=route,
        sources=sources,
        retrieved_chunks=retrieved,
        confidence=confidence,
    )
