"""Amazon Marketplace Seller Support Assistant -- Streamlit UI.

Thin UI layer over src.pipeline, which owns the actual guardrail + RAG logic
(shared with scripts/run_acceptance_tests.py so both exercise identical
behavior). Run with: streamlit run app/streamlit_app.py

The sidebar's retrieval config is interactive for exploration, defaulting to
the frozen ablation winner. scripts/run_acceptance_tests.py always uses the
default (src.pipeline.FROZEN_CONFIG), so acceptance-test results are never
affected by what a user has selected here.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from openai import OpenAI  # noqa: E402

from src.harness import Config, build_chunks, build_index  # noqa: E402
from src.pipeline import FROZEN_CONFIG, answer_question  # noqa: E402

st.set_page_config(page_title="Amazon Seller Support Assistant", page_icon="\U0001F4E6")

PARSER_OPTIONS = ["pypdf", "pdfplumber", "pymupdf"]
CHUNKER_OPTIONS = ["fixed", "recursive", "semantic"]
EMBED_MODEL_OPTIONS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
VECTOR_DB_OPTIONS = ["chroma", "faiss"]
MODE_OPTIONS = ["dense", "sparse", "hybrid"]
MERGE_OPTIONS = ["rrf", "weighted"]
LLM_OPTIONS = ["gpt-4o-mini", "gpt-4o"]

CONFIG_KEYS = [
    "cfg_parser", "cfg_chunker", "cfg_chunk_size", "cfg_overlap", "cfg_embed_model",
    "cfg_vector_db", "cfg_mode", "cfg_merge", "cfg_alpha", "cfg_rerank", "cfg_llm",
]


@st.cache_resource
def _get_client() -> OpenAI:
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


@st.cache_resource(show_spinner="Building retrieval index for this configuration...")
def _build_index_cached(parser, chunker, chunk_size, overlap, embed_model, vector_db, mode, merge, alpha, rerank, top_k):
    cfg = Config(
        parser=parser, chunker=chunker, chunk_size=chunk_size, overlap=overlap,
        embed_model=embed_model, vector_db=vector_db, mode=mode, merge=merge,
        alpha=alpha, rerank=rerank, top_k=top_k, llm=FROZEN_CONFIG.llm,
    )
    chunks = build_chunks(cfg)
    return build_index(cfg, chunks)


def _reset_config() -> None:
    for key in CONFIG_KEYS:
        field = key[len("cfg_"):]
        st.session_state[key] = getattr(FROZEN_CONFIG, field)


def _init_config_defaults() -> None:
    for key in CONFIG_KEYS:
        field = key[len("cfg_"):]
        st.session_state.setdefault(key, getattr(FROZEN_CONFIG, field))


st.title("Amazon Marketplace Seller Support Assistant")
st.caption(
    "For third-party Amazon sellers: fees, account rules, and code of conduct. "
    "Not a buyer/order-status bot."
)

_init_config_defaults()

with st.sidebar:
    st.markdown("**Display options**")
    show_chunks = st.checkbox("Show retrieved chunks", value=False, key="show_chunks")

    st.divider()
    st.markdown("**Retrieval config (defaults = final ablation winner)**")

    parser = st.selectbox("Parser", PARSER_OPTIONS, key="cfg_parser")
    chunker = st.selectbox("Chunker", CHUNKER_OPTIONS, key="cfg_chunker")
    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.number_input("Chunk size", min_value=100, max_value=1500, step=50, key="cfg_chunk_size")
    with col2:
        overlap = st.number_input("Overlap", min_value=0, max_value=300, step=10, key="cfg_overlap")
    embed_model = st.selectbox("Embedding model", EMBED_MODEL_OPTIONS, key="cfg_embed_model")
    vector_db = st.selectbox("Vector DB", VECTOR_DB_OPTIONS, key="cfg_vector_db")
    mode = st.selectbox("Retrieval mode", MODE_OPTIONS, key="cfg_mode")

    if mode == "hybrid":
        merge = st.selectbox("Merge method", MERGE_OPTIONS, key="cfg_merge")
        if merge == "weighted":
            alpha = st.slider("alpha (dense weight)", 0.0, 1.0, key="cfg_alpha")
        else:
            alpha = st.session_state.cfg_alpha
    else:
        merge = st.session_state.cfg_merge
        alpha = st.session_state.cfg_alpha

    rerank = st.checkbox("Rerank (cross-encoder)", key="cfg_rerank")
    llm = st.selectbox("Generation LLM", LLM_OPTIONS, key="cfg_llm")

    st.button("Reset to final config", on_click=_reset_config)

    current_cfg = Config(
        parser=parser, chunker=chunker, chunk_size=chunk_size, overlap=overlap,
        embed_model=embed_model, vector_db=vector_db, mode=mode, merge=merge,
        alpha=alpha, rerank=rerank, top_k=FROZEN_CONFIG.top_k, llm=llm,
    )
    if current_cfg != FROZEN_CONFIG:
        st.warning("Non-default config — results may differ from the evaluation report")

client = _get_client()
index = _build_index_cached(parser, chunker, chunk_size, overlap, embed_model, vector_db, mode, merge, alpha, rerank, FROZEN_CONFIG.top_k)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render_assistant_extras(chunks, route: str, confidence, latency_ms) -> None:
    # route and confidence are still passed in (used internally by the
    # guardrail logic) but are intentionally not shown in the UI -- only
    # latency is.
    if show_chunks and chunks:
        with st.expander("Retrieved chunks"):
            for c in chunks:
                st.markdown(f"**{c['doc']} p.{c['page']}** (score={c['score']:.4f})")
                st.text(c["text"][:500])

    if latency_ms is not None:
        st.caption(f"latency: {latency_ms:.0f}ms")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_assistant_extras(msg["chunks"], msg["route"], msg["confidence"], msg["latency_ms"])

question = st.chat_input("Ask about seller fees, policies, or code of conduct...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start = time.perf_counter()
            result = answer_question(client, index, question, cfg=current_cfg)
            latency_ms = (time.perf_counter() - start) * 1000
        st.markdown(result.answer)
        _render_assistant_extras(result.retrieved_chunks, result.route, result.confidence, latency_ms)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "route": result.route,
            "confidence": result.confidence,
            "chunks": result.retrieved_chunks,
            "latency_ms": latency_ms,
        }
    )
