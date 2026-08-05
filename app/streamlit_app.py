"""Amazon Marketplace Seller Support Assistant -- Streamlit UI.

Thin UI layer over src.pipeline, which owns the actual guardrail + RAG logic
(shared with scripts/run_acceptance_tests.py so both exercise identical
behavior). Run with: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from openai import OpenAI  # noqa: E402

from src.pipeline import FROZEN_CONFIG, answer_question, get_index  # noqa: E402

st.set_page_config(page_title="Amazon Seller Support Assistant", page_icon="\U0001F4E6")


@st.cache_resource
def _get_client() -> OpenAI:
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


@st.cache_resource
def _get_cached_index():
    return get_index()


st.title("Amazon Marketplace Seller Support Assistant")
st.caption(
    "For third-party Amazon sellers: fees, account rules, and code of conduct. "
    "Not a buyer/order-status bot."
)

with st.sidebar:
    st.markdown("**Frozen retrieval config**")
    st.code(
        f"parser: {FROZEN_CONFIG.parser}\n"
        f"chunker: {FROZEN_CONFIG.chunker} ({FROZEN_CONFIG.chunk_size}/{FROZEN_CONFIG.overlap})\n"
        f"embed_model: {FROZEN_CONFIG.embed_model}\n"
        f"vector_db: {FROZEN_CONFIG.vector_db}\n"
        f"mode: {FROZEN_CONFIG.mode} (merge={FROZEN_CONFIG.merge})\n"
        f"rerank: {FROZEN_CONFIG.rerank}\n"
        f"llm: {FROZEN_CONFIG.llm}",
        language=None,
    )

client = _get_client()
index = _get_cached_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            src_line = ", ".join(f"{s['doc']} (p.{s['page']})" for s in msg["sources"])
            st.caption(f"Sources: {src_line}")
        if msg["role"] == "assistant" and msg.get("chunks"):
            with st.expander("Retrieved chunks"):
                for c in msg["chunks"]:
                    st.markdown(f"**{c['doc']} p.{c['page']}** (score={c['score']:.4f})")
                    st.text(c["text"][:500])

question = st.chat_input("Ask about seller fees, policies, or code of conduct...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = answer_question(client, index, question)
        st.markdown(result.answer)

        if result.sources:
            src_line = ", ".join(f"{s['doc']} (p.{s['page']})" for s in result.sources)
            st.caption(f"Sources: {src_line}")

        if result.retrieved_chunks:
            with st.expander("Retrieved chunks"):
                for c in result.retrieved_chunks:
                    st.markdown(f"**{c['doc']} p.{c['page']}** (score={c['score']:.4f})")
                    st.text(c["text"][:500])

        st.caption(f"Route: `{result.route}`" + (f" | confidence: {result.confidence:.3f}" if result.confidence is not None else ""))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": result.sources,
            "chunks": result.retrieved_chunks,
        }
    )
