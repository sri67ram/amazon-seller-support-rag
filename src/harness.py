"""The ablation harness: chunking, indexing, retrieval, and scoring.

Caching strategy (CLAUDE.md: "cache everything to disk"):
  - parsed pages are cached by src.parsers' own CLI (data/parsed/), and are
    re-parsed on demand here if that cache is missing for a given parser.
  - chunks are cached to cache/chunks/{hash}.json, keyed only by the config
    fields that affect chunking (parser, chunker, chunk_size, overlap).
  - embeddings are cached to cache/embeddings/{hash}.npy, keyed by the chunk
    fields plus embed_model (embeddings don't depend on vector_db choice).
  - the actual vector-DB add/build step is NOT cached: "index build time" is
    itself a Stage 4 ablation metric, so it is timed fresh on every run().

results/ablations.csv is append-only — every run() call adds one row and the
file is never truncated or rewritten.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# The `ecomrag` conda env on Windows ships an openssl activate-script that
# points SSL_CERT_FILE at a path that doesn't exist (envs/ecomrag/ssl/... vs
# the real envs/ecomrag/Library/ssl/...), which crashes any httpx client
# creation in huggingface_hub -- even for fully-cached, offline model loads.
# Self-heal with certifi's bundle rather than hardcoding a machine-specific
# path or requiring the user to fix their global conda config.
if not os.environ.get("SSL_CERT_FILE") or not Path(os.environ["SSL_CERT_FILE"]).exists():
    import certifi

    os.environ["SSL_CERT_FILE"] = certifi.where()

from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

from src.metrics import aggregate, is_hit, mrr_at_10, ndcg_at_3, recall_at_k  # noqa: E402
from src.parsers import PARSERS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_RAW = ROOT / "data" / "raw"
DATA_PARSED = ROOT / "data" / "parsed"
RESULTS_DIR = ROOT / "results"
ABLATIONS_CSV = RESULTS_DIR / "ablations.csv"

_TOKENIZER = tiktoken.get_encoding("cl100k_base")
RERANK_POOL_SIZE = 20
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Semantic chunking always uses this embedding model to decide breakpoints,
# regardless of cfg.embed_model -- chunk cache keys (CHUNK_FIELDS) don't
# include embed_model, so chunk boundaries must not depend on the Stage 3
# embedding-model choice under ablation.
_SEMANTIC_SPLIT_MODEL = "all-MiniLM-L6-v2"
_SEMANTIC_SIM_THRESHOLD = 0.5
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Config:
    parser: str = "pymupdf"  # pypdf | pdfplumber | pymupdf
    chunker: str = "recursive"  # fixed | recursive | semantic
    chunk_size: int = 500  # tokens
    overlap: int = 50  # tokens
    embed_model: str = "all-MiniLM-L6-v2"
    vector_db: str = "chroma"  # chroma | faiss
    mode: str = "dense"  # dense | sparse | hybrid
    merge: str = "rrf"  # rrf | weighted (only used when mode == "hybrid")
    alpha: float = 0.5  # weighted merge only: score = alpha*dense + (1-alpha)*sparse
    rerank: bool = False
    top_k: int = 5
    llm: str = "gpt-4o-mini"


CHUNK_FIELDS = ["parser", "chunker", "chunk_size", "overlap"]
EMBED_FIELDS = CHUNK_FIELDS + ["embed_model"]


def _cfg_hash(cfg: Config, fields: List[str]) -> str:
    payload = json.dumps({f: getattr(cfg, f) for f in fields}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def _token_len(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def _parse_all_docs(parser_name: str) -> Dict[str, List[Dict[str, Any]]]:
    """doc filename -> [{"page", "text"}, ...], reusing data/parsed/ cache."""
    parse_fn = PARSERS[parser_name]
    docs: Dict[str, List[Dict[str, Any]]] = {}
    for pdf_path in sorted(DATA_RAW.glob("*.pdf")):
        cache_path = DATA_PARSED / f"{parser_name}__{pdf_path.stem}.json"
        if cache_path.exists():
            pages = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            pages = parse_fn(pdf_path)
            DATA_PARSED.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
        docs[pdf_path.name] = pages
    return docs


def _chunk_fixed_page(text: str, chunk_size: int, overlap: int) -> List[str]:
    ids = _TOKENIZER.encode(text)
    if not ids:
        return []
    step = max(chunk_size - overlap, 1)
    out: List[str] = []
    i = 0
    n = len(ids)
    while i < n:
        out.append(_TOKENIZER.decode(ids[i : i + chunk_size]))
        if i + chunk_size >= n:
            break
        i += step
    return out


def _chunk_recursive_page(text: str, chunk_size: int, overlap: int) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=_token_len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c for c in splitter.split_text(text) if c.strip()]


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _chunk_semantic_page(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Groups sentences into chunks, splitting where adjacent-sentence cosine
    similarity drops below _SEMANTIC_SIM_THRESHOLD (Kamradt-style breakpoint
    detection) or the running token count would exceed chunk_size, whichever
    comes first. `overlap` tokens' worth of trailing sentences are carried
    into the start of the next chunk, for parity with the other chunkers.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    model = _get_model(_SEMANTIC_SPLIT_MODEL)
    embeddings = _embed_texts(model, sentences)  # L2-normalised -> dot = cosine sim

    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0

    for i, sent in enumerate(sentences):
        sent_tokens = _token_len(sent)
        sim = float(np.dot(embeddings[i], embeddings[i - 1])) if i > 0 else 1.0
        would_overflow = current_tokens + sent_tokens > chunk_size
        semantic_break = sim < _SEMANTIC_SIM_THRESHOLD

        if current and (would_overflow or semantic_break):
            chunks.append(" ".join(current))
            carry: List[str] = []
            carry_tokens = 0
            for prev_sent in reversed(current):
                t = _token_len(prev_sent)
                if carry_tokens + t > overlap:
                    break
                carry.insert(0, prev_sent)
                carry_tokens += t
            current, current_tokens = carry, carry_tokens

        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(cfg: Config) -> List[Dict[str, Any]]:
    """Returns [{"text","doc","page","chunk_id"}, ...], cached to disk.

    All three chunkers split within a page's text only (never spanning a
    page boundary): gold-span hit-testing (src.metrics.is_hit) matches on
    chunk text content, not page number, so this keeps "page" metadata
    exactly correct without affecting retrieval-metric validity.
    """
    cache_path = CACHE_DIR / "chunks" / f"{_cfg_hash(cfg, CHUNK_FIELDS)}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    docs = _parse_all_docs(cfg.parser)
    chunks: List[Dict[str, Any]] = []
    for doc_name, pages in docs.items():
        for page in pages:
            text = page.get("text") or ""
            if not text.strip():
                continue
            if cfg.chunker == "fixed":
                page_chunks = _chunk_fixed_page(text, cfg.chunk_size, cfg.overlap)
            elif cfg.chunker == "recursive":
                page_chunks = _chunk_recursive_page(text, cfg.chunk_size, cfg.overlap)
            elif cfg.chunker == "semantic":
                page_chunks = _chunk_semantic_page(text, cfg.chunk_size, cfg.overlap)
            else:
                raise ValueError(f"unknown chunker: {cfg.chunker!r}")
            for i, chunk_text in enumerate(page_chunks):
                chunks.append(
                    {
                        "text": chunk_text,
                        "doc": doc_name,
                        "page": page["page"],
                        "chunk_id": f"{doc_name}::p{page['page']}::{cfg.chunker}::{i}",
                    }
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    return chunks


# --------------------------------------------------------------------------
# Indexing
# --------------------------------------------------------------------------

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}
_CROSS_ENCODER_CACHE: Dict[str, CrossEncoder] = {}


def _get_model(name: str) -> SentenceTransformer:
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = SentenceTransformer(name)
    return _MODEL_CACHE[name]


def _get_cross_encoder(name: str = DEFAULT_CROSS_ENCODER) -> CrossEncoder:
    if name not in _CROSS_ENCODER_CACHE:
        _CROSS_ENCODER_CACHE[name] = CrossEncoder(name)
    return _CROSS_ENCODER_CACHE[name]


def _embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    vecs = model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
    vecs = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _tokenize_for_bm25(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class BuiltIndex:
    cfg: Config
    chunks: List[Dict[str, Any]]
    embeddings: np.ndarray
    model: SentenceTransformer
    bm25: BM25Okapi
    chroma_collection: Any = None
    faiss_index: Any = None
    build_time_s: float = 0.0


def build_index(cfg: Config, chunks: List[Dict[str, Any]]) -> BuiltIndex:
    """Builds dense (Chroma or FAISS) + BM25 sparse structures over `chunks`.

    Embeddings are L2-normalised at add time and FAISS uses IndexFlatIP, so
    both DBs score cosine similarity -- making R@k genuinely comparable
    between them (Stage 4). If R@3 differs materially between vector_db
    choices for the same embeddings, that indicates a bug, not a real
    quality difference.
    """
    model = _get_model(cfg.embed_model)
    texts = [c["text"] for c in chunks]

    embed_cache_path = CACHE_DIR / "embeddings" / f"{_cfg_hash(cfg, EMBED_FIELDS)}.npy"
    if embed_cache_path.exists():
        embeddings = np.load(embed_cache_path)
    else:
        embeddings = _embed_texts(model, texts)
        embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embed_cache_path, embeddings)

    bm25 = BM25Okapi([_tokenize_for_bm25(t) for t in texts])

    start = time.perf_counter()
    chroma_collection = None
    faiss_index = None
    if cfg.vector_db == "chroma":
        import chromadb

        client = chromadb.EphemeralClient()
        # EphemeralClient() instances share underlying process-wide state, so a
        # fixed collection name collides across repeated build_index() calls
        # (e.g. a run_ablations.py sweep) with "Collection already exists".
        collection_name = f"chunks_{uuid.uuid4().hex}"
        chroma_collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        chroma_collection.add(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings.tolist(),
            documents=texts,
        )
    elif cfg.vector_db == "faiss":
        import faiss

        faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        faiss_index.add(embeddings)
    else:
        raise ValueError(f"unknown vector_db: {cfg.vector_db!r}")
    build_time_s = time.perf_counter() - start

    return BuiltIndex(
        cfg=cfg,
        chunks=chunks,
        embeddings=embeddings,
        model=model,
        bm25=bm25,
        chroma_collection=chroma_collection,
        faiss_index=faiss_index,
        build_time_s=build_time_s,
    )


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


def _dense_search(index: BuiltIndex, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
    if index.cfg.vector_db == "chroma":
        res = index.chroma_collection.query(query_embeddings=[query_vec.tolist()], n_results=k)
        id_to_idx = {c["chunk_id"]: i for i, c in enumerate(index.chunks)}
        ids = res["ids"][0]
        distances = res["distances"][0]
        # hnsw:space="cosine" -> distance = 1 - cosine_similarity
        return [(id_to_idx[cid], 1.0 - dist) for cid, dist in zip(ids, distances)]
    if index.cfg.vector_db == "faiss":
        scores, idxs = index.faiss_index.search(query_vec.reshape(1, -1), k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]
    raise ValueError(f"unknown vector_db: {index.cfg.vector_db!r}")


def _sparse_search(index: BuiltIndex, query: str, k: int) -> List[Tuple[int, float]]:
    scores = index.bm25.get_scores(_tokenize_for_bm25(query))
    top_idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_idx]


def _rrf_merge(
    dense: List[Tuple[int, float]], sparse: List[Tuple[int, float]], top_k: int, k_rrf: int = 60
) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    for rank, (idx, _) in enumerate(sparse, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def _minmax_normalise(pairs: List[Tuple[int, float]]) -> Dict[int, float]:
    if not pairs:
        return {}
    vals = [s for _, s in pairs]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {idx: 1.0 for idx, _ in pairs}
    return {idx: (s - lo) / (hi - lo) for idx, s in pairs}


def _weighted_merge(
    dense: List[Tuple[int, float]], sparse: List[Tuple[int, float]], alpha: float, top_k: int
) -> List[Tuple[int, float]]:
    dense_norm = _minmax_normalise(dense)
    sparse_norm = _minmax_normalise(sparse)
    all_idx = set(dense_norm) | set(sparse_norm)
    scores = {idx: alpha * dense_norm.get(idx, 0.0) + (1 - alpha) * sparse_norm.get(idx, 0.0) for idx in all_idx}
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def _rerank(query: str, candidates: List[Tuple[int, float]], chunks: List[Dict[str, Any]], top_k: int) -> List[Tuple[int, float]]:
    ce = _get_cross_encoder()
    pairs = [[query, chunks[idx]["text"]] for idx, _ in candidates]
    scores = ce.predict(pairs)
    reranked = sorted(zip((idx for idx, _ in candidates), scores), key=lambda x: x[1], reverse=True)
    return [(int(idx), float(score)) for idx, score in reranked[:top_k]]


def retrieve(index: BuiltIndex, query: str, cfg: Config) -> List[Dict[str, Any]]:
    """Returns up to cfg.top_k chunk dicts (each with a "score" key), best first."""
    pool_k = max(cfg.top_k, RERANK_POOL_SIZE) if cfg.rerank else cfg.top_k
    query_vec = _embed_texts(index.model, [query])[0] if cfg.mode in ("dense", "hybrid") else None

    if cfg.mode == "dense":
        candidates = _dense_search(index, query_vec, pool_k)
    elif cfg.mode == "sparse":
        candidates = _sparse_search(index, query, pool_k)
    elif cfg.mode == "hybrid":
        dense_c = _dense_search(index, query_vec, pool_k)
        sparse_c = _sparse_search(index, query, pool_k)
        if cfg.merge == "rrf":
            candidates = _rrf_merge(dense_c, sparse_c, top_k=pool_k)
        elif cfg.merge == "weighted":
            candidates = _weighted_merge(dense_c, sparse_c, cfg.alpha, top_k=pool_k)
        else:
            raise ValueError(f"unknown merge: {cfg.merge!r}")
    else:
        raise ValueError(f"unknown mode: {cfg.mode!r}")

    if cfg.rerank:
        candidates = _rerank(query, candidates, index.chunks, cfg.top_k)
    else:
        candidates = candidates[: cfg.top_k]

    results = []
    for idx, score in candidates:
        chunk = dict(index.chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


# --------------------------------------------------------------------------
# Scoring + the ablations.csv sink
# --------------------------------------------------------------------------


def _grade_chunk(chunk: Dict[str, Any], gold_spans: List[str], gold_doc: str) -> int:
    """Auto relevance grade in {0,1,3} per the NDCG@3 rubric.

    Grade 2 ("same clause/section, partially answers") requires human
    judgement per the methodology and is hand-graded separately, only for
    the final chosen config -- not computed automatically here.
    """
    if any(is_hit(chunk["text"], g) for g in gold_spans):
        return 3
    if chunk["doc"] == gold_doc:
        return 1
    return 0


# Best-case ranking for any query that has a gold span, under the {0,1,3}
# auto-grading rubric: the gold chunk at rank 1, same-document chunks at
# ranks 2-3. Passed to ndcg_at_3 as the fixed ideal (IDCG=4.131) so a miss
# is scored against what should have been retrieved, not against itself.
IDEAL_GRADES_WITH_GOLD = [3, 1, 1]


def _process_query(index: BuiltIndex, item: Dict[str, Any], cfg: Config) -> Optional[Dict[str, Any]]:
    if item.get("route") != "documents" or not item.get("gold_span"):
        return None
    gold_spans = item["gold_span"]
    if isinstance(gold_spans, str):
        gold_spans = [gold_spans]

    start = time.perf_counter()
    retrieved = retrieve(index, item["question"], cfg)
    latency_s = time.perf_counter() - start

    ranked_texts = [c["text"] for c in retrieved]
    grades = [_grade_chunk(c, gold_spans, item["source_doc"]) for c in retrieved[:3]]

    return {
        "id": item["id"],
        "query_type": item.get("query_type", "unknown"),
        "r1": 1 if any(recall_at_k(ranked_texts, g, 1) for g in gold_spans) else 0,
        "r3": 1 if any(recall_at_k(ranked_texts, g, 3) for g in gold_spans) else 0,
        "mrr10": max((mrr_at_10(ranked_texts, g) for g in gold_spans), default=0.0),
        "ndcg3": ndcg_at_3(grades, ideal_grades=IDEAL_GRADES_WITH_GOLD),
        "latency_s": latency_s,
    }


ABLATIONS_FIELDS = [
    "timestamp",
    "parser",
    "chunker",
    "chunk_size",
    "overlap",
    "embed_model",
    "vector_db",
    "mode",
    "merge",
    "alpha",
    "rerank",
    "top_k",
    "llm",
    "n_queries",
    "r1",
    "r3",
    "mrr10",
    "ndcg3",
    "r3_keyword",
    "r3_semantic",
    "mean_latency_ms",
    "index_build_time_s",
]


def _append_ablation_row(row: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not ABLATIONS_CSV.exists()
    with ABLATIONS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATIONS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run(cfg: Config, eval_set: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Runs the full eval set through `cfg`, appends one row to
    results/ablations.csv, and returns that row as a dict.
    """
    chunks = build_chunks(cfg)
    index = build_index(cfg, chunks)

    rows = [r for r in (_process_query(index, item, cfg) for item in eval_set) if r is not None]
    if not rows:
        raise ValueError("no document-routed eval-set items with gold spans were scored")

    agg = aggregate(rows)
    keyword_rows = [r for r in rows if r["query_type"] == "keyword"]
    semantic_rows = [r for r in rows if r["query_type"] == "semantic"]

    row: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{f: getattr(cfg, f) for f in ABLATIONS_FIELDS if hasattr(cfg, f)},
        "n_queries": len(rows),
        "r1": agg["R@1"],
        "r3": agg["R@3"],
        "mrr10": agg["MRR@10"],
        "ndcg3": agg["NDCG@3"],
        "r3_keyword": aggregate(keyword_rows)["R@3"] if keyword_rows else "",
        "r3_semantic": aggregate(semantic_rows)["R@3"] if semantic_rows else "",
        "mean_latency_ms": 1000.0 * sum(r["latency_s"] for r in rows) / len(rows),
        "index_build_time_s": index.build_time_s,
    }
    _append_ablation_row(row)
    return row


def _baseline_config() -> Config:
    """The frozen baseline from CLAUDE.md: PyMuPDF, recursive 500/50,
    all-MiniLM-L6-v2, Chroma, dense-only, no rerank, gpt-4o-mini."""
    return Config(
        parser="pymupdf",
        chunker="recursive",
        chunk_size=500,
        overlap=50,
        embed_model="all-MiniLM-L6-v2",
        vector_db="chroma",
        mode="dense",
        merge="rrf",
        alpha=0.5,
        rerank=False,
        top_k=5,
        llm="gpt-4o-mini",
    )


if __name__ == "__main__":
    eval_set = json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))
    row = run(_baseline_config(), eval_set)
    print(json.dumps(row, indent=2, default=str))
