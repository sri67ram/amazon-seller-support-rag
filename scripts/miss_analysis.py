"""Diagnose R@3=0 misses for the baseline config.

For every document-grounded eval query the baseline retrieval misses, show
what got retrieved instead (top-3, first 200 chars each) and confirm whether
the gold span exists ANYWHERE in the full parsed corpus (not just its
labelled page) -- distinguishing "retrieval ranked it wrong" from "the gold
span isn't where the eval set claims it is."
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.harness import Config, build_chunks, build_index, retrieve  # noqa: E402
from src.metrics import is_hit, recall_at_k  # noqa: E402

EVAL_SET_PATH = ROOT / "eval" / "eval_set.json"
DATA_PARSED = ROOT / "data" / "parsed"
OUT_PATH = ROOT / "docs" / "miss_analysis.md"
PARSER = "pymupdf"


def _load_corpus() -> Dict[str, List[Dict[str, Any]]]:
    """doc name -> parsed pages, using the PyMuPDF output for every PDF."""
    corpus: Dict[str, List[Dict[str, Any]]] = {}
    prefix_len = len(PARSER) + 2  # "pymupdf__"
    for path in sorted(DATA_PARSED.glob(f"{PARSER}__*.json")):
        doc_name = path.stem[prefix_len:] + ".pdf"
        corpus[doc_name] = json.loads(path.read_text(encoding="utf-8"))
    return corpus


def _find_span_in_corpus(gold_span: str, corpus: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    hits = []
    for doc_name, pages in corpus.items():
        for page in pages:
            if is_hit(page.get("text", ""), gold_span):
                hits.append({"doc": doc_name, "page": page["page"]})
    return hits


def main() -> None:
    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    cfg = Config()  # dataclass defaults ARE the CLAUDE.md baseline
    chunks = build_chunks(cfg)
    index = build_index(cfg, chunks)
    corpus = _load_corpus()

    scorable = [i for i in eval_set if i.get("route") == "documents" and i.get("gold_span")]
    misses: List[Dict[str, Any]] = []
    for item in scorable:
        gold_spans = item["gold_span"]
        if isinstance(gold_spans, str):
            gold_spans = [gold_spans]

        retrieved = retrieve(index, item["question"], cfg)
        ranked_texts = [c["text"] for c in retrieved]
        r3 = 1 if any(recall_at_k(ranked_texts, g, 3) for g in gold_spans) else 0
        if r3 == 0:
            misses.append({"item": item, "gold_spans": gold_spans, "top3": retrieved[:3]})

    lines = [
        "# Miss Analysis — R@3 = 0 Queries (baseline config)",
        "",
        f"Baseline: parser={cfg.parser}, chunker={cfg.chunker}, chunk_size={cfg.chunk_size}, "
        f"overlap={cfg.overlap}, embed_model={cfg.embed_model}, vector_db={cfg.vector_db}, "
        f"mode={cfg.mode}, rerank={cfg.rerank}, top_k={cfg.top_k}",
        "",
        f"{len(misses)} of {len(scorable)} document-grounded queries missed (R@3=0).",
        "",
    ]

    for m in misses:
        item = m["item"]
        lines.append(f"## {item['id']}: {item['question']}")
        lines.append("")
        lines.append(f"- query_type: {item.get('query_type')}")
        lines.append(f"- gold doc/page: {item.get('source_doc')} / p.{item.get('page')}")
        lines.append("")
        lines.append("**Top-3 retrieved chunks:**")
        lines.append("")
        for i, c in enumerate(m["top3"], start=1):
            snippet = c["text"][:200].replace("\n", " ")
            lines.append(f"{i}. `{c['doc']} p.{c['page']}` (score={c['score']:.4f})")
            lines.append(f"   > {snippet}")
        lines.append("")
        lines.append("**Gold span search across the full parsed corpus:**")
        lines.append("")
        for g in m["gold_spans"]:
            hits = _find_span_in_corpus(g, corpus)
            snippet = g[:150].replace("\n", " ")
            if hits:
                locations = ", ".join(f"{h['doc']} p.{h['page']}" for h in hits)
                lines.append(f"- `{snippet}` → FOUND in: {locations}")
            else:
                lines.append(f"- `{snippet}` → NOT FOUND anywhere in the parsed corpus")
        lines.append("")
        lines.append("---")
        lines.append("")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_PATH} — {len(misses)} miss(es) documented.")


if __name__ == "__main__":
    main()
