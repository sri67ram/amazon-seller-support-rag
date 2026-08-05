"""Retrieval and generation metrics shared by every ablation stage.

Ground truth is a verbatim gold text span (not a chunk index — chunk
boundaries change with every parsing/chunking config). A retrieved chunk
counts as a hit if it contains the first ~120 normalised characters of the
gold span; see is_hit().
"""
from __future__ import annotations

import math
import re
from typing import Dict, List

GOLD_PREFIX_LEN = 120

_QUOTE_FOLD = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)


def normalise(s: str) -> str:
    """Lowercase and collapse whitespace, folding two PDF-extraction artifacts
    that would otherwise break verbatim gold-span matching:
      - curly/smart quotes -> straight quotes (legal PDFs are typeset with them)
      - a hyphenated word split across a line break ("bi-\\nweekly") -> rejoined
        ("bi-weekly") instead of gaining a spurious space ("bi- weekly")
    """
    s = s.translate(_QUOTE_FOLD)
    s = re.sub(r"-\s*\n\s*", "-", s)
    return re.sub(r"\s+", " ", s.lower()).strip()


def is_hit(chunk_text: str, gold_span: str) -> bool:
    """True if the first GOLD_PREFIX_LEN chars of the normalised gold span
    appear anywhere in the normalised chunk text.

    Truncating before matching avoids false misses caused by chunk
    boundaries cutting a long gold sentence in half.
    """
    prefix = normalise(gold_span)[:GOLD_PREFIX_LEN]
    if not prefix:
        return False
    return prefix in normalise(chunk_text)


def recall_at_k(ranked_chunks: List[str], gold_span: str, k: int) -> int:
    """1 if the gold span is a hit in any of the top-k ranked chunks, else 0."""
    return 1 if any(is_hit(c, gold_span) for c in ranked_chunks[:k]) else 0


def mrr_at_10(ranked_chunks: List[str], gold_span: str) -> float:
    """1 / rank of the first hit within the top 10 ranked chunks, else 0."""
    for rank, chunk in enumerate(ranked_chunks[:10], start=1):
        if is_hit(chunk, gold_span):
            return 1.0 / rank
    return 0.0


def _dcg(grades: List[int]) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(grades, start=1))


def ndcg_at_3(grades: List[int], ideal_grades: List[int]) -> float:
    """NDCG@3 from graded relevance (0-3) of the top-3 ranked chunks.

    DCG@3 = sum(relevance_i / log2(rank_i + 1)) for i=1..3.
    NDCG@3 = DCG@3 / ideal-DCG@3, where ideal_grades is supplied by the
    caller rather than derived by sorting `grades`. Deriving IDCG from the
    retrieved grades silently rewards misses: if every retrieved chunk is
    mediocre-but-uniform (e.g. grades=[1,1,1] because the gold chunk was
    never retrieved), sorting gives ideal=[1,1,1] too, so DCG==IDCG and
    NDCG@3 reports a false 1.0. The caller should pass the true best-case
    ranking for that query (e.g. [3, 1, 1], IDCG=4.131, for any query that
    has a gold span under the {0,1,3} auto-grading rubric) so a miss is
    scored against what *should* have been retrieved, not against itself.
    """
    ideal_dcg = _dcg(ideal_grades[:3])
    if not ideal_dcg:
        return 0.0
    return _dcg(grades[:3]) / ideal_dcg


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Mean R@1, R@3, MRR@10, NDCG@3 across per-query rows.

    Each row is one eval query's metrics, keyed "r1", "r3", "mrr10", "ndcg3"
    (the outputs of recall_at_k(..., k=1), recall_at_k(..., k=3),
    mrr_at_10(...), and ndcg_at_3(...) respectively).
    """
    if not rows:
        return {"R@1": 0.0, "R@3": 0.0, "MRR@10": 0.0, "NDCG@3": 0.0}
    n = len(rows)
    return {
        "R@1": sum(r["r1"] for r in rows) / n,
        "R@3": sum(r["r3"] for r in rows) / n,
        "MRR@10": sum(r["mrr10"] for r in rows) / n,
        "NDCG@3": sum(r["ndcg3"] for r in rows) / n,
    }
