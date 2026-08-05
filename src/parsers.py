"""PDF parsing backends for Stage 1 of the ablation (parsing strategy).

Each parse_* function takes a PDF path and returns a list of
{"page": int, "text": str} dicts, one per page, 1-indexed to match the
document+page ground-truth convention used in eval/eval_set.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Union

import fitz  # PyMuPDF
import pdfplumber
from pypdf import PdfReader

PathLike = Union[str, Path]

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")


def parse_pypdf(path: PathLike) -> List[Dict[str, Any]]:
    reader = PdfReader(str(path))
    return [
        {"page": i + 1, "text": page.extract_text() or ""}
        for i, page in enumerate(reader.pages)
    ]


def parse_pdfplumber(path: PathLike) -> List[Dict[str, Any]]:
    pages: List[Dict[str, Any]] = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            pages.append({"page": i + 1, "text": page.extract_text() or ""})
    return pages


def parse_pymupdf(path: PathLike) -> List[Dict[str, Any]]:
    doc = fitz.open(str(path))
    try:
        return [{"page": i + 1, "text": doc[i].get_text()} for i in range(len(doc))]
    finally:
        doc.close()


PARSERS = {
    "pypdf": parse_pypdf,
    "pdfplumber": parse_pdfplumber,
    "pymupdf": parse_pymupdf,
}


def _is_clean_page(text: str) -> bool:
    if len(text) <= 100:
        return False
    allowed = sum(1 for c in text if c.isalnum() or c.isspace())
    return (allowed / len(text)) > 0.85


def clean_text_pct(pages: List[Dict[str, Any]]) -> float:
    """Percentage of pages counted as "clean" text extraction.

    A page is clean if BOTH:
      1. its extracted text is longer than 100 characters, AND
      2. the ratio of (alphanumeric + whitespace) characters to total
         characters exceeds 0.85 — i.e. at most 15% of characters are
         symbols/control glyphs, the usual signature of garbled extraction.

    Returns a value in [0, 100]: 100 * (# clean pages) / (# pages).
    This is the definition reported in the Stage 1 ablation table.
    """
    if not pages:
        return 0.0
    clean = sum(1 for p in pages if _is_clean_page(p.get("text") or ""))
    return 100.0 * clean / len(pages)


_MERGED_WORD_PATTERN = re.compile(r"[a-z][A-Z]")


def merged_word_count(pages: List[Dict[str, Any]]) -> int:
    """Count of probable merged-word extraction artifacts.

    A token (whitespace-split) counts as one artifact if it contains a
    lowercase letter immediately followed by an uppercase letter (e.g.
    "Messagingand", "Anyseller") -- a common signature of a PDF extractor
    dropping the space at a column or paragraph break. A token with more
    than one such transition still counts once, since it's one garbled word.
    """
    count = 0
    for p in pages:
        text = p.get("text") or ""
        for token in text.split():
            if _MERGED_WORD_PATTERN.search(token):
                count += 1
    return count


def main() -> None:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(RAW_DIR.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {RAW_DIR}")
        return

    rows: List[Dict[str, Any]] = []
    for parser_name, parser_fn in PARSERS.items():
        total_pages = 0
        total_clean = 0
        for pdf_path in pdf_paths:
            status = "ok"
            try:
                pages = parser_fn(pdf_path)
            except Exception as exc:
                pages = []
                status = f"FAILED: {exc}"

            out_path = PARSED_DIR / f"{parser_name}__{pdf_path.stem}.json"
            out_path.write_text(
                json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            n_clean = sum(1 for p in pages if _is_clean_page(p.get("text") or ""))
            total_pages += len(pages)
            total_clean += n_clean

            rows.append(
                {
                    "parser": parser_name,
                    "file": pdf_path.name,
                    "pages": len(pages),
                    "clean_pct": round(clean_text_pct(pages), 1),
                    "status": status,
                }
            )

        overall_pct = (100.0 * total_clean / total_pages) if total_pages else 0.0
        rows.append(
            {
                "parser": parser_name,
                "file": "TOTAL",
                "pages": total_pages,
                "clean_pct": round(overall_pct, 1),
                "status": "",
            }
        )

    header = f"{'Parser':<12} {'File':<50} {'Pages':>6} {'Clean %':>8}  Status"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['parser']:<12} {row['file']:<50} {row['pages']:>6} "
            f"{row['clean_pct']:>7.1f}%  {row['status']}"
        )


if __name__ == "__main__":
    main()
