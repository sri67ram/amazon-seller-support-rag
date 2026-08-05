"""Validate eval/eval_set.json against the parsed PyMuPDF output.

Read-only check: for every eval-set item routed to a document, confirm its
gold_span text actually appears (verbatim, modulo whitespace/case) on the
stated page of that document's PyMuPDF parse. Never modifies eval_set.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import normalise  # noqa: E402

EVAL_SET_PATH = ROOT / "eval" / "eval_set.json"
PARSED_DIR = ROOT / "data" / "parsed"
PARSER = "pymupdf"


def load_parsed_pages(doc_name: str) -> List[Dict[str, Any]] | None:
    stem = Path(doc_name).stem
    parsed_path = PARSED_DIR / f"{PARSER}__{stem}.json"
    if not parsed_path.exists():
        return None
    return json.loads(parsed_path.read_text(encoding="utf-8"))


def main() -> None:
    items = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))

    checked = 0
    passed = 0
    failures: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for item in items:
        item_id = item.get("id", "?")
        route = item.get("route")
        gold_spans = item.get("gold_span")
        source_doc = item.get("source_doc")
        page = item.get("page")

        if route != "documents" or gold_spans is None:
            skipped.append(
                {
                    "id": item_id,
                    "reason": f"route={route!r}, gold_span={gold_spans!r} — not a document-grounded span",
                }
            )
            continue

        if isinstance(gold_spans, str):
            gold_spans = [gold_spans]

        pages = load_parsed_pages(source_doc)
        if pages is None:
            failures.append(
                {
                    "id": item_id,
                    "source_doc": source_doc,
                    "page": page,
                    "span": None,
                    "problem": f"no parsed output found for {source_doc!r} "
                    f"(expected data/parsed/{PARSER}__{Path(source_doc).stem}.json)",
                }
            )
            continue

        page_entry = next((p for p in pages if p.get("page") == page), None)
        if page_entry is None:
            failures.append(
                {
                    "id": item_id,
                    "source_doc": source_doc,
                    "page": page,
                    "span": None,
                    "problem": f"page {page} not found in parsed output "
                    f"(document has {len(pages)} pages)",
                }
            )
            continue

        page_text_norm = normalise(page_entry.get("text", ""))

        for span in gold_spans:
            checked += 1
            span_norm = normalise(span)
            if span_norm and span_norm in page_text_norm:
                passed += 1
            else:
                failures.append(
                    {
                        "id": item_id,
                        "source_doc": source_doc,
                        "page": page,
                        "span": span,
                        "problem": "gold_span not found in normalised page text",
                    }
                )

    print(f"Eval set: {len(items)} items")
    print(f"Gold spans checked (route=documents): {checked}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {len(failures)}")
    print(f"Skipped (non-document route, e.g. structured/XBRL): {len(skipped)}")

    if skipped:
        print("\n--- Skipped items ---")
        for s in skipped:
            print(f"  {s['id']}: {s['reason']}")

    if failures:
        print("\n--- FAILURES ---")
        for f in failures:
            print(f"  {f['id']}  doc={f['source_doc']}  page={f['page']}")
            print(f"    problem: {f['problem']}")
            if f["span"]:
                snippet = f["span"][:150]
                print(f"    gold_span: {snippet!r}")
        print(
            "\nDo NOT edit eval_set.json here — this script only reports. "
            "Fix mismatched spans by re-copying the exact text from the parsed "
            "PyMuPDF JSON for that page."
        )
    else:
        print("\nAll checked gold spans matched their parsed page text.")


if __name__ == "__main__":
    main()
