"""Structured XBRL fact table for the `structured_financial` guardrail route.

Per CLAUDE.md: never embed raw XBRL tags as text -- parse into a structured
fact table (concept, value, period, unit) joined to the labels file, and
route financial questions to it instead of the semantic index.

This is a lightweight keyword-matching lookup, not a general financial NLU
system: it's an explicitly minor/bonus route (REQUIREMENT.md calls the XBRL
data an "optional side-question source"), not covered by the 5 acceptance
tests. Good enough to answer "what was Amazon's total net sales" correctly;
not expected to handle arbitrary financial questions perfectly.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
FACTS_PATH = DATA_RAW / "Amazon_Financial_Data_XBRL.xml"
LABELS_PATH = DATA_RAW / "Amazon_Financial_Labels_XBRL.xml"

_XLINK_NS = "{http://www.w3.org/1999/xlink}"
_PREFERRED_LABEL_ROLE_ORDER = ["terseLabel", "label", "totalLabel", "netLabel"]

_STOPWORDS = {
    "what", "whats", "is", "are", "was", "were", "the", "a", "an", "of", "in",
    "on", "for", "to", "and", "or", "amazons", "amazon", "latest", "10k",
    "report", "total", "s", "does", "did", "how", "much", "their",
}


@dataclass(frozen=True)
class Fact:
    concept: str  # e.g. "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    value: str
    period: str  # an instant date, or "start to end" for a duration
    unit: str
    label: str


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _parse_period(period_elem: ET.Element) -> str:
    instant = start = end = None
    for child in period_elem:
        name = _local(child.tag)
        if name == "instant":
            instant = child.text
        elif name == "startDate":
            start = child.text
        elif name == "endDate":
            end = child.text
    return instant if instant else f"{start} to {end}"


def _parse_unit(unit_elem: ET.Element) -> str:
    for child in unit_elem.iter():
        if _local(child.tag) == "measure" and child.text:
            return child.text.split(":")[-1]
    return ""


def parse_labels(path: Path = LABELS_PATH) -> Dict[str, str]:
    """concept -> best human-readable label (prefers terseLabel, else label)."""
    by_concept: Dict[str, Dict[str, str]] = {}
    for _, elem in ET.iterparse(str(path), events=("end",)):
        if _local(elem.tag) != "label":
            continue
        xlink_label = elem.get(f"{_XLINK_NS}label")
        role = elem.get(f"{_XLINK_NS}role") or ""
        text = (elem.text or "").strip()
        if not xlink_label or not xlink_label.startswith("lab_") or not text:
            continue
        rest = xlink_label[len("lab_") :]
        if "_" not in rest:
            continue
        prefix, concept_name = rest.split("_", 1)
        concept = f"{prefix}:{concept_name}"
        role_key = role.rsplit("/", 1)[-1]
        by_concept.setdefault(concept, {})[role_key] = text

    best: Dict[str, str] = {}
    for concept, roles in by_concept.items():
        for preferred in _PREFERRED_LABEL_ROLE_ORDER:
            if preferred in roles:
                best[concept] = roles[preferred]
                break
        else:
            best[concept] = next(iter(roles.values()))
    return best


def parse_facts(path: Path = FACTS_PATH) -> List[Fact]:
    ns_map: Dict[str, str] = {}
    contexts: Dict[str, str] = {}
    units: Dict[str, str] = {}
    raw_facts = []

    for event, elem in ET.iterparse(str(path), events=("start-ns", "end")):
        if event == "start-ns":
            prefix, uri = elem
            ns_map[uri] = prefix
            continue
        name = _local(elem.tag)
        if name == "context":
            period_elem = next((c for c in elem.iter() if _local(c.tag) == "period"), None)
            if period_elem is not None:
                contexts[elem.get("id")] = _parse_period(period_elem)
        elif name == "unit":
            units[elem.get("id")] = _parse_unit(elem)
        elif elem.get("contextRef") is not None:
            uri = elem.tag.split("}")[0].strip("{") if "}" in elem.tag else ""
            prefix = ns_map.get(uri, "")
            concept = f"{prefix}:{name}" if prefix else name
            raw_facts.append(
                {
                    "concept": concept,
                    "value": elem.text,
                    "context_id": elem.get("contextRef"),
                    "unit_id": elem.get("unitRef"),
                }
            )

    labels = parse_labels()
    facts = []
    for rf in raw_facts:
        if rf["value"] is None:
            continue
        facts.append(
            Fact(
                concept=rf["concept"],
                value=rf["value"],
                period=contexts.get(rf["context_id"], "unknown"),
                unit=units.get(rf["unit_id"], "") if rf["unit_id"] else "",
                label=labels.get(rf["concept"], rf["concept"]),
            )
        )
    return facts


@lru_cache(maxsize=1)
def get_facts() -> List[Fact]:
    return parse_facts()


def _keywords(s: str) -> set:
    words = re.findall(r"[a-z0-9]+", s.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def find_best_concept(question: str, facts: List[Fact]) -> Optional[str]:
    q_kw = _keywords(question)
    if not q_kw:
        return None
    labels_by_concept = {f.concept: f.label for f in facts}
    best_concept, best_score = None, 0
    for concept, label in labels_by_concept.items():
        score = len(q_kw & _keywords(label))
        if score > best_score:
            best_score, best_concept = score, concept
    return best_concept


def _period_sort_key(fact: Fact) -> tuple:
    is_duration = " to " in fact.period
    end_date = fact.period.split(" to ")[-1] if is_duration else fact.period
    return (is_duration, end_date)


def latest_fact_for_concept(concept: str, facts: List[Fact]) -> Optional[Fact]:
    candidates = [f for f in facts if f.concept == concept]
    if not candidates:
        return None
    return max(candidates, key=_period_sort_key)


def format_value(value: str, unit: str) -> str:
    try:
        num = float(value)
    except ValueError:
        return value
    unit_upper = unit.upper()
    if unit_upper == "USD":
        if abs(num) >= 1_000_000_000:
            return f"${num / 1_000_000_000:,.1f} billion"
        if abs(num) >= 1_000_000:
            return f"${num / 1_000_000:,.1f} million"
        return f"${num:,.2f}"
    if unit == "shares":
        return f"{num:,.0f} shares"
    if unit == "usdPerShare":
        return f"${num:,.2f} per share"
    return f"{num:,.0f}{(' ' + unit) if unit else ''}"


def answer_structured_financial(question: str) -> Dict[str, str]:
    facts = get_facts()
    concept = find_best_concept(question, facts)
    if concept is None:
        return {
            "answer": (
                "I couldn't match that to a specific figure in Amazon's structured "
                "financial data. Try naming the metric more directly (e.g. "
                "\"net sales\", \"net income\", \"total assets\")."
            ),
            "concept": "",
        }
    fact = latest_fact_for_concept(concept, facts)
    value_str = format_value(fact.value, fact.unit)
    answer = (
        f"{fact.label}: {value_str} (period: {fact.period}), "
        f"from Amazon's XBRL financial filing (concept: {concept})."
    )
    return {"answer": answer, "concept": concept}
