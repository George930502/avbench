"""Deterministic question-only visual entity phrase extraction (zero GT metadata access)."""

from __future__ import annotations

import re

# Generic framing words that are NOT visual objects in V*Bench / HR-Bench questions
_FRAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "image",
        "picture",
        "photo",
        "photograph",
        "scene",
        "view",
        "background",
        "foreground",
        "left",
        "right",
        "side",
        "left side",
        "right side",
        "top",
        "bottom",
        "front",
        "back",
        "middle",
        "center",
        "centre",
        "corner",
        "color",
        "colour",
        "material",
        "brand",
        "number",
        "letter",
        "letters",
        "text",
        "word",
        "words",
        "name",
        "title",
        "date",
        "time",
        "kind",
        "type",
        "shape",
        "size",
        "position",
        "direction",
        "state",
        "status",
        "content",
        "meaning",
        "price",
        "year",
        "first",
        "second",
        "third",
        "following",
        "option",
        "options",
        "answer",
        "question",
        "one",
        "two",
        "three",
        "same",
        "other",
        "another",
    }
)

_LEADING_NOISE_RE = re.compile(
    r"^(?:the|a|an|this|that|these|those|some|any|their|his|her|its|our|my)\s+",
    re.IGNORECASE,
)

# Pattern 1: V*Bench relative-position canonical templates
_RP_TEMPLATES: tuple[re.Pattern[str], ...] = (
    # "Is the <X> on the left or right side of the <Y>?"
    re.compile(
        r"\bis\s+(?:the|a|an)\s+(.+?)\s+(?:on\s+the\s+(?:left|right)\s+(?:or\s+(?:left|right)\s+)?side\s+of|"
        r"to\s+the\s+(?:left|right)\s+of|in\s+front\s+of|behind|above|below|under|over|next\s+to|near|beside)\s+"
        r"(?:the|a|an)\s+(.+?)(?:\?|$)",
        re.IGNORECASE,
    ),
    # "Which side of the <Y> is the <X> on?" / "Where is the <X> relative to the <Y>?"
    re.compile(
        r"\b(?:which\s+side\s+of|relative\s+to)\s+(?:the|a|an)\s+(.+?)\s+(?:is|are)\s+(?:the|a|an)\s+(.+?)(?:\s+on|\s+located)?(?:\?|$)",
        re.IGNORECASE,
    ),
    # "Is the <X> closer to the <Y> or the <Z>?"
    re.compile(
        r"\bis\s+(?:the|a|an)\s+(.+?)\s+(?:closer|nearer|farther|further)\s+to\s+(?:the|a|an)\s+(.+?)\s+or\s+(?:the|a|an)\s+(.+?)(?:\?|$)",
        re.IGNORECASE,
    ),
)

# Pattern 2: General noun phrases introduced by determiners ("the <np>", "a <np>", "an <np>")
_DET_NP_RE = re.compile(
    r"\b(?:the|a|an)\s+([a-z0-9][a-z0-9'\-]*(?:\s+[a-z0-9][a-z0-9'\-]*){0,4})",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:is|are|was|were|be|being|been|has|have|had|do|does|did|can|could|will|would|"
    r"on|in|at|of|to|for|with|from|by|about|into|over|under|above|below|behind|beside|near|"
    r"wearing|holding|carrying|standing|sitting|hanging|riding|driving|walking|lying|facing|"
    r"displayed|written|shown|printed|painted|located|placed|parked|attached|connected|"
    r"or|and|that|which|who|where|when|while)\b",
    re.IGNORECASE,
)


def _clean_phrase(raw: str, *, preserve_modifiers: bool = False) -> str:
    s = re.sub(r"[?!.,;:\"\(\)\[\]]+", " ", str(raw)).strip()
    s = re.sub(r"\s+", " ", s)
    if not preserve_modifiers:
        parts = _CLAUSE_SPLIT_RE.split(s, maxsplit=1)
        if parts and parts[0].strip():
            s = parts[0].strip()
    s = _LEADING_NOISE_RE.sub("", s).strip()
    return s


def extract_question_entity_phrases(question: str, *, max_entities: int = 4) -> list[str]:
    """Deterministically extract visual entity phrases from a question (zero GT metadata access).

    Designed for multi-entity attention query decomposition on V*Bench (DA & RP)
    and HR-Bench 4K. Always returns at least 1 non-empty phrase.
    """
    q = re.sub(r"\s+", " ", str(question).strip())
    if not q:
        return ["object"]

    candidates: list[str] = []

    matched_rp = False
    for pat in _RP_TEMPLATES:
        m = pat.search(q)
        if m:
            matched_rp = True
            for grp in m.groups():
                if grp:
                    cleaned = _clean_phrase(grp, preserve_modifiers=True)
                    if cleaned and cleaned.lower() not in _FRAME_STOPWORDS:
                        candidates.append(cleaned)

    if not matched_rp or len(candidates) < 2:
        for m in _DET_NP_RE.finditer(q):
            cleaned = _clean_phrase(m.group(1), preserve_modifiers=False)
            if not cleaned:
                continue
            low = cleaned.lower()
            if low in _FRAME_STOPWORDS:
                continue
            toks = low.split()
            if len(toks) == 1 and toks[0] in _FRAME_STOPWORDS:
                continue
            candidates.append(cleaned)

    deduped: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
        if len(deduped) >= max_entities:
            break

    if not deduped:
        fallback = re.sub(r"^(?:what|which|where|who|how|is|are|does|do)\s+", "", q, flags=re.IGNORECASE)
        fallback = re.sub(r"[?!.,]+$", "", fallback).strip()
        deduped = [fallback[:64] if fallback else "object"]

    return deduped
