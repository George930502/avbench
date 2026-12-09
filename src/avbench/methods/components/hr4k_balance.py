"""Deterministic HR-Bench 4K option balancing, OCR filtering, and stratified sampling."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

MCQ_LETTERS: tuple[str, str, str, str] = ("A", "B", "C", "D")

OCR_QUESTION_REGEX = re.compile(
    r"\b(text|word|words|letter|letters|number|numbers|digit|digits|sign|price|read|written|write|"
    r"say|says|name|title|date|time|phone|license|plate|brand|logo|label|year|clock|menu|poster|"
    r"banner|street|road|exit|mile|speed|limit)\b",
    re.IGNORECASE,
)


def is_ocr_question_only(question: str) -> bool:
    """Deterministic question-only OCR/text filter with zero GT metadata access."""
    return bool(OCR_QUESTION_REGEX.search(str(question)))


def build_balanced_hr4k_items(hr4k_items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Construct a deterministic balanced 4-cycle HR-Bench 4K set (25% A / B / C / D).

    Cyclically rotates each 4-choice option dictionary so item ``idx`` places its
    ground-truth option text at ``MCQ_LETTERS[idx % 4]``, preserving all option
    texts and cyclic adjacency without adding or modifying any images.
    """
    balanced: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(hr4k_items):
        item = copy.deepcopy(dict(raw_item))
        inf = item["inference"]
        gt = item["gt_audit_only"]
        opts = inf.get("options", {})
        if isinstance(opts, dict) and all(lbl in opts for lbl in MCQ_LETTERS):
            orig_ans = str(gt["answer"]).strip().lstrip("(").rstrip(").").strip().upper()[:1]
            if orig_ans in MCQ_LETTERS:
                orig_idx = MCQ_LETTERS.index(orig_ans)
                target_idx = idx % 4
                shift = (target_idx - orig_idx) % 4
                new_opts = {MCQ_LETTERS[(i + shift) % 4]: opts[MCQ_LETTERS[i]] for i in range(4)}
                inf["options"] = {lbl: new_opts[lbl] for lbl in MCQ_LETTERS}
                gt["answer"] = MCQ_LETTERS[target_idx]
                gt["balanced_cycle_slot"] = str(target_idx)
        balanced.append(item)
    return balanced


def build_balanced_subset_hr4k(
    items: Sequence[Mapping[str, Any]],
    *,
    is_ocr: bool | None = None,
) -> list[dict[str, Any]]:
    """Filter HR-Bench 4K items by ``is_ocr_question_only`` and balance 25% A/B/C/D within the subset."""
    filtered = [
        item for item in items if is_ocr is None or is_ocr_question_only(str(item["inference"]["question"])) == is_ocr
    ]
    return build_balanced_hr4k_items(filtered)


def select_unique_stratified_items(
    items: Sequence[Mapping[str, Any]],
    *,
    n_total: int = 30,
) -> list[dict[str, Any]]:
    """Select up to ``n_total`` items with strictly unique ``image_path`` stratified across ``category``."""
    seen_paths: set[str] = set()
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        path = str(item["inference"]["image_path"])
        if path in seen_paths:
            continue
        seen_paths.add(path)
        cat = str(item["inference"].get("category", "default"))
        by_cat.setdefault(cat, []).append(dict(item))

    cats = sorted(by_cat.keys())
    selected: list[dict[str, Any]] = []
    cursors = {c: 0 for c in cats}
    while len(selected) < n_total:
        progressed = False
        for c in cats:
            if len(selected) >= n_total:
                break
            if cursors[c] < len(by_cat[c]):
                selected.append(by_cat[c][cursors[c]])
                cursors[c] += 1
                progressed = True
        if not progressed:
            break
    return selected
