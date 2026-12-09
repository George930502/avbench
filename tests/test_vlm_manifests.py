"""Scientific invariant verification tests for tracked VLM benchmark manifests."""

from __future__ import annotations

import collections
import json
from pathlib import Path

from avbench.core.invariants import (
    MAX_RESULT_JSON_BYTES,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_MANIFEST = REPO_ROOT / "results" / "manifests" / "vlm_phase1_frozen.json"
BALANCED_MANIFEST = REPO_ROOT / "results" / "manifests" / "vlm_balanced_canonical.json"


def test_phase1_frozen_manifest_invariants() -> None:
    assert PHASE1_MANIFEST.is_file()
    assert PHASE1_MANIFEST.stat().st_size <= MAX_RESULT_JSON_BYTES
    m = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))
    assert_no_null_or_nonfinite(m, path="vlm_phase1_frozen", allow_none=False)

    for items in m["benchmarks"].values():
        for item in items:
            assert_no_forbidden_metadata(item["inference"])

    assert len(m["benchmarks"]["vstar_bench"]) == 191
    assert len(m["benchmarks"]["hrbench_4k"]) == 400
    assert len(m["benchmarks"]["pope"]) == 300
    assert len(m["benchmarks"]["vstar_absent_stress"]) == 200


def test_balanced_canonical_manifest_scientific_invariants() -> None:
    assert BALANCED_MANIFEST.is_file()
    assert BALANCED_MANIFEST.stat().st_size <= MAX_RESULT_JSON_BYTES
    m = json.loads(BALANCED_MANIFEST.read_text(encoding="utf-8"))
    assert_no_null_or_nonfinite(m, path="vlm_balanced_canonical", allow_none=False)

    for items in m["benchmarks"].values():
        for item in items:
            assert_no_forbidden_metadata(item["inference"])

    vstar = m["benchmarks"]["vstar_bench"]
    assert len(vstar) == 191
    assert collections.Counter(x["gt_audit_only"]["rp_sub_type"] for x in vstar) == {
        "da": 115,
        "rp_dual": 54,
        "rp_single": 22,
    }

    hr4k = m["benchmarks"]["hrbench_4k_v2"]
    assert len(hr4k) == 200
    assert collections.Counter(x["gt_audit_only"]["answer"] for x in hr4k) == {
        "A": 50,
        "B": 50,
        "C": 50,
        "D": 50,
    }
    for flag in (True, False):
        sub = [x for x in hr4k if x["gt_audit_only"]["is_ocr_question_only"] is flag]
        cnts = collections.Counter(x["gt_audit_only"]["answer"] for x in sub)
        assert max(cnts.values()) - min(cnts.values()) <= 1

    pope = m["benchmarks"]["pope_v2"]
    assert len(pope) == 300
    assert m["pope_v2_stats"]["unique_images"] >= 150
    assert m["pope_v2_stats"]["duplicate_image_question_pairs"] == 0

    absent = m["benchmarks"]["vstar_absent_stress_v2"]
    assert len(absent) == 200
    for item in absent:
        assert item["inference"]["id"].startswith("vstar_abs_v2_")
        assert item["inference"]["category"] == "presence_verification"
        if item["gt_audit_only"]["true_presence"] == "target_absent":
            assert item["gt_audit_only"]["gdino_max_box_score"] < 0.25
