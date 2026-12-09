"""CPU-only unit tests for reusable `avbench.methods.components` and `avbench.core.metrics`."""

from __future__ import annotations

import collections
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from avbench.core.metrics import (
    compute_auroc_and_tpr_at_fpr,
    compute_mcnemar_summary,
    compute_unified_u2_net_gain_ratio,
)
from avbench.methods.components import (
    build_balanced_hr4k_items,
    build_balanced_subset_hr4k,
    build_coordinate_anchored_pool_plan,
    build_isotropic_fovea_canvas,
    calibrate_null_quantile,
    classify_dual_bbox_geometry,
    classify_vstar_rp_distance_bin,
    compute_llava_anyres_unpadded_shape,
    compute_tpr_at_fpr,
    compute_visual_pmi_mcq,
    compute_visual_pmi_yesno,
    evaluate_p2_00_verdicts,
    extract_question_entity_phrases,
    extract_topk_heatmap_boxes_xyxy,
    is_ocr_question_only,
    select_unique_stratified_items,
    separable_monotone_cdf_warp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_MANIFEST = REPO_ROOT / "results" / "manifests" / "vlm_phase1_frozen.json"


def test_ocr_question_only_filter_is_deterministic_and_gt_free() -> None:
    assert is_ocr_question_only("What is the number displayed above the entrance?") is True
    assert is_ocr_question_only("What is written on the white board?") is True
    assert is_ocr_question_only("What is the license plate number of the car?") is True
    assert is_ocr_question_only("What color is the cat sitting on the couch?") is False


def test_balanced_hr4k_items_fixes_ab_skew_and_preserves_gt_text() -> None:
    raw = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))
    hr4k = raw["benchmarks"]["hrbench_4k"]
    bal = build_balanced_hr4k_items(hr4k)
    assert len(bal) == 400
    counts = Counter(x["gt_audit_only"]["answer"] for x in bal)
    assert counts == {"A": 100, "B": 100, "C": 100, "D": 100}
    for orig, rot in zip(hr4k, bal, strict=True):
        orig_text = orig["inference"]["options"][orig["gt_audit_only"]["answer"]]
        rot_text = rot["inference"]["options"][rot["gt_audit_only"]["answer"]]
        assert rot_text == orig_text
        assert set(rot["inference"]["options"].values()) == set(orig["inference"]["options"].values())


def test_build_balanced_subset_hr4k_separates_ocr_and_non_ocr() -> None:
    raw = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))
    hr_c0 = [x for x in raw["benchmarks"]["hrbench_4k"] if str(x["gt_audit_only"].get("cycle_category")) == "0"]
    ocr_bal = build_balanced_subset_hr4k(hr_c0, is_ocr=True)
    non_ocr_bal = build_balanced_subset_hr4k(hr_c0, is_ocr=False)
    assert len(ocr_bal) + len(non_ocr_bal) == 200
    for subset in (ocr_bal, non_ocr_bal):
        counts = collections.Counter(x["gt_audit_only"]["answer"] for x in subset)
        assert max(counts.values()) - min(counts.values()) <= 1


def test_select_unique_stratified_items_deduplicates_images_and_balances_categories() -> None:
    raw = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))
    selected = select_unique_stratified_items(raw["benchmarks"]["hrbench_4k"], n_total=30)
    assert len(selected) == 30
    paths = [x["inference"]["image_path"] for x in selected]
    assert len(set(paths)) == 30
    cat_counts = Counter(x["inference"]["category"] for x in selected)
    assert cat_counts == {"single": 15, "cross": 15}


def test_extract_question_entity_phrases_on_all_vstar_questions() -> None:
    raw = json.loads(PHASE1_MANIFEST.read_text(encoding="utf-8"))
    vstar = raw["benchmarks"]["vstar_bench"]
    da = [x for x in vstar if x["inference"]["category"] == "direct_attributes"]
    rp_dual = [
        x
        for x in vstar
        if x["inference"]["category"] == "relative_position" and len(x["gt_audit_only"]["bboxes_xywh"]) >= 2
    ]
    assert all(len(extract_question_entity_phrases(x["inference"]["question"])) >= 1 for x in da)
    rp_dual_hits = sum(1 for x in rp_dual if len(extract_question_entity_phrases(x["inference"]["question"])) >= 2)
    assert rp_dual_hits == len(rp_dual) == 54


def test_extract_question_entity_phrases_preserves_modifiers() -> None:
    q = "Is the person with white trousers on the left or right side of the person in blue?"
    assert extract_question_entity_phrases(q) == ["person with white trousers", "person in blue"]
    assert extract_question_entity_phrases("") == ["object"]


def test_classify_dual_bbox_geometry_and_distance_bins() -> None:
    assert classify_dual_bbox_geometry([], 1000, 1000) == "single_or_empty"
    assert classify_dual_bbox_geometry([[100, 100, 50, 50]], 1000, 1000) == "single_or_empty"
    assert classify_dual_bbox_geometry([[100, 500, 40, 40], [800, 520, 40, 40]], 1000, 1000) == "axis_aligned"
    assert classify_dual_bbox_geometry([[100, 100, 40, 40], [800, 800, 40, 40]], 1000, 1000) == "diagonal"

    assert classify_vstar_rp_distance_bin([[10, 10, 20, 20]], 1000, 1000)["bin"] == "single_or_empty"
    assert (
        classify_vstar_rp_distance_bin([[0.10, 0.10, 0.05, 0.05], [0.15, 0.10, 0.05, 0.05]], 1000, 1000)["bin"]
        == "dist_le_0.125"
    )
    assert (
        classify_vstar_rp_distance_bin([[0.10, 0.10, 0.05, 0.05], [0.26, 0.10, 0.05, 0.05]], 1000, 1000)["bin"]
        == "dist_0.125_to_0.20"
    )
    assert (
        classify_vstar_rp_distance_bin([[0.10, 0.10, 0.05, 0.05], [0.50, 0.10, 0.05, 0.05]], 1000, 1000)["bin"]
        == "dist_gt_0.20"
    )


def test_separable_monotone_cdf_warp_order_isomorphism_and_identity() -> None:
    arr = np.zeros((200, 300, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, 300, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, 200, dtype=np.uint8)[:, None]
    img = Image.fromarray(arr, mode="RGB")

    warped_id, sx_id, sy_id = separable_monotone_cdf_warp(img, [], out_max_side=150)
    assert warped_id.size == (150, 100)
    assert np.allclose(sx_id, np.linspace(0.0, 299.0, 150))
    assert np.allclose(sy_id, np.linspace(0.0, 199.0, 100))

    warped, sx, sy = separable_monotone_cdf_warp(img, [[120, 80, 30, 20]], out_max_side=150, density_boost=8.0)
    assert warped.size == (150, 100)
    assert np.all(np.diff(sx) > 0.0)
    assert np.all(np.diff(sy) > 0.0)
    assert int(((sx >= 120.0) & (sx <= 150.0)).sum()) > 30


def test_build_isotropic_fovea_canvas_dimensions_and_fallback() -> None:
    arr = np.zeros((400, 800, 3), dtype=np.uint8)
    arr[100:200, 500:700] = (255, 0, 0)
    img = Image.fromarray(arr)

    canvas = build_isotropic_fovea_canvas(img, [[0.625, 0.25, 0.875, 0.50]], target_side=256)
    assert canvas.size == (256, 256)
    assert int(np.asarray(canvas)[128:, :, 0].max()) > 200
    assert build_isotropic_fovea_canvas(img, [], target_side=256).size == (256, 256)


def test_coordinate_anchored_pool_plan_exact_partition_and_zero_mrope_collisions() -> None:
    for gh, gw, stride, boxes in [
        (16, 20, 4, [[0.1, 0.2, 0.1, 0.1], [0.75, 0.7, 0.1, 0.1]]),
        (40, 60, 4, [[0.08, 0.12, 0.04, 0.04], [0.50, 0.50, 0.05, 0.05]]),
        (27, 54, 4, [[0.05, 0.05, 0.05, 0.05]]),
    ]:
        plan = build_coordinate_anchored_pool_plan(
            gh=gh, gw=gw, bboxes_xywh_norm=boxes, pool_stride=stride, min_fg_side=4
        )
        assert plan["num_native_tokens"] == gh * gw
        assert plan["num_compact_tokens"] < gh * gw
        all_indices = [idx for tok in plan["tokens"] for idx in tok["flat_indices"]]
        assert len(all_indices) == gh * gw
        assert set(all_indices) == set(range(gh * gw))
        coords = [(t["center_r"], t["center_c"]) for t in plan["tokens"]]
        assert coords == sorted(coords)
        assert len(set(coords)) == len(coords)


def test_llava_anyres_unpadded_shape_and_topk_heatmap_boxes() -> None:
    assert compute_llava_anyres_unpadded_shape(1500, 2250, num_patch_h=2, num_patch_w=3, base_grid=27) == (54, 81)
    assert compute_llava_anyres_unpadded_shape(1000, 2000, num_patch_h=2, num_patch_w=3, base_grid=27) == (40, 81)
    assert compute_llava_anyres_unpadded_shape(4000, 4000, num_patch_h=4, num_patch_w=4, base_grid=27) == (81, 81)

    hmap = np.zeros((20, 30), dtype=np.float64)
    hmap[2, 3] = 10.0
    hmap[17, 26] = 8.5
    boxes, snr = extract_topk_heatmap_boxes_xyxy(hmap, img_w=3000, img_h=2000, k=2, box_frac=0.25)
    assert len(boxes) == 2 and snr > 5.0
    b1, b2 = boxes
    assert b1[0] <= 350 <= b1[2] and b1[1] <= 250 <= b1[3]
    assert b2[0] <= 2650 <= b2[2] and b2[1] <= 1750 <= b2[3]


def test_visual_pmi_conformal_metrics_and_verdicts() -> None:
    blind = {"Yes": 3.0, "No": 0.0}
    assert compute_visual_pmi_yesno({"Yes": 5.5, "No": 0.0}, blind) == pytest.approx(2.5)
    assert compute_visual_pmi_yesno({"Yes": 2.0, "No": 0.0}, blind) == pytest.approx(-1.0)

    best, pmi = compute_visual_pmi_mcq(
        {"A": 1.0, "B": 2.0, "C": 0.5, "D": 0.2},
        {"A": 0.0, "B": 1.8, "C": 0.0, "D": 0.0},
    )
    assert best == "A" and pmi["A"] == pytest.approx(1.0)
    assert calibrate_null_quantile(list(range(1, 20)), alpha=0.05) == pytest.approx(19.0)
    assert compute_tpr_at_fpr([10.0, 9.0, 8.0, 1.0, 0.0, -1.0], [1, 1, 1, 0, 0, 0], max_fpr=0.05) == pytest.approx(1.0)

    mc = compute_mcnemar_summary([True] * 10 + [False] * 5, [False] * 10 + [False] * 5)
    assert mc["a_only_correct"] == 10 and mc["p_value"] == pytest.approx(2.0 / 1024.0)

    u2 = compute_unified_u2_net_gain_ratio(65.45, 43.46, 80.10)
    assert u2["net_gain_ratio"] == pytest.approx(21.99 / 36.64, abs=1e-4)

    roc = compute_auroc_and_tpr_at_fpr([0.9, 0.8, 0.7, 0.2, 0.1, 0.05], [1, 1, 1, 0, 0, 0], target_fpr=0.05)
    assert roc["auroc"] == pytest.approx(1.0) and roc["tpr_at_target_fpr"] == pytest.approx(1.0)

    all_pass = {
        "p1a": {
            "qwen_llm_prefill_frac": 0.78,
            "qwen_vit_frac": 0.18,
            "qwen_llm_prefill_gpu_frac": 0.82,
            "qwen_vit_gpu_frac": 0.18,
        },
        "p1b": {
            "qwen_cont_ge_0_5_pct": 82.0,
            "llava_cont_ge_0_5_pct": 78.0,
            "qwen_dual_hit_pct": 66.0,
            "llava_dual_hit_pct": 64.0,
            "qwen_mean_4k_ms": 220.0,
            "llava_mean_4k_ms": 240.0,
        },
        "p2": {
            "track_a_qwen_rp_pct": 78.0,
            "track_a_llava_rp_pct": 71.0,
            "track_a_qwen_da_pct": 92.0,
            "track_a_llava_da_pct": 91.0,
            "track_a_ocr_drop_pp_max": 1.5,
        },
        "p3": {
            "qwen_abs_stress_tau05_vs_raw_tau05_gain_pp": 12.0,
            "llava_abs_stress_tau05_vs_raw_tau05_gain_pp": 5.0,
            "qwen_abs_stress_tau05_fp_pct": 6.0,
            "llava_abs_stress_tau05_fp_pct": 8.0,
            "qwen_pope_tau05_fp_pct": 4.0,
            "llava_pope_tau05_fp_pct": 3.0,
            "qwen_pope_tau05_pres_acc_pct": 88.0,
            "llava_pope_tau05_pres_acc_pct": 86.0,
            "qwen_hr4k_delta_pp": 0.5,
            "llava_hr4k_delta_pp": 1.5,
        },
    }
    assert evaluate_p2_00_verdicts(all_pass)["recommended_route"] == "TRACK_D_UNIFIED"
    p1b_fail = {**all_pass, "p1b": {**all_pass["p1b"], "qwen_cont_ge_0_5_pct": 42.0}}
    assert evaluate_p2_00_verdicts(p1b_fail)["recommended_route"] == "TRACK_C_EPISTEMIC_PLUS_LOCATOR_GAP"
