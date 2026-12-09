"""Unit tests for all 4 Charter v4.0 scientific-integrity gates in `avbench.core.invariants`.

Includes all 7 historical-bug regression tests migrated from `verify_scientific_invariants.py`
plus edge-case coverage.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from avbench.core.invariants import (
    ProvenanceRecord,
    SupervisionTag,
    U1Certification,
    assert_cal_set_untouched,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
    assert_pinball_minimizer_proper,
    assert_session_disjoint_splits,
    assert_strict_causality,
    assert_zero_bbox_claim,
)


def test_causality_passes_causal_policy() -> None:
    def causal_threshold_policy(scores_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, t_max = scores_nt.shape
        running_min = np.minimum.accumulate(scores_nt, axis=1)
        hit = running_min <= 0.25
        tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max)
        preds = (scores_nt < 0.5).astype(np.float64)
        return tau, running_min, preds

    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(32, 8))
    assert_strict_causality(causal_threshold_policy, x)


def test_causality_catches_retracted_score_argmin_lookahead() -> None:
    def leaky_score_mdr(scores_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Exact reproduction of retracted audit_2_6_cpu_nonvacuous_stopping.py:231-244
        _, t_max = scores_nt.shape
        s_min = scores_nt[:, :-1].min(axis=1)
        idx_min = scores_nt[:, :-1].argmin(axis=1)
        tau = np.where(s_min <= 0.4, idx_min + 1, t_max)
        return tau, scores_nt, scores_nt

    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(32, 8))
    with pytest.raises(AssertionError, match="CAUSALITY VIOLATION"):
        assert_strict_causality(leaky_score_mdr, x)


def test_causality_rejects_1d_input_and_catches_noncausal_scores() -> None:
    def dummy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.ones(x.shape[0], dtype=int), x, x

    with pytest.raises(ValueError, match="ndim >= 2"):
        assert_strict_causality(dummy, np.zeros(10))

    def leaky_score_policy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x.shape
        tau = np.full(n, t_max, dtype=int)
        # Leaks future global mean into all steps
        scores = np.broadcast_to(x.mean(axis=1, keepdims=True), (n, t_max)).copy()
        return tau, scores, x

    x = np.random.default_rng(1).normal(size=(16, 5))
    with pytest.raises(AssertionError, match="scores"):
        assert_strict_causality(leaky_score_policy, x)

    # Boolean array support + cross-sample batch-leakage guard (P1-6)
    def causal_bool_policy(x_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x_b.shape
        return np.full(n, t_max, dtype=int), x_b.astype(np.float64), x_b.astype(np.float64)

    assert_strict_causality(causal_bool_policy, np.array([[True, False, True], [False, True, False]]))

    def batch_leaky_policy(x_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x_f.shape
        tau = np.full(n, t_max, dtype=int)
        # Leaks sample 0's values into all samples via batch mean across axis=0
        batch_mean = x_f.mean(axis=0, keepdims=True)
        scores = np.broadcast_to(batch_mean, (n, t_max)).copy()
        return tau, scores, scores

    with pytest.raises(AssertionError, match="BATCH LEAKAGE"):
        assert_strict_causality(batch_leaky_policy, x)

    # String MCQ predictions must not crash np.allclose (AUDIT2 / CORR-6)
    def causal_str_pred_policy(x_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x_f.shape
        tau = np.full(n, t_max, dtype=int)
        preds = np.where(x_f >= 0.0, "A", "B")
        return tau, x_f, preds

    assert_strict_causality(causal_str_pred_policy, x)


def test_provenance_catches_gt_bbox_mil_mislabeled_zero_bbox() -> None:
    mil_probe = ProvenanceRecord(
        name="SpatialMILLinearProbe",
        tags=frozenset({SupervisionTag.IMAGE_LABEL, SupervisionTag.GT_BBOX}),
    )
    derived_marginal = ProvenanceRecord(
        name="cell_fg_prob_t1",
        tags=frozenset(),
        upstream=(mil_probe,),
    )
    with pytest.raises(AssertionError, match="PROVENANCE VIOLATION"):
        assert_zero_bbox_claim(derived_marginal)

    zero_shot_clip = ProvenanceRecord(name="clip_text_query", tags=frozenset({SupervisionTag.ZERO_SHOT}))
    assert_zero_bbox_claim(zero_shot_clip)


def test_session_disjoint_catches_video_frame_and_item_leakage() -> None:
    def parse_seq(fname: str) -> str:
        return fname.split("_frame_")[0]

    leaky_splits = {
        "Set1_train": ["seqA_frame_001.jpg", "seqA_frame_003.jpg", "seqB_frame_001.jpg"],
        "Set1_cal": ["seqA_frame_002.jpg"],
    }
    with pytest.raises(AssertionError, match="SESSION/VIDEO LEAKAGE"):
        assert_session_disjoint_splits(leaky_splits, parse_seq)

    item_overlap = {
        "train": ["seqA_frame_001.jpg"],
        "test": ["seqA_frame_001.jpg"],
    }
    with pytest.raises(AssertionError, match="SPLIT LEAKAGE"):
        assert_session_disjoint_splits(item_overlap, parse_seq)

    clean_splits = {
        "Set1_train": ["seqA_frame_001.jpg", "seqA_frame_002.jpg"],
        "Set1_cal": ["seqB_frame_001.jpg"],
    }
    assert_session_disjoint_splits(clean_splits, parse_seq)


def test_cal_set_and_metadata_guards() -> None:
    assert_cal_set_untouched(["Set1_train"], cal_split_name="Set1_cal")
    with pytest.raises(AssertionError, match="CALIBRATION LEAKAGE"):
        assert_cal_set_untouched(["Set1_train", "Set1_cal"], cal_split_name="Set1_cal")

    assert_no_forbidden_metadata({"image_path": "x.jpg", "question": "What color is the sign?"})
    with pytest.raises(AssertionError, match="GT METADATA LEAKAGE"):
        assert_no_forbidden_metadata({"image_path": "x.jpg", "question": "q", "target_objects": ["sign"]})
    # Recursive nested dict/list leak + expanded keys (P1-6)
    with pytest.raises(AssertionError, match="meta\\.nested\\[0\\]\\.answer"):
        assert_no_forbidden_metadata({"image_path": "x.jpg", "meta": {"nested": [{"answer": "A"}]}})
    with pytest.raises(AssertionError, match="queried_object"):
        assert_no_forbidden_metadata({"image_path": "x.jpg", "queried_object": "glove"})


def test_pinball_guard_passes_proper_and_catches_retracted_inverted_dtaci() -> None:
    def proper_pinball(beta: np.ndarray, alpha_k: float, alpha: float) -> np.ndarray:
        diff = beta - alpha_k
        return np.where(diff >= 0.0, alpha * diff, (alpha - 1.0) * diff)

    assert_pinball_minimizer_proper(proper_pinball, alpha=0.05)

    def retracted_binary_pinball(beta: np.ndarray, alpha_k: float, alpha: float) -> np.ndarray:
        err_ek = (beta <= alpha).astype(np.float64)
        diff = err_ek - alpha_k
        return np.where(diff >= 0.0, alpha * diff, (1.0 - alpha) * (-diff))

    with pytest.raises(AssertionError, match="IMPROPER PINBALL LOSS"):
        assert_pinball_minimizer_proper(retracted_binary_pinball, alpha=0.05)


def test_no_null_or_nonfinite_nested_structures() -> None:
    assert_no_null_or_nonfinite({"a": [1, 2.5, {"b": True, "c": "ok"}]})
    assert_no_null_or_nonfinite({"optional_reason": None, "val": 1.0}, allow_none=True)
    with pytest.raises(AssertionError, match="NON-FINITE METRIC"):
        assert_no_null_or_nonfinite({"metrics": [0.1, math.nan]})
    with pytest.raises(AssertionError, match="NON-FINITE METRIC"):
        assert_no_null_or_nonfinite({"metrics": [0.1, math.nan], "opt": None}, allow_none=True)
    with pytest.raises(AssertionError, match="NON-FINITE METRIC"):
        assert_no_null_or_nonfinite({"metrics": {"val": math.inf}})
    with pytest.raises(AssertionError, match="NULL METRIC"):
        assert_no_null_or_nonfinite({"metrics": [{"x": None}]})


def test_complete_benchmark_report_guard() -> None:
    valid = {
        "fixed_T": {"T4": 66.08},
        "chance_floor": 34.95,
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": 12.4,
            "joules_per_image": 2.1,
        },
    }
    assert_complete_benchmark_report(valid)

    with pytest.raises(AssertionError, match="NULL METRIC"):
        assert_complete_benchmark_report({**valid, "pareto_auc": None})
    with pytest.raises(AssertionError, match="missing 'fixed_T'"):
        assert_complete_benchmark_report({k: v for k, v in valid.items() if k != "fixed_T"})
    with pytest.raises(AssertionError, match="missing 'chance_floor'"):
        assert_complete_benchmark_report({k: v for k, v in valid.items() if k != "chance_floor"})
    with pytest.raises(AssertionError, match="includes_cpu_crop_and_io"):
        assert_complete_benchmark_report(
            {
                **valid,
                "hardware_profile_b1_e2e": {
                    "includes_cpu_crop_and_io": False,
                    "ms_per_image": 5.0,
                    "joules_per_image": 1.0,
                },
            }
        )
    with pytest.raises(AssertionError, match="invalid B=1"):
        assert_complete_benchmark_report(
            {
                **valid,
                "hardware_profile_b1_e2e": {
                    "includes_cpu_crop_and_io": True,
                    "ms_per_image": 0.0,
                    "joules_per_image": 1.0,
                },
            }
        )

    # Gate 4 shared-GPU quiescence & Tier-1 analytical guards (ADR-0005)
    with pytest.raises(AssertionError, match="HARDWARE CONTAMINATION VIOLATION"):
        assert_complete_benchmark_report(
            {
                **valid,
                "hardware_profile_b1_e2e": {
                    **valid["hardware_profile_b1_e2e"],
                    "u1_certification": U1Certification.CONTENTION_DETECTED.value,
                },
            }
        )

    quiescent_valid = {
        **valid,
        "hardware_profile_b1_e2e": {
            **valid["hardware_profile_b1_e2e"],
            "u1_certification": U1Certification.QUIESCENT_CERTIFIED.value,
            "external_compute_app_count_max": 0,
            "external_graphics_app_count_max": 0,
        },
    }
    assert_complete_benchmark_report(quiescent_valid, require_quiescent_u1=True)

    with pytest.raises(AssertionError, match="QUIESCENCE CERTIFICATION VIOLATION"):
        assert_complete_benchmark_report(valid, require_quiescent_u1=True)

    tier1_valid = {
        "fixed_T": {"T1": 0.5},
        "chance_floor": 0.25,
        "u1_certification": U1Certification.TIER1_FUNCTIONAL_ONLY.value,
        "analytical_u1_proxies": {
            "mean_visual_tokens": 4471.8,
            "mean_forward_passes": 1.0,
            "process_peak_vram_alloc_mb": 19374.0,
        },
    }
    assert_complete_benchmark_report(tier1_valid, require_b1_e2e=False, require_analytical_u1=True)
    with pytest.raises(AssertionError, match="ANALYTICAL U1 VIOLATION"):
        assert_complete_benchmark_report(
            {"fixed_T": {"T1": 0.5}, "chance_floor": 0.25},
            require_b1_e2e=False,
            require_analytical_u1=True,
        )

    # P1-6: CONTENTION_DETECTED must fail even when require_b1_e2e=False, and pre_slice_util > 2% must fail
    with pytest.raises(AssertionError, match="HARDWARE CONTAMINATION VIOLATION"):
        assert_complete_benchmark_report(
            {
                **tier1_valid,
                "hardware_profile_b1_e2e": {"u1_certification": U1Certification.CONTENTION_DETECTED.value},
            },
            require_b1_e2e=False,
            require_analytical_u1=True,
        )
    with pytest.raises(AssertionError, match="pre_slice_gpu_util_pct"):
        assert_complete_benchmark_report(
            {
                **quiescent_valid,
                "hardware_profile_b1_e2e": {
                    **quiescent_valid["hardware_profile_b1_e2e"],
                    "pre_slice_gpu_util_pct": 8.5,
                },
            },
            require_quiescent_u1=True,
        )
    with pytest.raises(AssertionError, match="unexplained_vram_mb_max"):
        assert_complete_benchmark_report(
            {
                **quiescent_valid,
                "hardware_profile_b1_e2e": {
                    **quiescent_valid["hardware_profile_b1_e2e"],
                    "unexplained_vram_mb_max": 2048.0,
                },
            },
            require_quiescent_u1=True,
        )
