"""Unit tests for core metrics, hardware profiling fallback, and controlled image transforms."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from avbench.benchmarks.transforms import (
    apply_counterfactual_mask,
    apply_retokenization_upsample,
    apply_vertical_shift,
)
from avbench.core.metrics import (
    compute_auroc,
    compute_brier,
    compute_containment_xyxy,
    compute_dual_object_hit,
    compute_ece,
    compute_iou_xyxy,
    compute_mcnemar_exact,
    compute_trajectory_transitions,
)
from avbench.core.profiling import NVMLPowerMonitor, measure_b1_e2e_profile


def test_ece_and_brier() -> None:
    # Perfectly calibrated binary predictions
    assert compute_ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_brier([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0, abs=1e-9)

    # Completely overconfident wrong predictions
    assert compute_ece([1.0, 1.0], [0, 0]) == pytest.approx(1.0, abs=1e-9)
    assert compute_brier([1.0, 0.0], [0, 1]) == pytest.approx(1.0, abs=1e-9)

    # Empty inputs are safe and finite
    assert compute_ece([], []) == 0.0
    assert compute_brier([], []) == 0.0


def test_auroc_exact_and_ties() -> None:
    # Perfect separation
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    # Reversed separation
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    # Complete tie
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    # Single-class degenerate case stays finite at 0.5
    assert compute_auroc([0.1, 0.9], [1, 1]) == pytest.approx(0.5)


def test_iou_containment_and_dual_object_hit() -> None:
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (5.0, 0.0, 15.0, 10.0)
    # Intersection = 50, Union = 150 -> IoU = 1/3
    assert compute_iou_xyxy(box_a, box_b) == pytest.approx(1.0 / 3.0)
    assert compute_iou_xyxy(box_a, (20.0, 20.0, 30.0, 30.0)) == 0.0

    # Containment: small target inside big crop -> 1.0
    target = (2.0, 2.0, 6.0, 6.0)
    assert compute_containment_xyxy(box_a, target) == pytest.approx(1.0)
    assert compute_containment_xyxy((0.0, 0.0, 4.0, 10.0), target) == pytest.approx(0.5)

    # Dual object hit
    gt1 = (10.0, 10.0, 20.0, 20.0)
    gt2 = (80.0, 80.0, 90.0, 90.0)
    res_one = compute_dual_object_hit([(0.0, 0.0, 30.0, 30.0)], [gt1, gt2], containment_threshold=0.5)
    assert res_one["num_hit_objects"] == 1
    assert res_one["hit_fraction"] == pytest.approx(0.5)
    assert res_one["all_objects_hit"] is False
    assert res_one["any_object_hit"] is True

    res_both = compute_dual_object_hit(
        [(0.0, 0.0, 30.0, 30.0), (75.0, 75.0, 95.0, 95.0)],
        [gt1, gt2],
        containment_threshold=0.5,
    )
    assert res_both["num_hit_objects"] == 2
    assert res_both["all_objects_hit"] is True


def test_trajectory_transitions_and_mcnemar() -> None:
    # 10 samples: 3 C1->C, 2 C1->W, 4 W1->C, 1 W1->W
    s1 = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    sf = [1, 1, 1, 0, 0, 1, 1, 1, 1, 0]
    trans = compute_trajectory_transitions(s1, sf)
    assert trans["c1_c_final"] == 3
    assert trans["c1_w_final"] == 2
    assert trans["w1_c_final"] == 4
    assert trans["w1_w_final"] == 1
    assert trans["net_gain"] == pytest.approx(0.2)
    assert trans["forgetting_rate_given_c1"] == pytest.approx(0.4)
    assert trans["recovery_rate_given_w1"] == pytest.approx(0.8)

    # McNemar exact: 10 discordant (10 vs 0) -> p = 2 * (0.5^10) = 1/512
    a = [True] * 10 + [False] * 5
    b = [False] * 10 + [False] * 5
    mc = compute_mcnemar_exact(a, b)
    assert mc["discordant"] == 10
    assert mc["p_value"] == pytest.approx(2.0 * (0.5**10), rel=1e-6)

    # Zero discordant -> p = 1.0
    mc_eq = compute_mcnemar_exact([True, False], [True, False])
    assert mc_eq["p_value"] == 1.0


def test_retokenization_upsample_preserves_size_and_reduces_hf_detail() -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    out = apply_retokenization_upsample(img, scale_factor=0.5)
    assert out.size == img.size
    assert out.mode == img.mode
    # Downsample->upsample blurs high-frequency random noise
    assert not np.array_equal(np.asarray(out), arr)

    same = apply_retokenization_upsample(img, scale_factor=1.0)
    assert np.array_equal(np.asarray(same), arr)

    with pytest.raises(ValueError, match="scale_factor"):
        apply_retokenization_upsample(img, scale_factor=0.0)


def test_counterfactual_mask_target_vs_random() -> None:
    arr = np.full((100, 100, 3), 200, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    target_box = (10, 10, 30, 30)

    masked_t, boxes_t = apply_counterfactual_mask(img, [target_box], mode="target", fill_value=(0, 0, 0))
    assert boxes_t == [(10, 10, 30, 30)]
    arr_t = np.asarray(masked_t)
    assert np.all(arr_t[10:30, 10:30] == 0)
    assert np.all(arr_t[50:70, 50:70] == 200)

    masked_r, boxes_r = apply_counterfactual_mask(img, [target_box], mode="random", fill_value=(0, 0, 0), seed=42)
    assert len(boxes_r) == 1
    rx1, ry1, rx2, ry2 = boxes_r[0]
    # Area-matched to 20x20 and non-overlapping with target_box
    assert (rx2 - rx1, ry2 - ry1) == (20, 20)
    arr_r = np.asarray(masked_r)
    assert np.all(arr_r[10:30, 10:30] == 200)
    assert np.all(arr_r[ry1:ry2, rx1:rx2] == 0)


def test_vertical_shift_roll_and_pad() -> None:
    arr = np.arange(10 * 4, dtype=np.uint8).reshape(10, 4)
    img = Image.fromarray(arr, mode="L")

    rolled = np.asarray(apply_vertical_shift(img, shift_px=2, mode="roll"))
    assert np.array_equal(rolled[:2], arr[-2:])
    assert np.array_equal(rolled[2:], arr[:-2])

    padded = np.asarray(apply_vertical_shift(img, shift_px=2, mode="pad", pad_value=0))
    assert np.all(padded[:2] == 0)
    assert np.array_equal(padded[2:], arr[:-2])

    padded_up = np.asarray(apply_vertical_shift(img, shift_px=-3, mode="pad", pad_value=255))
    assert np.array_equal(padded_up[:-3], arr[3:])
    assert np.all(padded_up[-3:] == 255)


def test_hardware_profiling_cpu_fallback() -> None:
    with NVMLPowerMonitor(poll_hz=100.0, fallback_watts=12.0) as mon:
        _ = sum(range(1000))
    assert mon._elapsed_s > 0.0

    profile = measure_b1_e2e_profile(lambda x: x * x, [1, 2, 3, 4], warmup=1, poll_hz=100.0, fallback_watts=10.0)
    assert profile.includes_cpu_crop_and_io is True
    assert profile.ms_per_image > 0.0
    assert profile.joules_per_image > 0.0
    assert profile.num_samples == 4
