"""Unified scientific metrics for the Six-Axis Active-Vision Evaluation Harness.

Zero GPU or SciPy dependency: uses Python standard library + NumPy only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_ece(
    confidences: Sequence[float] | np.ndarray,
    correctness: Sequence[int | bool | float] | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform confidence bins in [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if conf.shape != corr.shape:
        raise ValueError(f"Shape mismatch: confidences {conf.shape} vs correctness {corr.shape}")
    if conf.size == 0:
        return 0.0
    conf = np.clip(conf, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(conf.size)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(corr[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier(
    probs: Sequence[float] | np.ndarray,
    outcomes: Sequence[int | bool | float] | np.ndarray,
) -> float:
    """Compute Brier score: mean squared error between predicted probabilities and binary outcomes."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError(f"Shape mismatch: probs {p.shape} vs outcomes {y.shape}")
    if p.size == 0:
        return 0.0
    p = np.clip(p, 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_auroc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute exact AUROC using average-rank Mann-Whitney U statistic (handles ties).

    Returns 0.5 if only one class is present in `labels` (degenerate case) so downstream
    reports remain strictly finite.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape:
        raise ValueError(f"Shape mismatch: scores {s.shape} vs labels {y.shape}")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]

    # Assign 1-based average ranks for ties
    n = s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1

    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _box_area_xyxy(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _intersection_area_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) for two `[x1, y1, x2, y2]` boxes."""
    inter = _intersection_area_xyxy(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    area_a = _box_area_xyxy(box_a)
    area_b = _box_area_xyxy(box_b)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def compute_containment_xyxy(crop_box: Sequence[float], target_box: Sequence[float]) -> float:
    """Compute fraction of `target_box` area contained inside `crop_box`: |crop ∩ target| / |target|."""
    target_area = _box_area_xyxy(target_box)
    if target_area <= 0.0:
        return 0.0
    inter = _intersection_area_xyxy(crop_box, target_box)
    return float(inter / target_area)


def compute_dual_object_hit(
    crop_boxes_xyxy: Sequence[Sequence[float]],
    gt_boxes_xyxy: Sequence[Sequence[float]],
    containment_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate single-object vs dual-object spatial coverage across a trajectory of crops.

    A GT object is considered "hit" if at least one crop achieves
    `compute_containment_xyxy(crop, gt_box) >= containment_threshold`.
    """
    n_gt = len(gt_boxes_xyxy)
    if n_gt == 0:
        return {
            "num_gt_objects": 0,
            "num_hit_objects": 0,
            "hit_fraction": 0.0,
            "all_objects_hit": False,
            "any_object_hit": False,
            "per_object_max_containment": [],
        }

    per_obj_max: list[float] = []
    for gt in gt_boxes_xyxy:
        if crop_boxes_xyxy:
            best = max(compute_containment_xyxy(crop, gt) for crop in crop_boxes_xyxy)
        else:
            best = 0.0
        per_obj_max.append(float(best))

    hits = [c >= containment_threshold for c in per_obj_max]
    num_hit = sum(1 for h in hits if h)
    return {
        "num_gt_objects": n_gt,
        "num_hit_objects": num_hit,
        "hit_fraction": float(num_hit / n_gt),
        "all_objects_hit": bool(num_hit == n_gt),
        "any_object_hit": bool(num_hit > 0),
        "per_object_max_containment": per_obj_max,
    }


def compute_trajectory_transitions(
    step1_correct: Sequence[bool | int],
    final_correct: Sequence[bool | int],
) -> dict[str, float | int]:
    """Compute U4 multi-step trajectory transition counts and rates (`C1->W_final`, `W1->C_final`)."""
    s1 = [bool(x) for x in step1_correct]
    sf = [bool(x) for x in final_correct]
    if len(s1) != len(sf):
        raise ValueError(f"Length mismatch: step1_correct ({len(s1)}) vs final_correct ({len(sf)})")

    n = len(s1)
    c1_c_final = sum(1 for a, b in zip(s1, sf, strict=True) if a and b)
    c1_w_final = sum(1 for a, b in zip(s1, sf, strict=True) if a and not b)
    w1_c_final = sum(1 for a, b in zip(s1, sf, strict=True) if not a and b)
    w1_w_final = sum(1 for a, b in zip(s1, sf, strict=True) if not a and not b)

    c1_total = c1_c_final + c1_w_final
    w1_total = w1_c_final + w1_w_final

    return {
        "n": n,
        "c1_c_final": c1_c_final,
        "c1_w_final": c1_w_final,
        "w1_c_final": w1_c_final,
        "w1_w_final": w1_w_final,
        "step1_acc": float(c1_total / n) if n > 0 else 0.0,
        "final_acc": float((c1_c_final + w1_c_final) / n) if n > 0 else 0.0,
        "net_gain": float((w1_c_final - c1_w_final) / n) if n > 0 else 0.0,
        "forgetting_rate_given_c1": float(c1_w_final / c1_total) if c1_total > 0 else 0.0,
        "recovery_rate_given_w1": float(w1_c_final / w1_total) if w1_total > 0 else 0.0,
    }


def compute_mcnemar_exact(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> dict[str, float | int]:
    """Compute exact two-sided McNemar test on paired binary correctness vectors.

    `b`: A correct, B wrong.
    `c`: A wrong, B correct.
    Uses exact binomial sum `2 * sum_{k=0}^{min(b,c)} C(n_disc, k) * 0.5^{n_disc}`
    capped at 1.0, requiring zero external dependencies (no SciPy needed).
    """
    a = [bool(x) for x in correct_a]
    b_vec = [bool(x) for x in correct_b]
    if len(a) != len(b_vec):
        raise ValueError(f"Length mismatch: correct_a ({len(a)}) vs correct_b ({len(b_vec)})")

    both_correct = sum(1 for x, y in zip(a, b_vec, strict=True) if x and y)
    a_only = sum(1 for x, y in zip(a, b_vec, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b_vec, strict=True) if not x and y)
    both_wrong = sum(1 for x, y in zip(a, b_vec, strict=True) if not x and not y)

    n_disc = a_only + b_only
    if n_disc == 0:
        p_value = 1.0
    else:
        k_min = min(a_only, b_only)
        # Compute in log-space for numerical stability when n_disc is large
        log_half_n = -n_disc * math.log(2.0)
        tail = sum(
            math.exp(math.lgamma(n_disc + 1) - math.lgamma(k + 1) - math.lgamma(n_disc - k + 1) + log_half_n)
            for k in range(k_min + 1)
        )
        p_value = min(1.0, 2.0 * tail)

    return {
        "n": len(a),
        "both_correct": both_correct,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_wrong,
        "discordant": n_disc,
        "p_value": float(p_value),
    }


def compute_mcnemar_summary(
    y_a: Sequence[bool | int],
    y_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar summary with paired accuracy percentages and delta_pp."""
    raw = compute_mcnemar_exact(y_a, y_b)
    n = int(raw["n"])
    if n == 0:
        return {
            "n": 0,
            "acc_a_pct": 0.0,
            "acc_b_pct": 0.0,
            "delta_pp": 0.0,
            "a_only_correct": 0,
            "b_only_correct": 0,
            "n_discordant": 0,
            "p_value": 1.0,
        }
    acc_a = 100.0 * sum(bool(v) for v in y_a) / float(n)
    acc_b = 100.0 * sum(bool(v) for v in y_b) / float(n)
    return {
        "n": n,
        "acc_a_pct": round(acc_a, 4),
        "acc_b_pct": round(acc_b, 4),
        "delta_pp": round(acc_a - acc_b, 4),
        "a_only_correct": int(raw["a_only_correct"]),
        "b_only_correct": int(raw["b_only_correct"]),
        "n_discordant": int(raw["discordant"]),
        "p_value": float(raw["p_value"]),
    }


def compute_unified_u2_net_gain_ratio(
    acc_active: float,
    acc_passive_lowres: float,
    acc_passive_native: float,
) -> dict[str, float]:
    """Unified U2 net-gain-ratio: `(acc_active - acc_lowres) / (acc_native - acc_lowres)`."""
    total_gap_pp = float(acc_passive_native) - float(acc_passive_lowres)
    net_gain_pp = float(acc_active) - float(acc_passive_lowres)
    ratio = net_gain_pp / total_gap_pp if abs(total_gap_pp) > 1e-9 else 0.0
    return {
        "total_gap_pp": round(total_gap_pp, 4),
        "net_gain_pp": round(net_gain_pp, 4),
        "net_gain_ratio": round(ratio, 6),
    }


def compute_auroc_and_tpr_at_fpr(
    scores: Sequence[float],
    labels: Sequence[int | bool],
    *,
    target_fpr: float = 0.05,
) -> dict[str, float]:
    """Compute exact trapezoidal AUROC and TPR at `FPR <= target_fpr` (higher score = label 1)."""
    if len(scores) != len(labels) or len(scores) == 0:
        return {"auroc": 0.5, "tpr_at_target_fpr": 0.0, "threshold_at_target_fpr": 0.0}

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {"auroc": 0.5, "tpr_at_target_fpr": 0.0, "threshold_at_target_fpr": 0.0}

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted == 1)[thresh_idx]
    fps = np.cumsum(y_sorted == 0)[thresh_idx]

    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    thresholds = np.r_[float("inf"), s_sorted[thresh_idx]]

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    valid = np.where(fpr <= target_fpr + 1e-12)[0]
    best_i = int(valid[-1]) if valid.size > 0 else 0
    best_thresh = float(thresholds[best_i])
    if not math.isfinite(best_thresh):
        best_thresh = float(np.max(s) + 1e-6)

    return {
        "auroc": round(auroc, 6),
        "tpr_at_target_fpr": round(float(tpr[best_i]), 6),
        "threshold_at_target_fpr": round(best_thresh, 6),
    }
