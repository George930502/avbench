"""Epistemic calibration: Visual PMI, conformal null-quantile calibration, and decision gates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np


def compute_tpr_at_fpr(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    max_fpr: float = 0.05,
) -> float:
    """Compute highest achievable true-positive rate subject to empirical FPR <= ``max_fpr``."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    thresholds = np.concatenate(([np.inf], np.unique(s)[::-1]))
    best_tpr = 0.0
    for thr in thresholds:
        pred_pos = s > thr
        fpr = float((pred_pos & (y == 0)).sum()) / float(n_neg)
        if fpr <= max_fpr + 1e-12:
            tpr = float((pred_pos & (y == 1)).sum()) / float(n_pos)
            if tpr > best_tpr:
                best_tpr = tpr
    return float(best_tpr)


def compute_visual_pmi_yesno(
    vis_logprobs: Mapping[str, float],
    blind_logprobs: Mapping[str, float],
) -> float:
    """Compute scalar Blind-subtracted Visual PMI for Yes/No queries."""
    vis_margin = float(vis_logprobs["Yes"]) - float(vis_logprobs["No"])
    blind_margin = float(blind_logprobs["Yes"]) - float(blind_logprobs["No"])
    return float(vis_margin - blind_margin)


def compute_visual_pmi_mcq(
    vis_logprobs: Mapping[str, float],
    blind_logprobs: Mapping[str, float],
) -> tuple[str, dict[str, float]]:
    """Compute Blind-subtracted Visual PMI vector and argmax prediction for MCQ queries."""
    pmi: dict[str, float] = {}
    for opt, v_lp in vis_logprobs.items():
        if opt in blind_logprobs:
            pmi[opt] = float(v_lp) - float(blind_logprobs[opt])
    if not pmi:
        raise ValueError("No overlapping option keys between visual and blind log-probabilities.")
    best_opt = max(pmi.items(), key=lambda kv: kv[1])[0]
    return best_opt, pmi


def calibrate_null_quantile(null_scores: Sequence[float], *, alpha: float = 0.05) -> float:
    """Exact finite-sample split-conformal upper quantile on external label-free D_cal^(0)."""
    arr = np.asarray(null_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("`null_scores` must be non-empty for conformal null calibration.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"`alpha` must lie in (0, 1), got {alpha}.")
    n = arr.size
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    sorted_arr = np.sort(arr)
    return float(sorted_arr[rank - 1])


def format_three_way_absent_prompt(
    question: str,
    obj_name: str,
    framing: Literal["presuppositional", "neutral", "selection_aware", "lr_only"],
    *,
    num_candidates: int = 16,
) -> str:
    """Format absent-target prompt isolating extreme-value crop pareidolia vs. Gricean bias."""
    q = question.strip()
    if framing == "lr_only":
        return f"{q}\nAnswer with a single word: Yes or No."
    if framing == "presuppositional":
        return (
            f"The first image is the full scene. Additional visual information to focus on: "
            f"the second image is a zoomed-in view of the {obj_name}.\n"
            f"{q}\nAnswer with a single word: Yes or No."
        )
    if framing == "neutral":
        return (
            "The first image is a low-resolution full view of the scene, followed by a zoomed-in crop.\n"
            f"{q}\nAnswer with a single word: Yes or No."
        )
    if framing == "selection_aware":
        return (
            f"The first image is the full scene. The second image was automatically selected as the "
            f"highest-scoring patch out of {num_candidates} candidate regions and may show only background "
            f"texture if the queried object is absent. Verify strictly whether the object is genuinely present.\n"
            f"{q}\nAnswer with a single word: Yes or No."
        )
    raise ValueError(f"Unsupported framing: {framing!r}")


def evaluate_p2_00_verdicts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered causal-disentanglement Pass/Falsification gates."""
    p1a = summary.get("p1a", {})
    p1b = summary.get("p1b", {})
    p2 = summary.get("p2", {})
    p3 = summary.get("p3", {})

    qwen_llm_frac = float(p1a.get("qwen_llm_prefill_frac", 0.0))
    qwen_vit_frac = float(p1a.get("qwen_vit_frac", 0.0))
    p1a_pass = qwen_llm_frac >= 0.65 and qwen_vit_frac < 0.50
    p1a_gpu_only_pass = (
        float(p1a.get("qwen_llm_prefill_gpu_frac", qwen_llm_frac)) >= 0.65
        and float(p1a.get("qwen_vit_gpu_frac", qwen_vit_frac)) < 0.50
    )

    p1b_pass = (
        float(p1b.get("qwen_cont_ge_0_5_pct", 0.0)) >= 75.0
        and float(p1b.get("llava_cont_ge_0_5_pct", 0.0)) >= 75.0
        and float(p1b.get("qwen_dual_hit_pct", 0.0)) >= 60.0
        and float(p1b.get("llava_dual_hit_pct", 0.0)) >= 60.0
        and 0.0 < float(p1b.get("qwen_mean_4k_ms", 9999.0)) < 350.0
        and 0.0 < float(p1b.get("llava_mean_4k_ms", 9999.0)) < 350.0
    )

    p2_a_pass = (
        float(p2.get("track_a_qwen_rp_pct", 0.0)) >= 75.0
        and float(p2.get("track_a_llava_rp_pct", 0.0)) >= 67.0
        and float(p2.get("track_a_qwen_da_pct", 0.0)) >= 90.0
        and float(p2.get("track_a_llava_da_pct", 0.0)) >= 90.0
        and float(p2.get("track_a_ocr_drop_pp_max", 99.0)) <= 3.0
    )

    p2_b_pass = (
        float(p2.get("track_b_qwen_rp_pct", 0.0)) >= float(p2.get("native_qwen_rp_pct", 76.32))
        and float(p2.get("track_b_llava_rp_pct", 0.0)) >= float(p2.get("native_llava_rp_pct", 67.11))
        and float(p2.get("track_b_qwen_da_pct", 0.0)) >= 90.0
        and float(p2.get("track_b_llava_da_pct", 0.0)) >= 90.0
        and float(p2.get("track_b_ocr_drop_pp_max", 99.0)) <= 3.0
    )

    p3_pass = (
        float(p3.get("qwen_abs_stress_tau05_vs_raw_tau05_gain_pp", -99.0)) > 0.0
        and float(p3.get("llava_abs_stress_tau05_vs_raw_tau05_gain_pp", -99.0)) > 0.0
        and float(p3.get("qwen_abs_stress_tau05_fp_pct", 100.0)) <= 10.0
        and float(p3.get("llava_abs_stress_tau05_fp_pct", 100.0)) <= 10.0
        and float(p3.get("qwen_pope_tau05_fp_pct", 100.0)) <= 5.0
        and float(p3.get("llava_pope_tau05_fp_pct", 100.0)) <= 5.0
        and float(p3.get("qwen_pope_tau05_pres_acc_pct", 0.0)) >= 75.0
        and float(p3.get("llava_pope_tau05_pres_acc_pct", 0.0)) >= 75.0
        and float(p3.get("qwen_hr4k_delta_pp", -99.0)) >= -1.0
        and float(p3.get("llava_hr4k_delta_pp", -99.0)) >= 0.0
    )

    carrier_viable = p2_a_pass or (p2_b_pass and p1a_pass)
    if carrier_viable and p1b_pass and p3_pass:
        route = "TRACK_D_UNIFIED"
    elif carrier_viable and p1b_pass:
        route = "TRACK_A_RGB" if p2_a_pass else "TRACK_B_TOKEN"
    elif carrier_viable and not p1b_pass:
        if p3_pass:
            route = "TRACK_C_EPISTEMIC_PLUS_LOCATOR_GAP"
        else:
            route = "TRACK_A_NEEDS_LOCATOR" if p2_a_pass else "TRACK_B_NEEDS_LOCATOR"
    elif p3_pass:
        route = "TRACK_C_EPISTEMIC"
    else:
        route = "GATE3_REVIEW"

    return {
        "p1a_pass": p1a_pass,
        "p1a_gpu_only_pass": p1a_gpu_only_pass,
        "p1b_pass": p1b_pass,
        "p2_track_a_pass": p2_a_pass,
        "p2_track_b_pass": p2_b_pass,
        "p3_pass": p3_pass,
        "recommended_route": route,
    }
