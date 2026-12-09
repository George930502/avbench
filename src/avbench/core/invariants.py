"""Reusable Zero-Defect Verification Harness for Active-Vision Experiments.

Import these guards inside every evaluation/experiment script BEFORE saving or citing results,
and run `pytest tests/test_invariants.py` to verify all four automated scientific-integrity gates.

Zero GPU or PyTorch dependency: uses Python standard library + NumPy only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

MAX_RESULT_JSON_BYTES: int = 1_048_576  # 1.0 MiB
LEGACY_NULL_ALLOWED_JSONS: frozenset[str] = frozenset(
    {
        "canvit_repeat_crop_anatomy.json",
        "canvit_write_leakage_anatomy.json",
    }
)

# ---------------------------------------------------------------------------
# Gate 1: Strict Causality Perturbation Guard
# ---------------------------------------------------------------------------


def assert_strict_causality(
    policy_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    inputs_nt: np.ndarray,
    *,
    seed: int = 0,
    atol: float = 0.0,
) -> None:
    """Verify strict causality of a sequential stopping/prediction policy.

    `policy_fn(x)` takes an array `x` of shape `[N, T, ...]` and returns:
      - `stop_steps`: integer array `[N]` in `{1, ..., T}` (1-based stopping step tau)
      - `scores_nt`: float array `[N, T]` (causal stopping statistic S_{1:T})
      - `preds_nt`: array `[N, T, ...]` (causal predictions P_{1:T})

    For every prefix horizon `t in 1..T-1`, randomizing all future entries `x[:, t:, ...]`
    MUST leave:
      1) `stop_steps <= t` (the event I{tau <= t}) and the exact stopping steps of all
         already-stopped samples bit-for-bit identical;
      2) `scores_nt[:, :t]` identical;
      3) `preds_nt[:, :t, ...]` identical.
    Catches future-step `argmin` lookahead (e.g., retracted SCoRE-MDR/SDR) and non-causal peeking.
    """
    arr = np.asarray(inputs_nt)
    if arr.ndim < 2:
        raise ValueError(f"Expected inputs_nt with ndim >= 2 ([N, T, ...]), got shape {arr.shape}")
    _, t_max = arr.shape[0], arr.shape[1]

    base_tau, base_scores, base_preds = policy_fn(arr.copy())
    base_tau = np.asarray(base_tau)
    base_scores = np.asarray(base_scores)
    base_preds = np.asarray(base_preds)

    rng = np.random.default_rng(seed)
    scale = float(np.std(arr)) if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 else 1.0
    scale = max(scale, 1.0)

    for t in range(1, t_max):
        pert = arr.copy()
        noise = rng.normal(loc=0.0, scale=5.0 * scale, size=pert[:, t:].shape)
        if np.issubdtype(pert.dtype, np.floating):
            pert[:, t:] = pert[:, t:] + noise.astype(pert.dtype)
        elif np.issubdtype(pert.dtype, np.bool_):
            pert[:, t:] = rng.integers(0, 2, size=pert[:, t:].shape, dtype=np.int8).astype(bool)
        else:
            pert[:, t:] = rng.integers(0, 100, size=pert[:, t:].shape, dtype=pert.dtype)

        p_tau, p_scores, p_preds = policy_fn(pert)
        p_tau = np.asarray(p_tau)
        p_scores = np.asarray(p_scores)
        p_preds = np.asarray(p_preds)

        base_stopped = base_tau <= t
        pert_stopped = p_tau <= t
        if not np.array_equal(base_stopped, pert_stopped):
            raise AssertionError(
                f"CAUSALITY VIOLATION at prefix t={t}: stopping decision I{{tau <= {t}}} "
                f"changed when perturbing future steps > {t}."
            )
        if not np.array_equal(base_tau[base_stopped], p_tau[base_stopped]):
            raise AssertionError(
                f"CAUSALITY VIOLATION at prefix t={t}: stopping step tau for already-stopped "
                f"samples changed when perturbing future steps > {t}."
            )
        if not np.allclose(base_scores[:, :t], p_scores[:, :t], atol=atol, rtol=0.0):
            raise AssertionError(f"CAUSALITY VIOLATION at prefix t={t}: scores S_{{1:{t}}} depend on future steps.")
        preds_equal = (
            np.allclose(base_preds[:, :t], p_preds[:, :t], atol=atol, rtol=0.0)
            if np.issubdtype(base_preds.dtype, np.number)
            else np.array_equal(base_preds[:, :t], p_preds[:, :t])
        )
        if not preds_equal:
            raise AssertionError(
                f"CAUSALITY VIOLATION at prefix t={t}: predictions P_{{1:{t}}} depend on future steps."
            )

    # Cross-sample batch-isolation check (Charter v5.1: perturbing sample 0 must not alter samples 1..N-1)
    if arr.shape[0] >= 2:
        pert_b = arr.copy()
        if np.issubdtype(pert_b.dtype, np.floating):
            pert_b[0] = pert_b[0] + rng.normal(loc=0.0, scale=5.0 * scale, size=pert_b[0].shape).astype(pert_b.dtype)
        elif np.issubdtype(pert_b.dtype, np.bool_):
            pert_b[0] = ~pert_b[0]
        else:
            pert_b[0] = pert_b[0] + rng.integers(1, 50, size=pert_b[0].shape, dtype=pert_b.dtype)
        b_tau, b_scores, b_preds = policy_fn(pert_b)
        b_tau = np.asarray(b_tau)
        b_scores = np.asarray(b_scores)
        b_preds = np.asarray(b_preds)
        if not np.array_equal(base_tau[1:], b_tau[1:]):
            raise AssertionError("BATCH LEAKAGE VIOLATION: stopping steps tau[1:] changed when perturbing sample 0.")
        if not np.allclose(base_scores[1:], b_scores[1:], atol=atol, rtol=0.0):
            raise AssertionError("BATCH LEAKAGE VIOLATION: scores[1:] changed when perturbing sample 0.")
        batch_preds_equal = (
            np.allclose(base_preds[1:], b_preds[1:], atol=atol, rtol=0.0)
            if np.issubdtype(base_preds.dtype, np.number)
            else np.array_equal(base_preds[1:], b_preds[1:])
        )
        if not batch_preds_equal:
            raise AssertionError("BATCH LEAKAGE VIOLATION: predictions[1:] changed when perturbing sample 0.")


# ---------------------------------------------------------------------------
# Gate 2: Session/Split Isolation, Cal-Set Purity & Supervision Provenance
# ---------------------------------------------------------------------------


class SupervisionTag(str, Enum):
    """Explicit supervision provenance tag required on every learned model/signal."""

    GT_BBOX = "GT_BBOX"
    IMAGE_LABEL = "IMAGE_LABEL"
    ZERO_SHOT = "ZERO_SHOT"
    SELF_SUPERVISED = "SELF_SUPERVISED"


@dataclass(frozen=True)
class ProvenanceRecord:
    """Tracks the complete supervision lineage of a model or derived signal."""

    name: str
    tags: frozenset[SupervisionTag] = field(default_factory=frozenset)
    upstream: tuple[ProvenanceRecord, ...] = ()

    def effective_tags(self) -> frozenset[SupervisionTag]:
        acc = set(self.tags)
        for parent in self.upstream:
            acc.update(parent.effective_tags())
        return frozenset(acc)


def assert_zero_bbox_claim(record: ProvenanceRecord) -> None:
    """Reject any 'zero-bbox' claim if GT_BBOX appears anywhere in the signal's lineage."""
    eff = record.effective_tags()
    if SupervisionTag.GT_BBOX in eff:
        raise AssertionError(
            f"PROVENANCE VIOLATION: '{record.name}' cannot be claimed as zero-bbox because "
            f"its lineage contains {SupervisionTag.GT_BBOX.value} (effective tags: {sorted(t.value for t in eff)})."
        )


def assert_session_disjoint_splits(
    split_to_items: Mapping[str, Iterable[str]],
    session_id_fn: Callable[[str], str],
) -> None:
    """Assert zero item overlap AND zero video-session/sequence overlap across all splits."""
    split_names = list(split_to_items.keys())
    item_sets = {k: set(v) for k, v in split_to_items.items()}
    session_sets = {k: {session_id_fn(x) for x in v} for k, v in item_sets.items()}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            item_ov = item_sets[s1] & item_sets[s2]
            if item_ov:
                raise AssertionError(
                    f"SPLIT LEAKAGE: {len(item_ov)} shared items between '{s1}' and '{s2}' "
                    f"(sample: {sorted(item_ov)[:3]})."
                )
            sess_ov = session_sets[s1] & session_sets[s2]
            if sess_ov:
                raise AssertionError(
                    f"SESSION/VIDEO LEAKAGE: {len(sess_ov)} shared sequences between '{s1}' and '{s2}' "
                    f"(sample: {sorted(sess_ov)[:5]})."
                )


def assert_cal_set_untouched(
    fitted_on_splits: Iterable[str],
    cal_split_name: str = "cal",
) -> None:
    """Ensure no supervised/distribution parameter (T*, ECDF, probe) was fitted on D_cal prior to conformal eval."""
    fitted = set(fitted_on_splits)
    if cal_split_name in fitted:
        raise AssertionError(
            f"CALIBRATION LEAKAGE: Pre-conformal parameters were fitted on '{cal_split_name}' "
            f"(fitted_on_splits={sorted(fitted)}), breaking exchangeability."
        )


DEFAULT_FORBIDDEN_METADATA_KEYS = frozenset(
    {
        "target_objects",
        "target_object",
        "bboxes",
        "bboxes_xywh",
        "bboxes_xyxy",
        "gt_mask",
        "bbox_grid_mask",
        "label",
        "answer",
        "gt_answer",
        "ground_truth",
        "is_target_present",
        "queried_object",
    }
)


def assert_no_forbidden_metadata(
    payload: Mapping[str, Any],
    forbidden_keys: Iterable[str] = DEFAULT_FORBIDDEN_METADATA_KEYS,
) -> None:
    """Recursively ensure inference-time payloads never receive ground-truth annotation metadata."""
    forb = set(forbidden_keys)
    leaked: list[str] = []

    def _scan(obj: Any, prefix: str) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                k_str = str(k)
                path = f"{prefix}.{k_str}" if prefix else k_str
                if k_str in forb:
                    leaked.append(path)
                _scan(v, path)
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                _scan(v, f"{prefix}[{idx}]")

    _scan(payload, "")
    if leaked:
        raise AssertionError(f"GT METADATA LEAKAGE in inference payload: forbidden keys present: {sorted(leaked)}")


# ---------------------------------------------------------------------------
# Gate 3: Algorithmic Mathematical Invariants & Zero-Null/NaN Guard
# ---------------------------------------------------------------------------


def assert_pinball_minimizer_proper(
    pinball_loss_fn: Callable[[np.ndarray, float, float], np.ndarray],
    alpha: float,
    *,
    n_samples: int = 20000,
    tol: float = 0.03,
    seed: int = 42,
) -> None:
    """Verify that an ACI/DtACI pinball loss function achieves its minimum at `alpha_k ~= alpha`
    on continuous critical thresholds `beta ~ Uniform(0, 1)` (catches inverted binary pinball bug).
    """
    rng = np.random.default_rng(seed)
    betas = rng.uniform(0.0, 1.0, size=n_samples)
    grid = np.linspace(0.0, 1.0, 201)
    means = np.array([float(np.mean(pinball_loss_fn(betas, float(a_k), alpha))) for a_k in grid])
    best_a = float(grid[int(np.argmin(means))])
    if abs(best_a - alpha) > tol:
        raise AssertionError(
            f"IMPROPER PINBALL LOSS: empirical minimizer is alpha_k={best_a:.4f}, expected ~{alpha:.4f} (tol={tol})."
        )


def assert_no_null_or_nonfinite(obj: Any, path: str = "root", *, allow_none: bool = False) -> None:
    """Recursively assert that a metrics dictionary/list contains zero NaN/Inf values (and zero None unless `allow_none=True`)."""
    if obj is None:
        if not allow_none:
            raise AssertionError(f"NULL METRIC VIOLATION at '{path}': value is None.")
        return
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"NON-FINITE METRIC VIOLATION at '{path}': value is {obj}.")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_no_null_or_nonfinite(v, f"{path}.{k}", allow_none=allow_none)
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            assert_no_null_or_nonfinite(v, f"{path}[{idx}]", allow_none=allow_none)


# ---------------------------------------------------------------------------
# Gate 4: End-to-End Hardware & Analytical Completeness Guard
# ---------------------------------------------------------------------------


class U1Certification(str, Enum):
    """Hardware-contention certification state for U1 latency/energy profiles."""

    QUIESCENT_CERTIFIED = "QUIESCENT_CERTIFIED"
    CONTENTION_DETECTED = "CONTENTION_DETECTED"
    TIER1_FUNCTIONAL_ONLY = "TIER1_FUNCTIONAL_ONLY"
    UNVERIFIED_LEGACY = "UNVERIFIED_LEGACY"


def assert_complete_benchmark_report(
    report: Mapping[str, Any],
    *,
    require_b1_e2e: bool = True,
    require_fixed_t: bool = True,
    require_chance_floor: bool = True,
    require_quiescent_u1: bool = False,
    require_analytical_u1: bool = False,
) -> None:
    """Validate that an experiment result dictionary includes mandatory scientific-neutrality baselines."""
    assert_no_null_or_nonfinite(report)
    if require_fixed_t and "fixed_T" not in report:
        raise AssertionError("ANALYTICAL COMPLETENESS VIOLATION: missing 'fixed_T' baseline.")
    if require_chance_floor and "chance_floor" not in report:
        raise AssertionError("ANALYTICAL COMPLETENESS VIOLATION: missing 'chance_floor' baseline.")
    if require_analytical_u1:
        proxies = report.get("analytical_u1_proxies")
        if not isinstance(proxies, Mapping):
            raise AssertionError("ANALYTICAL U1 VIOLATION: missing 'analytical_u1_proxies'.")
        for key in ("mean_visual_tokens", "mean_forward_passes", "process_peak_vram_alloc_mb"):
            if key not in proxies or float(proxies[key]) < 0.0:
                raise AssertionError(f"ANALYTICAL U1 VIOLATION: invalid '{key}' in {proxies}.")
    if report.get("u1_certification") == U1Certification.CONTENTION_DETECTED.value:
        raise AssertionError("HARDWARE CONTAMINATION VIOLATION: top-level 'u1_certification' is CONTENTION_DETECTED.")
    hw_maybe = report.get("hardware_profile_b1_e2e")
    if isinstance(hw_maybe, Mapping) and hw_maybe.get("u1_certification") == U1Certification.CONTENTION_DETECTED.value:
        raise AssertionError(
            "HARDWARE CONTAMINATION VIOLATION: 'hardware_profile_b1_e2e' is stamped "
            "CONTENTION_DETECTED and cannot be cited as valid U1."
        )
    if require_b1_e2e:
        hw = hw_maybe
        if not isinstance(hw, Mapping):
            raise AssertionError("HARDWARE COMPLETENESS VIOLATION: missing 'hardware_profile_b1_e2e'.")
        if not hw.get("includes_cpu_crop_and_io", False):
            raise AssertionError(
                "HARDWARE COMPLETENESS VIOLATION: 'hardware_profile_b1_e2e.includes_cpu_crop_and_io' must be True."
            )
        for key in ("ms_per_image", "joules_per_image"):
            if key not in hw or float(hw[key]) <= 0.0:
                raise AssertionError(f"HARDWARE COMPLETENESS VIOLATION: invalid B=1 '{key}' in {hw}.")
        if require_quiescent_u1:
            cert = hw.get("u1_certification")
            if cert != U1Certification.QUIESCENT_CERTIFIED.value:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: expected u1_certification="
                    f"'{U1Certification.QUIESCENT_CERTIFIED.value}', got '{cert}'."
                )
            ext_comp = int(hw.get("external_compute_app_count_max", 1))
            ext_gfx = int(hw.get("external_graphics_app_count_max", 1))
            if ext_comp != 0 or ext_gfx != 0:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: external GPU processes detected "
                    f"(compute={ext_comp}, graphics={ext_gfx})."
                )
            if "pre_slice_gpu_util_pct" in hw and float(hw["pre_slice_gpu_util_pct"]) > 2.0:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: pre_slice_gpu_util_pct={hw['pre_slice_gpu_util_pct']} > 2.0."
                )
            if "pre_slice_mem_util_pct" in hw and float(hw["pre_slice_mem_util_pct"]) > 2.0:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: pre_slice_mem_util_pct={hw['pre_slice_mem_util_pct']} > 2.0."
                )
            if "unexplained_vram_mb" in hw and float(hw["unexplained_vram_mb"]) > 1024.0:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: unexplained_vram_mb={hw['unexplained_vram_mb']} > 1024.0."
                )
            if "unexplained_vram_mb_max" in hw and float(hw["unexplained_vram_mb_max"]) > 1024.0:
                raise AssertionError(
                    f"QUIESCENCE CERTIFICATION VIOLATION: unexplained_vram_mb_max="
                    f"{hw['unexplained_vram_mb_max']} > 1024.0."
                )
