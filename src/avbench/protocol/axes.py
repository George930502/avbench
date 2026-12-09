"""Six-Axis Forensic Evaluation Protocol (U2-U5 axis evaluators).

Computes standardized, strictly finite metrics across:
  - U2: Accuracy, calibration (ECE, Brier), chance-floor margin, per-category breakdown.
  - U3: Absent-target stress (abstention/false-positive rate, AUROC) & dual-object spatial hit.
  - U4: Multi-step trajectory transitions (`C1->W_final` forgetting vs `W1->C_final` recovery).
  - U5: Spatial faithfulness (target-mask vs area-matched random-mask accuracy drop + McNemar p-value).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from avbench.core.metrics import (
    compute_auroc,
    compute_brier,
    compute_dual_object_hit,
    compute_ece,
    compute_mcnemar_exact,
    compute_trajectory_transitions,
)
from avbench.core.schema import AdapterOutput, AuditGroundTruth, AxisSummary


def _normalize_answer(ans: str) -> str:
    return ans.strip().upper()


def _is_correct(output: AdapterOutput, gt: AuditGroundTruth) -> bool:
    return _normalize_answer(output.prediction) == _normalize_answer(gt.answer)


class SixAxisEvaluator:
    """Reusable evaluator for axes U2, U3, U4, and U5 of the Six-Axis protocol."""

    @staticmethod
    def evaluate_u2_accuracy(
        outputs: Sequence[AdapterOutput],
        ground_truths: Sequence[AuditGroundTruth],
        *,
        chance_floor: float = 0.0,
        categories: Sequence[str] | None = None,
    ) -> AxisSummary:
        """Compute U2 accuracy, ECE, Brier score, and per-category breakdown."""
        if len(outputs) != len(ground_truths):
            raise ValueError(f"Length mismatch: outputs ({len(outputs)}) vs ground_truths ({len(ground_truths)})")

        n = len(outputs)
        correct_flags = [1 if _is_correct(o, g) else 0 for o, g in zip(outputs, ground_truths, strict=True)]
        confidences = [float(o.confidence) for o in outputs]

        acc = float(sum(correct_flags) / n) if n > 0 else 0.0
        ece = compute_ece(confidences, correct_flags)
        brier = compute_brier(confidences, correct_flags)

        metrics: dict[str, float | int | str | bool] = {
            "n": n,
            "accuracy": acc,
            "chance_floor": float(chance_floor),
            "above_chance_margin": float(acc - chance_floor),
            "ece": ece,
            "brier": brier,
            "mean_confidence": float(sum(confidences) / n) if n > 0 else 0.0,
            "mean_tokens": float(sum(o.total_tokens for o in outputs) / n) if n > 0 else 0.0,
        }

        if categories is not None:
            if len(categories) != n:
                raise ValueError(f"Length mismatch: categories ({len(categories)}) vs outputs ({n})")
            by_cat: dict[str, list[int]] = defaultdict(list)
            for cat, c in zip(categories, correct_flags, strict=True):
                by_cat[cat].append(c)
            for cat, vals in sorted(by_cat.items()):
                metrics[f"acc_{cat}"] = float(sum(vals) / len(vals)) if vals else 0.0

        return AxisSummary(axis="U2_accuracy_and_calibration", metrics=metrics)

    @staticmethod
    def evaluate_u3_absent_and_dual(
        outputs: Sequence[AdapterOutput],
        ground_truths: Sequence[AuditGroundTruth],
        *,
        containment_threshold: float = 0.5,
    ) -> AxisSummary:
        """Compute U3 absent-target stress metrics and dual-object spatial hit rates."""
        if len(outputs) != len(ground_truths):
            raise ValueError(f"Length mismatch: outputs ({len(outputs)}) vs ground_truths ({len(ground_truths)})")

        n = len(outputs)
        present_labels = [1 if g.is_target_present else 0 for g in ground_truths]
        presence_scores = [float(o.resolved_presence_score) for o in outputs]
        auroc_presence = compute_auroc(presence_scores, present_labels)

        absent_indices = [i for i, g in enumerate(ground_truths) if not g.is_target_present]
        present_indices = [i for i, g in enumerate(ground_truths) if g.is_target_present]

        absent_acc = (
            float(sum(1 for i in absent_indices if _is_correct(outputs[i], ground_truths[i])) / len(absent_indices))
            if absent_indices
            else 0.0
        )
        present_acc = (
            float(sum(1 for i in present_indices if _is_correct(outputs[i], ground_truths[i])) / len(present_indices))
            if present_indices
            else 0.0
        )
        absent_abstention_rate = (
            float(sum(1 for i in absent_indices if outputs[i].abstained) / len(absent_indices))
            if absent_indices
            else 0.0
        )

        # Dual-object spatial hit (for samples with >= 2 GT boxes) and any-object hit (for samples with >= 1 GT box)
        single_or_multi_hits: list[float] = []
        dual_all_hits: list[int] = []
        for out, gt in zip(outputs, ground_truths, strict=True):
            gt_boxes = gt.bboxes_xyxy
            if not gt_boxes:
                continue
            hit_info = compute_dual_object_hit(
                out.resolved_crop_bboxes_xyxy,
                gt_boxes,
                containment_threshold=containment_threshold,
            )
            single_or_multi_hits.append(float(hit_info["hit_fraction"]))
            if len(gt_boxes) >= 2:
                dual_all_hits.append(1 if hit_info["all_objects_hit"] else 0)

        metrics: dict[str, float | int | str | bool] = {
            "n": n,
            "n_present": len(present_indices),
            "n_absent": len(absent_indices),
            "present_accuracy": present_acc,
            "absent_accuracy": absent_acc,
            "absent_abstention_rate": absent_abstention_rate,
            "presence_confidence_auroc": auroc_presence,
            "n_with_gt_boxes": len(single_or_multi_hits),
            "mean_box_hit_fraction": (
                float(sum(single_or_multi_hits) / len(single_or_multi_hits)) if single_or_multi_hits else 0.0
            ),
            "n_dual_object": len(dual_all_hits),
            "dual_object_all_hit_rate": float(sum(dual_all_hits) / len(dual_all_hits)) if dual_all_hits else 0.0,
        }
        return AxisSummary(axis="U3_absent_and_dual_object", metrics=metrics)

    @staticmethod
    def evaluate_u4_trajectory(
        outputs: Sequence[AdapterOutput],
        ground_truths: Sequence[AuditGroundTruth],
    ) -> AxisSummary:
        """Compute U4 step-1 vs final trajectory transitions (`C1->W_final`, `W1->C_final`)."""
        if len(outputs) != len(ground_truths):
            raise ValueError(f"Length mismatch: outputs ({len(outputs)}) vs ground_truths ({len(ground_truths)})")

        step1_correct = [
            _normalize_answer(o.resolved_initial_prediction) == _normalize_answer(g.answer)
            for o, g in zip(outputs, ground_truths, strict=True)
        ]
        final_correct = [_is_correct(o, g) for o, g in zip(outputs, ground_truths, strict=True)]
        trans = compute_trajectory_transitions(step1_correct, final_correct)

        n = len(outputs)
        mean_steps = float(sum(max(1, len(o.step_traces)) for o in outputs) / n) if n > 0 else 0.0
        metrics: dict[str, float | int | str | bool] = {**trans, "mean_steps": mean_steps}
        return AxisSummary(axis="U4_trajectory_dynamics", metrics=metrics)

    @staticmethod
    def evaluate_u5_spatial_faithfulness(
        clean_outputs: Sequence[AdapterOutput],
        target_masked_outputs: Sequence[AdapterOutput],
        random_masked_outputs: Sequence[AdapterOutput],
        ground_truths: Sequence[AuditGroundTruth],
    ) -> AxisSummary:
        """Compute U5 counterfactual spatial faithfulness (target mask vs area-matched random mask)."""
        n = len(ground_truths)
        if not (len(clean_outputs) == len(target_masked_outputs) == len(random_masked_outputs) == n):
            raise ValueError("All output sequences and ground_truths must have equal length.")

        clean_corr = [_is_correct(o, g) for o, g in zip(clean_outputs, ground_truths, strict=True)]
        target_corr = [_is_correct(o, g) for o, g in zip(target_masked_outputs, ground_truths, strict=True)]
        random_corr = [_is_correct(o, g) for o, g in zip(random_masked_outputs, ground_truths, strict=True)]

        clean_acc = float(sum(clean_corr) / n) if n > 0 else 0.0
        target_acc = float(sum(target_corr) / n) if n > 0 else 0.0
        random_acc = float(sum(random_corr) / n) if n > 0 else 0.0

        drop_target = clean_acc - target_acc
        drop_random = clean_acc - random_acc
        faithfulness_gap = drop_target - drop_random

        mcnemar_target_vs_random: dict[str, Any] = compute_mcnemar_exact(random_corr, target_corr)

        metrics: dict[str, float | int | str | bool] = {
            "n": n,
            "clean_accuracy": clean_acc,
            "target_masked_accuracy": target_acc,
            "random_masked_accuracy": random_acc,
            "target_mask_drop": float(drop_target),
            "random_mask_drop": float(drop_random),
            "spatial_faithfulness_gap": float(faithfulness_gap),
            "mcnemar_target_vs_random_p": float(mcnemar_target_vs_random["p_value"]),
        }
        return AxisSummary(axis="U5_spatial_faithfulness", metrics=metrics)
