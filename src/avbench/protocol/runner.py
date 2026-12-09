"""Crash-proof checkpoint runner enforcing all scientific invariants before JSON write."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from avbench.adapters.base import ActiveVisionAdapter
from avbench.core.invariants import (
    U1Certification,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)
from avbench.core.profiling import GPUContentionError, release_cuda_memory
from avbench.core.schema import AdapterOutput, AuditGroundTruth, HardwareProfile, InferenceSample, StepTrace
from avbench.protocol.axes import SixAxisEvaluator


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via a temp file in the same directory to prevent partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class CheckpointRunner:
    """Runs an `ActiveVisionAdapter` over samples with crash-proof JSONL checkpointing and Gate 1-4 enforcement."""

    def __init__(
        self,
        adapter: ActiveVisionAdapter,
        output_path: str | Path,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.output_path = Path(output_path)
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path is not None else self.output_path.with_suffix(".ckpt.jsonl")
        )

    def _load_checkpoint(self) -> dict[str, AdapterOutput]:
        cached: dict[str, AdapterOutput] = {}
        if not self.checkpoint_path.is_file():
            return cached
        with self.checkpoint_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                crop_boxes = tuple(tuple(float(v) for v in b) for b in rec.get("crop_bboxes_xyxy", []))
                raw_traces = rec.get("step_traces", [])
                traces = tuple(
                    StepTrace(
                        step=int(t["step"]),
                        prediction=str(t["prediction"]),
                        confidence=float(t["confidence"]),
                        crop_bbox_xyxy=(
                            tuple(float(v) for v in t["crop_bbox_xyxy"])
                            if "crop_bbox_xyxy" in t and t["crop_bbox_xyxy"] is not None
                            else None
                        ),
                        tokens_used=int(t.get("tokens_used", 0)),
                        latency_ms=float(t.get("latency_ms", 0.0)),
                        stopped=bool(t.get("stopped", False)),
                        extra=dict(t.get("extra", {})),
                    )
                    for t in raw_traces
                )
                p_score = float(rec["presence_score"]) if "presence_score" in rec else None
                cached[str(rec["sample_id"])] = AdapterOutput(
                    sample_id=str(rec["sample_id"]),
                    prediction=str(rec["prediction"]),
                    confidence=float(rec["confidence"]),
                    step_traces=traces,
                    initial_prediction=rec.get("initial_prediction"),
                    crop_bboxes_xyxy=crop_boxes,
                    abstained=bool(rec.get("abstained", False)),
                    total_tokens=int(rec.get("total_tokens", 0)),
                    latency_ms=float(rec.get("latency_ms", 0.0)),
                    metadata=dict(rec.get("metadata", {})),
                    presence_score=p_score,
                )
        return cached

    def _append_checkpoint(self, output: AdapterOutput) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        serialized_traces: list[dict[str, Any]] = []
        for t in output.step_traces:
            entry: dict[str, Any] = {
                "step": int(t.step),
                "prediction": str(t.prediction),
                "confidence": float(t.confidence),
                "tokens_used": int(t.tokens_used),
                "latency_ms": float(t.latency_ms),
                "stopped": bool(t.stopped),
                "extra": dict(t.extra),
            }
            if t.crop_bbox_xyxy is not None:
                entry["crop_bbox_xyxy"] = [float(v) for v in t.crop_bbox_xyxy]
            serialized_traces.append(entry)
        record: dict[str, Any] = {
            "sample_id": output.sample_id,
            "prediction": output.prediction,
            "confidence": float(output.confidence),
            "step_traces": serialized_traces,
            "initial_prediction": output.resolved_initial_prediction,
            "crop_bboxes_xyxy": [list(b) for b in output.resolved_crop_bboxes_xyxy],
            "abstained": bool(output.abstained),
            "total_tokens": int(output.total_tokens),
            "latency_ms": float(output.latency_ms),
            "metadata": dict(output.metadata),
        }
        if output.presence_score is not None:
            record["presence_score"] = float(output.presence_score)
        assert_no_null_or_nonfinite(record)
        with self.checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, allow_nan=False) + "\n")
            fh.flush()

    def run_samples(
        self,
        samples: Sequence[InferenceSample],
        *,
        image_loader: Any = None,
        resume: bool = True,
        quiescence_guard: Callable[[], None] | None = None,
    ) -> list[AdapterOutput]:
        """Run adapter inference on all samples, resuming from checkpoint if present.

        When `quiescence_guard` is provided, it is invoked prior to each uncached sample;
        if `GPUContentionError` is raised (Yield-on-Arrival, ADR-0005), all previously
        completed samples remain persisted in `.ckpt.jsonl` and CUDA caches are released.
        """
        cached = self._load_checkpoint() if resume else {}
        results: list[AdapterOutput] = []

        for sample in samples:
            assert_no_forbidden_metadata(sample.to_payload())
            if sample.sample_id in cached:
                results.append(cached[sample.sample_id])
                continue

            if quiescence_guard is not None:
                try:
                    quiescence_guard()
                except GPUContentionError:
                    release_cuda_memory()
                    raise

            if image_loader is not None:
                img = image_loader(sample)
            else:
                with Image.open(sample.image_path) as opened:
                    img = opened.convert("RGB")

            out = self.adapter.predict(sample, img)
            self._append_checkpoint(out)
            cached[sample.sample_id] = out
            results.append(out)

        return results

    def build_and_save_report(
        self,
        *,
        samples: Sequence[InferenceSample],
        outputs: Sequence[AdapterOutput],
        ground_truths: Sequence[AuditGroundTruth],
        fixed_t_baseline: Mapping[str, Any],
        chance_floor: float,
        hardware_profile: HardwareProfile | None = None,
        analytical_u1_proxies: Mapping[str, Any] | None = None,
        u1_certification: str | None = None,
        extra_sections: Mapping[str, Any] | None = None,
        require_quiescent_u1: bool = False,
    ) -> dict[str, Any]:
        """Assemble, validate against all scientific invariants, and atomically write the JSON report."""
        if hardware_profile is None and analytical_u1_proxies is None:
            raise ValueError(
                "Either `hardware_profile` (Tier-2 U1) or `analytical_u1_proxies` (Tier-1) must be provided."
            )
        if not (len(samples) == len(outputs) == len(ground_truths)):
            raise ValueError(
                f"Length mismatch: samples={len(samples)}, outputs={len(outputs)}, ground_truths={len(ground_truths)}."
            )
        for idx, (s, o, g) in enumerate(zip(samples, outputs, ground_truths, strict=True)):
            if not (s.sample_id == o.sample_id == g.sample_id):
                raise ValueError(
                    f"sample_id misalignment at index {idx}: "
                    f"sample={s.sample_id!r}, output={o.sample_id!r}, gt={g.sample_id!r}."
                )
        evaluator = SixAxisEvaluator()
        categories = [s.category for s in samples]
        u2 = evaluator.evaluate_u2_accuracy(outputs, ground_truths, chance_floor=chance_floor, categories=categories)
        u3 = evaluator.evaluate_u3_absent_and_dual(outputs, ground_truths)
        u4 = evaluator.evaluate_u4_trajectory(outputs, ground_truths)

        report: dict[str, Any] = {
            "adapter": {
                "name": self.adapter.name,
                "paradigm": self.adapter.paradigm,
                "provenance_tags": sorted(t.value for t in self.adapter.provenance.effective_tags()),
            },
            "fixed_T": dict(fixed_t_baseline),
            "chance_floor": float(chance_floor),
            "u2_accuracy": u2.to_dict(),
            "u3_absent_and_dual": u3.to_dict(),
            "u4_trajectory": u4.to_dict(),
        }
        if hardware_profile is not None:
            report["hardware_profile_b1_e2e"] = hardware_profile.to_dict()
        if analytical_u1_proxies is not None:
            report["analytical_u1_proxies"] = dict(analytical_u1_proxies)
            if hardware_profile is None:
                report["u1_certification"] = u1_certification or U1Certification.TIER1_FUNCTIONAL_ONLY.value
        elif u1_certification is not None:
            report["u1_certification"] = u1_certification
        if extra_sections:
            report.update(extra_sections)

        # Enforce Gate 3 (zero None/NaN/Inf) & Gate 4 (fixed_T, chance_floor, B=1 E2E or Tier-1 analytical profile)
        assert_complete_benchmark_report(
            report,
            require_b1_e2e=(hardware_profile is not None),
            require_quiescent_u1=require_quiescent_u1 and (hardware_profile is not None),
            require_analytical_u1=(analytical_u1_proxies is not None),
        )
        _atomic_write_json(self.output_path, report)
        return report
