"""Crash-proof checkpoint runner enforcing all Charter v4.0 scientific invariants before JSON write."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from avbench.adapters.base import ActiveVisionAdapter
from avbench.core.invariants import (
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)
from avbench.core.schema import AdapterOutput, AuditGroundTruth, HardwareProfile, InferenceSample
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
                cached[str(rec["sample_id"])] = AdapterOutput(
                    sample_id=str(rec["sample_id"]),
                    prediction=str(rec["prediction"]),
                    confidence=float(rec["confidence"]),
                    initial_prediction=rec.get("initial_prediction"),
                    crop_bboxes_xyxy=crop_boxes,
                    abstained=bool(rec.get("abstained", False)),
                    total_tokens=int(rec.get("total_tokens", 0)),
                    latency_ms=float(rec.get("latency_ms", 0.0)),
                    metadata=dict(rec.get("metadata", {})),
                )
        return cached

    def _append_checkpoint(self, output: AdapterOutput) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "sample_id": output.sample_id,
            "prediction": output.prediction,
            "confidence": float(output.confidence),
            "initial_prediction": output.resolved_initial_prediction,
            "crop_bboxes_xyxy": [list(b) for b in output.resolved_crop_bboxes_xyxy],
            "abstained": bool(output.abstained),
            "total_tokens": int(output.total_tokens),
            "latency_ms": float(output.latency_ms),
            "metadata": dict(output.metadata),
        }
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
    ) -> list[AdapterOutput]:
        """Run adapter inference on all samples, resuming from checkpoint if present."""
        cached = self._load_checkpoint() if resume else {}
        results: list[AdapterOutput] = []

        for sample in samples:
            assert_no_forbidden_metadata(sample.to_payload())
            if sample.sample_id in cached:
                results.append(cached[sample.sample_id])
                continue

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
        hardware_profile: HardwareProfile,
        extra_sections: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble, validate against all scientific invariants, and atomically write the JSON report."""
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
            "hardware_profile_b1_e2e": hardware_profile.to_dict(),
            "u2_accuracy": u2.to_dict(),
            "u3_absent_and_dual": u3.to_dict(),
            "u4_trajectory": u4.to_dict(),
        }
        if extra_sections:
            report.update(extra_sections)

        # Enforce Gate 3 (zero None/NaN/Inf) & Gate 4 (fixed_T, chance_floor, B=1 E2E profile)
        assert_complete_benchmark_report(report)
        _atomic_write_json(self.output_path, report)
        return report
