"""Portable zero-leakage loader for canonical VLM benchmark manifests.

Defaults to `results/manifests/vlm_balanced_canonical.json` (and cleanly loads
`results/manifests/vlm_phase1_frozen.json`). Resolves relative image paths via
`$AVBENCH_DATA_ROOT` (defaulting to `./data`) and enforces
`assert_no_forbidden_metadata` on every yielded inference payload.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from avbench.core.invariants import assert_no_forbidden_metadata
from avbench.core.schema import AuditGroundTruth, InferenceSample

DEFAULT_MANIFEST_PATH = Path("results/manifests/vlm_balanced_canonical.json")


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve the active-vision dataset root from explicit argument or `$AVBENCH_DATA_ROOT`."""
    if data_root is not None:
        return Path(data_root).expanduser()
    env_val = os.environ.get("AVBENCH_DATA_ROOT")
    if env_val:
        return Path(env_val).expanduser()
    return Path("./data")


class BenchmarkManifest:
    """Container for the zero-leakage VLM benchmark manifest."""

    def __init__(
        self,
        raw: dict[str, Any],
        data_root: str | Path | None = None,
    ) -> None:
        self._raw = raw
        self.data_root = resolve_data_root(data_root)
        self.schema_version: str = str(raw.get("schema_version", "unknown"))
        self.seed: int = int(raw.get("seed", 0))
        self.summary: dict[str, Any] = dict(raw.get("summary", {}))
        self._benchmarks: dict[str, list[dict[str, Any]]] = dict(raw.get("benchmarks", {}))

    @property
    def benchmark_names(self) -> tuple[str, ...]:
        return tuple(self._benchmarks.keys())

    def chance_floor(self, benchmark: str) -> float:
        info = self.summary.get(benchmark, {})
        if "chance_floor" in info:
            return float(info["chance_floor"])
        return 0.0

    def _resolve_image_path(self, rel_or_abs: str) -> str:
        expanded = rel_or_abs.replace("$AVBENCH_DATA_ROOT", str(self.data_root))
        p = Path(expanded)
        if p.is_absolute():
            return str(p)
        return str(self.data_root / p)

    def iter_benchmark(
        self,
        benchmark: str,
        *,
        limit: int | None = None,
    ) -> Iterator[tuple[InferenceSample, AuditGroundTruth]]:
        """Yield `(InferenceSample, AuditGroundTruth)` pairs with strict zero-leakage enforcement."""
        if benchmark not in self._benchmarks:
            raise KeyError(f"Unknown benchmark '{benchmark}'. Available: {sorted(self._benchmarks)}")

        entries = self._benchmarks[benchmark]
        if limit is not None:
            entries = entries[:limit]

        for idx, entry in enumerate(entries):
            inf_raw = entry.get("inference")
            gt_raw = entry.get("gt_audit_only")
            if not isinstance(inf_raw, dict) or not isinstance(gt_raw, dict):
                raise ValueError(
                    f"Malformed manifest entry at {benchmark}[{idx}]: expected 'inference' and 'gt_audit_only' dicts."
                )

            # Gate 2: enforce zero forbidden GT metadata on the raw inference dict
            assert_no_forbidden_metadata(inf_raw)

            sample_id = str(inf_raw.get("id", f"{benchmark}_{idx}"))
            image_path = self._resolve_image_path(str(inf_raw["image_path"]))
            question = str(inf_raw["question"])
            raw_options = inf_raw.get("options", {})
            if isinstance(raw_options, dict):
                options = {str(k): str(v) for k, v in raw_options.items()}
            elif isinstance(raw_options, list):
                norm_vals = [str(v).strip() for v in raw_options]
                if norm_vals and {v.lower() for v in norm_vals} <= {"yes", "no"}:
                    options = {v: v for v in norm_vals}
                else:
                    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    options = {(letters[i] if i < len(letters) else str(i)): v for i, v in enumerate(norm_vals)}
            else:
                options = {}
            category = str(inf_raw.get("category", "default"))
            known_keys = {"id", "image_path", "question", "options", "category"}
            extra = {k: v for k, v in inf_raw.items() if k not in known_keys}

            sample = InferenceSample(
                sample_id=sample_id,
                benchmark=benchmark,
                image_path=image_path,
                question=question,
                options=options,
                category=category,
                extra=extra,
            )
            # Re-verify serialized inference payload
            assert_no_forbidden_metadata(sample.to_payload())

            raw_boxes = gt_raw.get("bboxes_xywh", []) or []
            bboxes_xywh = tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in raw_boxes if len(b) == 4)
            raw_targets = gt_raw.get("target_objects", []) or []
            target_objects = tuple(str(t) for t in raw_targets)
            ans_str = str(gt_raw["answer"]).strip()
            if "is_target_present" in gt_raw:
                is_present = bool(gt_raw["is_target_present"])
            elif ans_str.lower() in {"yes", "no"}:
                is_present = ans_str.lower() == "yes"
            else:
                is_present = category != "target_absent"
            gt_known = {"answer", "bboxes_xywh", "target_objects", "is_target_present"}
            gt_meta = {k: v for k, v in gt_raw.items() if k not in gt_known}

            gt = AuditGroundTruth(
                sample_id=sample_id,
                answer=str(gt_raw["answer"]),
                bboxes_xywh=bboxes_xywh,
                target_objects=target_objects,
                is_target_present=is_present,
                metadata=gt_meta,
            )
            yield sample, gt

    def iter_inference_only(
        self,
        benchmark: str,
        *,
        limit: int | None = None,
    ) -> Iterator[InferenceSample]:
        """Yield only `InferenceSample` objects (guaranteed zero GT metadata)."""
        for sample, _ in self.iter_benchmark(benchmark, limit=limit):
            yield sample


def load_benchmark_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    data_root: str | Path | None = None,
) -> BenchmarkManifest:
    """Load and validate a portable VLM benchmark manifest JSON file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or "benchmarks" not in raw:
        raise ValueError(f"Invalid manifest structure in {path}: missing 'benchmarks' key.")
    return BenchmarkManifest(raw, data_root=data_root)
