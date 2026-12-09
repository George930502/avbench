"""Typed data schemas for the Six-Axis Active-Vision Evaluation Harness.

Enforces strict separation between inference-time payloads (`InferenceSample`)
and audit-only ground-truth annotations (`AuditGroundTruth`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from avbench.core.invariants import DEFAULT_FORBIDDEN_METADATA_KEYS, assert_no_forbidden_metadata


@dataclass(frozen=True)
class InferenceSample:
    """Inference-time input payload passed to an ActiveVisionAdapter.

    Guaranteed to contain zero ground-truth annotation metadata (no answers,
    no target_objects, no ground-truth bounding boxes).
    """

    sample_id: str
    benchmark: str
    image_path: str
    question: str
    options: dict[str, str] = field(default_factory=dict)
    category: str = "default"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.extra:
            assert_no_forbidden_metadata(self.extra, DEFAULT_FORBIDDEN_METADATA_KEYS)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.sample_id,
            "benchmark": self.benchmark,
            "image_path": self.image_path,
            "question": self.question,
            "options": dict(self.options),
            "category": self.category,
        }
        if self.extra:
            payload.update(self.extra)
        assert_no_forbidden_metadata(payload)
        return payload


@dataclass(frozen=True)
class AuditGroundTruth:
    """Audit-only ground-truth metadata NEVER exposed to the adapter at inference time."""

    sample_id: str
    answer: str
    bboxes_xywh: tuple[tuple[float, float, float, float], ...] = ()
    target_objects: tuple[str, ...] = ()
    is_target_present: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def bboxes_xyxy(self) -> tuple[tuple[float, float, float, float], ...]:
        """Convert `[x, y, w, h]` ground-truth boxes into `[x1, y1, x2, y2]`."""
        return tuple((x, y, x + w, y + h) for (x, y, w, h) in self.bboxes_xywh)


@dataclass(frozen=True)
class StepTrace:
    """Per-step causal trace recorded during multi-step active vision."""

    step: int
    prediction: str
    confidence: float
    crop_bbox_xyxy: tuple[float, float, float, float] | None = None
    tokens_used: int = 0
    latency_ms: float = 0.0
    stopped: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterOutput:
    """Standardized output returned by any `ActiveVisionAdapter.predict(...)` call."""

    sample_id: str
    prediction: str
    confidence: float
    step_traces: tuple[StepTrace, ...] = ()
    initial_prediction: str | None = None
    crop_bboxes_xyxy: tuple[tuple[float, float, float, float], ...] = ()
    abstained: bool = False
    total_tokens: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    presence_score: float | None = None

    @property
    def resolved_presence_score(self) -> float:
        """Return explicit P(present) / presence score, or derive directional P(Yes) from confidence."""
        if self.presence_score is not None:
            return float(self.presence_score)
        pred_low = self.prediction.strip().lower()
        if self.abstained or pred_low in {"no", "absent", "false", "0"}:
            return float(1.0 - self.confidence)
        return float(self.confidence)

    @property
    def resolved_initial_prediction(self) -> str:
        """Return step-1 prediction if available, else `initial_prediction` or final `prediction`."""
        if self.initial_prediction is not None:
            return self.initial_prediction
        if self.step_traces:
            return self.step_traces[0].prediction
        return self.prediction

    @property
    def resolved_crop_bboxes_xyxy(self) -> tuple[tuple[float, float, float, float], ...]:
        """Return all crop boxes from explicit field or per-step traces."""
        if self.crop_bboxes_xyxy:
            return self.crop_bboxes_xyxy
        return tuple(s.crop_bbox_xyxy for s in self.step_traces if s.crop_bbox_xyxy is not None)


@dataclass(frozen=True)
class QuiescenceSnapshot:
    """Point-in-time 4-check NVML quiescence snapshot for shared-GPU governance (ADR-0005)."""

    is_quiescent: bool
    u1_certification: str
    external_compute_pids: tuple[int, ...] = ()
    external_graphics_pids: tuple[int, ...] = ()
    device_vram_used_mb: float = 0.0
    our_pid_nvml_used_mb: float = 0.0
    unexplained_vram_mb: float = 0.0
    gpu_util_pct: float = 0.0
    mem_util_pct: float = 0.0
    power_watts: float = 0.0
    sm_clock_mhz: float = 0.0
    sw_power_cap_active: bool = False
    thermal_slowdown_active: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["external_compute_pids"] = list(self.external_compute_pids)
        payload["external_graphics_pids"] = list(self.external_graphics_pids)
        return payload


@dataclass(frozen=True)
class HardwareProfile:
    """End-to-end B=1 hardware profile (U1 axis)."""

    ms_per_image: float
    joules_per_image: float
    includes_cpu_crop_and_io: bool = True
    mean_power_watts: float = 0.0
    peak_vram_mb: float = 0.0
    num_samples: int = 0
    backend: str = "cpu_fallback"
    device_name: str = "unknown"
    process_peak_vram_alloc_mb: float = 0.0
    process_peak_vram_reserved_mb: float = 0.0
    device_peak_vram_used_mb: float = 0.0
    u1_certification: str = "UNVERIFIED_LEGACY"
    external_compute_app_count_max: int = 0
    external_graphics_app_count_max: int = 0
    unexplained_vram_mb_max: float = 0.0
    pre_slice_gpu_util_pct: float = 0.0
    pre_slice_mem_util_pct: float = 0.0
    baseline_power_watts: float = 0.0
    sm_clock_mhz_min: float = 0.0
    sm_clock_mhz_max: float = 0.0
    sw_power_cap_active_frac: float = 0.0
    thermal_slowdown_active_frac: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AxisSummary:
    """Aggregated summary for a single forensic evaluation axis (U1-U6)."""

    axis: str
    metrics: dict[str, float | int | str | bool]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
