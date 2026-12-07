"""Core scientific invariants, schemas, metrics, and hardware profiling primitives."""

from avbench.core.invariants import (
    DEFAULT_FORBIDDEN_METADATA_KEYS,
    ProvenanceRecord,
    SupervisionTag,
    assert_cal_set_untouched,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
    assert_pinball_minimizer_proper,
    assert_session_disjoint_splits,
    assert_strict_causality,
    assert_zero_bbox_claim,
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
from avbench.core.schema import (
    AdapterOutput,
    AuditGroundTruth,
    AxisSummary,
    HardwareProfile,
    InferenceSample,
    StepTrace,
)

__all__ = [
    "DEFAULT_FORBIDDEN_METADATA_KEYS",
    "ProvenanceRecord",
    "SupervisionTag",
    "assert_cal_set_untouched",
    "assert_complete_benchmark_report",
    "assert_no_forbidden_metadata",
    "assert_no_null_or_nonfinite",
    "assert_pinball_minimizer_proper",
    "assert_session_disjoint_splits",
    "assert_strict_causality",
    "assert_zero_bbox_claim",
    "compute_auroc",
    "compute_brier",
    "compute_containment_xyxy",
    "compute_dual_object_hit",
    "compute_ece",
    "compute_iou_xyxy",
    "compute_mcnemar_exact",
    "compute_trajectory_transitions",
    "NVMLPowerMonitor",
    "measure_b1_e2e_profile",
    "AdapterOutput",
    "AuditGroundTruth",
    "AxisSummary",
    "HardwareProfile",
    "InferenceSample",
    "StepTrace",
]
