"""avbench: Scientific-Neutral Six-Axis Forensic Benchmark & Active-Vision Evaluation Harness."""

from avbench.adapters.base import (
    ADAPTER_REGISTRY,
    ActiveVisionAdapter,
    get_adapter,
    list_adapters,
    register_adapter,
)
from avbench.benchmarks.manifest import BenchmarkManifest, load_benchmark_manifest, resolve_data_root
from avbench.benchmarks.transforms import (
    apply_counterfactual_mask,
    apply_retokenization_upsample,
    apply_vertical_shift,
)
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
from avbench.protocol.axes import SixAxisEvaluator
from avbench.protocol.runner import CheckpointRunner

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ADAPTER_REGISTRY",
    "ActiveVisionAdapter",
    "AdapterOutput",
    "AuditGroundTruth",
    "AxisSummary",
    "BenchmarkManifest",
    "CheckpointRunner",
    "DEFAULT_FORBIDDEN_METADATA_KEYS",
    "HardwareProfile",
    "InferenceSample",
    "NVMLPowerMonitor",
    "ProvenanceRecord",
    "SixAxisEvaluator",
    "StepTrace",
    "SupervisionTag",
    "apply_counterfactual_mask",
    "apply_retokenization_upsample",
    "apply_vertical_shift",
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
    "get_adapter",
    "list_adapters",
    "load_benchmark_manifest",
    "measure_b1_e2e_profile",
    "register_adapter",
    "resolve_data_root",
]
