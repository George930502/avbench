"""Reusable CPU-only algorithmic building blocks for active-vision methods."""

from avbench.methods.components.calibration import (
    calibrate_null_quantile,
    compute_tpr_at_fpr,
    compute_visual_pmi_mcq,
    compute_visual_pmi_yesno,
    evaluate_p2_00_verdicts,
    format_three_way_absent_prompt,
)
from avbench.methods.components.carriers import (
    build_coordinate_anchored_pool_plan,
    build_isotropic_fovea_canvas,
    format_coordinate_grounded_prompt,
    separable_monotone_cdf_warp,
)
from avbench.methods.components.entity_parser import extract_question_entity_phrases
from avbench.methods.components.geometry import (
    classify_dual_bbox_geometry,
    classify_vstar_rp_distance_bin,
    compute_llava_anyres_unpadded_shape,
    extract_topk_heatmap_boxes_xyxy,
    normalize_boxes_xyxy,
)
from avbench.methods.components.hr4k_balance import (
    MCQ_LETTERS,
    OCR_QUESTION_REGEX,
    build_balanced_hr4k_items,
    build_balanced_subset_hr4k,
    is_ocr_question_only,
    select_unique_stratified_items,
)

__all__ = [
    "MCQ_LETTERS",
    "OCR_QUESTION_REGEX",
    "build_balanced_hr4k_items",
    "build_balanced_subset_hr4k",
    "build_coordinate_anchored_pool_plan",
    "build_isotropic_fovea_canvas",
    "calibrate_null_quantile",
    "classify_dual_bbox_geometry",
    "classify_vstar_rp_distance_bin",
    "compute_llava_anyres_unpadded_shape",
    "compute_tpr_at_fpr",
    "compute_visual_pmi_mcq",
    "compute_visual_pmi_yesno",
    "evaluate_p2_00_verdicts",
    "extract_question_entity_phrases",
    "extract_topk_heatmap_boxes_xyxy",
    "format_coordinate_grounded_prompt",
    "format_three_way_absent_prompt",
    "is_ocr_question_only",
    "normalize_boxes_xyxy",
    "select_unique_stratified_items",
    "separable_monotone_cdf_warp",
]
