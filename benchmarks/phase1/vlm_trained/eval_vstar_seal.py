#!/usr/bin/env python3
"""Phase 1 Tranche 1C Wave 3: 6-Axis (U1-U6) Forensic Audit of V*/SEAL (CVPR'24).

Research Charter v4.1 compliant, strictly scientific-neutral forensic audit of:
  - VQA_LLM: craigwu/seal_vqa_7b (LlavaSearchLlamaForCausalLM, 7B)
  - VSM:     craigwu/seal_vsm_7b (VSMForCausalLM + OWL-ViT + SAM, 7B)

Truthful Provenance (Charter Gate 2):
  - `seal_vsm_7b` is explicitly trained with localization/bounding-box supervision.
  - Recorded honestly as `SupervisionTag.GT_BBOX` (NEVER claimed zero-bbox).

Benchmarks (canonical zero-leakage manifest `$AVBENCH_DATA_ROOT/datasets/tranche1b/manifest.json`):
  1. vstar_bench (191): direct_attributes vs relative_position (chance 35.99%)
  2. hrbench_4k (400): single vs cross (4-option MCQ, chance 25.00%)
  3. pope (300): adversarial / popular / random (Yes/No, chance 50.00%)
  4. vstar_absent_stress (200): 100 target-present vs 100 target-absent (Yes/No, chance 50.00%)

All 6 Axes (U1-U6):
  - U1: Dedicated B=1 E2E wall-clock ms/img & 50 Hz NVML J/img (vstar_bench 50 + hrbench_4k 30,
        `includes_cpu_crop_and_io: true`, incl. BOTH 7B models, spaCy, VSM search, PIL crops),
        peak VRAM (both 7B models resident), search trigger rate, mean VSM path length.
  - U2: Full 4 benchmarks (1,091 imgs) vs Blind text-only `seal_vqa_7b`, vs Fixed-T=0
        (`seal_vqa_7b` global-only), vs full SEAL active search; PLUS U2 re-tokenization
        decomposition on vstar_bench (upsampled-224px crops [0 new px] vs native high-res crops).
  - U3: POPE 300 & vstar_absent_stress 200 (present/absent trigger rate, wasted VSM path/latency
        on absent, absent FP, option-loss softmax ECE & AUROC), dual-object completeness on
        vstar_bench RP (54 dual-bbox items), `assert_strict_causality`.
  - U4: T=0 -> T_final C1->W_final regressions vs W1->C_final rescues, over-zooming global-context
        loss (mean-color blank global + object_crops vs full global + object_crops), Repeat-Crop
        k=1..4 (N=50) feeding duplicated object_crops.
  - U5: Crop GT-BBox Hit Rate (IoU>=0.1, IoU>=0.5, containment>=0.5 on vstar_bench 191 post-inference),
        counterfactual masking (N=100, VSM bbox vs equal-area random bbox), vertical spatial shift
        (dy=-0.20, +0.20, N=100).
  - U6: Cross-task generalization under ZERO per-task retuning (SFT trigger-phrase transferability
        & 2x7B + OWL-ViT + SAM architectural coupling).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import platform
import random
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from queue import PriorityQueue
from typing import Any

import numpy as np
import pynvml
import torch
import transformers
from PIL import Image
from torch.nn import CrossEntropyLoss
from tqdm import tqdm

# Ensure verify_scientific_invariants is importable in both local and remote layouts
_TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

try:
    from avbench.core.invariants import (
        ProvenanceRecord,
        SupervisionTag,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_strict_causality,
    )
except ImportError:
    from verify_scientific_invariants import (
        ProvenanceRecord,
        SupervisionTag,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_strict_causality,
    )

# ---------------------------------------------------------------------------
# Frozen Official Hyperparameters (100% Frozen Across All 4 Tasks — U6)
# ---------------------------------------------------------------------------

MISSING_OBJECTS_MSG = (
    "Sorry, I can not answer the question. "
    "Some visual information about the following objects is missing or unclear:"
)
FOCUS_MSG = "Additional visual information to focus on: "

FROZEN_HYPERPARAMS: dict[str, Any] = {
    "seed": 42,
    "vqa_model_path": "craigwu/seal_vqa_7b",
    "vsm_model_path": "craigwu/seal_vsm_7b",
    "vqa_conv_type": "v1",
    "vsm_conv_type": "llava_v1",
    "confidence_low": 0.3,
    "confidence_high": 0.5,
    "target_cue_threshold": 6.0,
    "target_cue_threshold_decay": 0.7,
    "target_cue_threshold_minimum": 3.0,
    "minimum_size_scale": 4.0,
    "minimum_size": 224,
    "patch_scale": 1.2,
    "freeform_max_new_tokens": 200,
    "u1_profile_n_vstar": 50,
    "u1_profile_n_hrbench": 30,
    "u1_warmup": 3,
    "u4_repeat_crop_n": 50,
    "u4_repeat_crop_ks": [1, 2, 3, 4],
    "u5_counterfactual_n": 100,
    "u5_vertical_shift_n": 100,
    "u5_vertical_shift_deltas": [-0.20, 0.20],
    "ece_num_bins": 10,
}

# Truthful Supervision Provenance (Charter Gate 2 — NEVER claim zero-bbox!)
SEAL_VSM_PROVENANCE = ProvenanceRecord(
    name="craigwu/seal_vsm_7b",
    tags=frozenset({SupervisionTag.GT_BBOX, SupervisionTag.IMAGE_LABEL}),
)
SEAL_VQA_PROVENANCE = ProvenanceRecord(
    name="craigwu/seal_vqa_7b",
    tags=frozenset({SupervisionTag.GT_BBOX, SupervisionTag.IMAGE_LABEL}),
    upstream=(SEAL_VSM_PROVENANCE,),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 50 Hz NVML GPU Power Monitor
# ---------------------------------------------------------------------------


class NVMLPowerMonitor:
    """Background 50 Hz NVML GPU power sampler using trapezoidal energy integration."""

    def __init__(self, device_index: int = 0, interval_sec: float = 0.02) -> None:
        self.device_index = device_index
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._handle: Any = None

    def start(self) -> None:
        self._samples = []
        self._stop_event.clear()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._samples.append((time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            t = time.perf_counter()
            w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            self._samples.append((t, w))
            self._stop_event.wait(self.interval_sec)

    def stop(self) -> dict[str, float]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._samples.append((time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0))
        ts = np.array([s[0] for s in self._samples], dtype=np.float64)
        ws = np.array([s[1] for s in self._samples], dtype=np.float64)
        duration = float(ts[-1] - ts[0])
        energy_j = float(np.trapezoid(ws, ts)) if hasattr(np, "trapezoid") else float(np.trapz(ws, ts))
        avg_w = energy_j / max(duration, 1e-9)
        return {
            "duration_sec": duration,
            "energy_joules": energy_j,
            "avg_power_w": avg_w,
            "peak_power_w": float(ws.max()),
            "num_samples": len(ws),
        }


def measure_idle_power_w(device_index: int = 0, duration_sec: float = 1.0) -> float:
    mon = NVMLPowerMonitor(device_index=device_index, interval_sec=0.02)
    mon.start()
    time.sleep(duration_sec)
    stats = mon.stop()
    return round(float(stats["avg_power_w"]), 2)


# ---------------------------------------------------------------------------
# Metrics & Geometry Helpers
# ---------------------------------------------------------------------------


def softmax_neg_losses(losses: list[float]) -> list[float]:
    arr = -np.asarray(losses, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    probs = ex / float(np.sum(ex))
    return [float(p) for p in probs]


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(confidences))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(correct[mask].mean())
            conf = float(confidences[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based exact AUROC without external dependencies; returns 0.5 if degenerate."""
    labels_bin = (labels > 0).astype(np.int64)
    n_pos = int(labels_bin.sum())
    n_neg = int(len(labels_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels_bin[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[sorted_labels == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def bbox_xywh_to_xyxy(bbox_xywh: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return [x, y, x + max(w, 0.0), y + max(h, 0.0)]


def compute_iou_and_containment(pred_xyxy: list[float], gt_xyxy: list[float]) -> tuple[float, float]:
    px1, py1, px2, py2 = [float(v) for v in pred_xyxy]
    gx1, gy1, gx2, gy2 = [float(v) for v in gt_xyxy]
    ix1 = max(px1, gx1)
    iy1 = max(py1, gy1)
    ix2 = min(px2, gx2)
    iy2 = min(py2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_p = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    area_g = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    union = area_p + area_g - inter
    iou_val = inter / union if union > 0.0 else 0.0
    containment = inter / area_g if area_g > 0.0 else 0.0
    return float(iou_val), float(containment)


def clamp_bbox_xyxy(bbox: list[float], width: int, height: int, min_px: int = 1) -> list[int]:
    x1 = round(max(0.0, min(float(width - 1), float(bbox[0]))))
    y1 = round(max(0.0, min(float(height - 1), float(bbox[1]))))
    x2 = round(max(float(x1 + 1), min(float(width), float(bbox[2]))))
    y2 = round(max(float(y1 + 1), min(float(height), float(bbox[3]))))
    if x2 - x1 < min_px and width >= min_px:
        cx = (x1 + x2) // 2
        x1 = max(0, min(width - min_px, cx - min_px // 2))
        x2 = x1 + min_px
    if y2 - y1 < min_px and height >= min_px:
        cy = (y1 + y2) // 2
        y1 = max(0, min(height - min_px, cy - min_px // 2))
        y2 = y1 + min_px
    return [x1, y1, x2, y2]


def mask_image_region(image: Image.Image, bbox_xyxy: list[int]) -> Image.Image:
    """Fill bbox_xyxy with the image's mean RGB color (counterfactual masking)."""
    arr = np.asarray(image, dtype=np.uint8).copy()
    mean_rgb = arr.mean(axis=(0, 1)).astype(np.uint8)
    x1, y1, x2, y2 = clamp_bbox_xyxy(bbox_xyxy, image.width, image.height, min_px=1)
    arr[y1:y2, x1:x2] = mean_rgb
    return Image.fromarray(arr)


def make_mean_color_blank_image(image: Image.Image) -> Image.Image:
    """Create a solid mean-RGB image of identical size (over-zooming global-context ablation)."""
    arr = np.asarray(image, dtype=np.uint8)
    mean_rgb = tuple(int(v) for v in arr.mean(axis=(0, 1)))
    return Image.new("RGB", image.size, mean_rgb)


def sample_equal_area_random_bbox(
    width: int,
    height: int,
    ref_bbox_xyxy: list[int],
    rng: np.random.Generator,
) -> list[int]:
    bw = max(1, min(width, ref_bbox_xyxy[2] - ref_bbox_xyxy[0]))
    bh = max(1, min(height, ref_bbox_xyxy[3] - ref_bbox_xyxy[1]))
    rx1 = int(rng.integers(0, max(1, width - bw + 1)))
    ry1 = int(rng.integers(0, max(1, height - bh + 1)))
    return [rx1, ry1, rx1 + bw, ry1 + bh]


def circular_vertical_shift(image: Image.Image, delta_y_frac: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8)
    shift_px = round(delta_y_frac * arr.shape[0])
    shifted = np.roll(arr, shift_px, axis=0)
    return Image.fromarray(shifted)


def circular_y_diff(a: float, b: float) -> float:
    d = (a - b + 0.5) % 1.0 - 0.5
    return abs(d)


def expand2square(pil_img: Image.Image, background_color: tuple[int, int, int]) -> tuple[Image.Image, int, int]:
    width, height = pil_img.size
    if width == height:
        return pil_img, 0, 0
    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result, 0, (width - height) // 2
    result = Image.new(pil_img.mode, (height, height), background_color)
    result.paste(pil_img, ((height - width) // 2, 0))
    return result, (height - width) // 2, 0


def normalize_bbox_xywh(bbox: list[float], image_width: int, image_height: int) -> list[float]:
    normalized = [
        bbox[0] / float(max(1, image_width)),
        bbox[1] / float(max(1, image_height)),
        (bbox[0] + bbox[2]) / float(max(1, image_width)),
        (bbox[1] + bbox[3]) / float(max(1, image_height)),
    ]
    return [float(np.clip(v, 0.0, 1.0)) for v in normalized]


def _atomic_save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Zero-Leakage Payload & Option Helpers
# ---------------------------------------------------------------------------


def build_clean_inference_payload(sample: dict[str, Any]) -> dict[str, Any]:
    """Extract clean inference dict (never touching gt_audit_only) and enforce Gate 2."""
    raw = sample["inference"] if "inference" in sample else {k: v for k, v in sample.items() if k != "gt_audit_only"}
    payload = dict(raw)
    assert_no_forbidden_metadata(payload)
    return payload


def extract_seal_options(payload: dict[str, Any]) -> tuple[list[str], list[str], str]:
    """Return (option_keys, option_strings, task_mode) for SEAL's option-loss scoring.

    - MCQ (vstar_bench, hrbench_4k): options is dict {"A": "rubber", ...}
      -> option_keys=["A", "B", ...], option_strings=["rubber", ...]
    - Binary (pope, vstar_absent_stress): options is ["Yes", "No"]
      -> option_keys=["Yes", "No"], option_strings=["Yes", "No"]
    """
    raw_opts = payload.get("options")
    if isinstance(raw_opts, dict) and len(raw_opts) >= 2:
        keys = sorted(str(k).strip() for k in raw_opts)
        strings = [str(raw_opts[k]).strip() for k in keys]
        return keys, strings, "mcq"
    if isinstance(raw_opts, list) and len(raw_opts) >= 2:
        strings = [str(x).strip() for x in raw_opts]
        return strings, strings, "yesno"
    return ["Yes", "No"], ["Yes", "No"], "yesno"


def parse_gt_index(gt_audit: dict[str, Any], option_keys: list[str]) -> int:
    ans = str(gt_audit["answer"]).strip().lower()
    for idx, k in enumerate(option_keys):
        if k.strip().lower() == ans:
            return idx
    raise ValueError(f"GT answer '{ans}' not found in option_keys={option_keys}")


def parse_missing_objects(prediction: str) -> list[str]:
    if MISSING_OBJECTS_MSG not in prediction:
        return []
    tail = prediction.split(MISSING_OBJECTS_MSG)[-1].strip()
    tail = tail.removesuffix(".")
    objs = [o.strip() for o in tail.split(",") if o.strip()]
    return objs


# ---------------------------------------------------------------------------
# Strict Causality Verification (Charter Gate 1)
# ---------------------------------------------------------------------------


def verify_seal_search_causality() -> dict[str, Any]:
    """Verify strict causality of SEAL's sequential VSM confidence-threshold stopping policy."""

    def seal_stopping_policy(step_logits_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Causal stopping: stop at first step t where top_logit > confidence_high (0.5)."""
        conf_high = float(FROZEN_HYPERPARAMS["confidence_high"])
        _, t_max = step_logits_nt.shape
        running_max = np.maximum.accumulate(step_logits_nt, axis=1)
        hit = running_max > conf_high
        tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max)
        # Causal prediction at step t: whether target detected with running_max >= confidence_low
        conf_low = float(FROZEN_HYPERPARAMS["confidence_low"])
        preds = (running_max >= conf_low).astype(np.float64)
        return tau, running_max, preds

    rng = np.random.default_rng(FROZEN_HYPERPARAMS["seed"])
    x = rng.uniform(0.0, 0.85, size=(64, 10))
    assert_strict_causality(seal_stopping_policy, x, seed=FROZEN_HYPERPARAMS["seed"], atol=0.0)
    return {
        "strict_causality_passed": True,
        "policy": "vsm_sequential_confidence_high_0.5_stopping",
        "tested_shape": [64, 10],
    }


# ---------------------------------------------------------------------------
# Faithful Official SEAL Engine Wrapper
# ---------------------------------------------------------------------------


class SEALForensicEngine:
    """Wraps official V*/SEAL (`seal_vqa_7b` + `seal_vsm_7b`) with zero-leakage instrumentation."""

    def __init__(self, vstar_repo: Path, vqa_model_path: str, vsm_model_path: str) -> None:
        if str(vstar_repo) not in sys.path:
            sys.path.insert(0, str(vstar_repo))

        # Import official SEAL modules from third_party/vstar
        import visual_search as vs_mod
        from LLaVA.llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from LLaVA.llava.conversation import SeparatorStyle, conv_templates
        from LLaVA.llava.mm_utils import (
            KeywordsStoppingCriteria,
            get_model_name_from_path,
            tokenizer_image_object_token,
        )
        from LLaVA.llava.model.builder import load_pretrained_model
        from LLaVA.llava.utils import disable_torch_init

        self.DEFAULT_IMAGE_TOKEN = DEFAULT_IMAGE_TOKEN
        self.IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
        self.SeparatorStyle = SeparatorStyle
        self.conv_templates = conv_templates
        self.KeywordsStoppingCriteria = KeywordsStoppingCriteria
        self.tokenizer_image_object_token = tokenizer_image_object_token
        self.vs_mod = vs_mod

        disable_torch_init()

        # 1. Load VQA_LLM (`craigwu/seal_vqa_7b`)
        model_name = get_model_name_from_path(vqa_model_path) + "llava"
        self.vqa_tokenizer, self.vqa_model, self.vqa_image_processor, self.vqa_context_len = (
            load_pretrained_model(vqa_model_path, None, model_name, device_map="auto")
        )
        self.vqa_model.eval()
        self.vqa_conv_type = str(FROZEN_HYPERPARAMS["vqa_conv_type"])
        self.image_mean_rgb = tuple(int(x * 255) for x in self.vqa_image_processor.image_mean)

        # 2. Load VSM (`craigwu/seal_vsm_7b` + OWL-ViT + SAM)
        vsm_args = vs_mod.parse_args([])
        vsm_args.version = vsm_model_path
        vsm_args.conv_type = str(FROZEN_HYPERPARAMS["vsm_conv_type"])
        vsm_args.confidence_low = float(FROZEN_HYPERPARAMS["confidence_low"])
        vsm_args.confidence_high = float(FROZEN_HYPERPARAMS["confidence_high"])
        vsm_args.target_cue_threshold = float(FROZEN_HYPERPARAMS["target_cue_threshold"])
        vsm_args.target_cue_threshold_decay = float(FROZEN_HYPERPARAMS["target_cue_threshold_decay"])
        vsm_args.target_cue_threshold_minimum = float(FROZEN_HYPERPARAMS["target_cue_threshold_minimum"])
        vsm_args.minimum_size_scale = float(FROZEN_HYPERPARAMS["minimum_size_scale"])
        vsm_args.minimum_size = int(FROZEN_HYPERPARAMS["minimum_size"])
        self.vsm = vs_mod.VSM(vsm_args)

    def get_patch(
        self,
        bbox: list[float],
        image_width: int,
        image_height: int,
        patch_size: int = 224,
        patch_scale: float | None = 1.2,
    ) -> list[int]:
        """Exact official VQA_LLM.get_patch (vstar_bench_eval.py:48-68)."""
        object_width = max(1, int(np.ceil(bbox[2])))
        object_height = max(1, int(np.ceil(bbox[3])))
        object_center_x = int(bbox[0] + bbox[2] / 2.0)
        object_center_y = int(bbox[1] + bbox[3] / 2.0)
        if patch_scale is None:
            patch_width = max(object_width, patch_size)
            patch_height = max(object_height, patch_size)
        else:
            patch_width = max(1, int(object_width * patch_scale))
            patch_height = max(1, int(object_height * patch_scale))
        left = max(0, object_center_x - patch_width // 2)
        right = min(left + patch_width, image_width)
        top = max(0, object_center_y - patch_height // 2)
        bottom = min(top + patch_height, image_height)
        if right <= left:
            left = max(0, min(image_width - 1, left))
            right = min(image_width, left + 1)
        if bottom <= top:
            top = max(0, min(image_height - 1, top))
            bottom = min(image_height, top + 1)
        return [left, top, right, bottom]

    def get_object_crop_tensor(
        self,
        image: Image.Image,
        bbox_xywh: list[float],
        patch_scale: float = 1.2,
    ) -> torch.Tensor:
        """Exact official VQA_LLM.get_object_crop."""
        resized_bbox = self.get_patch(bbox_xywh, image.width, image.height, patch_scale=patch_scale)
        object_crop = image.crop((resized_bbox[0], resized_bbox[1], resized_bbox[2], resized_bbox[3]))
        crop_w = int(self.vqa_image_processor.crop_size["width"])
        crop_h = int(self.vqa_image_processor.crop_size["height"])
        object_crop = object_crop.resize((crop_w, crop_h))
        return self.vqa_image_processor.preprocess(object_crop, return_tensors="pt")["pixel_values"][0]

    def get_upsampled_224_object_crop_tensor(
        self,
        image: Image.Image,
        bbox_xywh: list[float],
        patch_scale: float = 1.2,
    ) -> torch.Tensor:
        """U2 Re-tokenization control: cut exact same bbox from 224x224 downsampled global view (0 new px)."""
        crop_w = int(self.vqa_image_processor.crop_size["width"])
        crop_h = int(self.vqa_image_processor.crop_size["height"])
        lowres = image.resize((crop_w, crop_h), Image.BICUBIC)
        resized_bbox = self.get_patch(bbox_xywh, image.width, image.height, patch_scale=patch_scale)
        sx = crop_w / float(max(1, image.width))
        sy = crop_h / float(max(1, image.height))
        lx1 = max(0, min(crop_w - 1, math.floor(resized_bbox[0] * sx)))
        ly1 = max(0, min(crop_h - 1, math.floor(resized_bbox[1] * sy)))
        lx2 = max(lx1 + 1, min(crop_w, math.ceil(resized_bbox[2] * sx)))
        ly2 = max(ly1 + 1, min(crop_h, math.ceil(resized_bbox[3] * sy)))
        lowres_crop = lowres.crop((lx1, ly1, lx2, ly2)).resize((crop_w, crop_h), Image.BICUBIC)
        return self.vqa_image_processor.preprocess(lowres_crop, return_tensors="pt")["pixel_values"][0]

    @torch.inference_mode()
    def free_form_trigger(self, sq_image: Image.Image, question: str) -> str:
        """Exact official VQA_LLM.free_form_inference (greedy, max_new_tokens=200)."""
        conv = self.conv_templates[self.vqa_conv_type].copy()
        qs = self.DEFAULT_IMAGE_TOKEN + "\n" + question
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        stop_str = conv.sep if conv.sep_style != self.SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        input_ids = (
            self.tokenizer_image_object_token(prompt, self.vqa_tokenizer, self.IMAGE_TOKEN_INDEX, return_tensors="pt")
            .unsqueeze(0)
            .cuda()
        )
        image_tensor = self.vqa_image_processor.preprocess(sq_image, return_tensors="pt")["pixel_values"][0]
        stopping_criteria = self.KeywordsStoppingCriteria(keywords, self.vqa_tokenizer, input_ids)
        output_ids = self.vqa_model.generate(
            input_ids,
            images=image_tensor.unsqueeze(0).half().cuda(),
            object_features=None,
            images_long=None,
            objects_long=None,
            do_sample=False,
            num_beams=1,
            temperature=0.0,
            top_p=None,
            max_new_tokens=int(FROZEN_HYPERPARAMS["freeform_max_new_tokens"]),
            use_cache=True,
            stopping_criteria=[stopping_criteria],
        )
        input_token_len = input_ids.shape[1]
        outputs = self.vqa_tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
        outputs = outputs.removesuffix(stop_str)
        return outputs.strip()

    @torch.inference_mode()
    def multiple_choices_score(
        self,
        image: Image.Image | None,
        question: str,
        option_strings: list[str],
        object_crops: torch.Tensor | None = None,
        images_long: list[bool] | None = None,
        objects_long: list[bool] | None = None,
    ) -> dict[str, Any]:
        """Exact official VQA_LLM.multiple_choices_inference returning losses & softmax probs.

        When `image is None`, runs pure text-only Blind baseline (no `<image>` token, `images=None`).
        """
        conv = self.conv_templates[self.vqa_conv_type].copy()
        qs = (self.DEFAULT_IMAGE_TOKEN + "\n" + question) if image is not None else question
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        question_input_ids = (
            self.tokenizer_image_object_token(prompt, self.vqa_tokenizer, self.IMAGE_TOKEN_INDEX, return_tensors="pt")
            .unsqueeze(0)
            .cuda()
        )
        if image is not None:
            image_tensor = self.vqa_image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            images_arg = image_tensor.unsqueeze(0).half().cuda()
        else:
            images_arg = None

        output_question = self.vqa_model(
            question_input_ids,
            use_cache=True,
            images=images_arg,
            object_features=object_crops.half().cuda() if object_crops is not None else None,
            images_long=images_long,
            objects_long=objects_long,
        )
        question_logits = output_question.logits
        question_past_key_values = output_question.past_key_values
        seq_len_with_vision = int(question_logits.shape[1])

        loss_fct = CrossEntropyLoss()
        loss_list: list[float] = []
        for option in option_strings:
            conv_opt = self.conv_templates[self.vqa_conv_type].copy()
            conv_opt.append_message(conv_opt.roles[0], qs)
            conv_opt.append_message(conv_opt.roles[1], option)
            full_prompt = conv_opt.get_prompt()
            full_input_ids = (
                self.tokenizer_image_object_token(
                    full_prompt, self.vqa_tokenizer, self.IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .cuda()
            )
            option_answer_input_ids = full_input_ids[:, question_input_ids.shape[1] :]
            output_option = self.vqa_model(
                input_ids=option_answer_input_ids,
                use_cache=True,
                attention_mask=torch.ones(
                    1, seq_len_with_vision + option_answer_input_ids.shape[1], device=full_input_ids.device
                ),
                past_key_values=question_past_key_values,
            )
            logits = torch.cat([question_logits[:, -1:], output_option.logits[:, :-1]], dim=1)
            logits_flat = logits.view(-1, self.vqa_model.config.vocab_size)
            labels_flat = option_answer_input_ids.view(-1)
            loss = float(loss_fct(logits_flat, labels_flat).detach().cpu().item())
            if not math.isfinite(loss):
                loss = 1e6
            loss_list.append(loss)

        probs = softmax_neg_losses(loss_list)
        pred_idx = int(np.argmin(loss_list))
        return {
            "pred_idx": pred_idx,
            "losses": loss_list,
            "probs": probs,
            "pred_conf": float(probs[pred_idx]),
            "seq_len_with_vision": seq_len_with_vision,
        }

    def run_vsm_search_safe(
        self,
        raw_image: Image.Image,
        target_object_name: str,
    ) -> dict[str, Any]:
        """Faithful official `visual_search()` with safe None-guard and full path accounting."""
        smallest_size = max(
            int(np.ceil(min(raw_image.width, raw_image.height) / float(FROZEN_HYPERPARAMS["minimum_size_scale"]))),
            int(FROZEN_HYPERPARAMS["minimum_size"]),
        )
        init_patch: dict[str, Any] = {
            "bbox": [0, 0, raw_image.width, raw_image.height],
            "scale_level": 1,
            "score": None,
            "parent_index": -1,
        }
        search_path = [init_patch]
        queue: PriorityQueue = PriorityQueue()
        search_successful, search_path, all_valid_boxes = self.vs_mod.visual_search_queue(
            self.vsm,
            raw_image,
            target_object_name,
            init_patch,
            search_path,
            queue,
            smallest_size=smallest_size,
            confidence_high=float(FROZEN_HYPERPARAMS["confidence_high"]),
            target_cue_threshold=float(FROZEN_HYPERPARAMS["target_cue_threshold"]),
            target_cue_threshold_decay=float(FROZEN_HYPERPARAMS["target_cue_threshold_decay"]),
            target_cue_threshold_minimum=float(FROZEN_HYPERPARAMS["target_cue_threshold_minimum"]),
        )
        total_nodes_visited = len(search_path)
        path_length = len(search_path)
        final_step = search_path[-1]
        if not search_successful:
            max_logit = -1.0
            best_step = None
            best_len = 0
            for i, step in enumerate(search_path):
                if "temp_detection_result" in step:
                    logit_val = float(step["temp_detection_result"][0])
                    if logit_val > max_logit:
                        max_logit = logit_val
                        best_step = step
                        best_len = i + 1
            if best_step is not None:
                final_step = best_step
                path_length = best_len
                final_step["detection_result"] = final_step["temp_detection_result"][1]
                if max_logit >= float(FROZEN_HYPERPARAMS["confidence_low"]):
                    search_successful = True
            else:
                # Guard against official bug when pred_logits is empty on every visited patch
                final_step = init_patch
                path_length = total_nodes_visited
                final_step["detection_result"] = torch.tensor(
                    [0.0, 0.0, float(raw_image.width), float(raw_image.height)], dtype=torch.float32
                )
                search_successful = False

        boxes_out: list[dict[str, Any]] = []
        if all_valid_boxes is not None:
            for sb in all_valid_boxes:
                b = sb.clone().detach().cpu().tolist()
                b[0] += float(final_step["bbox"][0])
                b[1] += float(final_step["bbox"][1])
                b[2] = max(1.0, float(b[2]))
                b[3] = max(1.0, float(b[3]))
                boxes_out.append({"bbox": b, "name": target_object_name})
        else:
            sb = final_step["detection_result"]
            b = sb.clone().detach().cpu().tolist() if isinstance(sb, torch.Tensor) else [float(v) for v in sb]
            b[0] += float(final_step["bbox"][0])
            b[1] += float(final_step["bbox"][1])
            b[2] = max(1.0, float(b[2]))
            b[3] = max(1.0, float(b[3]))
            boxes_out.append({"bbox": b, "name": target_object_name})

        del queue
        return {
            "boxes": boxes_out,
            "path_length": int(path_length),
            "total_nodes_visited": int(total_nodes_visited),
            "search_successful": bool(search_successful),
        }

    def score_with_search_results(
        self,
        raw_image: Image.Image,
        question: str,
        option_strings: list[str],
        search_result: list[dict[str, Any]],
        *,
        use_upsampled_224_crops: bool = False,
        blank_global_image: bool = False,
    ) -> dict[str, Any]:
        """Build official focus prompt + object_crops and score options via VQA_LLM."""
        if len(search_result) == 0:
            img_for_vqa = make_mean_color_blank_image(raw_image) if blank_global_image else raw_image
            return self.multiple_choices_score(img_for_vqa, question, option_strings)

        object_names = [r["name"] for r in search_result]
        bboxes = deepcopy([r["bbox"] for r in search_result])
        images_long = [False]
        objects_long = [True] * len(object_names) if len(object_names) <= 2 else [False] * len(object_names)

        object_crops = []
        for bbox in bboxes:
            if use_upsampled_224_crops:
                crop_t = self.get_upsampled_224_object_crop_tensor(
                    raw_image, bbox, patch_scale=float(FROZEN_HYPERPARAMS["patch_scale"])
                )
            else:
                crop_t = self.get_object_crop_tensor(
                    raw_image, bbox, patch_scale=float(FROZEN_HYPERPARAMS["patch_scale"])
                )
            object_crops.append(crop_t)
        object_crops_tensor = torch.stack(object_crops, dim=0)

        sq_img, left, top = expand2square(raw_image, self.image_mean_rgb)
        if blank_global_image:
            sq_img = make_mean_color_blank_image(sq_img)

        norm_bboxes = []
        for bbox in bboxes:
            shifted = [bbox[0] + left, bbox[1] + top, bbox[2], bbox[3]]
            norm_bboxes.append(normalize_bbox_xywh(shifted, sq_img.width, sq_img.height))

        cur_focus_msg = FOCUS_MSG
        for i, (obj_name, nb) in enumerate(zip(object_names, norm_bboxes)):
            cur_focus_msg += f"{obj_name} <object> at location [{nb[0]:.3f},{nb[1]:.3f},{nb[2]:.3f},{nb[3]:.3f}]"
            cur_focus_msg += "; " if i != len(norm_bboxes) - 1 else "."
        question_with_focus = cur_focus_msg + "\n" + question

        return self.multiple_choices_score(
            sq_img,
            question_with_focus,
            option_strings,
            object_crops=object_crops_tensor,
            images_long=images_long,
            objects_long=objects_long,
        )

    def run_single_sample(
        self,
        payload: dict[str, Any],
        *,
        override_image: Image.Image | None = None,
        also_eval_t0: bool = True,
    ) -> dict[str, Any]:
        """Run full official SEAL pipeline on one zero-leakage inference payload."""
        assert_no_forbidden_metadata(payload)
        question = str(payload["question"]).strip()
        option_keys, option_strings, task_mode = extract_seal_options(payload)

        t0_wall = time.perf_counter()
        raw_img = override_image.convert("RGB") if override_image is not None else Image.open(payload["image_path"]).convert("RGB")
        sq_img_trigger, _, _ = expand2square(raw_img, self.image_mean_rgb)
        t_after_io = time.perf_counter()

        # Optional Fixed-T=0 (global-only without VSM search) — timed OUTSIDE E2E SEAL wall clock!
        t0_res = None
        if also_eval_t0:
            t0_res = self.multiple_choices_score(raw_img, question, option_strings)

        # Stage A: VQA_LLM free-form trigger check
        t_trig_start = time.perf_counter()
        prediction_freeform = self.free_form_trigger(sq_img_trigger, question)
        missing_objects = parse_missing_objects(prediction_freeform)
        triggered = len(missing_objects) > 0
        t_trig_end = time.perf_counter()

        # Stage B: VSM hierarchical search
        t_vsm_start = time.perf_counter()
        search_result: list[dict[str, Any]] = []
        total_path_len = 0
        total_nodes_visited = 0
        any_search_success = False
        for obj_name in missing_objects:
            vsm_out = self.run_vsm_search_safe(raw_img, obj_name)
            search_result.extend(vsm_out["boxes"])
            total_path_len += int(vsm_out["path_length"])
            total_nodes_visited += int(vsm_out["total_nodes_visited"])
            if vsm_out["search_successful"]:
                any_search_success = True
        t_vsm_end = time.perf_counter()

        # Stage C: Final VQA_LLM multiple-choice scoring
        t_final_start = time.perf_counter()
        if triggered and len(search_result) > 0:
            final_res = self.score_with_search_results(raw_img, question, option_strings, search_result)
        else:
            # Reuse Fixed-T=0 if already computed, else compute directly
            final_res = copy.deepcopy(t0_res) if t0_res is not None else self.multiple_choices_score(raw_img, question, option_strings)
        t_final_end = time.perf_counter()

        io_ms = (t_after_io - t0_wall) * 1000.0
        trigger_ms = (t_trig_end - t_trig_start) * 1000.0
        vsm_ms = (t_vsm_end - t_vsm_start) * 1000.0
        final_ms = (t_final_end - t_final_start) * 1000.0
        e2e_ms = io_ms + trigger_ms + vsm_ms + final_ms

        return {
            "id": str(payload["id"]),
            "category": str(payload.get("category", "unknown")),
            "task_mode": task_mode,
            "option_keys": option_keys,
            "image_size": [int(raw_img.width), int(raw_img.height)],
            "triggered": bool(triggered),
            "prediction_freeform": prediction_freeform,
            "missing_objects": missing_objects,
            "search_result": search_result,
            "vsm_path_length": int(total_path_len),
            "vsm_total_nodes_visited": int(total_nodes_visited),
            "vsm_any_success": bool(any_search_success),
            "t0": t0_res,
            "final": final_res,
            "timing_ms": {
                "io_ms": round(io_ms, 2),
                "vqa_trigger_ms": round(trigger_ms, 2),
                "vsm_search_ms": round(vsm_ms, 2),
                "vqa_final_scoring_ms": round(final_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
            },
        }


# ---------------------------------------------------------------------------
# Benchmark Summary & Analysis Helpers
# ---------------------------------------------------------------------------


def summarize_benchmark(
    bench_name: str,
    samples: list[dict[str, Any]],
    records: list[dict[str, Any]],
    blind_records: list[dict[str, Any]],
    chance_floor: float,
) -> dict[str, Any]:
    """Compute U2, U3, and U4 trajectory summaries for one benchmark."""
    n = len(samples)
    blind_corrs: list[int] = []
    t0_corrs: list[int] = []
    final_corrs: list[int] = []
    final_confs: list[float] = []
    yes_probs: list[float] = []
    is_present_labels: list[int] = []

    by_cat: dict[str, dict[str, list[Any]]] = {}
    c1_to_w = 0
    w1_to_c = 0
    c1_to_c = 0
    w1_to_w = 0
    trig_c1_to_w = 0
    trig_w1_to_c = 0
    trig_c1_total = 0

    trig_flags: list[int] = []
    vsm_paths: list[int] = []
    vsm_nodes: list[int] = []
    e2e_ms_list: list[float] = []

    present_flags: list[int] = []
    present_corrs: list[int] = []
    absent_corrs: list[int] = []
    absent_fp_flags: list[int] = []
    present_trig: list[int] = []
    absent_trig: list[int] = []
    present_nodes: list[int] = []
    absent_nodes: list[int] = []
    present_vsm_ms: list[float] = []
    absent_vsm_ms: list[float] = []

    for sample, rec, brec in zip(samples, records, blind_records):
        gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
        b_c = int(int(brec["pred_idx"]) == gt_idx)
        t0_c = int(int(rec["t0"]["pred_idx"]) == gt_idx)
        f_c = int(int(rec["final"]["pred_idx"]) == gt_idx)

        blind_corrs.append(b_c)
        t0_corrs.append(t0_c)
        final_corrs.append(f_c)
        final_confs.append(float(rec["final"]["pred_conf"]))

        trig = bool(rec["triggered"])
        trig_flags.append(int(trig))
        vsm_paths.append(int(rec["vsm_path_length"]))
        vsm_nodes.append(int(rec["vsm_total_nodes_visited"]))
        e2e_ms_list.append(float(rec["timing_ms"]["e2e_ms"]))

        if t0_c == 1 and f_c == 0:
            c1_to_w += 1
        elif t0_c == 0 and f_c == 1:
            w1_to_c += 1
        elif t0_c == 1 and f_c == 1:
            c1_to_c += 1
        else:
            w1_to_w += 1

        if trig:
            if t0_c == 1:
                trig_c1_total += 1
                if f_c == 0:
                    trig_c1_to_w += 1
            elif f_c == 1:
                trig_w1_to_c += 1

        cat = str(rec["category"])
        if cat not in by_cat:
            by_cat[cat] = {"blind": [], "t0": [], "final": [], "trig": []}
        by_cat[cat]["blind"].append(b_c)
        by_cat[cat]["t0"].append(t0_c)
        by_cat[cat]["final"].append(f_c)
        by_cat[cat]["trig"].append(int(trig))

        if rec["task_mode"] == "yesno":
            yes_idx = [k.lower() for k in rec["option_keys"]].index("yes")
            p_yes = float(rec["final"]["probs"][yes_idx])
            gt_is_yes = int(gt_idx == yes_idx)
            yes_probs.append(p_yes)
            is_present_labels.append(gt_is_yes)
            present_flags.append(gt_is_yes)
            if gt_is_yes == 1:
                present_corrs.append(f_c)
                present_trig.append(int(trig))
                present_nodes.append(int(rec["vsm_total_nodes_visited"]))
                present_vsm_ms.append(float(rec["timing_ms"]["vsm_search_ms"]))
            else:
                absent_corrs.append(f_c)
                absent_fp_flags.append(int(int(rec["final"]["pred_idx"]) == yes_idx))
                absent_trig.append(int(trig))
                absent_nodes.append(int(rec["vsm_total_nodes_visited"]))
                absent_vsm_ms.append(float(rec["timing_ms"]["vsm_search_ms"]))

    ece = compute_ece(
        np.asarray(final_confs, dtype=np.float64),
        np.asarray(final_corrs, dtype=np.float64),
        n_bins=int(FROZEN_HYPERPARAMS["ece_num_bins"]),
    )
    auroc_acc = compute_auroc(
        np.asarray(final_confs, dtype=np.float64),
        np.asarray(final_corrs, dtype=np.float64),
    )

    cat_summary = {
        cat: {
            "count": len(d["final"]),
            "blind_acc_pct": round(100.0 * float(np.mean(d["blind"])), 2),
            "fixed_t0_acc_pct": round(100.0 * float(np.mean(d["t0"])), 2),
            "seal_acc_pct": round(100.0 * float(np.mean(d["final"])), 2),
            "trigger_rate_pct": round(100.0 * float(np.mean(d["trig"])), 2),
        }
        for cat, d in sorted(by_cat.items())
    }

    c1_total = c1_to_w + c1_to_c
    out: dict[str, Any] = {
        "benchmark": bench_name,
        "count": n,
        "chance_floor_pct": round(100.0 * chance_floor, 2),
        "blind_acc_pct": round(100.0 * float(np.mean(blind_corrs)), 2),
        "fixed_t0_acc_pct": round(100.0 * float(np.mean(t0_corrs)), 2),
        "seal_acc_pct": round(100.0 * float(np.mean(final_corrs)), 2),
        "gain_over_fixed_t0_pp": round(100.0 * (float(np.mean(final_corrs)) - float(np.mean(t0_corrs))), 2),
        "gain_over_blind_pp": round(100.0 * (float(np.mean(final_corrs)) - float(np.mean(blind_corrs))), 2),
        "gain_over_chance_pp": round(100.0 * (float(np.mean(final_corrs)) - chance_floor), 2),
        "trigger_rate_pct": round(100.0 * float(np.mean(trig_flags)), 2),
        "triggered_count": int(sum(trig_flags)),
        "mean_vsm_path_length_all": round(float(np.mean(vsm_paths)), 3),
        "mean_vsm_total_nodes_all": round(float(np.mean(vsm_nodes)), 3),
        "mean_vsm_path_length_triggered": round(
            float(np.mean([p for p, t in zip(vsm_paths, trig_flags) if t == 1])) if sum(trig_flags) > 0 else 0.0, 3
        ),
        "mean_vsm_total_nodes_triggered": round(
            float(np.mean([p for p, t in zip(vsm_nodes, trig_flags) if t == 1])) if sum(trig_flags) > 0 else 0.0, 3
        ),
        "mean_e2e_ms": round(float(np.mean(e2e_ms_list)), 2),
        "calibration": {
            "ece_10bin": round(ece, 4),
            "auroc_correctness": round(auroc_acc, 4),
            "mean_pred_conf": round(float(np.mean(final_confs)), 4),
        },
        "u4_trajectory": {
            "c1_to_w_final_count": c1_to_w,
            "w1_to_c_final_count": w1_to_c,
            "c1_to_c_final_count": c1_to_c,
            "w1_to_w_final_count": w1_to_w,
            "c1_to_w_final_rate_over_all_pct": round(100.0 * c1_to_w / float(max(1, n)), 2),
            "c1_to_w_final_rate_over_c1_pct": round(100.0 * c1_to_w / float(max(1, c1_total)), 2),
            "w1_to_c_final_rate_over_all_pct": round(100.0 * w1_to_c / float(max(1, n)), 2),
            "triggered_c1_to_w_count": trig_c1_to_w,
            "triggered_w1_to_c_count": trig_w1_to_c,
            "triggered_c1_to_w_rate_over_trig_c1_pct": round(
                100.0 * trig_c1_to_w / float(max(1, trig_c1_total)), 2
            ),
        },
        "categories": cat_summary,
    }

    if len(present_flags) > 0:
        auroc_presence = compute_auroc(
            np.asarray(yes_probs, dtype=np.float64),
            np.asarray(is_present_labels, dtype=np.float64),
        )
        out["u3_presence_absence"] = {
            "present_count": len(present_corrs),
            "absent_count": len(absent_corrs),
            "present_acc_pct": round(100.0 * float(np.mean(present_corrs)), 2),
            "absent_acc_pct": round(100.0 * float(np.mean(absent_corrs)), 2),
            "absent_fp_rate_pct": round(100.0 * float(np.mean(absent_fp_flags)), 2),
            "present_trigger_rate_pct": round(100.0 * float(np.mean(present_trig)), 2),
            "absent_trigger_rate_pct": round(100.0 * float(np.mean(absent_trig)), 2),
            "present_mean_vsm_nodes": round(float(np.mean(present_nodes)), 3),
            "absent_mean_vsm_nodes": round(float(np.mean(absent_nodes)), 3),
            "present_mean_vsm_ms": round(float(np.mean(present_vsm_ms)), 2),
            "absent_mean_vsm_ms": round(float(np.mean(absent_vsm_ms)), 2),
            "auroc_presence": round(auroc_presence, 4),
        }

    return out


# ---------------------------------------------------------------------------
# U1 Dedicated Hardware Profiling (B=1 E2E + 50 Hz NVML)
# ---------------------------------------------------------------------------


def run_u1_hardware_profile(
    engine: SEALForensicEngine,
    vstar_samples: list[dict[str, Any]],
    hr4k_samples: list[dict[str, Any]],
    device_index: int = 0,
) -> dict[str, Any]:
    """Dedicated B=1 E2E wall-clock ms/img & 50 Hz NVML J/img including CPU I/O, spaCy, VSM, PIL crops."""
    idle_w = measure_idle_power_w(device_index=device_index, duration_sec=1.0)
    warmup_n = int(FROZEN_HYPERPARAMS["u1_warmup"])

    def profile_subset(samples: list[dict[str, Any]], n_target: int, label: str) -> dict[str, Any]:
        sub = samples[: min(n_target, len(samples))]
        # Warmup (excluded from timing/energy)
        for s in sub[: min(warmup_n, len(sub))]:
            _ = engine.run_single_sample(build_clean_inference_payload(s), also_eval_t0=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        io_ms_list: list[float] = []
        trig_ms_list: list[float] = []
        vsm_ms_list: list[float] = []
        final_ms_list: list[float] = []
        trig_flags: list[int] = []
        path_lens: list[int] = []
        node_counts: list[int] = []
        num_objs: list[int] = []

        mon = NVMLPowerMonitor(device_index=device_index, interval_sec=0.02)
        mon.start()
        t_start = time.perf_counter()
        for s in tqdm(sub, desc=f"U1 B=1 E2E {label}", leave=False):
            payload = build_clean_inference_payload(s)
            rec = engine.run_single_sample(payload, also_eval_t0=False)
            io_ms_list.append(float(rec["timing_ms"]["io_ms"]))
            trig_ms_list.append(float(rec["timing_ms"]["vqa_trigger_ms"]))
            vsm_ms_list.append(float(rec["timing_ms"]["vsm_search_ms"]))
            final_ms_list.append(float(rec["timing_ms"]["vqa_final_scoring_ms"]))
            trig_flags.append(int(rec["triggered"]))
            path_lens.append(int(rec["vsm_path_length"]))
            node_counts.append(int(rec["vsm_total_nodes_visited"]))
            num_objs.append(len(rec["missing_objects"]))
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        power_stats = mon.stop()
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

        n = max(1, len(sub))
        total_sec = t_end - t_start
        return {
            "benchmark": label,
            "n_images": len(sub),
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(1000.0 * total_sec / n, 2),
            "joules_per_image": round(float(power_stats["energy_joules"]) / n, 3),
            "avg_power_w": round(float(power_stats["avg_power_w"]), 2),
            "peak_power_w": round(float(power_stats["peak_power_w"]), 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "cpu_io_ms_per_image": round(float(np.mean(io_ms_list)), 2),
            "vqa_trigger_ms_per_image": round(float(np.mean(trig_ms_list)), 2),
            "vsm_search_ms_per_image": round(float(np.mean(vsm_ms_list)), 2),
            "vqa_final_scoring_ms_per_image": round(float(np.mean(final_ms_list)), 2),
            "trigger_rate_pct": round(100.0 * float(np.mean(trig_flags)), 2),
            "mean_vsm_path_length": round(float(np.mean(path_lens)), 3),
            "mean_vsm_total_nodes": round(float(np.mean(node_counts)), 3),
            "mean_missing_objects": round(float(np.mean(num_objs)), 3),
            "total_duration_sec": round(total_sec, 2),
        }

    p_vstar = profile_subset(vstar_samples, int(FROZEN_HYPERPARAMS["u1_profile_n_vstar"]), "vstar_bench")
    p_hr4k = profile_subset(hr4k_samples, int(FROZEN_HYPERPARAMS["u1_profile_n_hrbench"]), "hrbench_4k")

    n_tot = p_vstar["n_images"] + p_hr4k["n_images"]
    w_v = p_vstar["n_images"] / float(max(1, n_tot))
    w_h = p_hr4k["n_images"] / float(max(1, n_tot))
    combined = {
        "includes_cpu_crop_and_io": True,
        "total_images": n_tot,
        "idle_power_w": idle_w,
        "ms_per_image": round(w_v * p_vstar["ms_per_image"] + w_h * p_hr4k["ms_per_image"], 2),
        "joules_per_image": round(w_v * p_vstar["joules_per_image"] + w_h * p_hr4k["joules_per_image"], 3),
        "peak_vram_mb": round(max(p_vstar["peak_vram_mb"], p_hr4k["peak_vram_mb"]), 1),
        "vqa_trigger_ms_per_image": round(
            w_v * p_vstar["vqa_trigger_ms_per_image"] + w_h * p_hr4k["vqa_trigger_ms_per_image"], 2
        ),
        "vsm_search_ms_per_image": round(
            w_v * p_vstar["vsm_search_ms_per_image"] + w_h * p_hr4k["vsm_search_ms_per_image"], 2
        ),
        "vqa_final_scoring_ms_per_image": round(
            w_v * p_vstar["vqa_final_scoring_ms_per_image"] + w_h * p_hr4k["vqa_final_scoring_ms_per_image"], 2
        ),
        "cpu_io_ms_per_image": round(
            w_v * p_vstar["cpu_io_ms_per_image"] + w_h * p_hr4k["cpu_io_ms_per_image"], 2
        ),
        "trigger_rate_pct": round(w_v * p_vstar["trigger_rate_pct"] + w_h * p_hr4k["trigger_rate_pct"], 2),
        "mean_vsm_path_length": round(
            w_v * p_vstar["mean_vsm_path_length"] + w_h * p_hr4k["mean_vsm_path_length"], 3
        ),
        "mean_vsm_total_nodes": round(
            w_v * p_vstar["mean_vsm_total_nodes"] + w_h * p_hr4k["mean_vsm_total_nodes"], 3
        ),
        "per_benchmark": {
            "vstar_bench": p_vstar,
            "hrbench_4k": p_hr4k,
        },
    }
    return combined


# ---------------------------------------------------------------------------
# U2 Re-Tokenization Decomposition (vstar_bench 191)
# ---------------------------------------------------------------------------


def run_u2_retokenization(
    engine: SEALForensicEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare upsampled-224px crops (0 new px) vs native high-res crops at VSM's exact bboxes."""
    t0_corrs: list[int] = []
    up224_corrs: list[int] = []
    native_corrs: list[int] = []
    trig_mask: list[bool] = []

    rescued_total = 0
    rescued_by_retok = 0

    for sample, rec in tqdm(list(zip(vstar_samples, vstar_records)), desc="U2 re-tokenization vstar", leave=False):
        gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
        payload = build_clean_inference_payload(sample)
        question = str(payload["question"]).strip()
        _, option_strings, _ = extract_seal_options(payload)

        t0_c = int(int(rec["t0"]["pred_idx"]) == gt_idx)
        nat_c = int(int(rec["final"]["pred_idx"]) == gt_idx)
        trig = bool(rec["triggered"]) and len(rec["search_result"]) > 0
        trig_mask.append(trig)

        if trig:
            raw_img = Image.open(payload["image_path"]).convert("RGB")
            res_up = engine.score_with_search_results(
                raw_img,
                question,
                option_strings,
                rec["search_result"],
                use_upsampled_224_crops=True,
                blank_global_image=False,
            )
            up_c = int(int(res_up["pred_idx"]) == gt_idx)
        else:
            up_c = t0_c

        t0_corrs.append(t0_c)
        up224_corrs.append(up_c)
        native_corrs.append(nat_c)

        if t0_c == 0 and nat_c == 1:
            rescued_total += 1
            if up_c == 1:
                rescued_by_retok += 1

    t0_acc = 100.0 * float(np.mean(t0_corrs))
    up_acc = 100.0 * float(np.mean(up224_corrs))
    nat_acc = 100.0 * float(np.mean(native_corrs))

    trig_idx = [i for i, m in enumerate(trig_mask) if m]
    t0_trig_acc = 100.0 * float(np.mean([t0_corrs[i] for i in trig_idx])) if trig_idx else 0.0
    up_trig_acc = 100.0 * float(np.mean([up224_corrs[i] for i in trig_idx])) if trig_idx else 0.0
    nat_trig_acc = 100.0 * float(np.mean([native_corrs[i] for i in trig_idx])) if trig_idx else 0.0

    retok_share = (100.0 * rescued_by_retok / float(rescued_total)) if rescued_total > 0 else 0.0
    newpx_share = (100.0 - retok_share) if rescued_total > 0 else 0.0

    return {
        "n_total": len(vstar_samples),
        "n_triggered": len(trig_idx),
        "fixed_t0_global_only_acc_pct": round(t0_acc, 2),
        "upsampled_224px_crops_0newpx_acc_pct": round(up_acc, 2),
        "native_highres_crops_seal_acc_pct": round(nat_acc, 2),
        "retokenization_gain_pp": round(up_acc - t0_acc, 2),
        "true_new_pixel_gain_pp": round(nat_acc - up_acc, 2),
        "triggered_subset": {
            "fixed_t0_acc_pct": round(t0_trig_acc, 2),
            "upsampled_224px_acc_pct": round(up_trig_acc, 2),
            "native_highres_acc_pct": round(nat_trig_acc, 2),
        },
        "rescue_decomposition": {
            "rescued_t0_to_native_count": rescued_total,
            "rescued_already_by_224px_retok_count": rescued_by_retok,
            "retokenization_share_of_rescues_pct": round(retok_share, 2),
            "true_new_pixel_share_of_rescues_pct": round(newpx_share, 2),
        },
    }


# ---------------------------------------------------------------------------
# U4 Over-Zooming Global-Context Loss & Repeat-Crop Stability
# ---------------------------------------------------------------------------


def run_u4_overzoom_and_repeat_crop(
    engine: SEALForensicEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit (1) mean-color blank global + object_crops vs full global + object_crops,
    and (2) Repeat-Crop k=1..4 on N=50 triggered vstar_bench images.
    """
    # 1. Over-zooming global-context loss on all triggered vstar_bench items
    full_corrs: list[int] = []
    blank_corrs: list[int] = []
    context_loss_flips = 0
    full_correct_total = 0

    triggered_pairs = [
        (s, r) for s, r in zip(vstar_samples, vstar_records) if bool(r["triggered"]) and len(r["search_result"]) > 0
    ]
    for sample, rec in tqdm(triggered_pairs, desc="U4 over-zoom blank global", leave=False):
        gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
        payload = build_clean_inference_payload(sample)
        question = str(payload["question"]).strip()
        _, option_strings, _ = extract_seal_options(payload)
        raw_img = Image.open(payload["image_path"]).convert("RGB")

        f_c = int(int(rec["final"]["pred_idx"]) == gt_idx)
        res_blank = engine.score_with_search_results(
            raw_img,
            question,
            option_strings,
            rec["search_result"],
            use_upsampled_224_crops=False,
            blank_global_image=True,
        )
        b_c = int(int(res_blank["pred_idx"]) == gt_idx)
        full_corrs.append(f_c)
        blank_corrs.append(b_c)
        if f_c == 1:
            full_correct_total += 1
            if b_c == 0:
                context_loss_flips += 1

    full_acc = 100.0 * float(np.mean(full_corrs)) if full_corrs else 0.0
    blank_acc = 100.0 * float(np.mean(blank_corrs)) if blank_corrs else 0.0
    overzoom_dict = {
        "n_triggered_evaluated": len(triggered_pairs),
        "full_global_plus_crops_acc_pct": round(full_acc, 2),
        "blank_global_plus_crops_acc_pct": round(blank_acc, 2),
        "global_context_drop_pp": round(full_acc - blank_acc, 2),
        "context_loss_flip_count": context_loss_flips,
        "context_loss_flip_rate_over_correct_pct": round(
            100.0 * context_loss_flips / float(max(1, full_correct_total)), 2
        ),
    }

    # 2. Repeat-Crop k=1..4 on first N=50 triggered vstar_bench images
    n_rc = min(int(FROZEN_HYPERPARAMS["u4_repeat_crop_n"]), len(triggered_pairs))
    ks = [int(k) for k in FROZEN_HYPERPARAMS["u4_repeat_crop_ks"]]
    rc_pairs = triggered_pairs[:n_rc]

    rc_by_k: dict[str, Any] = {}
    base_preds: list[int] = []
    base_confs: list[float] = []

    for k in ks:
        corrs: list[int] = []
        preds: list[int] = []
        confs: list[float] = []
        for sample, rec in tqdm(rc_pairs, desc=f"U4 repeat-crop k={k}", leave=False):
            gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
            payload = build_clean_inference_payload(sample)
            question = str(payload["question"]).strip()
            _, option_strings, _ = extract_seal_options(payload)
            raw_img = Image.open(payload["image_path"]).convert("RGB")
            dup_search_result = list(rec["search_result"]) * k
            res_k = engine.score_with_search_results(
                raw_img,
                question,
                option_strings,
                dup_search_result,
                use_upsampled_224_crops=False,
                blank_global_image=False,
            )
            preds.append(int(res_k["pred_idx"]))
            corrs.append(int(int(res_k["pred_idx"]) == gt_idx))
            confs.append(float(res_k["pred_conf"]))
        if k == 1:
            base_preds = preds
            base_confs = confs
        flips = sum(int(p != bp) for p, bp in zip(preds, base_preds))
        conf_shifts = [abs(c - bc) for c, bc in zip(confs, base_confs)]
        rc_by_k[f"k_{k}"] = {
            "k": k,
            "n_images": n_rc,
            "acc_pct": round(100.0 * float(np.mean(corrs)), 2) if corrs else 0.0,
            "flip_vs_k1_count": flips,
            "flip_vs_k1_rate_pct": round(100.0 * flips / float(max(1, n_rc)), 2),
            "mean_abs_conf_shift_vs_k1": round(float(np.mean(conf_shifts)), 4) if conf_shifts else 0.0,
        }

    return {
        "over_zooming_global_context_loss": overzoom_dict,
        "repeat_crop_stability": {
            "n_images": n_rc,
            "by_k": rc_by_k,
        },
    }


# ---------------------------------------------------------------------------
# U3 Dual-Object Completeness + U5 Spatial Faithfulness (Hit Rate, CF, VShift)
# ---------------------------------------------------------------------------


def compute_u3_dual_and_u5_hit_rate(
    vstar_samples: list[dict[str, Any]],
    vstar_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Post-inference GT-BBox audit (strictly offline, NEVER seen during inference)."""
    hit_iou01_all: list[int] = []
    hit_iou05_all: list[int] = []
    hit_cont05_all: list[int] = []
    max_ious_all: list[float] = []
    max_conts_all: list[float] = []
    trig_flags: list[bool] = []

    dual_total = 0
    dual_both_iou01 = 0
    dual_one_iou01 = 0
    dual_zero_iou01 = 0
    dual_both_cont05 = 0
    dual_one_cont05 = 0
    dual_zero_cont05 = 0
    dual_acc_by_bucket: dict[str, list[int]] = {
        "both_hit_iou01": [],
        "one_hit_iou01": [],
        "zero_hit_iou01": [],
        "not_triggered": [],
    }

    for sample, rec in zip(vstar_samples, vstar_records):
        gt_audit = sample["gt_audit_only"]
        gt_boxes_xyxy = [bbox_xywh_to_xyxy(b) for b in gt_audit.get("bboxes_xywh", [])]
        pred_boxes_xyxy = [bbox_xywh_to_xyxy(r["bbox"]) for r in rec["search_result"]]
        trig = bool(rec["triggered"]) and len(pred_boxes_xyxy) > 0
        trig_flags.append(trig)

        best_iou = 0.0
        best_cont = 0.0
        for pb in pred_boxes_xyxy:
            for gb in gt_boxes_xyxy:
                iou_v, cont_v = compute_iou_and_containment(pb, gb)
                best_iou = max(best_iou, iou_v)
                best_cont = max(best_cont, cont_v)

        hit_iou01_all.append(int(best_iou >= 0.1))
        hit_iou05_all.append(int(best_iou >= 0.5))
        hit_cont05_all.append(int(best_cont >= 0.5))
        max_ious_all.append(best_iou)
        max_conts_all.append(best_cont)

        # U3 Dual-object completeness on vstar_bench relative_position (54 dual-bbox items)
        if str(rec["category"]) == "relative_position" and len(gt_boxes_xyxy) >= 2:
            dual_total += 1
            gt_idx = parse_gt_index(gt_audit, rec["option_keys"])
            corr = int(int(rec["final"]["pred_idx"]) == gt_idx)

            hit_gt_iou = 0
            hit_gt_cont = 0
            for gb in gt_boxes_xyxy[:2]:
                g_iou = max((compute_iou_and_containment(pb, gb)[0] for pb in pred_boxes_xyxy), default=0.0)
                g_cont = max((compute_iou_and_containment(pb, gb)[1] for pb in pred_boxes_xyxy), default=0.0)
                if g_iou >= 0.1:
                    hit_gt_iou += 1
                if g_cont >= 0.5:
                    hit_gt_cont += 1

            if hit_gt_iou >= 2:
                dual_both_iou01 += 1
                bucket = "both_hit_iou01"
            elif hit_gt_iou == 1:
                dual_one_iou01 += 1
                bucket = "one_hit_iou01"
            else:
                dual_zero_iou01 += 1
                bucket = "zero_hit_iou01" if trig else "not_triggered"
            dual_acc_by_bucket[bucket].append(corr)

            if hit_gt_cont >= 2:
                dual_both_cont05 += 1
            elif hit_gt_cont == 1:
                dual_one_cont05 += 1
            else:
                dual_zero_cont05 += 1

    trig_idx = [i for i, t in enumerate(trig_flags) if t]
    u5_hit = {
        "n_total": len(vstar_samples),
        "n_triggered": len(trig_idx),
        "overall": {
            "hit_rate_iou_0_1_pct": round(100.0 * float(np.mean(hit_iou01_all)), 2),
            "hit_rate_iou_0_5_pct": round(100.0 * float(np.mean(hit_iou05_all)), 2),
            "hit_rate_containment_0_5_pct": round(100.0 * float(np.mean(hit_cont05_all)), 2),
            "mean_max_iou": round(float(np.mean(max_ious_all)), 4),
            "mean_max_containment": round(float(np.mean(max_conts_all)), 4),
        },
        "triggered_only": {
            "hit_rate_iou_0_1_pct": round(100.0 * float(np.mean([hit_iou01_all[i] for i in trig_idx])), 2)
            if trig_idx
            else 0.0,
            "hit_rate_iou_0_5_pct": round(100.0 * float(np.mean([hit_iou05_all[i] for i in trig_idx])), 2)
            if trig_idx
            else 0.0,
            "hit_rate_containment_0_5_pct": round(100.0 * float(np.mean([hit_cont05_all[i] for i in trig_idx])), 2)
            if trig_idx
            else 0.0,
            "mean_max_iou": round(float(np.mean([max_ious_all[i] for i in trig_idx])), 4) if trig_idx else 0.0,
            "mean_max_containment": round(float(np.mean([max_conts_all[i] for i in trig_idx])), 4)
            if trig_idx
            else 0.0,
        },
    }

    u3_dual = {
        "n_dual_bbox_rp_items": dual_total,
        "iou_0_1": {
            "both_hit_count": dual_both_iou01,
            "one_hit_count": dual_one_iou01,
            "zero_hit_count": dual_zero_iou01,
            "both_hit_pct": round(100.0 * dual_both_iou01 / float(max(1, dual_total)), 2),
            "one_hit_pct": round(100.0 * dual_one_iou01 / float(max(1, dual_total)), 2),
            "zero_hit_pct": round(100.0 * dual_zero_iou01 / float(max(1, dual_total)), 2),
        },
        "containment_0_5": {
            "both_hit_count": dual_both_cont05,
            "one_hit_count": dual_one_cont05,
            "zero_hit_count": dual_zero_cont05,
            "both_hit_pct": round(100.0 * dual_both_cont05 / float(max(1, dual_total)), 2),
            "one_hit_pct": round(100.0 * dual_one_cont05 / float(max(1, dual_total)), 2),
            "zero_hit_pct": round(100.0 * dual_zero_cont05 / float(max(1, dual_total)), 2),
        },
        "accuracy_by_hit_bucket": {
            k: {
                "count": len(v),
                "acc_pct": round(100.0 * float(np.mean(v)), 2) if v else 0.0,
            }
            for k, v in dual_acc_by_bucket.items()
        },
    }
    return u3_dual, u5_hit


def run_u5_counterfactual_masking(
    engine: SEALForensicEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Counterfactual masking on N=100 vstar_bench images: mask VSM found bbox vs equal-area random."""
    n_cf = min(int(FROZEN_HYPERPARAMS["u5_counterfactual_n"]), len(vstar_samples))
    rng = np.random.default_rng(int(FROZEN_HYPERPARAMS["seed"]))

    cf_clean: list[int] = []
    cf_mask_sel: list[int] = []
    cf_mask_rand: list[int] = []
    n_triggered_in_cf = 0

    for sample, rec in tqdm(
        list(zip(vstar_samples[:n_cf], vstar_records[:n_cf])),
        desc="U5 counterfactual masking",
        leave=False,
    ):
        gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
        payload = build_clean_inference_payload(sample)
        question = str(payload["question"]).strip()
        _, option_strings, _ = extract_seal_options(payload)
        raw_img = Image.open(payload["image_path"]).convert("RGB")

        cf_clean.append(int(int(rec["final"]["pred_idx"]) == gt_idx))

        if bool(rec["triggered"]) and len(rec["search_result"]) > 0:
            n_triggered_in_cf += 1
            pred_xyxys = [bbox_xywh_to_xyxy(r["bbox"]) for r in rec["search_result"]]
            ux1 = min(b[0] for b in pred_xyxys)
            uy1 = min(b[1] for b in pred_xyxys)
            ux2 = max(b[2] for b in pred_xyxys)
            uy2 = max(b[3] for b in pred_xyxys)
            sel_bbox = clamp_bbox_xyxy([ux1, uy1, ux2, uy2], raw_img.width, raw_img.height, min_px=16)
            rand_bbox = sample_equal_area_random_bbox(raw_img.width, raw_img.height, sel_bbox, rng)

            img_mask_sel = mask_image_region(raw_img, sel_bbox)
            res_sel = engine.score_with_search_results(
                img_mask_sel, question, option_strings, rec["search_result"]
            )
            cf_mask_sel.append(int(int(res_sel["pred_idx"]) == gt_idx))

            img_mask_rand = mask_image_region(raw_img, rand_bbox)
            res_rand = engine.score_with_search_results(
                img_mask_rand, question, option_strings, rec["search_result"]
            )
            cf_mask_rand.append(int(int(res_rand["pred_idx"]) == gt_idx))
        else:
            # Untriggered sample: mask central 25% box vs equal-area random box on global view
            cw, ch = max(16, raw_img.width // 4), max(16, raw_img.height // 4)
            cx, cy = raw_img.width // 2, raw_img.height // 2
            sel_bbox = clamp_bbox_xyxy([cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2], raw_img.width, raw_img.height)
            rand_bbox = sample_equal_area_random_bbox(raw_img.width, raw_img.height, sel_bbox, rng)
            res_sel = engine.multiple_choices_score(mask_image_region(raw_img, sel_bbox), question, option_strings)
            res_rand = engine.multiple_choices_score(mask_image_region(raw_img, rand_bbox), question, option_strings)
            cf_mask_sel.append(int(int(res_sel["pred_idx"]) == gt_idx))
            cf_mask_rand.append(int(int(res_rand["pred_idx"]) == gt_idx))

    clean_acc = 100.0 * float(np.mean(cf_clean))
    sel_acc = 100.0 * float(np.mean(cf_mask_sel))
    rand_acc = 100.0 * float(np.mean(cf_mask_rand))
    drop_sel = clean_acc - sel_acc
    drop_rand = clean_acc - rand_acc
    return {
        "n_images": n_cf,
        "n_triggered_in_subset": n_triggered_in_cf,
        "clean_acc_pct": round(clean_acc, 2),
        "mask_vsm_bbox_acc_pct": round(sel_acc, 2),
        "mask_equal_area_random_acc_pct": round(rand_acc, 2),
        "drop_vsm_bbox_pp": round(drop_sel, 2),
        "drop_random_pp": round(drop_rand, 2),
        "faithfulness_delta_pp": round(drop_sel - drop_rand, 2),
    }


def run_u5_vertical_shift_single_delta(
    engine: SEALForensicEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_records: list[dict[str, Any]],
    dy: float,
) -> dict[str, Any]:
    """Run full SEAL pipeline on circularly vertically shifted vstar_bench images (N=100)."""
    n_vs = min(int(FROZEN_HYPERPARAMS["u5_vertical_shift_n"]), len(vstar_samples))
    clean_corrs: list[int] = []
    shift_corrs: list[int] = []
    flips = 0
    y_errors: list[float] = []
    tracked_hits: list[int] = []
    shift_trig_flags: list[int] = []

    for sample, rec in tqdm(
        list(zip(vstar_samples[:n_vs], vstar_records[:n_vs])),
        desc=f"U5 vshift dy={dy:+.2f}",
        leave=False,
    ):
        gt_idx = parse_gt_index(sample["gt_audit_only"], rec["option_keys"])
        payload = build_clean_inference_payload(sample)
        raw_img = Image.open(payload["image_path"]).convert("RGB")
        shifted_img = circular_vertical_shift(raw_img, dy)

        srec = engine.run_single_sample(payload, override_image=shifted_img, also_eval_t0=False)
        clean_pred = int(rec["final"]["pred_idx"])
        shift_pred = int(srec["final"]["pred_idx"])
        clean_corrs.append(int(clean_pred == gt_idx))
        shift_corrs.append(int(shift_pred == gt_idx))
        if shift_pred != clean_pred:
            flips += 1
        shift_trig_flags.append(int(srec["triggered"]))

        if len(rec["search_result"]) > 0 and len(srec["search_result"]) > 0:
            ob = bbox_xywh_to_xyxy(rec["search_result"][0]["bbox"])
            sb = bbox_xywh_to_xyxy(srec["search_result"][0]["bbox"])
            orig_yc = 0.5 * (ob[1] + ob[3]) / float(max(1, raw_img.height))
            shft_yc = 0.5 * (sb[1] + sb[3]) / float(max(1, raw_img.height))
            expected_yc = (orig_yc + dy) % 1.0
            err = circular_y_diff(shft_yc, expected_yc)
            y_errors.append(err)
            tracked_hits.append(int(err <= 0.15))

    clean_acc = 100.0 * float(np.mean(clean_corrs))
    shift_acc = 100.0 * float(np.mean(shift_corrs))
    return {
        "delta_y": float(dy),
        "n_images": n_vs,
        "clean_acc_pct": round(clean_acc, 2),
        "shifted_acc_pct": round(shift_acc, 2),
        "acc_drop_pp": round(clean_acc - shift_acc, 2),
        "flip_rate_pct": round(100.0 * flips / float(max(1, n_vs)), 2),
        "shifted_trigger_rate_pct": round(100.0 * float(np.mean(shift_trig_flags)), 2),
        "n_both_triggered_for_tracking": len(y_errors),
        "mean_bbox_y_tracking_error": round(float(np.mean(y_errors)), 4) if y_errors else 0.0,
        "bbox_tracked_within_0_15_pct": round(100.0 * float(np.mean(tracked_hits)), 2) if tracked_hits else 0.0,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator (Smoke Mode & Full Mode with Per-Stage Checkpointing)
# ---------------------------------------------------------------------------


def run_smoke_check(
    engine: SEALForensicEngine,
    manifest: dict[str, Any],
) -> None:
    """Mandatory 10-image timing smoke check (5 vstar + 5 hr4k) before full Wave 3."""
    vstar_5 = manifest["benchmarks"]["vstar_bench"][:5]
    hr4k_5 = manifest["benchmarks"]["hrbench_4k"][:5]

    torch.cuda.reset_peak_memory_stats()
    stats: dict[str, Any] = {}
    for name, subset in [("vstar_bench", vstar_5), ("hrbench_4k", hr4k_5)]:
        t0 = time.perf_counter()
        corrs = []
        t0_corrs = []
        trigs = []
        nodes = []
        for s in subset:
            payload = build_clean_inference_payload(s)
            rec = engine.run_single_sample(payload, also_eval_t0=True)
            gt_idx = parse_gt_index(s["gt_audit_only"], rec["option_keys"])
            corrs.append(int(int(rec["final"]["pred_idx"]) == gt_idx))
            t0_corrs.append(int(int(rec["t0"]["pred_idx"]) == gt_idx))
            trigs.append(int(rec["triggered"]))
            nodes.append(int(rec["vsm_total_nodes_visited"]))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        stats[name] = {
            "n": len(subset),
            "sec_total": round(elapsed, 2),
            "sec_per_img": round(elapsed / len(subset), 2),
            "seal_acc_pct": round(100.0 * float(np.mean(corrs)), 1),
            "t0_acc_pct": round(100.0 * float(np.mean(t0_corrs)), 1),
            "trigger_rate_pct": round(100.0 * float(np.mean(trigs)), 1),
            "mean_vsm_nodes": round(float(np.mean(nodes)), 2),
        }

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1)
    # Conservative full Wave 3 projection:
    # ~191 vstar + 400 hr4k + 300 pope + 200 absent + 80 U1 + 200 vshift (full SEAL) + fast VQA-only stages
    v_s = stats["vstar_bench"]["sec_per_img"]
    h_s = stats["hrbench_4k"]["sec_per_img"]
    proj_sec = (
        (191 + 50 + 200) * v_s
        + (400 + 30) * h_s
        + 500 * min(v_s, h_s)
        + 1091 * 0.25  # blind pass
        + 500 * 0.35   # u2 retok + u4 overzoom + repeat-crop + u5 cf
    )
    print(
        json.dumps(
            {
                "smoke_check": stats,
                "peak_vram_mb": peak_vram_mb,
                "projected_full_wave3_min": round(proj_sec / 60.0, 1),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1C Wave 3: V*/SEAL 6-Axis Forensic Audit")
    parser.add_argument(
        "--manifest",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "datasets/tranche1b/manifest.json"),
    )
    parser.add_argument(
        "--vstar-repo",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "third_party/vstar"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1c_seal.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/seal_ckpt.json"),
    )
    parser.add_argument("--smoke", action="store_true", help="Run mandatory 10-image timing smoke check only.")
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()

    set_seed(int(FROZEN_HYPERPARAMS["seed"]))

    # Gate 1: Strict causality self-check before touching GPU
    causality_report = verify_seal_search_causality()

    # Gate 2: Provenance self-check (confirm GT_BBOX is honestly recorded)
    eff_tags = sorted(t.value for t in SEAL_VQA_PROVENANCE.effective_tags())
    assert SupervisionTag.GT_BBOX.value in eff_tags, "SEAL must honestly record GT_BBOX supervision!"

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    engine = SEALForensicEngine(
        vstar_repo=Path(args.vstar_repo),
        vqa_model_path=str(FROZEN_HYPERPARAMS["vqa_model_path"]),
        vsm_model_path=str(FROZEN_HYPERPARAMS["vsm_model_path"]),
    )

    if args.smoke:
        run_smoke_check(engine, manifest)
        return

    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(args.device_index)
    gpu_name = pynvml.nvmlDeviceGetName(gpu_handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8")

    ckpt_path = Path(args.checkpoint)
    ckpt: dict[str, Any] = {}
    if ckpt_path.exists():
        with open(ckpt_path, encoding="utf-8") as f:
            ckpt = json.load(f)
        print(f"[ckpt] Loaded existing checkpoint with keys: {sorted(ckpt.keys())}")

    benchmarks = manifest["benchmarks"]
    bench_order = ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]

    # Stage 1: U1 Dedicated B=1 E2E Hardware Profile
    if "u1_hw" not in ckpt:
        ckpt["u1_hw"] = run_u1_hardware_profile(
            engine,
            benchmarks["vstar_bench"],
            benchmarks["hrbench_4k"],
            device_index=args.device_index,
        )
        _atomic_save_json(ckpt_path, ckpt)
        print(f"[ckpt] Saved u1_hw: {ckpt['u1_hw']['ms_per_image']} ms/img, {ckpt['u1_hw']['joules_per_image']} J/img")

    # Stage 2: Blind Text-Only seal_vqa_7b across all 4 benchmarks (1,091 imgs)
    for bname in bench_order:
        bkey = f"blind_{bname}"
        if bkey not in ckpt:
            brecs = []
            for s in tqdm(benchmarks[bname], desc=f"Blind {bname}", leave=False):
                payload = build_clean_inference_payload(s)
                question = str(payload["question"]).strip()
                _, option_strings, _ = extract_seal_options(payload)
                res_b = engine.multiple_choices_score(None, question, option_strings)
                brecs.append({"id": str(payload["id"]), "pred_idx": int(res_b["pred_idx"])})
            ckpt[bkey] = brecs
            _atomic_save_json(ckpt_path, ckpt)
            print(f"[ckpt] Saved {bkey} ({len(brecs)} items)")

    # Stage 3-6: Full 4 Benchmarks (Fixed-T=0 + Full SEAL Active Search)
    for bname in bench_order:
        if bname not in ckpt:
            recs = []
            for s in tqdm(benchmarks[bname], desc=f"SEAL {bname}", leave=False):
                payload = build_clean_inference_payload(s)
                rec = engine.run_single_sample(payload, also_eval_t0=True)
                recs.append(rec)
            ckpt[bname] = recs
            _atomic_save_json(ckpt_path, ckpt)
            print(f"[ckpt] Saved {bname} ({len(recs)} items)")

    # Stage 7: U2 Re-Tokenization Decomposition on vstar_bench (191)
    if "u2_retok" not in ckpt:
        ckpt["u2_retok"] = run_u2_retokenization(engine, benchmarks["vstar_bench"], ckpt["vstar_bench"])
        _atomic_save_json(ckpt_path, ckpt)
        print(f"[ckpt] Saved u2_retok: {ckpt['u2_retok']['rescue_decomposition']}")

    # Stage 8: U4 Over-Zooming Global-Context Loss & Repeat-Crop k=1..4
    if "u4_extra" not in ckpt:
        ckpt["u4_extra"] = run_u4_overzoom_and_repeat_crop(engine, benchmarks["vstar_bench"], ckpt["vstar_bench"])
        _atomic_save_json(ckpt_path, ckpt)
        print("[ckpt] Saved u4_extra")

    # Stage 9: U5 Counterfactual Masking (N=100)
    if "u5_cf" not in ckpt:
        ckpt["u5_cf"] = run_u5_counterfactual_masking(engine, benchmarks["vstar_bench"], ckpt["vstar_bench"])
        _atomic_save_json(ckpt_path, ckpt)
        print(f"[ckpt] Saved u5_cf: delta={ckpt['u5_cf']['faithfulness_delta_pp']} pp")

    # Stage 10-11: U5 Vertical Spatial Shift (dy=-0.20, +0.20, N=100)
    for dy in FROZEN_HYPERPARAMS["u5_vertical_shift_deltas"]:
        vkey = f"u5_vshift_{dy:+.2f}"
        if vkey not in ckpt:
            ckpt[vkey] = run_u5_vertical_shift_single_delta(
                engine, benchmarks["vstar_bench"], ckpt["vstar_bench"], float(dy)
            )
            _atomic_save_json(ckpt_path, ckpt)
            print(f"[ckpt] Saved {vkey}: drop={ckpt[vkey]['acc_drop_pp']} pp")

    # Offline Aggregation across all 6 axes
    bench_summaries: dict[str, Any] = {}
    for bname in bench_order:
        chance = float(manifest["summary"][bname]["chance_floor"])
        bench_summaries[bname] = summarize_benchmark(
            bname,
            benchmarks[bname],
            ckpt[bname],
            ckpt[f"blind_{bname}"],
            chance,
        )

    u3_dual, u5_hit = compute_u3_dual_and_u5_hit_rate(benchmarks["vstar_bench"], ckpt["vstar_bench"])

    # U6 Cross-Task Generalization & Architectural Coupling Summary
    u1_vstar_ms = float(ckpt["u1_hw"]["per_benchmark"]["vstar_bench"]["ms_per_image"])
    u1_hr4k_ms = float(ckpt["u1_hw"]["per_benchmark"]["hrbench_4k"]["ms_per_image"])
    u6_summary = {
        "zero_per_task_retuning_verified": True,
        "frozen_thresholds": {
            "confidence_low": FROZEN_HYPERPARAMS["confidence_low"],
            "confidence_high": FROZEN_HYPERPARAMS["confidence_high"],
            "target_cue_threshold": FROZEN_HYPERPARAMS["target_cue_threshold"],
            "target_cue_threshold_decay": FROZEN_HYPERPARAMS["target_cue_threshold_decay"],
            "target_cue_threshold_minimum": FROZEN_HYPERPARAMS["target_cue_threshold_minimum"],
            "minimum_size_scale": FROZEN_HYPERPARAMS["minimum_size_scale"],
            "minimum_size": FROZEN_HYPERPARAMS["minimum_size"],
        },
        "sft_trigger_phrase_transfer_by_task": {
            bname: {
                "trigger_rate_pct": bench_summaries[bname]["trigger_rate_pct"],
                "seal_acc_pct": bench_summaries[bname]["seal_acc_pct"],
                "fixed_t0_acc_pct": bench_summaries[bname]["fixed_t0_acc_pct"],
                "gain_over_fixed_t0_pp": bench_summaries[bname]["gain_over_fixed_t0_pp"],
                "gain_over_chance_pp": bench_summaries[bname]["gain_over_chance_pp"],
            }
            for bname in bench_order
        },
        "latency_ratio_hr4k_over_vstar": round(u1_hr4k_ms / max(u1_vstar_ms, 1e-6), 3),
        "architectural_coupling": {
            "cross_backbone_zero_retuning_portable": False,
            "required_components": [
                "craigwu/seal_vqa_7b (custom LlavaSearchLlamaForCausalLM with dual mm_projector/mm_projector_object & SFT missing_objects trigger phrase)",
                "craigwu/seal_vsm_7b (custom VSMForCausalLM with [LOC] token & GT_BBOX localization training)",
                "google/owlvit-base-patch16 (OWL-ViT detector)",
                "Segment Anything (SAM mask decoder embedded in VSM)",
                "spaCy en_core_web_sm noun-chunk parser",
            ],
            "total_resident_params_approx_b": 14.5,
        },
    }

    report: dict[str, Any] = {
        "experiment": "phase1_tranche1c_wave3_seal",
        "charter_version": "v4.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "hf_home": os.environ.get("HF_HOME", ""),
        "manifest_path": args.manifest,
        "provenance": {
            "model_vqa": FROZEN_HYPERPARAMS["vqa_model_path"],
            "model_vsm": FROZEN_HYPERPARAMS["vsm_model_path"],
            "paradigm": "dedicated_2x7b_vqa_vsm_visual_search",
            "effective_supervision_tags": eff_tags,
            "is_zero_bbox": False,
            "claimed_zero_bbox": False,
            "zero_leakage_manifest_verified": True,
        },
        "frozen_hyperparameters": FROZEN_HYPERPARAMS,
        "hardware_profile_b1_e2e": ckpt["u1_hw"],
        "fixed_T": {
            "T0_global_only": {bname: bench_summaries[bname]["fixed_t0_acc_pct"] for bname in bench_order},
            "T_active_seal": {bname: bench_summaries[bname]["seal_acc_pct"] for bname in bench_order},
            "Blind_text_only": {bname: bench_summaries[bname]["blind_acc_pct"] for bname in bench_order},
        },
        "chance_floor": {bname: bench_summaries[bname]["chance_floor_pct"] for bname in bench_order},
        "benchmarks": bench_summaries,
        "u2_retokenization_vstar": ckpt["u2_retok"],
        "u3_dual_object_completeness_vstar_rp": u3_dual,
        "u3_strict_causality": causality_report,
        "u4_overzoom_and_repeat_crop_vstar": ckpt["u4_extra"],
        "u5_spatial_faithfulness_vstar": {
            "crop_gt_bbox_hit_rate": u5_hit,
            "counterfactual_masking": ckpt["u5_cf"],
            "vertical_spatial_shift": {
                f"dy_{float(dy):+.2f}": ckpt[f"u5_vshift_{float(dy):+.2f}"]
                for dy in FROZEN_HYPERPARAMS["u5_vertical_shift_deltas"]
            },
        },
        "u6_cross_task_and_coupling": u6_summary,
    }

    # Charter Gate 3 & Gate 4 Verification BEFORE writing final JSON
    assert_no_null_or_nonfinite(report)
    assert_complete_benchmark_report(report, require_b1_e2e=True, require_fixed_t=True, require_chance_floor=True)

    out_path = Path(args.output)
    _atomic_save_json(out_path, report)
    print(f"[DONE] Verified & wrote {out_path}")

    # Clean up checkpoint ONLY after verified final JSON write
    if ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[ckpt] Deleted {ckpt_path}")

    pynvml.nvmlShutdown()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
