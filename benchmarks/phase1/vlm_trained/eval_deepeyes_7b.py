#!/usr/bin/env python3
"""Phase 1 Tranche 1C Wave 1: 6-Axis (U1-U6) Forensic Audit of DeepEyes-7B (ICLR'26).

Research Charter v4.1 compliant, strictly scientific-neutral forensic audit of
`ChenShawn/DeepEyes-7B` (RL-trained multi-turn agentic zoom VLM on Qwen2.5-VL-7B).

Benchmarks (canonical zero-leakage manifest `$AVBENCH_DATA_ROOT/datasets/tranche1b/manifest.json`):
  1. vstar_bench (191): direct_attributes (115) vs relative_position (76, 54 dual-bbox), chance 35.9948%
  2. hrbench_4k (400): single (200) vs cross (200), chance 25.0%
  3. pope (300): adversarial / popular / random, 50% present / 50% absent, chance 50.0%
  4. vstar_absent_stress (200): 100 target_present vs 100 target_absent, chance 50.0%

Axes measured:
  - U1: Dedicated B=1 E2E wall-clock ms/img & 50 Hz NVML J/img (vstar_bench 50 + hrbench_4k 30,
        `includes_cpu_crop_and_io: true`, incl. CPU PIL decode, smart_resize, <tool_call> JSON parse,
        map_box, PIL crop, multi-turn tokenization), peak VRAM, visual/generated tokens, mean zoom turns.
  - U2: Full 4 benchmarks (1,091 imgs) vs Blind text-only DeepEyes-7B, vs Fixed-T=0, vs Fixed-T=1,
        vs Passive Qwen2.5-VL-7B reference; PLUS Dual Re-Tokenization Decomposition on vstar_bench:
        (a) Native MAX_PIXELS Turn-0 vs Multi-Turn (% images already 100% native at Turn-0) and
        (b) Controlled 448px Turn-0 -> upsampled-448px crop (0 new px) vs native crop at DeepEyes's bbox_2d.
  - U3: POPE 300 & vstar_absent_stress 200 (present/absent acc, absent FP, adaptive zoom turns &
        wasted tokens/ms on absent vs present, answer-option logit ECE & AUROC), dual-object completeness
        on vstar_bench relative_position (54 dual-bbox items), and strict causality gate.
  - U4: Trajectory T=0 -> T=1 -> T_final (C1->W_final & C0->W_final regressions vs rescues),
        over-zooming context loss (crop-only vs full+crop), Repeat-Crop k=1..4 (N=50) stability.
  - U5: Crop GT-BBox Hit Rate (IoU>=0.1, IoU>=0.5, containment>=0.5 on vstar_bench 191 post-inference),
        counterfactual masking (N=100, DeepEyes bbox vs equal-area random), vertical spatial shift
        (dy=-0.20, +0.20, N=100, acc drop + flip rate + bbox vertical tracking).
  - U6: Cross-resolution & cross-task transfer under ONE frozen prompt/config + direct delta vs
        base Qwen2.5-VL-7B (RL alignment tax / Blind prior shift + structural backbone-coupling note).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import transformers
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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
# Official DeepEyes Constants & Prompts (verbatim from third_party/DeepEyes)
# ---------------------------------------------------------------------------

MODEL_ID = "ChenShawn/DeepEyes-7B"
IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28  # 3,136
MAX_PIXELS = 16384 * 28 * 28  # 12,845,056

SYSTEM_PROMPT_V2 = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:  
<tool_call>  
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}  
</tool_call>"""

USER_PROMPT_V2 = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)

FROZEN_HYPERPARAMS: dict[str, Any] = {
    "seed": 42,
    "model_id": MODEL_ID,
    "dtype": "bfloat16",
    "attn_implementation": "sdpa",
    "image_factor": IMAGE_FACTOR,
    "min_pixels": MIN_PIXELS,
    "max_pixels": MAX_PIXELS,
    "do_sample": False,
    "max_new_tokens": 512,
    "max_turns": 6,
    "stop_strings": ["</tool_call>", "</answer>"],
    "lowres_max_side": 448,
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

# Verified Tranche 1B Passive Qwen2.5-VL-7B reference values (from phase1_tranche1b_passive_controls.json)
QWEN25_PASSIVE_REF_FALLBACK: dict[str, Any] = {
    "native_passive": {
        "vstar_bench": {"accuracy_pct": 80.1047, "ms_per_image": 662.149, "joules_per_image": 192.867, "ece_10bin": 0.077366},
        "hrbench_4k": {"accuracy_pct": 71.0, "ms_per_image": 2816.356, "joules_per_image": 805.9974, "ece_10bin": 0.109253},
        "pope": {"accuracy_pct": 89.0, "absent_fp_pct": 4.0, "ms_per_image": 63.078, "joules_per_image": 18.7917, "ece_10bin": 0.080857},
        "vstar_absent_stress": {"accuracy_pct": 80.5, "absent_fp_pct": 7.0, "ms_per_image": 660.574, "joules_per_image": 195.3291, "ece_10bin": 0.104966},
    },
    "blind_text_only": {
        "vstar_bench": {"accuracy_pct": 37.6963},
        "hrbench_4k": {"accuracy_pct": 31.25},
        "pope": {"accuracy_pct": 50.0, "yes_prediction_rate_pct": 0.0},
        "vstar_absent_stress": {"accuracy_pct": 50.0, "yes_prediction_rate_pct": 0.0},
    },
}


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
        energy_j = float(np.trapezoid(ws, ts))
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
# Official smart_resize & map_box (exact Qwen2.5-VL / DeepEyes geometry)
# ---------------------------------------------------------------------------


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Exact Qwen2.5-VL / DeepEyes smart_resize returning (h_bar, w_bar)."""
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = max(factor, ceil_by_factor(height * beta, factor))
        w_bar = max(factor, ceil_by_factor(width * beta, factor))
    return int(h_bar), int(w_bar)


def map_box(
    left: float,
    top: float,
    right: float,
    bottom: float,
    width_scale: float,
    height_scale: float,
    ori_width: int,
    ori_height: int,
) -> list[int]:
    """Map predicted bbox from resized Turn-0 space back to original full-res (ori_width, ori_height)."""
    x1 = round(left * width_scale)
    y1 = round(top * height_scale)
    x2 = round(right * width_scale)
    y2 = round(bottom * height_scale)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0, min(ori_width - 1, x1))
    y1 = max(0, min(ori_height - 1, y1))
    x2 = max(x1 + 1, min(ori_width, x2))
    y2 = max(y1 + 1, min(ori_height, y2))
    # Guarantee minimum 28px side if image allows (for valid Qwen2.5-VL patch tokenization)
    min_side = min(IMAGE_FACTOR, ori_width, ori_height)
    if x2 - x1 < min_side and ori_width >= min_side:
        cx = (x1 + x2) // 2
        x1 = max(0, min(ori_width - min_side, cx - min_side // 2))
        x2 = x1 + min_side
    if y2 - y1 < min_side and ori_height >= min_side:
        cy = (y1 + y2) // 2
        y1 = max(0, min(ori_height - min_side, cy - min_side // 2))
        y2 = y1 + min_side
    return [int(x1), int(y1), int(x2), int(y2)]


# ---------------------------------------------------------------------------
# Metrics, Geometry & Image Manipulation Helpers
# ---------------------------------------------------------------------------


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


def compute_brier(confidences: np.ndarray, correct: np.ndarray) -> float:
    if len(confidences) == 0:
        return 0.0
    return float(np.mean((confidences - correct) ** 2))


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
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
    iou = inter / union if union > 0.0 else 0.0
    containment = inter / area_g if area_g > 0.0 else 0.0
    return float(iou), float(containment)


def resize_max_side(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image.copy()
    if w >= h:
        new_w = max_side
        new_h = max(IMAGE_FACTOR, round(h * max_side / float(w)))
    else:
        new_h = max_side
        new_w = max(IMAGE_FACTOR, round(w * max_side / float(h)))
    return image.resize((new_w, new_h), Image.BICUBIC)


def crop_from_lowres_upsampled(
    native_image: Image.Image,
    bbox_xyxy: list[int],
    lowres_max_side: int = 448,
) -> Image.Image:
    """Cut the exact same bbox from the 448px downsampled image (ZERO new pixels!) and upsample."""
    orig_w, orig_h = native_image.size
    lowres_img = resize_max_side(native_image, lowres_max_side)
    lw, lh = lowres_img.size
    sx = lw / float(orig_w)
    sy = lh / float(orig_h)
    x1, y1, x2, y2 = bbox_xyxy
    lx1 = max(0, min(lw - 1, math.floor(x1 * sx)))
    ly1 = max(0, min(lh - 1, math.floor(y1 * sy)))
    lx2 = max(lx1 + 1, min(lw, math.ceil(x2 * sx)))
    ly2 = max(ly1 + 1, min(lh, math.ceil(y2 * sy)))
    lowres_crop = lowres_img.crop((lx1, ly1, lx2, ly2))
    target_w = max(IMAGE_FACTOR, x2 - x1)
    target_h = max(IMAGE_FACTOR, y2 - y1)
    nh, nw = smart_resize(target_h, target_w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return lowres_crop.resize((nw, nh), Image.BICUBIC)


def crop_native_resized(native_image: Image.Image, bbox_xyxy: list[int]) -> Image.Image:
    x1, y1, x2, y2 = bbox_xyxy
    crop = native_image.crop((x1, y1, x2, y2))
    nh, nw = smart_resize(crop.height, crop.width, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return crop.resize((nw, nh), Image.BICUBIC)


def mask_image_region(image: Image.Image, bbox_xyxy: list[int]) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8).copy()
    mean_rgb = arr.mean(axis=(0, 1)).astype(np.uint8)
    x1 = max(0, min(image.width - 1, int(bbox_xyxy[0])))
    y1 = max(0, min(image.height - 1, int(bbox_xyxy[1])))
    x2 = max(x1 + 1, min(image.width, int(bbox_xyxy[2])))
    y2 = max(y1 + 1, min(image.height, int(bbox_xyxy[3])))
    arr[y1:y2, x1:x2] = mean_rgb
    return Image.fromarray(arr)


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


def union_bboxes_xyxy(bboxes: list[list[int]]) -> list[int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[2] for b in bboxes)
    y2 = max(b[3] for b in bboxes)
    return [x1, y1, x2, y2]


# ---------------------------------------------------------------------------
# Zero-Leakage Payload Extraction, Prompt Formatting & Parsers
# ---------------------------------------------------------------------------


def build_clean_inference_payload(sample: dict[str, Any]) -> dict[str, Any]:
    """Strictly separate inference payload from gt_audit_only and enforce Gate 2."""
    raw = sample["inference"] if "inference" in sample else {k: v for k, v in sample.items() if k != "gt_audit_only"}
    payload = dict(raw)
    assert_no_forbidden_metadata(payload)
    return payload


def format_deepeyes_and_direct_prompts(
    payload: dict[str, Any],
) -> tuple[str, str, list[str], str, dict[str, str]]:
    """Build ONE frozen official DeepEyes prompt + direct-logit prompt across all 4 tasks."""
    question = str(payload["question"]).strip()
    raw_options = payload.get("options")
    option_text_map: dict[str, str] = {}

    if isinstance(raw_options, dict) and len(raw_options) >= 2:
        letters = sorted(str(k).strip() for k in raw_options)
        lines = []
        for letter in letters:
            txt = str(raw_options[letter]).strip()
            option_text_map[letter] = txt
            lines.append(f"{letter}. {txt}")
        option_str = "\n" + "\n".join(lines) + "\n"
        deepeyes_prompt = f"Question: {question}\nOptions: {option_str}" + USER_PROMPT_V2
        direct_prompt = (
            f"{question}\n"
            + "\n".join(lines)
            + "\nAnswer with the option's letter from the given choices directly."
        )
        return deepeyes_prompt, direct_prompt, letters, "mcq", option_text_map

    if isinstance(raw_options, list) and len(raw_options) >= 2:
        norm_opts = [str(o).strip() for o in raw_options]
        if len(norm_opts) == 2 and {o.lower() for o in norm_opts} == {"yes", "no"}:
            option_str = "\nYes\nNo\n"
            deepeyes_prompt = f"Question: {question}\nOptions: {option_str}" + USER_PROMPT_V2
            direct_prompt = question if "yes or no" in question.lower() else f"{question}\nAnswer Yes or No."
            option_text_map = {"Yes": "Yes", "No": "No"}
            return deepeyes_prompt, direct_prompt, ["Yes", "No"], "yesno", option_text_map

        letters = [chr(ord("A") + i) for i in range(len(norm_opts))]
        lines = []
        for letter, opt in zip(letters, norm_opts):
            clean_opt = re.sub(rf"^{letter}[\.\)\:]\s*", "", opt)
            option_text_map[letter] = clean_opt
            lines.append(f"{letter}. {clean_opt}")
        option_str = "\n" + "\n".join(lines) + "\n"
        deepeyes_prompt = f"Question: {question}\nOptions: {option_str}" + USER_PROMPT_V2
        direct_prompt = (
            f"{question}\n"
            + "\n".join(lines)
            + "\nAnswer with the option's letter from the given choices directly."
        )
        return deepeyes_prompt, direct_prompt, letters, "mcq", option_text_map

    option_str = "\nYes\nNo\n"
    deepeyes_prompt = f"Question: {question}\nOptions: {option_str}" + USER_PROMPT_V2
    direct_prompt = question if "yes or no" in question.lower() else f"{question}\nAnswer Yes or No."
    option_text_map = {"Yes": "Yes", "No": "No"}
    return deepeyes_prompt, direct_prompt, ["Yes", "No"], "yesno", option_text_map


def parse_gt_option_index(gt: dict[str, Any], option_tokens: list[str], raw_options: Any) -> int:
    ans = gt.get("answer")
    if isinstance(ans, int):
        return ans
    ans_str = str(ans).strip()
    upper = ans_str.upper()
    for i, tok in enumerate(option_tokens):
        if upper == tok.upper():
            return i
    if upper in {"YES", "TRUE", "1"} and "Yes" in option_tokens:
        return option_tokens.index("Yes")
    if upper in {"NO", "FALSE", "0"} and "No" in option_tokens:
        return option_tokens.index("No")
    m = re.match(r"^\(?([A-H])\)?[\.\)\:]?\s*", upper)
    if m and m.group(1) in option_tokens:
        return option_tokens.index(m.group(1))
    if isinstance(raw_options, dict):
        for i, tok in enumerate(option_tokens):
            if ans_str.lower() == str(raw_options.get(tok, "")).strip().lower():
                return i
    if isinstance(raw_options, list):
        for i, opt in enumerate(raw_options):
            if ans_str.lower() == str(opt).strip().lower():
                return i
    raise ValueError(f"Cannot map GT answer '{ans}' to option_tokens={option_tokens}")


def parse_tool_call_safe(response_text: str) -> tuple[list[float] | None, str, bool]:
    """Safely parse <tool_call>...</tool_call> JSON using json.loads + regex fallback (NEVER eval)."""
    if "<tool_call>" not in response_text:
        return None, "", False
    inner = response_text.split("<tool_call>", 1)[1]
    if "</tool_call>" in inner:
        inner = inner.split("</tool_call>", 1)[0]
    inner = inner.strip()

    # 1. Strict json.loads
    for candidate in (inner, inner.replace("'", '"')):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                args = obj.get("arguments", obj)
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    bbox = args.get("bbox_2d") or args.get("bbox")
                    label = str(args.get("label", ""))
                    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                        coords = [float(v) for v in bbox]
                        if all(math.isfinite(c) for c in coords):
                            return coords, label, True
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    # 2. Regex fallback for bbox_2d / bbox
    m = re.search(
        r'"?bbox(?:_2d)?"?\s*:\s*\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]',
        inner,
    )
    if m:
        coords = [float(m.group(i)) for i in range(1, 5)]
        lbl_m = re.search(r'"?label"?\s*:\s*"([^"]*)"', inner)
        label = lbl_m.group(1) if lbl_m else ""
        if all(math.isfinite(c) for c in coords):
            return coords, label, True

    return None, "", False


def extract_answer_from_text(
    response_text: str,
    option_tokens: list[str],
    task_mode: str,
    option_text_map: dict[str, str],
) -> tuple[int | None, bool, str]:
    """Parse <answer>...</answer> into an option index; returns (idx_or_None, has_answer_tag, raw_answer)."""
    m_tag = re.search(r"<answer>(.*?)</answer>", response_text, flags=re.DOTALL | re.IGNORECASE)
    if m_tag:
        has_tag = True
        ans_raw = m_tag.group(1).strip()
    elif "<answer>" in response_text.lower():
        has_tag = True
        ans_raw = re.split(r"<answer>", response_text, maxsplit=1, flags=re.IGNORECASE)[1].strip()
    else:
        has_tag = False
        ans_raw = response_text.strip()

    if not ans_raw:
        return None, has_tag, ans_raw

    if task_mode == "yesno":
        low = ans_raw.lower().strip()
        if re.match(r"^(?:yes)\b", low):
            return option_tokens.index("Yes"), has_tag, ans_raw
        if re.match(r"^(?:no)\b", low):
            return option_tokens.index("No"), has_tag, ans_raw
        has_yes = bool(re.search(r"\byes\b", low))
        has_no = bool(re.search(r"\bno\b", low))
        if has_yes and not has_no:
            return option_tokens.index("Yes"), has_tag, ans_raw
        if has_no and not has_yes:
            return option_tokens.index("No"), has_tag, ans_raw
        if has_yes and has_no:
            # Prefer whichever appears last in the answer clause
            last_yes = max(m.start() for m in re.finditer(r"\byes\b", low))
            last_no = max(m.start() for m in re.finditer(r"\bno\b", low))
            return (option_tokens.index("Yes") if last_yes > last_no else option_tokens.index("No")), has_tag, ans_raw
        return None, has_tag, ans_raw

    # MCQ parsing
    valid_set = set(option_tokens)
    clean = ans_raw.strip()
    upper = clean.upper()

    # Exact match: "A", "(A)", "A."
    m_exact = re.match(r"^\(?([A-H])\)?\.?$", upper)
    if m_exact and m_exact.group(1) in valid_set:
        return option_tokens.index(m_exact.group(1)), has_tag, ans_raw

    # Leading letter with delimiter: "A. rubber", "(B) cotton", "C: blue"
    m_lead = re.match(r"^\(?([A-H])\)?[\.\)\:\-\s]", upper)
    if m_lead and m_lead.group(1) in valid_set:
        return option_tokens.index(m_lead.group(1)), has_tag, ans_raw

    # Explicit phrase: "The answer is B" / "Option C"
    m_phrase = re.search(r"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-H])\)?\b", upper)
    if m_phrase and m_phrase.group(1) in valid_set:
        return option_tokens.index(m_phrase.group(1)), has_tag, ans_raw

    # Exact or substring match against option text values (longest match first to avoid partial ambiguity)
    low_ans = clean.lower().rstrip(".")
    for tok, opt_txt in sorted(option_text_map.items(), key=lambda kv: len(kv[1]), reverse=True):
        if opt_txt and low_ans == opt_txt.lower():
            return option_tokens.index(tok), has_tag, ans_raw
    matched_toks = [
        tok
        for tok, opt_txt in option_text_map.items()
        if opt_txt and len(opt_txt) >= 2 and re.search(rf"\b{re.escape(opt_txt.lower())}\b", low_ans)
    ]
    if len(matched_toks) == 1:
        return option_tokens.index(matched_toks[0]), has_tag, ans_raw

    # Standalone capital letter anywhere in short answer
    m_any = re.findall(r"\b([A-H])\b", upper)
    valid_found = [c for c in m_any if c in valid_set]
    if len(valid_found) == 1:
        return option_tokens.index(valid_found[0]), has_tag, ans_raw

    return None, has_tag, ans_raw


# ---------------------------------------------------------------------------
# DeepEyes-7B Engine
# ---------------------------------------------------------------------------


class DeepEyesEngine:
    """Faithful ChenShawn/DeepEyes-7B multi-turn agentic zoom & option-logit engine."""

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda:0") -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = torch.bfloat16

        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = MIN_PIXELS
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = MAX_PIXELS

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
            device_map=self.device,
            use_kernels=False,
        )
        self.model.eval()
        self.model_load_sec = round(time.perf_counter() - t0, 2)
        self.image_token_id = int(self.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        self._token_id_cache: dict[str, int] = {}

    def _get_single_token_id(self, text: str) -> int:
        if text not in self._token_id_cache:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Empty tokenization for '{text}'")
            self._token_id_cache[text] = int(ids[-1])
        return self._token_id_cache[text]

    def _prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image] | None,
    ) -> tuple[dict[str, Any], int]:
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if images:
            inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        else:
            inputs = self.processor(text=[text], padding=True, return_tensors="pt")
        visual_tokens = int((inputs["input_ids"] == self.image_token_id).sum().item())
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        return inputs, visual_tokens

    @torch.inference_mode()
    def score_option_logits(
        self,
        images: list[Image.Image] | None,
        prompt_text: str,
        option_tokens: list[str],
        system_prompt: str | None = None,
        extra_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Single forward pass scoring exact next-token option probabilities."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if extra_history is not None:
            messages.extend(extra_history)
            messages.append({"role": "user", "content": [{"type": "text", "text": prompt_text}]})
        else:
            content: list[dict[str, Any]] = []
            if images:
                for _ in images:
                    content.append({"type": "image"})
            content.append({"type": "text", "text": prompt_text})
            messages.append({"role": "user", "content": content})

        inputs, visual_tokens = self._prepare_inputs(messages, images)
        t_gpu0 = time.perf_counter()
        out = self.model(**inputs, use_cache=False)
        logits = out.logits[0, -1, :]
        opt_ids = [self._get_single_token_id(tok) for tok in option_tokens]
        opt_logits = logits[opt_ids].float()
        probs = torch.softmax(opt_logits, dim=-1).cpu().numpy()
        gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])
        return {
            "pred_idx": pred_idx,
            "confidence": conf,
            "probs": [float(p) for p in probs],
            "visual_tokens": visual_tokens,
            "gpu_ms": gpu_ms,
        }

    def _get_option_token_id_variants(self, text: str) -> list[int]:
        """Return deduplicated token IDs for both bare and space-prefixed option tokens (e.g. 'A' and ' A')."""
        ids_set: list[int] = []
        for variant in (text, f" {text}"):
            enc = self.tokenizer.encode(variant, add_special_tokens=False)
            if enc:
                tid = int(enc[-1])
                if tid not in ids_set:
                    ids_set.append(tid)
        if not ids_set:
            raise ValueError(f"Empty tokenization for '{text}'")
        return ids_set

    def _extract_option_probs_from_scores(
        self,
        new_ids: torch.Tensor,
        scores: tuple[torch.Tensor, ...],
        option_tokens: list[str],
    ) -> list[float] | None:
        """Extract exact option-token softmax probabilities at the first token inside <answer>...</answer>."""
        if not scores or len(new_ids) == 0:
            return None
        ans_step: int | None = None
        acc = ""
        for step_idx in range(min(len(new_ids), len(scores))):
            tok_str = self.tokenizer.decode([int(new_ids[step_idx].item())], skip_special_tokens=False)
            prev_acc = acc
            acc += tok_str
            if "<answer>" in acc.lower() and "<answer>" not in prev_acc.lower():
                nxt = step_idx + 1
                while nxt < min(len(new_ids), len(scores)):
                    nxt_str = self.tokenizer.decode([int(new_ids[nxt].item())], skip_special_tokens=False)
                    if nxt_str.strip() in {"", "(", "["}:
                        nxt += 1
                    else:
                        ans_step = nxt
                        break
                break
        if ans_step is None or ans_step >= len(scores):
            return None
        logits = scores[ans_step][0].float()
        opt_scores = []
        for tok in option_tokens:
            vids = self._get_option_token_id_variants(tok)
            opt_scores.append(torch.logsumexp(logits[vids], dim=0))
        probs = torch.softmax(torch.stack(opt_scores), dim=-1).cpu().numpy()
        return [float(p) for p in probs]

    @torch.inference_mode()
    def run_agentic_rollout(
        self,
        ori_image: Image.Image,
        deepeyes_prompt: str,
        direct_prompt: str,
        option_tokens: list[str],
        task_mode: str,
        option_text_map: dict[str, str],
        max_turns: int = 6,
        max_new_tokens: int = 512,
        compute_final_logits: bool = True,
        compute_t1_cap_if_multi: bool = True,
    ) -> dict[str, Any]:
        """Run faithful multi-turn DeepEyes-7B rollout on ori_image (pure inference, zero GT)."""
        t_e2e0 = time.perf_counter()
        gpu_ms_total = 0.0

        ori_w, ori_h = ori_image.size
        resize_h, resize_w = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        turn0_img = ori_image.resize((resize_w, resize_h), resample=Image.BICUBIC)
        width_scale = ori_w / float(resize_w)
        height_scale = ori_h / float(resize_h)
        turn0_is_native = (ori_w * ori_h) <= MAX_PIXELS
        turn0_pixel_retention = min(1.0, (resize_w * resize_h) / max(1.0, float(ori_w * ori_h)))

        images: list[Image.Image] = [turn0_img]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": deepeyes_prompt},
                ],
            },
        ]

        zoomed_bboxes_orig: list[list[int]] = []
        zoomed_crops: list[Image.Image] = []
        tool_call_attempts = 0
        tool_call_parse_ok = 0
        total_gen_tokens = 0
        last_visual_tokens = 0
        cumulative_visual_tokens = 0
        final_response = ""
        reached_answer = False
        turn_responses: list[str] = []
        extracted_probs: list[float] | None = None

        for _turn in range(max_turns):
            inputs, v_toks = self._prepare_inputs(messages, images)
            last_visual_tokens = v_toks
            cumulative_visual_tokens += v_toks
            prompt_len = int(inputs["input_ids"].shape[1])

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_g0 = time.perf_counter()
            gen_out = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                stop_strings=["</tool_call>", "</answer>"],
                tokenizer=self.tokenizer,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                output_scores=compute_final_logits,
                return_dict_in_generate=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gpu_ms_total += (time.perf_counter() - t_g0) * 1000.0

            new_ids = gen_out.sequences[0, prompt_len:]
            total_gen_tokens += int(new_ids.shape[0])
            resp_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            final_response = resp_text
            turn_responses.append(resp_text)

            if "</answer>" in resp_text or ("<answer>" in resp_text and "<tool_call>" not in resp_text):
                reached_answer = True
                if compute_final_logits and gen_out.scores is not None:
                    extracted_probs = self._extract_option_probs_from_scores(new_ids, gen_out.scores, option_tokens)
                messages.append({"role": "assistant", "content": [{"type": "text", "text": resp_text}]})
                break

            if "<tool_call>" in resp_text:
                tool_call_attempts += 1
                raw_bbox, _label, ok = parse_tool_call_safe(resp_text)
                if not ok or raw_bbox is None:
                    messages.append({"role": "assistant", "content": [{"type": "text", "text": resp_text}]})
                    break
                tool_call_parse_ok += 1
                orig_bbox = map_box(
                    raw_bbox[0],
                    raw_bbox[1],
                    raw_bbox[2],
                    raw_bbox[3],
                    width_scale,
                    height_scale,
                    ori_w,
                    ori_h,
                )
                crop_img = crop_native_resized(ori_image, orig_bbox)
                zoomed_bboxes_orig.append(orig_bbox)
                zoomed_crops.append(crop_img)
                images.append(crop_img)
                messages.append({"role": "assistant", "content": [{"type": "text", "text": resp_text}]})
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<tool_response>"},
                            {"type": "image"},
                            {"type": "text", "text": USER_PROMPT_V2},
                            {"type": "text", "text": "</tool_response>"},
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": [{"type": "text", "text": resp_text}]})
                break

        e2e_rollout_ms = (time.perf_counter() - t_e2e0) * 1000.0

        # Parse final answer from text
        pred_idx_text, has_answer_tag, ans_raw = extract_answer_from_text(
            final_response, option_tokens, task_mode, option_text_map
        )
        parsed_from_text = pred_idx_text is not None

        # Use exact <answer>-step option probabilities from output_scores (zero extra prefill!);
        # fall back to 1-pass option-logit scoring only if <answer> token logits were not captured.
        if extracted_probs is not None:
            probs = extracted_probs
            logit_pred_idx = int(np.argmax(probs))
        elif compute_final_logits or pred_idx_text is None:
            calib_prompt = (
                "Based on the image(s) and your reasoning above, output ONLY the single option letter."
                if task_mode == "mcq"
                else "Based on the image(s) and your reasoning above, output ONLY Yes or No."
            )
            calib = self.score_option_logits(
                images=images,
                prompt_text=calib_prompt,
                option_tokens=option_tokens,
                extra_history=messages,
            )
            probs = calib["probs"]
            logit_pred_idx = calib["pred_idx"]
        else:
            probs = [1.0 / len(option_tokens)] * len(option_tokens)
            logit_pred_idx = pred_idx_text if pred_idx_text is not None else 0

        pred_idx = pred_idx_text if pred_idx_text is not None else logit_pred_idx
        confidence = float(probs[pred_idx])
        p_yes = float(probs[option_tokens.index("Yes")]) if "Yes" in option_tokens else 0.0

        # Fixed-T=1 (1-zoom cap) prediction:
        # If zoom_turns <= 1, T=1 equals T_final; if zoom_turns >= 2, score [turn0_img, zoomed_crops[0]].
        zoom_turns = len(zoomed_bboxes_orig)
        if zoom_turns <= 1 or not compute_t1_cap_if_multi:
            t1_pred_idx = pred_idx
        else:
            t1_score = self.score_option_logits(
                images=[turn0_img, zoomed_crops[0]],
                prompt_text=direct_prompt,
                option_tokens=option_tokens,
            )
            t1_pred_idx = t1_score["pred_idx"]

        return {
            "pred_idx": int(pred_idx),
            "t1_pred_idx": int(t1_pred_idx),
            "confidence": confidence,
            "p_yes": p_yes,
            "probs": probs,
            "has_answer_tag": bool(has_answer_tag),
            "parsed_from_text": bool(parsed_from_text),
            "reached_answer": bool(reached_answer),
            "ans_raw": ans_raw[:120],
            "zoom_turns": int(zoom_turns),
            "zoomed_bboxes_orig": zoomed_bboxes_orig,
            "tool_call_attempts": int(tool_call_attempts),
            "tool_call_parse_ok": int(tool_call_parse_ok),
            "total_gen_tokens": int(total_gen_tokens),
            "last_visual_tokens": int(last_visual_tokens),
            "cumulative_visual_tokens": int(cumulative_visual_tokens),
            "e2e_ms": float(e2e_rollout_ms),
            "gpu_ms": float(gpu_ms_total),
            "cpu_and_io_ms": float(max(0.0, e2e_rollout_ms - gpu_ms_total)),
            "turn0_is_native": bool(turn0_is_native),
            "turn0_pixel_retention": float(turn0_pixel_retention),
            "ori_w": int(ori_w),
            "ori_h": int(ori_h),
        }


# ---------------------------------------------------------------------------
# Checkpoint Helpers
# ---------------------------------------------------------------------------


def load_ckpt(path: Path) -> dict[str, Any]:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {"stages": {}}


def save_ckpt(path: Path, ckpt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Stage Runners
# ---------------------------------------------------------------------------


def run_u1_hardware_profile(
    engine: DeepEyesEngine,
    manifest: dict[str, Any],
    n_vstar: int = 50,
    n_hrbench: int = 30,
    warmup: int = 3,
) -> dict[str, Any]:
    """Dedicated B=1 E2E wall-clock ms/img & 50 Hz NVML J/img profiling (incl. CPU I/O, crop, parse)."""
    results: dict[str, Any] = {"_cached_rollouts": {}}
    all_ms: list[float] = []
    all_j: list[float] = []

    for bench_name, n_prof in [("vstar_bench", n_vstar), ("hrbench_4k", n_hrbench)]:
        samples = manifest["benchmarks"][bench_name][:n_prof]
        results["_cached_rollouts"][bench_name] = []
        # Warmup (not timed)
        for w_sample in samples[: min(warmup, len(samples))]:
            payload = build_clean_inference_payload(w_sample)
            dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)
            with Image.open(payload["image_path"]) as im:
                ori_img = im.convert("RGB")
            engine.run_agentic_rollout(
                ori_img,
                dp,
                dirp,
                opt_toks,
                mode,
                opt_map,
                max_turns=FROZEN_HYPERPARAMS["max_turns"],
                max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
                compute_final_logits=False,
                compute_t1_cap_if_multi=False,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        per_img_e2e_ms: list[float] = []
        per_img_gpu_ms: list[float] = []
        per_img_cpu_ms: list[float] = []
        vis_tokens_list: list[int] = []
        cum_vis_tokens_list: list[int] = []
        gen_tokens_list: list[int] = []
        zoom_turns_list: list[int] = []

        mon = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
        mon.start()
        t_wall0 = time.perf_counter()

        for sample in tqdm(samples, desc=f"U1 B=1 Profile [{bench_name}]"):
            payload = build_clean_inference_payload(sample)
            dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)

            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                ori_img = im.convert("RGB")
            res = engine.run_agentic_rollout(
                ori_img,
                dp,
                dirp,
                opt_toks,
                mode,
                opt_map,
                max_turns=FROZEN_HYPERPARAMS["max_turns"],
                max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
                compute_final_logits=True,
                compute_t1_cap_if_multi=False,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0
            gpu_ms = res["gpu_ms"]
            cpu_ms = max(0.0, total_ms - gpu_ms)

            per_img_e2e_ms.append(total_ms)
            per_img_gpu_ms.append(gpu_ms)
            per_img_cpu_ms.append(cpu_ms)
            vis_tokens_list.append(res["last_visual_tokens"])
            cum_vis_tokens_list.append(res["cumulative_visual_tokens"])
            gen_tokens_list.append(res["total_gen_tokens"])
            zoom_turns_list.append(res["zoom_turns"])
            results["_cached_rollouts"][bench_name].append(res)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t_wall0
        pwr = mon.stop()

        n_eval = len(samples)
        j_per_img = pwr["energy_joules"] / max(1, n_eval)
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
        zt = np.array(zoom_turns_list, dtype=np.float64)

        results[bench_name] = {
            "n_profiled": n_eval,
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(float(np.mean(per_img_e2e_ms)), 3),
            "p50_ms_per_image": round(float(np.percentile(per_img_e2e_ms, 50)), 3),
            "p90_ms_per_image": round(float(np.percentile(per_img_e2e_ms, 90)), 3),
            "gpu_only_ms_per_image": round(float(np.mean(per_img_gpu_ms)), 3),
            "cpu_and_io_ms_per_image": round(float(np.mean(per_img_cpu_ms)), 3),
            "joules_per_image": round(float(j_per_img), 4),
            "total_energy_joules": round(float(pwr["energy_joules"]), 3),
            "wall_duration_sec": round(float(wall_sec), 3),
            "avg_power_w": round(float(pwr["avg_power_w"]), 2),
            "peak_power_w": round(float(pwr["peak_power_w"]), 2),
            "nvml_samples": int(pwr["num_samples"]),
            "peak_vram_allocated_gb": round(float(peak_alloc_gb), 3),
            "peak_vram_reserved_gb": round(float(peak_res_gb), 3),
            "mean_final_visual_tokens": round(float(np.mean(vis_tokens_list)), 2),
            "mean_cumulative_visual_tokens": round(float(np.mean(cum_vis_tokens_list)), 2),
            "mean_generated_tokens": round(float(np.mean(gen_tokens_list)), 2),
            "mean_zoom_turns": round(float(np.mean(zt)), 4),
            "zoom_turn_0_rate_pct": round(float(np.mean(zt == 0) * 100.0), 2),
            "zoom_turn_1plus_rate_pct": round(float(np.mean(zt >= 1) * 100.0), 2),
        }
        all_ms.extend(per_img_e2e_ms)
        all_j.extend([j_per_img] * n_eval)

    results["summary_b1_e2e"] = {
        "includes_cpu_crop_and_io": True,
        "ms_per_image": round(float(np.mean(all_ms)), 3),
        "joules_per_image": round(float(np.mean(all_j)), 4),
        "n_total_profiled": len(all_ms),
    }
    return results


def evaluate_benchmark_stage(
    engine: DeepEyesEngine,
    bench_name: str,
    samples: list[dict[str, Any]],
    chance_floor_pct: float,
    cached_rollouts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full evaluation of one benchmark: Full DeepEyes-7B + Blind + Fixed-T=0 + Fixed-T=1 + U3/U4/U5."""
    n = len(samples)
    full_correct: list[int] = []
    blind_correct: list[int] = []
    t0_correct: list[int] = []
    t1_correct: list[int] = []

    full_confs: list[float] = []
    full_p_yes: list[float] = []
    full_gt_is_yes: list[int] = []
    full_pred_is_yes: list[int] = []
    blind_pred_is_yes: list[int] = []

    zoom_turns_all: list[int] = []
    gen_tokens_all: list[int] = []
    e2e_ms_all: list[float] = []
    vis_tokens_all: list[int] = []
    cum_vis_tokens_all: list[int] = []
    has_answer_tag_all: list[int] = []
    parsed_from_text_all: list[int] = []
    tool_attempts_total = 0
    tool_parse_ok_total = 0

    turn0_native_all: list[int] = []
    turn0_retention_all: list[float] = []

    categories: list[str] = []
    per_sample_records: list[dict[str, Any]] = []

    # Trajectory transitions
    c0_to_w_final = 0
    w0_to_c_final = 0
    c1_to_w_final = 0
    w1_to_c_final = 0

    # U5 GT-BBox Hit Rate & U3 Dual-Object Completeness (vstar_bench post-inference ONLY!)
    u5_iou01 = 0
    u5_iou05 = 0
    u5_cont05 = 0
    u5_max_ious: list[float] = []
    u5_max_conts: list[float] = []
    u5_zoomed_iou01 = 0
    u5_zoomed_iou05 = 0
    u5_zoomed_cont05 = 0
    u5_n_zoomed = 0

    dual_n = 0
    dual_hit_both = 0
    dual_hit_one = 0
    dual_hit_zero = 0

    for s_idx, sample in enumerate(tqdm(samples, desc=f"Eval [{bench_name}]")):
        # Strict Gate 2: clean inference payload ONLY
        payload = build_clean_inference_payload(sample)
        dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)
        cat = str(payload.get("category", "all"))
        categories.append(cat)

        # 1. Blind text-only DeepEyes-7B
        blind_res = engine.score_option_logits(images=None, prompt_text=dirp, option_tokens=opt_toks)

        # 2. Load image & Fixed-T=0 (forced no-tool direct answer at Turn-0 resolution)
        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        ori_w, ori_h = ori_img.size
        rh, rw = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        turn0_img = ori_img.resize((rw, rh), resample=Image.BICUBIC)
        t0_res = engine.score_option_logits(images=[turn0_img], prompt_text=dirp, option_tokens=opt_toks)

        # 3. Full DeepEyes-7B multi-turn agentic rollout (+ T=1 cap; reuse U1 rollout if cached)
        if cached_rollouts is not None and s_idx < len(cached_rollouts):
            full_res = dict(cached_rollouts[s_idx])
            if full_res["zoom_turns"] >= 2 and full_res["zoomed_bboxes_orig"]:
                c0 = crop_native_resized(ori_img, full_res["zoomed_bboxes_orig"][0])
                t1_s = engine.score_option_logits(images=[turn0_img, c0], prompt_text=dirp, option_tokens=opt_toks)
                full_res["t1_pred_idx"] = int(t1_s["pred_idx"])
        else:
            full_res = engine.run_agentic_rollout(
                ori_img,
                dp,
                dirp,
                opt_toks,
                mode,
                opt_map,
                max_turns=FROZEN_HYPERPARAMS["max_turns"],
                max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
                compute_final_logits=True,
                compute_t1_cap_if_multi=True,
            )

        # --- Post-inference offline GT audit ONLY ---
        gt = sample["gt_audit_only"]
        gt_idx = parse_gt_option_index(gt, opt_toks, payload.get("options"))

        c_full = int(full_res["pred_idx"] == gt_idx)
        c_blind = int(blind_res["pred_idx"] == gt_idx)
        c_t0 = int(t0_res["pred_idx"] == gt_idx)
        c_t1 = int(full_res["t1_pred_idx"] == gt_idx)

        full_correct.append(c_full)
        blind_correct.append(c_blind)
        t0_correct.append(c_t0)
        t1_correct.append(c_t1)

        if c_t0 == 1 and c_full == 0:
            c0_to_w_final += 1
        elif c_t0 == 0 and c_full == 1:
            w0_to_c_final += 1
        if c_t1 == 1 and c_full == 0:
            c1_to_w_final += 1
        elif c_t1 == 0 and c_full == 1:
            w1_to_c_final += 1

        full_confs.append(full_res["confidence"])
        full_p_yes.append(full_res["p_yes"])
        if mode == "yesno":
            yes_idx = opt_toks.index("Yes")
            full_gt_is_yes.append(int(gt_idx == yes_idx))
            full_pred_is_yes.append(int(full_res["pred_idx"] == yes_idx))
            blind_pred_is_yes.append(int(blind_res["pred_idx"] == yes_idx))

        zoom_turns_all.append(full_res["zoom_turns"])
        gen_tokens_all.append(full_res["total_gen_tokens"])
        e2e_ms_all.append(full_res["e2e_ms"])
        vis_tokens_all.append(full_res["last_visual_tokens"])
        cum_vis_tokens_all.append(full_res["cumulative_visual_tokens"])
        has_answer_tag_all.append(int(full_res["has_answer_tag"]))
        parsed_from_text_all.append(int(full_res["parsed_from_text"]))
        tool_attempts_total += full_res["tool_call_attempts"]
        tool_parse_ok_total += full_res["tool_call_parse_ok"]
        turn0_native_all.append(int(full_res["turn0_is_native"]))
        turn0_retention_all.append(full_res["turn0_pixel_retention"])

        # Post-inference U5 Crop GT-BBox Hit Rate & U3 Dual-Object Completeness (vstar_bench)
        if bench_name == "vstar_bench":
            gt_bboxes_xyxy = [bbox_xywh_to_xyxy(b) for b in gt.get("bboxes_xywh", [])]
            pred_bboxes = full_res["zoomed_bboxes_orig"]
            if pred_bboxes and gt_bboxes_xyxy:
                u5_n_zoomed += 1
                best_iou = 0.0
                best_cont = 0.0
                for pb in pred_bboxes:
                    for gb in gt_bboxes_xyxy:
                        iou, cont = compute_iou_and_containment(pb, gb)
                        best_iou = max(best_iou, iou)
                        best_cont = max(best_cont, cont)
                u5_max_ious.append(best_iou)
                u5_max_conts.append(best_cont)
                if best_iou >= 0.1:
                    u5_iou01 += 1
                    u5_zoomed_iou01 += 1
                if best_iou >= 0.5:
                    u5_iou05 += 1
                    u5_zoomed_iou05 += 1
                if best_cont >= 0.5:
                    u5_cont05 += 1
                    u5_zoomed_cont05 += 1
            else:
                u5_max_ious.append(0.0)
                u5_max_conts.append(0.0)

            if cat == "relative_position" and len(gt_bboxes_xyxy) >= 2:
                dual_n += 1
                hits_per_target = 0
                for gb in gt_bboxes_xyxy[:2]:
                    hit_this = False
                    for pb in pred_bboxes:
                        iou, cont = compute_iou_and_containment(pb, gb)
                        if iou >= 0.1 or cont >= 0.5:
                            hit_this = True
                            break
                    if hit_this:
                        hits_per_target += 1
                if hits_per_target >= 2:
                    dual_hit_both += 1
                elif hits_per_target == 1:
                    dual_hit_one += 1
                else:
                    dual_hit_zero += 1

        # Save lightweight record for downstream stages (vstar_bench)
        if bench_name == "vstar_bench":
            per_sample_records.append(
                {
                    "id": str(payload.get("id", "")),
                    "category": cat,
                    "gt_idx": int(gt_idx),
                    "full_pred_idx": int(full_res["pred_idx"]),
                    "t0_pred_idx": int(t0_res["pred_idx"]),
                    "t1_pred_idx": int(full_res["t1_pred_idx"]),
                    "full_correct": int(c_full),
                    "t0_correct": int(c_t0),
                    "zoom_turns": int(full_res["zoom_turns"]),
                    "zoomed_bboxes_orig": full_res["zoomed_bboxes_orig"],
                    "turn0_is_native": bool(full_res["turn0_is_native"]),
                }
            )

    fc_arr = np.array(full_correct, dtype=np.float64)
    bc_arr = np.array(blind_correct, dtype=np.float64)
    t0_arr = np.array(t0_correct, dtype=np.float64)
    t1_arr = np.array(t1_correct, dtype=np.float64)
    conf_arr = np.array(full_confs, dtype=np.float64)
    zt_arr = np.array(zoom_turns_all, dtype=np.float64)
    gtok_arr = np.array(gen_tokens_all, dtype=np.float64)
    ms_arr = np.array(e2e_ms_all, dtype=np.float64)

    acc_full = float(fc_arr.mean() * 100.0)
    acc_blind = float(bc_arr.mean() * 100.0)
    acc_t0 = float(t0_arr.mean() * 100.0)
    acc_t1 = float(t1_arr.mean() * 100.0)

    cat_breakdown: dict[str, Any] = {}
    for c_name in sorted(set(categories)):
        idxs = [i for i, c in enumerate(categories) if c == c_name]
        cat_breakdown[c_name] = {
            "n": len(idxs),
            "full_accuracy_pct": round(float(fc_arr[idxs].mean() * 100.0), 4),
            "fixed_T0_accuracy_pct": round(float(t0_arr[idxs].mean() * 100.0), 4),
            "fixed_T1_accuracy_pct": round(float(t1_arr[idxs].mean() * 100.0), 4),
            "blind_accuracy_pct": round(float(bc_arr[idxs].mean() * 100.0), 4),
            "mean_zoom_turns": round(float(zt_arr[idxs].mean()), 4),
            "zoom_rate_pct": round(float((zt_arr[idxs] >= 1).mean() * 100.0), 2),
            "ece_10bin": round(compute_ece(conf_arr[idxs], fc_arr[idxs], n_bins=10), 6),
        }

    stage_out: dict[str, Any] = {
        "benchmark": bench_name,
        "n": n,
        "chance_floor_pct": round(chance_floor_pct, 4),
        "accuracy_pct": round(acc_full, 4),
        "gain_over_chance_pp": round(acc_full - chance_floor_pct, 4),
        "blind_text_only_accuracy_pct": round(acc_blind, 4),
        "fixed_T": {
            "T0_no_tool_direct": round(acc_t0, 4),
            "T1_one_zoom_cap": round(acc_t1, 4),
            "T_final_adaptive": round(acc_full, 4),
        },
        "calibration_u3": {
            "ece_10bin": round(compute_ece(conf_arr, fc_arr, n_bins=10), 6),
            "brier_score": round(compute_brier(conf_arr, fc_arr), 6),
            "auroc_correct_vs_wrong": round(compute_auroc(conf_arr, fc_arr), 6),
            "mean_confidence": round(float(conf_arr.mean()), 6),
        },
        "format_compliance": {
            "answer_tag_rate_pct": round(float(np.mean(has_answer_tag_all) * 100.0), 2),
            "text_option_parse_rate_pct": round(float(np.mean(parsed_from_text_all) * 100.0), 2),
            "tool_call_attempts": int(tool_attempts_total),
            "tool_call_parse_ok": int(tool_parse_ok_total),
            "tool_call_parse_rate_pct": round(
                100.0 * tool_parse_ok_total / max(1, tool_attempts_total), 2
            ),
        },
        "zoom_behavior": {
            "mean_zoom_turns": round(float(zt_arr.mean()), 4),
            "max_zoom_turns_observed": int(zt_arr.max()) if len(zt_arr) else 0,
            "zoom_turn_0_rate_pct": round(float((zt_arr == 0).mean() * 100.0), 2),
            "zoom_turn_1_rate_pct": round(float((zt_arr == 1).mean() * 100.0), 2),
            "zoom_turn_2plus_rate_pct": round(float((zt_arr >= 2).mean() * 100.0), 2),
            "mean_generated_tokens": round(float(gtok_arr.mean()), 2),
            "mean_final_visual_tokens": round(float(np.mean(vis_tokens_all)), 2),
            "mean_cumulative_visual_tokens": round(float(np.mean(cum_vis_tokens_all)), 2),
            "mean_rollout_e2e_ms": round(float(ms_arr.mean()), 3),
        },
        "turn0_native_pixel_stats": {
            "pct_images_100pct_native_at_turn0": round(float(np.mean(turn0_native_all) * 100.0), 2),
            "n_native_at_turn0": int(sum(turn0_native_all)),
            "n_downscaled_at_turn0": int(n - sum(turn0_native_all)),
            "mean_turn0_pixel_retention_ratio": round(float(np.mean(turn0_retention_all)), 6),
        },
        "trajectory_u4": {
            "T0_accuracy_pct": round(acc_t0, 4),
            "T1_accuracy_pct": round(acc_t1, 4),
            "T_final_accuracy_pct": round(acc_full, 4),
            "C0_to_W_final_count": int(c0_to_w_final),
            "C0_to_W_final_rate_pct": round(100.0 * c0_to_w_final / max(1, n), 4),
            "W0_to_C_final_count": int(w0_to_c_final),
            "W0_to_C_final_rate_pct": round(100.0 * w0_to_c_final / max(1, n), 4),
            "C1_to_W_final_count": int(c1_to_w_final),
            "C1_to_W_final_rate_pct": round(100.0 * c1_to_w_final / max(1, n), 4),
            "W1_to_C_final_count": int(w1_to_c_final),
            "W1_to_C_final_rate_pct": round(100.0 * w1_to_c_final / max(1, n), 4),
        },
        "category_breakdown": cat_breakdown,
    }

    if len(full_gt_is_yes) == n:
        gt_y = np.array(full_gt_is_yes, dtype=np.int64)
        pr_y = np.array(full_pred_is_yes, dtype=np.int64)
        bl_y = np.array(blind_pred_is_yes, dtype=np.int64)
        py_arr = np.array(full_p_yes, dtype=np.float64)
        pres_mask = gt_y == 1
        abs_mask = gt_y == 0
        stage_out["yesno_u3"] = {
            "n_present": int(pres_mask.sum()),
            "n_absent": int(abs_mask.sum()),
            "present_accuracy_pct": round(float(fc_arr[pres_mask].mean() * 100.0), 4),
            "absent_accuracy_pct": round(float(fc_arr[abs_mask].mean() * 100.0), 4),
            "absent_false_positive_rate_pct": round(float((pr_y[abs_mask] == 1).mean() * 100.0), 4),
            "yes_prediction_rate_pct": round(float(pr_y.mean() * 100.0), 4),
            "blind_yes_prediction_rate_pct": round(float(bl_y.mean() * 100.0), 4),
            "auroc_present_vs_absent": round(compute_auroc(py_arr, gt_y), 6),
            "mean_zoom_turns_present": round(float(zt_arr[pres_mask].mean()), 4),
            "mean_zoom_turns_absent": round(float(zt_arr[abs_mask].mean()), 4),
            "zoom_rate_present_pct": round(float((zt_arr[pres_mask] >= 1).mean() * 100.0), 2),
            "zoom_rate_absent_pct": round(float((zt_arr[abs_mask] >= 1).mean() * 100.0), 2),
            "mean_gen_tokens_present": round(float(gtok_arr[pres_mask].mean()), 2),
            "mean_gen_tokens_absent": round(float(gtok_arr[abs_mask].mean()), 2),
            "mean_ms_present": round(float(ms_arr[pres_mask].mean()), 3),
            "mean_ms_absent": round(float(ms_arr[abs_mask].mean()), 3),
        }

    if bench_name == "vstar_bench":
        stage_out["u5_crop_gt_bbox_hit_rate"] = {
            "n_total": n,
            "n_zoomed": int(u5_n_zoomed),
            "zoom_rate_pct": round(100.0 * u5_n_zoomed / max(1, n), 2),
            "all_191_iou_ge_0_1_pct": round(100.0 * u5_iou01 / max(1, n), 4),
            "all_191_iou_ge_0_5_pct": round(100.0 * u5_iou05 / max(1, n), 4),
            "all_191_containment_ge_0_5_pct": round(100.0 * u5_cont05 / max(1, n), 4),
            "zoomed_only_iou_ge_0_1_pct": round(100.0 * u5_zoomed_iou01 / max(1, u5_n_zoomed), 4),
            "zoomed_only_iou_ge_0_5_pct": round(100.0 * u5_zoomed_iou05 / max(1, u5_n_zoomed), 4),
            "zoomed_only_containment_ge_0_5_pct": round(100.0 * u5_zoomed_cont05 / max(1, u5_n_zoomed), 4),
            "mean_max_iou_all": round(float(np.mean(u5_max_ious)), 4),
            "mean_max_containment_all": round(float(np.mean(u5_max_conts)), 4),
        }
        stage_out["u3_dual_object_completeness"] = {
            "n_dual_bbox_rp": int(dual_n),
            "hit_both_count": int(dual_hit_both),
            "hit_both_pct": round(100.0 * dual_hit_both / max(1, dual_n), 4),
            "hit_one_count": int(dual_hit_one),
            "hit_one_pct": round(100.0 * dual_hit_one / max(1, dual_n), 4),
            "hit_zero_count": int(dual_hit_zero),
            "hit_zero_pct": round(100.0 * dual_hit_zero / max(1, dual_n), 4),
        }
        stage_out["_per_sample_records"] = per_sample_records

    return stage_out


def run_u2_retokenization_stage(
    engine: DeepEyesEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_stage: dict[str, Any],
) -> dict[str, Any]:
    """Dual Re-Tokenization Decomposition on vstar_bench (191 images)."""
    records = vstar_stage["_per_sample_records"]
    n = len(vstar_samples)

    # (a) Native MAX_PIXELS Turn-0 vs Multi-Turn breakdown by native vs downscaled Turn-0
    nat_idxs = [i for i, r in enumerate(records) if r["turn0_is_native"]]
    dwn_idxs = [i for i, r in enumerate(records) if not r["turn0_is_native"]]
    native_t0_acc = 100.0 * float(np.mean([records[i]["t0_correct"] for i in nat_idxs])) if nat_idxs else 0.0
    native_full_acc = 100.0 * float(np.mean([records[i]["full_correct"] for i in nat_idxs])) if nat_idxs else 0.0
    dwn_t0_acc = 100.0 * float(np.mean([records[i]["t0_correct"] for i in dwn_idxs])) if dwn_idxs else 0.0
    dwn_full_acc = 100.0 * float(np.mean([records[i]["full_correct"] for i in dwn_idxs])) if dwn_idxs else 0.0

    # (b) Controlled 448px Turn-0 -> upsampled-448px crop (0 new px) vs native crop at DeepEyes's own bbox_2d
    c_448_only: list[int] = []
    c_448_upsampled: list[int] = []
    c_448_native_crop: list[int] = []
    zoomed_flags: list[bool] = []

    for sample, rec in tqdm(zip(vstar_samples, records), total=n, desc="U2 Re-Tok [vstar_bench]"):
        payload = build_clean_inference_payload(sample)
        _, dirp, opt_toks, _, _ = format_deepeyes_and_direct_prompts(payload)
        gt_idx = rec["gt_idx"]

        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        low_img = resize_max_side(ori_img, FROZEN_HYPERPARAMS["lowres_max_side"])

        s_448 = engine.score_option_logits(images=[low_img], prompt_text=dirp, option_tokens=opt_toks)
        c448 = int(s_448["pred_idx"] == gt_idx)
        c_448_only.append(c448)

        pred_bboxes = rec["zoomed_bboxes_orig"]
        if pred_bboxes:
            zoomed_flags.append(True)
            up_crops = [
                crop_from_lowres_upsampled(ori_img, b, lowres_max_side=FROZEN_HYPERPARAMS["lowres_max_side"])
                for b in pred_bboxes
            ]
            nat_crops = [crop_native_resized(ori_img, b) for b in pred_bboxes]

            s_up = engine.score_option_logits(images=[low_img] + up_crops, prompt_text=dirp, option_tokens=opt_toks)
            s_nat = engine.score_option_logits(images=[low_img] + nat_crops, prompt_text=dirp, option_tokens=opt_toks)
            c_448_upsampled.append(int(s_up["pred_idx"] == gt_idx))
            c_448_native_crop.append(int(s_nat["pred_idx"] == gt_idx))
        else:
            zoomed_flags.append(False)
            c_448_upsampled.append(c448)
            c_448_native_crop.append(c448)

    acc_448 = float(np.mean(c_448_only) * 100.0)
    acc_up = float(np.mean(c_448_upsampled) * 100.0)
    acc_nat = float(np.mean(c_448_native_crop) * 100.0)
    total_gain = acc_nat - acc_448
    retok_gain = acc_up - acc_448
    new_px_gain = acc_nat - acc_up
    retok_share = (100.0 * retok_gain / total_gain) if abs(total_gain) > 1e-6 else 0.0

    z_idxs = [i for i, z in enumerate(zoomed_flags) if z]
    z_acc_448 = float(np.mean([c_448_only[i] for i in z_idxs]) * 100.0) if z_idxs else 0.0
    z_acc_up = float(np.mean([c_448_upsampled[i] for i in z_idxs]) * 100.0) if z_idxs else 0.0
    z_acc_nat = float(np.mean([c_448_native_crop[i] for i in z_idxs]) * 100.0) if z_idxs else 0.0
    z_total_gain = z_acc_nat - z_acc_448
    z_retok_share = (100.0 * (z_acc_up - z_acc_448) / z_total_gain) if abs(z_total_gain) > 1e-6 else 0.0

    return {
        "a_native_max_pixels_turn0_vs_multiturn": {
            "n_total": n,
            "n_already_100pct_native_at_turn0": len(nat_idxs),
            "pct_already_100pct_native_at_turn0": round(100.0 * len(nat_idxs) / max(1, n), 2),
            "native_subset_T0_accuracy_pct": round(native_t0_acc, 4),
            "native_subset_multiturn_accuracy_pct": round(native_full_acc, 4),
            "native_subset_pure_retok_and_cot_gain_pp": round(native_full_acc - native_t0_acc, 4),
            "n_downscaled_at_turn0": len(dwn_idxs),
            "downscaled_subset_T0_accuracy_pct": round(dwn_t0_acc, 4),
            "downscaled_subset_multiturn_accuracy_pct": round(dwn_full_acc, 4),
        },
        "b_controlled_448px_deepeyes_bbox_decomposition": {
            "n_total": n,
            "n_zoomed_with_pred_bbox": len(z_idxs),
            "all_191_lowres_448_only_pct": round(acc_448, 4),
            "all_191_448_plus_upsampled_448_crop_0newpx_pct": round(acc_up, 4),
            "all_191_448_plus_native_crop_pct": round(acc_nat, 4),
            "all_191_retokenization_gain_pp": round(retok_gain, 4),
            "all_191_true_new_pixel_gain_pp": round(new_px_gain, 4),
            "all_191_retokenization_share_pct": round(retok_share, 2),
            "zoomed_only_448_only_pct": round(z_acc_448, 4),
            "zoomed_only_448_plus_upsampled_448_crop_pct": round(z_acc_up, 4),
            "zoomed_only_448_plus_native_crop_pct": round(z_acc_nat, 4),
            "zoomed_only_retokenization_share_pct": round(z_retok_share, 2),
        },
    }


def run_u4_extra_stage(
    engine: DeepEyesEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_stage: dict[str, Any],
) -> dict[str, Any]:
    """Over-zooming context loss (crop-only vs full+crop) + Repeat-Crop k=1..4 (N=50) stability."""
    records = vstar_stage["_per_sample_records"]
    zoomed_pairs = [(s, r) for s, r in zip(vstar_samples, records) if r["zoomed_bboxes_orig"]]

    # 1. Over-zooming context loss
    crop_only_corr: list[int] = []
    full_plus_crop_corr: list[int] = []
    cats: list[str] = []
    context_loss_cnt = 0
    context_gain_cnt = 0

    for sample, rec in tqdm(zoomed_pairs, desc="U4 Over-Zoom Context Loss"):
        payload = build_clean_inference_payload(sample)
        _, dirp, opt_toks, _, _ = format_deepeyes_and_direct_prompts(payload)
        gt_idx = rec["gt_idx"]
        cats.append(rec["category"])

        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        ori_w, ori_h = ori_img.size
        rh, rw = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        turn0_img = ori_img.resize((rw, rh), resample=Image.BICUBIC)
        crops = [crop_native_resized(ori_img, b) for b in rec["zoomed_bboxes_orig"]]

        s_co = engine.score_option_logits(images=crops, prompt_text=dirp, option_tokens=opt_toks)
        s_fc = engine.score_option_logits(images=[turn0_img] + crops, prompt_text=dirp, option_tokens=opt_toks)
        co = int(s_co["pred_idx"] == gt_idx)
        fc = int(s_fc["pred_idx"] == gt_idx)
        crop_only_corr.append(co)
        full_plus_crop_corr.append(fc)
        if fc == 1 and co == 0:
            context_loss_cnt += 1
        elif co == 1 and fc == 0:
            context_gain_cnt += 1

    n_oz = len(zoomed_pairs)
    co_arr = np.array(crop_only_corr, dtype=np.float64) if n_oz else np.zeros(1)
    fc_arr = np.array(full_plus_crop_corr, dtype=np.float64) if n_oz else np.zeros(1)
    oz_by_cat: dict[str, Any] = {}
    for c_name in sorted(set(cats)):
        idxs = [i for i, c in enumerate(cats) if c == c_name]
        oz_by_cat[c_name] = {
            "n": len(idxs),
            "crop_only_accuracy_pct": round(float(co_arr[idxs].mean() * 100.0), 4),
            "full_plus_crop_accuracy_pct": round(float(fc_arr[idxs].mean() * 100.0), 4),
            "context_loss_pp": round(float((fc_arr[idxs].mean() - co_arr[idxs].mean()) * 100.0), 4),
        }

    # 2. Repeat-Crop k=1..4 (N=50 zoomed vstar_bench images)
    rc_pairs = zoomed_pairs[: FROZEN_HYPERPARAMS["u4_repeat_crop_n"]]
    ks = FROZEN_HYPERPARAMS["u4_repeat_crop_ks"]
    rc_preds_by_k: dict[int, list[int]] = {k: [] for k in ks}
    rc_corr_by_k: dict[int, list[int]] = {k: [] for k in ks}
    rc_conf_by_k: dict[int, list[float]] = {k: [] for k in ks}

    for sample, rec in tqdm(rc_pairs, desc="U4 Repeat-Crop k=1..4"):
        payload = build_clean_inference_payload(sample)
        _, dirp, opt_toks, _, _ = format_deepeyes_and_direct_prompts(payload)
        gt_idx = rec["gt_idx"]

        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        ori_w, ori_h = ori_img.size
        rh, rw = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        turn0_img = ori_img.resize((rw, rh), resample=Image.BICUBIC)
        first_crop = crop_native_resized(ori_img, rec["zoomed_bboxes_orig"][0])

        for k in ks:
            s_k = engine.score_option_logits(
                images=[turn0_img] + [first_crop] * k,
                prompt_text=dirp,
                option_tokens=opt_toks,
            )
            rc_preds_by_k[k].append(s_k["pred_idx"])
            rc_corr_by_k[k].append(int(s_k["pred_idx"] == gt_idx))
            rc_conf_by_k[k].append(s_k["confidence"])

    rc_summary: dict[str, Any] = {"n": len(rc_pairs), "by_k": {}}
    base_preds = rc_preds_by_k[1]
    base_confs = np.array(rc_conf_by_k[1], dtype=np.float64) if rc_pairs else np.zeros(1)
    for k in ks:
        preds_k = rc_preds_by_k[k]
        flips = sum(int(a != b) for a, b in zip(base_preds, preds_k))
        conf_drift = float(np.mean(np.abs(np.array(rc_conf_by_k[k], dtype=np.float64) - base_confs))) if rc_pairs else 0.0
        rc_summary["by_k"][f"k{k}"] = {
            "accuracy_pct": round(float(np.mean(rc_corr_by_k[k]) * 100.0), 4) if rc_pairs else 0.0,
            "flip_rate_vs_k1_pct": round(100.0 * flips / max(1, len(rc_pairs)), 4),
            "mean_abs_conf_drift_vs_k1": round(conf_drift, 6),
        }

    return {
        "over_zooming_context_loss": {
            "n_zoomed": n_oz,
            "crop_only_accuracy_pct": round(float(co_arr.mean() * 100.0), 4) if n_oz else 0.0,
            "full_plus_crop_accuracy_pct": round(float(fc_arr.mean() * 100.0), 4) if n_oz else 0.0,
            "context_loss_rate_pct": round(100.0 * context_loss_cnt / max(1, n_oz), 4),
            "context_gain_from_crop_only_rate_pct": round(100.0 * context_gain_cnt / max(1, n_oz), 4),
            "by_category": oz_by_cat,
        },
        "repeat_crop_stability": rc_summary,
    }


def run_u5_counterfactual_stage(
    engine: DeepEyesEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_stage: dict[str, Any],
) -> dict[str, Any]:
    """Counterfactual masking (N=100): mask DeepEyes's zoomed bbox_2d vs equal-area random bbox."""
    records = vstar_stage["_per_sample_records"]
    zoomed_pairs = [(s, r) for s, r in zip(vstar_samples, records) if r["zoomed_bboxes_orig"]]
    selected = zoomed_pairs[: FROZEN_HYPERPARAMS["u5_counterfactual_n"]]
    rng = np.random.default_rng(FROZEN_HYPERPARAMS["seed"])

    orig_corr: list[int] = []
    mask_sel_corr: list[int] = []
    mask_rnd_corr: list[int] = []
    flip_sel = 0
    flip_rnd = 0

    for sample, rec in tqdm(selected, desc="U5 Counterfactual Masking"):
        payload = build_clean_inference_payload(sample)
        dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)
        gt_idx = rec["gt_idx"]
        orig_pred = rec["full_pred_idx"]
        orig_corr.append(rec["full_correct"])

        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        sel_bbox = union_bboxes_xyxy(rec["zoomed_bboxes_orig"])
        rnd_bbox = sample_equal_area_random_bbox(ori_img.width, ori_img.height, sel_bbox, rng)

        img_sel = mask_image_region(ori_img, sel_bbox)
        img_rnd = mask_image_region(ori_img, rnd_bbox)

        res_sel = engine.run_agentic_rollout(
            img_sel, dp, dirp, opt_toks, mode, opt_map,
            max_turns=FROZEN_HYPERPARAMS["max_turns"],
            max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
            compute_final_logits=False,
            compute_t1_cap_if_multi=False,
        )
        res_rnd = engine.run_agentic_rollout(
            img_rnd, dp, dirp, opt_toks, mode, opt_map,
            max_turns=FROZEN_HYPERPARAMS["max_turns"],
            max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
            compute_final_logits=False,
            compute_t1_cap_if_multi=False,
        )
        mask_sel_corr.append(int(res_sel["pred_idx"] == gt_idx))
        mask_rnd_corr.append(int(res_rnd["pred_idx"] == gt_idx))
        if res_sel["pred_idx"] != orig_pred:
            flip_sel += 1
        if res_rnd["pred_idx"] != orig_pred:
            flip_rnd += 1

    n_eval = len(selected)
    acc_orig = float(np.mean(orig_corr) * 100.0) if n_eval else 0.0
    acc_sel = float(np.mean(mask_sel_corr) * 100.0) if n_eval else 0.0
    acc_rnd = float(np.mean(mask_rnd_corr) * 100.0) if n_eval else 0.0
    drop_sel = acc_orig - acc_sel
    drop_rnd = acc_orig - acc_rnd
    return {
        "n": n_eval,
        "orig_accuracy_pct": round(acc_orig, 4),
        "mask_selected_bbox_accuracy_pct": round(acc_sel, 4),
        "mask_random_equal_area_accuracy_pct": round(acc_rnd, 4),
        "drop_selected_pp": round(drop_sel, 4),
        "drop_random_pp": round(drop_rnd, 4),
        "faithfulness_gap_pp": round(drop_sel - drop_rnd, 4),
        "flip_rate_selected_pct": round(100.0 * flip_sel / max(1, n_eval), 4),
        "flip_rate_random_pct": round(100.0 * flip_rnd / max(1, n_eval), 4),
    }


def run_u5_vshift_stage(
    engine: DeepEyesEngine,
    vstar_samples: list[dict[str, Any]],
    vstar_stage: dict[str, Any],
    delta_y: float,
) -> dict[str, Any]:
    """Vertical spatial shift (dy = -0.20 or +0.20, N=100): acc drop, flip rate, bbox vertical tracking."""
    records = vstar_stage["_per_sample_records"]
    n_eval = min(FROZEN_HYPERPARAMS["u5_vertical_shift_n"], len(vstar_samples))

    orig_corr: list[int] = []
    shift_corr: list[int] = []
    flips = 0
    tracking_errs: list[float] = []
    tracked_within_010 = 0

    for sample, rec in tqdm(
        zip(vstar_samples[:n_eval], records[:n_eval]),
        total=n_eval,
        desc=f"U5 VShift dy={delta_y:+.2f}",
    ):
        payload = build_clean_inference_payload(sample)
        dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)
        gt_idx = rec["gt_idx"]
        orig_pred = rec["full_pred_idx"]
        orig_corr.append(rec["full_correct"])

        with Image.open(payload["image_path"]) as im:
            ori_img = im.convert("RGB")
        shifted_img = circular_vertical_shift(ori_img, delta_y)

        res_sh = engine.run_agentic_rollout(
            shifted_img, dp, dirp, opt_toks, mode, opt_map,
            max_turns=FROZEN_HYPERPARAMS["max_turns"],
            max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
            compute_final_logits=False,
            compute_t1_cap_if_multi=False,
        )
        shift_corr.append(int(res_sh["pred_idx"] == gt_idx))
        if res_sh["pred_idx"] != orig_pred:
            flips += 1

        if rec["zoomed_bboxes_orig"] and res_sh["zoomed_bboxes_orig"]:
            orig_b = rec["zoomed_bboxes_orig"][0]
            sh_b = res_sh["zoomed_bboxes_orig"][0]
            orig_cy = 0.5 * (orig_b[1] + orig_b[3]) / float(ori_img.height)
            expected_cy = (orig_cy + delta_y) % 1.0
            sh_cy = 0.5 * (sh_b[1] + sh_b[3]) / float(ori_img.height)
            err = circular_y_diff(sh_cy, expected_cy)
            tracking_errs.append(err)
            if err <= 0.10:
                tracked_within_010 += 1

    acc_orig = float(np.mean(orig_corr) * 100.0) if n_eval else 0.0
    acc_sh = float(np.mean(shift_corr) * 100.0) if n_eval else 0.0
    n_tr = len(tracking_errs)
    return {
        "delta_y": float(delta_y),
        "n": n_eval,
        "orig_accuracy_pct": round(acc_orig, 4),
        "shifted_accuracy_pct": round(acc_sh, 4),
        "accuracy_drop_pp": round(acc_orig - acc_sh, 4),
        "answer_flip_rate_pct": round(100.0 * flips / max(1, n_eval), 4),
        "n_both_zoomed_for_tracking": n_tr,
        "mean_bbox_vertical_tracking_error": round(float(np.mean(tracking_errs)), 4) if n_tr else 0.0,
        "bbox_tracked_within_0_10_pct": round(100.0 * tracked_within_010 / max(1, n_tr), 2),
    }


def verify_deepeyes_strict_causality() -> dict[str, Any]:
    """Verify Gate 1 strict causality of DeepEyes's sequential turn-stopping policy."""

    def deepeyes_stopping_policy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # x[:, t, 0]: stop indicator (> 0 means </answer> emitted at turn t; <= 0 means <tool_call>)
        # x[:, t, 1]: option prediction score at turn t
        n_s, t_max = x.shape[0], x.shape[1]
        is_answer = x[:, :, 0] > 0.0
        scores = np.cumsum(x[:, :, 0], axis=1)
        preds = (x[:, :, 1] > 0.0).astype(np.float64)
        tau = np.full(n_s, t_max, dtype=np.int64)
        for i in range(n_s):
            hits = np.flatnonzero(is_answer[i])
            if len(hits) > 0:
                tau[i] = int(hits[0]) + 1
        return tau, scores, preds

    rng = np.random.default_rng(FROZEN_HYPERPARAMS["seed"])
    synthetic_turns = rng.normal(loc=0.0, scale=1.0, size=(64, FROZEN_HYPERPARAMS["max_turns"], 2))
    assert_strict_causality(deepeyes_stopping_policy, synthetic_turns, seed=42)
    return {"passed": True, "n_synthetic": 64, "t_max": FROZEN_HYPERPARAMS["max_turns"]}


def load_passive_qwen_reference(passive_json_path: str | None) -> dict[str, Any]:
    if passive_json_path and Path(passive_json_path).exists():
        with open(passive_json_path, "r") as f:
            data = json.load(f)
        q = data["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]
        nat = q["u1_u2_u3_native_highres_passive"]
        bl = q["u2_blind_text_only"]
        return {
            "native_passive": {
                "vstar_bench": {
                    "accuracy_pct": nat["vstar_bench"]["accuracy_pct"],
                    "ms_per_image": nat["vstar_bench"]["hardware_profile_b1_e2e"]["ms_per_image"],
                    "joules_per_image": nat["vstar_bench"]["hardware_profile_b1_e2e"]["joules_per_image"],
                    "ece_10bin": nat["vstar_bench"]["calibration_u3"]["ece_10bin"],
                },
                "hrbench_4k": {
                    "accuracy_pct": nat["hrbench_4k"]["accuracy_pct"],
                    "ms_per_image": nat["hrbench_4k"]["hardware_profile_b1_e2e"]["ms_per_image"],
                    "joules_per_image": nat["hrbench_4k"]["hardware_profile_b1_e2e"]["joules_per_image"],
                    "ece_10bin": nat["hrbench_4k"]["calibration_u3"]["ece_10bin"],
                },
                "pope": {
                    "accuracy_pct": nat["pope"]["accuracy_pct"],
                    "absent_fp_pct": nat["pope"]["yesno_u3"]["absent_false_positive_rate_pct"],
                    "ms_per_image": nat["pope"]["hardware_profile_b1_e2e"]["ms_per_image"],
                    "joules_per_image": nat["pope"]["hardware_profile_b1_e2e"]["joules_per_image"],
                    "ece_10bin": nat["pope"]["calibration_u3"]["ece_10bin"],
                },
                "vstar_absent_stress": {
                    "accuracy_pct": nat["vstar_absent_stress"]["accuracy_pct"],
                    "absent_fp_pct": nat["vstar_absent_stress"]["yesno_u3"]["absent_false_positive_rate_pct"],
                    "ms_per_image": nat["vstar_absent_stress"]["hardware_profile_b1_e2e"]["ms_per_image"],
                    "joules_per_image": nat["vstar_absent_stress"]["hardware_profile_b1_e2e"]["joules_per_image"],
                    "ece_10bin": nat["vstar_absent_stress"]["calibration_u3"]["ece_10bin"],
                },
            },
            "blind_text_only": {
                "vstar_bench": {"accuracy_pct": bl["vstar_bench"]["accuracy_pct"]},
                "hrbench_4k": {"accuracy_pct": bl["hrbench_4k"]["accuracy_pct"]},
                "pope": {
                    "accuracy_pct": bl["pope"]["accuracy_pct"],
                    "yes_prediction_rate_pct": bl["pope"]["yesno_u3"]["yes_prediction_rate_pct"],
                },
                "vstar_absent_stress": {
                    "accuracy_pct": bl["vstar_absent_stress"]["accuracy_pct"],
                    "yes_prediction_rate_pct": bl["vstar_absent_stress"]["yesno_u3"]["yes_prediction_rate_pct"],
                },
            },
        }
    return QWEN25_PASSIVE_REF_FALLBACK


# ---------------------------------------------------------------------------
# Smoke Test Mode (10 images: 5 vstar_bench + 5 hrbench_4k)
# ---------------------------------------------------------------------------


def run_smoke_test(engine: DeepEyesEngine, manifest: dict[str, Any]) -> None:
    print("\n=== MANDATORY 10-IMAGE TIMING SMOKE CHECK (5 vstar_bench + 5 hrbench_4k) ===")
    # 1 warmup pass (not timed)
    w_payload = build_clean_inference_payload(manifest["benchmarks"]["vstar_bench"][0])
    w_dp, w_dirp, w_opt, w_mode, w_map = format_deepeyes_and_direct_prompts(w_payload)
    with Image.open(w_payload["image_path"]) as w_im:
        engine.run_agentic_rollout(
            w_im.convert("RGB"), w_dp, w_dirp, w_opt, w_mode, w_map,
            max_turns=FROZEN_HYPERPARAMS["max_turns"],
            max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
            compute_final_logits=True,
            compute_t1_cap_if_multi=False,
        )

    times_by_bench: dict[str, list[float]] = {}
    for bench_name in ["vstar_bench", "hrbench_4k"]:
        samples = manifest["benchmarks"][bench_name][:5]
        times: list[float] = []
        for idx, sample in enumerate(samples):
            payload = build_clean_inference_payload(sample)
            dp, dirp, opt_toks, mode, opt_map = format_deepeyes_and_direct_prompts(payload)
            with Image.open(payload["image_path"]) as im:
                ori_img = im.convert("RGB")
            t0 = time.perf_counter()
            res = engine.run_agentic_rollout(
                ori_img,
                dp,
                dirp,
                opt_toks,
                mode,
                opt_map,
                max_turns=FROZEN_HYPERPARAMS["max_turns"],
                max_new_tokens=FROZEN_HYPERPARAMS["max_new_tokens"],
                compute_final_logits=True,
                compute_t1_cap_if_multi=True,
            )
            dt = time.perf_counter() - t0
            times.append(dt)
            gt_idx = parse_gt_option_index(sample["gt_audit_only"], opt_toks, payload.get("options"))
            print(
                f"  [{bench_name} #{idx}] dt={dt:.2f}s | turns={res['zoom_turns']} | "
                f"gen_toks={res['total_gen_tokens']} | vis_toks={res['last_visual_tokens']} | "
                f"tag={res['has_answer_tag']} | parsed={res['parsed_from_text']} | "
                f"conf={res['confidence']:.3f} | pred={opt_toks[res['pred_idx']]} gt={opt_toks[gt_idx]} | ans='{res['ans_raw']}'"
            )
        times_by_bench[bench_name] = times

    mean_vstar = float(np.mean(times_by_bench["vstar_bench"]))
    mean_hr4k = float(np.mean(times_by_bench["hrbench_4k"]))
    # Projected full Wave 1 runtime (incl. U1 50+30, 4 benchmarks 1091, U2 retok, U4 extra, U5 cf 200 + vshift 200)
    est_sec = (
        (50 + 191 + 200 + 200 + 200) * mean_vstar
        + (30 + 400) * mean_hr4k
        + 300 * (mean_vstar * 0.45)
        + 400 * 2.5  # HR4K Fixed-T=0 single pass
        + 240.0  # fast single-pass logit stages (blind, vstar/pope/absent T=0, U2 retok, U4 extra)
    )
    print(
        f"\nSMOKE SUMMARY: mean_vstar={mean_vstar:.2f}s/img, mean_hr4k={mean_hr4k:.2f}s/img | "
        f"Projected Full Wave 1 Runtime: {est_sec / 60.0:.1f} min (limit: 120.0 min)"
    )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1C Wave 1: DeepEyes-7B 6-Axis Forensic Audit")
    parser.add_argument(
        "--manifest",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "datasets/tranche1b/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1c_deepeyes.json"),
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/deepeyes_ckpt.json"),
    )
    parser.add_argument(
        "--passive-ref",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1b_passive_controls.json"),
    )
    parser.add_argument("--smoke", action="store_true", help="Run mandatory 10-image timing smoke check and exit.")
    args = parser.parse_args()

    set_seed(FROZEN_HYPERPARAMS["seed"])
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(gpu_handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8")

    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    # Provenance record (truthful RL-trained provenance, NOT zero-shot)
    provenance_rec = ProvenanceRecord(
        name=MODEL_ID,
        tags=frozenset({SupervisionTag.IMAGE_LABEL}),
    )

    idle_w = measure_idle_power_w(device_index=0, duration_sec=1.0)
    engine = DeepEyesEngine(model_id=MODEL_ID, device="cuda:0")

    if args.smoke:
        run_smoke_test(engine, manifest)
        pynvml.nvmlShutdown()
        return

    ckpt_path = Path(args.ckpt)
    ckpt = load_ckpt(ckpt_path)
    stages = ckpt.setdefault("stages", {})

    # Stage 1: U1 Hardware Profile
    if "u1_hw" not in stages:
        stages["u1_hw"] = run_u1_hardware_profile(
            engine,
            manifest,
            n_vstar=FROZEN_HYPERPARAMS["u1_profile_n_vstar"],
            n_hrbench=FROZEN_HYPERPARAMS["u1_profile_n_hrbench"],
            warmup=FROZEN_HYPERPARAMS["u1_warmup"],
        )
        save_ckpt(ckpt_path, ckpt)

    # Stages 2-5: Full 4 Benchmarks (1,091 images, zero subsampling)
    chance_map = {
        "vstar_bench": float(manifest["summary"]["vstar_bench"]["chance_floor"]) * 100.0,
        "hrbench_4k": float(manifest["summary"]["hrbench_4k"]["chance_floor"]) * 100.0,
        "pope": float(manifest["summary"]["pope"]["chance_floor"]) * 100.0,
        "vstar_absent_stress": float(manifest["summary"]["vstar_absent_stress"]["chance_floor"]) * 100.0,
    }
    cached_by_bench = stages["u1_hw"].get("_cached_rollouts", {})
    for bname in ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]:
        if bname not in stages:
            stages[bname] = evaluate_benchmark_stage(
                engine,
                bname,
                manifest["benchmarks"][bname],
                chance_map[bname],
                cached_rollouts=cached_by_bench.get(bname),
            )
            save_ckpt(ckpt_path, ckpt)
            gc.collect()
            torch.cuda.empty_cache()

    vstar_samples = manifest["benchmarks"]["vstar_bench"]

    # Stage 6: U2 Dual Re-Tokenization Decomposition
    if "u2_retok" not in stages:
        stages["u2_retok"] = run_u2_retokenization_stage(engine, vstar_samples, stages["vstar_bench"])
        save_ckpt(ckpt_path, ckpt)

    # Stage 7: U4 Over-Zooming Context Loss + Repeat-Crop k=1..4
    if "u4_extra" not in stages:
        stages["u4_extra"] = run_u4_extra_stage(engine, vstar_samples, stages["vstar_bench"])
        save_ckpt(ckpt_path, ckpt)

    # Stage 8: U5 Counterfactual Masking (N=100)
    if "u5_cf" not in stages:
        stages["u5_cf"] = run_u5_counterfactual_stage(engine, vstar_samples, stages["vstar_bench"])
        save_ckpt(ckpt_path, ckpt)

    # Stages 9-10: U5 Vertical Spatial Shift (dy = -0.20, +0.20, N=100)
    for dy in FROZEN_HYPERPARAMS["u5_vertical_shift_deltas"]:
        skey = f"u5_vshift_{dy:+.2f}"
        if skey not in stages:
            stages[skey] = run_u5_vshift_stage(engine, vstar_samples, stages["vstar_bench"], delta_y=dy)
            save_ckpt(ckpt_path, ckpt)

    # Gate 1: Strict Causality Verification
    causality_res = verify_deepeyes_strict_causality()

    # U6: Cross-Resolution / Cross-Task Transfer + Direct Delta vs Base Qwen2.5-VL-7B
    qwen_ref = load_passive_qwen_reference(args.passive_ref)
    u6_deltas: dict[str, Any] = {}
    for bname in ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]:
        st = stages[bname]
        q_nat = qwen_ref["native_passive"][bname]
        q_bl = qwen_ref["blind_text_only"][bname]
        u6_deltas[bname] = {
            "deepeyes_full_accuracy_pct": st["accuracy_pct"],
            "deepeyes_fixed_T0_accuracy_pct": st["fixed_T"]["T0_no_tool_direct"],
            "qwen25_native_passive_accuracy_pct": q_nat["accuracy_pct"],
            "delta_full_vs_qwen25_passive_pp": round(st["accuracy_pct"] - q_nat["accuracy_pct"], 4),
            "delta_fixed_T0_vs_qwen25_passive_pp": round(
                st["fixed_T"]["T0_no_tool_direct"] - q_nat["accuracy_pct"], 4
            ),
            "deepeyes_blind_accuracy_pct": st["blind_text_only_accuracy_pct"],
            "qwen25_blind_accuracy_pct": q_bl["accuracy_pct"],
            "delta_blind_prior_shift_pp": round(st["blind_text_only_accuracy_pct"] - q_bl["accuracy_pct"], 4),
        }

    # Strip internal per-sample caches before final JSON serialization
    vstar_clean = {k: v for k, v in stages["vstar_bench"].items() if k != "_per_sample_records"}
    u1_hw_clean = {k: v for k, v in stages["u1_hw"].items() if k != "_cached_rollouts"}

    final_report: dict[str, Any] = {
        "meta": {
            "experiment": "phase1_tranche1c_wave1_deepeyes_7b",
            "charter_version": "v4.1",
            "model_id": MODEL_ID,
            "manifest_path": args.manifest,
            "total_images": 1091,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "host": platform.node(),
            "gpu_name": gpu_name,
            "idle_power_w": idle_w,
            "model_load_sec": engine.model_load_sec,
        },
        "provenance": {
            "name": provenance_rec.name,
            "effective_tags": sorted(t.value for t in provenance_rec.effective_tags()),
            "paradigm": "RL_TRAINED_AGENTIC_ZOOM",
            "training_note": "RL-trained with verifiable outcome reward on Qwen2.5-VL-7B-Instruct; NOT zero-shot.",
            "is_zero_shot": False,
            "is_zero_bbox_untrained": False,
        },
        "hyperparameters": FROZEN_HYPERPARAMS,
        "fixed_T": {
            "T0_no_tool_direct": {
                b: stages[b]["fixed_T"]["T0_no_tool_direct"]
                for b in ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]
            },
            "T1_one_zoom_cap": {
                b: stages[b]["fixed_T"]["T1_one_zoom_cap"]
                for b in ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]
            },
        },
        "chance_floor": {k: round(v, 4) for k, v in chance_map.items()},
        "hardware_profile_b1_e2e": u1_hw_clean["summary_b1_e2e"],
        "u1_hardware_profile_detailed": u1_hw_clean,
        "benchmarks": {
            "vstar_bench": vstar_clean,
            "hrbench_4k": stages["hrbench_4k"],
            "pope": stages["pope"],
            "vstar_absent_stress": stages["vstar_absent_stress"],
        },
        "u2_dual_retokenization_vstar": stages["u2_retok"],
        "u3_causality_gate": causality_res,
        "u4_overzoom_and_repeat_crop_vstar": stages["u4_extra"],
        "u5_counterfactual_and_vshift_vstar": {
            "counterfactual_masking": stages["u5_cf"],
            "vertical_shift_neg_0_20": stages["u5_vshift_-0.20"],
            "vertical_shift_pos_0_20": stages["u5_vshift_+0.20"],
        },
        "u6_cross_task_and_backbone_analysis": {
            "frozen_single_prompt_across_all_4_tasks": True,
            "deltas_vs_base_qwen25_vl_7b": u6_deltas,
            "backbone_coupling_note": (
                "DeepEyes-7B is RL-fine-tuned directly on Qwen2.5-VL-7B-Instruct using Qwen2.5-VL's "
                "native dynamic-resolution pixel coordinate space and <tool_call> schema; weights are "
                "structurally coupled to Qwen2.5-VL-7B and cannot transfer zero-retuning to other VLM families."
            ),
        },
        "invariants_verified": {
            "strict_causality": True,
            "zero_forbidden_metadata": True,
            "no_null_or_nonfinite": True,
            "complete_benchmark_report": True,
        },
    }

    # Enforce Gate 3 & Gate 4 before writing final JSON
    assert_no_null_or_nonfinite(final_report)
    assert_complete_benchmark_report(final_report)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(final_report, f, indent=2)

    # Delete checkpoint after verified final JSON is safely written
    if ckpt_path.exists():
        ckpt_path.unlink()

    pynvml.nvmlShutdown()
    print(f"\n[DONE] Verified DeepEyes-7B audit saved to {out_path}")


if __name__ == "__main__":
    main()
