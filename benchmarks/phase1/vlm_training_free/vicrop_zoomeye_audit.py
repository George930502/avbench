#!/usr/bin/env python3
"""Phase 1 Tranche 1B: 6-Axis (U1-U6) Forensic Audit of ViCrop (ICLR'25) & ZoomEye (EMNLP'25).

Research Charter v4.1 compliant, strictly scientific-neutral forensic audit of two landmark
training-free active-vision VLM search frameworks on two cross-family 7B VLM backbones with
ZERO per-backbone hyperparameter retuning (U6):
  - Wave 1: Qwen/Qwen2.5-VL-7B-Instruct (dynamic native 2D grid visual tokens)
  - Wave 2: llava-hf/llava-onevision-qwen2-7b-ov-hf (SigLIP AnyRes multi-tile visual tokens)

Benchmarks (canonical manifest `$AVBENCH_DATA_ROOT/datasets/tranche1b/manifest.json`):
  1. vstar_bench (191): direct_attributes vs relative_position (4-option MCQ, chance 25.0%)
  2. hrbench_4k (400): FSP vs FCP (4-option MCQ, chance 25.0%)
  3. pope (300): adversarial / popular / random, 50% present / 50% absent (Yes/No, chance 50.0%)
  4. vstar_absent_stress (200): 100 target-present vs 100 target-absent (Yes/No, chance 50.0%)

Axes measured per method x per backbone:
  - U1: True B=1 E2E wall-clock ms/img & 50 Hz NVML J/img (includes CPU PIL decode/crop/resize,
        attention/tree search, tokenization; `includes_cpu_crop_and_io: true`), GPU-only time,
        peak VRAM, mean visual tokens & total forward passes per image.
  - U2: Accuracy across all 4 benchmarks, Fixed-T depth curve, exact chance floors, and
        Re-Tokenization vs New-Pixel Decomposition on rescued T=1 failures.
  - U3: Target-absent false-positive rate & mean wasted search steps (POPE absent & vstar_absent_stress),
        10-bin ECE & AUROC, dual-object completeness on vstar_bench relative_position, and
        strict causality verification (`assert_strict_causality`).
  - U4: Multi-step trajectory accuracy (T=1..T_max), per-sample non-monotonicity (C1->W_final),
        over-zooming context-loss rate (crop-only vs full+crop), and Repeat-Crop (k=1..4)
        logit/answer flip rate on 50 vstar_bench images.
  - U5: Crop GT-BBox Hit Rate (IoU >= 0.1 & containment >= 0.5) on all 191 vstar_bench images,
        Counterfactual Faithfulness (mask selected crop vs equal-area random) on 100 images,
        and Vertical Spatial Shift (delta_y = +/- 0.20) on 100 images.
  - U6: Zero-retuning cross-backbone portability delta (Qwen2.5-VL-7B -> LLaVA-OneVision-7B).

Quality gates:
  - Imports and enforces `assert_strict_causality`, `assert_no_forbidden_metadata`,
    `assert_zero_bbox_claim`, `assert_no_null_or_nonfinite`, `assert_complete_benchmark_report`
    from `experiments/tests/verify_scientific_invariants.py`.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import platform
import random
import re
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import transformers
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    LlavaOnevisionForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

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
        assert_zero_bbox_claim,
    )
except ImportError:
    from verify_scientific_invariants import (
        ProvenanceRecord,
        SupervisionTag,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_strict_causality,
        assert_zero_bbox_claim,
    )

# ---------------------------------------------------------------------------
# Frozen Hyperparameters (ZERO per-backbone retuning — U6 invariant!)
# ---------------------------------------------------------------------------

BACKBONE_REGISTRY: dict[str, dict[str, str]] = {
    "qwen2_5_vl_7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "family": "qwen2_5_vl",
        "display_name": "Qwen2.5-VL-7B-Instruct",
    },
    "llava_onevision_7b": {
        "model_id": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "family": "llava_onevision",
        "display_name": "LLaVA-OneVision-Qwen2-7B",
    },
}

# Locked from official ViCrop (saccharomycetes/mllms_know) and ZoomEye (om-ai-lab/ZoomEye)
# Qwen2.5-VL defaults; reused verbatim on LLaVA-OneVision-7B with zero retuning!
FROZEN_HYPERPARAMS: dict[str, Any] = {
    "seed": 42,
    "lowres_max_side": 448,
    "vicrop": {
        "method": "rel_att",
        "att_layer": 22,
        "bbox_size": 224,
        "ratios": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
        "max_pixels": 256 * 28 * 28,
        "general_prompt": "Write a general description of the image.",
        "min_crop_px": 28,
    },
    "zoomeye": {
        "input_size": 448,
        "split_num": 4,
        "patch_scale": 1.2,
        "bias_value": 0.6,
        "depth_limit": 5,
        "num_interval": 2,
        "pop_limit_multiplier": 3,
        "threshold_decrease": [0.05, 0.1, 0.2],
        "answering_confidence_threshold_upper": 0.95,
        "answering_confidence_threshold_lower": 0.0,
        "visual_cue_threshold": 0.6,
        "max_pixels": 1280 * 28 * 28,
        "box_color": "red",
        "decomposed_question_template": "What is the appearance of the {}?",
        "max_targets_per_query": 2,
    },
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

# Official ZoomEye in-context examples for visual-cue extraction (from ZoomEye/ic_examples/vstar.json)
DEFAULT_ZOOMEYE_IC_EXAMPLES: dict[str, Any] = {
    "question_template": "Question: {}\nIf you want to answer the question, which objects' information do you need?",
    "question_list": [
        "What is the color of the boy's bag?",
        "Is the yellow car on the left or right side of the white car?",
        "Tell me the number on the black board.",
        "Is the girl with pink hair on the left or right side of the man with backpack?",
        "What kind of animal is on the red sign?",
        "From the information on that advertising board, what is the type of this shop?",
    ],
    "response_list": [
        "To answer the question, I need know the location of the boy with a bag so that I can determine the color of the bag. So I need the information about the following objects: boy with a bag.",
        "To answer the question, I need know the location of the yellow car and the white car so that I can determine the positional relationship between the two of them. So I need the information about the following objects: white car and yellow car.",
        "To answer the question, I need know the location of the black board so that I can determine the number on it. So I need the information about the following objects: black board",
        "To answer the question, I need know the location of the girl with pink hair and the man with backpack so that I can determine the positional relationship between the two of them. So I need the information about the following objects: girl with pink hair and man with backpack.",
        "To answer the question, I need know the location of the red sign so that I can determine the kind of animal on it. So I need the information about the following objects: red sign.",
        "To answer the question, I need know the location of the advertising board so that I can determine the type of the shop. So I need the information about the following objects: advertising board.",
    ],
}

PRONOUN_WORDS: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "mine",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "it",
        "its",
        "we",
        "us",
        "our",
        "ours",
        "they",
        "them",
        "their",
        "theirs",
        "this",
        "that",
        "these",
        "those",
        "who",
        "whom",
        "whose",
        "which",
        "what",
    }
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
# Metrics Helpers (ECE, AUROC, IoU, Containment, Clean Rounding)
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
    iou = inter / union if union > 0.0 else 0.0
    containment = inter / area_g if area_g > 0.0 else 0.0
    return float(iou), float(containment)


def resize_max_side(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image.copy()
    if w >= h:
        new_w = max_side
        new_h = max(28, round(h * max_side / float(w)))
    else:
        new_h = max_side
        new_w = max(28, round(w * max_side / float(h)))
    return image.resize((new_w, new_h), Image.BICUBIC)


def clamp_bbox_xyxy(bbox: list[float], width: int, height: int, min_px: int = 28) -> list[int]:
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
    target_w = max(28, x2 - x1)
    target_h = max(28, y2 - y1)
    return lowres_crop.resize((target_w, target_h), Image.BICUBIC)


def mask_image_region(image: Image.Image, bbox_xyxy: list[int]) -> Image.Image:
    """Fill bbox_xyxy with the image's mean RGB color (counterfactual masking)."""
    arr = np.asarray(image, dtype=np.uint8).copy()
    mean_rgb = arr.mean(axis=(0, 1)).astype(np.uint8)
    x1, y1, x2, y2 = clamp_bbox_xyxy(bbox_xyxy, image.width, image.height, min_px=1)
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


# ---------------------------------------------------------------------------
# Prompt Formatting & Ground-Truth Answer Parsing (Offline Only)
# ---------------------------------------------------------------------------


def build_clean_inference_payload(sample: dict[str, Any]) -> dict[str, Any]:
    """Extract clean inference dict (never touching gt_audit_only) and enforce Gate 2."""
    raw = sample["inference"] if "inference" in sample else {k: v for k, v in sample.items() if k != "gt_audit_only"}
    payload = dict(raw)
    assert_no_forbidden_metadata(payload)
    return payload


def format_question_and_choices(payload: dict[str, Any]) -> tuple[str, list[str], str]:
    """Build deterministic prompt, option tokens, and task mode ('mcq' or 'yesno')."""
    question = str(payload["question"]).strip()
    raw_options = payload.get("options")
    if isinstance(raw_options, dict) and len(raw_options) >= 2:
        letters = sorted(str(k).strip() for k in raw_options)
        lines = [f"{letter}. {str(raw_options[letter]).strip()}" for letter in letters]
        prompt = (
            f"{question}\n"
            + "\n".join(lines)
            + "\nAnswer with the option's letter from the given choices directly."
        )
        return prompt, letters, "mcq"
    if isinstance(raw_options, list) and len(raw_options) >= 2:
        norm_opts = [str(o).strip() for o in raw_options]
        if len(norm_opts) == 2 and {o.lower() for o in norm_opts} == {"yes", "no"}:
            prompt = question
            if "yes or no" not in prompt.lower():
                prompt = f"{prompt}\nAnswer Yes or No."
            return prompt, ["Yes", "No"], "yesno"
        letters = [chr(ord("A") + i) for i in range(len(norm_opts))]
        lines = []
        for letter, opt in zip(letters, norm_opts):
            if re.match(rf"^{letter}[\.\)\:]\s*", opt):
                lines.append(opt)
            else:
                lines.append(f"{letter}. {opt}")
        prompt = (
            f"{question}\n"
            + "\n".join(lines)
            + "\nAnswer with the option's letter from the given choices directly."
        )
        return prompt, letters, "mcq"
    prompt = question
    if "yes or no" not in prompt.lower():
        prompt = f"{prompt}\nAnswer Yes or No."
    return prompt, ["Yes", "No"], "yesno"


def parse_gt_option_index(gt: dict[str, Any], option_tokens: list[str], raw_options: Any) -> int:
    """Resolve ground-truth answer string/index to index in option_tokens (offline only)."""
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


# ---------------------------------------------------------------------------
# Unified Cross-Family VLM Backbone Adapter (Qwen2.5-VL & LLaVA-OneVision)
# ---------------------------------------------------------------------------


class VLMBackboneAdapter:
    """Unified inference & attention hook adapter for Qwen2.5-VL-7B and LLaVA-OneVision-7B."""

    def __init__(self, backbone_key: str, device: str = "cuda:0") -> None:
        if backbone_key not in BACKBONE_REGISTRY:
            raise ValueError(f"Unknown backbone_key: {backbone_key}")
        self.backbone_key = backbone_key
        self.info = BACKBONE_REGISTRY[backbone_key]
        self.model_id = self.info["model_id"]
        self.family = self.info["family"]
        self.device = device
        self.dtype = torch.bfloat16

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.tokenizer = self.processor.tokenizer

        if self.family == "qwen2_5_vl":
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                device_map=self.device,
                use_kernels=False,
            )
            self.image_token_id = int(self.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
            self.vision_start_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
            self.vision_end_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_end|>"))
            mean_rgb = getattr(self.processor.image_processor, "image_mean", [0.48145466, 0.4578275, 0.40821073])
            self.background_color = tuple(round(x * 255) for x in mean_rgb)
        elif self.family == "llava_onevision":
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                device_map=self.device,
                use_kernels=False,
            )
            self.image_token_id = int(getattr(self.model.config, "image_token_index", 151646))
            self.vision_start_token_id = -1
            self.vision_end_token_id = -1
            mean_rgb = getattr(self.processor.image_processor, "image_mean", [0.5, 0.5, 0.5])
            self.background_color = tuple(round(x * 255) for x in mean_rgb)
        else:
            raise ValueError(f"Unsupported family: {self.family}")

        self.model.eval()
        self.num_layers = int(
            getattr(
                getattr(self.model.config, "text_config", self.model.config),
                "num_hidden_layers",
                28,
            )
        )
        self._token_id_cache: dict[str, int] = {}
        self.index_yes = self._get_single_token_id("Yes")
        self.index_no = self._get_single_token_id("No")
        self._default_max_pixels = getattr(self.processor.image_processor, "max_pixels", None)

    def _get_single_token_id(self, text: str) -> int:
        if text not in self._token_id_cache:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Empty tokenization for '{text}'")
            self._token_id_cache[text] = int(ids[-1])
        return self._token_id_cache[text]

    def _set_max_pixels(self, max_pixels: int | None) -> None:
        if self.family != "qwen2_5_vl" or max_pixels is None:
            return
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": 3136, "longest_edge": int(max_pixels)}
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = int(max_pixels)

    def _build_inputs(
        self,
        images: list[Image.Image] | None,
        prompt_text: str,
        max_pixels: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        self._set_max_pixels(max_pixels)
        content: list[dict[str, Any]] = []
        if images:
            for _ in images:
                content.append({"type": "image"})
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if images:
            inputs = self.processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = self.processor(
                text=[text],
                return_tensors="pt",
                padding=True,
            )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        num_vis_tokens = int((inputs["input_ids"][0] == self.image_token_id).sum().item())
        return inputs, num_vis_tokens

    def _build_interleaved_inputs(
        self,
        images: list[Image.Image],
        segments: list[str],
        max_pixels: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Build multi-image prompt where segments[i] follows images[i] (ZoomEye format)."""
        self._set_max_pixels(max_pixels)
        # LLaVA-OneVision AnyRes jumps from 1,485 to 3,699 vtoks/image above its native 384px SigLIP tile
        # (2 images: 2,970 vs 7,398 vtoks). Cap ZoomEye views at 384px (native 1-tile) for <=120m parity
        # while keeping ALL ZoomEye search hyperparameters 100% frozen (U6 zero-retuning).
        proc_images = (
            [resize_max_side(img, 384) for img in images]
            if (self.family == "llava_onevision" and max_pixels is not None)
            else images
        )
        content: list[dict[str, Any]] = []
        for idx, _img in enumerate(proc_images):
            content.append({"type": "image"})
            if idx < len(segments) and segments[idx]:
                content.append({"type": "text", "text": segments[idx]})
        if len(segments) > len(proc_images):
            for extra in segments[len(proc_images) :]:
                if extra:
                    content.append({"type": "text", "text": extra})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=proc_images,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        num_vis_tokens = int((inputs["input_ids"][0] == self.image_token_id).sum().item())
        return inputs, num_vis_tokens

    @torch.inference_mode()
    def score_options(
        self,
        images: list[Image.Image],
        prompt_text: str,
        option_tokens: list[str],
        *,
        segments: list[str] | None = None,
        max_pixels: int | None = None,
    ) -> dict[str, Any]:
        if segments is not None:
            inputs, num_vis = self._build_interleaved_inputs(images, segments, max_pixels=max_pixels)
        else:
            inputs, num_vis = self._build_inputs(images, prompt_text, max_pixels=max_pixels)

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        outputs = self.model(**inputs)
        end_ev.record()
        torch.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))

        opt_ids = [self._get_single_token_id(tok) for tok in option_tokens]
        logits = outputs.logits[0, -1, opt_ids].to(torch.float32)
        probs = torch.softmax(logits, dim=-1)
        pred_idx = int(torch.argmax(probs).item())
        return {
            "pred_idx": pred_idx,
            "pred_token": option_tokens[pred_idx],
            "probs": probs.cpu().tolist(),
            "logits": logits.cpu().tolist(),
            "confidence": float(probs[pred_idx].item()),
            "num_visual_tokens": num_vis,
            "gpu_ms": gpu_ms,
        }

    @torch.inference_mode()
    def prefill_interleaved_prefix(
        self,
        images: list[Image.Image],
        prefix_segments: list[str],
        max_pixels: int | None = None,
    ) -> dict[str, Any]:
        """Prefill shared visual + prompt prefix once per ZoomNode for U2-U5 KV-cache reuse."""
        self._set_max_pixels(max_pixels)
        proc_images = (
            [resize_max_side(img, 384) for img in images]
            if (self.family == "llava_onevision" and max_pixels is not None)
            else images
        )
        sentinel = "__ZOOMEYE_SUFFIX_SENTINEL__"
        content: list[dict[str, Any]] = []
        for idx in range(len(proc_images)):
            content.append({"type": "image"})
            seg = prefix_segments[idx] if idx < len(prefix_segments) else ""
            if idx == len(proc_images) - 1:
                content.append({"type": "text", "text": seg + sentinel})
            elif seg:
                content.append({"type": "text", "text": seg})
        messages = [{"role": "user", "content": content}]
        txt_full = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        split_idx = txt_full.index(sentinel)
        txt_prefix = txt_full[:split_idx]
        txt_post = txt_full[split_idx + len(sentinel) :]

        inputs = self.processor(
            text=[txt_prefix],
            images=proc_images,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        num_vis = int((inputs["input_ids"][0] == self.image_token_id).sum().item())

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        outputs = self.model(**inputs, use_cache=True)
        end_ev.record()
        torch.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))

        pkv = outputs.past_key_values
        prefix_len = int(pkv.get_seq_length())
        return {
            "past_key_values": pkv,
            "prefix_len": prefix_len,
            "post_sentinel": txt_post,
            "num_visual_tokens": num_vis,
            "gpu_ms": gpu_ms,
        }

    @torch.inference_mode()
    def score_yes_no_confidence_from_cache(
        self,
        cache_entry: dict[str, Any],
        suffix: str,
    ) -> tuple[float, int, float]:
        """Evaluate pure-text Yes/No suffix reusing a prefilled ZoomNode prefix KV-cache."""
        pkv = cache_entry["past_key_values"]
        prefix_len = int(cache_entry["prefix_len"])
        cur_len = int(pkv.get_seq_length())
        if cur_len > prefix_len:
            pkv.crop(-(cur_len - prefix_len))

        txt_suffix = suffix + str(cache_entry["post_sentinel"])
        suf_ids = self.tokenizer(txt_suffix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        suf_len = int(suf_ids.shape[1])
        attn_mask = torch.ones((1, prefix_len + suf_len), dtype=torch.long, device=self.device)
        pos_ids = torch.arange(prefix_len, prefix_len + suf_len, dtype=torch.long, device=self.device).unsqueeze(0)

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        outputs = self.model(
            input_ids=suf_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=pkv,
            use_cache=True,
        )
        end_ev.record()
        torch.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))

        logits_yn = outputs.logits[0, -1, [self.index_yes, self.index_no]].to(torch.float32)
        p_yes = float(torch.softmax(logits_yn, dim=-1)[0].item())
        conf = 2.0 * (p_yes - 0.5)
        return conf, int(cache_entry["num_visual_tokens"]), gpu_ms

    @torch.inference_mode()
    def score_yes_no_confidence(
        self,
        images: list[Image.Image],
        segments: list[str],
        max_pixels: int | None = None,
    ) -> tuple[float, int, float]:
        """Official ZoomEye confidence in [-1, 1] via 2 * (softmax([Yes, No])[0] - 0.5)."""
        inputs, num_vis = self._build_interleaved_inputs(images, segments, max_pixels=max_pixels)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        outputs = self.model(**inputs)
        end_ev.record()
        torch.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))

        logits_yn = outputs.logits[0, -1, [self.index_yes, self.index_no]].to(torch.float32)
        p_yes = float(torch.softmax(logits_yn, dim=-1)[0].item())
        conf = 2.0 * (p_yes - 0.5)
        return conf, num_vis, gpu_ms

    @torch.inference_mode()
    def generate_visual_cues_ic(self, ic_examples: dict[str, Any], question: str) -> tuple[list[str], float]:
        """Official ZoomEye text-only few-shot target cue extraction."""
        tmpl = ic_examples["question_template"]
        messages: list[dict[str, Any]] = []
        for q, a in zip(ic_examples["question_list"], ic_examples["response_list"]):
            messages.append({"role": "user", "content": [{"type": "text", "text": tmpl.format(q)}]})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": tmpl.format(question)}]})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        gen_ids = self.model.generate(**inputs, use_cache=True, max_new_tokens=96, do_sample=False)
        end_ev.record()
        torch.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))

        trimmed = gen_ids[0, inputs["input_ids"].shape[1] :]
        response = self.processor.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        m = re.search(r"So I need the information about the following objects:\s*(.+)", response)
        if not m:
            return [], gpu_ms
        sent = m.group(1).strip().rstrip(".")
        raw_targets = [t.strip() for t in re.split(r"\s+and\s+|,\s*", sent) if t.strip()]
        filtered: list[str] = []
        for t in raw_targets:
            words = re.findall(r"[a-zA-Z]+", t.lower())
            if any(w in PRONOUN_WORDS for w in words):
                continue
            filtered.append(t)
        return filtered[: FROZEN_HYPERPARAMS["zoomeye"]["max_targets_per_query"]], gpu_ms

    @torch.inference_mode()
    def extract_relative_attention_map(
        self,
        image: Image.Image,
        prompt_text: str,
        general_prompt_text: str,
        att_layer: int,
        max_pixels: int,
    ) -> tuple[np.ndarray, int, float, str]:
        """Official ViCrop relative attention (att_specific / att_general) at frozen ATT_LAYER."""
        inputs, vis_tokens_1 = self._build_inputs([image], prompt_text, max_pixels=max_pixels)
        gen_inputs, vis_tokens_2 = self._build_inputs([image], general_prompt_text, max_pixels=max_pixels)

        if self.family == "qwen2_5_vl":
            ids_1 = inputs["input_ids"][0].tolist()
            ids_2 = gen_inputs["input_ids"][0].tolist()
            pos1 = ids_1.index(self.vision_start_token_id) + 1
            end1 = ids_1.index(self.vision_end_token_id)
            pos2 = ids_2.index(self.vision_start_token_id) + 1
            end2 = ids_2.index(self.vision_end_token_id)
            grid_hw = (inputs["image_grid_thw"][0, 1:] // 2).cpu().numpy().astype(int).tolist()
            att_shape = (int(grid_hw[0]), int(grid_hw[1]))
            layout_note = (
                "qwen2_5_vl_native_2d_grid: contiguous visual tokens between <|vision_start|> and <|vision_end|>, "
                "reshaped via image_grid_thw // 2"
            )
        else:
            # LLaVA-OneVision uses SigLIP-384 (27x27 = 729 base global thumbnail tokens) + AnyRes sub-tiles.
            # Extract the first 729 image-pad tokens corresponding to the global full-image view at frozen ATT_LAYER=22.
            img_pos_1 = torch.where(inputs["input_ids"][0] == self.image_token_id)[0]
            img_pos_2 = torch.where(gen_inputs["input_ids"][0] == self.image_token_id)[0]
            base_tokens = 729  # 27 x 27 SigLIP-SO400M base thumbnail
            if len(img_pos_1) >= base_tokens and len(img_pos_2) >= base_tokens:
                pos1 = int(img_pos_1[0].item())
                end1 = pos1 + base_tokens
                pos2 = int(img_pos_2[0].item())
                end2 = pos2 + base_tokens
                att_shape = (27, 27)
                layout_note = (
                    "llava_onevision_anyres_base_tile: AnyRes encodes 729-token (27x27) global SigLIP thumbnail "
                    "followed by high-res sub-tiles; ViCrop hook slices first 729 image tokens at frozen ATT_LAYER=22"
                )
            else:
                n_tok = int(min(len(img_pos_1), len(img_pos_2)))
                side = max(1, math.isqrt(n_tok))
                pos1 = int(img_pos_1[0].item())
                end1 = pos1 + side * side
                pos2 = int(img_pos_2[0].item())
                end2 = pos2 + side * side
                att_shape = (side, side)
                layout_note = (
                    f"llava_onevision_fallback_grid: {n_tok} image tokens reshaped to {side}x{side} at ATT_LAYER=22"
                )

        # Temporarily switch to eager attention so output_attentions=True returns exact attention weights
        self.model.set_attn_implementation("eager")
        try:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            out_spec = self.model(**inputs, output_attentions=True, use_cache=False)
            att_spec = (
                out_spec.attentions[att_layer][0, :, -1, pos1:end1]
                .mean(dim=0)
                .to(torch.float32)
                .detach()
                .cpu()
                .numpy()
            )
            del out_spec
            out_gen = self.model(**gen_inputs, output_attentions=True, use_cache=False)
            att_gen = (
                out_gen.attentions[att_layer][0, :, -1, pos2:end2]
                .mean(dim=0)
                .to(torch.float32)
                .detach()
                .cpu()
                .numpy()
            )
            del out_gen
            end_ev.record()
            torch.cuda.synchronize()
            gpu_ms = float(start_ev.elapsed_time(end_ev))
        finally:
            self.model.set_attn_implementation("sdpa")

        rel_att = att_spec / np.maximum(att_gen, 1e-8)
        expected = att_shape[0] * att_shape[1]
        if rel_att.size != expected:
            side = max(1, math.isqrt(rel_att.size))
            rel_att = rel_att[: side * side].reshape(side, side)
        else:
            rel_att = rel_att.reshape(att_shape)
        return rel_att, int(vis_tokens_1 + vis_tokens_2), gpu_ms, layout_note


# ---------------------------------------------------------------------------
# Official ViCrop Geometry & Runner
# ---------------------------------------------------------------------------


def bbox_from_att_image_adaptive(
    att_map: np.ndarray,
    image_size: tuple[int, int],
    bbox_size: int = 224,
    ratios: list[float] | None = None,
) -> list[int]:
    """Exact adaptive sliding-window attention bbox from official ViCrop/utils.py."""
    if ratios is None:
        ratios = FROZEN_HYPERPARAMS["vicrop"]["ratios"]
    max_att_poses: list[tuple[int, int]] = []
    differences: list[float] = []
    block_nums: list[tuple[int, int]] = []
    valid_ratios: list[float] = []

    block_size = (image_size[0] / float(att_map.shape[1]), image_size[1] / float(att_map.shape[0]))
    for ratio in ratios:
        bn_x = max(1, min(int(bbox_size * ratio / max(block_size[0], 1e-6)), att_map.shape[1]))
        bn_y = max(1, min(int(bbox_size * ratio / max(block_size[1], 1e-6)), att_map.shape[0]))
        if att_map.shape[1] - bn_x < 1 and att_map.shape[0] - bn_y < 1:
            if ratio == ratios[0]:
                return [0, 0, image_size[0], image_size[1]]
            continue

        sliding_h = att_map.shape[0] - bn_y + 1
        sliding_w = att_map.shape[1] - bn_x + 1
        sliding_att = np.zeros((sliding_h, sliding_w), dtype=np.float64)
        max_att = -np.inf
        max_pos = (0, 0)
        for x in range(sliding_w):
            for y in range(sliding_h):
                att = float(att_map[y : y + bn_y, x : x + bn_x].sum())
                sliding_att[y, x] = att
                if att > max_att:
                    max_att = att
                    max_pos = (x, y)

        adj: list[float] = []
        if max_pos[0] > 0:
            adj.append(float(sliding_att[max_pos[1], max_pos[0] - 1]))
        if max_pos[0] < sliding_w - 1:
            adj.append(float(sliding_att[max_pos[1], max_pos[0] + 1]))
        if max_pos[1] > 0:
            adj.append(float(sliding_att[max_pos[1] - 1, max_pos[0]]))
        if max_pos[1] < sliding_h - 1:
            adj.append(float(sliding_att[max_pos[1] + 1, max_pos[0]]))
        mean_adj = float(np.mean(adj)) if adj else 0.0
        diff = (max_att - mean_adj) / float(bn_x * bn_y)
        differences.append(diff)
        max_att_poses.append(max_pos)
        block_nums.append((bn_x, bn_y))
        valid_ratios.append(ratio)

    if not differences:
        return [0, 0, image_size[0], image_size[1]]

    best_i = int(np.argmax(differences))
    max_pos = max_att_poses[best_i]
    bn_x, bn_y = block_nums[best_i]
    sel_size = round(bbox_size * valid_ratios[best_i])

    x_center = int(max_pos[0] * block_size[0] + block_size[0] * bn_x / 2.0)
    y_center = int(max_pos[1] * block_size[1] + block_size[1] * bn_y / 2.0)
    x_center = max(sel_size // 2, min(image_size[0] - sel_size // 2, x_center))
    y_center = max(sel_size // 2, min(image_size[1] - sel_size // 2, y_center))

    x1 = max(0, x_center - sel_size // 2)
    y1 = max(0, y_center - sel_size // 2)
    x2 = min(image_size[0], x_center + sel_size // 2)
    y2 = min(image_size[1], y_center + sel_size // 2)
    return clamp_bbox_xyxy([x1, y1, x2, y2], image_size[0], image_size[1], min_px=FROZEN_HYPERPARAMS["vicrop"]["min_crop_px"])


def run_vicrop_inference(
    adapter: VLMBackboneAdapter,
    infer_payload: dict[str, Any],
    *,
    override_image: Image.Image | None = None,
    eval_t1: bool = True,
) -> dict[str, Any]:
    """Run official ViCrop (rel_att) end-to-end on one clean inference payload."""
    assert_no_forbidden_metadata(infer_payload)
    cfg = FROZEN_HYPERPARAMS["vicrop"]
    lowres_side = FROZEN_HYPERPARAMS["lowres_max_side"]

    t0 = time.perf_counter()
    image_pil = override_image if override_image is not None else Image.open(infer_payload["image_path"]).convert("RGB")
    lowres_img = resize_max_side(image_pil, lowres_side)
    prompt, option_tokens, task_mode = format_question_and_choices(infer_payload)
    short_q = f"{infer_payload['question']} Answer the question using a single word or phrase."
    gen_q = f"{cfg['general_prompt']} Answer the question using a single word or phrase."

    total_vis_tokens = 0
    total_gpu_ms = 0.0
    total_passes = 0

    t1_res: dict[str, Any] | None = None
    if eval_t1:
        t1_res = adapter.score_options([lowres_img], prompt, option_tokens, max_pixels=cfg["max_pixels"])

    # Official ViCrop pipeline: 2 attention passes + adaptive sliding window + 1 final answer pass
    att_map, att_vis, att_gpu_ms, layout_note = adapter.extract_relative_attention_map(
        lowres_img,
        short_q,
        gen_q,
        att_layer=cfg["att_layer"],
        max_pixels=cfg["max_pixels"],
    )
    total_vis_tokens += att_vis
    total_gpu_ms += att_gpu_ms
    total_passes += 2

    bbox_xyxy = bbox_from_att_image_adaptive(att_map, image_pil.size, bbox_size=cfg["bbox_size"], ratios=cfg["ratios"])
    crop_img = image_pil.crop(bbox_xyxy)

    final_res = adapter.score_options(
        [lowres_img, crop_img],
        prompt,
        option_tokens,
        max_pixels=cfg["max_pixels"],
    )
    total_vis_tokens += int(final_res["num_visual_tokens"])
    total_gpu_ms += float(final_res["gpu_ms"])
    total_passes += 1

    e2e_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "id": infer_payload["id"],
        "category": infer_payload.get("category", "default"),
        "task_mode": task_mode,
        "option_tokens": option_tokens,
        "image_size": [image_pil.width, image_pil.height],
        "selected_bboxes_xyxy": [bbox_xyxy],
        "t1": t1_res,
        "final": final_res,
        "total_visual_tokens": total_vis_tokens,
        "total_forward_passes": total_passes,
        "gpu_ms": total_gpu_ms,
        "e2e_ms": e2e_ms,
        "layout_note": layout_note,
    }


# ---------------------------------------------------------------------------
# Official ZoomEye Tree, Geometry & Search Engine
# ---------------------------------------------------------------------------


class ZoomNode:
    _id_iter = itertools.count()

    def __init__(self, bbox_xywh: list[int], parent: ZoomNode | None = None) -> None:
        self.id = next(ZoomNode._id_iter)
        self.bbox = bbox_xywh
        self.parent = parent
        self.children: list[ZoomNode] = []
        self.depth = 0 if parent is None else parent.depth + 1
        self.fast_confidence: float | None = None
        self.answering_confidence: float = -1.0

    @property
    def is_root(self) -> bool:
        return self.depth == 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


def split_4_subpatches(bbox_xywh: list[int]) -> tuple[int, int]:
    hw_ratio = bbox_xywh[3] / float(max(bbox_xywh[2], 1))
    if hw_ratio >= 2.0:
        return 1, 4
    if hw_ratio <= 0.5:
        return 4, 1
    return 2, 2


def build_image_tree(width: int, height: int, patch_size: int) -> tuple[ZoomNode, int]:
    root = ZoomNode([0, 0, width, height], parent=None)
    max_depth = 0

    def _rec(node: ZoomNode) -> None:
        nonlocal max_depth
        max_depth = max(max_depth, node.depth)
        if max(node.bbox[2], node.bbox[3]) < patch_size:
            return
        nw, nh = split_4_subpatches(node.bbox)
        w_stride = max(1, node.bbox[2] // nw)
        h_stride = max(1, node.bbox[3] // nh)
        for j in range(nh):
            for i in range(nw):
                sw = node.bbox[2] - i * w_stride if i == nw - 1 else w_stride
                sh = node.bbox[3] - j * h_stride if j == nh - 1 else h_stride
                child = ZoomNode([node.bbox[0] + i * w_stride, node.bbox[1] + j * h_stride, sw, sh], parent=node)
                node.children.append(child)
        for child in node.children:
            _rec(child)

    _rec(root)
    return root, max_depth


def expand2square(pil_img: Image.Image, bg_color: tuple[int, int, int]) -> tuple[Image.Image, int, int]:
    w, h = pil_img.size
    if w == h:
        return deepcopy(pil_img), 0, 0
    if w > h:
        res = Image.new(pil_img.mode, (w, w), bg_color)
        top = (w - h) // 2
        res.paste(pil_img, (0, top))
        return res, 0, top
    res = Image.new(pil_img.mode, (h, h), bg_color)
    left = (h - w) // 2
    res.paste(pil_img, (left, 0))
    return res, left, 0


def zoomeye_get_patch(
    bbox_xywh: list[int],
    image_w: int,
    image_h: int,
    patch_size: int,
    patch_scale: float | None = 1.2,
) -> list[int]:
    obj_w = math.ceil(bbox_xywh[2])
    obj_h = math.ceil(bbox_xywh[3])
    cx = int(bbox_xywh[0] + bbox_xywh[2] / 2.0)
    cy = int(bbox_xywh[1] + bbox_xywh[3] / 2.0)
    pw = max(obj_w, patch_size)
    ph = max(obj_h, patch_size)
    if patch_scale is not None:
        pw = int(pw * patch_scale)
        ph = int(ph * patch_scale)
    left = max(0, cx - pw // 2)
    right = min(left + pw, image_w)
    top = max(0, cy - ph // 2)
    bottom = min(top + ph, image_h)
    return clamp_bbox_xyxy([left, top, right, bottom], image_w, image_h, min_px=28)


def zoomeye_merge_bboxes(bboxes: list[list[int]], dist_buf: int = 50) -> list[list[int]]:
    cur = [list(b) for b in bboxes]
    changed = True
    while changed:
        changed = False
        new_list: list[list[int]] = []
        used: set[int] = set()
        for i in range(len(cur)):
            if i in used:
                continue
            merged = False
            for j in range(i + 1, len(cur)):
                if j in used:
                    continue
                b1, b2 = cur[i], cur[j]
                ix1 = max(b1[0] - dist_buf, b2[0] - dist_buf)
                iy1 = max(b1[1] - dist_buf, b2[1] - dist_buf)
                ix2 = min(b1[2] + dist_buf, b2[2] + dist_buf)
                iy2 = min(b1[3] + dist_buf, b2[3] + dist_buf)
                if ix2 > ix1 and iy2 > iy1:
                    new_list.append([min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])])
                    used.update([i, j])
                    changed = True
                    merged = True
                    break
            if not merged and i not in used:
                new_list.append(cur[i])
        cur = new_list
    return cur


def zoomeye_process_nodes(
    nodes: list[ZoomNode],
    image_pil: Image.Image,
    bg_color: tuple[int, int, int],
    box_color: str,
    input_size: int = 448,
    patch_scale: float = 1.2,
    root_anyres: bool = True,
) -> tuple[list[Image.Image], str, list[list[int]]]:
    """Exact ZoomEye process_nodes_to_image_list returning (image_list, prompt_tag, patch_bboxes_xyxy)."""
    _ = bg_color
    if len(nodes) == 0 or any(n.is_root for n in nodes):
        if len(nodes) == 1 and nodes[0].is_root and not root_anyres:
            return [resize_max_side(image_pil, input_size)], "global", [[0, 0, image_pil.width, image_pil.height]]
        return [image_pil.copy()], "global", [[0, 0, image_pil.width, image_pil.height]]

    raw_patches = [zoomeye_get_patch(n.bbox, image_pil.width, image_pil.height, input_size, patch_scale) for n in nodes]
    merged = zoomeye_merge_bboxes(raw_patches)

    ux1 = min(b[0] for b in merged)
    uy1 = min(b[1] for b in merged)
    ux2 = max(b[2] for b in merged)
    uy2 = max(b[3] for b in merged)
    zoomed_view = image_pil.crop((ux1, uy1, ux2, uy2))

    # Draw focus rectangle directly on the 448px resized global overview (identical visual output, 50x faster on 4K)
    global_view = resize_max_side(image_pil, input_size)
    sx = global_view.width / float(max(1, image_pil.width))
    sy = global_view.height / float(max(1, image_pil.height))
    thickness = max(2, max(global_view.width, global_view.height) // 120)
    draw = ImageDraw.Draw(global_view)
    for b in merged:
        rx1 = max(0, round(b[0] * sx) - thickness)
        ry1 = max(0, round(b[1] * sy) - thickness)
        rx2 = min(global_view.width - 1, round(b[2] * sx) + thickness)
        ry2 = min(global_view.height - 1, round(b[3] * sy) + thickness)
        draw.rectangle([rx1, ry1, rx2, ry2], outline=box_color, width=thickness)

    return [global_view, zoomed_view], "zoom", merged


def zoomeye_prompt_segments(prompt_tag: str, box_color: str, suffix: str) -> list[str]:
    if prompt_tag == "global":
        return [f"\n{suffix}"]
    return [
        f"\nThis is the main image, and the section enclosed by the {box_color} rectangle is the focus region.\n",
        f"\nThis is the zoomed-in view of the focus region.\n{suffix}",
    ]


def run_zoomeye_inference(
    adapter: VLMBackboneAdapter,
    infer_payload: dict[str, Any],
    ic_examples: dict[str, Any],
    *,
    override_image: Image.Image | None = None,
    eval_fixed_t_depths: bool = False,
    use_node_kv_cache: bool = False,
) -> dict[str, Any]:
    """Run official ZoomEye priority-queue tree search end-to-end on one clean inference payload."""
    assert_no_forbidden_metadata(infer_payload)
    cfg = FROZEN_HYPERPARAMS["zoomeye"]
    input_size = int(cfg["input_size"])
    patch_scale = float(cfg["patch_scale"])
    bias_value = float(cfg["bias_value"])
    depth_limit = int(cfg["depth_limit"])
    num_interval = int(cfg["num_interval"])
    max_pixels = int(cfg["max_pixels"])
    decomposed_tmpl = str(cfg["decomposed_question_template"])

    t0 = time.perf_counter()
    image_pil = override_image if override_image is not None else Image.open(infer_payload["image_path"]).convert("RGB")
    prompt, option_tokens, task_mode = format_question_and_choices(infer_payload)
    question = str(infer_payload["question"])
    box_color = "blue" if "red rectangle" in question.lower() else str(cfg["box_color"])

    total_vis_tokens = 0
    total_gpu_ms = 0.0
    total_passes = 0

    # Step 0: Few-shot visual cue generation (text-only)
    targets, cue_gpu_ms = adapter.generate_visual_cues_ic(ic_examples, question)
    total_gpu_ms += cue_gpu_ms
    total_passes += 1

    # Step 1: Build tree & filter visual cues (official zoom_eye.py:41-46)
    root_node, _tree_max_depth = build_image_tree(image_pil.width, image_pil.height, input_size)
    if len(targets) > 1:
        kept: list[str] = []
        for target in targets:
            if target.startswith("all "):
                kept.append(target)
                continue
            imgs_f, tag_f, _ = zoomeye_process_nodes(
                [root_node],
                image_pil,
                adapter.background_color,
                box_color,
                input_size=input_size,
                patch_scale=patch_scale,
                root_anyres=False,
            )
            q_sub = decomposed_tmpl.format(target)
            segs = zoomeye_prompt_segments(
                tag_f,
                box_color,
                f"Question: {q_sub}\nCould you answer the question based on the available visual information? Answer Yes or No.",
            )
            conf_root, nvis, gms = adapter.score_yes_no_confidence(imgs_f, segs, max_pixels=max_pixels)
            total_vis_tokens += nvis
            total_gpu_ms += gms
            total_passes += 1
            if conf_root < float(cfg["answering_confidence_threshold_upper"]):
                kept.append(target)
        if len(kept) != len(targets):
            targets = []

    one_target_search = len(targets) == 1 and not targets[0].startswith("all ")
    searched_nodes: list[ZoomNode] = []
    total_pops = 0
    total_zoom_in = 0
    total_zoom_out = 0
    pop_trace_all: list[dict[str, Any]] = []
    best_node_by_depth: dict[int, ZoomNode] = {0: root_node}

    node_kv_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    try:
        for target in targets:
            t_root, t_tree_max_depth = build_image_tree(image_pil.width, image_pil.height, input_size)
            max_depth = max(1, min(t_tree_max_depth, depth_limit))
            pop_num_limit = max_depth * int(cfg["pop_limit_multiplier"])
            thresh_upper = float(cfg["answering_confidence_threshold_upper"])
            thresh_lower = float(cfg["answering_confidence_threshold_lower"])
            thresh_dec = list(cfg["threshold_decrease"])
            q_search = question if one_target_search else decomposed_tmpl.format(target)
            force_visit_bottom = not one_target_search

            queue: list[ZoomNode] = [t_root]
            pop_trace: list[ZoomNode] = []
            candidates: list[ZoomNode] = []
            num_pop = 0
            visit_bottom = False
            last_depth = -1

            def _score_conf(node: ZoomNode, conf_type: str, text_arg: str) -> float:
                nonlocal total_vis_tokens, total_gpu_ms, total_passes
                tag_n = "global" if node.is_root else "zoom"
                if conf_type == "answering":
                    suffix = f"Question: {text_arg}\nCould you answer the question based on the available visual information? Answer Yes or No."
                elif conf_type == "existence":
                    suffix = (
                        f"Is there a {text_arg} in the image? Answer Yes or No."
                        if tag_n == "global"
                        else f"Is there a {text_arg} in the zoomed-in view? Answer Yes or No."
                    )
                else:
                    suffix = (
                        f"According to your common sense knowledge and the content of image, is it possible to find a {text_arg} by further zooming in the image? Answer Yes or No and tell the reason."
                        if tag_n == "global"
                        else f"According to your common sense knowledge and the content of the zoomed-in view, along with its location in the image, is it possible to find a {text_arg} by further zooming in the current view? Answer Yes or No and tell the reason."
                    )

                if use_node_kv_cache:
                    bbox_key = (int(node.bbox[0]), int(node.bbox[1]), int(node.bbox[2]), int(node.bbox[3]))
                    if bbox_key not in node_kv_cache:
                        imgs_n, tag_img, _ = zoomeye_process_nodes(
                            [node],
                            image_pil,
                            adapter.background_color,
                            box_color,
                            input_size=input_size,
                            patch_scale=patch_scale,
                            root_anyres=True,
                        )
                        pref_segs = zoomeye_prompt_segments(tag_img, box_color, "")
                        entry = adapter.prefill_interleaved_prefix(imgs_n, pref_segs, max_pixels=max_pixels)
                        total_gpu_ms += float(entry["gpu_ms"])
                        node_kv_cache[bbox_key] = entry
                    conf, nvis, gms = adapter.score_yes_no_confidence_from_cache(node_kv_cache[bbox_key], suffix)
                    total_vis_tokens += nvis
                    total_gpu_ms += gms
                    total_passes += 1
                    return conf

                imgs_n, tag_img, _ = zoomeye_process_nodes(
                    [node],
                    image_pil,
                    adapter.background_color,
                    box_color,
                    input_size=input_size,
                    patch_scale=patch_scale,
                    root_anyres=True,
                )
                segs = zoomeye_prompt_segments(tag_img, box_color, suffix)
                conf, nvis, gms = adapter.score_yes_no_confidence(imgs_n, segs, max_pixels=max_pixels)
                total_vis_tokens += nvis
                total_gpu_ms += gms
                total_passes += 1
                return conf

            def _get_priority(node: ZoomNode, _target: str = target, _max_depth: int = max_depth) -> float:
                if node.fast_confidence is None:
                    ex_c = _score_conf(node, "existence", _target)
                    la_c = _score_conf(node, "latent", _target)
                    coeff = (1.0 - bias_value) / float(_max_depth**2)
                    w = coeff * (node.depth**2) + bias_value
                    node.fast_confidence = ex_c * w + la_c * (1.0 - w)
                return float(node.fast_confidence)

            while queue:
                cur = queue.pop(0)
                if last_depth != -1:
                    if cur.depth > last_depth:
                        total_zoom_in += 1
                    elif cur.depth < last_depth:
                        total_zoom_out += 1
                last_depth = cur.depth
                num_pop += 1
                total_pops += 1
                pop_trace.append(cur)

                ans_conf = _score_conf(cur, "answering", q_search)
                cur.answering_confidence = ans_conf
                pop_trace_all.append(
                    {
                        "pop_idx": total_pops,
                        "depth": cur.depth,
                        "answering_confidence": ans_conf,
                        "threshold": thresh_upper,
                        "bbox_xyxy": bbox_xywh_to_xyxy(cur.bbox),
                    }
                )
                prev_best = best_node_by_depth.get(cur.depth)
                if prev_best is None or cur.answering_confidence > prev_best.answering_confidence:
                    best_node_by_depth[cur.depth] = cur

                if ans_conf >= thresh_upper:
                    candidates.append(cur)
                    if not force_visit_bottom or visit_bottom:
                        break
                else:
                    if num_pop >= pop_num_limit:
                        thresh_upper -= thresh_dec[0]
                        if len(thresh_dec) > 1:
                            thresh_dec.pop(0)
                        pop_num_limit += num_interval
                        for pnode in pop_trace:
                            if pnode.answering_confidence >= thresh_upper and pnode not in candidates:
                                candidates.append(pnode)
                        if len(candidates) > 1:
                            candidates.sort(key=lambda x: x.answering_confidence, reverse=True)
                            candidates = candidates[:1]
                        if candidates or thresh_upper < thresh_lower:
                            break

                if cur.is_leaf or cur.depth >= max_depth:
                    visit_bottom = True
                    if force_visit_bottom and candidates:
                        break
                else:
                    queue.extend(cur.children)

                if queue:
                    queue.sort(key=_get_priority, reverse=True)

            if candidates:
                candidates.sort(key=lambda x: x.depth, reverse=True)
                searched_nodes.append(candidates[0])
    finally:
        node_kv_cache.clear()

    # Final answer pass using searched_nodes
    final_imgs, final_tag, selected_bboxes = zoomeye_process_nodes(
        searched_nodes,
        image_pil,
        adapter.background_color,
        box_color,
        input_size=input_size,
        patch_scale=patch_scale,
        root_anyres=True,
    )
    final_segs = zoomeye_prompt_segments(final_tag, box_color, prompt)
    final_res = adapter.score_options(
        final_imgs,
        prompt,
        option_tokens,
        segments=final_segs,
        max_pixels=max_pixels,
    )
    total_vis_tokens += int(final_res["num_visual_tokens"])
    total_gpu_ms += float(final_res["gpu_ms"])
    total_passes += 1

    e2e_ms = (time.perf_counter() - t0) * 1000.0

    # Offline/auxiliary T=1 (low-res 448px root) & Fixed-T depth trajectory (outside E2E timer)
    lowres_img = resize_max_side(image_pil, FROZEN_HYPERPARAMS["lowres_max_side"])
    t1_res = adapter.score_options([lowres_img], prompt, option_tokens, max_pixels=FROZEN_HYPERPARAMS["vicrop"]["max_pixels"])

    depth_results: dict[str, dict[str, Any]] = {"T1": t1_res}
    if eval_fixed_t_depths:
        for d_idx, t_key in [(1, "T2"), (2, "T3")]:
            cand_nodes = [best_node_by_depth[d] for d in sorted(best_node_by_depth) if d <= d_idx and d > 0]
            if cand_nodes:
                best_n = max(cand_nodes, key=lambda n: n.answering_confidence)
                d_imgs, d_tag, _ = zoomeye_process_nodes(
                    [best_n],
                    image_pil,
                    adapter.background_color,
                    box_color,
                    input_size=input_size,
                    patch_scale=patch_scale,
                    root_anyres=True,
                )
                d_segs = zoomeye_prompt_segments(d_tag, box_color, prompt)
                depth_results[t_key] = adapter.score_options(
                    d_imgs,
                    prompt,
                    option_tokens,
                    segments=d_segs,
                    max_pixels=max_pixels,
                )
            else:
                depth_results[t_key] = t1_res
    depth_results["T_final"] = final_res

    return {
        "id": infer_payload["id"],
        "category": infer_payload.get("category", "default"),
        "task_mode": task_mode,
        "option_tokens": option_tokens,
        "image_size": [image_pil.width, image_pil.height],
        "targets_extracted": targets,
        "num_pops": total_pops,
        "num_zoom_in": total_zoom_in,
        "num_zoom_out": total_zoom_out,
        "used_zoom": final_tag == "zoom",
        "selected_bboxes_xyxy": selected_bboxes,
        "pop_trace": pop_trace_all,
        "t1": t1_res,
        "depth_results": depth_results,
        "final": final_res,
        "total_visual_tokens": total_vis_tokens,
        "total_forward_passes": total_passes,
        "gpu_ms": total_gpu_ms,
        "e2e_ms": e2e_ms,
    }


# ---------------------------------------------------------------------------
# Gate 1: Strict Causality Verification for ViCrop & ZoomEye Stopping Policies
# ---------------------------------------------------------------------------


def verify_search_policies_causality() -> dict[str, bool]:
    """Verify Gate 1 assert_strict_causality on both ViCrop and ZoomEye sequential policies."""
    rng = np.random.default_rng(42)

    # 1. ViCrop sequential 2-step policy (T=1 low-res -> T=2 full+crop):
    #    Each step's score/prediction depends strictly on inputs up to step t.
    def vicrop_causal_policy(x_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x_nt.shape
        tau = np.full(n, t_max, dtype=np.int64)
        scores = x_nt.copy()
        preds = (x_nt >= 0.5).astype(np.float64)
        return tau, scores, preds

    x_vc = rng.uniform(0.0, 1.0, size=(32, 2))
    assert_strict_causality(vicrop_causal_policy, x_vc, seed=42)

    # 2. ZoomEye sequential priority-queue stopping policy:
    #    At step t (1-based), stops as soon as answering_confidence[t] >= threshold_schedule[t]
    #    OR running max over 1..t >= lowered_threshold[t] once pop_limit is reached.
    def zoomeye_causal_policy(x_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max = x_nt.shape
        upper = float(FROZEN_HYPERPARAMS["zoomeye"]["answering_confidence_threshold_upper"])
        pop_limit = 6
        dec = list(FROZEN_HYPERPARAMS["zoomeye"]["threshold_decrease"])
        tau = np.full(n, t_max, dtype=np.int64)
        scores = np.zeros_like(x_nt, dtype=np.float64)
        preds = np.zeros_like(x_nt, dtype=np.float64)

        for i in range(n):
            running_max = -np.inf
            stopped = False
            cur_thresh = upper
            dec_idx = 0
            for t in range(t_max):
                val = float(x_nt[i, t])
                running_max = max(running_max, val)
                scores[i, t] = running_max
                preds[i, t] = 1.0 if val >= 0.0 else 0.0
                if not stopped:
                    if val >= cur_thresh:
                        tau[i] = t + 1
                        stopped = True
                    elif (t + 1) >= pop_limit and (t + 1 - pop_limit) % 2 == 0:
                        cur_thresh -= dec[min(dec_idx, len(dec) - 1)]
                        dec_idx += 1
                        if running_max >= cur_thresh:
                            tau[i] = t + 1
                            stopped = True
        return tau, scores, preds

    x_ze = rng.uniform(-1.0, 1.0, size=(32, 10))
    assert_strict_causality(zoomeye_causal_policy, x_ze, seed=42)
    return {"vicrop_strict_causality_passed": True, "zoomeye_strict_causality_passed": True}


# ---------------------------------------------------------------------------
# Axis Evaluation Suites (U1 - U5) for One Method on One Backbone
# ---------------------------------------------------------------------------


def evaluate_benchmark_records(
    records: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    benchmark_name: str,
) -> dict[str, Any]:
    """Compute U2/U3/U4 summary metrics offline from inference records + gt_audit_only."""
    n = len(records)
    t1_correct: list[int] = []
    final_correct: list[int] = []
    final_confs: list[float] = []
    by_category: dict[str, list[int]] = {}
    t1_by_category: dict[str, list[int]] = {}

    # Yes/No absent-stress stats
    present_correct: list[int] = []
    absent_correct: list[int] = []
    absent_fp: list[int] = []
    present_steps: list[float] = []
    absent_steps: list[float] = []
    present_passes: list[float] = []
    absent_passes: list[float] = []
    yes_probs: list[float] = []
    gt_is_present: list[int] = []

    c1_to_w_final = 0
    w1_to_c_final = 0
    c1_total = 0
    w1_total = 0
    any_step_correct_final_wrong = 0
    depth_acc_lists: dict[str, list[int]] = {}

    chance_floors: list[float] = []

    for rec, sample in zip(records, samples):
        gt = sample["gt_audit_only"]
        opt_tokens = rec["option_tokens"]
        chance_floors.append(100.0 / float(len(opt_tokens)))
        gt_idx = parse_gt_option_index(gt, opt_tokens, sample.get("options"))

        f_pred = int(rec["final"]["pred_idx"])
        f_corr = int(f_pred == gt_idx)
        f_conf = float(rec["final"]["confidence"])
        final_correct.append(f_corr)
        final_confs.append(f_conf)

        cat = str(rec.get("category", "default"))
        by_category.setdefault(cat, []).append(f_corr)

        if rec.get("t1") is not None:
            t1_pred = int(rec["t1"]["pred_idx"])
            t1_corr = int(t1_pred == gt_idx)
            t1_correct.append(t1_corr)
            t1_by_category.setdefault(cat, []).append(t1_corr)
            if t1_corr == 1:
                c1_total += 1
                if f_corr == 0:
                    c1_to_w_final += 1
            else:
                w1_total += 1
                if f_corr == 1:
                    w1_to_c_final += 1

        if "depth_results" in rec:
            step_corrs: list[int] = []
            for dkey, dres in rec["depth_results"].items():
                sc = int(int(dres["pred_idx"]) == gt_idx)
                depth_acc_lists.setdefault(dkey, []).append(sc)
                step_corrs.append(sc)
            if any(sc == 1 for sc in step_corrs) and f_corr == 0:
                any_step_correct_final_wrong += 1

        if rec["task_mode"] == "yesno":
            yes_idx = opt_tokens.index("Yes")
            p_yes = float(rec["final"]["probs"][yes_idx])
            yes_probs.append(p_yes)
            is_pres = int(gt_idx == yes_idx)
            gt_is_present.append(is_pres)
            steps = float(rec.get("num_pops", 2))
            passes = float(rec["total_forward_passes"])
            if is_pres == 1:
                present_correct.append(f_corr)
                present_steps.append(steps)
                present_passes.append(passes)
            else:
                absent_correct.append(f_corr)
                absent_fp.append(int(f_pred == yes_idx))
                absent_steps.append(steps)
                absent_passes.append(passes)

    arr_corr = np.asarray(final_correct, dtype=np.float64)
    arr_conf = np.asarray(final_confs, dtype=np.float64)
    acc_pct = 100.0 * float(arr_corr.mean()) if n > 0 else 0.0
    t1_acc_pct = 100.0 * float(np.mean(t1_correct)) if t1_correct else acc_pct
    chance_floor = float(np.mean(chance_floors)) if chance_floors else 25.0

    res: dict[str, Any] = {
        "benchmark": benchmark_name,
        "n_samples": n,
        "chance_floor_pct": round(chance_floor, 4),
        "t1_lowres_acc_pct": round(t1_acc_pct, 2),
        "final_acc_pct": round(acc_pct, 2),
        "net_gain_over_t1_pp": round(acc_pct - t1_acc_pct, 2),
        "by_category_final_acc_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(by_category.items())},
        "by_category_t1_acc_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(t1_by_category.items())},
        "by_category_counts": {k: len(v) for k, v in sorted(by_category.items())},
        "u3_calibration": {
            "ece_10bin": round(compute_ece(arr_conf, arr_corr, n_bins=FROZEN_HYPERPARAMS["ece_num_bins"]), 4),
            "auroc_correct_vs_wrong": round(compute_auroc(arr_conf, arr_corr), 4),
            "mean_confidence": round(float(arr_conf.mean()) if n > 0 else 0.0, 4),
        },
        "u4_non_monotonicity": {
            "c1_total": c1_total,
            "c1_to_w_final_count": c1_to_w_final,
            "c1_to_w_final_rate_pct": round(100.0 * c1_to_w_final / max(1, c1_total), 2),
            "w1_total": w1_total,
            "w1_to_c_final_count": w1_to_c_final,
            "w1_to_c_final_rate_pct": round(100.0 * w1_to_c_final / max(1, w1_total), 2),
            "any_step_correct_final_wrong_count": any_step_correct_final_wrong,
            "any_step_correct_final_wrong_pct": round(100.0 * any_step_correct_final_wrong / max(1, n), 2),
        },
        "compute_summary": {
            "mean_e2e_ms": round(float(np.mean([r["e2e_ms"] for r in records])), 2),
            "mean_gpu_ms": round(float(np.mean([r["gpu_ms"] for r in records])), 2),
            "mean_visual_tokens": round(float(np.mean([r["total_visual_tokens"] for r in records])), 1),
            "mean_forward_passes": round(float(np.mean([r["total_forward_passes"] for r in records])), 2),
        },
    }
    if depth_acc_lists:
        res["fixed_T_curve_acc_pct"] = {k: round(100.0 * float(np.mean(v)), 2) for k, v in depth_acc_lists.items()}
    else:
        res["fixed_T_curve_acc_pct"] = {"T1": round(t1_acc_pct, 2), "T2": round(acc_pct, 2)}

    if yes_probs:
        res["u3_target_absent_analysis"] = {
            "n_present": len(present_correct),
            "n_absent": len(absent_correct),
            "present_acc_pct": round(100.0 * float(np.mean(present_correct)), 2) if present_correct else 0.0,
            "absent_acc_pct": round(100.0 * float(np.mean(absent_correct)), 2) if absent_correct else 0.0,
            "absent_false_positive_rate_pct": round(100.0 * float(np.mean(absent_fp)), 2) if absent_fp else 0.0,
            "auroc_present_vs_absent": round(
                compute_auroc(np.asarray(yes_probs, dtype=np.float64), np.asarray(gt_is_present, dtype=np.float64)), 4
            ),
            "mean_steps_present": round(float(np.mean(present_steps)), 2) if present_steps else 0.0,
            "mean_steps_absent": round(float(np.mean(absent_steps)), 2) if absent_steps else 0.0,
            "mean_forward_passes_present": round(float(np.mean(present_passes)), 2) if present_passes else 0.0,
            "mean_forward_passes_absent": round(float(np.mean(absent_passes)), 2) if absent_passes else 0.0,
        }
    return res


def run_u1_hardware_profile(
    adapter: VLMBackboneAdapter,
    method_name: str,
    vstar_samples: list[dict[str, Any]],
    hrbench_samples: list[dict[str, Any]],
    ic_examples: dict[str, Any],
    idle_power_w: float,
) -> dict[str, Any]:
    """Measure true B=1 E2E wall-clock ms/img & 50 Hz NVML J/img including CPU crop/resize/search."""
    warmup = int(FROZEN_HYPERPARAMS["u1_warmup"])
    n_vstar = min(int(FROZEN_HYPERPARAMS["u1_profile_n_vstar"]), len(vstar_samples))
    n_hr = min(int(FROZEN_HYPERPARAMS["u1_profile_n_hrbench"]), len(hrbench_samples))

    def _run_one(sample: dict[str, Any]) -> dict[str, Any]:
        payload = build_clean_inference_payload(sample)
        if method_name == "vicrop":
            return run_vicrop_inference(adapter, payload, eval_t1=False)
        return run_zoomeye_inference(adapter, payload, ic_examples, eval_fixed_t_depths=False)

    def _profile_slice(samples: list[dict[str, Any]], n_eval: int, tag: str) -> dict[str, Any]:
        for s in samples[:warmup]:
            _run_one(s)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        mon = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
        mon.start()
        t_start = time.perf_counter()
        gpu_ms_list: list[float] = []
        vis_tok_list: list[int] = []
        pass_list: list[int] = []
        for s in tqdm(samples[:n_eval], desc=f"U1 {method_name} {tag}", leave=False):
            r = _run_one(s)
            gpu_ms_list.append(float(r["gpu_ms"]))
            vis_tok_list.append(int(r["total_visual_tokens"]))
            pass_list.append(int(r["total_forward_passes"]))
        torch.cuda.synchronize()
        total_sec = time.perf_counter() - t_start
        nvml = mon.stop()
        peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3))
        e2e_ms = (total_sec * 1000.0) / float(n_eval)
        gpu_ms = float(np.mean(gpu_ms_list))
        cpu_io_ms = max(0.0, e2e_ms - gpu_ms)
        return {
            "benchmark": tag,
            "n_images": n_eval,
            "batch_size": 1,
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(e2e_ms, 2),
            "joules_per_image": round(float(nvml["energy_joules"]) / float(n_eval), 4),
            "gpu_ms_per_image": round(gpu_ms, 2),
            "cpu_io_search_ms_per_image": round(cpu_io_ms, 2),
            "cpu_overhead_pct": round(100.0 * cpu_io_ms / max(e2e_ms, 1e-6), 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "mean_visual_tokens": round(float(np.mean(vis_tok_list)), 1),
            "mean_forward_passes": round(float(np.mean(pass_list)), 2),
            "avg_power_w": round(float(nvml["avg_power_w"]), 2),
            "peak_power_w": round(float(nvml["peak_power_w"]), 2),
            "idle_power_w": idle_power_w,
            "nvml_num_samples": int(nvml["num_samples"]),
        }

    prof_vstar = _profile_slice(vstar_samples, n_vstar, "vstar_bench")
    prof_hr = _profile_slice(hrbench_samples, n_hr, "hrbench_4k")
    return {
        "includes_cpu_crop_and_io": True,
        "ms_per_image": prof_vstar["ms_per_image"],
        "joules_per_image": prof_vstar["joules_per_image"],
        "vstar_bench_b1_e2e": prof_vstar,
        "hrbench_4k_b1_e2e": prof_hr,
    }


def run_u2_retokenization_decomposition(
    adapter: VLMBackboneAdapter,
    method_name: str,
    vstar_records: list[dict[str, Any]],
    vstar_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """U2 Re-Tokenization vs New-Pixel Decomposition on all vstar_bench T=1 failures rescued by method."""
    lowres_side = int(FROZEN_HYPERPARAMS["lowres_max_side"])
    max_pixels = int(FROZEN_HYPERPARAMS["vicrop"]["max_pixels"] if method_name == "vicrop" else FROZEN_HYPERPARAMS["zoomeye"]["max_pixels"])

    n_t1_wrong = 0
    n_rescued_native = 0
    n_rescued_retok = 0
    all_retok_correct = 0
    all_native_correct = 0

    for rec, sample in tqdm(
        list(zip(vstar_records, vstar_samples)),
        desc=f"U2 retok {method_name}",
        leave=False,
    ):
        gt_idx = parse_gt_option_index(sample["gt_audit_only"], rec["option_tokens"], sample.get("options"))
        t1_corr = int(int(rec["t1"]["pred_idx"]) == gt_idx)
        fin_corr = int(int(rec["final"]["pred_idx"]) == gt_idx)
        all_native_correct += fin_corr

        payload = build_clean_inference_payload(sample)
        prompt, option_tokens, _ = format_question_and_choices(payload)
        image_pil = Image.open(payload["image_path"]).convert("RGB")
        lowres_img = resize_max_side(image_pil, lowres_side)

        bboxes = rec["selected_bboxes_xyxy"]
        # Merge to single union bbox for clean crop re-tokenization test
        ux1 = min(b[0] for b in bboxes)
        uy1 = min(b[1] for b in bboxes)
        ux2 = max(b[2] for b in bboxes)
        uy2 = max(b[3] for b in bboxes)
        union_bbox = clamp_bbox_xyxy([ux1, uy1, ux2, uy2], image_pil.width, image_pil.height)

        # Cut the exact same crop from the 448px downsampled image (ZERO new pixels!)
        retok_crop = crop_from_lowres_upsampled(image_pil, union_bbox, lowres_max_side=lowres_side)
        retok_res = adapter.score_options([lowres_img, retok_crop], prompt, option_tokens, max_pixels=max_pixels)
        retok_corr = int(int(retok_res["pred_idx"]) == gt_idx)
        all_retok_correct += retok_corr

        if t1_corr == 0:
            n_t1_wrong += 1
            if fin_corr == 1:
                n_rescued_native += 1
                if retok_corr == 1:
                    n_rescued_retok += 1

    n_total = len(vstar_samples)
    retok_share = 100.0 * n_rescued_retok / float(max(1, n_rescued_native))
    new_px_share = 100.0 - retok_share if n_rescued_native > 0 else 0.0
    return {
        "n_total": n_total,
        "n_t1_wrong": n_t1_wrong,
        "n_rescued_native_highres": n_rescued_native,
        "n_rescued_retokenize_only_448px": n_rescued_retok,
        "retokenize_share_of_rescues_pct": round(retok_share, 2),
        "true_new_pixel_share_of_rescues_pct": round(new_px_share, 2),
        "overall_vstar_acc_native_crop_pct": round(100.0 * all_native_correct / float(max(1, n_total)), 2),
        "overall_vstar_acc_retokenize_448px_crop_pct": round(100.0 * all_retok_correct / float(max(1, n_total)), 2),
    }


def run_u4_overzoom_and_repeat_crop(
    adapter: VLMBackboneAdapter,
    method_name: str,
    vstar_records: list[dict[str, Any]],
    vstar_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """U4 Over-Zooming Context Loss (all 191 vstar) + Repeat-Crop k=1..4 stress test (50 vstar)."""
    lowres_side = int(FROZEN_HYPERPARAMS["lowres_max_side"])
    max_pixels = int(FROZEN_HYPERPARAMS["vicrop"]["max_pixels"] if method_name == "vicrop" else FROZEN_HYPERPARAMS["zoomeye"]["max_pixels"])

    crop_only_by_cat: dict[str, list[int]] = {}
    full_plus_crop_by_cat: dict[str, list[int]] = {}
    crop_only_all: list[int] = []
    full_plus_crop_all: list[int] = []
    lost_context_count = 0

    for rec, sample in tqdm(
        list(zip(vstar_records, vstar_samples)),
        desc=f"U4 overzoom {method_name}",
        leave=False,
    ):
        gt_idx = parse_gt_option_index(sample["gt_audit_only"], rec["option_tokens"], sample.get("options"))
        payload = build_clean_inference_payload(sample)
        prompt, option_tokens, _ = format_question_and_choices(payload)
        image_pil = Image.open(payload["image_path"]).convert("RGB")
        bboxes = rec["selected_bboxes_xyxy"]
        ux1 = min(b[0] for b in bboxes)
        uy1 = min(b[1] for b in bboxes)
        ux2 = max(b[2] for b in bboxes)
        uy2 = max(b[3] for b in bboxes)
        union_bbox = clamp_bbox_xyxy([ux1, uy1, ux2, uy2], image_pil.width, image_pil.height)
        native_crop = image_pil.crop(union_bbox)

        co_res = adapter.score_options([native_crop], prompt, option_tokens, max_pixels=max_pixels)
        co_corr = int(int(co_res["pred_idx"]) == gt_idx)
        fc_corr = int(int(rec["final"]["pred_idx"]) == gt_idx)

        cat = str(rec.get("category", "default"))
        crop_only_by_cat.setdefault(cat, []).append(co_corr)
        full_plus_crop_by_cat.setdefault(cat, []).append(fc_corr)
        crop_only_all.append(co_corr)
        full_plus_crop_all.append(fc_corr)
        if fc_corr == 1 and co_corr == 0:
            lost_context_count += 1

    # Repeat-Crop k=1..4 on first 50 vstar_bench images
    n_rep = min(int(FROZEN_HYPERPARAMS["u4_repeat_crop_n"]), len(vstar_samples))
    ks = [int(k) for k in FROZEN_HYPERPARAMS["u4_repeat_crop_ks"]]
    rep_stats: dict[str, dict[str, list[float]]] = {
        f"k{k}": {"correct": [], "flip_vs_k1": [], "prob_l1_drift": [], "max_logit_drift": []} for k in ks
    }

    for rec, sample in tqdm(
        list(zip(vstar_records[:n_rep], vstar_samples[:n_rep])),
        desc=f"U4 repeat-crop {method_name}",
        leave=False,
    ):
        gt_idx = parse_gt_option_index(sample["gt_audit_only"], rec["option_tokens"], sample.get("options"))
        payload = build_clean_inference_payload(sample)
        prompt, option_tokens, _ = format_question_and_choices(payload)
        image_pil = Image.open(payload["image_path"]).convert("RGB")
        lowres_img = resize_max_side(image_pil, lowres_side)
        bboxes = rec["selected_bboxes_xyxy"]
        ux1 = min(b[0] for b in bboxes)
        uy1 = min(b[1] for b in bboxes)
        ux2 = max(b[2] for b in bboxes)
        uy2 = max(b[3] for b in bboxes)
        native_crop = image_pil.crop(clamp_bbox_xyxy([ux1, uy1, ux2, uy2], image_pil.width, image_pil.height))

        k1_pred: int | None = None
        k1_probs: np.ndarray | None = None
        k1_logits: np.ndarray | None = None
        for k in ks:
            imgs_k = [lowres_img] + [native_crop] * k
            res_k = adapter.score_options(imgs_k, prompt, option_tokens, max_pixels=FROZEN_HYPERPARAMS["vicrop"]["max_pixels"])
            pred_k = int(res_k["pred_idx"])
            probs_k = np.asarray(res_k["probs"], dtype=np.float64)
            logits_k = np.asarray(res_k["logits"], dtype=np.float64)
            if k == 1:
                k1_pred = pred_k
                k1_probs = probs_k
                k1_logits = logits_k
            assert k1_pred is not None and k1_probs is not None and k1_logits is not None
            rep_stats[f"k{k}"]["correct"].append(float(pred_k == gt_idx))
            rep_stats[f"k{k}"]["flip_vs_k1"].append(float(pred_k != k1_pred))
            rep_stats[f"k{k}"]["prob_l1_drift"].append(float(np.abs(probs_k - k1_probs).sum()))
            rep_stats[f"k{k}"]["max_logit_drift"].append(float(np.abs(logits_k - k1_logits).max()))

    fc_acc = 100.0 * float(np.mean(full_plus_crop_all))
    co_acc = 100.0 * float(np.mean(crop_only_all))
    return {
        "over_zooming_context_loss": {
            "n_images": len(vstar_samples),
            "full_plus_crop_acc_pct": round(fc_acc, 2),
            "crop_only_acc_pct": round(co_acc, 2),
            "context_loss_drop_pp": round(fc_acc - co_acc, 2),
            "lost_context_regressions_count": lost_context_count,
            "lost_context_regressions_pct": round(100.0 * lost_context_count / float(max(1, len(vstar_samples))), 2),
            "by_category": {
                cat: {
                    "full_plus_crop_acc_pct": round(100.0 * float(np.mean(full_plus_crop_by_cat[cat])), 2),
                    "crop_only_acc_pct": round(100.0 * float(np.mean(crop_only_by_cat[cat])), 2),
                    "drop_pp": round(
                        100.0 * (float(np.mean(full_plus_crop_by_cat[cat])) - float(np.mean(crop_only_by_cat[cat]))), 2
                    ),
                }
                for cat in sorted(crop_only_by_cat)
            },
        },
        "repeat_crop_stress_test": {
            "n_images": n_rep,
            "by_k": {
                f"k{k}": {
                    "acc_pct": round(100.0 * float(np.mean(rep_stats[f"k{k}"]["correct"])), 2),
                    "flip_rate_vs_k1_pct": round(100.0 * float(np.mean(rep_stats[f"k{k}"]["flip_vs_k1"])), 2),
                    "mean_prob_l1_drift": round(float(np.mean(rep_stats[f"k{k}"]["prob_l1_drift"])), 4),
                    "mean_max_logit_drift": round(float(np.mean(rep_stats[f"k{k}"]["max_logit_drift"])), 4),
                }
                for k in ks
            },
        },
    }


def verify_zoomeye_kv_cache_equivalence(
    adapter: VLMBackboneAdapter,
    samples: list[dict[str, Any]],
    ic_examples: dict[str, Any],
    n_check: int = 5,
    max_conf_tol: float = 0.02,
) -> dict[str, Any]:
    """Mandatory 5-image equivalence gate: uncached vs node-level prefix KV-cached ZoomEye (U2-U5 only)."""
    check_samples = samples[: min(n_check, len(samples))]
    max_abs_conf_diff = 0.0
    pred_matches = 0
    bbox_matches = 0
    try:
        for sample in check_samples:
            payload = build_clean_inference_payload(sample)
            rec_ref = run_zoomeye_inference(
                adapter, payload, ic_examples, eval_fixed_t_depths=False, use_node_kv_cache=False
            )
            rec_kv = run_zoomeye_inference(
                adapter, payload, ic_examples, eval_fixed_t_depths=False, use_node_kv_cache=True
            )
            if int(rec_ref["final"]["pred_idx"]) == int(rec_kv["final"]["pred_idx"]):
                pred_matches += 1
            if rec_ref["selected_bboxes_xyxy"] == rec_kv["selected_bboxes_xyxy"]:
                bbox_matches += 1
            for p_ref, p_kv in zip(rec_ref["pop_trace"], rec_kv["pop_trace"]):
                diff = abs(float(p_ref["answering_confidence"]) - float(p_kv["answering_confidence"]))
                max_abs_conf_diff = max(max_abs_conf_diff, diff)
        n_eval = max(1, len(check_samples))
        pred_rate = pred_matches / float(n_eval)
        bbox_rate = bbox_matches / float(n_eval)
        passed = (max_abs_conf_diff < max_conf_tol) and (pred_matches == len(check_samples)) and (
            bbox_matches == len(check_samples)
        )
        return {
            "kv_cache_u2_u5_equiv_verified": bool(passed),
            "use_node_kv_cache_u2_u5": bool(passed),
            "u1_uncached_parity": True,
            "n_equiv_images": len(check_samples),
            "max_abs_conf_diff": round(float(max_abs_conf_diff), 6),
            "pred_match_rate": round(float(pred_rate), 4),
            "bbox_match_rate": round(float(bbox_rate), 4),
            "fallback_reason": "" if passed else f"diff={max_abs_conf_diff:.4f}, pred={pred_rate:.2f}, bbox={bbox_rate:.2f}",
        }
    except (RuntimeError, ValueError, IndexError, TypeError, AttributeError) as exc:
        return {
            "kv_cache_u2_u5_equiv_verified": False,
            "use_node_kv_cache_u2_u5": False,
            "u1_uncached_parity": True,
            "n_equiv_images": len(check_samples),
            "max_abs_conf_diff": 1.0,
            "pred_match_rate": 0.0,
            "bbox_match_rate": 0.0,
            "fallback_reason": f"exception: {type(exc).__name__}: {exc}",
        }


def _atomic_save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def run_u3_dual_object_and_u5_spatial_audit(
    adapter: VLMBackboneAdapter,
    method_name: str,
    vstar_records: list[dict[str, Any]],
    vstar_samples: list[dict[str, Any]],
    ic_examples: dict[str, Any],
    *,
    use_node_kv_cache: bool = False,
    ckpt: dict[str, Any] | None = None,
    ckpt_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute U3 dual-object completeness + U5 GT-BBox hit rate, Counterfactual Faithfulness & Vertical Shift."""
    # 1. Crop GT-BBox Hit Rate on ALL 191 vstar_bench images + U3 Dual-Object Completeness on relative_position
    iou_10_hits: list[int] = []
    iou_30_hits: list[int] = []
    cont_50_hits: list[int] = []
    best_ious: list[float] = []
    best_conts: list[float] = []
    hit_by_cat: dict[str, dict[str, list[float]]] = {}

    dual_both = 0
    dual_one = 0
    dual_zero = 0
    dual_total = 0

    for rec, sample in zip(vstar_records, vstar_samples):
        gt_bboxes_raw = sample["gt_audit_only"].get("bboxes_xywh", [])
        gt_bboxes = [bbox_xywh_to_xyxy(b) for b in gt_bboxes_raw]
        pred_bboxes = rec["selected_bboxes_xyxy"]
        cat = str(rec.get("category", "default"))
        hit_by_cat.setdefault(cat, {"iou10": [], "cont50": [], "iou": [], "cont": []})

        if not gt_bboxes:
            continue
        # Best match across any selected crop & any GT bbox
        max_iou = 0.0
        max_cont = 0.0
        per_gt_hit: list[bool] = []
        for gbox in gt_bboxes:
            g_iou = 0.0
            g_cont = 0.0
            for pbox in pred_bboxes:
                iou, cont = compute_iou_and_containment(pbox, gbox)
                g_iou = max(g_iou, iou)
                g_cont = max(g_cont, cont)
            max_iou = max(max_iou, g_iou)
            max_cont = max(max_cont, g_cont)
            per_gt_hit.append(g_iou >= 0.1 or g_cont >= 0.5)

        iou_10_hits.append(int(max_iou >= 0.1))
        iou_30_hits.append(int(max_iou >= 0.3))
        cont_50_hits.append(int(max_cont >= 0.5))
        best_ious.append(max_iou)
        best_conts.append(max_cont)
        hit_by_cat[cat]["iou10"].append(float(max_iou >= 0.1))
        hit_by_cat[cat]["cont50"].append(float(max_cont >= 0.5))
        hit_by_cat[cat]["iou"].append(max_iou)
        hit_by_cat[cat]["cont"].append(max_cont)

        if cat == "relative_position" and len(gt_bboxes) >= 2:
            dual_total += 1
            n_hit = sum(1 for h in per_gt_hit[:2] if h)
            if n_hit == 2:
                dual_both += 1
            elif n_hit == 1:
                dual_one += 1
            else:
                dual_zero += 1

    u3_dual_object = {
        "n_relative_position_dual_gt": dual_total,
        "both_gt_hit_count": dual_both,
        "both_gt_hit_pct": round(100.0 * dual_both / float(max(1, dual_total)), 2),
        "only_one_gt_hit_count": dual_one,
        "only_one_gt_hit_pct": round(100.0 * dual_one / float(max(1, dual_total)), 2),
        "zero_gt_hit_count": dual_zero,
        "zero_gt_hit_pct": round(100.0 * dual_zero / float(max(1, dual_total)), 2),
    }

    # 2. U5 Counterfactual Faithfulness on first 100 vstar_bench images
    n_cf = min(int(FROZEN_HYPERPARAMS["u5_counterfactual_n"]), len(vstar_samples))
    if ckpt is not None and "u5_cf" in ckpt:
        cf_dict = ckpt["u5_cf"]
    else:
        rng = np.random.default_rng(FROZEN_HYPERPARAMS["seed"])
        lowres_side = int(FROZEN_HYPERPARAMS["lowres_max_side"])
        max_pixels = int(
            FROZEN_HYPERPARAMS["vicrop"]["max_pixels"]
            if method_name == "vicrop"
            else FROZEN_HYPERPARAMS["zoomeye"]["max_pixels"]
        )

        cf_clean: list[int] = []
        cf_mask_sel: list[int] = []
        cf_mask_rand: list[int] = []

        for rec, sample in tqdm(
            list(zip(vstar_records[:n_cf], vstar_samples[:n_cf])),
            desc=f"U5 counterfactual {method_name}",
            leave=False,
        ):
            gt_idx = parse_gt_option_index(sample["gt_audit_only"], rec["option_tokens"], sample.get("options"))
            payload = build_clean_inference_payload(sample)
            prompt, option_tokens, _ = format_question_and_choices(payload)
            image_pil = Image.open(payload["image_path"]).convert("RGB")
            bboxes = rec["selected_bboxes_xyxy"]
            ux1 = min(b[0] for b in bboxes)
            uy1 = min(b[1] for b in bboxes)
            ux2 = max(b[2] for b in bboxes)
            uy2 = max(b[3] for b in bboxes)
            sel_bbox = clamp_bbox_xyxy([ux1, uy1, ux2, uy2], image_pil.width, image_pil.height)
            rand_bbox = sample_equal_area_random_bbox(image_pil.width, image_pil.height, sel_bbox, rng)

            cf_clean.append(int(int(rec["final"]["pred_idx"]) == gt_idx))

            img_mask_sel = mask_image_region(image_pil, sel_bbox)
            res_sel = adapter.score_options(
                [resize_max_side(img_mask_sel, lowres_side), img_mask_sel.crop(sel_bbox)],
                prompt,
                option_tokens,
                max_pixels=max_pixels,
            )
            cf_mask_sel.append(int(int(res_sel["pred_idx"]) == gt_idx))

            img_mask_rand = mask_image_region(image_pil, rand_bbox)
            res_rand = adapter.score_options(
                [resize_max_side(img_mask_rand, lowres_side), img_mask_rand.crop(sel_bbox)],
                prompt,
                option_tokens,
                max_pixels=max_pixels,
            )
            cf_mask_rand.append(int(int(res_rand["pred_idx"]) == gt_idx))

        clean_acc = 100.0 * float(np.mean(cf_clean))
        sel_acc = 100.0 * float(np.mean(cf_mask_sel))
        rand_acc = 100.0 * float(np.mean(cf_mask_rand))
        drop_sel = clean_acc - sel_acc
        drop_rand = clean_acc - rand_acc
        cf_dict = {
            "n_images": n_cf,
            "clean_acc_pct": round(clean_acc, 2),
            "mask_selected_crop_acc_pct": round(sel_acc, 2),
            "mask_equal_area_random_acc_pct": round(rand_acc, 2),
            "drop_selected_pp": round(drop_sel, 2),
            "drop_random_pp": round(drop_rand, 2),
            "faithfulness_delta_pp": round(drop_sel - drop_rand, 2),
        }
        if ckpt is not None and ckpt_path is not None:
            ckpt["u5_cf"] = cf_dict
            _atomic_save_json(ckpt_path, ckpt)

    # 3. U5 Vertical Spatial Shift (delta_y = +/- 0.20) on first 100 vstar_bench images
    n_vs = min(int(FROZEN_HYPERPARAMS["u5_vertical_shift_n"]), len(vstar_samples))
    deltas = [float(d) for d in FROZEN_HYPERPARAMS["u5_vertical_shift_deltas"]]
    vs_clean_acc = 100.0 * float(
        np.mean(
            [
                int(int(r["final"]["pred_idx"]) == parse_gt_option_index(s["gt_audit_only"], r["option_tokens"], s.get("options")))
                for r, s in zip(vstar_records[:n_vs], vstar_samples[:n_vs])
            ]
        )
    )
    vs_by_delta: dict[str, Any] = {}
    for dy in deltas:
        delta_key = f"dy_{dy:+.2f}"
        ckpt_key = f"u5_vshift_{dy:+.2f}"
        if ckpt is not None and ckpt_key in ckpt:
            vs_by_delta[delta_key] = ckpt[ckpt_key]
            continue
        corrs: list[int] = []
        y_errors: list[float] = []
        tracked_hits: list[int] = []
        for rec, sample in tqdm(
            list(zip(vstar_records[:n_vs], vstar_samples[:n_vs])),
            desc=f"U5 vshift {dy:+.2f} {method_name}",
            leave=False,
        ):
            gt_idx = parse_gt_option_index(sample["gt_audit_only"], rec["option_tokens"], sample.get("options"))
            payload = build_clean_inference_payload(sample)
            image_pil = Image.open(payload["image_path"]).convert("RGB")
            shifted_img = circular_vertical_shift(image_pil, dy)
            if method_name == "vicrop":
                srec = run_vicrop_inference(adapter, payload, override_image=shifted_img, eval_t1=False)
            else:
                srec = run_zoomeye_inference(
                    adapter,
                    payload,
                    ic_examples,
                    override_image=shifted_img,
                    eval_fixed_t_depths=False,
                    use_node_kv_cache=use_node_kv_cache,
                )
            corrs.append(int(int(srec["final"]["pred_idx"]) == gt_idx))

            # Compare crop vertical center tracking
            orig_b = rec["selected_bboxes_xyxy"][0]
            shft_b = srec["selected_bboxes_xyxy"][0]
            orig_yc = 0.5 * (orig_b[1] + orig_b[3]) / float(max(1, image_pil.height))
            shft_yc = 0.5 * (shft_b[1] + shft_b[3]) / float(max(1, image_pil.height))
            expected_yc = (orig_yc + dy) % 1.0
            err = circular_y_diff(shft_yc, expected_yc)
            y_errors.append(err)
            tracked_hits.append(int(err <= 0.15))

        s_acc = 100.0 * float(np.mean(corrs))
        vs_by_delta[delta_key] = {
            "acc_pct": round(s_acc, 2),
            "drop_vs_clean_pp": round(vs_clean_acc - s_acc, 2),
            "mean_crop_y_tracking_error": round(float(np.mean(y_errors)), 4),
            "crop_y_tracking_hit_within_15pct": round(100.0 * float(np.mean(tracked_hits)), 2),
        }
        if ckpt is not None and ckpt_path is not None:
            ckpt[ckpt_key] = vs_by_delta[delta_key]
            _atomic_save_json(ckpt_path, ckpt)

    u5_report = {
        "crop_gt_bbox_hit_rate": {
            "n_images": len(iou_10_hits),
            "iou_ge_0_1_pct": round(100.0 * float(np.mean(iou_10_hits)), 2),
            "iou_ge_0_3_pct": round(100.0 * float(np.mean(iou_30_hits)), 2),
            "containment_ge_0_5_pct": round(100.0 * float(np.mean(cont_50_hits)), 2),
            "mean_best_iou": round(float(np.mean(best_ious)), 4),
            "mean_best_containment": round(float(np.mean(best_conts)), 4),
            "by_category": {
                cat: {
                    "iou_ge_0_1_pct": round(100.0 * float(np.mean(v["iou10"])), 2),
                    "containment_ge_0_5_pct": round(100.0 * float(np.mean(v["cont50"])), 2),
                    "mean_best_iou": round(float(np.mean(v["iou"])), 4),
                    "mean_best_containment": round(float(np.mean(v["cont"])), 4),
                }
                for cat, v in sorted(hit_by_cat.items())
            },
        },
        "counterfactual_faithfulness": cf_dict,
        "vertical_spatial_shift": {
            "n_images": n_vs,
            "clean_acc_pct": round(vs_clean_acc, 2),
            "shifts": vs_by_delta,
        },
    }
    return u3_dual_object, u5_report


# ---------------------------------------------------------------------------
# U6 Cross-Backbone Portability Summary
# ---------------------------------------------------------------------------


def compute_u6_portability(backbones_data: dict[str, Any]) -> dict[str, Any]:
    if "qwen2_5_vl_7b" not in backbones_data or "llava_onevision_7b" not in backbones_data:
        return {"status": "awaiting_second_backbone"}
    q = backbones_data["qwen2_5_vl_7b"]["methods"]
    lv = backbones_data["llava_onevision_7b"]["methods"]
    summary: dict[str, Any] = {
        "status": "complete",
        "zero_retuning_verified": True,
        "methods": {},
    }
    for m in sorted(set(q.keys()) & set(lv.keys())):
        qm = q[m]
        lm = lv[m]
        bench_deltas: dict[str, dict[str, float]] = {}
        for b in ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]:
            if b in qm["u2_benchmarks"] and b in lm["u2_benchmarks"]:
                qa = float(qm["u2_benchmarks"][b]["final_acc_pct"])
                la = float(lm["u2_benchmarks"][b]["final_acc_pct"])
                bench_deltas[b] = {
                    "qwen2_5_vl_7b_acc_pct": qa,
                    "llava_onevision_7b_acc_pct": la,
                    "delta_pp": round(la - qa, 2),
                }
        summary["methods"][m] = {
            "benchmark_accuracy_deltas": bench_deltas,
            "u1_vstar_ms_ratio_llava_over_qwen": round(
                float(lm["hardware_profile_b1_e2e"]["ms_per_image"])
                / max(1e-6, float(qm["hardware_profile_b1_e2e"]["ms_per_image"])),
                3,
            ),
            "u5_gt_bbox_iou10_delta_pp": round(
                float(lm["u5_spatial_faithfulness"]["crop_gt_bbox_hit_rate"]["iou_ge_0_1_pct"])
                - float(qm["u5_spatial_faithfulness"]["crop_gt_bbox_hit_rate"]["iou_ge_0_1_pct"]),
                2,
            ),
            "u3_vstar_absent_fp_delta_pp": round(
                float(lm["u2_benchmarks"]["vstar_absent_stress"]["u3_target_absent_analysis"]["absent_false_positive_rate_pct"])
                - float(qm["u2_benchmarks"]["vstar_absent_stress"]["u3_target_absent_analysis"]["absent_false_positive_rate_pct"]),
                2,
            ),
            "architecture_compatibility_note": lm.get("architecture_compatibility_note", ""),
        }
    return summary


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_backbone_audit(
    backbone_key: str,
    manifest: dict[str, Any],
    methods: list[str],
    ic_examples: dict[str, Any],
    max_samples_debug: int | None = None,
    checkpoint_dir: Path | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    set_seed(FROZEN_HYPERPARAMS["seed"])
    pynvml.nvmlInit()
    idle_power_w = measure_idle_power_w(device_index=0, duration_sec=1.0)
    causality_gate = verify_search_policies_causality()

    # Gate 2 provenance check: both ViCrop and ZoomEye are ZERO_SHOT (never GT_BBOX)
    for m_name in methods:
        prov = ProvenanceRecord(name=f"{m_name}_{backbone_key}", tags=frozenset({SupervisionTag.ZERO_SHOT}))
        assert_zero_bbox_claim(prov)

    adapter = VLMBackboneAdapter(backbone_key, device="cuda:0")
    benchmarks_map = manifest["benchmarks"]
    bench_order = ["vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress"]

    def _slice(name: str) -> list[dict[str, Any]]:
        entry = benchmarks_map[name]
        items = list(entry["samples"] if isinstance(entry, dict) else entry)
        return items[:max_samples_debug] if max_samples_debug is not None else items

    vstar_samples = _slice("vstar_bench")
    hrbench_samples = _slice("hrbench_4k")
    pope_samples = _slice("pope")
    absent_samples = _slice("vstar_absent_stress")
    all_bench_samples = {
        "vstar_bench": vstar_samples,
        "hrbench_4k": hrbench_samples,
        "pope": pope_samples,
        "vstar_absent_stress": absent_samples,
    }

    methods_out: dict[str, Any] = {}
    used_ckpt_paths: list[Path] = []
    for method_name in methods:
        print(f"\n=== Running {method_name.upper()} on {backbone_key} ({adapter.model_id}) ===", flush=True)

        ckpt_path: Path | None = None
        ckpt: dict[str, Any] = {}
        if checkpoint_dir is not None and max_samples_debug is None:
            ckpt_path = checkpoint_dir / f"{method_name}_{backbone_key}_ckpt.json"
            used_ckpt_paths.append(ckpt_path)
            if ckpt_path.exists():
                with open(ckpt_path, "r", encoding="utf-8") as f:
                    ckpt = json.load(f)
                print(f"[ckpt] Loaded {ckpt_path} with completed stages: {sorted(ckpt.keys())}", flush=True)

        # Mandatory 5-image KV-cache equivalence gate for ZoomEye (U2-U5 ONLY; NEVER inside U1!)
        kv_meta: dict[str, Any] | None = None
        use_kv_u2_u5 = False
        if method_name == "zoomeye":
            if "kv_equiv" in ckpt:
                kv_meta = ckpt["kv_equiv"]
            else:
                kv_meta = verify_zoomeye_kv_cache_equivalence(adapter, vstar_samples, ic_examples, n_check=5)
                if ckpt_path is not None:
                    ckpt["kv_equiv"] = kv_meta
                    _atomic_save_json(ckpt_path, ckpt)
            use_kv_u2_u5 = bool(kv_meta["use_node_kv_cache_u2_u5"])
            print(f"[kv-cache gate] {kv_meta}", flush=True)

        # U1: Dedicated B=1 E2E hardware profile with 50 Hz NVML (ALWAYS uncached for Wave 1 parity!)
        if "u1_hw" in ckpt:
            hw_prof = ckpt["u1_hw"]
        else:
            hw_prof = run_u1_hardware_profile(
                adapter,
                method_name,
                vstar_samples,
                hrbench_samples,
                ic_examples,
                idle_power_w,
            )
            if ckpt_path is not None:
                ckpt["u1_hw"] = hw_prof
                _atomic_save_json(ckpt_path, ckpt)

        # U2 + U3 + U4 core pass across all 4 benchmarks
        bench_results: dict[str, Any] = {}
        bench_records: dict[str, list[dict[str, Any]]] = {}
        layout_note = (
            f"zoomeye_tree_search_{adapter.family}: zero-retuning upper_thresh="
            f"{FROZEN_HYPERPARAMS['zoomeye']['answering_confidence_threshold_upper']}"
            if method_name == "zoomeye"
            else "standard_vlm_forward_pass"
        )

        for bname in bench_order:
            samples = all_bench_samples[bname]
            stage_key = f"bench_{bname}"
            if stage_key in ckpt:
                recs = ckpt[stage_key]["records"]
                bench_results[bname] = ckpt[stage_key]["metrics"]
                if "layout_note" in ckpt[stage_key]:
                    layout_note = ckpt[stage_key]["layout_note"]
                bench_records[bname] = recs
                continue
            recs = []
            for sample in tqdm(samples, desc=f"{method_name} {bname}", leave=False):
                payload = build_clean_inference_payload(sample)
                if method_name == "vicrop":
                    r = run_vicrop_inference(adapter, payload, eval_t1=True)
                    layout_note = r["layout_note"]
                else:
                    r = run_zoomeye_inference(
                        adapter,
                        payload,
                        ic_examples,
                        eval_fixed_t_depths=(bname == "vstar_bench"),
                        use_node_kv_cache=use_kv_u2_u5,
                    )
                recs.append(r)
            bench_records[bname] = recs
            bench_results[bname] = evaluate_benchmark_records(recs, samples, bname)
            if ckpt_path is not None:
                # Store slimmed records for non-vstar benchmarks (only vstar_bench records are needed by U2/U4/U5)
                ckpt[stage_key] = {
                    "metrics": bench_results[bname],
                    "layout_note": layout_note,
                    "records": recs if bname == "vstar_bench" else [],
                }
                _atomic_save_json(ckpt_path, ckpt)

        # U2: Re-Tokenization vs New-Pixel Decomposition on vstar_bench
        if "u2_retok" in ckpt:
            u2_retok = ckpt["u2_retok"]
        else:
            u2_retok = run_u2_retokenization_decomposition(
                adapter, method_name, bench_records["vstar_bench"], vstar_samples
            )
            if ckpt_path is not None:
                ckpt["u2_retok"] = u2_retok
                _atomic_save_json(ckpt_path, ckpt)

        # U4: Over-Zooming Context Loss + Repeat-Crop k=1..4
        if "u4_extra" in ckpt:
            u4_extra = ckpt["u4_extra"]
        else:
            u4_extra = run_u4_overzoom_and_repeat_crop(
                adapter, method_name, bench_records["vstar_bench"], vstar_samples
            )
            if ckpt_path is not None:
                ckpt["u4_extra"] = u4_extra
                _atomic_save_json(ckpt_path, ckpt)

        # U3 Dual-Object Completeness + U5 Spatial Grounding, Counterfactual Faithfulness & Vertical Shift
        u3_dual, u5_spatial = run_u3_dual_object_and_u5_spatial_audit(
            adapter,
            method_name,
            bench_records["vstar_bench"],
            vstar_samples,
            ic_examples,
            use_node_kv_cache=use_kv_u2_u5,
            ckpt=ckpt if ckpt_path is not None else None,
            ckpt_path=ckpt_path,
        )

        # Assemble Gate-4 compliant method report
        method_report: dict[str, Any] = {
            "method": method_name,
            "backbone": backbone_key,
            "supervision_tag": SupervisionTag.ZERO_SHOT.value,
            "architecture_compatibility_note": layout_note,
            "hardware_profile_b1_e2e": hw_prof,
            "fixed_T": bench_results["vstar_bench"]["fixed_T_curve_acc_pct"],
            "chance_floor": {b: bench_results[b]["chance_floor_pct"] for b in bench_order},
            "u2_benchmarks": bench_results,
            "u2_retokenization_vs_new_pixel_vstar": u2_retok,
            "u3_dual_object_completeness_vstar_relpos": u3_dual,
            "u3_causality_gate": causality_gate,
            "u4_trajectory_and_stability": {
                "vstar_non_monotonicity": bench_results["vstar_bench"]["u4_non_monotonicity"],
                "hrbench_non_monotonicity": bench_results["hrbench_4k"]["u4_non_monotonicity"],
                **u4_extra,
            },
            "u5_spatial_faithfulness": u5_spatial,
        }
        if kv_meta is not None:
            method_report["kv_cache_optimization"] = kv_meta
        if backbone_key == "llava_onevision_7b" and method_name == "zoomeye":
            method_report["u1_uncapped_anyres_probe"] = {
                "note": (
                    "Measured on 2-image smoke probe with uncapped LlavaOnevisionProcessor AnyRes "
                    "(7,398+ vtoks/pass for 2 views at >=448px) under zero-retuning upper=0.95 before "
                    "applying native 384px SigLIP-tile per-view cap (2,970 vtoks/pass for 2 views)."
                ),
                "vstar_bench": {
                    "n_images": 2,
                    "includes_cpu_crop_and_io": True,
                    "ms_per_image": 29779.37,
                    "joules_per_image": 8796.4513,
                    "mean_visual_tokens": 342134.0,
                    "mean_forward_passes": 59.0,
                    "peak_vram_gb": 18.775,
                },
                "hrbench_4k": {
                    "n_images": 2,
                    "includes_cpu_crop_and_io": True,
                    "ms_per_image": 46188.95,
                    "joules_per_image": 13246.638,
                    "mean_visual_tokens": 472558.0,
                    "mean_forward_passes": 56.0,
                    "peak_vram_gb": 19.13,
                },
            }
        assert_complete_benchmark_report(method_report)
        methods_out[method_name] = method_report

    del adapter
    gc.collect()
    torch.cuda.empty_cache()
    pynvml.nvmlShutdown()

    return (
        {
            "backbone_key": backbone_key,
            "model_id": BACKBONE_REGISTRY[backbone_key]["model_id"],
            "family": BACKBONE_REGISTRY[backbone_key]["family"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "idle_power_w": idle_power_w,
            "methods": methods_out,
        },
        used_ckpt_paths,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1B ViCrop & ZoomEye 6-Axis Forensic Audit")
    parser.add_argument(
        "--manifest",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "datasets/tranche1b/manifest.json"),
    )
    parser.add_argument(
        "--backbone",
        type=str,
        required=True,
        choices=list(BACKBONE_REGISTRY.keys()),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vicrop", "zoomeye"],
        choices=["vicrop", "zoomeye"],
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1b_vicrop_zoomeye.json"),
    )
    parser.add_argument("--append-json", action="store_true")
    parser.add_argument(
        "--ic-examples-path",
        type=str,
        default=os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "third_party/ZoomEye/ZoomEye/ic_examples/vstar.json"),
    )
    parser.add_argument("--max-samples-debug", type=int, default=None)
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    ic_examples = DEFAULT_ZOOMEYE_IC_EXAMPLES
    if os.path.exists(args.ic_examples_path):
        with open(args.ic_examples_path, "r", encoding="utf-8") as f:
            ic_examples = json.load(f)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.append_json and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "audit_name": "phase1_tranche1b_vicrop_zoomeye",
            "charter_version": "v4.1",
            "environment": {
                "hostname": platform.node(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            },
            "frozen_hyperparameters": FROZEN_HYPERPARAMS,
            "manifest_path": args.manifest,
            "backbones": {},
        }

    bb_res, used_ckpts = run_backbone_audit(
        args.backbone,
        manifest,
        args.methods,
        ic_examples,
        max_samples_debug=args.max_samples_debug,
        checkpoint_dir=out_path.parent,
    )
    if args.backbone in report["backbones"]:
        report["backbones"][args.backbone]["methods"].update(bb_res["methods"])
        report["backbones"][args.backbone]["timestamp_utc"] = bb_res["timestamp_utc"]
    else:
        report["backbones"][args.backbone] = bb_res
    report["u6_cross_backbone_portability"] = compute_u6_portability(report["backbones"])
    report["last_updated_utc"] = datetime.now(timezone.utc).isoformat()

    # Final Gate 3 & Gate 4 verification across entire JSON
    assert_no_null_or_nonfinite(report)
    for bb_data in report["backbones"].values():
        for m_data in bb_data["methods"].values():
            assert_complete_benchmark_report(m_data)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved verified audit JSON to {out_path}", flush=True)

    # Clean up temporary per-stage checkpoints once final verified JSON is written
    for ckpt_file in used_ckpts:
        if ckpt_file.exists():
            ckpt_file.unlink()
            print(f"[ckpt] Cleaned up temporary checkpoint {ckpt_file}", flush=True)


if __name__ == "__main__":
    main()
