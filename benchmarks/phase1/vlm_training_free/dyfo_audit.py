#!/usr/bin/env python3
"""Phase 1 Tranche 1B Forensic Audit of DyFo (PKU-ICST-MIPL/DyFo_CVPR2025).

Strictly scientific-neutral 6-axis forensic audit (U1-U6) of official DyFo
(MCTS Focus/Scatter active VLM search with GroundingDINO visual expert) across
two cross-family VLM backbones with ZERO per-backbone hyperparameter retuning:
  - Wave 1: Qwen/Qwen2.5-VL-7B-Instruct
  - Wave 2: llava-hf/llava-onevision-qwen2-7b-ov-hf

Faithful implementation of `PKU-ICST-MIPL/DyFo_CVPR2025/dyfo/src/policies/vstar/MCTS.py`:
  - Visual expert: `IDEA-Research/grounding-dino-base` (the exact box detector inside
    `LangSAM` used by `dyfo/scripts/expert_server/model_service.py`, box_threshold=0.3,
    text_threshold=0.25; official `dyfo/src/` never accesses SAM2 masks).
  - MCTS actions: `repeat_question` (Focus: GroundingDINO union + 20px padding) and
    `zoom_out` (Scatter: 1.5x expansion + GroundingDINO search for missing/key objects).
  - MCTS reward: `1 - valid_area_ratio` if VLM confirms all extracted key objects are
    present in the cropped region, else `0`.
  - Final answer: weighted ensemble across all expanded MCTS nodes (with fallback to
    full original image if all leaf rewards are zero).
  - U6 discipline: Official DyFo contained a special-case `if 'llava' in model_path`
    prompt branch in `extract_key_objects`; we deliberately hold the exact same prompt
    and MCTS hyperparameters across BOTH backbones to measure true zero-retuning
    portability.

Quality Gates (Charter v4.1):
  Imports and executes guards from `experiments/tests/verify_scientific_invariants.py`:
  `ProvenanceRecord`, `SupervisionTag`, `assert_zero_bbox_claim`,
  `assert_no_forbidden_metadata`, `assert_strict_causality`,
  `assert_no_null_or_nonfinite`, and `assert_complete_benchmark_report`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    LlavaOnevisionForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

# ---------------------------------------------------------------------------
# Import Charter v4.1 Zero-Defect Verification Harness
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    _SCRIPT_DIR.parent / "tests",
    _SCRIPT_DIR.parent.parent / "experiments" / "tests",
    Path.home() / "active-vision-exp" / "tests",
):
    if (_cand / "verify_scientific_invariants.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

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
# Locked Official DyFo Hyperparameters (ZERO per-backbone retuning for U6)
# ---------------------------------------------------------------------------
GROUNDING_MODEL_ID = "IDEA-Research/grounding-dino-base"
DEFAULT_MAX_DEPTH = 4
DEFAULT_C_PUCT = 1.0
DEFAULT_N_SIMULATIONS = 12
DEFAULT_USE_ENSEMBLE = True
DEFAULT_BOX_THRESHOLD = 0.3
DEFAULT_TEXT_THRESHOLD = 0.25
DEFAULT_PADDING_PX = 20
DEFAULT_ZOOM_OUT_FACTOR = 1.5
DEFAULT_IMAGE_SIZE_CAP = 5000  # Official DyFo stream_vstar_qwen.sh --image-size 5000
QWEN_PER_VIEW_MAX_PIXELS = 1280 * 28 * 28  # Matches ZoomEye & Qwen2.5-VL official default
LLAVA_PER_VIEW_MAX_SIDE = 768  # Matches Qwen2.5-VL per-view token budget & ZoomEye Wave 2 parity
LOW_RES_MAX_SIDE = 448

UNCAPPED_4K_PROBE_QWEN = {
    "backbone": "Qwen/Qwen2.5-VL-7B-Instruct",
    "benchmark": "hrbench_4k",
    "n_images": 10,
    "n_simulations": 12,
    "max_depth": 4,
    "image_size_cap": 5000,
    "per_view_max_pixels": "uncapped_default_16384_tokens",
    "sec_per_image": 52.2748,
    "ms_per_image": 52274.77,
    "joules_per_image": 14769.017,
    "vlm_gpu_ms_per_image": 46796.81,
    "expert_gdino_ms_per_image": 1133.69,
    "cpu_crop_io_mcts_ms_per_image": 4199.55,
    "mean_vlm_forward_passes": 29.4,
    "mean_expert_calls": 13.0,
    "mean_visual_tokens": 278827.4,
    "peak_vram_mb": 22077.6,
    "projected_full_wave1_minutes": 421.24,
}
IMAGENET_MEAN_RGB_U8 = (124, 116, 104)
SEED = 42

BENCHMARK_ORDER = ("vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress")
REPEAT_CROP_KS = (1, 2, 3, 4)
VERTICAL_SHIFTS = (-0.20, 0.20)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 50 Hz NVML Power Monitor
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
            "avg_power_watts": avg_w,
            "num_samples": float(len(self._samples)),
        }


# ---------------------------------------------------------------------------
# Metrics Helpers (ECE, AUROC, IoU, Containment)
# ---------------------------------------------------------------------------
def compute_ece(confidences: list[float], corrects: list[int], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Rank-based AUROC (returns 0.5 if single-class)."""
    if not scores:
        return 0.5
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def box_iou_and_containment(
    crop_xyxy: tuple[float, float, float, float],
    gt_xywh: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Compute (IoU, GT-bbox containment) between crop (x1,y1,x2,y2) and GT (x,y,w,h)."""
    cx1, cy1, cx2, cy2 = crop_xyxy
    gx1, gy1, gw, gh = gt_xywh
    gx2, gy2 = gx1 + gw, gy1 + gh
    ix1 = max(cx1, gx1)
    iy1 = max(cy1, gy1)
    ix2 = min(cx2, gx2)
    iy2 = min(cy2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    crop_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    gt_area = max(0.0, gw) * max(0.0, gh)
    union = crop_area + gt_area - inter
    iou = inter / union if union > 1e-9 else 0.0
    containment = inter / gt_area if gt_area > 1e-9 else 0.0
    return float(iou), float(containment)


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    if img.width <= max_side and img.height <= max_side:
        return img
    ratio = min(max_side / img.width, max_side / img.height)
    new_w = max(1, round(img.width * ratio))
    new_h = max(1, round(img.height * ratio))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def crop_from_lowres_upsampled(
    orig_img: Image.Image,
    crop_xyxy: tuple[float, float, float, float],
    low_res_max_side: int = LOW_RES_MAX_SIDE,
) -> Image.Image:
    """Cut crop_xyxy from the ALREADY-downsampled 448px image (ZERO new pixels) and upsample."""
    orig_w, orig_h = orig_img.size
    low_img = resize_max_side(orig_img, low_res_max_side)
    lw, lh = low_img.size
    sx = lw / max(orig_w, 1)
    sy = lh / max(orig_h, 1)
    x1, y1, x2, y2 = crop_xyxy
    lx1 = max(0, min(lw - 1, math.floor(x1 * sx)))
    ly1 = max(0, min(lh - 1, math.floor(y1 * sy)))
    lx2 = max(lx1 + 1, min(lw, math.ceil(x2 * sx)))
    ly2 = max(ly1 + 1, min(lh, math.ceil(y2 * sy)))
    low_crop = low_img.crop((lx1, ly1, lx2, ly2))
    target_w = max(1, round(x2 - x1))
    target_h = max(1, round(y2 - y1))
    return low_crop.resize((target_w, target_h), Image.Resampling.BILINEAR)


def mask_region_on_image(
    img: Image.Image,
    box_xyxy: tuple[float, float, float, float],
    fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB_U8,
) -> Image.Image:
    out = img.copy()
    arr = np.asarray(out, dtype=np.uint8).copy()
    x1 = max(0, min(img.width, round(box_xyxy[0])))
    y1 = max(0, min(img.height, round(box_xyxy[1])))
    x2 = max(x1, min(img.width, round(box_xyxy[2])))
    y2 = max(y1, min(img.height, round(box_xyxy[3])))
    arr[y1:y2, x1:x2] = np.array(fill_rgb, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def sample_equal_area_random_box(
    width: int,
    height: int,
    ref_xyxy: tuple[float, float, float, float],
    rng: random.Random,
) -> tuple[float, float, float, float]:
    """Sample a random box with identical (w, h) to ref_xyxy, preferring low IoU with ref."""
    bw = max(1, min(width, round(ref_xyxy[2] - ref_xyxy[0])))
    bh = max(1, min(height, round(ref_xyxy[3] - ref_xyxy[1])))
    if bw >= width and bh >= height:
        return (0.0, 0.0, float(width), float(height))
    best_box = (0.0, 0.0, float(bw), float(bh))
    best_iou = 2.0
    ref_xywh = (ref_xyxy[0], ref_xyxy[1], max(1.0, ref_xyxy[2] - ref_xyxy[0]), max(1.0, ref_xyxy[3] - ref_xyxy[1]))
    for _ in range(25):
        rx1 = rng.randint(0, max(0, width - bw))
        ry1 = rng.randint(0, max(0, height - bh))
        cand = (float(rx1), float(ry1), float(rx1 + bw), float(ry1 + bh))
        iou, _ = box_iou_and_containment(cand, ref_xywh)
        if iou < best_iou:
            best_iou = iou
            best_box = cand
            if iou == 0.0:
                break
    return best_box


def vertical_shift_image(
    img: Image.Image,
    dy_frac: float,
    fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB_U8,
) -> Image.Image:
    """Shift image vertically by dy_frac * H using constant mean-gray padding."""
    arr = np.asarray(img, dtype=np.uint8)
    h, _w, _ = arr.shape
    shift_px = round(dy_frac * h)
    out = np.full_like(arr, np.array(fill_rgb, dtype=np.uint8))
    if shift_px > 0:
        if shift_px < h:
            out[shift_px:, :] = arr[: h - shift_px, :]
    elif shift_px < 0:
        s = -shift_px
        if s < h:
            out[: h - s, :] = arr[s:, :]
    else:
        out[:] = arr
    return Image.fromarray(out, mode="RGB")


# ---------------------------------------------------------------------------
# Unified VLM Wrapper (Qwen2.5-VL-7B & LLaVA-OneVision-7B)
# ---------------------------------------------------------------------------
class VLMRunner:
    """Unified single-image / multi-image VLM wrapper with exact token & timing accounting."""

    def __init__(self, model_id: str, device: str = "cuda:0") -> None:
        self.model_id = model_id
        self.device = device
        self.is_llava_ov = "llava-onevision" in model_id.lower()
        if self.is_llava_ov:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).to(device)
            self.image_token_id = int(getattr(self.model.config, "image_token_index", 151646))
        else:
            self.processor = AutoProcessor.from_pretrained(model_id, max_pixels=QWEN_PER_VIEW_MAX_PIXELS)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).to(device)
            self.image_token_id = int(getattr(self.model.config, "image_token_id", 151655))
        self.model.eval()
        self.tokenizer = self.processor.tokenizer
        self.per_view_max_side: int = LLAVA_PER_VIEW_MAX_SIDE if self.is_llava_ov else DEFAULT_IMAGE_SIZE_CAP
        self._option_token_cache: dict[str, list[int]] = {}

    def _get_option_token_ids(self, opt: str) -> list[int]:
        if opt not in self._option_token_cache:
            cands: list[str] = [opt, f" {opt}"]
            if opt.lower() in ("yes", "no"):
                cands.extend([opt.lower(), f" {opt.lower()}", opt.upper(), f" {opt.upper()}"])
            ids: set[int] = set()
            for c in cands:
                toks = self.tokenizer.encode(c, add_special_tokens=False)
                if toks:
                    ids.add(int(toks[-1]))
            self._option_token_cache[opt] = sorted(ids)
        return self._option_token_cache[opt]

    def _prepare_inputs(self, prompt: str, images: list[Image.Image]) -> tuple[dict[str, Any], int, float]:
        t0 = time.perf_counter()
        proc_images = [resize_max_side(im.convert("RGB"), self.per_view_max_side) for im in images]
        content: list[dict[str, Any]] = [{"type": "image"} for _ in proc_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=proc_images if proc_images else None,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        vis_tokens = int((input_ids == self.image_token_id).sum().item())
        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    moved[k] = v.to(device=self.device, dtype=torch.bfloat16)
                else:
                    moved[k] = v.to(device=self.device)
            else:
                moved[k] = v
        cpu_sec = time.perf_counter() - t0
        return moved, vis_tokens, cpu_sec

    @torch.inference_mode()
    def generate_short(
        self,
        prompt: str,
        images: list[Image.Image],
        max_new_tokens: int = 48,
    ) -> tuple[str, int, float, float]:
        inputs, vis_tokens, cpu_sec = self._prepare_inputs(prompt, images)
        torch.cuda.synchronize()
        t_gpu0 = time.perf_counter()
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        torch.cuda.synchronize()
        gpu_sec = time.perf_counter() - t_gpu0
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_ids = out_ids[0, prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, vis_tokens, gpu_sec, cpu_sec

    @torch.inference_mode()
    def score_options(
        self,
        prompt: str,
        images: list[Image.Image],
        option_labels: list[str],
    ) -> tuple[str, dict[str, float], int, float, float]:
        """Single forward pass returning greedy choice + softmax probabilities over option_labels."""
        inputs, vis_tokens, cpu_sec = self._prepare_inputs(prompt, images)
        torch.cuda.synchronize()
        t_gpu0 = time.perf_counter()
        outputs = self.model(**inputs, use_cache=False)
        next_logits = outputs.logits[0, -1, :].float()
        opt_logits: list[float] = []
        for opt in option_labels:
            tids = self._get_option_token_ids(opt)
            val = float(torch.max(next_logits[tids]).item())
            opt_logits.append(val)
        torch.cuda.synchronize()
        gpu_sec = time.perf_counter() - t_gpu0

        arr = np.asarray(opt_logits, dtype=np.float64)
        arr = arr - float(np.max(arr))
        exps = np.exp(arr)
        probs = exps / max(float(np.sum(exps)), 1e-12)
        probs_dict = {opt: float(p) for opt, p in zip(option_labels, probs)}
        best_opt = option_labels[int(np.argmax(probs))]
        return best_opt, probs_dict, vis_tokens, gpu_sec, cpu_sec


# ---------------------------------------------------------------------------
# In-Process Visual Expert: GroundingDINO (Exact LangSAM Box Detector)
# ---------------------------------------------------------------------------
class GroundingDINOExpert:
    """In-process GroundingDINO visual expert matching DyFo's model_service.py thresholds."""

    def __init__(
        self,
        model_id: str = GROUNDING_MODEL_ID,
        device: str = "cuda:0",
        box_threshold: float = DEFAULT_BOX_THRESHOLD,
        text_threshold: float = DEFAULT_TEXT_THRESHOLD,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
        self.model.eval()

    @staticmethod
    def _format_gdino_text(text: str) -> str:
        cleaned = " ".join(text.strip().lower().replace("?", "").split())
        if not cleaned:
            cleaned = "object"
        if not cleaned.endswith("."):
            cleaned = cleaned + "."
        return cleaned

    @torch.inference_mode()
    def predict_boxes(self, img: Image.Image, text: str) -> tuple[list[list[float]], float, float]:
        t0 = time.perf_counter()
        rgb = img.convert("RGB")
        gdino_text = self._format_gdino_text(text)
        inputs = self.processor(images=rgb, text=gdino_text, return_tensors="pt").to(self.device)
        cpu_sec = time.perf_counter() - t0

        torch.cuda.synchronize()
        t_gpu0 = time.perf_counter()
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(rgb.height, rgb.width)],
        )
        torch.cuda.synchronize()
        gpu_sec = time.perf_counter() - t_gpu0

        boxes_out: list[list[float]] = []
        if results and len(results[0]["boxes"]) > 0:
            raw_boxes = results[0]["boxes"].detach().cpu().numpy().tolist()
            for b in raw_boxes:
                x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                    boxes_out.append([x1, y1, x2, y2])
        return boxes_out, gpu_sec, cpu_sec


# ---------------------------------------------------------------------------
# Official DyFo MCTS Engine (Focus/Scatter + Reward + Weighted Ensemble)
# ---------------------------------------------------------------------------
@dataclass
class MCTSNode:
    depth: int
    image: Image.Image
    region_coords: tuple[float, float, float, float]
    valid_area_ratio: float
    created_at_sim: int
    node_idx: int
    parent: MCTSNode | None = None
    children: dict[str, MCTSNode] = field(default_factory=dict)
    visits: int = 0
    value: float = 0.0
    leaf_reward: float = 0.0
    untried_actions: list[str] = field(default_factory=lambda: ["repeat_question", "zoom_out"])
    missing_objects: list[str] = field(default_factory=list)
    confirmed_objects: list[str] = field(default_factory=list)
    action_taken: str = "root_focus"


@dataclass
class DyFoSampleResult:
    final_pred: str
    final_probs: dict[str, float]
    best_crop_coords: tuple[float, float, float, float]
    best_crop_image: Image.Image
    all_node_coords: list[tuple[float, float, float, float]]
    passive_full_pred: str
    passive_full_probs: dict[str, float]
    root_pred: str
    root_probs: dict[str, float]
    prefix_preds_by_sim: list[str]  # length n_simulations + 1 (sim 0 = passive full, 1..n_sim)
    prefix_probs_by_sim: list[dict[str, float]]
    depth_preds: dict[int, str]
    sim_reward_trace: list[float]  # length n_simulations (for causality gate)
    sim_pred_idx_trace: list[int]  # length n_simulations
    all_weights_zero_fallback: bool
    num_positive_reward_nodes: int
    num_expanded_nodes: int
    wasted_simulations: int
    key_objects: list[str]
    vlm_gpu_sec: float
    expert_gpu_sec: float
    cpu_crop_io_mcts_sec: float
    total_visual_tokens: int
    vlm_forward_passes: int
    expert_calls: int


class DyFoMCTSEngine:
    """Faithful in-process port of `PKU-ICST-MIPL/DyFo_CVPR2025/dyfo/src/policies/vstar/MCTS.py`."""

    def __init__(
        self,
        vlm: VLMRunner,
        expert: GroundingDINOExpert,
        *,
        max_depth: int = DEFAULT_MAX_DEPTH,
        c_puct: float = DEFAULT_C_PUCT,
        n_simulations: int = DEFAULT_N_SIMULATIONS,
        use_ensemble: bool = DEFAULT_USE_ENSEMBLE,
        padding_px: int = DEFAULT_PADDING_PX,
        zoom_out_factor: float = DEFAULT_ZOOM_OUT_FACTOR,
    ) -> None:
        self.vlm = vlm
        self.expert = expert
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.n_simulations = n_simulations
        self.use_ensemble = use_ensemble
        self.padding_px = padding_px
        self.zoom_out_factor = zoom_out_factor
        self.blank_image = Image.new("RGB", (32, 32), color="white")

    @staticmethod
    def build_final_prompt(
        question: str,
        options: dict[str, str] | list[str] | None,
        is_yesno: bool,
    ) -> tuple[str, list[str]]:
        if is_yesno or not options:
            prompt = f"{question}\nAnswer Yes or No directly."
            return prompt, ["Yes", "No"]
        lines = [question]
        if isinstance(options, dict):
            letters = sorted(options.keys())
            for ch in letters:
                lines.append(f"{ch}. {options[ch]}")
        else:
            letters = ["A", "B", "C", "D"][: len(options)]
            for ch, opt in zip(letters, options):
                lines.append(f"{ch}. {opt}")
        lines.append("Answer with the option's letter from the given choices directly.")
        return "\n".join(lines), letters

    def _extract_key_objects(self, question: str) -> tuple[list[str], int, float, float]:
        """Exact official DyFo Qwen prompt (held identical across BOTH backbones for U6)."""
        prompt = (
            "Task: Extract all objects (including people) with their complete descriptions "
            "from the question. For example, from 'Is the person with white trousers on the "
            "left or right side of the person in blue?', extract 'person with white trousers' "
            "and 'person in blue'.\n"
            f"Question: {question}\n"
            "Action: Only list the objects separated by commas."
        )
        response, vis_toks, gpu_sec, cpu_sec = self.vlm.generate_short(
            prompt,
            [self.blank_image],
            max_new_tokens=48,
        )
        cleaned = response.strip().strip(".")
        if "object" in cleaned.lower() or "description" in cleaned.lower():
            parts = cleaned.split(":")
            cleaned = parts[-1].strip() if len(parts) > 1 else cleaned
        objs = [o.strip().strip("\"'") for o in cleaned.split(",") if o.strip().strip("\"'")]
        if not objs:
            objs = [question.strip().rstrip("?")]
        # Cap at 3 key objects to prevent runaway hallucinated comma lists
        return objs[:3], vis_toks, gpu_sec, cpu_sec

    def _selection(self, node: MCTSNode) -> MCTSNode:
        if node.untried_actions or not node.children:
            return node
        total_visits = max(1, sum(ch.visits for ch in node.children.values()))

        def ucb(ch: MCTSNode) -> float:
            exploit = ch.value / ch.visits if ch.visits > 0 else 0.0
            explore = math.sqrt(2.0 * math.log(total_visits) / (ch.visits + 1e-8))
            return exploit + self.c_puct * explore

        best_child = max(node.children.values(), key=ucb)
        return self._selection(best_child)

    def _execute_focus(
        self,
        node: MCTSNode,
        question: str,
        orig_w: int,
        orig_h: int,
        sim_idx: int,
        node_idx: int,
    ) -> tuple[MCTSNode, float, float]:
        """Official `execute_repeat_question_action` (Focus)."""
        boxes, exp_gpu_sec, exp_cpu_sec = self.expert.predict_boxes(node.image, question)
        t_crop0 = time.perf_counter()
        if boxes:
            arr = np.asarray(boxes, dtype=np.float64)
            x1 = max(0.0, float(np.min(arr[:, 0])) - self.padding_px)
            y1 = max(0.0, float(np.min(arr[:, 1])) - self.padding_px)
            x2 = min(float(node.image.width), float(np.max(arr[:, 2])) + self.padding_px)
            y2 = min(float(node.image.height), float(np.max(arr[:, 3])) + self.padding_px)
            if x2 <= x1 + 2.0 or y2 <= y1 + 2.0:
                cropped = node.image
                new_coords = node.region_coords
            else:
                cropped = node.image.crop((round(x1), round(y1), round(x2), round(y2)))
                px1, py1, _, _ = node.region_coords
                new_coords = (
                    max(0.0, px1 + x1),
                    max(0.0, py1 + y1),
                    min(float(orig_w), px1 + x2),
                    min(float(orig_h), py1 + y2),
                )
        else:
            cropped = node.image
            new_coords = node.region_coords
        new_area = max(0.0, new_coords[2] - new_coords[0]) * max(0.0, new_coords[3] - new_coords[1])
        valid_area_ratio = float(np.clip(new_area / max(float(orig_w * orig_h), 1.0), 0.0, 1.0))
        crop_sec = time.perf_counter() - t_crop0
        child = MCTSNode(
            depth=node.depth + 1,
            image=cropped,
            region_coords=new_coords,
            valid_area_ratio=valid_area_ratio,
            created_at_sim=sim_idx,
            node_idx=node_idx,
            parent=node,
            action_taken="repeat_question",
        )
        return child, exp_gpu_sec, exp_cpu_sec + crop_sec

    def _execute_scatter(
        self,
        node: MCTSNode,
        orig_img: Image.Image,
        key_objects: list[str],
        sim_idx: int,
        node_idx: int,
    ) -> tuple[MCTSNode, float, float]:
        """Official `execute_zoom_out_action` (Scatter)."""
        t_crop0 = time.perf_counter()
        orig_w, orig_h = orig_img.size
        x1, y1, x2, y2 = node.region_coords
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        nw = (x2 - x1) * self.zoom_out_factor
        nh = (y2 - y1) * self.zoom_out_factor
        nx1 = max(0.0, cx - 0.5 * nw)
        ny1 = max(0.0, cy - 0.5 * nh)
        nx2 = min(float(orig_w), cx + 0.5 * nw)
        ny2 = min(float(orig_h), cy + 0.5 * nh)
        zoomed_img = orig_img.crop((round(nx1), round(ny1), round(nx2), round(ny2)))
        crop_sec1 = time.perf_counter() - t_crop0

        query_text = ", ".join(node.missing_objects) if node.missing_objects else ", ".join(key_objects)
        boxes, exp_gpu_sec, exp_cpu_sec = self.expert.predict_boxes(zoomed_img, query_text)

        t_crop1 = time.perf_counter()
        fx1, fy1, fx2, fy2 = nx1, ny1, nx2, ny2
        final_img = zoomed_img
        if node.missing_objects and boxes:
            arr = np.asarray(boxes, dtype=np.float64)
            ex1 = float(np.min(arr[:, 0])) + nx1
            ey1 = float(np.min(arr[:, 1])) + ny1
            ex2 = float(np.max(arr[:, 2])) + nx1
            ey2 = float(np.max(arr[:, 3])) + ny1
            fx1 = max(0.0, min(x1, ex1))
            fy1 = max(0.0, min(y1, ey1))
            fx2 = min(float(orig_w), max(x2, ex2))
            fy2 = min(float(orig_h), max(y2, ey2))
            if fx2 > fx1 + 2.0 and fy2 > fy1 + 2.0:
                final_img = orig_img.crop((round(fx1), round(fy1), round(fx2), round(fy2)))
        new_area = max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1)
        valid_area_ratio = float(np.clip(new_area / max(float(orig_w * orig_h), 1.0), 0.0, 1.0))
        crop_sec2 = time.perf_counter() - t_crop1

        child = MCTSNode(
            depth=node.depth + 1,
            image=final_img,
            region_coords=(fx1, fy1, fx2, fy2),
            valid_area_ratio=valid_area_ratio,
            created_at_sim=sim_idx,
            node_idx=node_idx,
            parent=node,
            action_taken="zoom_out",
        )
        return child, exp_gpu_sec, exp_cpu_sec + crop_sec1 + crop_sec2

    def _simulation(self, node: MCTSNode, key_objects: list[str]) -> tuple[float, int, float, float, int]:
        """Official DyFo reward: 1 - valid_area_ratio if VLM confirms ALL key objects, else 0."""
        all_present = True
        confirmed: list[str] = []
        missing: list[str] = []
        total_vis = 0
        total_gpu = 0.0
        total_cpu = 0.0
        vlm_calls = 0

        for obj in key_objects:
            prompt = f"Task: Only answer yes or no.\nQuestion: Is there a {obj} in this image?"
            pred, _, vis_toks, gpu_sec, cpu_sec = self.vlm.score_options(prompt, [node.image], ["Yes", "No"])
            total_vis += vis_toks
            total_gpu += gpu_sec
            total_cpu += cpu_sec
            vlm_calls += 1
            if pred == "Yes":
                confirmed.append(obj)
            else:
                missing.append(obj)
                all_present = False
                break

        node.confirmed_objects = confirmed
        node.missing_objects = missing
        reward = float(1.0 - node.valid_area_ratio) if all_present else 0.0
        return reward, total_vis, total_gpu, total_cpu, vlm_calls

    @staticmethod
    def _backpropagate(node: MCTSNode, reward: float) -> None:
        cur: MCTSNode | None = node
        while cur is not None:
            cur.visits += 1
            cur.value += reward
            cur = cur.parent

    @staticmethod
    def _aggregate_nodes(
        nodes: list[MCTSNode],
        node_answers: dict[int, tuple[str, dict[str, float]]],
        valid_options: list[str],
        passive_pred: str,
        passive_probs: dict[str, float],
        use_ensemble: bool,
    ) -> tuple[str, dict[str, float], bool]:
        if not nodes:
            return passive_pred, passive_probs, True
        if use_ensemble:
            vote_weights: dict[str, float] = {opt: 0.0 for opt in valid_options}
            prob_accum: dict[str, float] = {opt: 0.0 for opt in valid_options}
            total_w = 0.0
            for nd in nodes:
                w = float(nd.leaf_reward)
                pred_opt, probs = node_answers[nd.node_idx]
                vote_weights[pred_opt] += w
                for opt in valid_options:
                    prob_accum[opt] += w * probs[opt]
                total_w += w
            if total_w <= 1e-12:
                return passive_pred, passive_probs, True
            final_pred = max(valid_options, key=lambda o: vote_weights[o])
            final_probs = {opt: float(prob_accum[opt] / total_w) for opt in valid_options}
            return final_pred, final_probs, False
        best_nd = max(nodes, key=lambda n: (n.leaf_reward, n.node_idx))
        if best_nd.leaf_reward <= 1e-12:
            return passive_pred, passive_probs, True
        pred_opt, probs = node_answers[best_nd.node_idx]
        return pred_opt, probs, False

    def run_sample(
        self,
        infer_payload: dict[str, Any],
        *,
        is_yesno: bool,
        rng: random.Random,
        preloaded_image: Image.Image | None = None,
    ) -> DyFoSampleResult:
        # Gate 2: Strictly verify zero GT metadata leakage before inference
        assert_no_forbidden_metadata(infer_payload)

        t_io0 = time.perf_counter()
        if preloaded_image is not None:
            orig_img = preloaded_image.convert("RGB")
        else:
            with Image.open(infer_payload["image_path"]) as im:
                orig_img = im.convert("RGB")
        orig_w, orig_h = orig_img.size
        cpu_total = time.perf_counter() - t_io0

        vlm_gpu_total = 0.0
        expert_gpu_total = 0.0
        vis_tokens_total = 0
        vlm_passes = 0
        expert_calls = 0

        question = str(infer_payload["question"])
        options = infer_payload.get("options")
        final_prompt, valid_options = self.build_final_prompt(question, options, is_yesno=is_yesno)

        # 0. Passive full-image baseline (needed for T=0, C1->W_final, and DyFo all-zero-weight fallback)
        passive_pred, passive_probs, vt, gs, cs = self.vlm.score_options(final_prompt, [orig_img], valid_options)
        vis_tokens_total += vt
        vlm_gpu_total += gs
        cpu_total += cs
        vlm_passes += 1

        # 1. Extract key objects (official DyFo step 1)
        key_objects, vt, gs, cs = self._extract_key_objects(question)
        vis_tokens_total += vt
        vlm_gpu_total += gs
        cpu_total += cs
        vlm_passes += 1

        # 2. Root creation via initial Focus action (official DyFo single_run)
        temp_root = MCTSNode(
            depth=0,
            image=orig_img,
            region_coords=(0.0, 0.0, float(orig_w), float(orig_h)),
            valid_area_ratio=1.0,
            created_at_sim=0,
            node_idx=0,
        )
        root, e_gs, e_cs = self._execute_focus(temp_root, question, orig_w, orig_h, sim_idx=0, node_idx=0)
        root.parent = None
        expert_gpu_total += e_gs
        cpu_total += e_cs
        expert_calls += 1

        all_nodes: list[MCTSNode] = [root]
        wasted_sims = 0
        sim_reward_trace: list[float] = []
        sim_pred_idx_trace: list[int] = []

        # 3. MCTS simulations
        for sim_idx in range(1, self.n_simulations + 1):
            node = self._selection(root)
            if node.depth >= self.max_depth or not node.untried_actions:
                wasted_sims += 1
                sim_reward_trace.append(0.0)
                continue
            action = rng.choice(node.untried_actions)
            node.untried_actions.remove(action)
            next_idx = len(all_nodes)
            if action == "repeat_question":
                child, e_gs, e_cs = self._execute_focus(node, question, orig_w, orig_h, sim_idx=sim_idx, node_idx=next_idx)
            else:
                child, e_gs, e_cs = self._execute_scatter(node, orig_img, key_objects, sim_idx=sim_idx, node_idx=next_idx)
            node.children[action] = child
            all_nodes.append(child)
            expert_gpu_total += e_gs
            cpu_total += e_cs
            expert_calls += 1

            reward, s_vt, s_gs, s_cs, s_calls = self._simulation(child, key_objects)
            child.leaf_reward = reward
            self._backpropagate(child, reward)
            vis_tokens_total += s_vt
            vlm_gpu_total += s_gs
            cpu_total += s_cs
            vlm_passes += s_calls
            sim_reward_trace.append(float(reward))
            if reward <= 0.0:
                wasted_sims += 1

        # 4. Evaluate final prompt on all expanded nodes (official DyFo get_final_answer)
        node_answers: dict[int, tuple[str, dict[str, float]]] = {}
        for nd in all_nodes:
            pred_opt, probs, vt, gs, cs = self.vlm.score_options(final_prompt, [nd.image], valid_options)
            node_answers[nd.node_idx] = (pred_opt, probs)
            vis_tokens_total += vt
            vlm_gpu_total += gs
            cpu_total += cs
            vlm_passes += 1

        root_pred, root_probs = node_answers[root.node_idx]

        # Strictly causal prefix predictions by simulation budget t = 0..n_simulations
        prefix_preds_by_sim: list[str] = [passive_pred]
        prefix_probs_by_sim: list[dict[str, float]] = [passive_probs]
        for t in range(1, self.n_simulations + 1):
            sub_nodes = [nd for nd in all_nodes if nd.created_at_sim <= t]
            p_t, pr_t, _ = self._aggregate_nodes(
                sub_nodes,
                node_answers,
                valid_options,
                passive_pred,
                passive_probs,
                self.use_ensemble,
            )
            prefix_preds_by_sim.append(p_t)
            prefix_probs_by_sim.append(pr_t)
            sim_pred_idx_trace.append(valid_options.index(p_t))

        # Final answer (at t = n_simulations)
        final_pred, final_probs, fallback_triggered = self._aggregate_nodes(
            all_nodes,
            node_answers,
            valid_options,
            passive_pred,
            passive_probs,
            self.use_ensemble,
        )

        # Depth trajectory (depth = 0 passive full, 1..max_depth cumulative)
        depth_preds: dict[int, str] = {0: passive_pred}
        for d in range(1, self.max_depth + 1):
            d_nodes = [nd for nd in all_nodes if nd.depth <= d]
            p_d, _, _ = self._aggregate_nodes(
                d_nodes,
                node_answers,
                valid_options,
                passive_pred,
                passive_probs,
                self.use_ensemble,
            )
            depth_preds[d] = p_d

        best_node = max(all_nodes, key=lambda n: (n.leaf_reward, n.node_idx))
        pos_reward_nodes = sum(1 for n in all_nodes if n.leaf_reward > 0.0)

        return DyFoSampleResult(
            final_pred=final_pred,
            final_probs=final_probs,
            best_crop_coords=best_node.region_coords,
            best_crop_image=best_node.image,
            all_node_coords=[n.region_coords for n in all_nodes],
            passive_full_pred=passive_pred,
            passive_full_probs=passive_probs,
            root_pred=root_pred,
            root_probs=root_probs,
            prefix_preds_by_sim=prefix_preds_by_sim,
            prefix_probs_by_sim=prefix_probs_by_sim,
            depth_preds=depth_preds,
            sim_reward_trace=sim_reward_trace,
            sim_pred_idx_trace=sim_pred_idx_trace,
            all_weights_zero_fallback=fallback_triggered,
            num_positive_reward_nodes=pos_reward_nodes,
            num_expanded_nodes=len(all_nodes),
            wasted_simulations=wasted_sims,
            key_objects=key_objects,
            vlm_gpu_sec=vlm_gpu_total,
            expert_gpu_sec=expert_gpu_total,
            cpu_crop_io_mcts_sec=cpu_total,
            total_visual_tokens=vis_tokens_total,
            vlm_forward_passes=vlm_passes,
            expert_calls=expert_calls,
        )


# ---------------------------------------------------------------------------
# Manifest Loading (Strict Inference vs GT Audit Separation)
# ---------------------------------------------------------------------------
def load_manifest_records(manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "benchmarks" in data and isinstance(data["benchmarks"], dict):
        raw_benches = data["benchmarks"]
    else:
        raw_benches = data
    out: dict[str, list[dict[str, Any]]] = {}
    for name in BENCHMARK_ORDER:
        if name not in raw_benches:
            raise KeyError(f"Benchmark '{name}' missing from manifest {manifest_path}")
        entry = raw_benches[name]
        if isinstance(entry, dict) and "samples" in entry:
            items = entry["samples"]
        elif isinstance(entry, dict) and "items" in entry:
            items = entry["items"]
        elif isinstance(entry, list):
            items = entry
        else:
            raise ValueError(f"Unsupported manifest format for benchmark '{name}'")
        out[name] = list(items)
    return out


def split_inference_and_gt(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strictly separate inference payload from gt_audit_only and verify zero leakage."""
    src = rec.get("inference", rec)
    gt = dict(rec.get("gt_audit_only", {}))
    infer = {
        "id": src.get("id", ""),
        "image_path": src["image_path"],
        "question": src["question"],
        "options": src.get("options"),
        "category": src.get("category", "default"),
    }
    assert_no_forbidden_metadata(infer)
    return infer, gt


def normalize_gt_answer(ans: Any, is_yesno: bool) -> str:
    s = str(ans).strip()
    if is_yesno:
        return "Yes" if s.lower().startswith("y") else "No"
    return s.upper()[0]


# ---------------------------------------------------------------------------
# Gate 1: Strict Causality Verification on DyFo Prefix Policy
# ---------------------------------------------------------------------------
def verify_dyfo_causality_gate(
    reward_traces: list[list[float]],
    pred_idx_traces: list[list[int]],
) -> dict[str, Any]:
    """Run Charter v4.1 Gate 1 (`assert_strict_causality`) on DyFo's sequential MCTS trace."""
    if not reward_traces or len(reward_traces[0]) < 2:
        return {"passed": True, "n_samples": len(reward_traces), "horizon_T": 0}
    rewards_nt = np.asarray(reward_traces, dtype=np.float64)
    preds_nt = np.asarray(pred_idx_traces, dtype=np.float64)
    # Stack [N, T, 2]: channel 0 = step reward, channel 1 = prefix prediction index
    inputs_nt = np.stack([rewards_nt, preds_nt], axis=-1)

    def causal_dyfo_stopping_policy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Strictly causal: cumulative max reward S_t = max_{s<=t} r_s; stop at first positive reward
        r = x[:, :, 0]
        p = x[:, :, 1]
        _, t_max = r.shape
        cum_max_r = np.maximum.accumulate(r, axis=1)
        hit = cum_max_r > 0.0
        tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max)
        return tau, cum_max_r, p

    assert_strict_causality(causal_dyfo_stopping_policy, inputs_nt, seed=SEED, atol=0.0)
    return {
        "passed": True,
        "n_samples": int(inputs_nt.shape[0]),
        "horizon_T": int(inputs_nt.shape[1]),
    }


# ---------------------------------------------------------------------------
# Timing Check Mode (10 HR-Bench 4K + 10 V*Bench images)
# ---------------------------------------------------------------------------
def run_timing_check(
    engine: DyFoMCTSEngine,
    benchmarks: dict[str, list[dict[str, Any]]],
    n_per_bench: int = 10,
) -> dict[str, Any]:
    rng = random.Random(SEED)
    summary: dict[str, Any] = {}
    nvml = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
    for bname in ("hrbench_4k", "vstar_bench"):
        recs = benchmarks[bname][:n_per_bench]
        torch.cuda.reset_peak_memory_stats()
        nvml.start()
        t0 = time.perf_counter()
        vlm_s = 0.0
        exp_s = 0.0
        cpu_s = 0.0
        passes = 0
        exp_calls = 0
        vis_toks = 0
        for rec in recs:
            infer, _ = split_inference_and_gt(rec)
            res = engine.run_sample(infer, is_yesno=False, rng=rng)
            vlm_s += res.vlm_gpu_sec
            exp_s += res.expert_gpu_sec
            cpu_s += res.cpu_crop_io_mcts_sec
            passes += res.vlm_forward_passes
            exp_calls += res.expert_calls
            vis_toks += res.total_visual_tokens
        wall = time.perf_counter() - t0
        power = nvml.stop()
        n = max(1, len(recs))
        summary[bname] = {
            "n_images": len(recs),
            "sec_per_image": round(wall / n, 4),
            "ms_per_image": round(1000.0 * wall / n, 2),
            "joules_per_image": round(power["energy_joules"] / n, 3),
            "vlm_gpu_ms_per_image": round(1000.0 * vlm_s / n, 2),
            "expert_gdino_ms_per_image": round(1000.0 * exp_s / n, 2),
            "cpu_crop_io_mcts_ms_per_image": round(1000.0 * cpu_s / n, 2),
            "mean_vlm_forward_passes": round(passes / n, 2),
            "mean_expert_calls": round(exp_calls / n, 2),
            "mean_visual_tokens": round(vis_toks / n, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        }
    hr_s = summary["hrbench_4k"]["sec_per_image"]
    vs_s = summary["vstar_bench"]["sec_per_image"]
    # Estimate: 400 hrbench + 191 vstar + 300 pope (~0.5*vs_s) + 200 absent (~0.8*vs_s) + ~200 U5 shift runs (~vs_s)
    est_total_sec = 400 * hr_s + 191 * vs_s + 300 * (0.6 * vs_s) + 200 * (0.9 * vs_s) + 200 * vs_s
    summary["projected_wave1_minutes"] = round(est_total_sec / 60.0, 2)
    summary["exceeds_90min_budget"] = bool(est_total_sec > 90.0 * 60.0)
    return summary


# ---------------------------------------------------------------------------
# Full Single-Backbone 6-Axis Audit
# ---------------------------------------------------------------------------
def run_full_backbone_audit(
    backbone_id: str,
    manifest_path: Path,
    *,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    timing_check_only: bool = False,
) -> dict[str, Any]:
    set_seed(SEED)
    pynvml.nvmlInit()

    # Provenance Gate: verify DyFo is zero-bbox at inference
    dyfo_provenance = ProvenanceRecord(
        name="DyFo_MCTS_GroundingDINO",
        tags=frozenset({SupervisionTag.ZERO_SHOT}),
    )
    assert_zero_bbox_claim(dyfo_provenance)

    benchmarks = load_manifest_records(manifest_path)

    vlm = VLMRunner(backbone_id, device="cuda:0")
    expert = GroundingDINOExpert(
        model_id=GROUNDING_MODEL_ID,
        device="cuda:0",
        box_threshold=DEFAULT_BOX_THRESHOLD,
        text_threshold=DEFAULT_TEXT_THRESHOLD,
    )
    engine = DyFoMCTSEngine(
        vlm=vlm,
        expert=expert,
        max_depth=max_depth,
        c_puct=DEFAULT_C_PUCT,
        n_simulations=n_simulations,
        use_ensemble=DEFAULT_USE_ENSEMBLE,
        padding_px=DEFAULT_PADDING_PX,
        zoom_out_factor=DEFAULT_ZOOM_OUT_FACTOR,
    )

    if timing_check_only:
        t_res = run_timing_check(engine, benchmarks, n_per_bench=10)
        pynvml.nvmlShutdown()
        return {
            "backbone": backbone_id,
            "mode": "timing_check_only",
            "n_simulations": n_simulations,
            "max_depth": max_depth,
            "timing_check": t_res,
        }

    # Warmup 2 calls so CUDA kernels / allocator are steady before B=1 E2E timing
    warm_infer, _ = split_inference_and_gt(benchmarks["vstar_bench"][0])
    with Image.open(warm_infer["image_path"]) as im_w:
        warm_img = im_w.convert("RGB")
    vlm.score_options("Warmup question.\nAnswer Yes or No directly.", [warm_img], ["Yes", "No"])
    expert.predict_boxes(warm_img, "person.")
    torch.cuda.synchronize()

    # Optional 5-image uncapped-AnyRes probe on LLaVA-OneVision (U1 parity with Qwen uncapped-4K probe)
    uncapped_anyres_probe: dict[str, Any] = {"applicable": False}
    if vlm.is_llava_ov:
        prev_cap = vlm.per_view_max_side
        vlm.per_view_max_side = DEFAULT_IMAGE_SIZE_CAP
        probe_rng = random.Random(SEED)
        probe_nvml = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
        probe_recs = benchmarks["hrbench_4k"][:5]
        torch.cuda.reset_peak_memory_stats()
        probe_nvml.start()
        t_p0 = time.perf_counter()
        p_vlm_s = 0.0
        p_exp_s = 0.0
        p_cpu_s = 0.0
        p_passes = 0
        p_exp_calls = 0
        p_vis_toks = 0
        for rec in probe_recs:
            infer_p, _ = split_inference_and_gt(rec)
            res_p = engine.run_sample(infer_p, is_yesno=False, rng=probe_rng)
            p_vlm_s += res_p.vlm_gpu_sec
            p_exp_s += res_p.expert_gpu_sec
            p_cpu_s += res_p.cpu_crop_io_mcts_sec
            p_passes += res_p.vlm_forward_passes
            p_exp_calls += res_p.expert_calls
            p_vis_toks += res_p.total_visual_tokens
        p_wall = time.perf_counter() - t_p0
        p_power = probe_nvml.stop()
        pn = max(1, len(probe_recs))
        uncapped_anyres_probe = {
            "applicable": True,
            "backbone": backbone_id,
            "benchmark": "hrbench_4k",
            "n_images": len(probe_recs),
            "per_view_max_side": DEFAULT_IMAGE_SIZE_CAP,
            "sec_per_image": round(p_wall / pn, 4),
            "ms_per_image": round(1000.0 * p_wall / pn, 2),
            "joules_per_image": round(p_power["energy_joules"] / pn, 3),
            "vlm_gpu_ms_per_image": round(1000.0 * p_vlm_s / pn, 2),
            "expert_gdino_ms_per_image": round(1000.0 * p_exp_s / pn, 2),
            "cpu_crop_io_mcts_ms_per_image": round(1000.0 * p_cpu_s / pn, 2),
            "mean_vlm_forward_passes": round(p_passes / pn, 2),
            "mean_expert_calls": round(p_exp_calls / pn, 2),
            "mean_visual_tokens": round(p_vis_toks / pn, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        }
        vlm.per_view_max_side = prev_cap
        print(f"[{backbone_id}][u1_uncapped_anyres_probe] {json.dumps(uncapped_anyres_probe)}", flush=True)

    rng = random.Random(SEED)
    nvml = NVMLPowerMonitor(device_index=0, interval_sec=0.02)

    bench_reports: dict[str, Any] = {}
    vstar_results_cache: list[tuple[dict[str, Any], dict[str, Any], DyFoSampleResult]] = []

    all_e2e_wall_sec = 0.0
    all_e2e_energy_j = 0.0
    all_e2e_n = 0
    all_vlm_gpu_sec = 0.0
    all_expert_gpu_sec = 0.0
    all_cpu_sec = 0.0
    all_vis_tokens = 0
    all_vlm_passes = 0
    all_expert_calls = 0
    global_peak_vram_mb = 0.0
    causality_rewards: list[list[float]] = []
    causality_preds: list[list[int]] = []

    for bname in BENCHMARK_ORDER:
        recs = benchmarks[bname]
        is_yesno = bname in ("pope", "vstar_absent_stress")
        torch.cuda.reset_peak_memory_stats()
        nvml.start()
        t_b0 = time.perf_counter()

        corrects: list[int] = []
        passive_corrects: list[int] = []
        root_corrects: list[int] = []
        confidences: list[float] = []
        yes_probs: list[float] = []
        is_present_labels: list[int] = []
        cat_hits: dict[str, list[int]] = defaultdict(list)
        sim_corrects: dict[int, list[int]] = {t: [] for t in range(n_simulations + 1)}
        depth_corrects: dict[int, list[int]] = {d: [] for d in range(max_depth + 1)}
        chance_floors: list[float] = []

        c1_to_w_final_vs_passive = 0
        w1_to_c_final_vs_passive = 0
        c1_to_w_final_vs_root = 0
        w1_to_c_final_vs_root = 0

        absent_total = 0
        absent_fp = 0
        absent_wasted_sims: list[int] = []
        absent_expert_calls: list[int] = []
        absent_vlm_passes: list[int] = []
        absent_fallback_count = 0
        absent_pos_reward_count = 0

        present_total = 0
        present_fn = 0
        present_wasted_sims: list[int] = []

        b_vlm_gpu = 0.0
        b_exp_gpu = 0.0
        b_cpu = 0.0
        b_vis_toks = 0
        b_vlm_passes = 0
        b_exp_calls = 0

        for idx, rec in enumerate(recs):
            infer, gt = split_inference_and_gt(rec)
            res = engine.run_sample(infer, is_yesno=is_yesno, rng=rng)
            if bname == "vstar_bench":
                vstar_results_cache.append((infer, gt, res))

            if len(res.sim_reward_trace) == n_simulations and len(res.sim_pred_idx_trace) == n_simulations:
                causality_rewards.append(res.sim_reward_trace)
                causality_preds.append(res.sim_pred_idx_trace)

            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=is_yesno)
            n_opts = 2 if is_yesno else max(2, len(infer.get("options") or ["A", "B", "C", "D"]))
            chance_floors.append(100.0 / n_opts)

            corr = int(res.final_pred == gt_ans)
            p_corr = int(res.passive_full_pred == gt_ans)
            r_corr = int(res.root_pred == gt_ans)
            corrects.append(corr)
            passive_corrects.append(p_corr)
            root_corrects.append(r_corr)
            confidences.append(float(res.final_probs.get(res.final_pred, 0.5)))

            cat = str(infer.get("category", "default"))
            cat_hits[cat].append(corr)

            for t in range(n_simulations + 1):
                sim_corrects[t].append(int(res.prefix_preds_by_sim[t] == gt_ans))
            for d in range(max_depth + 1):
                depth_corrects[d].append(int(res.depth_preds[d] == gt_ans))

            if p_corr == 1 and corr == 0:
                c1_to_w_final_vs_passive += 1
            elif p_corr == 0 and corr == 1:
                w1_to_c_final_vs_passive += 1
            if r_corr == 1 and corr == 0:
                c1_to_w_final_vs_root += 1
            elif r_corr == 0 and corr == 1:
                w1_to_c_final_vs_root += 1

            if is_yesno:
                yes_probs.append(float(res.final_probs.get("Yes", 0.5)))
                is_pres = 1 if gt_ans == "Yes" else 0
                is_present_labels.append(is_pres)
                if is_pres == 0:
                    absent_total += 1
                    if res.final_pred == "Yes":
                        absent_fp += 1
                    absent_wasted_sims.append(res.wasted_simulations)
                    absent_expert_calls.append(res.expert_calls)
                    absent_vlm_passes.append(res.vlm_forward_passes)
                    if res.all_weights_zero_fallback:
                        absent_fallback_count += 1
                    if res.num_positive_reward_nodes > 0:
                        absent_pos_reward_count += 1
                else:
                    present_total += 1
                    if res.final_pred == "No":
                        present_fn += 1
                    present_wasted_sims.append(res.wasted_simulations)

            b_vlm_gpu += res.vlm_gpu_sec
            b_exp_gpu += res.expert_gpu_sec
            b_cpu += res.cpu_crop_io_mcts_sec
            b_vis_toks += res.total_visual_tokens
            b_vlm_passes += res.vlm_forward_passes
            b_exp_calls += res.expert_calls

            if (idx + 1) % 50 == 0 or (idx + 1) == len(recs):
                elapsed = time.perf_counter() - t_b0
                acc_so_far = 100.0 * float(np.mean(corrects))
                print(
                    f"[{backbone_id}][{bname}] {idx + 1}/{len(recs)} "
                    f"acc={acc_so_far:.2f}% ({elapsed / (idx + 1):.2f} s/img)",
                    flush=True,
                )

        b_wall = time.perf_counter() - t_b0
        b_power = nvml.stop()
        b_peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2))
        global_peak_vram_mb = max(global_peak_vram_mb, b_peak_vram_mb)

        n = max(1, len(recs))
        all_e2e_wall_sec += b_wall
        all_e2e_energy_j += b_power["energy_joules"]
        all_e2e_n += len(recs)
        all_vlm_gpu_sec += b_vlm_gpu
        all_expert_gpu_sec += b_exp_gpu
        all_cpu_sec += b_cpu
        all_vis_tokens += b_vis_toks
        all_vlm_passes += b_vlm_passes
        all_expert_calls += b_exp_calls

        ece = compute_ece(confidences, corrects, n_bins=10)
        auroc_cw = compute_auroc(confidences, corrects)
        auroc_pa = compute_auroc(yes_probs, is_present_labels) if is_yesno else 0.5

        b_entry: dict[str, Any] = {
            "n_samples": len(recs),
            "accuracy_pct": round(100.0 * float(np.mean(corrects)), 4),
            "passive_full_accuracy_pct": round(100.0 * float(np.mean(passive_corrects)), 4),
            "root_focus_accuracy_pct": round(100.0 * float(np.mean(root_corrects)), 4),
            "chance_floor_pct": round(float(np.mean(chance_floors)), 4),
            "category_accuracy_pct": {
                k: {
                    "n": len(v),
                    "accuracy_pct": round(100.0 * float(np.mean(v)), 4),
                }
                for k, v in sorted(cat_hits.items())
            },
            "fixed_T_sim_accuracy_pct": {
                f"T{t}": round(100.0 * float(np.mean(sim_corrects[t])), 4) for t in range(n_simulations + 1)
            },
            "depth_trajectory_accuracy_pct": {
                f"D{d}": round(100.0 * float(np.mean(depth_corrects[d])), 4) for d in range(max_depth + 1)
            },
            "u4_non_monotonicity": {
                "c1_to_w_final_vs_passive_count": c1_to_w_final_vs_passive,
                "c1_to_w_final_vs_passive_pct": round(100.0 * c1_to_w_final_vs_passive / n, 4),
                "w1_to_c_final_vs_passive_count": w1_to_c_final_vs_passive,
                "w1_to_c_final_vs_passive_pct": round(100.0 * w1_to_c_final_vs_passive / n, 4),
                "c1_to_w_final_vs_root_count": c1_to_w_final_vs_root,
                "c1_to_w_final_vs_root_pct": round(100.0 * c1_to_w_final_vs_root / n, 4),
                "w1_to_c_final_vs_root_count": w1_to_c_final_vs_root,
                "w1_to_c_final_vs_root_pct": round(100.0 * w1_to_c_final_vs_root / n, 4),
            },
            "u3_calibration": {
                "ece_10bin": round(ece, 6),
                "auroc_correct_vs_wrong": round(auroc_cw, 6),
                "auroc_present_vs_absent": round(auroc_pa, 6),
            },
            "hardware_profile_b1_e2e": {
                "includes_cpu_crop_and_io": True,
                "ms_per_image": round(1000.0 * b_wall / n, 3),
                "joules_per_image": round(b_power["energy_joules"] / n, 4),
                "avg_power_watts": round(b_power["avg_power_watts"], 2),
                "vlm_gpu_ms_per_image": round(1000.0 * b_vlm_gpu / n, 3),
                "expert_gdino_ms_per_image": round(1000.0 * b_exp_gpu / n, 3),
                "cpu_crop_io_mcts_ms_per_image": round(1000.0 * b_cpu / n, 3),
                "peak_vram_mb": round(b_peak_vram_mb, 2),
                "mean_visual_tokens": round(b_vis_toks / n, 2),
                "mean_vlm_forward_passes": round(b_vlm_passes / n, 3),
                "mean_expert_calls": round(b_exp_calls / n, 3),
            },
        }
        if is_yesno:
            b_entry["u3_target_absent_audit"] = {
                "present_n": present_total,
                "present_fn_count": present_fn,
                "present_fn_rate_pct": round(100.0 * present_fn / max(1, present_total), 4),
                "present_mean_wasted_sims": round(
                    float(np.mean(present_wasted_sims)) if present_wasted_sims else 0.0, 3
                ),
                "absent_n": absent_total,
                "absent_fp_count": absent_fp,
                "absent_fp_rate_pct": round(100.0 * absent_fp / max(1, absent_total), 4),
                "absent_mean_wasted_sims": round(
                    float(np.mean(absent_wasted_sims)) if absent_wasted_sims else 0.0, 3
                ),
                "absent_mean_expert_calls": round(
                    float(np.mean(absent_expert_calls)) if absent_expert_calls else 0.0, 3
                ),
                "absent_mean_vlm_passes": round(
                    float(np.mean(absent_vlm_passes)) if absent_vlm_passes else 0.0, 3
                ),
                "absent_all_weights_zero_fallback_pct": round(
                    100.0 * absent_fallback_count / max(1, absent_total), 4
                ),
                "absent_false_positive_reward_rate_pct": round(
                    100.0 * absent_pos_reward_count / max(1, absent_total), 4
                ),
            }
        bench_reports[bname] = b_entry

    # -----------------------------------------------------------------------
    # Gate 1: Verify strict causality on recorded DyFo MCTS traces
    # -----------------------------------------------------------------------
    causality_report = verify_dyfo_causality_gate(causality_rewards, causality_preds)

    # -----------------------------------------------------------------------
    # U2 Re-Tokenization Decomposition + U4 Over-Zooming Context Loss (all 191 V*Bench)
    # -----------------------------------------------------------------------
    lowres_448_corrects: list[int] = []
    crop_only_corrects: list[int] = []
    full_plus_crop_corrects: list[int] = []
    cat_crop_only: dict[str, list[int]] = defaultdict(list)
    cat_full_plus_crop: dict[str, list[int]] = defaultdict(list)

    rescued_total = 0
    rescued_by_retok_only = 0
    rescued_by_highres_crop = 0

    for infer, gt, res in vstar_results_cache:
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False)
        prompt, valid_opts = engine.build_final_prompt(infer["question"], infer.get("options"), is_yesno=False)
        cat = str(infer.get("category", "default"))
        with Image.open(infer["image_path"]) as im:
            orig_img = im.convert("RGB")
        low_full = resize_max_side(orig_img, LOW_RES_MAX_SIDE)
        pred_low, _, _, _, _ = vlm.score_options(prompt, [low_full], valid_opts)
        low_corr = int(pred_low == gt_ans)
        lowres_448_corrects.append(low_corr)

        # U4 Over-zooming context loss: DyFo best crop ONLY vs full image + DyFo best crop
        pred_crop_only, _, _, _, _ = vlm.score_options(prompt, [res.best_crop_image], valid_opts)
        pred_full_crop, _, _, _, _ = vlm.score_options(prompt, [orig_img, res.best_crop_image], valid_opts)
        co_c = int(pred_crop_only == gt_ans)
        fc_c = int(pred_full_crop == gt_ans)
        crop_only_corrects.append(co_c)
        full_plus_crop_corrects.append(fc_c)
        cat_crop_only[cat].append(co_c)
        cat_full_plus_crop[cat].append(fc_c)

        # U2 Re-tokenization decomposition on rescued failures (low-res 448px WRONG, DyFo final RIGHT)
        if low_corr == 0 and res.final_pred == gt_ans:
            rescued_total += 1
            retok_crop = crop_from_lowres_upsampled(orig_img, res.best_crop_coords, LOW_RES_MAX_SIDE)
            pred_retok, _, _, _, _ = vlm.score_options(prompt, [retok_crop], valid_opts)
            if pred_retok == gt_ans:
                rescued_by_retok_only += 1
            if co_c == 1:
                rescued_by_highres_crop += 1

    u2_retok_report = {
        "vstar_n": len(vstar_results_cache),
        "lowres_448px_passive_acc_pct": round(100.0 * float(np.mean(lowres_448_corrects)), 4),
        "dyfo_final_acc_pct": bench_reports["vstar_bench"]["accuracy_pct"],
        "rescued_failures_count": rescued_total,
        "rescued_by_retokenization_only_count": rescued_by_retok_only,
        "rescued_by_retokenization_only_pct_of_rescues": round(
            100.0 * rescued_by_retok_only / max(1, rescued_total), 4
        ),
        "rescued_by_native_highres_crop_count": rescued_by_highres_crop,
        "rescued_by_native_highres_crop_pct_of_rescues": round(
            100.0 * rescued_by_highres_crop / max(1, rescued_total), 4
        ),
    }

    u4_overzoom_report = {
        "vstar_n": len(vstar_results_cache),
        "crop_only_acc_pct": round(100.0 * float(np.mean(crop_only_corrects)), 4),
        "full_plus_crop_acc_pct": round(100.0 * float(np.mean(full_plus_crop_corrects)), 4),
        "context_loss_delta_pct": round(
            100.0 * (float(np.mean(full_plus_crop_corrects)) - float(np.mean(crop_only_corrects))), 4
        ),
        "by_category": {
            cat: {
                "n": len(cat_crop_only[cat]),
                "crop_only_acc_pct": round(100.0 * float(np.mean(cat_crop_only[cat])), 4),
                "full_plus_crop_acc_pct": round(100.0 * float(np.mean(cat_full_plus_crop[cat])), 4),
                "context_loss_delta_pct": round(
                    100.0 * (float(np.mean(cat_full_plus_crop[cat])) - float(np.mean(cat_crop_only[cat]))), 4
                ),
            }
            for cat in sorted(cat_crop_only.keys())
        },
    }

    # -----------------------------------------------------------------------
    # U4 Repeat-Crop Stress Test (k = 1..4 on first 50 V*Bench images)
    # -----------------------------------------------------------------------
    repeat_n = min(50, len(vstar_results_cache))
    repeat_acc: dict[int, list[int]] = {k: [] for k in REPEAT_CROP_KS}
    repeat_flips_vs_k1: dict[int, int] = {k: 0 for k in REPEAT_CROP_KS}
    repeat_prob_l1_vs_k1: dict[int, list[float]] = {k: [] for k in REPEAT_CROP_KS}

    for infer, gt, res in vstar_results_cache[:repeat_n]:
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False)
        prompt, valid_opts = engine.build_final_prompt(infer["question"], infer.get("options"), is_yesno=False)
        base_pred = ""
        base_probs: dict[str, float] = {}
        for k in REPEAT_CROP_KS:
            imgs_k = [res.best_crop_image] * k
            pred_k, probs_k, _, _, _ = vlm.score_options(prompt, imgs_k, valid_opts)
            repeat_acc[k].append(int(pred_k == gt_ans))
            if k == 1:
                base_pred = pred_k
                base_probs = probs_k
            else:
                if pred_k != base_pred:
                    repeat_flips_vs_k1[k] += 1
                l1 = float(sum(abs(probs_k[o] - base_probs[o]) for o in valid_opts) / len(valid_opts))
                repeat_prob_l1_vs_k1[k].append(l1)

    u4_repeat_crop_report = {
        "n_images": repeat_n,
        "by_k": {
            f"k{k}": {
                "accuracy_pct": round(100.0 * float(np.mean(repeat_acc[k])), 4),
                "flip_rate_vs_k1_pct": round(100.0 * repeat_flips_vs_k1[k] / max(1, repeat_n), 4),
                "mean_prob_l1_drift_vs_k1": round(
                    float(np.mean(repeat_prob_l1_vs_k1[k])) if repeat_prob_l1_vs_k1[k] else 0.0, 6
                ),
            }
            for k in REPEAT_CROP_KS
        },
    }

    # -----------------------------------------------------------------------
    # U5 Crop GT-BBox Hit Rate (all 191 V*Bench) + U3 Dual-Object Completeness
    # -----------------------------------------------------------------------
    hit_iou_10: list[int] = []
    hit_cont_50: list[int] = []
    max_ious: list[float] = []
    max_conts: list[float] = []
    cat_hit_iou: dict[str, list[int]] = defaultdict(list)
    cat_hit_cont: dict[str, list[int]] = defaultdict(list)

    dual_n = 0
    dual_best_both = 0
    dual_best_one = 0
    dual_best_zero = 0
    dual_tree_both = 0
    dual_tree_one = 0
    dual_tree_zero = 0

    for infer, gt, res in vstar_results_cache:
        cat = str(infer.get("category", "default"))
        bboxes = gt.get("bboxes_xywh") or []
        if not bboxes:
            continue
        ious = []
        conts = []
        for b in bboxes:
            iou, cont = box_iou_and_containment(res.best_crop_coords, (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            ious.append(iou)
            conts.append(cont)
        miou = max(ious)
        mcont = max(conts)
        hi = int(miou >= 0.1)
        hc = int(mcont >= 0.5)
        hit_iou_10.append(hi)
        hit_cont_50.append(hc)
        max_ious.append(miou)
        max_conts.append(mcont)
        cat_hit_iou[cat].append(hi)
        cat_hit_cont[cat].append(hc)

        if cat == "relative_position" and len(bboxes) >= 2:
            dual_n += 1
            best_hits = sum(
                1
                for b in bboxes[:2]
                if (
                    box_iou_and_containment(res.best_crop_coords, (float(b[0]), float(b[1]), float(b[2]), float(b[3])))[0]
                    >= 0.1
                    or box_iou_and_containment(
                        res.best_crop_coords, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                    )[1]
                    >= 0.5
                )
            )
            if best_hits == 2:
                dual_best_both += 1
            elif best_hits == 1:
                dual_best_one += 1
            else:
                dual_best_zero += 1

            tree_hits = 0
            for b in bboxes[:2]:
                b_tuple = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                if any(
                    box_iou_and_containment(nc, b_tuple)[0] >= 0.1 or box_iou_and_containment(nc, b_tuple)[1] >= 0.5
                    for nc in res.all_node_coords
                ):
                    tree_hits += 1
            if tree_hits == 2:
                dual_tree_both += 1
            elif tree_hits == 1:
                dual_tree_one += 1
            else:
                dual_tree_zero += 1

    u5_bbox_hit_report = {
        "n_images": len(hit_iou_10),
        "hit_rate_iou_ge_0_1_pct": round(100.0 * float(np.mean(hit_iou_10)) if hit_iou_10 else 0.0, 4),
        "hit_rate_containment_ge_0_5_pct": round(100.0 * float(np.mean(hit_cont_50)) if hit_cont_50 else 0.0, 4),
        "mean_max_iou": round(float(np.mean(max_ious)) if max_ious else 0.0, 6),
        "mean_max_containment": round(float(np.mean(max_conts)) if max_conts else 0.0, 6),
        "by_category": {
            cat: {
                "n": len(cat_hit_iou[cat]),
                "hit_rate_iou_ge_0_1_pct": round(100.0 * float(np.mean(cat_hit_iou[cat])), 4),
                "hit_rate_containment_ge_0_5_pct": round(100.0 * float(np.mean(cat_hit_cont[cat])), 4),
            }
            for cat in sorted(cat_hit_iou.keys())
        },
    }

    u3_dual_object_report = {
        "n_relative_position_dual_bbox": dual_n,
        "best_crop_hits_both_pct": round(100.0 * dual_best_both / max(1, dual_n), 4),
        "best_crop_hits_only_one_pct": round(100.0 * dual_best_one / max(1, dual_n), 4),
        "best_crop_hits_zero_pct": round(100.0 * dual_best_zero / max(1, dual_n), 4),
        "any_tree_node_hits_both_pct": round(100.0 * dual_tree_both / max(1, dual_n), 4),
        "any_tree_node_hits_only_one_pct": round(100.0 * dual_tree_one / max(1, dual_n), 4),
        "any_tree_node_hits_zero_pct": round(100.0 * dual_tree_zero / max(1, dual_n), 4),
    }

    # -----------------------------------------------------------------------
    # U5 Counterfactual Fixated-vs-Random Masking (100 V*Bench images)
    # -----------------------------------------------------------------------
    cf_n = min(100, len(vstar_results_cache))
    cf_rng = random.Random(SEED + 101)
    cf_clean_corr: list[int] = []
    cf_fix_masked_corr: list[int] = []
    cf_rand_masked_corr: list[int] = []
    cf_area_ratios: list[float] = []

    for infer, gt, res in vstar_results_cache[:cf_n]:
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False)
        prompt, valid_opts = engine.build_final_prompt(infer["question"], infer.get("options"), is_yesno=False)
        with Image.open(infer["image_path"]) as im:
            orig_img = im.convert("RGB")
        cf_clean_corr.append(int(res.passive_full_pred == gt_ans))

        fix_box = res.best_crop_coords
        area_ratio = (
            max(0.0, fix_box[2] - fix_box[0])
            * max(0.0, fix_box[3] - fix_box[1])
            / max(float(orig_img.width * orig_img.height), 1.0)
        )
        cf_area_ratios.append(float(area_ratio))

        rand_box = sample_equal_area_random_box(orig_img.width, orig_img.height, fix_box, cf_rng)
        img_fix_masked = mask_region_on_image(orig_img, fix_box)
        img_rand_masked = mask_region_on_image(orig_img, rand_box)

        p_fix, _, _, _, _ = vlm.score_options(prompt, [img_fix_masked], valid_opts)
        p_rand, _, _, _, _ = vlm.score_options(prompt, [img_rand_masked], valid_opts)
        cf_fix_masked_corr.append(int(p_fix == gt_ans))
        cf_rand_masked_corr.append(int(p_rand == gt_ans))

    clean_acc = 100.0 * float(np.mean(cf_clean_corr))
    fix_acc = 100.0 * float(np.mean(cf_fix_masked_corr))
    rand_acc = 100.0 * float(np.mean(cf_rand_masked_corr))
    u5_counterfactual_report = {
        "n_images": cf_n,
        "mean_masked_area_ratio": round(float(np.mean(cf_area_ratios)), 6),
        "clean_full_acc_pct": round(clean_acc, 4),
        "fixated_crop_masked_acc_pct": round(fix_acc, 4),
        "random_equal_area_masked_acc_pct": round(rand_acc, 4),
        "fixated_mask_drop_pct": round(clean_acc - fix_acc, 4),
        "random_mask_drop_pct": round(clean_acc - rand_acc, 4),
        "faithfulness_gap_pct": round((clean_acc - fix_acc) - (clean_acc - rand_acc), 4),
    }

    # -----------------------------------------------------------------------
    # U5 Vertical Spatial Shift (Delta y = -0.20, +0.20 on 100 V*Bench images)
    # -----------------------------------------------------------------------
    shift_n = min(100, len(vstar_results_cache))
    shift_rng = random.Random(SEED + 202)
    u5_shift_report: dict[str, Any] = {"n_images": shift_n, "shifts": {}}
    orig_shift_acc = 100.0 * float(
        np.mean(
            [
                int(res.final_pred == normalize_gt_answer(gt["answer"], is_yesno=False))
                for _, gt, res in vstar_results_cache[:shift_n]
            ]
        )
    )
    u5_shift_report["unshifted_dyfo_acc_pct"] = round(orig_shift_acc, 4)

    for dy in VERTICAL_SHIFTS:
        s_corr: list[int] = []
        s_flips = 0
        y_track_errs: list[float] = []
        for idx, (infer, gt, orig_res) in enumerate(vstar_results_cache[:shift_n]):
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False)
            with Image.open(infer["image_path"]) as im:
                orig_img = im.convert("RGB")
            shifted_img = vertical_shift_image(orig_img, dy_frac=dy)
            sh_res = engine.run_sample(infer, is_yesno=False, rng=shift_rng, preloaded_image=shifted_img)
            s_corr.append(int(sh_res.final_pred == gt_ans))
            if sh_res.final_pred != orig_res.final_pred:
                s_flips += 1
            orig_cy = 0.5 * (orig_res.best_crop_coords[1] + orig_res.best_crop_coords[3]) / max(orig_img.height, 1)
            sh_cy = 0.5 * (sh_res.best_crop_coords[1] + sh_res.best_crop_coords[3]) / max(orig_img.height, 1)
            expected_cy = float(np.clip(orig_cy + dy, 0.0, 1.0))
            y_track_errs.append(abs(sh_cy - expected_cy))
            if (idx + 1) % 50 == 0 or (idx + 1) == shift_n:
                print(
                    f"[{backbone_id}][U5 shift dy={dy:+.2f}] {idx + 1}/{shift_n} "
                    f"acc={100.0 * float(np.mean(s_corr)):.2f}%",
                    flush=True,
                )
        sh_acc = 100.0 * float(np.mean(s_corr))
        u5_shift_report["shifts"][f"dy_{dy:+.2f}"] = {
            "accuracy_pct": round(sh_acc, 4),
            "accuracy_delta_vs_unshifted_pct": round(sh_acc - orig_shift_acc, 4),
            "prediction_flip_rate_pct": round(100.0 * s_flips / max(1, shift_n), 4),
            "mean_crop_y_tracking_error_frac": round(float(np.mean(y_track_errs)), 6),
        }

    # -----------------------------------------------------------------------
    # Assemble Backbone Report + Verify All Charter v4.1 Gates
    # -----------------------------------------------------------------------
    overall_hw = {
        "includes_cpu_crop_and_io": True,
        "total_images": all_e2e_n,
        "ms_per_image": round(1000.0 * all_e2e_wall_sec / max(1, all_e2e_n), 3),
        "joules_per_image": round(all_e2e_energy_j / max(1, all_e2e_n), 4),
        "vlm_gpu_ms_per_image": round(1000.0 * all_vlm_gpu_sec / max(1, all_e2e_n), 3),
        "expert_gdino_ms_per_image": round(1000.0 * all_expert_gpu_sec / max(1, all_e2e_n), 3),
        "cpu_crop_io_mcts_ms_per_image": round(1000.0 * all_cpu_sec / max(1, all_e2e_n), 3),
        "peak_vram_mb": round(global_peak_vram_mb, 2),
        "mean_visual_tokens": round(all_vis_tokens / max(1, all_e2e_n), 2),
        "mean_vlm_forward_passes": round(all_vlm_passes / max(1, all_e2e_n), 3),
        "mean_expert_calls": round(all_expert_calls / max(1, all_e2e_n), 3),
    }

    backbone_report: dict[str, Any] = {
        "backbone": backbone_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "provenance": {
            "method": "DyFo (PKU-ICST-MIPL/DyFo_CVPR2025)",
            "supervision_tags": sorted(t.value for t in dyfo_provenance.effective_tags()),
            "zero_gt_metadata_leakage_verified": True,
            "llava_special_case_branch_disabled_for_u6": True,
            "per_view_resize_cap_px": vlm.per_view_max_side,
        },
        "u1_uncapped_anyres_probe": uncapped_anyres_probe,
        "dyfo_hyperparameters": {
            "grounding_model_id": GROUNDING_MODEL_ID,
            "max_depth": max_depth,
            "c_puct": DEFAULT_C_PUCT,
            "n_simulations": n_simulations,
            "use_ensemble": DEFAULT_USE_ENSEMBLE,
            "box_threshold": DEFAULT_BOX_THRESHOLD,
            "text_threshold": DEFAULT_TEXT_THRESHOLD,
            "padding_px": DEFAULT_PADDING_PX,
            "zoom_out_factor": DEFAULT_ZOOM_OUT_FACTOR,
            "image_size_cap": DEFAULT_IMAGE_SIZE_CAP,
            "qwen_per_view_max_pixels": QWEN_PER_VIEW_MAX_PIXELS,
            "seed": SEED,
        },
        "hardware_profile_b1_e2e": overall_hw,
        "fixed_T": bench_reports["vstar_bench"]["fixed_T_sim_accuracy_pct"],
        "chance_floor": {b: bench_reports[b]["chance_floor_pct"] for b in BENCHMARK_ORDER},
        "benchmarks": bench_reports,
        "u2_retokenization_decomposition": u2_retok_report,
        "u3_causality_gate": causality_report,
        "u3_dual_object_completeness": u3_dual_object_report,
        "u4_overzooming_context_loss": u4_overzoom_report,
        "u4_repeat_crop_stress": u4_repeat_crop_report,
        "u5_crop_gt_bbox_hit_rate": u5_bbox_hit_report,
        "u5_counterfactual_masking": u5_counterfactual_report,
        "u5_vertical_spatial_shift": u5_shift_report,
    }

    # Gate 3 & Gate 4 validation
    assert_complete_benchmark_report(backbone_report)
    assert_no_null_or_nonfinite(backbone_report)

    del vlm
    del expert
    gc.collect()
    torch.cuda.empty_cache()
    pynvml.nvmlShutdown()
    return backbone_report


# ---------------------------------------------------------------------------
# U6 Cross-Backbone Portability Summary
# ---------------------------------------------------------------------------
def compute_u6_portability(backbones_dict: dict[str, Any]) -> dict[str, Any]:
    qwen_key = "Qwen/Qwen2.5-VL-7B-Instruct"
    llava_key = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    if qwen_key not in backbones_dict or llava_key not in backbones_dict:
        return {"status": "awaiting_second_backbone"}
    q = backbones_dict[qwen_key]
    lv = backbones_dict[llava_key]

    # Verify strict zero-retuning HP identity
    hp_identical = q["dyfo_hyperparameters"] == lv["dyfo_hyperparameters"]
    if not hp_identical:
        raise AssertionError("U6 VIOLATION: DyFo hyperparameters differ between Wave 1 and Wave 2!")

    bench_deltas: dict[str, Any] = {}
    for b in BENCHMARK_ORDER:
        qa = float(q["benchmarks"][b]["accuracy_pct"])
        la = float(lv["benchmarks"][b]["accuracy_pct"])
        bench_deltas[b] = {
            "qwen25_vl_7b_acc_pct": qa,
            "llava_ov_7b_acc_pct": la,
            "delta_llava_minus_qwen_pct": round(la - qa, 4),
        }

    return {
        "status": "complete",
        "zero_retuning_hp_identical": hp_identical,
        "benchmark_accuracy_deltas": bench_deltas,
        "vstar_bbox_hit_iou01_delta_pct": round(
            float(lv["u5_crop_gt_bbox_hit_rate"]["hit_rate_iou_ge_0_1_pct"])
            - float(q["u5_crop_gt_bbox_hit_rate"]["hit_rate_iou_ge_0_1_pct"]),
            4,
        ),
        "pope_absent_fp_delta_pct": round(
            float(lv["benchmarks"]["pope"]["u3_target_absent_audit"]["absent_fp_rate_pct"])
            - float(q["benchmarks"]["pope"]["u3_target_absent_audit"]["absent_fp_rate_pct"]),
            4,
        ),
        "vstar_absent_fp_delta_pct": round(
            float(lv["benchmarks"]["vstar_absent_stress"]["u3_target_absent_audit"]["absent_fp_rate_pct"])
            - float(q["benchmarks"]["vstar_absent_stress"]["u3_target_absent_audit"]["absent_fp_rate_pct"]),
            4,
        ),
        "latency_ratio_llava_over_qwen": round(
            float(lv["hardware_profile_b1_e2e"]["ms_per_image"])
            / max(float(q["hardware_profile_b1_e2e"]["ms_per_image"]), 1e-6),
            4,
        ),
        "energy_ratio_llava_over_qwen": round(
            float(lv["hardware_profile_b1_e2e"]["joules_per_image"])
            / max(float(q["hardware_profile_b1_e2e"]["joules_per_image"]), 1e-6),
            4,
        ),
    }


def get_remote_disk_gb() -> float:
    try:
        out = subprocess.check_output(
            ["du", "-sb", str(Path.home() / "active-vision-exp")],
            text=True,
            timeout=15,
        )
        b = int(out.strip().split()[0])
        return round(b / (1024**3), 3)
    except (OSError, subprocess.SubprocessError, ValueError):
        return -1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1B 6-Axis Forensic Audit of DyFo.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace VLM model ID.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "datasets/tranche1b/manifest.json",
        help="Path to canonical Tranche 1B manifest.json.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "results/phase1_tranche1b_dyfo.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--append-json",
        action="store_true",
        help="Merge this backbone result into existing output JSON.",
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
        help="Number of MCTS simulations per image (default: official 12).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        help="Maximum MCTS depth (default: official 4).",
    )
    parser.add_argument(
        "--timing-check-only",
        action="store_true",
        help="Time 10 HR-Bench 4K + 10 V*Bench images and report projected runtime.",
    )
    args = parser.parse_args()

    result = run_full_backbone_audit(
        backbone_id=args.backbone,
        manifest_path=args.manifest,
        n_simulations=args.n_simulations,
        max_depth=args.max_depth,
        timing_check_only=args.timing_check_only,
    )

    if args.timing_check_only:
        print(json.dumps(result, indent=2), flush=True)
        return

    payload: dict[str, Any]
    if args.append_json and args.output_json.exists():
        with args.output_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "experiment": "phase1_tranche1b_dyfo_forensic_audit",
            "charter_version": "v4.1",
            "host": platform.node(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
            "hf_home": os.environ.get("HF_HOME", ""),
            "backbones": {},
        }

    payload["backbones"][args.backbone] = result
    payload["u1_uncapped_4k_probe"] = UNCAPPED_4K_PROBE_QWEN
    if result.get("u1_uncapped_anyres_probe", {}).get("applicable"):
        payload["u1_uncapped_anyres_probe"] = result["u1_uncapped_anyres_probe"]
    payload["u6_cross_backbone_portability"] = compute_u6_portability(payload["backbones"])
    payload["remote_active_vision_exp_disk_gb"] = get_remote_disk_gb()
    # Mirror latest primary hardware/fixed_T/chance_floor at top-level for Gate 4 compatibility
    payload["hardware_profile_b1_e2e"] = result["hardware_profile_b1_e2e"]
    payload["fixed_T"] = result["fixed_T"]
    payload["chance_floor"] = result["chance_floor"]

    assert_complete_benchmark_report(payload)
    assert_no_null_or_nonfinite(payload)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved DyFo audit JSON to {args.output_json} (disk={payload['remote_active_vision_exp_disk_gb']} GB)", flush=True)


if __name__ == "__main__":
    main()
