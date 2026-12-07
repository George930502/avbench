#!/usr/bin/env python3
"""Phase 1 Tranche 1C Wave 2: 6-Axis (U1-U6) Forensic Audit of ZwZ-7B (inclusionAI/ZwZ-7B).

Research Charter v4.1 compliant forensic audit of `inclusionAI/ZwZ-7B`, a single-pass
region-to-image RL-distilled ("Zooming without Zooming") model built on `Qwen2.5-VL-7B`:

  - Faithful Official Protocol (`third_party/ZwZ/mm-eval/infer_without_tool.py`):
    * Official ZwZ system prompt requiring reasoning + `<answer>...</answer>`
    * `min_pixels=65536, max_pixels=16777216`
    * Greedy decoding (`do_sample=False`, `max_new_tokens=512`, `stop_strings=["</answer>"]`)
  - Parallel Single-Pass `no-CoT` Direct Option-Logit Scoring (Tranche 1B parity):
    * Provides calibrated option probabilities (ECE, Brier, AUROC) and a direct `Fixed-T`
      baseline to measure whether ZwZ's CoT reasoning rescues (`W1->C_final`) or degrades
      (`C1->W_final`) accuracy on the exact same model weights.
  - All 6 Axes (U1-U6):
    * U1: Dedicated B=1 E2E wall-clock ms/img & 50 Hz NVML J/img (`vstar_bench` 50 +
      `hrbench_4k` 30, `includes_cpu_crop_and_io: true`), explicitly comparing CoT generation
      vs. no-CoT direct logit pass, peak VRAM, visual tokens, and generated CoT tokens.
    * U2: Full 4 benchmarks (1,091 images, zero subsampling) vs. Blind text-only ZwZ-7B,
      no-CoT direct logit ZwZ-7B, Passive Qwen2.5-VL-7B, and exact chance floors; plus
      controlled `vstar_bench` re-tokenization decomposition (448px vs 448px+upsampled GT crop
      vs native GT crop vs 448px+native GT crop).
    * U3: `POPE` 300 & `vstar_absent_stress` 200 (present/absent acc, absent FP, CoT token
      length asymmetry on present vs absent, ECE/AUROC), `vstar_bench` RP & `hrbench_4k` FCP
      dual-object accuracy, and Gate 1 `assert_strict_causality`.
    * U4: `no-CoT -> CoT` transition anatomy (`C1->W_final` vs `W1->C_final`, exact McNemar's
      test), over-zooming global-context loss (`native_gt_crop_only` vs `full+crop`), and
      Repeat-Crop `k=1..4` (`N=50`) stability.
    * U5: Counterfactual GT-region vs. equal-area random-region masking (`N=100`, testing
      implicit spatial faithfulness without explicit zooming) and vertical spatial shift
      (`dy=-0.20, +0.20`, `N=100`), evaluated under BOTH CoT and no-CoT.
    * U6: Direct delta vs. base `Qwen2.5-VL-7B` across all 4 benchmarks (distillation
      generalization vs. alignment tax) + structural backbone-coupling analysis.

Quality gates:
  - Enforces `assert_strict_causality`, `assert_no_forbidden_metadata`,
    `assert_no_null_or_nonfinite`, and `assert_complete_benchmark_report` from
    `experiments/tests/verify_scientific_invariants.py`.
  - Crash-proof per-stage checkpointing (`zwz_ckpt.json`), deleted after verified final write.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import transformers
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

# Ensure verify_scientific_invariants is importable in both local and remote layouts.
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

DEFAULT_MODEL_ID = "inclusionAI/ZwZ-7B"
DEFAULT_MANIFEST = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "datasets/tranche1b/manifest.json")
DEFAULT_PASSIVE_CONTROLS = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1b_passive_controls.json")
DEFAULT_OUTPUT_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1c_zwz.json")
DEFAULT_CKPT_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/zwz_ckpt.json")

BENCHMARK_ORDER = ("vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress")
MCQ_LETTERS = ("A", "B", "C", "D")
YESNO_LABELS = ("Yes", "No")
REPEAT_CROP_KS = (1, 2, 3, 4)
VERTICAL_SHIFTS = (-0.20, 0.20)
IMAGENET_MEAN_RGB_U8 = (124, 116, 104)

# Official ZwZ protocol (`third_party/ZwZ/mm-eval/infer_without_tool.py`)
ZWZ_SYSTEM_PROMPT = (
    "You are a helpful assistant.\n"
    " The assistant first thinks about the reasoning process in the mind and then provides "
    "the user with the answer. The answer are enclosed within <answer> </answer> tags, "
    "respectively, i.e., reasoning process here <answer> answer here </answer>"
)
ZWZ_MIN_PIXELS = 65536
ZWZ_MAX_PIXELS = 16777216
ZWZ_MAX_NEW_TOKENS = 512
ZWZ_STOP_STRINGS = ["</answer>"]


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
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        energy_j = float(trapz_fn(ws, ts))
        avg_w = energy_j / max(duration, 1e-9)
        return {
            "duration_sec": duration,
            "energy_joules": energy_j,
            "avg_power_w": avg_w,
            "peak_power_w": float(ws.max()),
            "num_samples": float(len(ws)),
        }


def measure_idle_power_w(device_index: int = 0, duration_sec: float = 1.0) -> float:
    mon = NVMLPowerMonitor(device_index=device_index, interval_sec=0.02)
    mon.start()
    time.sleep(duration_sec)
    stats = mon.stop()
    return round(float(stats["avg_power_w"]), 2)


# ---------------------------------------------------------------------------
# Pure-NumPy Statistics: Calibration, Discrimination, Wilson CI, Exact McNemar
# ---------------------------------------------------------------------------


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_brier(confidences: np.ndarray, correct: np.ndarray) -> float:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    return float(np.mean((conf - corr) ** 2)) if len(conf) > 0 else 0.0


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    u_stat = float(ranks[y == 1].sum()) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 4), round(100.0 * min(1.0, center + half), 4))


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar's test p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities P(X <= k) for X ~ Bin(n, 0.5)
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_prob)
    return float(min(1.0, 2.0 * tail))


# ---------------------------------------------------------------------------
# Image Geometry, Matched Oracle Crops, Counterfactual Masking & Spatial Shift
# ---------------------------------------------------------------------------


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img.copy()
    scale = max_side / float(longest)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=Image.Resampling.BICUBIC)


def _expand_and_clip_box_xywh(
    bbox_xywh: list[float] | tuple[float, ...],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.15,
    min_crop_side: int = 112,
) -> tuple[int, int, int, int]:
    bx, by, bw, bh = float(bbox_xywh[0]), float(bbox_xywh[1]), float(bbox_xywh[2]), float(bbox_xywh[3])
    if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
        bx *= img_w
        by *= img_h
        bw *= img_w
        bh *= img_h

    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    target_w = max(bw * (1.0 + 2.0 * pad_ratio), float(min(min_crop_side, img_w)))
    target_h = max(bh * (1.0 + 2.0 * pad_ratio), float(min(min_crop_side, img_h)))

    x1 = cx - 0.5 * target_w
    y1 = cy - 0.5 * target_h
    x2 = cx + 0.5 * target_w
    y2 = cy + 0.5 * target_h

    if x1 < 0:
        x2 = min(float(img_w), x2 - x1)
        x1 = 0.0
    if y1 < 0:
        y2 = min(float(img_h), y2 - y1)
        y1 = 0.0
    if x2 > img_w:
        x1 = max(0.0, x1 - (x2 - img_w))
        x2 = float(img_w)
    if y2 > img_h:
        y1 = max(0.0, y1 - (y2 - img_h))
        y2 = float(img_h)

    ix1 = max(0, min(img_w - 1, math.floor(x1)))
    iy1 = max(0, min(img_h - 1, math.floor(y1)))
    ix2 = max(ix1 + 1, min(img_w, math.ceil(x2)))
    iy2 = max(iy1 + 1, min(img_h, math.ceil(y2)))
    return ix1, iy1, ix2, iy2


def build_matched_gt_crops(
    native_img: Image.Image,
    low_res_img: Image.Image,
    bboxes_xywh: list[list[float]],
    pad_ratio: float = 0.15,
    min_crop_side: int = 112,
) -> tuple[list[Image.Image], list[Image.Image]]:
    w_nat, h_nat = native_img.size
    w_lr, h_lr = low_res_img.size

    if not bboxes_xywh:
        bboxes_xywh = [[0.25 * w_nat, 0.25 * h_nat, 0.5 * w_nat, 0.5 * h_nat]]

    native_crops: list[Image.Image] = []
    upsampled_crops: list[Image.Image] = []
    for bbox in bboxes_xywh:
        x1, y1, x2, y2 = _expand_and_clip_box_xywh(
            bbox, img_w=w_nat, img_h=h_nat, pad_ratio=pad_ratio, min_crop_side=min_crop_side
        )
        nat_crop = native_img.crop((x1, y1, x2, y2))

        lx1 = max(0, min(w_lr - 1, math.floor((x1 / w_nat) * w_lr)))
        ly1 = max(0, min(h_lr - 1, math.floor((y1 / h_nat) * h_lr)))
        lx2 = max(lx1 + 1, min(w_lr, math.ceil((x2 / w_nat) * w_lr)))
        ly2 = max(ly1 + 1, min(h_lr, math.ceil((y2 / h_nat) * h_lr)))

        lr_patch = low_res_img.crop((lx1, ly1, lx2, ly2))
        up_crop = lr_patch.resize(nat_crop.size, resample=Image.Resampling.BICUBIC)
        native_crops.append(nat_crop)
        upsampled_crops.append(up_crop)

    return native_crops, upsampled_crops


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def mask_boxes_on_image(
    img: Image.Image,
    boxes_xyxy: list[tuple[float, float, float, float]],
    fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB_U8,
) -> tuple[Image.Image, float]:
    """Mask one or more xyxy regions on an image and return (masked_img, masked_area_ratio)."""
    arr = np.asarray(img, dtype=np.uint8).copy()
    mask_bool = np.zeros((img.height, img.width), dtype=bool)
    fill_arr = np.array(fill_rgb, dtype=np.uint8)
    for box in boxes_xyxy:
        x1 = max(0, min(img.width, round(box[0])))
        y1 = max(0, min(img.height, round(box[1])))
        x2 = max(x1, min(img.width, round(box[2])))
        y2 = max(y1, min(img.height, round(box[3])))
        arr[y1:y2, x1:x2] = fill_arr
        mask_bool[y1:y2, x1:x2] = True
    area_ratio = float(mask_bool.mean()) if mask_bool.size > 0 else 0.0
    return Image.fromarray(arr, mode="RGB"), area_ratio


def sample_equal_area_random_boxes(
    width: int,
    height: int,
    ref_boxes_xyxy: list[tuple[float, float, float, float]],
    rng: random.Random,
) -> list[tuple[float, float, float, float]]:
    """Sample equal-(w, h) random boxes disjoint (minimum IoU) from ref_boxes_xyxy."""
    rand_boxes: list[tuple[float, float, float, float]] = []
    for ref in ref_boxes_xyxy:
        bw = max(1, min(width, round(ref[2] - ref[0])))
        bh = max(1, min(height, round(ref[3] - ref[1])))
        if bw >= width and bh >= height:
            rand_boxes.append((0.0, 0.0, float(width), float(height)))
            continue
        best_box = (0.0, 0.0, float(bw), float(bh))
        best_iou = 2.0
        for _ in range(30):
            rx1 = rng.randint(0, max(0, width - bw))
            ry1 = rng.randint(0, max(0, height - bh))
            cand = (float(rx1), float(ry1), float(rx1 + bw), float(ry1 + bh))
            max_iou = max(_box_iou_xyxy(cand, rb) for rb in ref_boxes_xyxy)
            if max_iou < best_iou:
                best_iou = max_iou
                best_box = cand
                if max_iou == 0.0:
                    break
        rand_boxes.append(best_box)
    return rand_boxes


def vertical_shift_image(
    img: Image.Image,
    dy_frac: float,
    fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB_U8,
) -> Image.Image:
    """Shift image vertically by dy_frac * H using constant mean-RGB padding."""
    arr = np.asarray(img, dtype=np.uint8)
    h = arr.shape[0]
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
# Manifest Loading, Zero-Leakage Payload Separation & Answer Parsing
# ---------------------------------------------------------------------------


def load_manifest_benchmarks(manifest_path: str) -> dict[str, list[dict[str, Any]]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    benchmarks_raw = data.get("benchmarks", data)
    result: dict[str, list[dict[str, Any]]] = {}
    for bench_name in BENCHMARK_ORDER:
        if bench_name not in benchmarks_raw:
            raise KeyError(f"Benchmark '{bench_name}' missing from manifest {manifest_path}")
        entry = benchmarks_raw[bench_name]
        items = entry["items"] if isinstance(entry, dict) and "items" in entry else entry
        if not isinstance(items, list) or len(items) == 0:
            raise ValueError(f"Benchmark '{bench_name}' has empty items in manifest {manifest_path}")
        result[bench_name] = items
    return result


def split_inference_and_gt(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    gt = dict(item.get("gt_audit_only", {}))
    inf = item.get("inference", item)
    payload: dict[str, Any] = {
        "id": inf["id"],
        "image_path": inf["image_path"],
        "question": inf["question"],
        "options": inf.get("options", []),
        "category": inf.get("category", "unknown"),
    }
    if "split" in inf:
        payload["split"] = inf["split"]
    assert_no_forbidden_metadata(payload)
    return payload, gt


def is_yesno_benchmark(bench_name: str, payload: dict[str, Any]) -> bool:
    if bench_name in ("pope", "vstar_absent_stress"):
        return True
    opts = payload.get("options", [])
    if isinstance(opts, dict):
        return False
    if not opts:
        return True
    return {str(o).strip().lower() for o in opts} == {"yes", "no"}


def get_mcq_option_items(options: Any) -> list[tuple[str, str]]:
    if isinstance(options, dict):
        items: list[tuple[str, str]] = []
        for letter in MCQ_LETTERS:
            if letter in options:
                items.append((letter, str(options[letter]).strip()))
        if not items:
            for k, v in sorted(options.items()):
                items.append((str(k).strip().upper(), str(v).strip()))
        return items
    if isinstance(options, list):
        return [(MCQ_LETTERS[i], str(opt).strip()) for i, opt in enumerate(options) if i < len(MCQ_LETTERS)]
    return []


def normalize_gt_answer(raw_answer: Any, is_yesno: bool, options: Any = None) -> str:
    ans = str(raw_answer).strip()
    if is_yesno:
        low = ans.lower()
        if low in ("yes", "y", "1", "true", "present"):
            return "Yes"
        if low in ("no", "n", "0", "false", "absent"):
            return "No"
        raise ValueError(f"Unrecognized Yes/No GT answer: {raw_answer!r}")

    cleaned = ans.lstrip("(").rstrip(").").strip().upper()
    if cleaned in MCQ_LETTERS:
        return cleaned
    if len(cleaned) >= 1 and cleaned[0] in MCQ_LETTERS and (len(cleaned) == 1 or cleaned[1] in (".", ")", " ")):
        return cleaned[0]
    for letter, opt_text in get_mcq_option_items(options):
        if opt_text.lower() == ans.lower():
            return letter
    raise ValueError(f"Unrecognized MCQ GT answer: {raw_answer!r} for options={options!r}")


def format_prompt_nocot(payload: dict[str, Any], is_yesno: bool, image_mode: str = "single") -> str:
    """Exact Tranche 1B single-token option-logit prompt format."""
    question = str(payload["question"]).strip()
    if is_yesno:
        if "yes or no" not in question.lower():
            return f"{question}\nAnswer with Yes or No directly."
        return f"{question}\nAnswer with a single word: Yes or No."

    option_items = get_mcq_option_items(payload.get("options", {}))
    option_lines: list[str] = []
    for letter, opt_str in option_items:
        if opt_str.startswith((f"{letter}.", f"({letter})", f"{letter})")):
            option_lines.append(opt_str)
        else:
            option_lines.append(f"{letter}. {opt_str}")

    prefix = ""
    if image_mode == "full_plus_crops":
        prefix = (
            "The first image is a low-resolution full view of the scene, followed by zoomed-in crop(s) "
            "of relevant region(s). Use both the global view and the crop(s) to answer the question.\n"
        )
    elif image_mode == "crop_only":
        prefix = "Answer the following question based on the provided cropped image region(s).\n"

    opts_block = "\n".join(option_lines)
    return f"{prefix}{question}\n{opts_block}\nAnswer with the option's letter from the given choices directly."


def format_prompt_zwz_cot(payload: dict[str, Any], is_yesno: bool) -> str:
    """Format user query for official ZwZ-7B CoT `<answer>...</answer>` inference."""
    question = str(payload["question"]).strip()
    if is_yesno:
        if "yes or no" not in question.lower():
            return f"{question}\nPlease answer Yes or No inside <answer> </answer> tags."
        return f"{question}\nPlease provide your final answer (Yes or No) inside <answer> </answer> tags."

    option_items = get_mcq_option_items(payload.get("options", {}))
    option_lines: list[str] = []
    for letter, opt_str in option_items:
        if opt_str.startswith((f"{letter}.", f"({letter})", f"{letter})")):
            option_lines.append(opt_str)
        else:
            option_lines.append(f"{letter}. {opt_str}")
    opts_block = "\n".join(option_lines)
    return (
        f"{question}\n{opts_block}\n"
        "Please provide the option's letter from the given choices inside <answer> </answer> tags."
    )


def parse_zwz_answer(
    raw_text: str,
    is_yesno: bool,
    options: Any = None,
) -> tuple[str, bool, str]:
    """Parse ZwZ-7B `<answer>...</answer>` output into ('Yes'|'No'|'A'..'D'|'INVALID', has_tag, extracted)."""
    text = raw_text.strip()
    m_closed = re.search(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if m_closed:
        extracted = m_closed.group(1).strip()
        has_tag = True
        if not extracted:
            # Handle ZwZ empty-tag formatting (e.g. "No <answer> </answer>"): fall back to surrounding text
            extracted = re.sub(r"</?answer>", " ", text, flags=re.IGNORECASE).strip()
    else:
        m_open = re.search(r"<answer>(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
        if m_open:
            extracted = m_open.group(1).strip()
            has_tag = True
            if not extracted:
                extracted = re.sub(r"</?answer>", " ", text, flags=re.IGNORECASE).strip()
        else:
            extracted = text
            has_tag = False

    if is_yesno:
        low = extracted.lower().strip(" .!?,;:\"'()")
        if low in ("yes", "y", "true"):
            return "Yes", has_tag, extracted
        if low in ("no", "n", "false"):
            return "No", has_tag, extracted
        m_start = re.match(r"^\s*(yes|no)\b", extracted, flags=re.IGNORECASE)
        if m_start:
            return ("Yes" if m_start.group(1).lower() == "yes" else "No"), has_tag, extracted
        matches = re.findall(r"\b(yes|no)\b", extracted, flags=re.IGNORECASE)
        if matches:
            return ("Yes" if matches[-1].lower() == "yes" else "No"), has_tag, extracted
        return "INVALID", has_tag, extracted

    # MCQ parsing
    option_items = get_mcq_option_items(options)
    valid_letters = [lbl for lbl, _ in option_items] if option_items else list(MCQ_LETTERS)
    valid_set = set(valid_letters)

    cleaned = extracted.strip()
    # Direct leading letter: "A", "(A)", "A.", "A)", "Option A"
    m_lead = re.match(r"^\s*(?:option\s*)?\(?([A-D])\)?(?:[\.\)\:\s]|$)", cleaned, flags=re.IGNORECASE)
    if m_lead and m_lead.group(1).upper() in valid_set:
        return m_lead.group(1).upper(), has_tag, extracted

    # Exact or substring match against option text inside <answer>
    ext_low = cleaned.lower().strip(" .!?,;:\"'()")
    for letter, opt_text in option_items:
        ot = opt_text.lower().strip(" .!?,;:\"'()")
        if ot and ext_low == ot:
            return letter, has_tag, extracted

    # Standalone letter token inside <answer> (prefer last if multiple, or explicit "answer is X")
    m_ans = re.search(r"(?:answer\s+is|choice\s+is|option)\s*\(?([A-D])\)?\b", cleaned, flags=re.IGNORECASE)
    if m_ans and m_ans.group(1).upper() in valid_set:
        return m_ans.group(1).upper(), has_tag, extracted

    letter_matches = [ch.upper() for ch in re.findall(r"\b([A-D])\b", cleaned) if ch.upper() in valid_set]
    if letter_matches:
        return letter_matches[-1], has_tag, extracted

    # Partial option text match as final fallback
    for letter, opt_text in option_items:
        ot = opt_text.lower().strip()
        if len(ot) >= 3 and ot in ext_low:
            return letter, has_tag, extracted

    return "INVALID", has_tag, extracted


# ---------------------------------------------------------------------------
# Unified ZwZ-7B Evaluator (Official CoT + No-CoT Direct Logit Scoring)
# ---------------------------------------------------------------------------


class ZwZEvaluator:
    """Evaluator for `inclusionAI/ZwZ-7B` supporting official CoT and no-CoT logit passes."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda:0") -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.device_index = self.device.index if self.device.index is not None else 0

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=ZWZ_MIN_PIXELS,
            max_pixels=ZWZ_MAX_PIXELS,
        )
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.image_token_id = getattr(self.model.config, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = getattr(self.model.config, "image_token_index", None)

        self.mcq_token_groups = self._build_option_token_groups(
            {"A": ["A", " A"], "B": ["B", " B"], "C": ["C", " C"], "D": ["D", " D"]}
        )
        self.yesno_token_groups = self._build_option_token_groups(
            {
                "Yes": ["Yes", " Yes", "yes", " yes", "YES"],
                "No": ["No", " No", "no", " no", "NO"],
            }
        )

    def _build_option_token_groups(self, surface_map: dict[str, list[str]]) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        seen: set[int] = set()
        for label, forms in surface_map.items():
            ids: list[int] = []
            for form in forms:
                toks = self.tokenizer.encode(form, add_special_tokens=False)
                if len(toks) == 1 and toks[0] not in seen:
                    ids.append(int(toks[0]))
                    seen.add(int(toks[0]))
            if not ids:
                toks = self.tokenizer.encode(label, add_special_tokens=False)
                ids.append(int(toks[0]))
            groups[label] = ids
        return groups

    def _prepare_inputs(
        self,
        prompt_text: str,
        images: list[Image.Image] | None,
        system_prompt: str | None = None,
    ) -> dict[str, torch.Tensor]:
        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})

        if images is None or len(images) == 0:
            messages.append({"role": "user", "content": [{"type": "text", "text": prompt_text}]})
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            try:
                inputs = self.processor(text=[text], return_tensors="pt", padding=False)
            except (TypeError, ValueError, KeyError):
                inputs = self.tokenizer([text], return_tensors="pt", padding=False)
        else:
            content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
            content.append({"type": "text", "text": prompt_text})
            messages.append({"role": "user", "content": content})
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=images, return_tensors="pt", padding=False)

        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    def _count_visual_tokens(self, inputs: dict[str, Any], has_images: bool) -> int:
        if not has_images:
            return 0
        input_ids = inputs.get("input_ids")
        if input_ids is not None and self.image_token_id is not None:
            cnt = int((input_ids == int(self.image_token_id)).sum().item())
            if cnt > 0:
                return cnt
        grid = inputs.get("image_grid_thw")
        if grid is not None:
            merge_size = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
            return int(sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid.tolist()))
        return 0

    def score_nocot_single(
        self,
        payload: dict[str, Any],
        images: list[Image.Image] | None,
        is_yesno: bool,
        image_mode: str = "single",
        pre_cpu_elapsed_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Fast single-pass no-CoT option-logit pass (exact Tranche 1B passive format)."""
        assert_no_forbidden_metadata(payload)

        t_start = time.perf_counter()
        prompt_text = format_prompt_nocot(payload, is_yesno=is_yesno, image_mode=image_mode)
        inputs = self._prepare_inputs(prompt_text, images, system_prompt=None)
        has_images = images is not None and len(images) > 0
        n_vis = self._count_visual_tokens(inputs, has_images=has_images)
        n_tot = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs, use_cache=False)
            last_logits = outputs.logits[0, -1, :].float()
        torch.cuda.synchronize(self.device)
        t_gpu1 = time.perf_counter()

        token_groups = self.yesno_token_groups if is_yesno else self.mcq_token_groups
        if is_yesno:
            labels = list(YESNO_LABELS)
        else:
            opt_items = get_mcq_option_items(payload.get("options", {}))
            labels = [lbl for lbl, _ in opt_items] if opt_items else list(MCQ_LETTERS)

        option_logits = []
        valid_token_set: set[int] = set()
        for lbl in labels:
            ids = token_groups[lbl]
            valid_token_set.update(ids)
            option_logits.append(torch.logsumexp(last_logits[ids], dim=0))

        probs = torch.softmax(torch.stack(option_logits), dim=0).cpu().numpy().astype(np.float64)
        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        confidence = float(probs[pred_idx])
        p_yes = float(probs[0]) if is_yesno else 0.0
        top1_in_valid = int(torch.argmax(last_logits).item()) in valid_token_set

        t_end = time.perf_counter()
        return {
            "pred": pred_label,
            "confidence": confidence,
            "p_yes": p_yes,
            "probs": {lbl: float(probs[i]) for i, lbl in enumerate(labels)},
            "top1_in_valid_options": bool(top1_in_valid),
            "e2e_ms": float((pre_cpu_elapsed_sec + (t_end - t_start)) * 1000.0),
            "gpu_ms": float((t_gpu1 - t_gpu0) * 1000.0),
            "visual_tokens": int(n_vis),
            "total_tokens": int(n_tot),
        }

    def generate_cot_single(
        self,
        payload: dict[str, Any],
        images: list[Image.Image] | None,
        is_yesno: bool,
        max_new_tokens: int = ZWZ_MAX_NEW_TOKENS,
        pre_cpu_elapsed_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Faithful official ZwZ-7B CoT generation with `<answer>...</answer>` stop_strings."""
        assert_no_forbidden_metadata(payload)

        t_start = time.perf_counter()
        prompt_text = format_prompt_zwz_cot(payload, is_yesno=is_yesno)
        inputs = self._prepare_inputs(prompt_text, images, system_prompt=ZWZ_SYSTEM_PROMPT)
        has_images = images is not None and len(images) > 0
        n_vis = self._count_visual_tokens(inputs, has_images=has_images)
        prompt_len = int(inputs["input_ids"].shape[1])

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()
        with torch.inference_mode():
            gen_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                stop_strings=ZWZ_STOP_STRINGS,
                tokenizer=self.tokenizer,
                use_cache=True,
            )
        torch.cuda.synchronize(self.device)
        t_gpu1 = time.perf_counter()

        new_ids = gen_ids[0, prompt_len:]
        n_gen_tokens = int(new_ids.shape[0])
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        pred, has_tag, extracted = parse_zwz_answer(raw_text, is_yesno=is_yesno, options=payload.get("options"))

        t_end = time.perf_counter()
        return {
            "pred": pred,
            "has_answer_tag": bool(has_tag),
            "parse_valid": bool(pred != "INVALID"),
            "extracted_answer": extracted[:120],
            "generated_tokens": int(n_gen_tokens),
            "hit_token_cap": bool(n_gen_tokens >= max_new_tokens and not has_tag),
            "e2e_ms": float((pre_cpu_elapsed_sec + (t_end - t_start)) * 1000.0),
            "gpu_ms": float((t_gpu1 - t_gpu0) * 1000.0),
            "visual_tokens": int(n_vis),
            "prompt_tokens": int(prompt_len),
        }

    def warmup(self, sample_payload: dict[str, Any], sample_image_path: str) -> None:
        self.score_nocot_single(sample_payload, images=None, is_yesno=False)
        with Image.open(sample_image_path) as im:
            small = resize_max_side(im.convert("RGB"), 448)
        self.score_nocot_single(sample_payload, images=[small], is_yesno=False)
        self.generate_cot_single(sample_payload, images=[small], is_yesno=False, max_new_tokens=32)
        torch.cuda.synchronize(self.device)


# ---------------------------------------------------------------------------
# Checkpoint Helpers
# ---------------------------------------------------------------------------


def load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(ckpt_path: Path, state: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_path, ckpt_path)


# ---------------------------------------------------------------------------
# Summary & Analysis Builders
# ---------------------------------------------------------------------------


def compute_chance_floor_pct(bench_name: str, items: list[dict[str, Any]]) -> float:
    first_payload, _ = split_inference_and_gt(items[0])
    if is_yesno_benchmark(bench_name, first_payload):
        return 50.0
    n_opts = [max(2, len(get_mcq_option_items(it.get("inference", it).get("options", {})))) for it in items]
    return float(100.0 * np.mean([1.0 / k for k in n_opts]))


def summarize_nocot_records(
    bench_name: str,
    records: list[dict[str, Any]],
    nvml_stats: dict[str, float],
    peak_vram_gb: float,
    peak_vram_reserved_gb: float,
    is_yesno: bool,
    provenance: ProvenanceRecord,
    exact_chance_floor_pct: float,
) -> dict[str, Any]:
    n = len(records)
    correct_arr = np.array([1.0 if r["correct"] else 0.0 for r in records], dtype=np.float64)
    conf_arr = np.array([r["confidence"] for r in records], dtype=np.float64)
    e2e_ms_arr = np.array([r["e2e_ms"] for r in records], dtype=np.float64)
    gpu_ms_arr = np.array([r["gpu_ms"] for r in records], dtype=np.float64)
    vis_tok_arr = np.array([r["visual_tokens"] for r in records], dtype=np.float64)
    tot_tok_arr = np.array([r["total_tokens"] for r in records], dtype=np.float64)
    valid_fmt_arr = np.array([1.0 if r["top1_in_valid_options"] else 0.0 for r in records], dtype=np.float64)

    n_corr = int(correct_arr.sum())
    acc_pct = float(100.0 * correct_arr.mean())
    ci_lo, ci_hi = wilson_ci_pct(n_corr, n)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[str(r["category"])].append(r)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat, cat_recs in sorted(by_cat.items()):
        cat_corr = np.array([1.0 if r["correct"] else 0.0 for r in cat_recs], dtype=np.float64)
        cat_conf = np.array([r["confidence"] for r in cat_recs], dtype=np.float64)
        category_breakdown[cat] = {
            "n": len(cat_recs),
            "accuracy_pct": round(float(100.0 * cat_corr.mean()), 4),
            "ece": round(compute_ece(cat_conf, cat_corr, n_bins=10), 6),
            "mean_visual_tokens": round(float(np.mean([r["visual_tokens"] for r in cat_recs])), 2),
        }

    yesno_metrics: dict[str, Any] = {}
    if is_yesno:
        gt_present = np.array([1 if r["gt"] == "Yes" else 0 for r in records], dtype=np.int64)
        pred_yes = np.array([1 if r["pred"] == "Yes" else 0 for r in records], dtype=np.int64)
        p_yes_arr = np.array([r["p_yes"] for r in records], dtype=np.float64)
        pres_mask = gt_present == 1
        abs_mask = gt_present == 0
        yesno_metrics = {
            "n_present": int(pres_mask.sum()),
            "n_absent": int(abs_mask.sum()),
            "present_accuracy_pct": round(float(100.0 * correct_arr[pres_mask].mean()) if pres_mask.any() else 0.0, 4),
            "absent_accuracy_pct": round(float(100.0 * correct_arr[abs_mask].mean()) if abs_mask.any() else 0.0, 4),
            "absent_false_positive_rate_pct": round(
                float(100.0 * pred_yes[abs_mask].mean()) if abs_mask.any() else 0.0, 4
            ),
            "yes_prediction_rate_pct": round(float(100.0 * pred_yes.mean()), 4),
            "auroc_present_vs_absent": round(compute_auroc(p_yes_arr, gt_present), 6),
        }
        if bench_name == "pope":
            by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in records:
                by_split[str(r.get("split", r.get("category", "unknown")))].append(r)
            split_breakdown: dict[str, dict[str, Any]] = {}
            for sp, sp_recs in sorted(by_split.items()):
                sp_corr = np.array([1.0 if r["correct"] else 0.0 for r in sp_recs], dtype=np.float64)
                sp_gt = np.array([1 if r["gt"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_py = np.array([1 if r["pred"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_p = np.array([r["p_yes"] for r in sp_recs], dtype=np.float64)
                sp_pres, sp_abs = sp_gt == 1, sp_gt == 0
                split_breakdown[sp] = {
                    "n": len(sp_recs),
                    "accuracy_pct": round(float(100.0 * sp_corr.mean()), 4),
                    "present_accuracy_pct": round(float(100.0 * sp_corr[sp_pres].mean()) if sp_pres.any() else 0.0, 4),
                    "absent_accuracy_pct": round(float(100.0 * sp_corr[sp_abs].mean()) if sp_abs.any() else 0.0, 4),
                    "absent_false_positive_rate_pct": round(
                        float(100.0 * sp_py[sp_abs].mean()) if sp_abs.any() else 0.0, 4
                    ),
                    "auroc_present_vs_absent": round(compute_auroc(sp_p, sp_gt), 6),
                }
            yesno_metrics["by_split"] = split_breakdown

    mean_e2e_ms = float(e2e_ms_arr.mean())
    mean_gpu_ms = float(gpu_ms_arr.mean())
    joules_per_image = float(nvml_stats["energy_joules"] / max(n, 1))

    report: dict[str, Any] = {
        "benchmark": bench_name,
        "n": n,
        "accuracy_pct": round(acc_pct, 4),
        "wilson_95ci_pct": [ci_lo, ci_hi],
        "chance_floor": round(exact_chance_floor_pct, 4),
        "gain_over_chance_pp": round(acc_pct - exact_chance_floor_pct, 4),
        "fixed_T": {"T1_nocot_direct_logit": round(acc_pct, 4)},
        "calibration_u3": {
            "ece_10bin": round(compute_ece(conf_arr, correct_arr, n_bins=10), 6),
            "brier_score": round(compute_brier(conf_arr, correct_arr), 6),
            "auroc_correct_vs_wrong": round(compute_auroc(conf_arr, correct_arr.astype(np.int64)), 6),
            "mean_confidence": round(float(conf_arr.mean()), 6),
            "top1_valid_option_rate_pct": round(float(100.0 * valid_fmt_arr.mean()), 4),
        },
        "tokens": {
            "mean_visual_tokens": round(float(vis_tok_arr.mean()), 2),
            "p50_visual_tokens": round(float(np.percentile(vis_tok_arr, 50)), 2),
            "p90_visual_tokens": round(float(np.percentile(vis_tok_arr, 90)), 2),
            "max_visual_tokens": int(vis_tok_arr.max()) if n > 0 else 0,
            "mean_total_tokens": round(float(tot_tok_arr.mean()), 2),
        },
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(mean_e2e_ms, 3),
            "p50_ms_per_image": round(float(np.percentile(e2e_ms_arr, 50)), 3),
            "p90_ms_per_image": round(float(np.percentile(e2e_ms_arr, 90)), 3),
            "gpu_only_ms_per_image": round(mean_gpu_ms, 3),
            "cpu_and_io_ms_per_image": round(max(0.0, mean_e2e_ms - mean_gpu_ms), 3),
            "joules_per_image": round(joules_per_image, 4),
            "total_energy_joules": round(float(nvml_stats["energy_joules"]), 3),
            "wall_duration_sec": round(float(nvml_stats["duration_sec"]), 3),
            "avg_power_w": round(float(nvml_stats["avg_power_w"]), 2),
            "peak_power_w": round(float(nvml_stats["peak_power_w"]), 2),
            "peak_vram_allocated_gb": round(float(peak_vram_gb), 3),
            "peak_vram_reserved_gb": round(float(peak_vram_reserved_gb), 3),
        },
        "category_breakdown": category_breakdown,
        "provenance": {
            "name": provenance.name,
            "effective_tags": sorted(t.value for t in provenance.effective_tags()),
        },
    }
    if yesno_metrics:
        report["yesno_u3"] = yesno_metrics
    assert_complete_benchmark_report(report)
    return report


def summarize_cot_records(
    bench_name: str,
    records: list[dict[str, Any]],
    nocot_acc_pct: float,
    nvml_stats: dict[str, float],
    peak_vram_gb: float,
    peak_vram_reserved_gb: float,
    is_yesno: bool,
    provenance: ProvenanceRecord,
    exact_chance_floor_pct: float,
) -> dict[str, Any]:
    n = len(records)
    correct_arr = np.array([1.0 if r["correct"] else 0.0 for r in records], dtype=np.float64)
    e2e_ms_arr = np.array([r["e2e_ms"] for r in records], dtype=np.float64)
    gpu_ms_arr = np.array([r["gpu_ms"] for r in records], dtype=np.float64)
    vis_tok_arr = np.array([r["visual_tokens"] for r in records], dtype=np.float64)
    gen_tok_arr = np.array([r["generated_tokens"] for r in records], dtype=np.float64)
    tag_arr = np.array([1.0 if r["has_answer_tag"] else 0.0 for r in records], dtype=np.float64)
    valid_arr = np.array([1.0 if r["parse_valid"] else 0.0 for r in records], dtype=np.float64)
    cap_arr = np.array([1.0 if r["hit_token_cap"] else 0.0 for r in records], dtype=np.float64)

    n_corr = int(correct_arr.sum())
    acc_pct = float(100.0 * correct_arr.mean())
    ci_lo, ci_hi = wilson_ci_pct(n_corr, n)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[str(r["category"])].append(r)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat, cat_recs in sorted(by_cat.items()):
        cat_corr = np.array([1.0 if r["correct"] else 0.0 for r in cat_recs], dtype=np.float64)
        cat_gen = np.array([r["generated_tokens"] for r in cat_recs], dtype=np.float64)
        category_breakdown[cat] = {
            "n": len(cat_recs),
            "accuracy_pct": round(float(100.0 * cat_corr.mean()), 4),
            "mean_generated_tokens": round(float(cat_gen.mean()), 2),
            "p50_generated_tokens": round(float(np.percentile(cat_gen, 50)), 2),
            "mean_visual_tokens": round(float(np.mean([r["visual_tokens"] for r in cat_recs])), 2),
        }

    yesno_metrics: dict[str, Any] = {}
    if is_yesno:
        gt_present = np.array([1 if r["gt"] == "Yes" else 0 for r in records], dtype=np.int64)
        pred_yes = np.array([1 if r["pred"] == "Yes" else 0 for r in records], dtype=np.int64)
        pred_no = np.array([1 if r["pred"] == "No" else 0 for r in records], dtype=np.int64)
        pres_mask = gt_present == 1
        abs_mask = gt_present == 0
        yes_pred_mask = pred_yes == 1
        no_pred_mask = pred_no == 1
        pres_toks = gen_tok_arr[pres_mask]
        abs_toks = gen_tok_arr[abs_mask]
        mean_pres_tok = float(pres_toks.mean()) if pres_toks.size > 0 else 0.0
        mean_abs_tok = float(abs_toks.mean()) if abs_toks.size > 0 else 0.0

        yesno_metrics = {
            "n_present": int(pres_mask.sum()),
            "n_absent": int(abs_mask.sum()),
            "present_accuracy_pct": round(float(100.0 * correct_arr[pres_mask].mean()) if pres_mask.any() else 0.0, 4),
            "absent_accuracy_pct": round(float(100.0 * correct_arr[abs_mask].mean()) if abs_mask.any() else 0.0, 4),
            "absent_false_positive_rate_pct": round(
                float(100.0 * pred_yes[abs_mask].mean()) if abs_mask.any() else 0.0, 4
            ),
            "yes_prediction_rate_pct": round(float(100.0 * pred_yes.mean()), 4),
            "cot_token_asymmetry": {
                "gt_present_mean_tokens": round(mean_pres_tok, 2),
                "gt_present_p50_tokens": round(float(np.percentile(pres_toks, 50)) if pres_toks.size > 0 else 0.0, 2),
                "gt_present_p90_tokens": round(float(np.percentile(pres_toks, 90)) if pres_toks.size > 0 else 0.0, 2),
                "gt_absent_mean_tokens": round(mean_abs_tok, 2),
                "gt_absent_p50_tokens": round(float(np.percentile(abs_toks, 50)) if abs_toks.size > 0 else 0.0, 2),
                "gt_absent_p90_tokens": round(float(np.percentile(abs_toks, 90)) if abs_toks.size > 0 else 0.0, 2),
                "absent_minus_present_tokens": round(mean_abs_tok - mean_pres_tok, 2),
                "absent_over_present_ratio": round(mean_abs_tok / max(mean_pres_tok, 1e-6), 4),
                "pred_yes_mean_tokens": round(
                    float(gen_tok_arr[yes_pred_mask].mean()) if yes_pred_mask.any() else 0.0, 2
                ),
                "pred_no_mean_tokens": round(float(gen_tok_arr[no_pred_mask].mean()) if no_pred_mask.any() else 0.0, 2),
            },
        }
        if bench_name == "pope":
            by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in records:
                by_split[str(r.get("split", r.get("category", "unknown")))].append(r)
            split_breakdown: dict[str, dict[str, Any]] = {}
            for sp, sp_recs in sorted(by_split.items()):
                sp_corr = np.array([1.0 if r["correct"] else 0.0 for r in sp_recs], dtype=np.float64)
                sp_gt = np.array([1 if r["gt"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_py = np.array([1 if r["pred"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_tok = np.array([r["generated_tokens"] for r in sp_recs], dtype=np.float64)
                sp_pres, sp_abs = sp_gt == 1, sp_gt == 0
                split_breakdown[sp] = {
                    "n": len(sp_recs),
                    "accuracy_pct": round(float(100.0 * sp_corr.mean()), 4),
                    "present_accuracy_pct": round(float(100.0 * sp_corr[sp_pres].mean()) if sp_pres.any() else 0.0, 4),
                    "absent_accuracy_pct": round(float(100.0 * sp_corr[sp_abs].mean()) if sp_abs.any() else 0.0, 4),
                    "absent_false_positive_rate_pct": round(
                        float(100.0 * sp_py[sp_abs].mean()) if sp_abs.any() else 0.0, 4
                    ),
                    "mean_generated_tokens": round(float(sp_tok.mean()), 2),
                }
            yesno_metrics["by_split"] = split_breakdown

    mean_e2e_ms = float(e2e_ms_arr.mean())
    mean_gpu_ms = float(gpu_ms_arr.mean())
    joules_per_image = float(nvml_stats["energy_joules"] / max(n, 1))

    report: dict[str, Any] = {
        "benchmark": bench_name,
        "n": n,
        "accuracy_pct": round(acc_pct, 4),
        "wilson_95ci_pct": [ci_lo, ci_hi],
        "chance_floor": round(exact_chance_floor_pct, 4),
        "gain_over_chance_pp": round(acc_pct - exact_chance_floor_pct, 4),
        "fixed_T": {"T1_nocot_direct_logit": round(nocot_acc_pct, 4)},
        "cot_formatting": {
            "has_answer_tag_rate_pct": round(float(100.0 * tag_arr.mean()), 4),
            "parse_valid_rate_pct": round(float(100.0 * valid_arr.mean()), 4),
            "hit_token_cap_rate_pct": round(float(100.0 * cap_arr.mean()), 4),
        },
        "tokens": {
            "mean_visual_tokens": round(float(vis_tok_arr.mean()), 2),
            "p50_visual_tokens": round(float(np.percentile(vis_tok_arr, 50)), 2),
            "p90_visual_tokens": round(float(np.percentile(vis_tok_arr, 90)), 2),
            "max_visual_tokens": int(vis_tok_arr.max()) if n > 0 else 0,
            "mean_generated_tokens": round(float(gen_tok_arr.mean()), 2),
            "p50_generated_tokens": round(float(np.percentile(gen_tok_arr, 50)), 2),
            "p90_generated_tokens": round(float(np.percentile(gen_tok_arr, 90)), 2),
            "max_generated_tokens": int(gen_tok_arr.max()) if n > 0 else 0,
        },
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(mean_e2e_ms, 3),
            "p50_ms_per_image": round(float(np.percentile(e2e_ms_arr, 50)), 3),
            "p90_ms_per_image": round(float(np.percentile(e2e_ms_arr, 90)), 3),
            "gpu_only_ms_per_image": round(mean_gpu_ms, 3),
            "cpu_and_io_ms_per_image": round(max(0.0, mean_e2e_ms - mean_gpu_ms), 3),
            "joules_per_image": round(joules_per_image, 4),
            "total_energy_joules": round(float(nvml_stats["energy_joules"]), 3),
            "wall_duration_sec": round(float(nvml_stats["duration_sec"]), 3),
            "avg_power_w": round(float(nvml_stats["avg_power_w"]), 2),
            "peak_power_w": round(float(nvml_stats["peak_power_w"]), 2),
            "peak_vram_allocated_gb": round(float(peak_vram_gb), 3),
            "peak_vram_reserved_gb": round(float(peak_vram_reserved_gb), 3),
        },
        "category_breakdown": category_breakdown,
        "provenance": {
            "name": provenance.name,
            "effective_tags": sorted(t.value for t in provenance.effective_tags()),
        },
    }
    if yesno_metrics:
        report["yesno_u3"] = yesno_metrics
    assert_complete_benchmark_report(report)
    return report


def compute_cot_vs_nocot_transitions(
    nocot_records: list[dict[str, Any]],
    cot_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute U4 C1->W_final (CoT degradation) vs W1->C_final (CoT rescue) + exact McNemar."""
    assert len(nocot_records) == len(cot_records)
    n = len(nocot_records)
    c1_cf = 0
    c1_wf = 0
    w1_cf = 0
    w1_wf = 0
    flips = 0
    for nr, cr in zip(nocot_records, cot_records, strict=True):
        c1 = bool(nr["correct"])
        cf = bool(cr["correct"])
        if nr["pred"] != cr["pred"]:
            flips += 1
        if c1 and cf:
            c1_cf += 1
        elif c1 and not cf:
            c1_wf += 1
        elif not c1 and cf:
            w1_cf += 1
        else:
            w1_wf += 1

    nocot_acc = 100.0 * (c1_cf + c1_wf) / max(1, n)
    cot_acc = 100.0 * (c1_cf + w1_cf) / max(1, n)
    return {
        "n": n,
        "nocot_accuracy_pct": round(nocot_acc, 4),
        "cot_accuracy_pct": round(cot_acc, 4),
        "net_cot_delta_pp": round(cot_acc - nocot_acc, 4),
        "C1_to_C_final_count": c1_cf,
        "C1_to_W_final_count": c1_wf,
        "W1_to_C_final_count": w1_cf,
        "W1_to_W_final_count": w1_wf,
        "C1_to_W_final_rate_pct": round(100.0 * c1_wf / max(1, n), 4),
        "W1_to_C_final_rate_pct": round(100.0 * w1_cf / max(1, n), 4),
        "C1_to_W_final_given_C1_pct": round(100.0 * c1_wf / max(1, c1_cf + c1_wf), 4),
        "W1_to_C_final_given_W1_pct": round(100.0 * w1_cf / max(1, w1_cf + w1_wf), 4),
        "prediction_flip_rate_pct": round(100.0 * flips / max(1, n), 4),
        "mcnemar_exact_p_value": round(exact_mcnemar_pvalue(c1_wf, w1_cf), 6),
    }


def verify_zwz_causality_gate(
    all_nocot_records: list[dict[str, Any]],
    all_cot_records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Gate 1: Verify strict causality on 2-stage (t=1 no-CoT, t=2 CoT) routing policy."""
    n = len(all_nocot_records)
    assert n == len(all_cot_records) and n > 0
    # Construct [N, 2, 2]: channel 0 = confidence/completion score, channel 1 = correctness indicator
    s1 = np.array([float(r["confidence"]) for r in all_nocot_records], dtype=np.float64)
    s2 = np.array([1.0 if r["has_answer_tag"] else 0.5 for r in all_cot_records], dtype=np.float64)
    p1 = np.array([1.0 if r["correct"] else 0.0 for r in all_nocot_records], dtype=np.float64)
    p2 = np.array([1.0 if r["correct"] else 0.0 for r in all_cot_records], dtype=np.float64)

    scores_nt = np.stack([s1, s2], axis=1)
    preds_nt = np.stack([p1, p2], axis=1)
    inputs_nt = np.stack([scores_nt, preds_nt], axis=-1)  # [N, 2, 2]

    def causal_nocot_to_cot_policy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        conf = x[:, :, 0]
        pred = x[:, :, 1]
        _, t_max = conf.shape
        running_max = np.maximum.accumulate(conf, axis=1)
        hit = running_max >= 0.90
        tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max)
        return tau, running_max, pred

    assert_strict_causality(causal_nocot_to_cot_policy, inputs_nt, seed=seed, atol=0.0)
    return {
        "passed": True,
        "n_samples": n,
        "horizon_T": 2,
        "policy_description": "Causal 2-stage routing: t=1 no-CoT direct logit (stop if conf>=0.90) -> t=2 ZwZ CoT",
    }


def compute_retokenization_and_overzoom_summary(
    native_nocot_vstar: dict[str, Any],
    native_cot_vstar: dict[str, Any],
    cond_a: dict[str, Any],
    cond_b: dict[str, Any],
    cond_c: dict[str, Any],
    cond_d: dict[str, Any],
) -> dict[str, Any]:
    acc_nat_nocot = float(native_nocot_vstar["accuracy_pct"])
    acc_nat_cot = float(native_cot_vstar["accuracy_pct"])
    acc_a = float(cond_a["accuracy_pct"])
    acc_b = float(cond_b["accuracy_pct"])
    acc_c = float(cond_c["accuracy_pct"])
    acc_d = float(cond_d["accuracy_pct"])

    total_oracle_gain = acc_d - acc_a
    retok_gain = acc_b - acc_a
    new_pixel_gain = acc_d - acc_b
    retok_share = (retok_gain / total_oracle_gain) if abs(total_oracle_gain) > 1e-6 else 0.0
    overzoom_context_loss = acc_d - acc_c

    per_category: dict[str, dict[str, float]] = {}
    for cat in sorted(cond_a["category_breakdown"].keys()):
        ca = float(cond_a["category_breakdown"][cat]["accuracy_pct"])
        cb = float(cond_b["category_breakdown"][cat]["accuracy_pct"])
        cc = float(cond_c["category_breakdown"][cat]["accuracy_pct"])
        cd = float(cond_d["category_breakdown"][cat]["accuracy_pct"])
        cn_nocot = float(native_nocot_vstar["category_breakdown"][cat]["accuracy_pct"])
        cn_cot = float(native_cot_vstar["category_breakdown"][cat]["accuracy_pct"])
        tot = cd - ca
        per_category[cat] = {
            "native_nocot_acc_pct": round(cn_nocot, 4),
            "native_cot_acc_pct": round(cn_cot, 4),
            "cond_a_low_res_448_acc_pct": round(ca, 4),
            "cond_b_retokenize_448_crop_acc_pct": round(cb, 4),
            "cond_c_native_crop_only_acc_pct": round(cc, 4),
            "cond_d_low_res_plus_native_crop_acc_pct": round(cd, 4),
            "total_oracle_gain_pp": round(tot, 4),
            "retokenization_gain_pp": round(cb - ca, 4),
            "true_new_pixel_gain_pp": round(cd - cb, 4),
            "retokenization_share_of_gain": round((cb - ca) / tot, 6) if abs(tot) > 1e-6 else 0.0,
            "overzoom_context_loss_pp": round(cd - cc, 4),
        }

    return {
        "overall": {
            "native_nocot_acc_pct": round(acc_nat_nocot, 4),
            "native_cot_acc_pct": round(acc_nat_cot, 4),
            "cond_a_low_res_448_acc_pct": round(acc_a, 4),
            "cond_b_retokenize_448_crop_acc_pct": round(acc_b, 4),
            "cond_c_native_crop_only_acc_pct": round(acc_c, 4),
            "cond_d_low_res_plus_native_crop_acc_pct": round(acc_d, 4),
            "total_oracle_gain_pp": round(total_oracle_gain, 4),
            "retokenization_gain_pp": round(retok_gain, 4),
            "true_new_pixel_gain_pp": round(new_pixel_gain, 4),
            "retokenization_share_of_gain": round(retok_share, 6),
            "overzoom_context_loss_pp": round(overzoom_context_loss, 4),
            "native_nocot_minus_oracle_d_pp": round(acc_nat_nocot - acc_d, 4),
            "native_cot_minus_oracle_d_pp": round(acc_nat_cot - acc_d, 4),
            "native_nocot_minus_lowres_a_pp": round(acc_nat_nocot - acc_a, 4),
            "matched_visual_tokens_b_vs_d": {
                "cond_b_mean_visual_tokens": cond_b["tokens"]["mean_visual_tokens"],
                "cond_d_mean_visual_tokens": cond_d["tokens"]["mean_visual_tokens"],
            },
        },
        "by_category": per_category,
    }


def compute_u6_vs_base_qwen(
    passive_controls_path: str,
    cot_reports: dict[str, Any],
    nocot_reports: dict[str, Any],
    retok_decomp: dict[str, Any],
) -> dict[str, Any]:
    """Compute U6 direct delta vs base `Qwen/Qwen2.5-VL-7B-Instruct` passive controls."""
    with open(passive_controls_path, "r", encoding="utf-8") as f:
        pc = json.load(f)
    base = pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]
    base_native = base["u1_u2_u3_native_highres_passive"]
    base_retok = base["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["overall"]

    per_benchmark: dict[str, Any] = {}
    for bench in BENCHMARK_ORDER:
        b_acc = float(base_native[bench]["accuracy_pct"])
        z_cot_acc = float(cot_reports[bench]["accuracy_pct"])
        z_nocot_acc = float(nocot_reports[bench]["accuracy_pct"])
        b_ms = float(base_native[bench]["hardware_profile_b1_e2e"]["ms_per_image"])
        z_cot_ms = float(cot_reports[bench]["hardware_profile_b1_e2e"]["ms_per_image"])
        z_nocot_ms = float(nocot_reports[bench]["hardware_profile_b1_e2e"]["ms_per_image"])
        b_j = float(base_native[bench]["hardware_profile_b1_e2e"]["joules_per_image"])
        z_cot_j = float(cot_reports[bench]["hardware_profile_b1_e2e"]["joules_per_image"])
        z_nocot_j = float(nocot_reports[bench]["hardware_profile_b1_e2e"]["joules_per_image"])

        cat_deltas: dict[str, Any] = {}
        for cat, b_cat_stats in base_native[bench]["category_breakdown"].items():
            bc = float(b_cat_stats["accuracy_pct"])
            zc_cot = float(cot_reports[bench]["category_breakdown"].get(cat, {}).get("accuracy_pct", 0.0))
            zc_nocot = float(nocot_reports[bench]["category_breakdown"].get(cat, {}).get("accuracy_pct", 0.0))
            cat_deltas[cat] = {
                "base_qwen_acc_pct": round(bc, 4),
                "zwz_cot_acc_pct": round(zc_cot, 4),
                "zwz_nocot_acc_pct": round(zc_nocot, 4),
                "zwz_cot_minus_base_pp": round(zc_cot - bc, 4),
                "zwz_nocot_minus_base_pp": round(zc_nocot - bc, 4),
            }

        entry: dict[str, Any] = {
            "base_qwen_passive_acc_pct": round(b_acc, 4),
            "zwz_cot_acc_pct": round(z_cot_acc, 4),
            "zwz_nocot_acc_pct": round(z_nocot_acc, 4),
            "zwz_cot_minus_base_pp": round(z_cot_acc - b_acc, 4),
            "zwz_nocot_minus_base_pp": round(z_nocot_acc - b_acc, 4),
            "zwz_cot_minus_nocot_pp": round(z_cot_acc - z_nocot_acc, 4),
            "e2e_ms_ratio_zwz_cot_over_base": round(z_cot_ms / max(b_ms, 1e-6), 4),
            "e2e_ms_ratio_zwz_nocot_over_base": round(z_nocot_ms / max(b_ms, 1e-6), 4),
            "joules_ratio_zwz_cot_over_base": round(z_cot_j / max(b_j, 1e-6), 4),
            "joules_ratio_zwz_nocot_over_base": round(z_nocot_j / max(b_j, 1e-6), 4),
            "by_category": cat_deltas,
        }
        if "yesno_u3" in base_native[bench]:
            b_fp = float(base_native[bench]["yesno_u3"]["absent_false_positive_rate_pct"])
            z_cot_fp = float(cot_reports[bench]["yesno_u3"]["absent_false_positive_rate_pct"])
            z_nocot_fp = float(nocot_reports[bench]["yesno_u3"]["absent_false_positive_rate_pct"])
            entry["absent_fp_delta"] = {
                "base_qwen_absent_fp_pct": round(b_fp, 4),
                "zwz_cot_absent_fp_pct": round(z_cot_fp, 4),
                "zwz_nocot_absent_fp_pct": round(z_nocot_fp, 4),
                "zwz_cot_minus_base_pp": round(z_cot_fp - b_fp, 4),
                "zwz_nocot_minus_base_pp": round(z_nocot_fp - b_fp, 4),
            }
        per_benchmark[bench] = entry

    z_retok = retok_decomp["overall"]
    retok_vs_base = {
        "base_qwen_low_res_448_acc_pct": base_retok["cond_a_low_res_448_acc_pct"],
        "zwz_nocot_low_res_448_acc_pct": z_retok["cond_a_low_res_448_acc_pct"],
        "low_res_448_delta_pp": round(
            float(z_retok["cond_a_low_res_448_acc_pct"]) - float(base_retok["cond_a_low_res_448_acc_pct"]), 4
        ),
        "base_qwen_retokenization_gain_pp": base_retok["retokenization_gain_pp"],
        "zwz_nocot_retokenization_gain_pp": z_retok["retokenization_gain_pp"],
        "base_qwen_new_pixel_gain_pp": base_retok["true_new_pixel_gain_pp"],
        "zwz_nocot_new_pixel_gain_pp": z_retok["true_new_pixel_gain_pp"],
        "base_qwen_retok_share": base_retok["retokenization_share_of_gain"],
        "zwz_nocot_retok_share": z_retok["retokenization_share_of_gain"],
        "base_qwen_overzoom_context_loss_pp": base_retok["overzoom_context_loss_pp"],
        "zwz_nocot_overzoom_context_loss_pp": z_retok["overzoom_context_loss_pp"],
    }

    return {
        "reference_backbone": "Qwen/Qwen2.5-VL-7B-Instruct",
        "reference_source": str(passive_controls_path),
        "per_benchmark": per_benchmark,
        "retokenization_sensitivity_vs_base": retok_vs_base,
        "structural_backbone_coupling": {
            "backbone_coupled": True,
            "zero_shot_cross_backbone_transferable": False,
            "mechanism": (
                "ZwZ-7B weights are directly RL-distilled (region-to-image) onto Qwen2.5-VL-7B-Instruct. "
                "Transferring to a different VLM family (e.g., LLaVA-OneVision-7B) requires full RL re-training, "
                "not zero-shot inference portability."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Stage Runners
# ---------------------------------------------------------------------------


def run_timing_smoke_check(
    evaluator: ZwZEvaluator,
    benchmarks: dict[str, list[dict[str, Any]]],
    n_per_bench: int = 5,
) -> dict[str, Any]:
    """Mandatory 10-image smoke timing check (5 vstar + 5 hr4k) before full Wave 2."""
    summary: dict[str, Any] = {}
    for bench in ("vstar_bench", "hrbench_4k"):
        items = benchmarks[bench][:n_per_bench]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon.start()
        t0 = time.perf_counter()
        cot_ms_list: list[float] = []
        nocot_ms_list: list[float] = []
        gen_toks: list[int] = []
        vis_toks: list[int] = []
        valid_parses = 0
        correct_cot = 0
        correct_nocot = 0
        for item in items:
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False, options=payload.get("options"))
            t_io0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                img = im.convert("RGB")
            io_sec = time.perf_counter() - t_io0

            nc = evaluator.score_nocot_single(payload, [img], is_yesno=False, pre_cpu_elapsed_sec=io_sec)
            ct = evaluator.generate_cot_single(payload, [img], is_yesno=False, pre_cpu_elapsed_sec=io_sec)
            nocot_ms_list.append(nc["e2e_ms"])
            cot_ms_list.append(ct["e2e_ms"])
            gen_toks.append(ct["generated_tokens"])
            vis_toks.append(ct["visual_tokens"])
            valid_parses += int(ct["parse_valid"])
            correct_cot += int(ct["pred"] == gt_ans)
            correct_nocot += int(nc["pred"] == gt_ans)

        torch.cuda.synchronize(evaluator.device)
        wall = time.perf_counter() - t0
        nvml_stats = mon.stop()
        n = len(items)
        summary[bench] = {
            "n_images": n,
            "combined_sec_per_image": round(wall / max(1, n), 4),
            "nocot_mean_e2e_ms": round(float(np.mean(nocot_ms_list)), 2),
            "cot_mean_e2e_ms": round(float(np.mean(cot_ms_list)), 2),
            "cot_over_nocot_latency_ratio": round(
                float(np.mean(cot_ms_list)) / max(float(np.mean(nocot_ms_list)), 1e-6), 3
            ),
            "combined_joules_per_image": round(float(nvml_stats["energy_joules"] / max(1, n)), 3),
            "mean_visual_tokens": round(float(np.mean(vis_toks)), 1),
            "mean_cot_generated_tokens": round(float(np.mean(gen_toks)), 1),
            "cot_parse_valid_rate_pct": round(100.0 * valid_parses / max(1, n), 2),
            "smoke_cot_acc_pct": round(100.0 * correct_cot / max(1, n), 2),
            "smoke_nocot_acc_pct": round(100.0 * correct_nocot / max(1, n), 2),
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3)), 3),
        }

    vs_s = summary["vstar_bench"]["combined_sec_per_image"]
    hr_s = summary["hrbench_4k"]["combined_sec_per_image"]
    # Project total Wave 2:
    # - U1 dedicated B=1 (50 vstar + 30 hr4k)
    # - U2 blind (1091 no-CoT ~0.02s/img = 22s)
    # - Main 4 benchmarks: 191 vstar + 400 hr4k + 300 pope (~0.5*vs_s) + 200 absent (~0.9*vs_s)
    # - U2/U4 retok+overzoom (4*191 no-CoT ~0.15s/img = 115s) + Repeat-Crop (200 no-CoT = 30s)
    # - U5 masking (200 vstar combined) + U5 shift (200 vstar combined)
    est_total_sec = (
        25.0
        + (191 * vs_s + 400 * hr_s + 300 * 0.55 * vs_s + 200 * 0.90 * vs_s)
        + 150.0
        + 400 * vs_s
    )
    summary["projected_wave2_minutes"] = round(est_total_sec / 60.0, 2)
    summary["exceeds_90min_budget"] = bool(est_total_sec > 90.0 * 60.0)
    return summary


def run_stage_u1_b1_profile(
    evaluator: ZwZEvaluator,
    benchmarks: dict[str, list[dict[str, Any]]],
    n_vstar: int = 50,
    n_hr4k: int = 30,
) -> dict[str, Any]:
    """Dedicated U1 B=1 E2E profiling: CoT vs no-CoT latency, 50 Hz NVML energy, VRAM, tokens."""
    u1: dict[str, Any] = {"by_benchmark": {}}
    subsets = [("vstar_bench", benchmarks["vstar_bench"][:n_vstar]), ("hrbench_4k", benchmarks["hrbench_4k"][:n_hr4k])]

    all_cot_ms: list[float] = []
    all_nocot_ms: list[float] = []
    all_cot_j_total = 0.0
    all_nocot_j_total = 0.0
    all_n = 0
    global_peak_vram_gb = 0.0

    for bench, items in subsets:
        n = len(items)
        all_n += n
        # 1) Dedicated no-CoT B=1 pass
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon_nc = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon_nc.start()
        nc_e2e, nc_gpu, nc_vis = [], [], []
        for item in tqdm(items, desc=f"U1 B=1 no-CoT [{bench}]", leave=False):
            payload, _ = split_inference_and_gt(item)
            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                img = im.convert("RGB")
            io_s = time.perf_counter() - t0
            out = evaluator.score_nocot_single(payload, [img], is_yesno=False, pre_cpu_elapsed_sec=io_s)
            nc_e2e.append(out["e2e_ms"])
            nc_gpu.append(out["gpu_ms"])
            nc_vis.append(out["visual_tokens"])
        torch.cuda.synchronize(evaluator.device)
        nvml_nc = mon_nc.stop()
        nc_peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        nc_res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))

        # 2) Dedicated CoT B=1 pass
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon_ct = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon_ct.start()
        ct_e2e, ct_gpu, ct_vis, ct_gen = [], [], [], []
        for item in tqdm(items, desc=f"U1 B=1 CoT [{bench}]", leave=False):
            payload, _ = split_inference_and_gt(item)
            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                img = im.convert("RGB")
            io_s = time.perf_counter() - t0
            out = evaluator.generate_cot_single(payload, [img], is_yesno=False, pre_cpu_elapsed_sec=io_s)
            ct_e2e.append(out["e2e_ms"])
            ct_gpu.append(out["gpu_ms"])
            ct_vis.append(out["visual_tokens"])
            ct_gen.append(out["generated_tokens"])
        torch.cuda.synchronize(evaluator.device)
        nvml_ct = mon_ct.stop()
        ct_peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        ct_res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))

        all_nocot_ms.extend(nc_e2e)
        all_cot_ms.extend(ct_e2e)
        all_nocot_j_total += float(nvml_nc["energy_joules"])
        all_cot_j_total += float(nvml_ct["energy_joules"])
        global_peak_vram_gb = max(global_peak_vram_gb, nc_peak_gb, ct_peak_gb)

        nc_mean_ms = float(np.mean(nc_e2e))
        ct_mean_ms = float(np.mean(ct_e2e))
        nc_j_img = float(nvml_nc["energy_joules"] / max(1, n))
        ct_j_img = float(nvml_ct["energy_joules"] / max(1, n))

        u1["by_benchmark"][bench] = {
            "n_images": n,
            "nocot_b1_e2e": {
                "includes_cpu_crop_and_io": True,
                "ms_per_image": round(nc_mean_ms, 3),
                "p50_ms_per_image": round(float(np.percentile(nc_e2e, 50)), 3),
                "p90_ms_per_image": round(float(np.percentile(nc_e2e, 90)), 3),
                "gpu_only_ms_per_image": round(float(np.mean(nc_gpu)), 3),
                "cpu_and_io_ms_per_image": round(max(0.0, nc_mean_ms - float(np.mean(nc_gpu))), 3),
                "joules_per_image": round(nc_j_img, 4),
                "avg_power_w": round(float(nvml_nc["avg_power_w"]), 2),
                "peak_vram_allocated_gb": round(nc_peak_gb, 3),
                "peak_vram_reserved_gb": round(nc_res_gb, 3),
                "mean_visual_tokens": round(float(np.mean(nc_vis)), 2),
            },
            "cot_b1_e2e": {
                "includes_cpu_crop_and_io": True,
                "ms_per_image": round(ct_mean_ms, 3),
                "p50_ms_per_image": round(float(np.percentile(ct_e2e, 50)), 3),
                "p90_ms_per_image": round(float(np.percentile(ct_e2e, 90)), 3),
                "gpu_only_ms_per_image": round(float(np.mean(ct_gpu)), 3),
                "cpu_and_io_ms_per_image": round(max(0.0, ct_mean_ms - float(np.mean(ct_gpu))), 3),
                "joules_per_image": round(ct_j_img, 4),
                "avg_power_w": round(float(nvml_ct["avg_power_w"]), 2),
                "peak_vram_allocated_gb": round(ct_peak_gb, 3),
                "peak_vram_reserved_gb": round(ct_res_gb, 3),
                "mean_visual_tokens": round(float(np.mean(ct_vis)), 2),
                "mean_generated_cot_tokens": round(float(np.mean(ct_gen)), 2),
                "p50_generated_cot_tokens": round(float(np.percentile(ct_gen, 50)), 2),
                "p90_generated_cot_tokens": round(float(np.percentile(ct_gen, 90)), 2),
            },
            "cot_overhead_vs_nocot": {
                "latency_ratio": round(ct_mean_ms / max(nc_mean_ms, 1e-6), 4),
                "latency_added_ms": round(ct_mean_ms - nc_mean_ms, 3),
                "energy_ratio": round(ct_j_img / max(nc_j_img, 1e-6), 4),
                "energy_added_joules": round(ct_j_img - nc_j_img, 4),
            },
        }

    u1["aggregate_b1_e2e_cot"] = {
        "includes_cpu_crop_and_io": True,
        "n_images": all_n,
        "ms_per_image": round(float(np.mean(all_cot_ms)), 3),
        "joules_per_image": round(all_cot_j_total / max(1, all_n), 4),
        "peak_vram_allocated_gb": round(global_peak_vram_gb, 3),
    }
    u1["aggregate_b1_e2e_nocot"] = {
        "includes_cpu_crop_and_io": True,
        "n_images": all_n,
        "ms_per_image": round(float(np.mean(all_nocot_ms)), 3),
        "joules_per_image": round(all_nocot_j_total / max(1, all_n), 4),
    }
    return u1


def run_stage_blind_all(
    evaluator: ZwZEvaluator,
    benchmarks: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run Blind text-only ZwZ-7B (no-CoT option-logit) on all 4 benchmarks (1,091 imgs)."""
    blind_reports: dict[str, Any] = {}
    for bench in BENCHMARK_ORDER:
        items = benchmarks[bench]
        first_payload, _ = split_inference_and_gt(items[0])
        yesno = is_yesno_benchmark(bench, first_payload)
        chance_floor = compute_chance_floor_pct(bench, items)
        prov = ProvenanceRecord(
            name=f"{evaluator.model_id}:{bench}:blind_text_only",
            tags=frozenset({SupervisionTag.IMAGE_LABEL}),
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon.start()

        recs: list[dict[str, Any]] = []
        for item in tqdm(items, desc=f"Blind [{bench}]", leave=False):
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=yesno, options=payload.get("options"))
            out = evaluator.score_nocot_single(payload, images=None, is_yesno=yesno)
            rec: dict[str, Any] = {
                "id": payload["id"],
                "category": payload.get("category", "unknown"),
                "gt": gt_ans,
                "pred": out["pred"],
                "correct": bool(out["pred"] == gt_ans),
                "confidence": out["confidence"],
                "p_yes": out["p_yes"],
                "top1_in_valid_options": out["top1_in_valid_options"],
                "e2e_ms": out["e2e_ms"],
                "gpu_ms": out["gpu_ms"],
                "visual_tokens": out["visual_tokens"],
                "total_tokens": out["total_tokens"],
            }
            if "split" in payload:
                rec["split"] = payload["split"]
            recs.append(rec)

        torch.cuda.synchronize(evaluator.device)
        nvml_stats = mon.stop()
        peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))
        blind_reports[bench] = summarize_nocot_records(
            bench_name=bench,
            records=recs,
            nvml_stats=nvml_stats,
            peak_vram_gb=peak_gb,
            peak_vram_reserved_gb=res_gb,
            is_yesno=yesno,
            provenance=prov,
            exact_chance_floor_pct=chance_floor,
        )
    return blind_reports


def _combine_nvml_stats(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    dur = float(a["duration_sec"]) + float(b["duration_sec"])
    eng = float(a["energy_joules"]) + float(b["energy_joules"])
    return {
        "duration_sec": dur,
        "energy_joules": eng,
        "avg_power_w": eng / max(dur, 1e-9),
        "peak_power_w": max(float(a["peak_power_w"]), float(b["peak_power_w"])),
        "num_samples": float(a["num_samples"]) + float(b["num_samples"]),
    }


def _build_u1_bench_entry(
    nocot_recs: list[dict[str, Any]],
    cot_recs: list[dict[str, Any]],
    nvml_nc: dict[str, float],
    nvml_ct: dict[str, float],
    nc_peak_gb: float,
    nc_res_gb: float,
    ct_peak_gb: float,
    ct_res_gb: float,
) -> dict[str, Any]:
    n = len(nocot_recs)
    nc_e2e = [r["e2e_ms"] for r in nocot_recs]
    nc_gpu = [r["gpu_ms"] for r in nocot_recs]
    nc_vis = [r["visual_tokens"] for r in nocot_recs]
    ct_e2e = [r["e2e_ms"] for r in cot_recs]
    ct_gpu = [r["gpu_ms"] for r in cot_recs]
    ct_vis = [r["visual_tokens"] for r in cot_recs]
    ct_gen = [r["generated_tokens"] for r in cot_recs]

    nc_mean_ms = float(np.mean(nc_e2e))
    ct_mean_ms = float(np.mean(ct_e2e))
    nc_j_img = float(nvml_nc["energy_joules"] / max(1, n))
    ct_j_img = float(nvml_ct["energy_joules"] / max(1, n))
    return {
        "n_images": n,
        "nocot_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(nc_mean_ms, 3),
            "p50_ms_per_image": round(float(np.percentile(nc_e2e, 50)), 3),
            "p90_ms_per_image": round(float(np.percentile(nc_e2e, 90)), 3),
            "gpu_only_ms_per_image": round(float(np.mean(nc_gpu)), 3),
            "cpu_and_io_ms_per_image": round(max(0.0, nc_mean_ms - float(np.mean(nc_gpu))), 3),
            "joules_per_image": round(nc_j_img, 4),
            "total_energy_joules": round(float(nvml_nc["energy_joules"]), 3),
            "avg_power_w": round(float(nvml_nc["avg_power_w"]), 2),
            "peak_vram_allocated_gb": round(nc_peak_gb, 3),
            "peak_vram_reserved_gb": round(nc_res_gb, 3),
            "mean_visual_tokens": round(float(np.mean(nc_vis)), 2),
        },
        "cot_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(ct_mean_ms, 3),
            "p50_ms_per_image": round(float(np.percentile(ct_e2e, 50)), 3),
            "p90_ms_per_image": round(float(np.percentile(ct_e2e, 90)), 3),
            "gpu_only_ms_per_image": round(float(np.mean(ct_gpu)), 3),
            "cpu_and_io_ms_per_image": round(max(0.0, ct_mean_ms - float(np.mean(ct_gpu))), 3),
            "joules_per_image": round(ct_j_img, 4),
            "total_energy_joules": round(float(nvml_ct["energy_joules"]), 3),
            "avg_power_w": round(float(nvml_ct["avg_power_w"]), 2),
            "peak_vram_allocated_gb": round(ct_peak_gb, 3),
            "peak_vram_reserved_gb": round(ct_res_gb, 3),
            "mean_visual_tokens": round(float(np.mean(ct_vis)), 2),
            "mean_generated_cot_tokens": round(float(np.mean(ct_gen)), 2),
            "p50_generated_cot_tokens": round(float(np.percentile(ct_gen, 50)), 2),
            "p90_generated_cot_tokens": round(float(np.percentile(ct_gen, 90)), 2),
        },
        "cot_overhead_vs_nocot": {
            "latency_ratio": round(ct_mean_ms / max(nc_mean_ms, 1e-6), 4),
            "latency_added_ms": round(ct_mean_ms - nc_mean_ms, 3),
            "energy_ratio": round(ct_j_img / max(nc_j_img, 1e-6), 4),
            "energy_added_joules": round(ct_j_img - nc_j_img, 4),
        },
    }


def run_stage_main_benchmark(
    evaluator: ZwZEvaluator,
    bench: str,
    items: list[dict[str, Any]],
    u1_subset_n: int = 0,
) -> dict[str, Any]:
    """Run BOTH no-CoT direct logit AND official CoT `<answer>` on a full benchmark.

    When `u1_subset_n > 0`, the first `u1_subset_n` items are measured inside their own
    dedicated 50 Hz NVML + VRAM span so U1 B=1 profiling reuses exact rollouts with zero
    duplicate compute.
    """
    first_payload, _ = split_inference_and_gt(items[0])
    yesno = is_yesno_benchmark(bench, first_payload)
    chance_floor = compute_chance_floor_pct(bench, items)
    prov_nocot = ProvenanceRecord(
        name=f"{evaluator.model_id}:{bench}:nocot_direct_logit",
        tags=frozenset({SupervisionTag.IMAGE_LABEL}),
    )
    prov_cot = ProvenanceRecord(
        name=f"{evaluator.model_id}:{bench}:official_cot",
        tags=frozenset({SupervisionTag.IMAGE_LABEL}),
    )

    def _run_nocot_span(span_items: list[dict[str, Any]], desc: str) -> tuple[list[dict[str, Any]], dict[str, float], float, float]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon.start()
        recs: list[dict[str, Any]] = []
        for item in tqdm(span_items, desc=desc, leave=False):
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=yesno, options=payload.get("options"))
            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                img = im.convert("RGB")
            io_s = time.perf_counter() - t0
            out = evaluator.score_nocot_single(payload, [img], is_yesno=yesno, pre_cpu_elapsed_sec=io_s)
            rec: dict[str, Any] = {
                "id": payload["id"],
                "category": payload.get("category", "unknown"),
                "gt": gt_ans,
                "pred": out["pred"],
                "correct": bool(out["pred"] == gt_ans),
                "confidence": out["confidence"],
                "p_yes": out["p_yes"],
                "top1_in_valid_options": out["top1_in_valid_options"],
                "e2e_ms": out["e2e_ms"],
                "gpu_ms": out["gpu_ms"],
                "visual_tokens": out["visual_tokens"],
                "total_tokens": out["total_tokens"],
            }
            if "split" in payload:
                rec["split"] = payload["split"]
            recs.append(rec)
        torch.cuda.synchronize(evaluator.device)
        nvml = mon.stop()
        peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))
        return recs, nvml, peak_gb, res_gb

    def _run_cot_span(span_items: list[dict[str, Any]], desc: str) -> tuple[list[dict[str, Any]], dict[str, float], float, float]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon.start()
        recs: list[dict[str, Any]] = []
        for item in tqdm(span_items, desc=desc, leave=False):
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=yesno, options=payload.get("options"))
            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                img = im.convert("RGB")
            io_s = time.perf_counter() - t0
            out = evaluator.generate_cot_single(payload, [img], is_yesno=yesno, pre_cpu_elapsed_sec=io_s)
            rec_c: dict[str, Any] = {
                "id": payload["id"],
                "category": payload.get("category", "unknown"),
                "gt": gt_ans,
                "pred": out["pred"],
                "correct": bool(out["pred"] == gt_ans),
                "has_answer_tag": out["has_answer_tag"],
                "parse_valid": out["parse_valid"],
                "hit_token_cap": out["hit_token_cap"],
                "generated_tokens": out["generated_tokens"],
                "e2e_ms": out["e2e_ms"],
                "gpu_ms": out["gpu_ms"],
                "visual_tokens": out["visual_tokens"],
            }
            if "split" in payload:
                rec_c["split"] = payload["split"]
            recs.append(rec_c)
        torch.cuda.synchronize(evaluator.device)
        nvml = mon.stop()
        peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))
        return recs, nvml, peak_gb, res_gb

    u1_entry: dict[str, Any] | None = None
    if 0 < u1_subset_n < len(items):
        nc_u1, nvml_nc_u1, nc_pk_u1, nc_rs_u1 = _run_nocot_span(items[:u1_subset_n], f"U1+Main no-CoT [{bench}[:{u1_subset_n}]]")
        nc_rest, nvml_nc_rest, nc_pk_rest, nc_rs_rest = _run_nocot_span(items[u1_subset_n:], f"Main no-CoT [{bench}[{u1_subset_n}:]]")
        nocot_records = nc_u1 + nc_rest
        nvml_nc = _combine_nvml_stats(nvml_nc_u1, nvml_nc_rest)
        nc_peak_gb, nc_res_gb = max(nc_pk_u1, nc_pk_rest), max(nc_rs_u1, nc_rs_rest)

        ct_u1, nvml_ct_u1, ct_pk_u1, ct_rs_u1 = _run_cot_span(items[:u1_subset_n], f"U1+Main CoT [{bench}[:{u1_subset_n}]]")
        ct_rest, nvml_ct_rest, ct_pk_rest, ct_rs_rest = _run_cot_span(items[u1_subset_n:], f"Main CoT [{bench}[{u1_subset_n}:]]")
        cot_records = ct_u1 + ct_rest
        nvml_ct = _combine_nvml_stats(nvml_ct_u1, nvml_ct_rest)
        ct_peak_gb, ct_res_gb = max(ct_pk_u1, ct_pk_rest), max(ct_rs_u1, ct_rs_rest)

        u1_entry = _build_u1_bench_entry(
            nc_u1, ct_u1, nvml_nc_u1, nvml_ct_u1, nc_pk_u1, nc_rs_u1, ct_pk_u1, ct_rs_u1
        )
    else:
        nocot_records, nvml_nc, nc_peak_gb, nc_res_gb = _run_nocot_span(items, f"Main no-CoT [{bench}]")
        cot_records, nvml_ct, ct_peak_gb, ct_res_gb = _run_cot_span(items, f"Main CoT [{bench}]")

    nocot_summary = summarize_nocot_records(
        bench_name=bench,
        records=nocot_records,
        nvml_stats=nvml_nc,
        peak_vram_gb=nc_peak_gb,
        peak_vram_reserved_gb=nc_res_gb,
        is_yesno=yesno,
        provenance=prov_nocot,
        exact_chance_floor_pct=chance_floor,
    )
    cot_summary = summarize_cot_records(
        bench_name=bench,
        records=cot_records,
        nocot_acc_pct=float(nocot_summary["accuracy_pct"]),
        nvml_stats=nvml_ct,
        peak_vram_gb=ct_peak_gb,
        peak_vram_reserved_gb=ct_res_gb,
        is_yesno=yesno,
        provenance=prov_cot,
        exact_chance_floor_pct=chance_floor,
    )

    transitions = compute_cot_vs_nocot_transitions(nocot_records, cot_records)

    slim_nocot = [
        {
            "id": r["id"],
            "category": r["category"],
            "gt": r["gt"],
            "pred": r["pred"],
            "correct": r["correct"],
            "confidence": round(float(r["confidence"]), 6),
        }
        for r in nocot_records
    ]
    slim_cot = [
        {
            "id": r["id"],
            "category": r["category"],
            "gt": r["gt"],
            "pred": r["pred"],
            "correct": r["correct"],
            "has_answer_tag": r["has_answer_tag"],
            "generated_tokens": r["generated_tokens"],
        }
        for r in cot_records
    ]

    result: dict[str, Any] = {
        "nocot_summary": nocot_summary,
        "cot_summary": cot_summary,
        "u4_nocot_to_cot_transitions": transitions,
        "slim_nocot_records": slim_nocot,
        "slim_cot_records": slim_cot,
    }
    if u1_entry is not None:
        result["u1_dedicated_entry"] = u1_entry
    return result


def run_stage_u2_u4_retok_overzoom_repeat(
    evaluator: ZwZEvaluator,
    vstar_items: list[dict[str, Any]],
    native_nocot_vstar: dict[str, Any],
    native_cot_vstar: dict[str, Any],
    low_res_max_side: int = 448,
    pad_ratio: float = 0.15,
    min_crop_side: int = 112,
    repeat_n: int = 50,
) -> dict[str, Any]:
    """Run U2 re-tokenization (4 conditions, 191 imgs) + U4 over-zooming + Repeat-Crop k=1..4 (N=50)."""
    chance_floor = compute_chance_floor_pct("vstar_bench", vstar_items)
    modes = [
        "low_res_full_448",
        "low_res_full_448_plus_upsampled_448_crop",
        "native_gt_crop_only",
        "low_res_full_448_plus_native_gt_crop",
    ]
    cond_reports: dict[str, Any] = {}

    for mode in modes:
        tags = (
            frozenset({SupervisionTag.IMAGE_LABEL})
            if mode == "low_res_full_448"
            else frozenset({SupervisionTag.IMAGE_LABEL, SupervisionTag.GT_BBOX})
        )
        prov = ProvenanceRecord(name=f"{evaluator.model_id}:vstar_bench:{mode}", tags=tags)

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(evaluator.device)
        torch.cuda.synchronize(evaluator.device)
        mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
        mon.start()

        recs: list[dict[str, Any]] = []
        for item in tqdm(vstar_items, desc=f"U2/U4 [{mode}]", leave=False):
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False, options=payload.get("options"))
            t0 = time.perf_counter()
            with Image.open(payload["image_path"]) as im:
                native_im = im.convert("RGB")
                low_res_im = resize_max_side(native_im, low_res_max_side)
                if mode == "low_res_full_448":
                    images = [low_res_im]
                    img_mode = "single"
                else:
                    nat_crops, up_crops = build_matched_gt_crops(
                        native_img=native_im,
                        low_res_img=low_res_im,
                        bboxes_xywh=gt.get("bboxes_xywh", []),
                        pad_ratio=pad_ratio,
                        min_crop_side=min_crop_side,
                    )
                    if mode == "low_res_full_448_plus_upsampled_448_crop":
                        images = [low_res_im, *up_crops]
                        img_mode = "full_plus_crops"
                    elif mode == "native_gt_crop_only":
                        images = nat_crops
                        img_mode = "crop_only"
                    else:
                        images = [low_res_im, *nat_crops]
                        img_mode = "full_plus_crops"
            io_s = time.perf_counter() - t0
            out = evaluator.score_nocot_single(
                payload, images=images, is_yesno=False, image_mode=img_mode, pre_cpu_elapsed_sec=io_s
            )
            recs.append(
                {
                    "id": payload["id"],
                    "category": payload.get("category", "unknown"),
                    "gt": gt_ans,
                    "pred": out["pred"],
                    "correct": bool(out["pred"] == gt_ans),
                    "confidence": out["confidence"],
                    "p_yes": out["p_yes"],
                    "top1_in_valid_options": out["top1_in_valid_options"],
                    "e2e_ms": out["e2e_ms"],
                    "gpu_ms": out["gpu_ms"],
                    "visual_tokens": out["visual_tokens"],
                    "total_tokens": out["total_tokens"],
                }
            )

        torch.cuda.synchronize(evaluator.device)
        nvml_stats = mon.stop()
        peak_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
        res_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))
        cond_reports[mode] = summarize_nocot_records(
            bench_name="vstar_bench",
            records=recs,
            nvml_stats=nvml_stats,
            peak_vram_gb=peak_gb,
            peak_vram_reserved_gb=res_gb,
            is_yesno=False,
            provenance=prov,
            exact_chance_floor_pct=chance_floor,
        )

    decomp = compute_retokenization_and_overzoom_summary(
        native_nocot_vstar=native_nocot_vstar,
        native_cot_vstar=native_cot_vstar,
        cond_a=cond_reports["low_res_full_448"],
        cond_b=cond_reports["low_res_full_448_plus_upsampled_448_crop"],
        cond_c=cond_reports["native_gt_crop_only"],
        cond_d=cond_reports["low_res_full_448_plus_native_gt_crop"],
    )

    # U4 Repeat-Crop Stress Test (k = 1..4 on first 50 V*Bench images)
    actual_rep_n = min(repeat_n, len(vstar_items))
    repeat_acc: dict[int, list[int]] = {k: [] for k in REPEAT_CROP_KS}
    repeat_flips_vs_k1: dict[int, int] = {k: 0 for k in REPEAT_CROP_KS}
    repeat_prob_l1_vs_k1: dict[int, list[float]] = {k: [] for k in REPEAT_CROP_KS}

    for item in tqdm(vstar_items[:actual_rep_n], desc="U4 Repeat-Crop k=1..4", leave=False):
        payload, gt = split_inference_and_gt(item)
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False, options=payload.get("options"))
        with Image.open(payload["image_path"]) as im:
            native_im = im.convert("RGB")
            low_res_im = resize_max_side(native_im, low_res_max_side)
            nat_crops, _ = build_matched_gt_crops(
                native_img=native_im,
                low_res_img=low_res_im,
                bboxes_xywh=gt.get("bboxes_xywh", []),
                pad_ratio=pad_ratio,
                min_crop_side=min_crop_side,
            )
        primary_crop = nat_crops[0]
        base_pred = ""
        base_probs: dict[str, float] = {}
        for k in REPEAT_CROP_KS:
            out = evaluator.score_nocot_single(
                payload, images=[primary_crop] * k, is_yesno=False, image_mode="crop_only"
            )
            repeat_acc[k].append(int(out["pred"] == gt_ans))
            if k == 1:
                base_pred = out["pred"]
                base_probs = out["probs"]
            else:
                if out["pred"] != base_pred:
                    repeat_flips_vs_k1[k] += 1
                keys = list(base_probs.keys())
                l1 = float(sum(abs(out["probs"][o] - base_probs[o]) for o in keys) / max(1, len(keys)))
                repeat_prob_l1_vs_k1[k].append(l1)

    repeat_report = {
        "n_images": actual_rep_n,
        "provenance_tags": sorted([SupervisionTag.IMAGE_LABEL.value, SupervisionTag.GT_BBOX.value]),
        "by_k": {
            f"k{k}": {
                "accuracy_pct": round(100.0 * float(np.mean(repeat_acc[k])), 4),
                "flip_rate_vs_k1_pct": round(100.0 * repeat_flips_vs_k1[k] / max(1, actual_rep_n), 4),
                "mean_prob_l1_drift_vs_k1": round(
                    float(np.mean(repeat_prob_l1_vs_k1[k])) if repeat_prob_l1_vs_k1[k] else 0.0, 6
                ),
            }
            for k in REPEAT_CROP_KS
        },
    }

    return {
        "conditions": cond_reports,
        "decomposition": decomp,
        "u4_repeat_crop_stress": repeat_report,
    }


def run_stage_u5_counterfactual_and_shift(
    evaluator: ZwZEvaluator,
    vstar_items: list[dict[str, Any]],
    clean_nocot_records: list[dict[str, Any]],
    clean_cot_records: list[dict[str, Any]],
    n_samples: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Run U5 Counterfactual GT-vs-Random Masking (N=100) & Vertical Spatial Shift (dy=-0.20, +0.20, N=100)."""
    cf_n = min(n_samples, len(vstar_items))
    cf_rng = random.Random(seed + 101)

    clean_nc_corr: list[int] = []
    clean_ct_corr: list[int] = []
    gt_mask_nc_corr: list[int] = []
    gt_mask_ct_corr: list[int] = []
    rand_mask_nc_corr: list[int] = []
    rand_mask_ct_corr: list[int] = []
    gt_area_ratios: list[float] = []
    rand_area_ratios: list[float] = []

    for idx in tqdm(range(cf_n), desc="U5 Counterfactual Masking (N=100)", leave=False):
        item = vstar_items[idx]
        payload, gt = split_inference_and_gt(item)
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False, options=payload.get("options"))
        clean_nc_corr.append(int(clean_nocot_records[idx]["correct"]))
        clean_ct_corr.append(int(clean_cot_records[idx]["correct"]))

        with Image.open(payload["image_path"]) as im:
            orig_img = im.convert("RGB")

        raw_bboxes = gt.get("bboxes_xywh", [])
        if not raw_bboxes:
            raw_bboxes = [[0.25 * orig_img.width, 0.25 * orig_img.height, 0.5 * orig_img.width, 0.5 * orig_img.height]]

        gt_boxes_xyxy: list[tuple[float, float, float, float]] = []
        for b in raw_bboxes:
            x1, y1, x2, y2 = _expand_and_clip_box_xywh(
                b, img_w=orig_img.width, img_h=orig_img.height, pad_ratio=0.10, min_crop_side=32
            )
            gt_boxes_xyxy.append((float(x1), float(y1), float(x2), float(y2)))

        rand_boxes_xyxy = sample_equal_area_random_boxes(orig_img.width, orig_img.height, gt_boxes_xyxy, cf_rng)
        img_gt_masked, gt_area = mask_boxes_on_image(orig_img, gt_boxes_xyxy)
        img_rand_masked, rand_area = mask_boxes_on_image(orig_img, rand_boxes_xyxy)
        gt_area_ratios.append(gt_area)
        rand_area_ratios.append(rand_area)

        nc_gt = evaluator.score_nocot_single(payload, [img_gt_masked], is_yesno=False)
        nc_rd = evaluator.score_nocot_single(payload, [img_rand_masked], is_yesno=False)
        ct_gt = evaluator.generate_cot_single(payload, [img_gt_masked], is_yesno=False)
        ct_rd = evaluator.generate_cot_single(payload, [img_rand_masked], is_yesno=False)

        gt_mask_nc_corr.append(int(nc_gt["pred"] == gt_ans))
        rand_mask_nc_corr.append(int(nc_rd["pred"] == gt_ans))
        gt_mask_ct_corr.append(int(ct_gt["pred"] == gt_ans))
        rand_mask_ct_corr.append(int(ct_rd["pred"] == gt_ans))

    def _pack_cf(clean_c: list[int], gt_c: list[int], rd_c: list[int]) -> dict[str, float]:
        c_acc = 100.0 * float(np.mean(clean_c))
        g_acc = 100.0 * float(np.mean(gt_c))
        r_acc = 100.0 * float(np.mean(rd_c))
        return {
            "clean_full_acc_pct": round(c_acc, 4),
            "gt_region_masked_acc_pct": round(g_acc, 4),
            "random_equal_area_masked_acc_pct": round(r_acc, 4),
            "gt_mask_drop_pp": round(c_acc - g_acc, 4),
            "random_mask_drop_pp": round(c_acc - r_acc, 4),
            "faithfulness_gap_pp": round((c_acc - g_acc) - (c_acc - r_acc), 4),
        }

    counterfactual_report = {
        "n_images": cf_n,
        "provenance_tags": sorted([SupervisionTag.IMAGE_LABEL.value, SupervisionTag.GT_BBOX.value]),
        "mean_gt_masked_area_ratio": round(float(np.mean(gt_area_ratios)), 6),
        "mean_random_masked_area_ratio": round(float(np.mean(rand_area_ratios)), 6),
        "official_cot": _pack_cf(clean_ct_corr, gt_mask_ct_corr, rand_mask_ct_corr),
        "nocot_direct_logit": _pack_cf(clean_nc_corr, gt_mask_nc_corr, rand_mask_nc_corr),
    }

    # Vertical Spatial Shift (dy = -0.20, +0.20 on first 100 V*Bench images)
    shift_report: dict[str, Any] = {
        "n_images": cf_n,
        "unshifted_cot_acc_pct": round(100.0 * float(np.mean(clean_ct_corr)), 4),
        "unshifted_nocot_acc_pct": round(100.0 * float(np.mean(clean_nc_corr)), 4),
        "shifts": {},
    }

    for dy in VERTICAL_SHIFTS:
        sh_nc_corr: list[int] = []
        sh_ct_corr: list[int] = []
        sh_nc_flips = 0
        sh_ct_flips = 0
        for idx in tqdm(range(cf_n), desc=f"U5 Shift dy={dy:+.2f}", leave=False):
            item = vstar_items[idx]
            payload, gt = split_inference_and_gt(item)
            gt_ans = normalize_gt_answer(gt["answer"], is_yesno=False, options=payload.get("options"))
            with Image.open(payload["image_path"]) as im:
                shifted_img = vertical_shift_image(im.convert("RGB"), dy_frac=dy)

            nc = evaluator.score_nocot_single(payload, [shifted_img], is_yesno=False)
            ct = evaluator.generate_cot_single(payload, [shifted_img], is_yesno=False)
            sh_nc_corr.append(int(nc["pred"] == gt_ans))
            sh_ct_corr.append(int(ct["pred"] == gt_ans))
            if nc["pred"] != clean_nocot_records[idx]["pred"]:
                sh_nc_flips += 1
            if ct["pred"] != clean_cot_records[idx]["pred"]:
                sh_ct_flips += 1

        nc_acc = 100.0 * float(np.mean(sh_nc_corr))
        ct_acc = 100.0 * float(np.mean(sh_ct_corr))
        shift_report["shifts"][f"dy_{dy:+.2f}"] = {
            "official_cot": {
                "accuracy_pct": round(ct_acc, 4),
                "accuracy_delta_vs_unshifted_pp": round(ct_acc - shift_report["unshifted_cot_acc_pct"], 4),
                "prediction_flip_rate_pct": round(100.0 * sh_ct_flips / max(1, cf_n), 4),
            },
            "nocot_direct_logit": {
                "accuracy_pct": round(nc_acc, 4),
                "accuracy_delta_vs_unshifted_pp": round(nc_acc - shift_report["unshifted_nocot_acc_pct"], 4),
                "prediction_flip_rate_pct": round(100.0 * sh_nc_flips / max(1, cf_n), 4),
            },
        }

    return {
        "u5_counterfactual_masking": counterfactual_report,
        "u5_vertical_spatial_shift": shift_report,
    }


def compute_u3_dual_object_report(
    vstar_items: list[dict[str, Any]],
    vstar_nocot_records: list[dict[str, Any]],
    vstar_cot_records: list[dict[str, Any]],
    hr4k_cot_summary: dict[str, Any],
    hr4k_nocot_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compute U3 dual-object accuracy on V*Bench RP (all + dual-bbox) and HR-Bench 4K FCP."""
    rp_all_nc, rp_all_ct = [], []
    rp_dual_nc, rp_dual_ct = [], []
    for item, nr, cr in zip(vstar_items, vstar_nocot_records, vstar_cot_records, strict=True):
        payload, gt = split_inference_and_gt(item)
        if str(payload.get("category", "")) == "relative_position":
            rp_all_nc.append(int(nr["correct"]))
            rp_all_ct.append(int(cr["correct"]))
            if len(gt.get("bboxes_xywh", [])) >= 2:
                rp_dual_nc.append(int(nr["correct"]))
                rp_dual_ct.append(int(cr["correct"]))

    hr_cot_cats = hr4k_cot_summary["category_breakdown"]
    hr_nc_cats = hr4k_nocot_summary["category_breakdown"]
    return {
        "vstar_relative_position_all": {
            "n": len(rp_all_ct),
            "cot_accuracy_pct": round(100.0 * float(np.mean(rp_all_ct)) if rp_all_ct else 0.0, 4),
            "nocot_accuracy_pct": round(100.0 * float(np.mean(rp_all_nc)) if rp_all_nc else 0.0, 4),
        },
        "vstar_relative_position_dual_bbox": {
            "n": len(rp_dual_ct),
            "cot_accuracy_pct": round(100.0 * float(np.mean(rp_dual_ct)) if rp_dual_ct else 0.0, 4),
            "nocot_accuracy_pct": round(100.0 * float(np.mean(rp_dual_nc)) if rp_dual_nc else 0.0, 4),
        },
        "hrbench_4k_fcp_cross": {
            "n": int(hr_cot_cats.get("cross", {}).get("n", 0)),
            "cot_accuracy_pct": float(hr_cot_cats.get("cross", {}).get("accuracy_pct", 0.0)),
            "nocot_accuracy_pct": float(hr_nc_cats.get("cross", {}).get("accuracy_pct", 0.0)),
        },
        "hrbench_4k_fsp_single": {
            "n": int(hr_cot_cats.get("single", {}).get("n", 0)),
            "cot_accuracy_pct": float(hr_cot_cats.get("single", {}).get("accuracy_pct", 0.0)),
            "nocot_accuracy_pct": float(hr_nc_cats.get("single", {}).get("accuracy_pct", 0.0)),
        },
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1C Wave 2: ZwZ-7B 6-Axis Forensic Audit")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, type=str)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=str)
    parser.add_argument("--passive-controls-json", default=DEFAULT_PASSIVE_CONTROLS, type=str)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON, type=str)
    parser.add_argument("--ckpt-path", default=DEFAULT_CKPT_JSON, type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--timing-check", action="store_true", help="Run 10-image smoke timing check and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    benchmarks = load_manifest_benchmarks(args.manifest)

    pynvml.nvmlInit()
    dev_idx = 0
    if ":" in args.device:
        dev_idx = int(args.device.split(":")[1])
    handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8")
    idle_power_w = measure_idle_power_w(device_index=dev_idx, duration_sec=1.0)

    t_load0 = time.perf_counter()
    evaluator = ZwZEvaluator(model_id=args.model_id, device=args.device)
    model_load_sec = round(time.perf_counter() - t_load0, 2)

    first_vstar_payload, _ = split_inference_and_gt(benchmarks["vstar_bench"][0])
    evaluator.warmup(first_vstar_payload, first_vstar_payload["image_path"])

    if args.timing_check:
        smoke = run_timing_smoke_check(evaluator, benchmarks, n_per_bench=5)
        smoke["model_id"] = args.model_id
        smoke["model_load_sec"] = model_load_sec
        smoke["gpu_name"] = gpu_name
        print(json.dumps(smoke, indent=2), flush=True)
        pynvml.nvmlShutdown()
        return

    ckpt_path = Path(args.ckpt_path)
    ckpt = load_checkpoint(ckpt_path)

    # Stage 1: U2 Blind text-only across all 4 benchmarks (1,091 imgs)
    if "stage_blind" not in ckpt:
        print("[Stage 1/7] Running U2 Blind text-only ZwZ-7B (1,091 imgs)...", flush=True)
        ckpt["stage_blind"] = run_stage_blind_all(evaluator, benchmarks)
        save_checkpoint(ckpt_path, ckpt)

    # Stages 2-5: Main 4 benchmarks (no-CoT + official CoT; U1 dedicated B=1 spans on vstar 50 & hr4k 30)
    u1_subsets = {"vstar_bench": 50, "hrbench_4k": 30}
    for idx, bench in enumerate(BENCHMARK_ORDER, start=2):
        key = f"stage_main_{bench}"
        if key not in ckpt:
            u1_n = u1_subsets.get(bench, 0)
            print(
                f"[Stage {idx}/7] Running full {bench} ({len(benchmarks[bench])} imgs, no-CoT + CoT, u1_span={u1_n})...",
                flush=True,
            )
            ckpt[key] = run_stage_main_benchmark(evaluator, bench, benchmarks[bench], u1_subset_n=u1_n)
            save_checkpoint(ckpt_path, ckpt)

    # Assemble dedicated U1 B=1 E2E profile from exact isolated vstar[:50] & hr4k[:30] spans
    if "stage_u1" not in ckpt:
        u1_vs = ckpt["stage_main_vstar_bench"]["u1_dedicated_entry"]
        u1_hr = ckpt["stage_main_hrbench_4k"]["u1_dedicated_entry"]
        tot_n = int(u1_vs["n_images"]) + int(u1_hr["n_images"])
        cot_ms_agg = (
            u1_vs["n_images"] * u1_vs["cot_b1_e2e"]["ms_per_image"]
            + u1_hr["n_images"] * u1_hr["cot_b1_e2e"]["ms_per_image"]
        ) / max(1, tot_n)
        nocot_ms_agg = (
            u1_vs["n_images"] * u1_vs["nocot_b1_e2e"]["ms_per_image"]
            + u1_hr["n_images"] * u1_hr["nocot_b1_e2e"]["ms_per_image"]
        ) / max(1, tot_n)
        cot_j_agg = (
            u1_vs["cot_b1_e2e"]["total_energy_joules"] + u1_hr["cot_b1_e2e"]["total_energy_joules"]
        ) / max(1, tot_n)
        nocot_j_agg = (
            u1_vs["nocot_b1_e2e"]["total_energy_joules"] + u1_hr["nocot_b1_e2e"]["total_energy_joules"]
        ) / max(1, tot_n)
        peak_gb = max(
            u1_vs["cot_b1_e2e"]["peak_vram_allocated_gb"],
            u1_vs["nocot_b1_e2e"]["peak_vram_allocated_gb"],
            u1_hr["cot_b1_e2e"]["peak_vram_allocated_gb"],
            u1_hr["nocot_b1_e2e"]["peak_vram_allocated_gb"],
        )
        ckpt["stage_u1"] = {
            "by_benchmark": {"vstar_bench": u1_vs, "hrbench_4k": u1_hr},
            "aggregate_b1_e2e_cot": {
                "includes_cpu_crop_and_io": True,
                "n_images": tot_n,
                "ms_per_image": round(cot_ms_agg, 3),
                "joules_per_image": round(cot_j_agg, 4),
                "peak_vram_allocated_gb": round(peak_gb, 3),
            },
            "aggregate_b1_e2e_nocot": {
                "includes_cpu_crop_and_io": True,
                "n_images": tot_n,
                "ms_per_image": round(nocot_ms_agg, 3),
                "joules_per_image": round(nocot_j_agg, 4),
            },
        }
        save_checkpoint(ckpt_path, ckpt)

    # Stage 7a: U2 re-tokenization (191 vstar) + U4 over-zooming + Repeat-Crop k=1..4 (N=50)
    if "stage_u2_u4_retok" not in ckpt:
        print("[Stage 7a/7] Running U2 re-tokenization + U4 over-zooming + Repeat-Crop...", flush=True)
        ckpt["stage_u2_u4_retok"] = run_stage_u2_u4_retok_overzoom_repeat(
            evaluator=evaluator,
            vstar_items=benchmarks["vstar_bench"],
            native_nocot_vstar=ckpt["stage_main_vstar_bench"]["nocot_summary"],
            native_cot_vstar=ckpt["stage_main_vstar_bench"]["cot_summary"],
        )
        save_checkpoint(ckpt_path, ckpt)

    # Stage 7b: U5 counterfactual masking (N=100) + vertical spatial shift (N=100)
    if "stage_u5" not in ckpt:
        print("[Stage 7b/7] Running U5 counterfactual masking & vertical spatial shift...", flush=True)
        ckpt["stage_u5"] = run_stage_u5_counterfactual_and_shift(
            evaluator=evaluator,
            vstar_items=benchmarks["vstar_bench"],
            clean_nocot_records=ckpt["stage_main_vstar_bench"]["slim_nocot_records"],
            clean_cot_records=ckpt["stage_main_vstar_bench"]["slim_cot_records"],
            n_samples=100,
            seed=args.seed,
        )
        save_checkpoint(ckpt_path, ckpt)

    # Assemble final report & run all Charter v4.1 verification gates
    cot_reports = {b: ckpt[f"stage_main_{b}"]["cot_summary"] for b in BENCHMARK_ORDER}
    nocot_reports = {b: ckpt[f"stage_main_{b}"]["nocot_summary"] for b in BENCHMARK_ORDER}
    u4_transitions_by_bench = {b: ckpt[f"stage_main_{b}"]["u4_nocot_to_cot_transitions"] for b in BENCHMARK_ORDER}

    all_slim_nocot = [r for b in BENCHMARK_ORDER for r in ckpt[f"stage_main_{b}"]["slim_nocot_records"]]
    all_slim_cot = [r for b in BENCHMARK_ORDER for r in ckpt[f"stage_main_{b}"]["slim_cot_records"]]
    u4_transitions_overall = compute_cot_vs_nocot_transitions(all_slim_nocot, all_slim_cot)
    u3_causality = verify_zwz_causality_gate(all_slim_nocot, all_slim_cot, seed=args.seed)

    u3_dual_object = compute_u3_dual_object_report(
        vstar_items=benchmarks["vstar_bench"],
        vstar_nocot_records=ckpt["stage_main_vstar_bench"]["slim_nocot_records"],
        vstar_cot_records=ckpt["stage_main_vstar_bench"]["slim_cot_records"],
        hr4k_cot_summary=cot_reports["hrbench_4k"],
        hr4k_nocot_summary=nocot_reports["hrbench_4k"],
    )

    u6_vs_base = compute_u6_vs_base_qwen(
        passive_controls_path=args.passive_controls_json,
        cot_reports=cot_reports,
        nocot_reports=nocot_reports,
        retok_decomp=ckpt["stage_u2_u4_retok"]["decomposition"],
    )

    final_report: dict[str, Any] = {
        "meta": {
            "experiment": "phase1_tranche1c_zwz",
            "charter_version": "v4.1",
            "model_id": args.model_id,
            "base_architecture": "Qwen/Qwen2.5-VL-7B-Instruct",
            "manifest_path": args.manifest,
            "total_manifest_images": sum(len(benchmarks[b]) for b in BENCHMARK_ORDER),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "host": platform.node(),
            "gpu_name": gpu_name,
            "idle_power_w": idle_power_w,
            "model_load_sec": model_load_sec,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "provenance": {
            "method": "ZwZ-7B (inclusionAI/ZwZ-7B, single-pass region-to-image RL-distilled)",
            "supervision_tags": [SupervisionTag.IMAGE_LABEL.value],
            "is_zero_shot": False,
            "region_cropped_distillation_note": (
                "Single-pass RL-distilled from Qwen2.5-VL-7B-Instruct using region-to-image distillation; "
                "NOT zero-shot. Offline U2/U4/U5 GT-crop/masking diagnostic controls additionally carry GT_BBOX."
            ),
            "zero_gt_metadata_leakage_verified": True,
        },
        "protocol_hyperparameters": {
            "system_prompt": ZWZ_SYSTEM_PROMPT,
            "min_pixels": ZWZ_MIN_PIXELS,
            "max_pixels": ZWZ_MAX_PIXELS,
            "do_sample": False,
            "max_new_tokens": ZWZ_MAX_NEW_TOKENS,
            "stop_strings": ZWZ_STOP_STRINGS,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "seed": args.seed,
        },
        "fixed_T": {
            "nocot_direct_logit_acc_pct": {b: nocot_reports[b]["accuracy_pct"] for b in BENCHMARK_ORDER},
            "official_cot_acc_pct": {b: cot_reports[b]["accuracy_pct"] for b in BENCHMARK_ORDER},
        },
        "chance_floor": {b: cot_reports[b]["chance_floor"] for b in BENCHMARK_ORDER},
        "hardware_profile_b1_e2e": ckpt["stage_u1"]["aggregate_b1_e2e_cot"],
        "u1_dedicated_b1_e2e_profile": ckpt["stage_u1"],
        "u2_blind_text_only": ckpt["stage_blind"],
        "u2_u3_main_official_cot": cot_reports,
        "u2_u3_main_nocot_direct_logit": nocot_reports,
        "u2_u4_retokenization_and_overzoom_vstar": {
            "conditions": ckpt["stage_u2_u4_retok"]["conditions"],
            "decomposition": ckpt["stage_u2_u4_retok"]["decomposition"],
        },
        "u3_causality_gate": u3_causality,
        "u3_dual_object_completeness": u3_dual_object,
        "u4_cot_vs_nocot_transitions": {
            "overall_1091": u4_transitions_overall,
            "by_benchmark": u4_transitions_by_bench,
        },
        "u4_repeat_crop_stress": ckpt["stage_u2_u4_retok"]["u4_repeat_crop_stress"],
        "u5_counterfactual_masking": ckpt["stage_u5"]["u5_counterfactual_masking"],
        "u5_vertical_spatial_shift": ckpt["stage_u5"]["u5_vertical_spatial_shift"],
        "u6_vs_base_qwen25vl": u6_vs_base,
    }

    # Gate 3 & Gate 4 verification before writing final JSON
    assert_complete_benchmark_report(final_report, require_b1_e2e=True, require_fixed_t=True, require_chance_floor=True)
    assert_no_null_or_nonfinite(final_report)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp")
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    os.replace(tmp_out, out_path)
    print(f"[DONE] Verified final JSON written to {out_path}", flush=True)

    # Delete checkpoint only after verified final JSON write
    if ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[CLEANUP] Deleted checkpoint {ckpt_path}", flush=True)

    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
