#!/usr/bin/env python3
"""Phase 1 Tranche 1B: VLM Passive Reality-Check Controls (U1, U2, U3, U4, U6).

Research Charter v4.1 compliant passive-control audit for open-source VLM backbones
(Wave 1: `Qwen/Qwen2.5-VL-7B-Instruct`; Wave 2: `llava-hf/llava-onevision-qwen2-7b-ov-hf`):

  1. U2 Blind / Text-Only Language-Prior Baseline:
     Evaluates all 4 Tranche 1B benchmarks (`vstar_bench` 191, `hrbench_4k` 400, `pope` 300,
     `vstar_absent_stress` 200) with NO image input (text question + options only) to quantify
     pure language-shortcut accuracy vs. exact chance floors.

  2. U1 + U2 + U3 Native High-Res Passive Single-Pass:
     Evaluates full native-resolution images (NO cropping) on all 4 benchmarks:
       - `vstar_bench` (overall, `direct_attributes`, `relative_position`)
       - `hrbench_4k` (overall, `FSP`, `FCP`)
       - `pope` (overall, present/absent, `adversarial`/`popular`/`random`, absent FP rate)
       - `vstar_absent_stress` (overall, present/absent, absent FP rate)
     Measures true B=1 end-to-end `ms/img` and 50 Hz NVML `J/img` including CPU PIL decode,
     preprocessing, tokenization, and H2D transfer (`includes_cpu_crop_and_io: true`), plus
     GPU-only latency, peak VRAM, mean visual tokens, and softmax option-confidence ECE +
     AUROC separating correct vs. wrong and present vs. absent (U3).

  3. U2 Re-Tokenization vs. New-Pixel Decomposition (arXiv:2611.26904) + U4 Over-Zooming /
     Global-Context Loss Control on all 191 `vstar_bench` images:
       (a) `low_res_full_448`: Low-res passive full image (`448px` max side) [ZERO_SHOT]
       (b) `low_res_full_448_plus_upsampled_448_crop`: Low-res full image + upsampled crop cut
           from the ALREADY-downsampled `448px` image (ZERO new pixels, pure re-tokenization)
           [GT_BBOX offline oracle diagnostic]
       (c) `native_gt_crop_only`: Native high-res GT crop(s) ONLY, no global parent context
           (measures U4 over-zooming / global-context loss) [GT_BBOX offline oracle diagnostic]
       (d) `low_res_full_448_plus_native_gt_crop`: Low-res full image + native high-res GT
           crop(s) (context preserved + true new pixels, oracle upper bound)
           [GT_BBOX offline oracle diagnostic]

Quality gates:
  - Imports and enforces `assert_no_forbidden_metadata`, `assert_zero_bbox_claim`,
    `assert_no_null_or_nonfinite`, and `assert_complete_benchmark_report` from
    `experiments/tests/verify_scientific_invariants.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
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

# Ensure verify_scientific_invariants is importable both in local repo layout
# (`experiments/scripts/` -> `experiments/tests/`) and remote layout (`~/active-vision-exp/scripts/` -> `../tests/`).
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
        assert_zero_bbox_claim,
    )
except ImportError:
    from verify_scientific_invariants import (
        ProvenanceRecord,
        SupervisionTag,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_zero_bbox_claim,
    )

DEFAULT_MANIFEST = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "datasets/tranche1b/manifest.json")
DEFAULT_OUTPUT_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1b_passive_controls.json")
DEFAULT_BACKBONE = "Qwen/Qwen2.5-VL-7B-Instruct"

BENCHMARK_ORDER = ("vstar_bench", "hrbench_4k", "pope", "vstar_absent_stress")
MCQ_LETTERS = ("A", "B", "C", "D")
YESNO_LABELS = ("Yes", "No")

# Allow up to 16384 merged visual tokens (~12.8M pixels) so native 4K images are NOT silently downsampled.
QWEN_NATIVE_MAX_PIXELS = 16384 * 28 * 28
QWEN_MIN_PIXELS = 4 * 28 * 28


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
# Pure-NumPy Calibration & Discrimination Metrics (ECE, Brier, AUROC)
# ---------------------------------------------------------------------------


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width Expected Calibration Error in [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_brier(confidences: np.ndarray, correct: np.ndarray) -> float:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    return float(np.mean((conf - corr) ** 2))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based average ranks with proper tie handling (pure NumPy)."""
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
    """Exact tie-aware Mann-Whitney U AUROC in [0, 1]; returns 0.5 if single-class."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    sum_pos_ranks = float(ranks[y == 1].sum())
    u_stat = sum_pos_ranks - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Image Resize & Matched Oracle Crop Utilities
# ---------------------------------------------------------------------------


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    """Aspect-ratio preserving resize so max(W, H) <= max_side."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img.copy()
    scale = max_side / float(longest)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)


def _expand_and_clip_box_xywh(
    bbox_xywh: list[float] | tuple[float, ...],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.15,
    min_crop_side: int = 112,
) -> tuple[int, int, int, int]:
    """Convert xywh bbox to padded integer xyxy box with minimum side >= min_crop_side."""
    bx, by, bw, bh = float(bbox_xywh[0]), float(bbox_xywh[1]), float(bbox_xywh[2]), float(bbox_xywh[3])
    # Handle normalized coordinates if someone ever passes [0, 1] boxes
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

    # Shift inside image bounds while preserving crop size if possible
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
    """Build pixel-dimension-matched native GT crops and upsampled-from-448px crops.

    Every upsampled crop is cut strictly from `low_res_img` (ZERO new high-res pixels)
    at the exact same normalized coordinates and bicubic-upsampled to `native_crop.size`
    so visual token count and crop geometry are 100% matched between conditions (b) and (d).
    """
    w_nat, h_nat = native_img.size
    w_lr, h_lr = low_res_img.size

    if not bboxes_xywh:
        # Fallback to center 50% crop if an annotation has empty bboxes
        bboxes_xywh = [[0.25 * w_nat, 0.25 * h_nat, 0.5 * w_nat, 0.5 * h_nat]]

    native_crops: list[Image.Image] = []
    upsampled_crops: list[Image.Image] = []

    for bbox in bboxes_xywh:
        x1, y1, x2, y2 = _expand_and_clip_box_xywh(
            bbox, img_w=w_nat, img_h=h_nat, pad_ratio=pad_ratio, min_crop_side=min_crop_side
        )
        nat_crop = native_img.crop((x1, y1, x2, y2))

        # Exact same normalized coordinates mapped onto the already-downsampled low_res_img
        lx1 = max(0, min(w_lr - 1, math.floor((x1 / w_nat) * w_lr)))
        ly1 = max(0, min(h_lr - 1, math.floor((y1 / h_nat) * h_lr)))
        lx2 = max(lx1 + 1, min(w_lr, math.ceil((x2 / w_nat) * w_lr)))
        ly2 = max(ly1 + 1, min(h_lr, math.ceil((y2 / h_nat) * h_lr)))

        lr_patch = low_res_img.crop((lx1, ly1, lx2, ly2))
        up_crop = lr_patch.resize(nat_crop.size, resample=Image.Resampling.BICUBIC)

        native_crops.append(nat_crop)
        upsampled_crops.append(up_crop)

    return native_crops, upsampled_crops


# ---------------------------------------------------------------------------
# Manifest Loading & Zero-Leakage Payload Separation
# ---------------------------------------------------------------------------


def load_manifest_benchmarks(manifest_path: str) -> dict[str, list[dict[str, Any]]]:
    """Load canonical Tranche 1B manifest and return per-benchmark item lists."""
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
    """Strictly separate clean inference payload from `gt_audit_only` and enforce Gate 2."""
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
    norm_opts = [str(o).strip().lower() for o in opts]
    return set(norm_opts) == {"yes", "no"}


def get_mcq_option_items(options: Any) -> list[tuple[str, str]]:
    """Return ordered list of (letter, text) pairs from dict or list options."""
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
    """Normalize ground-truth answer to 'Yes'/'No' or 'A'/'B'/'C'/'D'."""
    ans = str(raw_answer).strip()
    if is_yesno:
        low = ans.lower()
        if low in ("yes", "y", "1", "true", "present"):
            return "Yes"
        if low in ("no", "n", "0", "false", "absent"):
            return "No"
        raise ValueError(f"Unrecognized Yes/No GT answer: {raw_answer!r}")

    # MCQ: handle 'A', '(A)', 'A.', or matching option text
    cleaned = ans.lstrip("(").rstrip(").").strip().upper()
    if cleaned in MCQ_LETTERS:
        return cleaned
    if len(cleaned) >= 1 and cleaned[0] in MCQ_LETTERS and (len(cleaned) == 1 or cleaned[1] in (".", ")", " ")):
        return cleaned[0]
    for letter, opt_text in get_mcq_option_items(options):
        if opt_text.lower() == ans.lower():
            return letter
    raise ValueError(f"Unrecognized MCQ GT answer: {raw_answer!r} for options={options!r}")


def format_prompt(payload: dict[str, Any], is_yesno: bool, image_mode: str = "single") -> str:
    """Format clean, deterministic prompt for MCQ or Yes/No single-token option scoring."""
    question = str(payload["question"]).strip()
    if is_yesno:
        if "yes or no" not in question.lower():
            return f"{question}\nAnswer with Yes or No directly."
        return f"{question}\nAnswer with a single word: Yes or No."

    option_items = get_mcq_option_items(payload.get("options", {}))
    option_lines: list[str] = []
    for letter, opt_str in option_items:
        # Avoid duplicating prefix if option already starts with "A." or "(A)"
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


# ---------------------------------------------------------------------------
# Unified VLM Wrapper (Qwen2.5-VL-7B & LLaVA-OneVision-7B)
# ---------------------------------------------------------------------------


class PassiveVLMEvaluator:
    """Unified single-pass option-logit evaluator for Qwen2.5-VL and LLaVA-OneVision."""

    def __init__(
        self,
        backbone_id: str,
        device: str = "cuda:0",
        hf_cache: str | None = None,
    ) -> None:
        self.backbone_id = backbone_id
        self.device = torch.device(device)
        self.device_index = self.device.index if self.device.index is not None else 0
        self.hf_cache = hf_cache or os.environ.get("HF_HOME")
        self.is_qwen_vl = "qwen2.5-vl" in backbone_id.lower() or "qwen2-vl" in backbone_id.lower()
        self.is_llava_ov = "llava-onevision" in backbone_id.lower()

        proc_kwargs: dict[str, Any] = {}
        if self.is_qwen_vl:
            proc_kwargs["min_pixels"] = QWEN_MIN_PIXELS
            proc_kwargs["max_pixels"] = QWEN_NATIVE_MAX_PIXELS

        self.processor = AutoProcessor.from_pretrained(backbone_id, **proc_kwargs)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }

        try:
            self.model = AutoModelForImageTextToText.from_pretrained(backbone_id, **load_kwargs)
        except TypeError:
            # Compatibility fallback if a transformers version uses `torch_dtype`
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self.model = AutoModelForImageTextToText.from_pretrained(backbone_id, **load_kwargs)

        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Resolve image placeholder token ID for exact visual token counting
        self.image_token_id = getattr(self.model.config, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = getattr(self.model.config, "image_token_index", None)

        # Pre-resolve single-token candidate IDs for MCQ and Yes/No options
        self.mcq_token_groups = self._build_option_token_groups(
            {
                "A": ["A", " A"],
                "B": ["B", " B"],
                "C": ["C", " C"],
                "D": ["D", " D"],
            }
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
                # Fallback: take the first token of the canonical label
                toks = self.tokenizer.encode(label, add_special_tokens=False)
                ids.append(int(toks[0]))
            groups[label] = ids
        return groups

    def _prepare_inputs(self, prompt_text: str, images: list[Image.Image] | None) -> dict[str, torch.Tensor]:
        if images is None or len(images) == 0:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            # Some multimodal processors accept text-only directly; fallback to tokenizer if needed
            try:
                inputs = self.processor(text=[text], return_tensors="pt", padding=False)
            except (TypeError, ValueError, KeyError):
                inputs = self.tokenizer([text], return_tensors="pt", padding=False)
        else:
            content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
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
        # Fallback for Qwen2.5-VL via image_grid_thw
        grid = inputs.get("image_grid_thw")
        if grid is not None:
            merge_size = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
            total = int(sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid.tolist()))
            return total
        return 0

    def score_single(
        self,
        payload: dict[str, Any],
        images: list[Image.Image] | None,
        is_yesno: bool,
        image_mode: str = "single",
        pre_cpu_elapsed_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Run one B=1 forward pass and return prediction, option probs, timings, and token counts."""
        # Gate 2: verify inference payload has zero forbidden GT metadata keys
        assert_no_forbidden_metadata(payload)

        t_start = time.perf_counter()
        prompt_text = format_prompt(payload, is_yesno=is_yesno, image_mode=image_mode)
        inputs = self._prepare_inputs(prompt_text, images)
        has_images = images is not None and len(images) > 0
        n_visual_tokens = self._count_visual_tokens(inputs, has_images=has_images)
        n_total_tokens = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0

        torch.cuda.synchronize(self.device)
        t_gpu_start = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs, use_cache=False)
            last_logits = outputs.logits[0, -1, :].float()
        torch.cuda.synchronize(self.device)
        t_gpu_end = time.perf_counter()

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
            lbl_logits = last_logits[ids]
            option_logits.append(torch.logsumexp(lbl_logits, dim=0))

        opt_tensor = torch.stack(option_logits)
        probs = torch.softmax(opt_tensor, dim=0).cpu().numpy().astype(np.float64)
        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        confidence = float(probs[pred_idx])
        p_yes = float(probs[0]) if is_yesno else 0.0

        top1_vocab_id = int(torch.argmax(last_logits).item())
        top1_in_valid = top1_vocab_id in valid_token_set

        t_end = time.perf_counter()
        e2e_ms = (pre_cpu_elapsed_sec + (t_end - t_start)) * 1000.0
        gpu_ms = (t_gpu_end - t_gpu_start) * 1000.0

        return {
            "pred": pred_label,
            "confidence": confidence,
            "p_yes": p_yes,
            "probs": {lbl: float(probs[i]) for i, lbl in enumerate(labels)},
            "top1_in_valid_options": bool(top1_in_valid),
            "e2e_ms": float(e2e_ms),
            "gpu_ms": float(gpu_ms),
            "visual_tokens": int(n_visual_tokens),
            "total_tokens": int(n_total_tokens),
        }

    def warmup(self, sample_payload: dict[str, Any], sample_image_path: str) -> None:
        """Run 2 untimed warmup passes (1 blind, 1 with 448px image) to stabilize CUDA kernels."""
        self.score_single(sample_payload, images=None, is_yesno=False)
        with Image.open(sample_image_path) as im:
            img_small = resize_max_side(im.convert("RGB"), 448)
        self.score_single(sample_payload, images=[img_small], is_yesno=False)
        torch.cuda.synchronize(self.device)


# ---------------------------------------------------------------------------
# Benchmark Evaluation & Reporting
# ---------------------------------------------------------------------------


def _summarize_records(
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

    acc_pct = float(100.0 * correct_arr.mean())
    ece = compute_ece(conf_arr, correct_arr, n_bins=10)
    brier = compute_brier(conf_arr, correct_arr)
    auroc_cw = compute_auroc(conf_arr, correct_arr.astype(np.int64))

    # Category / split breakdowns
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
        present_acc_pct = float(100.0 * correct_arr[pres_mask].mean()) if pres_mask.any() else 0.0
        absent_acc_pct = float(100.0 * correct_arr[abs_mask].mean()) if abs_mask.any() else 0.0
        absent_fp_rate_pct = float(100.0 * pred_yes[abs_mask].mean()) if abs_mask.any() else 0.0
        yes_rate_pct = float(100.0 * pred_yes.mean())
        auroc_pa = compute_auroc(p_yes_arr, gt_present)

        yesno_metrics = {
            "n_present": int(pres_mask.sum()),
            "n_absent": int(abs_mask.sum()),
            "present_accuracy_pct": round(present_acc_pct, 4),
            "absent_accuracy_pct": round(absent_acc_pct, 4),
            "absent_false_positive_rate_pct": round(absent_fp_rate_pct, 4),
            "yes_prediction_rate_pct": round(yes_rate_pct, 4),
            "auroc_present_vs_absent": round(auroc_pa, 6),
        }

        # For POPE, also break down by split if present
        if bench_name == "pope":
            by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in records:
                by_split[str(r.get("split", r.get("category", "unknown")))].append(r)
            split_breakdown: dict[str, dict[str, Any]] = {}
            for sp, sp_recs in sorted(by_split.items()):
                sp_corr = np.array([1.0 if r["correct"] else 0.0 for r in sp_recs], dtype=np.float64)
                sp_gt_pres = np.array([1 if r["gt"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_pred_yes = np.array([1 if r["pred"] == "Yes" else 0 for r in sp_recs], dtype=np.int64)
                sp_p_yes = np.array([r["p_yes"] for r in sp_recs], dtype=np.float64)
                sp_abs = sp_gt_pres == 0
                sp_pres = sp_gt_pres == 1
                split_breakdown[sp] = {
                    "n": len(sp_recs),
                    "accuracy_pct": round(float(100.0 * sp_corr.mean()), 4),
                    "present_accuracy_pct": round(float(100.0 * sp_corr[sp_pres].mean()), 4) if sp_pres.any() else 0.0,
                    "absent_accuracy_pct": round(float(100.0 * sp_corr[sp_abs].mean()), 4) if sp_abs.any() else 0.0,
                    "absent_false_positive_rate_pct": round(float(100.0 * sp_pred_yes[sp_abs].mean()), 4)
                    if sp_abs.any()
                    else 0.0,
                    "auroc_present_vs_absent": round(compute_auroc(sp_p_yes, sp_gt_pres), 6),
                }
            yesno_metrics["by_split"] = split_breakdown

    mean_e2e_ms = float(e2e_ms_arr.mean())
    mean_gpu_ms = float(gpu_ms_arr.mean())
    joules_per_image = float(nvml_stats["energy_joules"] / max(n, 1))

    report: dict[str, Any] = {
        "benchmark": bench_name,
        "n": n,
        "accuracy_pct": round(acc_pct, 4),
        "chance_floor": round(exact_chance_floor_pct, 4),
        "gain_over_chance_pp": round(acc_pct - exact_chance_floor_pct, 4),
        "fixed_T": {"T1_single_pass": round(acc_pct, 4)},
        "calibration_u3": {
            "ece_10bin": round(ece, 6),
            "brier_score": round(brier, 6),
            "auroc_correct_vs_wrong": round(auroc_cw, 6),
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

    # Enforce Gate 3 & Gate 4 on every benchmark report
    assert_complete_benchmark_report(
        report,
        require_b1_e2e=True,
        require_fixed_t=True,
        require_chance_floor=True,
    )
    return report


def run_benchmark_condition(
    evaluator: PassiveVLMEvaluator,
    bench_name: str,
    items: list[dict[str, Any]],
    mode: str,
    low_res_max_side: int = 448,
    pad_ratio: float = 0.15,
    min_crop_side: int = 112,
) -> dict[str, Any]:
    """Run one condition on one benchmark with 50 Hz NVML + B=1 E2E timing."""
    if mode in ("blind", "native_passive", "low_res_full_448"):
        provenance = ProvenanceRecord(
            name=f"{evaluator.backbone_id}:{bench_name}:{mode}",
            tags=frozenset({SupervisionTag.ZERO_SHOT}),
        )
        assert_zero_bbox_claim(provenance)
    elif mode in (
        "low_res_full_448_plus_upsampled_448_crop",
        "native_gt_crop_only",
        "low_res_full_448_plus_native_gt_crop",
    ):
        provenance = ProvenanceRecord(
            name=f"{evaluator.backbone_id}:{bench_name}:{mode}",
            tags=frozenset({SupervisionTag.ZERO_SHOT, SupervisionTag.GT_BBOX}),
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    first_payload, _ = split_inference_and_gt(items[0])
    yesno = is_yesno_benchmark(bench_name, first_payload)
    if yesno:
        chance_floor_pct = 50.0
    else:
        n_opts = [max(2, len(get_mcq_option_items(it.get("inference", it).get("options", {})))) for it in items]
        chance_floor_pct = float(100.0 * np.mean([1.0 / k for k in n_opts]))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(evaluator.device)
    torch.cuda.synchronize(evaluator.device)

    mon = NVMLPowerMonitor(device_index=evaluator.device_index, interval_sec=0.02)
    mon.start()

    records: list[dict[str, Any]] = []
    desc = f"{bench_name} [{mode}]"
    for item in tqdm(items, desc=desc, leave=False):
        payload, gt = split_inference_and_gt(item)
        gt_ans = normalize_gt_answer(gt["answer"], is_yesno=yesno, options=payload.get("options"))

        t_cpu0 = time.perf_counter()
        images: list[Image.Image] | None = None
        image_mode = "single"

        if mode == "blind":
            images = None
        elif mode == "native_passive":
            with Image.open(payload["image_path"]) as im:
                images = [im.convert("RGB")]
        elif mode == "low_res_full_448":
            with Image.open(payload["image_path"]) as im:
                images = [resize_max_side(im.convert("RGB"), low_res_max_side)]
        else:
            # Offline oracle diagnostic controls using gt_audit_only.bboxes_xywh
            # (NEVER passed inside `payload` to the model!)
            bboxes = gt.get("bboxes_xywh", [])
            with Image.open(payload["image_path"]) as im:
                native_im = im.convert("RGB")
                low_res_im = resize_max_side(native_im, low_res_max_side)
                nat_crops, up_crops = build_matched_gt_crops(
                    native_img=native_im,
                    low_res_img=low_res_im,
                    bboxes_xywh=bboxes,
                    pad_ratio=pad_ratio,
                    min_crop_side=min_crop_side,
                )
            if mode == "low_res_full_448_plus_upsampled_448_crop":
                images = [low_res_im, *up_crops]
                image_mode = "full_plus_crops"
            elif mode == "native_gt_crop_only":
                images = nat_crops
                image_mode = "crop_only"
            elif mode == "low_res_full_448_plus_native_gt_crop":
                images = [low_res_im, *nat_crops]
                image_mode = "full_plus_crops"

        pre_cpu_elapsed = time.perf_counter() - t_cpu0
        out = evaluator.score_single(
            payload=payload,
            images=images,
            is_yesno=yesno,
            image_mode=image_mode,
            pre_cpu_elapsed_sec=pre_cpu_elapsed,
        )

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
        records.append(rec)

    torch.cuda.synchronize(evaluator.device)
    nvml_stats = mon.stop()
    peak_vram_gb = float(torch.cuda.max_memory_allocated(evaluator.device) / (1024**3))
    peak_vram_reserved_gb = float(torch.cuda.max_memory_reserved(evaluator.device) / (1024**3))

    return _summarize_records(
        bench_name=bench_name,
        records=records,
        nvml_stats=nvml_stats,
        peak_vram_gb=peak_vram_gb,
        peak_vram_reserved_gb=peak_vram_reserved_gb,
        is_yesno=yesno,
        provenance=provenance,
        exact_chance_floor_pct=chance_floor_pct,
    )


def compute_retokenization_and_overzoom_summary(
    native_vstar: dict[str, Any],
    cond_a: dict[str, Any],
    cond_b: dict[str, Any],
    cond_c: dict[str, Any],
    cond_d: dict[str, Any],
) -> dict[str, Any]:
    """Compute U2 Re-Tokenization vs. New-Pixel Decomposition & U4 Over-Zooming Context Loss."""
    acc_nat = float(native_vstar["accuracy_pct"])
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
        cn = float(native_vstar["category_breakdown"][cat]["accuracy_pct"])
        tot = cd - ca
        per_category[cat] = {
            "native_passive_acc_pct": round(cn, 4),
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
            "native_passive_acc_pct": round(acc_nat, 4),
            "cond_a_low_res_448_acc_pct": round(acc_a, 4),
            "cond_b_retokenize_448_crop_acc_pct": round(acc_b, 4),
            "cond_c_native_crop_only_acc_pct": round(acc_c, 4),
            "cond_d_low_res_plus_native_crop_acc_pct": round(acc_d, 4),
            "total_oracle_gain_pp": round(total_oracle_gain, 4),
            "retokenization_gain_pp": round(retok_gain, 4),
            "true_new_pixel_gain_pp": round(new_pixel_gain, 4),
            "retokenization_share_of_gain": round(retok_share, 6),
            "overzoom_context_loss_pp": round(overzoom_context_loss, 4),
            "native_full_minus_oracle_d_pp": round(acc_nat - acc_d, 4),
            "native_full_minus_lowres_a_pp": round(acc_nat - acc_a, 4),
            "matched_visual_tokens_b_vs_d": {
                "cond_b_mean_visual_tokens": cond_b["tokens"]["mean_visual_tokens"],
                "cond_d_mean_visual_tokens": cond_d["tokens"]["mean_visual_tokens"],
            },
        },
        "by_category": per_category,
    }


def compute_u6_cross_backbone_summary(backbones_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute U6 cross-backbone comparison deltas once >= 2 backbones are recorded."""
    keys = list(backbones_dict.keys())
    if len(keys) < 2:
        return {"status": "single_backbone_only", "backbones_present": keys}

    b1_key, b2_key = keys[0], keys[1]
    b1, b2 = backbones_dict[b1_key], backbones_dict[b2_key]

    deltas: dict[str, Any] = {
        "status": "complete_dual_backbone",
        "backbone_1": b1_key,
        "backbone_2": b2_key,
        "blind_acc_delta_pp": {},
        "native_passive_acc_delta_pp": {},
        "native_passive_e2e_ms_ratio_b2_over_b1": {},
        "native_passive_joules_ratio_b2_over_b1": {},
        "retokenization_decomposition_comparison": {},
    }

    for bench in BENCHMARK_ORDER:
        deltas["blind_acc_delta_pp"][bench] = round(
            float(b2["u2_blind_text_only"][bench]["accuracy_pct"])
            - float(b1["u2_blind_text_only"][bench]["accuracy_pct"]),
            4,
        )
        deltas["native_passive_acc_delta_pp"][bench] = round(
            float(b2["u1_u2_u3_native_highres_passive"][bench]["accuracy_pct"])
            - float(b1["u1_u2_u3_native_highres_passive"][bench]["accuracy_pct"]),
            4,
        )
        ms1 = float(b1["u1_u2_u3_native_highres_passive"][bench]["hardware_profile_b1_e2e"]["ms_per_image"])
        ms2 = float(b2["u1_u2_u3_native_highres_passive"][bench]["hardware_profile_b1_e2e"]["ms_per_image"])
        j1 = float(b1["u1_u2_u3_native_highres_passive"][bench]["hardware_profile_b1_e2e"]["joules_per_image"])
        j2 = float(b2["u1_u2_u3_native_highres_passive"][bench]["hardware_profile_b1_e2e"]["joules_per_image"])
        deltas["native_passive_e2e_ms_ratio_b2_over_b1"][bench] = round(ms2 / max(ms1, 1e-6), 4)
        deltas["native_passive_joules_ratio_b2_over_b1"][bench] = round(j2 / max(j1, 1e-6), 4)

    d1 = b1["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["overall"]
    d2 = b2["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["overall"]
    deltas["retokenization_decomposition_comparison"] = {
        "retokenization_gain_pp": {b1_key: d1["retokenization_gain_pp"], b2_key: d2["retokenization_gain_pp"]},
        "true_new_pixel_gain_pp": {b1_key: d1["true_new_pixel_gain_pp"], b2_key: d2["true_new_pixel_gain_pp"]},
        "overzoom_context_loss_pp": {b1_key: d1["overzoom_context_loss_pp"], b2_key: d2["overzoom_context_loss_pp"]},
    }
    return deltas


def run_backbone_audit(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    benchmarks = load_manifest_benchmarks(args.manifest)

    pynvml.nvmlInit()
    try:
        device = torch.device(args.device)
        dev_idx = device.index if device.index is not None else 0
        handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode("utf-8")
        idle_power_w = measure_idle_power_w(device_index=dev_idx, duration_sec=1.0)

        t_load0 = time.perf_counter()
        evaluator = PassiveVLMEvaluator(
            backbone_id=args.backbone,
            device=args.device,
            hf_cache=os.environ.get("HF_HOME"),
        )
        load_sec = time.perf_counter() - t_load0

        # Warmup on first vstar_bench item (clean payload, untimed)
        warm_payload, _ = split_inference_and_gt(benchmarks["vstar_bench"][0])
        evaluator.warmup(warm_payload, warm_payload["image_path"])

        # 1. U2 Blind / Text-Only Language-Prior Baseline across all 4 benchmarks
        blind_results: dict[str, Any] = {}
        for bench_name in BENCHMARK_ORDER:
            blind_results[bench_name] = run_benchmark_condition(
                evaluator=evaluator,
                bench_name=bench_name,
                items=benchmarks[bench_name],
                mode="blind",
            )

        # 2. U1 + U2 + U3 Native High-Res Passive Single-Pass across all 4 benchmarks
        native_results: dict[str, Any] = {}
        for bench_name in BENCHMARK_ORDER:
            native_results[bench_name] = run_benchmark_condition(
                evaluator=evaluator,
                bench_name=bench_name,
                items=benchmarks[bench_name],
                mode="native_passive",
            )

        # 3. U2 Re-Tokenization vs. New-Pixel Decomposition + U4 Over-Zooming on all 191 vstar_bench
        vstar_items = benchmarks["vstar_bench"]
        cond_a = run_benchmark_condition(
            evaluator=evaluator,
            bench_name="vstar_bench",
            items=vstar_items,
            mode="low_res_full_448",
            low_res_max_side=args.low_res_max_side,
        )
        cond_b = run_benchmark_condition(
            evaluator=evaluator,
            bench_name="vstar_bench",
            items=vstar_items,
            mode="low_res_full_448_plus_upsampled_448_crop",
            low_res_max_side=args.low_res_max_side,
            pad_ratio=args.crop_pad_ratio,
            min_crop_side=args.min_crop_side,
        )
        cond_c = run_benchmark_condition(
            evaluator=evaluator,
            bench_name="vstar_bench",
            items=vstar_items,
            mode="native_gt_crop_only",
            low_res_max_side=args.low_res_max_side,
            pad_ratio=args.crop_pad_ratio,
            min_crop_side=args.min_crop_side,
        )
        cond_d = run_benchmark_condition(
            evaluator=evaluator,
            bench_name="vstar_bench",
            items=vstar_items,
            mode="low_res_full_448_plus_native_gt_crop",
            low_res_max_side=args.low_res_max_side,
            pad_ratio=args.crop_pad_ratio,
            min_crop_side=args.min_crop_side,
        )
        decomposition = compute_retokenization_and_overzoom_summary(
            native_vstar=native_results["vstar_bench"],
            cond_a=cond_a,
            cond_b=cond_b,
            cond_c=cond_c,
            cond_d=cond_d,
        )

        # Aggregate top-level hardware & completeness summary for this backbone
        mean_native_ms = float(
            np.mean([native_results[b]["hardware_profile_b1_e2e"]["ms_per_image"] for b in BENCHMARK_ORDER])
        )
        mean_native_j = float(
            np.mean([native_results[b]["hardware_profile_b1_e2e"]["joules_per_image"] for b in BENCHMARK_ORDER])
        )

        backbone_report: dict[str, Any] = {
            "backbone_id": args.backbone,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_load_sec": round(load_sec, 3),
            "gpu_name": gpu_name,
            "idle_power_w": idle_power_w,
            "hyperparameters": {
                "seed": args.seed,
                "dtype": "bfloat16",
                "attn_implementation": "sdpa",
                "low_res_max_side": args.low_res_max_side,
                "crop_pad_ratio": args.crop_pad_ratio,
                "min_crop_side": args.min_crop_side,
                "qwen_native_max_pixels": QWEN_NATIVE_MAX_PIXELS if evaluator.is_qwen_vl else 0,
            },
            "fixed_T": {
                b: native_results[b]["accuracy_pct"] for b in BENCHMARK_ORDER
            },
            "chance_floor": {
                b: native_results[b]["chance_floor"] for b in BENCHMARK_ORDER
            },
            "hardware_profile_b1_e2e": {
                "includes_cpu_crop_and_io": True,
                "ms_per_image": round(mean_native_ms, 3),
                "joules_per_image": round(mean_native_j, 4),
            },
            "u2_blind_text_only": blind_results,
            "u1_u2_u3_native_highres_passive": native_results,
            "u2_u4_retokenization_and_overzoom_vstar": {
                "a_low_res_full_448": cond_a,
                "b_low_res_full_448_plus_upsampled_448_crop": cond_b,
                "c_native_gt_crop_only": cond_c,
                "d_low_res_full_448_plus_native_gt_crop": cond_d,
                "decomposition": decomposition,
            },
        }
        assert_complete_benchmark_report(backbone_report)
        return backbone_report
    finally:
        pynvml.nvmlShutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 Tranche 1B VLM Passive Controls Audit (U1-U4, U6)")
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE, help="HF model ID")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST, help="Path to tranche1b manifest.json")
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON, help="Output JSON path")
    parser.add_argument(
        "--append-json",
        action="store_true",
        help="Merge current backbone into existing output JSON instead of overwriting other backbones",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-res-max-side", type=int, default=448)
    parser.add_argument("--crop-pad-ratio", type=float, default=0.15)
    parser.add_argument("--min-crop-side", type=int, default=112)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    backbone_report = run_backbone_audit(args)

    if args.append_json and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            combined = json.load(f)
        if "backbones" not in combined or not isinstance(combined["backbones"], dict):
            combined["backbones"] = {}
    else:
        combined = {
            "meta": {
                "experiment": "phase1_tranche1b_vlm_passive_controls",
                "charter_version": "v4.1",
                "manifest_path": args.manifest,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "host": platform.node(),
            },
            "backbones": {},
        }

    combined["meta"]["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    combined["backbones"][args.backbone] = backbone_report
    combined["u6_cross_backbone_portability"] = compute_u6_cross_backbone_summary(combined["backbones"])

    # Gate 3: zero None / NaN / Inf across the entire JSON
    assert_no_null_or_nonfinite(combined)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"[OK] Saved {args.backbone} passive controls to {out_path}")
    for b in BENCHMARK_ORDER:
        bl = backbone_report["u2_blind_text_only"][b]["accuracy_pct"]
        nv = backbone_report["u1_u2_u3_native_highres_passive"][b]["accuracy_pct"]
        ms = backbone_report["u1_u2_u3_native_highres_passive"][b]["hardware_profile_b1_e2e"]["ms_per_image"]
        jj = backbone_report["u1_u2_u3_native_highres_passive"][b]["hardware_profile_b1_e2e"]["joules_per_image"]
        print(f"  {b:22s}: blind={bl:6.2f}% | native={nv:6.2f}% | e2e={ms:7.1f} ms/img | {jj:6.2f} J/img")
    dec = backbone_report["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["overall"]
    print(
        f"  vstar_decomp          : a(448)={dec['cond_a_low_res_448_acc_pct']:.2f}% | "
        f"b(retok)={dec['cond_b_retokenize_448_crop_acc_pct']:.2f}% (+{dec['retokenization_gain_pp']:.2f}pp) | "
        f"c(crop_only)={dec['cond_c_native_crop_only_acc_pct']:.2f}% | "
        f"d(oracle)={dec['cond_d_low_res_plus_native_crop_acc_pct']:.2f}% "
        f"(new_px=+{dec['true_new_pixel_gain_pp']:.2f}pp, overzoom_loss={dec['overzoom_context_loss_pp']:.2f}pp)"
    )


if __name__ == "__main__":
    main()
