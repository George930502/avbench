#!/usr/bin/env python3
"""Phase 2 Causal Disentanglement Evaluation: 3-Backbone Zero-Training Probes (`P1a`–`P3b`).

Executes all 6 pre-registered causal probes (`P1a`, `P1b`, `P1c`, `P1d`, `P2`, `P3a`/`P3b`)
across `Qwen/Qwen2.5-VL-7B-Instruct`, `inclusionAI/ZwZ-7B`, and
`llava-hf/llava-onevision-qwen2-7b-ov-hf` on the frozen Phase 1 1,091-query / 385-unique-image
zero-leakage manifest (`results/manifests/vlm_phase1_frozen.json`).

P2-00 v2 Adversarial-Audit Hardening (P0-1..P0-7, P1-1..P1-5):
- P0-1: Exact LLaVA-OV AnyRes rectangular `(H_unpad, W_unpad + 1)` grid with `image_newline`
  row framing and explicit 1D RoPE `position_ids` (zero `isqrt` scrambling).
- P0-2: Exact RoPE (`apply_rotary_pos_emb`) + full-prefix causal softmax SDPA `O(N_seq)`
  attention hook + contrastive relative attention + true early-layer exit (`_EarlyExitSignal`)
  with `Image.open`+resize inside `t0` + top-2 NMS dual-object boxes + Pareto `best_cfg`.
- P0-3: Restored `QWEN_MIN_PIXELS = 4 * 28 * 28` (Phase 1 parity), unified single-pad GT boxes,
  fixed `pool_stride=4` across datasets, Arm 0a `native_passive` & Arm 0b `uniform_768`,
  and per-arm `mean_n_vtok` reporting.
- P0-4: Matched-subset `hr4k_ocr_subset["native"]` baselines and diagnostic-only `N≈6` `rp_diag`.
- P0-5: Same-threshold (`tau_05`) P3a recall & FP, `raw_tau05` control, `POPE` present recall
  & dual-backbone balanced `HR4K` gates, plus balanced present+absent `P3b` with `[lr]` &
  `[lr, rand_crop]` controls.
- P0-6: `Image.open().convert("RGB")` inside `t0`, `logits_to_keep=1`, 30 unique stratified
  `HR4K` images (`15 single / 15 cross`), full 6-layer checkpoints + GPU-only & E2E fractions.
- P0-7: Deterministic balanced 4-cycle `HR4K` (`100 A/B/C/D`) + per-option prediction counts.
- P1-1..P1-5: Accurate per-probe & top-level `SupervisionTag` provenance, filtered wildlife-only
  `D_cal^(0)` (fail-closed if `< N`), `P1c` `DA/RP` + `n_vtok`, `P1d` CPU `||ΔW||` norms +
  `blind_vstar` + Phase-1-parity `vstar_448`, and fail-closed `require_nvml=True`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from avbench.core.invariants import (
    ProvenanceRecord,
    SupervisionTag,
    U1Certification,
    assert_cal_set_untouched,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
    assert_session_disjoint_splits,
)
from avbench.core.metrics import (
    compute_auroc,
    compute_containment_xyxy,
    compute_dual_object_hit,
    compute_iou_xyxy,
)
from avbench.core.profiling import (
    EXIT_CODE_CONTENTION_YIELD,
    GPUContentionError,
    NVMLPowerMonitor,
    check_gpu_quiescence,
    release_cuda_memory,
    yield_if_gpu_contended,
)
from avbench.datasets.manifest import resolve_data_root
from avbench.methods.components import (
    MCQ_LETTERS,
    build_balanced_hr4k_items,
    build_coordinate_anchored_pool_plan,
    calibrate_null_quantile,
    classify_dual_bbox_geometry,
    compute_llava_anyres_unpadded_shape,
    compute_tpr_at_fpr,
    compute_visual_pmi_mcq,
    compute_visual_pmi_yesno,
    evaluate_p2_00_verdicts,
    extract_topk_heatmap_boxes_xyxy,
    format_coordinate_grounded_prompt,
    format_three_way_absent_prompt,
    is_ocr_question_only,
    select_unique_stratified_items,
    separable_monotone_cdf_warp,
)

QWEN_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
LLAVA_ID = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
ZWZ_ID = "inclusionAI/ZwZ-7B"

# Phase 1 parity (`benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py`)
QWEN_MIN_PIXELS = 4 * 28 * 28  # 3,136 (prevents 16x blowup of small crops & small COCO/448 images)
QWEN_NATIVE_MAX_PIXELS = 16384 * 28 * 28  # 12,845,056 (16,384 vtok, Phase 1 parity)
YESNO_LABELS = ("Yes", "No")
SDPA_SCAN_LAYERS = (2, 4, 6, 14, 22)
SDPA_SCAN_SIDES = (448, 768, 1024)
P1A_LAYER_CHECKPOINTS = (0, 1, 3, 5, 11, 27)
GENERIC_ATTN_PROMPT = "Write a general description of the image."

# P1-2 fix: pure aquatic/bird/reptile/insect ImageNet-1K synset IDs (0..149, 300..339),
# strictly disjoint from ALL man-made/urban/vehicle/sign/household ImageNet-1K classes (400..999).
SAFE_IMAGENET_WILDLIFE_CLASSES = frozenset({str(c) for c in range(0, 150)} | {str(c) for c in range(300, 340)})

EXTERNAL_NULL_OBJECTS = (
    "fire hydrant",
    "traffic cone",
    "red umbrella",
    "yellow school bus",
    "green mailbox",
    "parking meter",
    "skateboard",
    "bicycle helmet",
    "stop sign",
    "microwave oven",
)


class _EarlyExitSignal(Exception):
    """Internal control-flow signal for true layer-k early exit in SDPA localization."""


# ---------------------------------------------------------------------------
# Portable Manifest, JSONL Checkpointing & Atomic Save Utilities
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_jsonl_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cached
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cached[str(rec["key"])] = rec
    return cached


def _append_jsonl_ckpt(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_null_or_nonfinite(record)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
        fh.flush()


def _resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img.copy()
    scale = max_side / float(longest)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=Image.Resampling.BICUBIC)


def _expand_xywh_to_xyxy(
    bbox_xywh: Sequence[float],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.15,
    min_side: int = 112,
) -> tuple[int, int, int, int]:
    bx, by, bw, bh = float(bbox_xywh[0]), float(bbox_xywh[1]), float(bbox_xywh[2]), float(bbox_xywh[3])
    if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
        bx *= img_w
        by *= img_h
        bw *= img_w
        bh *= img_h
    cx, cy = bx + 0.5 * bw, by + 0.5 * bh
    tw = max(bw * (1.0 + 2.0 * pad_ratio), float(min(min_side, img_w)))
    th = max(bh * (1.0 + 2.0 * pad_ratio), float(min(min_side, img_h)))
    x1 = max(0, min(img_w - 1, math.floor(cx - 0.5 * tw)))
    y1 = max(0, min(img_h - 1, math.floor(cy - 0.5 * th)))
    x2 = max(x1 + 1, min(img_w, math.ceil(cx + 0.5 * tw)))
    y2 = max(y1 + 1, min(img_h, math.ceil(cy + 0.5 * th)))
    return x1, y1, x2, y2


def _get_mcq_option_items(options: Any) -> list[tuple[str, str]]:
    if isinstance(options, dict):
        items = [(lbl, str(options[lbl]).strip()) for lbl in MCQ_LETTERS if lbl in options]
        if items:
            return items
        return [(str(k).strip().upper(), str(v).strip()) for k, v in sorted(options.items())]
    if isinstance(options, list):
        return [(MCQ_LETTERS[i], str(opt).strip()) for i, opt in enumerate(options) if i < len(MCQ_LETTERS)]
    return []


def _format_standard_prompt(payload: Mapping[str, Any], is_yesno: bool, image_mode: str = "single") -> str:
    question = str(payload["question"]).strip()
    if is_yesno:
        if "yes or no" not in question.lower():
            return f"{question}\nAnswer with Yes or No directly."
        return f"{question}\nAnswer with a single word: Yes or No."
    option_items = _get_mcq_option_items(payload.get("options", {}))
    lines = [
        opt if opt.startswith((f"{lbl}.", f"({lbl})", f"{lbl})")) else f"{lbl}. {opt}" for lbl, opt in option_items
    ]
    prefix = ""
    if image_mode == "full_plus_crops":
        prefix = (
            "The first image is a low-resolution full view of the scene, followed by zoomed-in crop(s) "
            "of relevant region(s). Use both the global view and the crop(s) to answer the question.\n"
        )
    return (
        f"{prefix}{question}\n"
        + "\n".join(lines)
        + "\nAnswer with the option's letter from the given choices directly."
    )


def _normalize_gt(raw: Any, is_yesno: bool, options: Any = None) -> str:
    ans = str(raw).strip()
    if is_yesno:
        return "Yes" if ans.lower() in ("yes", "y", "1", "true", "present") else "No"
    cleaned = ans.lstrip("(").rstrip(").").strip().upper()
    if cleaned and cleaned[0] in MCQ_LETTERS:
        return cleaned[0]
    for lbl, txt in _get_mcq_option_items(options):
        if txt.lower() == ans.lower():
            return lbl
    raise ValueError(f"Unrecognized GT answer: {raw!r}")


def _discover_external_null_images(data_root: Path, eval_rel_paths: set[str], limit: int = 100) -> list[Path]:
    """Build strictly split-disjoint external unlabeled pool D_cal^(0) with synset filtering (fixes P1-2).

    - On ImageNet-V2: restricts strictly to wildlife classes (`0..149`, `300..339`) so none of
      `EXTERNAL_NULL_OBJECTS` (urban/vehicle/household items) collide with ImageNet-1K GT classes.
    - On ADE20K fallback: restricts strictly to `images/**/*.jpg|jpeg` (never annotation `.png` masks).
    - Fails closed if fewer than `limit` clean images are found (never silent `tau_05 = 0.0`).
    """
    imgs: list[Path] = []
    in_root = data_root / "imagenetv2" / "imagenetv2-matched-frequency-format-val"
    if in_root.is_dir():
        imgs = sorted(
            p
            for p in in_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and p.parent.name in SAFE_IMAGENET_WILDLIFE_CLASSES
        )
    else:
        ade_img_root = data_root.parent / "data" / "ade20k" / "images"
        if ade_img_root.is_dir():
            imgs = sorted(p for p in ade_img_root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})

    if len(imgs) < limit:
        raise RuntimeError(
            f"D_cal^(0) FAIL-CLOSED: found only {len(imgs)} clean external null images under {data_root} "
            f"(required >= {limit}). Cannot silently fall back to tau_05 = 0.0."
        )

    rng = random.Random(20261208)
    rng.shuffle(imgs)
    selected = imgs[:limit]
    assert_session_disjoint_splits(
        {
            "d_cal_null": [str(p.resolve()) for p in selected],
            "eval_manifest": sorted(eval_rel_paths),
        },
        session_id_fn=lambda s: Path(s).stem,
    )
    assert_cal_set_untouched(["d_cal_null_unlabeled_only"], cal_split_name="eval_manifest")
    return selected


def _purge_hf_model_cache(model_id: str) -> None:
    """Remove a single model's HuggingFace hub cache directory to obey `< 45 GB / 250 GB`."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    slug = "models--" + model_id.replace("/", "--")
    for sub in (hf_home / "hub" / slug, hf_home / slug):
        if sub.is_dir():
            shutil.rmtree(sub, ignore_errors=True)


def _rotate_half(x: Any) -> Any:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return x.new_empty(x.shape) if half == 0 else __import__("torch").cat((-x2, x1), dim=-1)


# ---------------------------------------------------------------------------
# Unified VLM Engine with Exact RoPE SDPA Hook & Exact Track-B 2D Token Pooling
# ---------------------------------------------------------------------------


class DisentanglementVLMEngine:
    """Zero-retuning VLM engine supporting Qwen2.5-VL-7B, ZwZ-7B, and LLaVA-OV-7B."""

    def __init__(self, model_id: str, device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.model_id = model_id
        self.device = torch.device(device)
        self.is_qwen = "qwen2.5-vl" in model_id.lower() or "zwz" in model_id.lower()
        self.is_llava = "llava-onevision" in model_id.lower()

        proc_kwargs: dict[str, Any] = {}
        if self.is_qwen:
            proc_kwargs["min_pixels"] = QWEN_MIN_PIXELS
            proc_kwargs["max_pixels"] = QWEN_NATIVE_MAX_PIXELS
        self.processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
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

        self.image_token_id = int(
            getattr(self.model.config, "image_token_id", None) or getattr(self.model.config, "image_token_index", 0)
        )
        self.mcq_groups = self._build_groups({"A": ["A", " A"], "B": ["B", " B"], "C": ["C", " C"], "D": ["D", " D"]})
        self.yesno_groups = self._build_groups(
            {
                "Yes": ["Yes", " Yes", "yes", " yes", "YES", " YES"],
                "No": ["No", " No", "no", " no", "NO", " NO"],
            }
        )

    def _build_groups(self, surface: Mapping[str, Sequence[str]]) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        seen: set[int] = set()
        for lbl, forms in surface.items():
            ids: list[int] = []
            for f in forms:
                toks = self.tokenizer.encode(f, add_special_tokens=False)
                if len(toks) == 1 and toks[0] not in seen:
                    ids.append(int(toks[0]))
                    seen.add(int(toks[0]))
            if not ids:
                ids.append(int(self.tokenizer.encode(lbl, add_special_tokens=False)[0]))
            groups[lbl] = ids
        return groups

    def close(self) -> None:
        del self.model
        del self.processor
        release_cuda_memory()

    def _prepare_inputs(self, prompt_text: str, images: list[Image.Image] | None) -> dict[str, Any]:
        if not images:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            try:
                inputs = self.processor(text=[text], return_tensors="pt", padding=False)
            except Exception:
                inputs = self.tokenizer([text], return_tensors="pt", padding=False)
        else:
            content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=images, return_tensors="pt", padding=False)
        return {k: v.to(self.device) if self.torch.is_tensor(v) else v for k, v in inputs.items()}

    def _resolve_llava_anyres_grid(self, inputs: Mapping[str, Any], n_anyres: int) -> tuple[int, int] | None:
        """Compute exact unpadded `(gh, gw)` for LLaVA-OV AnyRes tokens (before `image_newline` column)."""
        from transformers.models.llava_onevision.modeling_llava_onevision import get_anyres_image_grid_shape

        img_sz = inputs["image_sizes"][0].tolist()
        orig_h, orig_w = int(img_sz[0]), int(img_sz[1])
        vis_cfg = self.model.config.vision_config
        base_grid = int(vis_cfg.image_size) // int(vis_cfg.patch_size)
        num_ph, num_pw = get_anyres_image_grid_shape(
            (orig_h, orig_w),
            self.model.config.image_grid_pinpoints,
            int(vis_cfg.image_size),
        )
        aspect_str = str(getattr(self.model.config, "vision_aspect_ratio", "anyres_max_9"))
        max_patches = int(aspect_str.replace("anyres_max_", ""))
        gh, gw = compute_llava_anyres_unpadded_shape(
            orig_h, orig_w, int(num_ph), int(num_pw), base_grid=base_grid, max_num_patches=max_patches
        )
        if gh * (gw + 1) == n_anyres:
            return gh, gw
        return None

    def _forward_last_logits(self, inputs: Mapping[str, Any]) -> Any:
        """Forward pass projecting ONLY the final token through `lm_head` (`logits_to_keep=1`)."""
        try:
            out = self.model(**inputs, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = self.model(**inputs, use_cache=False)
        return out.logits[0, -1, :].float()

    def _score_logits(
        self,
        last_logits: Any,
        labels: Sequence[str],
        is_yesno: bool,
    ) -> tuple[str, dict[str, float], dict[str, float]]:
        groups = self.yesno_groups if is_yesno else self.mcq_groups
        raw_scores: dict[str, float] = {}
        for lbl in labels:
            ids = groups[lbl]
            raw_scores[lbl] = float(self.torch.logsumexp(last_logits[ids], dim=0).item())
        vals = np.array([raw_scores[lbl] for lbl in labels], dtype=np.float64)
        vals_shift = vals - float(vals.max())
        log_z = float(np.log(np.exp(vals_shift).sum()))
        logprobs = {lbl: float(vals_shift[i] - log_z) for i, lbl in enumerate(labels)}
        probs = {lbl: float(math.exp(logprobs[lbl])) for lbl in labels}
        pred = max(logprobs.items(), key=lambda kv: kv[1])[0]
        return pred, logprobs, probs

    def score_forward(
        self,
        prompt_text: str,
        images: list[Image.Image] | None,
        labels: Sequence[str],
        is_yesno: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        inputs = self._prepare_inputs(prompt_text, images)
        n_vis = int((inputs["input_ids"][0] == self.image_token_id).sum().item()) if images else 0
        self.torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()
        with self.torch.inference_mode():
            last_logits = self._forward_last_logits(inputs)
        self.torch.cuda.synchronize(self.device)
        t_gpu1 = time.perf_counter()
        pred, logprobs, probs = self._score_logits(last_logits, labels, is_yesno)
        return {
            "pred": pred,
            "logprobs": logprobs,
            "probs": probs,
            "conf": float(probs[pred]),
            "n_visual_tokens": n_vis,
            "gpu_ms": (t_gpu1 - t_gpu0) * 1000.0,
            "e2e_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def profile_p1a_components(self, prompt_text: str, img_path: Path) -> dict[str, float]:
        """Measure exact disk-I/O, CPU-prep, ViT, and cumulative LLM_layers_0..k ms in one pass (fixes P0-6)."""
        torch = self.torch
        t0 = time.perf_counter()
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        t_io_end = time.perf_counter()
        inputs = self._prepare_inputs(prompt_text, [rgb])
        t_cpu_end = time.perf_counter()
        img_io_ms = (t_io_end - t0) * 1000.0
        prep_ms = (t_cpu_end - t_io_end) * 1000.0
        cpu_io_ms = (t_cpu_end - t0) * 1000.0
        n_vis = int((inputs["input_ids"][0] == self.image_token_id).sum().item())

        events: dict[str, Any] = {}
        hooks: list[Any] = []

        def _mark(name: str) -> None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            events[name] = ev

        vis_mod = self.model.model.visual if self.is_qwen else self.model.model.vision_tower
        hooks.append(vis_mod.register_forward_pre_hook(lambda m, inp: _mark("vit_start")))
        hooks.append(vis_mod.register_forward_hook(lambda m, inp, out: _mark("vit_end")))
        if self.is_llava:
            proj = self.model.model.multi_modal_projector
            hooks.append(proj.register_forward_hook(lambda m, inp, out: _mark("proj_end")))

        layers = self.model.model.language_model.layers
        hooks.append(layers[0].register_forward_pre_hook(lambda m, inp: _mark("llm_start")))
        for idx in P1A_LAYER_CHECKPOINTS:
            if idx < len(layers):
                hooks.append(layers[idx].register_forward_hook(lambda m, inp, out, k=idx: _mark(f"llm_l{k}_end")))

        torch.cuda.synchronize(self.device)
        t_gpu0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _ = self._forward_last_logits(inputs)
            torch.cuda.synchronize(self.device)
        finally:
            for h in hooks:
                h.remove()
        gpu_total_ms = (time.perf_counter() - t_gpu0) * 1000.0
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        vit_end_key = "proj_end" if (self.is_llava and "proj_end" in events) else "vit_end"
        vit_ms = float(events["vit_start"].elapsed_time(events[vit_end_key])) if "vit_start" in events else 0.0
        last_layer_key = f"llm_l{min(P1A_LAYER_CHECKPOINTS[-1], len(layers) - 1)}_end"
        llm_total_ms = (
            float(events["llm_start"].elapsed_time(events[last_layer_key]))
            if ("llm_start" in events and last_layer_key in events)
            else max(0.0, gpu_total_ms - vit_ms)
        )
        out: dict[str, float] = {
            "img_io_ms": img_io_ms,
            "prep_ms": prep_ms,
            "cpu_io_ms": cpu_io_ms,
            "vit_ms": vit_ms,
            "llm_total_ms": llm_total_ms,
            "gpu_total_ms": gpu_total_ms,
            "e2e_ms": e2e_ms,
            "n_visual_tokens": float(n_vis),
        }
        for idx in P1A_LAYER_CHECKPOINTS:
            k = f"llm_l{idx}_end"
            if "llm_start" in events and k in events:
                out[f"llm_layers_0_{idx}_ms"] = float(events["llm_start"].elapsed_time(events[k]))
        return out

    def _extract_single_prompt_sdpa_maps(
        self,
        prompt_text: str,
        image: Image.Image,
        layers_to_hook: Sequence[int],
    ) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
        """Exact RoPE + full-prefix causal softmax SDPA visual attention with true layer-k early exit."""
        torch = self.torch
        inputs = self._prepare_inputs(prompt_text, [image])
        ids = inputs["input_ids"][0]
        vis_pos = torch.where(ids == self.image_token_id)[0]
        if len(vis_pos) == 0:
            return {}, (1, 1)

        if self.is_qwen and "image_grid_thw" in inputs:
            merge = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
            gh = int(inputs["image_grid_thw"][0, 1].item()) // merge
            gw = int(inputs["image_grid_thw"][0, 2].item()) // merge
            vis_spatial_idx = vis_pos[: gh * gw]
        else:
            # P0-2c & P1-NEW-3 fix: use LLaVA-OV high-res AnyRes (H_unpad, W_unpad) grid; fail-closed on mismatch!
            base_n = min(729, len(vis_pos))
            n_anyres = len(vis_pos) - base_n
            if n_anyres > 16:
                anyres_shape = self._resolve_llava_anyres_grid(inputs, n_anyres)
                if anyres_shape is None:
                    raise RuntimeError(
                        f"LLaVA AnyRes grid mismatch in P1b: n_anyres={n_anyres}, image_sizes={inputs.get('image_sizes')}"
                    )
                gh, gw = anyres_shape
                anyres_pos = vis_pos[base_n:]
                vis_spatial_idx = anyres_pos.view(gh, gw + 1)[:, :gw].reshape(-1)
            else:
                side = max(1, math.isqrt(base_n))
                gh, gw = side, side
                vis_spatial_idx = vis_pos[: gh * gw]

        llm_layers = self.model.model.language_model.layers
        valid_layers = sorted(idx for idx in set(layers_to_hook) if 0 <= idx < len(llm_layers))
        if not valid_layers:
            return {}, (gh, gw)
        max_layer = valid_layers[-1]

        # Extract mrope_section if Qwen2.5-VL produces 4D [3, B, L, D] position_embeddings (P0-NEW-1)
        mrope_sec_raw: Sequence[int] | None = None
        for cfg_obj in (
            self.model.config,
            getattr(self.model.config, "text_config", None),
        ):
            if cfg_obj is None:
                continue
            for attr in ("rope_scaling", "rope_parameters"):
                d = getattr(cfg_obj, attr, None)
                if isinstance(d, Mapping) and "mrope_section" in d:
                    mrope_sec_raw = list(d["mrope_section"])
                    break
            if mrope_sec_raw is not None:
                break

        def _fold_rope_3d(t: Any, seq_len: int) -> Any:
            if t.ndim == 4:
                sec = [int(x) for x in (mrope_sec_raw or [16, 24, 24])] * 2
                if sum(sec) != int(t.shape[-1]):
                    raise RuntimeError(f"M-RoPE fold mismatch: 4D shape={tuple(t.shape)} vs mrope_section*2={sec}.")
                t = torch.cat([m[i % 3] for i, m in enumerate(t.split(sec, dim=-1))], dim=-1)
            if t.ndim != 3 or int(t.shape[0]) != 1 or int(t.shape[1]) != seq_len:
                raise RuntimeError(
                    f"SDPA hook RoPE shape violation: expected (1, {seq_len}, head_dim), got {tuple(t.shape)}."
                )
            return t

        captured: dict[int, np.ndarray] = {}
        hooks: list[Any] = []

        def _make_attn_hook(layer_idx: int) -> Any:
            def _pre_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hidden = args[0] if args else kwargs.get("hidden_states")
                pos_emb = kwargs.get("position_embeddings")
                if hidden is None or pos_emb is None:
                    raise RuntimeError(
                        f"SDPA hook layer {layer_idx} missing required hidden_states or position_embeddings."
                    )
                cos_raw, sin_raw = pos_emb
                with torch.inference_mode():
                    seq_len = int(hidden.shape[1])
                    cos = _fold_rope_3d(cos_raw, seq_len)
                    sin = _fold_rope_3d(sin_raw, seq_len)
                    # Last token attends causally to the ENTIRE prefix 0..seq_len-1
                    q_last = module.q_proj(hidden[:, -1:, :])
                    k_all = module.k_proj(hidden)
                    head_dim = int(module.head_dim)
                    n_q = q_last.shape[-1] // head_dim
                    n_kv = k_all.shape[-1] // head_dim
                    q_last = q_last.view(1, 1, n_q, head_dim).transpose(1, 2)  # [1, n_q, 1, d]
                    k_all = k_all.view(1, seq_len, n_kv, head_dim).transpose(1, 2)  # [1, n_kv, L, d]

                    # P0-2a & P0-NEW-1 fix: apply EXACT 3D-folded RoPE to Q and K before scaled dot product
                    cos_q = cos[:, -1:, :].unsqueeze(1)
                    sin_q = sin[:, -1:, :].unsqueeze(1)
                    q_rot = (q_last * cos_q) + (_rotate_half(q_last) * sin_q)

                    cos_k = cos.unsqueeze(1)
                    sin_k = sin.unsqueeze(1)
                    k_rot = (k_all * cos_k) + (_rotate_half(k_all) * sin_k)

                    if n_kv != n_q:
                        k_rot = k_rot.repeat_interleave(n_q // n_kv, dim=1)

                    scaling = float(getattr(module, "scaling", head_dim**-0.5))
                    # Exact causal softmax over full prefix 0..L-1 (auto-downweights BOS/text sink heads!)
                    scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-1, -2)) * scaling
                    attn_probs = torch.softmax(scores, dim=-1)  # [1, n_q, 1, L]
                    vis_attn = attn_probs[0, :, 0, vis_spatial_idx].mean(dim=0)
                    captured[layer_idx] = vis_attn.detach().cpu().numpy().reshape(gh, gw)

            return _pre_hook

        def _early_exit_hook(module: Any, args: tuple[Any, ...], out: Any) -> None:
            raise _EarlyExitSignal()

        for idx in valid_layers:
            hooks.append(llm_layers[idx].self_attn.register_forward_pre_hook(_make_attn_hook(idx), with_kwargs=True))
        # P0-2d fix: true early-layer exit immediately after max(layers_to_hook)
        hooks.append(llm_layers[max_layer].register_forward_hook(_early_exit_hook))

        torch.cuda.synchronize(self.device)
        try:
            with torch.inference_mode():
                try:
                    _ = self._forward_last_logits(inputs)
                except _EarlyExitSignal:
                    pass
            torch.cuda.synchronize(self.device)
        finally:
            for h in hooks:
                h.remove()
        return captured, (gh, gw)

    def extract_sdpa_qk_heatmaps(
        self,
        question: str,
        image_or_path: Image.Image | Path,
        layers_to_hook: Sequence[int] = SDPA_SCAN_LAYERS,
        *,
        resize_max_side: int | None = None,
        compute_relative: bool = True,
    ) -> dict[str, Any]:
        """SDPA-native exact RoPE visual attention heatmaps (raw 1-pass + contrastive relative).

        Includes disk decode & resize inside `t0` whenever `image_or_path` is a `Path` (fixes P0-2d).
        """
        t0 = time.perf_counter()
        if isinstance(image_or_path, Path):
            with Image.open(image_or_path) as im:
                rgb = im.convert("RGB")
        else:
            rgb = image_or_path.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = _resize_max_side(rgb, resize_max_side) if resize_max_side is not None else rgb

        prompt_q = f"{question.strip()}\nAnswer concisely."
        raw_maps, hw = self._extract_single_prompt_sdpa_maps(prompt_q, resized, layers_to_hook)
        raw_ms = (time.perf_counter() - t0) * 1000.0

        rel_maps: dict[int, np.ndarray] = {}
        rel_ms = raw_ms
        if compute_relative and raw_maps:
            gen_maps, _ = self._extract_single_prompt_sdpa_maps(GENERIC_ATTN_PROMPT, resized, layers_to_hook)
            for l_idx, rmap in raw_maps.items():
                gmap = gen_maps.get(l_idx)
                if gmap is not None and gmap.shape == rmap.shape:
                    rel_maps[l_idx] = rmap / (gmap + 1e-6)
                else:
                    rel_maps[l_idx] = rmap
            rel_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "raw_maps": raw_maps,
            "rel_maps": rel_maps,
            "grid_hw": hw,
            "orig_wh": (orig_w, orig_h),
            "raw_ms": raw_ms,
            "rel_ms": rel_ms,
        }

    def score_track_b_token_pooled(
        self,
        prompt_text: str,
        image: Image.Image,
        bboxes_xywh_norm: Sequence[Sequence[float]],
        labels: Sequence[str],
        is_yesno: bool,
        pool_stride: int = 4,
        pad_ratio: float = 0.0,
        min_fg_side: int = 2,
    ) -> dict[str, Any]:
        """Track B Oracle: Coordinate-anchored multi-scale background pooling (S=1, zero retraining).

        - Qwen2.5-VL: preserves exact unique 3D M-RoPE `position_ids` (fixes P1-4).
        - LLaVA-OV: uses exact rectangular AnyRes `(H_unpad, W_unpad)` grid stripping/preserving
          `image_newline` per row + exact original 1D RoPE `position_ids` (fixes P0-1).
        """
        torch = self.torch
        t0 = time.perf_counter()
        inputs = self._prepare_inputs(prompt_text, [image])
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        vis_pos = torch.where(input_ids[0] == self.image_token_id)[0]
        if len(vis_pos) == 0:
            return self.score_forward(prompt_text, [image], labels, is_yesno)

        with torch.inference_mode():
            full_embeds = self.model.model.get_input_embeddings()(input_ids)
            if self.is_qwen:
                vis_out = self.model.model.get_image_features(
                    inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]
                )
                vis_feats = vis_out.pooler_output[0]  # [gh*gw, D]
                merge = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
                gh = int(inputs["image_grid_thw"][0, 1].item()) // merge
                gw = int(inputs["image_grid_thw"][0, 2].item()) // merge
                vis_start = int(vis_pos[0].item())
                vis_end = vis_start + gh * gw
                full_embeds = full_embeds.clone()
                full_embeds[0, vis_start:vis_end, :] = vis_feats.to(full_embeds.dtype)
                mm_types = inputs.get("mm_token_type_ids")
                if mm_types is None:
                    mm_types = (input_ids == self.image_token_id).to(dtype=torch.int32)
                pos_ids, _ = self.model.model.get_rope_index(
                    input_ids=input_ids,
                    mm_token_type_ids=mm_types,
                    image_grid_thw=inputs["image_grid_thw"],
                    attention_mask=attention_mask,
                )
                plan = build_coordinate_anchored_pool_plan(
                    gh,
                    gw,
                    bboxes_xywh_norm,
                    pool_stride=pool_stride,
                    pad_ratio=pad_ratio,
                    min_fg_side=min_fg_side,
                )
                compact_embeds_list = []
                compact_pos_list = []
                for tok in plan["tokens"]:
                    idxs = tok["flat_indices"]
                    if len(idxs) == 1:
                        compact_embeds_list.append(vis_feats[idxs[0]])
                    else:
                        compact_embeds_list.append(vis_feats[idxs].mean(dim=0))
                    center_flat = tok["center_r"] * gw + tok["center_c"]
                    compact_pos_list.append(pos_ids[:, :, vis_start + center_flat])

                compact_vis = torch.stack(compact_embeds_list, dim=0).unsqueeze(0).to(full_embeds.dtype)
                compact_vis_pos = torch.stack(compact_pos_list, dim=2)
                new_embeds = torch.cat([full_embeds[:, :vis_start, :], compact_vis, full_embeds[:, vis_end:, :]], dim=1)
                new_pos = torch.cat([pos_ids[:, :, :vis_start], compact_vis_pos, pos_ids[:, :, vis_end:]], dim=2)
                new_mask = torch.ones((1, new_embeds.shape[1]), dtype=torch.long, device=self.device)
                lm_out = self.model.model.language_model(
                    inputs_embeds=new_embeds, position_ids=new_pos, attention_mask=new_mask, use_cache=False
                )
                last_logits = self.model.lm_head(lm_out.last_hidden_state[:, -1:, :])[0, 0, :].float()
                n_compact = int(compact_vis.shape[1])
            else:
                # P0-1 fix: exact rectangular AnyRes (gh, gw + 1) grid with row-end image_newline & 1D RoPE pos_ids
                vis_out = self.model.model.get_image_features(inputs["pixel_values"], image_sizes=inputs["image_sizes"])
                vis_feats = vis_out[0] if isinstance(vis_out, (list, tuple)) else vis_out.pooler_output[0]
                vis_start = int(vis_pos[0].item())
                vis_end = int(vis_pos[-1].item()) + 1
                seq_len = int(input_ids.shape[1])
                base_n = min(729, vis_feats.shape[0])
                base_feats = vis_feats[:base_n]
                anyres_feats = vis_feats[base_n:]
                if int(anyres_feats.shape[0]) > 16:
                    anyres_shape = self._resolve_llava_anyres_grid(inputs, int(anyres_feats.shape[0]))
                    if anyres_shape is None:
                        raise RuntimeError(
                            f"LLaVA AnyRes grid mismatch in Track B: n_anyres={int(anyres_feats.shape[0])}, "
                            f"image_sizes={inputs.get('image_sizes')}"
                        )
                    gh, gw = anyres_shape
                    anyres_2d = anyres_feats.view(gh, gw + 1, -1)
                    spatial_flat = anyres_2d[:, :gw, :].reshape(gh * gw, -1)
                    newlines = anyres_2d[:, gw, :]  # [gh, D]
                    plan = build_coordinate_anchored_pool_plan(
                        gh,
                        gw,
                        bboxes_xywh_norm,
                        pool_stride=pool_stride,
                        pad_ratio=pad_ratio,
                        min_fg_side=min_fg_side,
                    )
                    rows_by_r: dict[int, list[dict[str, Any]]] = {}
                    for tok in plan["tokens"]:
                        rows_by_r.setdefault(int(tok["center_r"]), []).append(tok)

                    anyres_emb_list = []
                    anyres_pos_list: list[int] = []
                    for r in sorted(rows_by_r.keys()):
                        for tok in rows_by_r[r]:
                            idxs = tok["flat_indices"]
                            emb = spatial_flat[idxs[0]] if len(idxs) == 1 else spatial_flat[idxs].mean(dim=0)
                            anyres_emb_list.append(emb)
                            anyres_pos_list.append(vis_start + base_n + r * (gw + 1) + int(tok["center_c"]))
                        # Preserve row-end image_newline at its exact original sequence coordinate
                        anyres_emb_list.append(newlines[r])
                        anyres_pos_list.append(vis_start + base_n + r * (gw + 1) + gw)

                    compact_anyres = torch.stack(anyres_emb_list, dim=0)
                    compact_vis = torch.cat([base_feats, compact_anyres], dim=0).unsqueeze(0).to(full_embeds.dtype)
                    pre_pos = list(range(0, vis_start))
                    base_pos = list(range(vis_start, vis_start + base_n))
                    post_pos = list(range(vis_end, seq_len))
                    new_pos = torch.tensor(
                        [pre_pos + base_pos + anyres_pos_list + post_pos], dtype=torch.long, device=self.device
                    )
                else:
                    compact_vis = vis_feats.unsqueeze(0).to(full_embeds.dtype)
                    new_pos = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0)

                new_embeds = torch.cat([full_embeds[:, :vis_start, :], compact_vis, full_embeds[:, vis_end:, :]], dim=1)
                new_mask = torch.ones((1, new_embeds.shape[1]), dtype=torch.long, device=self.device)
                lm_out = self.model.model.language_model(
                    inputs_embeds=new_embeds, position_ids=new_pos, attention_mask=new_mask, use_cache=False
                )
                last_logits = self.model.lm_head(lm_out.last_hidden_state[:, -1:, :])[0, 0, :].float()
                n_compact = int(compact_vis.shape[1])

        torch.cuda.synchronize(self.device)
        pred, logprobs, probs = self._score_logits(last_logits, labels, is_yesno)
        return {
            "pred": pred,
            "logprobs": logprobs,
            "probs": probs,
            "n_visual_tokens": n_compact,
            "e2e_ms": (time.perf_counter() - t0) * 1000.0,
        }


# ---------------------------------------------------------------------------
# Wave Runners (P1a, P1b, P1c, P2, P3a, P3b + P1d Weight Swap & Supplement)
# ---------------------------------------------------------------------------


def _run_backbone_wave(
    *,
    wave_name: str,
    model_id: str,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    """Run all probes (P1a, P1b, P1c, P2, P3a, P3b) for one base backbone under ADR-0005."""
    yield_if_gpu_contended(check_util=False, require_nvml=True)

    vstar_items = manifest["benchmarks"]["vstar_bench"]
    # P0-7 fix: deterministic balanced 4-cycle HR-Bench 4K (100 A/B/C/D)
    hr4k_items = build_balanced_hr4k_items(manifest["benchmarks"]["hrbench_4k"])
    pope_items = manifest["benchmarks"]["pope"]
    abs_items = manifest["benchmarks"]["vstar_absent_stress"]

    if smoke:
        # P1-NEW-4 fix: stratify smoke across 5 DA + 5 RP (prioritizing dual-bbox RP items!)
        da_items = [x for x in vstar_items if x["inference"]["category"] == "direct_attributes"]
        rp_dual = [
            x
            for x in vstar_items
            if x["inference"]["category"] != "direct_attributes" and len(x["gt_audit_only"].get("bboxes_xywh", [])) >= 2
        ]
        rp_other = [
            x
            for x in vstar_items
            if x["inference"]["category"] != "direct_attributes" and len(x["gt_audit_only"].get("bboxes_xywh", [])) < 2
        ]
        vstar_items = da_items[:5] + (rp_dual + rp_other)[:5]
        hr4k_items = select_unique_stratified_items(hr4k_items, n_total=10)
        pope_items = (
            pope_items[:5] + [x for x in pope_items if _normalize_gt(x["gt_audit_only"]["answer"], True) == "No"][:5]
        )
        abs_items = (
            abs_items[:5] + [x for x in abs_items if _normalize_gt(x["gt_audit_only"]["answer"], True) == "No"][:5]
        )

    eval_paths = {str(x["inference"]["image_path"]) for grp in manifest["benchmarks"].values() for x in grp}
    null_imgs = _discover_external_null_images(data_root, eval_paths, limit=10 if smoke else 100)

    engine = DisentanglementVLMEngine(model_id=model_id)
    wave_out: dict[str, Any] = {
        "wave": wave_name,
        "protocol_version": "P2-00_v2",
        "model_id": model_id,
        "smoke": smoke,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:
        # 0. 10-image bf16 ULP determinism canary
        canary_diffs: list[float] = []
        canary_matches = 0
        for item in vstar_items[: min(10, len(vstar_items))]:
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            assert_no_forbidden_metadata(inf)
            labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
            prompt = _format_standard_prompt(inf, is_yesno=False)
            with Image.open(data_root / inf["image_path"]) as im:
                rgb = im.convert("RGB")
                r1 = engine.score_forward(prompt, [rgb], labels, is_yesno=False)
                r2 = engine.score_forward(prompt, [rgb], labels, is_yesno=False)
            canary_diffs.append(max(abs(r1["logprobs"][k] - r2["logprobs"][k]) for k in labels))
            canary_matches += int(r1["pred"] == r2["pred"])
        wave_out["bf16_determinism_canary"] = {
            "n": min(10, len(vstar_items)),
            "max_abs_logit_diff": float(max(canary_diffs)) if canary_diffs else 0.0,
            "pred_match_rate": float(canary_matches / max(min(10, len(vstar_items)), 1)),
        }

        # 1. P1a: 4K Component Timing Split on 30 UNIQUE stratified images (15 single / 15 cross)
        p1a_items = select_unique_stratified_items(hr4k_items, n_total=(5 if smoke else 30))
        mon = NVMLPowerMonitor(poll_hz=50.0, quiescence_poll_interval_s=0.5)
        for w_item in p1a_items[: min(3, len(p1a_items))]:
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = w_item["inference"]
            engine.profile_p1a_components(_format_standard_prompt(inf, is_yesno=False), data_root / inf["image_path"])

        p1a_rows: list[dict[str, float]] = []
        mon.start()
        t_p1a0 = time.perf_counter()
        try:
            for item in p1a_items:
                inf = item["inference"]
                assert_no_forbidden_metadata(inf)
                row = engine.profile_p1a_components(
                    _format_standard_prompt(inf, is_yesno=False), data_root / inf["image_path"]
                )
                if mon.contention_detected:
                    break
                p1a_rows.append(row)
            p1a_elapsed = max(time.perf_counter() - t_p1a0, 1e-9)
        finally:
            p1a_nvml = mon.stop()

        if p1a_nvml["u1_certification"] != U1Certification.QUIESCENT_CERTIFIED.value:
            release_cuda_memory()
            raise GPUContentionError(
                f"Mid-slice contention or unverified NVML during P1a: {p1a_nvml['u1_certification']}",
                exit_code=EXIT_CODE_CONTENTION_YIELD,
            )

        mean_e2e = float(np.mean([r["e2e_ms"] for r in p1a_rows]))
        mean_img_io = float(np.mean([r["img_io_ms"] for r in p1a_rows]))
        mean_prep = float(np.mean([r["prep_ms"] for r in p1a_rows]))
        mean_cpu = float(np.mean([r["cpu_io_ms"] for r in p1a_rows]))
        mean_vit = float(np.mean([r["vit_ms"] for r in p1a_rows]))
        mean_llm = float(np.mean([r["llm_total_ms"] for r in p1a_rows]))
        mean_gpu_tot = float(np.mean([r["gpu_total_ms"] for r in p1a_rows]))
        mean_vtok = float(np.mean([r["n_visual_tokens"] for r in p1a_rows]))
        layer_ckpts_ms = {
            f"llm_layers_0_{idx}_ms": float(np.mean([r[f"llm_layers_0_{idx}_ms"] for r in p1a_rows]))
            for idx in P1A_LAYER_CHECKPOINTS
            if all(f"llm_layers_0_{idx}_ms" in r for r in p1a_rows)
        }
        wave_out["p1a"] = {
            "n_images": len(p1a_rows),
            "n_unique_images": len({x["inference"]["image_path"] for x in p1a_items[: len(p1a_rows)]}),
            "category_counts": dict(Counter(x["inference"]["category"] for x in p1a_items[: len(p1a_rows)])),
            "attn_implementation": "sdpa",
            "qwen_vit_serial_window_loop": bool(engine.is_qwen),
            "elapsed_s": p1a_elapsed,
            "mean_e2e_ms": mean_e2e,
            "mean_img_io_ms": mean_img_io,
            "mean_prep_ms": mean_prep,
            "mean_cpu_io_ms": mean_cpu,
            "mean_vit_ms": mean_vit,
            "mean_llm_total_ms": mean_llm,
            "mean_gpu_total_ms": mean_gpu_tot,
            "mean_n_visual_tokens": mean_vtok,
            "vit_frac": mean_vit / max(mean_e2e, 1e-6),
            "llm_prefill_frac": mean_llm / max(mean_e2e, 1e-6),
            "cpu_io_frac": mean_cpu / max(mean_e2e, 1e-6),
            "vit_gpu_frac": mean_vit / max(mean_gpu_tot, 1e-6),
            "llm_prefill_gpu_frac": mean_llm / max(mean_gpu_tot, 1e-6),
            "llm_layer_checkpoints_ms": layer_ckpts_ms,
            "joules_per_image": float(p1a_nvml["total_joules"] / max(len(p1a_rows), 1)),
            "hardware_profile_b1_e2e": {
                "ms_per_image": mean_e2e,
                "joules_per_image": float(p1a_nvml["total_joules"] / max(len(p1a_rows), 1)),
                "includes_cpu_crop_and_io": True,
                "mean_power_watts": float(p1a_nvml["mean_power_watts"]),
                "peak_vram_mb": float(p1a_nvml["peak_vram_mb"]),
                "process_peak_vram_alloc_mb": float(p1a_nvml["process_peak_vram_alloc_mb"]),
                "process_peak_vram_reserved_mb": float(p1a_nvml["process_peak_vram_reserved_mb"]),
                "device_peak_vram_used_mb": float(p1a_nvml["device_peak_vram_used_mb"]),
                "u1_certification": str(p1a_nvml["u1_certification"]),
                "external_compute_app_count_max": int(p1a_nvml["external_compute_app_count_max"]),
                "external_graphics_app_count_max": int(p1a_nvml["external_graphics_app_count_max"]),
                "sm_clock_mhz_min": float(p1a_nvml["sm_clock_mhz_min"]),
                "sm_clock_mhz_max": float(p1a_nvml["sm_clock_mhz_max"]),
                "sw_power_cap_active_frac": float(p1a_nvml["sw_power_cap_active_frac"]),
                "thermal_slowdown_active_frac": float(p1a_nvml["thermal_slowdown_active_frac"]),
            },
        }

        # 2. P1b: Exact RoPE Full-Prefix Softmax SDPA Scan (raw 1-pass + contrastive rel_attn, top-2 dual hit)
        p1b_ckpt = ckpt_dir / f"{wave_name}_p1b_v2.ckpt.jsonl"
        p1b_cache = _load_jsonl_ckpt(p1b_ckpt)
        p1b_stats: dict[str, dict[str, list[float]]] = {}
        for side in SDPA_SCAN_SIDES:
            for item in vstar_items:
                key = f"s{side}_{item['inference']['id']}"
                if key not in p1b_cache:
                    yield_if_gpu_contended(check_util=False, require_nvml=True)
                    inf = item["inference"]
                    gt = item["gt_audit_only"]
                    assert_no_forbidden_metadata(inf)
                    res_hm = engine.extract_sdpa_qk_heatmaps(
                        inf["question"],
                        data_root / inf["image_path"],
                        layers_to_hook=SDPA_SCAN_LAYERS,
                        resize_max_side=side,
                        compute_relative=True,
                    )
                    w, h = res_hm["orig_wh"]
                    gt_xyxy = [(b[0], b[1], b[0] + b[2], b[1] + b[3]) for b in gt.get("bboxes_xywh", [])]
                    per_mode_layer: dict[str, dict[str, float]] = {}
                    for mode, maps in (("raw", res_hm["raw_maps"]), ("rel", res_hm["rel_maps"])):
                        for l_idx, hmap in maps.items():
                            boxes, snr = extract_topk_heatmap_boxes_xyxy(hmap, w, h, k=2, box_frac=0.25)
                            top1_box = boxes[0]
                            best_cont = max((compute_containment_xyxy(top1_box, g) for g in gt_xyxy), default=0.0)
                            best_cont_top2 = max(
                                (compute_containment_xyxy(b, g) for b in boxes for g in gt_xyxy), default=0.0
                            )
                            best_iou = max((compute_iou_xyxy(top1_box, g) for g in gt_xyxy), default=0.0)
                            dual = (
                                float(compute_dual_object_hit(boxes, gt_xyxy)["all_objects_hit"])
                                if len(gt_xyxy) >= 2
                                else -1.0
                            )
                            per_mode_layer[f"{mode}_l{l_idx}"] = {
                                "cont": best_cont,
                                "cont_top2": best_cont_top2,
                                "iou": best_iou,
                                "dual_hit": dual,
                                "snr": snr,
                            }
                    rec = {
                        "key": key,
                        "side": side,
                        "raw_ms": float(res_hm["raw_ms"]),
                        "rel_ms": float(res_hm["rel_ms"]),
                        "per_cfg": per_mode_layer,
                    }
                    _append_jsonl_ckpt(p1b_ckpt, rec)
                    p1b_cache[key] = rec

                rec = p1b_cache[key]
                for ml_key, m in rec["per_cfg"].items():
                    mode = ml_key.split("_")[0]
                    cfg = f"side{side}_{ml_key}"
                    bucket = p1b_stats.setdefault(
                        cfg, {"cont": [], "cont_top2": [], "iou": [], "dual": [], "snr": [], "ms": []}
                    )
                    bucket["cont"].append(float(m["cont"] >= 0.5))
                    bucket["cont_top2"].append(float(m["cont_top2"] >= 0.5))
                    bucket["iou"].append(float(m["iou"] >= 0.1))
                    if float(m["dual_hit"]) >= 0.0:
                        bucket["dual"].append(float(m["dual_hit"]))
                    bucket["snr"].append(float(m["snr"]))
                    bucket["ms"].append(float(rec["raw_ms"] if mode == "raw" else rec["rel_ms"]))

        # Measure TRUE early-exit E2E 4K latency (with Image.open + resize INSIDE t0!) for each (side, layer, mode)
        # Note: measure all 5 layers x 3 sides cleanly on N=30 unique 4K images (fast due to early exit!)
        p1b_4k_ms: dict[str, float] = {}
        for side in SDPA_SCAN_SIDES:
            for l_idx in SDPA_SCAN_LAYERS:
                raw_times: list[float] = []
                rel_times: list[float] = []
                for item in p1a_items:
                    yield_if_gpu_contended(check_util=False, require_nvml=True)
                    inf = item["inference"]
                    hm_t = engine.extract_sdpa_qk_heatmaps(
                        inf["question"],
                        data_root / inf["image_path"],
                        layers_to_hook=(l_idx,),
                        resize_max_side=side,
                        compute_relative=True,
                    )
                    raw_times.append(float(hm_t["raw_ms"]))
                    rel_times.append(float(hm_t["rel_ms"]))
                p1b_4k_ms[f"side{side}_raw_l{l_idx}"] = float(np.mean(raw_times))
                p1b_4k_ms[f"side{side}_rel_l{l_idx}"] = float(np.mean(rel_times))

        p1b_summary: dict[str, Any] = {}
        for cfg, b in p1b_stats.items():
            p1b_summary[cfg] = {
                "cont_ge_0_5_pct": 100.0 * float(np.mean(b["cont"])),
                "cont_top2_ge_0_5_pct": 100.0 * float(np.mean(b["cont_top2"])),
                "iou_ge_0_1_pct": 100.0 * float(np.mean(b["iou"])),
                "dual_hit_pct": 100.0 * float(np.mean(b["dual"])) if b["dual"] else 0.0,
                "mean_snr": float(np.mean(b["snr"])),
                "mean_vstar_ms": float(np.mean(b["ms"])),
                "mean_4k_ms": p1b_4k_ms[cfg],
            }

        # P0-2e fix: Pareto-constrained selection honoring latency (<350 ms) & dual_hit (>=60%) first
        feasible_all = [c for c, m in p1b_summary.items() if m["mean_4k_ms"] < 350.0 and m["dual_hit_pct"] >= 60.0]
        feasible_lat = [c for c, m in p1b_summary.items() if m["mean_4k_ms"] < 350.0]
        pool_cfgs = feasible_all or feasible_lat or list(p1b_summary.keys())
        best_cfg = max(pool_cfgs, key=lambda c: (p1b_summary[c]["cont_ge_0_5_pct"], p1b_summary[c]["dual_hit_pct"]))
        best_parts = best_cfg.split("_")  # e.g. side768_rel_l14
        best_side = int(best_parts[0].replace("side", ""))
        best_mode = best_parts[1]
        best_layer = int(best_parts[2].replace("l", ""))
        wave_out["p1b"] = {
            "configs": p1b_summary,
            "best_config": best_cfg,
            "best": p1b_summary.get(best_cfg, {}),
        }

        # 3. P1c: Whole-image 448->native bicubic upsample (0 crops, 0 new px) with DA/RP & n_vtok (fixes P1-3 & P1-NEW-2)
        p1c_ckpt = ckpt_dir / f"{wave_name}_p1c.ckpt.jsonl"
        p1c_cache = _load_jsonl_ckpt(p1c_ckpt)
        p1c_all, p1c_da, p1c_rp, p1c_vtok = [], [], [], []
        for item in vstar_items:
            key = item["inference"]["id"]
            if key not in p1c_cache or "n_vtok" not in p1c_cache[key]:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    lr = _resize_max_side(rgb, 448)
                    up = lr.resize(rgb.size, resample=Image.Resampling.BICUBIC)
                res = engine.score_forward(_format_standard_prompt(inf, is_yesno=False), [up], labels, is_yesno=False)
                rec = {"key": key, "correct": int(res["pred"] == gt_ans), "n_vtok": int(res["n_visual_tokens"])}
                _append_jsonl_ckpt(p1c_ckpt, rec)
                p1c_cache[key] = rec
            c = int(p1c_cache[key]["correct"])
            p1c_all.append(c)
            p1c_vtok.append(float(p1c_cache[key].get("n_vtok", 0)))
            if item["inference"]["category"] == "direct_attributes":
                p1c_da.append(c)
            else:
                p1c_rp.append(c)
        wave_out["p1c_whole_upsample_vstar"] = {
            "n": len(p1c_all),
            "accuracy_pct": 100.0 * float(np.mean(p1c_all)),
            "da_acc_pct": 100.0 * float(np.mean(p1c_da)) if p1c_da else 0.0,
            "rp_acc_pct": 100.0 * float(np.mean(p1c_rp)) if p1c_rp else 0.0,
            "mean_n_vtok": float(np.mean(p1c_vtok)) if p1c_vtok else 0.0,
        }

        # 4. P2: Fair 6-Arm Oracle Geometry (native_passive, uniform_768, detached, coord_text, track_a, track_b)
        p2_ckpt = ckpt_dir / f"{wave_name}_p2_v2.ckpt.jsonl"
        p2_cache = _load_jsonl_ckpt(p2_ckpt)
        p2_arms = (
            "native_passive",
            "uniform_768",
            "detached_oracle",
            "coord_text_oracle",
            "track_a_warp",
            "track_b_token_pool",
        )
        arm_buckets: dict[str, dict[str, list[float]]] = {
            arm: {"all": [], "da": [], "rp": [], "rp_axis": [], "rp_diag": [], "vtok": []} for arm in p2_arms
        }
        for item in vstar_items:
            key = f"vstar_{item['inference']['id']}"
            if key not in p2_cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                opt_lines = "\n".join(f"{lbl}. {txt}" for lbl, txt in _get_mcq_option_items(inf.get("options", {})))
                std_prompt = _format_standard_prompt(inf, is_yesno=False)
                bboxes = gt.get("bboxes_xywh", [])
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    lr = _resize_max_side(rgb, 448)
                    geom = classify_dual_bbox_geometry(bboxes, w, h)
                    # P0-3 fix: SINGLE uniform box expansion (pad_ratio=0.15, min_side=112) shared across ALL arms
                    crops: list[Image.Image] = []
                    boxes_xyxy_norm: list[tuple[float, float, float, float]] = []
                    boxes_xywh_px: list[list[float]] = []
                    boxes_xywh_norm: list[tuple[float, float, float, float]] = []
                    for b in bboxes or [[0.25 * w, 0.25 * h, 0.5 * w, 0.5 * h]]:
                        x1, y1, x2, y2 = _expand_xywh_to_xyxy(b, w, h, pad_ratio=0.15, min_side=112)
                        crops.append(rgb.crop((x1, y1, x2, y2)))
                        boxes_xyxy_norm.append((x1 / w, y1 / h, x2 / w, y2 / h))
                        boxes_xywh_px.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
                        boxes_xywh_norm.append((x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h))

                    r_nat = engine.score_forward(std_prompt, [rgb], labels, is_yesno=False)
                    unif_768, _, _ = separable_monotone_cdf_warp(rgb, [], out_max_side=768, density_boost=0.0)
                    r_u768 = engine.score_forward(std_prompt, [unif_768], labels, is_yesno=False)
                    r_det = engine.score_forward(
                        _format_standard_prompt(inf, is_yesno=False, image_mode="full_plus_crops"),
                        [lr, *crops],
                        labels,
                        is_yesno=False,
                    )
                    r_txt = engine.score_forward(
                        format_coordinate_grounded_prompt(inf["question"], opt_lines, boxes_xyxy_norm),
                        [lr, *crops],
                        labels,
                        is_yesno=False,
                    )
                    # pad_ratio=0.0 since boxes_xywh_px ALREADY carries the uniform single pad
                    warped_img, _, _ = separable_monotone_cdf_warp(
                        rgb, boxes_xywh_px, out_max_side=768, density_boost=8.0, pad_ratio=0.0
                    )
                    r_a = engine.score_forward(std_prompt, [warped_img], labels, is_yesno=False)
                    # Fixed pool_stride=4 & pad_ratio=0.0 across BOTH V* and HR4K (no per-dataset HP switch!)
                    r_b = engine.score_track_b_token_pooled(
                        std_prompt,
                        rgb,
                        boxes_xywh_norm,
                        labels,
                        is_yesno=False,
                        pool_stride=4,
                        pad_ratio=0.0,
                        min_fg_side=2,
                    )
                rec = {
                    "key": key,
                    "category": inf["category"],
                    "geom": geom,
                    "native_passive": int(r_nat["pred"] == gt_ans),
                    "uniform_768": int(r_u768["pred"] == gt_ans),
                    "detached_oracle": int(r_det["pred"] == gt_ans),
                    "coord_text_oracle": int(r_txt["pred"] == gt_ans),
                    "track_a_warp": int(r_a["pred"] == gt_ans),
                    "track_b_token_pool": int(r_b["pred"] == gt_ans),
                    "vtok": {
                        "native_passive": int(r_nat["n_visual_tokens"]),
                        "uniform_768": int(r_u768["n_visual_tokens"]),
                        "detached_oracle": int(r_det["n_visual_tokens"]),
                        "coord_text_oracle": int(r_txt["n_visual_tokens"]),
                        "track_a_warp": int(r_a["n_visual_tokens"]),
                        "track_b_token_pool": int(r_b["n_visual_tokens"]),
                    },
                }
                _append_jsonl_ckpt(p2_ckpt, rec)
                p2_cache[key] = rec

            rec = p2_cache[key]
            for arm in p2_arms:
                c = float(rec[arm])
                arm_buckets[arm]["all"].append(c)
                arm_buckets[arm]["vtok"].append(float(rec["vtok"][arm]))
                if rec["category"] == "direct_attributes":
                    arm_buckets[arm]["da"].append(c)
                else:
                    arm_buckets[arm]["rp"].append(c)
                    if rec["geom"] == "axis_aligned":
                        arm_buckets[arm]["rp_axis"].append(c)
                    elif rec["geom"] == "diagonal":
                        arm_buckets[arm]["rp_diag"].append(c)

        # HR-Bench 4K balanced OCR subset guided by fixed P1b best (side, mode, layer)
        hr_ocr_items = [x for x in hr4k_items if is_ocr_question_only(x["inference"]["question"])]
        hr_ocr_res: dict[str, list[float]] = {
            "native": [],
            "uniform_768": [],
            "track_a_warp": [],
            "track_b_token_pool": [],
        }
        hr_ocr_vtok: dict[str, list[float]] = {k: [] for k in hr_ocr_res}
        for item in hr_ocr_items:
            key = f"hrocr_{item['inference']['id']}"
            if key not in p2_cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                prompt = _format_standard_prompt(inf, is_yesno=False)
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    hm = engine.extract_sdpa_qk_heatmaps(
                        inf["question"],
                        rgb,
                        layers_to_hook=(best_layer,),
                        resize_max_side=best_side,
                        compute_relative=(best_mode == "rel"),
                    )
                    hmaps = hm["rel_maps"] if best_mode == "rel" else hm["raw_maps"]
                    if best_layer not in hmaps:
                        raise RuntimeError(f"Missing SDPA heatmap for layer {best_layer} on HR4K item {inf['id']}.")
                    top_boxes, _ = extract_topk_heatmap_boxes_xyxy(hmaps[best_layer], w, h, k=2, box_frac=0.25)
                    box_xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in top_boxes]
                    box_xywh_norm = [(b[0] / w, b[1] / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for b in top_boxes]
                    r_nat = engine.score_forward(prompt, [rgb], labels, is_yesno=False)
                    u768, _, _ = separable_monotone_cdf_warp(rgb, [], out_max_side=768, density_boost=0.0)
                    r_u768 = engine.score_forward(prompt, [u768], labels, is_yesno=False)
                    warped, _, _ = separable_monotone_cdf_warp(
                        rgb, box_xywh, out_max_side=768, density_boost=8.0, pad_ratio=0.0
                    )
                    r_a = engine.score_forward(prompt, [warped], labels, is_yesno=False)
                    r_b = engine.score_track_b_token_pooled(
                        prompt, rgb, box_xywh_norm, labels, is_yesno=False, pool_stride=4, pad_ratio=0.0, min_fg_side=2
                    )
                rec = {
                    "key": key,
                    "native": int(r_nat["pred"] == gt_ans),
                    "uniform_768": int(r_u768["pred"] == gt_ans),
                    "track_a_warp": int(r_a["pred"] == gt_ans),
                    "track_b_token_pool": int(r_b["pred"] == gt_ans),
                    "vtok": {
                        "native": int(r_nat["n_visual_tokens"]),
                        "uniform_768": int(r_u768["n_visual_tokens"]),
                        "track_a_warp": int(r_a["n_visual_tokens"]),
                        "track_b_token_pool": int(r_b["n_visual_tokens"]),
                    },
                }
                _append_jsonl_ckpt(p2_ckpt, rec)
                p2_cache[key] = rec
            for arm in hr_ocr_res:
                hr_ocr_res[arm].append(float(p2_cache[key][arm]))
                hr_ocr_vtok[arm].append(float(p2_cache[key]["vtok"][arm]))

        wave_out["p2"] = {
            "pool_stride_uniform": 4,
            "p1b_locator_used_for_hr4k": best_cfg,
            "n_rp_axis": len(arm_buckets["native_passive"]["rp_axis"]),
            "n_rp_diag": len(arm_buckets["native_passive"]["rp_diag"]),
            "vstar": {
                arm: {
                    "all": 100.0 * float(np.mean(sub["all"])) if sub["all"] else 0.0,
                    "da": 100.0 * float(np.mean(sub["da"])) if sub["da"] else 0.0,
                    "rp": 100.0 * float(np.mean(sub["rp"])) if sub["rp"] else 0.0,
                    "rp_axis": 100.0 * float(np.mean(sub["rp_axis"])) if sub["rp_axis"] else 0.0,
                    "rp_diag": 100.0 * float(np.mean(sub["rp_diag"])) if sub["rp_diag"] else 0.0,
                    "mean_n_vtok": float(np.mean(sub["vtok"])) if sub["vtok"] else 0.0,
                }
                for arm, sub in arm_buckets.items()
            },
            "hr4k_ocr_subset": {
                "n": len(hr_ocr_items),
                **{arm: (100.0 * float(np.mean(v)) if v else 0.0) for arm, v in hr_ocr_res.items()},
                "mean_n_vtok": {arm: (float(np.mean(v)) if v else 0.0) for arm, v in hr_ocr_vtok.items()},
            },
        }

        # 5. P3a (Same-Threshold PMI + raw_tau05 Control + Balanced HR4K) & P3b (Present+Absent 5-Arm Framing)
        p3_ckpt = ckpt_dir / f"{wave_name}_p3_v2.ckpt.jsonl"
        p3_cache = _load_jsonl_ckpt(p3_ckpt)

        null_pmi_scores: list[float] = []
        null_raw_margins: list[float] = []
        for idx, img_path in enumerate(null_imgs):
            key = f"dcal0_{idx}"
            if key not in p3_cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                obj = EXTERNAL_NULL_OBJECTS[idx % len(EXTERNAL_NULL_OBJECTS)]
                payload = {"question": f"Is there a {obj} visible in this image? Answer Yes or No."}
                prompt = _format_standard_prompt(payload, is_yesno=True)
                with Image.open(img_path) as im:
                    r_vis = engine.score_forward(prompt, [im.convert("RGB")], YESNO_LABELS, is_yesno=True)
                r_bld = engine.score_forward(prompt, None, YESNO_LABELS, is_yesno=True)
                raw_margin = float(r_vis["logprobs"]["Yes"]) - float(r_vis["logprobs"]["No"])
                blind_margin = float(r_bld["logprobs"]["Yes"]) - float(r_bld["logprobs"]["No"])
                pmi_val = compute_visual_pmi_yesno(r_vis["logprobs"], r_bld["logprobs"])
                rec = {
                    "key": key,
                    "raw_margin": raw_margin,
                    "blind_margin": blind_margin,
                    "pmi": pmi_val,
                }
                _append_jsonl_ckpt(p3_ckpt, rec)
                p3_cache[key] = rec
            null_pmi_scores.append(float(p3_cache[key]["pmi"]))
            null_raw_margins.append(float(p3_cache[key]["raw_margin"]))

        tau_05_pmi = calibrate_null_quantile(null_pmi_scores, alpha=0.05)
        tau_10_pmi = calibrate_null_quantile(null_pmi_scores, alpha=0.10)
        tau_05_raw = calibrate_null_quantile(null_raw_margins, alpha=0.05)
        tau_10_raw = calibrate_null_quantile(null_raw_margins, alpha=0.10)

        def _eval_yesno_pmi(bm_name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            raw0_p, raw0_a, raw05_p, raw05_a = [], [], [], []
            pmi0_p, pmi0_a, pmi05_p, pmi05_a = [], [], [], []
            pmi_scores, raw_scores, y_true = [], [], []
            for item in items:
                key = f"{bm_name}_{item['inference']['id']}"
                if key not in p3_cache:
                    yield_if_gpu_contended(check_util=False, require_nvml=True)
                    inf = item["inference"]
                    gt = item["gt_audit_only"]
                    assert_no_forbidden_metadata(inf)
                    gt_ans = _normalize_gt(gt["answer"], is_yesno=True)
                    prompt = _format_standard_prompt(inf, is_yesno=True)
                    with Image.open(data_root / inf["image_path"]) as im:
                        r_vis = engine.score_forward(prompt, [im.convert("RGB")], YESNO_LABELS, is_yesno=True)
                    r_bld = engine.score_forward(prompt, None, YESNO_LABELS, is_yesno=True)
                    raw_m = float(r_vis["logprobs"]["Yes"]) - float(r_vis["logprobs"]["No"])
                    bld_m = float(r_bld["logprobs"]["Yes"]) - float(r_bld["logprobs"]["No"])
                    pmi_val = compute_visual_pmi_yesno(r_vis["logprobs"], r_bld["logprobs"])
                    rec = {
                        "key": key,
                        "gt": gt_ans,
                        "raw_pred": r_vis["pred"],
                        "raw_margin": raw_m,
                        "blind_margin": bld_m,
                        "pmi": pmi_val,
                    }
                    _append_jsonl_ckpt(p3_ckpt, rec)
                    p3_cache[key] = rec
                rec = p3_cache[key]
                is_pos = rec["gt"] == "Yes"
                rm = float(rec["raw_margin"])
                pm = float(rec["pmi"])
                raw_scores.append(rm)
                pmi_scores.append(pm)
                y_true.append(int(is_pos))
                if is_pos:
                    raw0_p.append(int(rm > 0.0))
                    raw05_p.append(int(rm > tau_05_raw))
                    pmi0_p.append(int(pm > 0.0))
                    pmi05_p.append(int(pm > tau_05_pmi))
                else:
                    raw0_a.append(int(rm > 0.0))
                    raw05_a.append(int(rm > tau_05_raw))
                    pmi0_a.append(int(pm > 0.0))
                    pmi05_a.append(int(pm > tau_05_pmi))
            y_arr = np.array(y_true, dtype=np.int64)
            return {
                "n": len(y_true),
                "raw_zero_present_acc_pct": 100.0 * float(np.mean(raw0_p)) if raw0_p else 0.0,
                "raw_zero_absent_fp_pct": 100.0 * float(np.mean(raw0_a)) if raw0_a else 0.0,
                "raw_tau05_present_acc_pct": 100.0 * float(np.mean(raw05_p)) if raw05_p else 0.0,
                "raw_tau05_absent_fp_pct": 100.0 * float(np.mean(raw05_a)) if raw05_a else 0.0,
                "pmi_zero_present_acc_pct": 100.0 * float(np.mean(pmi0_p)) if pmi0_p else 0.0,
                "pmi_zero_absent_fp_pct": 100.0 * float(np.mean(pmi0_a)) if pmi0_a else 0.0,
                "pmi_tau05_present_acc_pct": 100.0 * float(np.mean(pmi05_p)) if pmi05_p else 0.0,
                "pmi_tau05_absent_fp_pct": 100.0 * float(np.mean(pmi05_a)) if pmi05_a else 0.0,
                "auroc_raw": compute_auroc(np.array(raw_scores), y_arr),
                "auroc_pmi": compute_auroc(np.array(pmi_scores), y_arr),
                "tpr_at_5pct_fpr_raw": compute_tpr_at_fpr(raw_scores, y_arr, max_fpr=0.05),
                "tpr_at_5pct_fpr_pmi": compute_tpr_at_fpr(pmi_scores, y_arr, max_fpr=0.05),
            }

        p3_pope = _eval_yesno_pmi("pope", pope_items)
        p3_abs = _eval_yesno_pmi("abs", abs_items)

        # Balanced 4-cycle HR4K MCQ Visual PMI + per-option prediction counts (fixes P0-7)
        hr_raw_corr, hr_pmi_corr = [], []
        hr_raw_preds: Counter[str] = Counter()
        hr_pmi_preds: Counter[str] = Counter()
        for item in hr4k_items:
            key = f"hrpmi_{item['inference']['id']}"
            if key not in p3_cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                prompt = _format_standard_prompt(inf, is_yesno=False)
                with Image.open(data_root / inf["image_path"]) as im:
                    r_vis = engine.score_forward(prompt, [im.convert("RGB")], labels, is_yesno=False)
                r_bld = engine.score_forward(prompt, None, labels, is_yesno=False)
                pmi_pred, _ = compute_visual_pmi_mcq(r_vis["logprobs"], r_bld["logprobs"])
                rec = {
                    "key": key,
                    "gt": gt_ans,
                    "raw_pred": r_vis["pred"],
                    "pmi_pred": pmi_pred,
                    "raw_corr": int(r_vis["pred"] == gt_ans),
                    "pmi_corr": int(pmi_pred == gt_ans),
                }
                _append_jsonl_ckpt(p3_ckpt, rec)
                p3_cache[key] = rec
            rec = p3_cache[key]
            hr_raw_corr.append(int(rec["raw_corr"]))
            hr_pmi_corr.append(int(rec["pmi_corr"]))
            hr_raw_preds[str(rec["raw_pred"])] += 1
            hr_pmi_preds[str(rec["pmi_pred"])] += 1

        # 5b. P3b: 5-Arm Framing & Crop-Selection Control on ALL vstar_absent_stress (100 present + 100 absent)
        p3b_conds = ("lr_only", "rand_crop_neutral", "sdpa_presuppositional", "sdpa_neutral", "sdpa_selection_aware")
        p3b_pres: dict[str, list[int]] = {k: [] for k in p3b_conds}
        p3b_abs: dict[str, list[int]] = {k: [] for k in p3b_conds}
        for p3b_idx, item in enumerate(abs_items):
            key = f"p3b_{item['inference']['id']}"
            if key not in p3_cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                gt_ans = _normalize_gt(gt["answer"], is_yesno=True)
                q = inf["question"]
                obj_phrase = q.split("Is there a ")[-1].split(" visible")[0].strip() if "Is there a " in q else "object"
                item_rng = random.Random(20261209 + p3b_idx)
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    lr = _resize_max_side(rgb, 448)
                    hm = engine.extract_sdpa_qk_heatmaps(
                        q,
                        rgb,
                        layers_to_hook=(best_layer,),
                        resize_max_side=best_side,
                        compute_relative=(best_mode == "rel"),
                    )
                    hmaps = hm["rel_maps"] if best_mode == "rel" else hm["raw_maps"]
                    if best_layer not in hmaps:
                        raise RuntimeError(f"Missing SDPA heatmap for layer {best_layer} on P3b item {inf['id']}.")
                    sdpa_boxes, _ = extract_topk_heatmap_boxes_xyxy(hmaps[best_layer], w, h, k=1, box_frac=0.25)
                    box = sdpa_boxes[0]
                    bx1, by1 = int(box[0]), int(box[1])
                    bx2, by2 = max(bx1 + 1, int(box[2])), max(by1 + 1, int(box[3]))
                    sdpa_crop = rgb.crop((bx1, by1, bx2, by2))
                    cw, ch = bx2 - bx1, by2 - by1
                    rx1 = item_rng.randint(0, max(0, w - cw))
                    ry1 = item_rng.randint(0, max(0, h - ch))
                    rand_crop = rgb.crop((rx1, ry1, rx1 + cw, ry1 + ch))

                preds_yes: dict[str, int] = {}
                r_lr = engine.score_forward(
                    format_three_way_absent_prompt(q, obj_phrase, "lr_only"), [lr], YESNO_LABELS, is_yesno=True
                )
                preds_yes["lr_only"] = int(r_lr["pred"] == "Yes")
                r_rc = engine.score_forward(
                    format_three_way_absent_prompt(q, obj_phrase, "neutral"),
                    [lr, rand_crop],
                    YESNO_LABELS,
                    is_yesno=True,
                )
                preds_yes["rand_crop_neutral"] = int(r_rc["pred"] == "Yes")
                for framing in ("presuppositional", "neutral", "selection_aware"):
                    p_txt = format_three_way_absent_prompt(q, obj_phrase, framing, num_candidates=16)  # type: ignore[arg-type]
                    r_f = engine.score_forward(p_txt, [lr, sdpa_crop], YESNO_LABELS, is_yesno=True)
                    preds_yes[f"sdpa_{framing}"] = int(r_f["pred"] == "Yes")
                rec = {"key": key, "gt": gt_ans, **preds_yes}
                _append_jsonl_ckpt(p3_ckpt, rec)
                p3_cache[key] = rec
            rec = p3_cache[key]
            target_bucket = p3b_pres if rec["gt"] == "Yes" else p3b_abs
            for cond in p3b_conds:
                target_bucket[cond].append(int(rec[cond]))

        wave_out["p3"] = {
            "d_cal_null_n": len(null_pmi_scores),
            "tau_alpha_0_05_pmi": tau_05_pmi,
            "tau_alpha_0_10_pmi": tau_10_pmi,
            "tau_alpha_0_05_raw": tau_05_raw,
            "tau_alpha_0_10_raw": tau_10_raw,
            "pope": p3_pope,
            "vstar_absent_stress": p3_abs,
            "hrbench_4k_mcq_balanced": {
                "n": len(hr_raw_corr),
                "gt_option_counts": dict(Counter(x["gt_audit_only"]["answer"] for x in hr4k_items)),
                "raw_pred_counts": {k: int(hr_raw_preds.get(k, 0)) for k in MCQ_LETTERS},
                "pmi_pred_counts": {k: int(hr_pmi_preds.get(k, 0)) for k in MCQ_LETTERS},
                "raw_acc_pct": 100.0 * float(np.mean(hr_raw_corr)),
                "pmi_acc_pct": 100.0 * float(np.mean(hr_pmi_corr)),
                "delta_pp": 100.0 * (float(np.mean(hr_pmi_corr)) - float(np.mean(hr_raw_corr))),
            },
            "p3b_five_arm_framing_control": {
                "n_present": len(p3b_pres["lr_only"]),
                "n_absent": len(p3b_abs["lr_only"]),
                "absent_fp_pct": {k: (100.0 * float(np.mean(v)) if v else 0.0) for k, v in p3b_abs.items()},
                "present_recall_pct": {k: (100.0 * float(np.mean(v)) if v else 0.0) for k, v in p3b_pres.items()},
            },
        }

        _atomic_write_json(ckpt_dir / f"wave_{wave_name}.json", wave_out)
        return wave_out
    finally:
        engine.close()
        if purge_hf_cache:
            _purge_hf_model_cache(model_id)


def _compute_qwen_zwz_weight_diffs(
    qwen_state: Mapping[str, Any],
    zwz_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact CPU L2 parameter diff norms (vit_blocks vs merger vs llm vs lm_head)."""
    import torch

    buckets: dict[str, dict[str, float]] = {
        k: {"delta_sq": 0.0, "base_sq": 0.0, "n_tensors": 0.0, "n_changed": 0.0}
        for k in ("vit_blocks", "merger", "llm", "lm_head", "other")
    }
    for name, q_t in qwen_state.items():
        if name not in zwz_state:
            continue
        z_t = zwz_state[name]
        if q_t.shape != z_t.shape or not q_t.is_floating_point():
            continue
        if "visual.merger" in name:
            b = "merger"
        elif "visual." in name:
            b = "vit_blocks"
        elif "lm_head" in name:
            b = "lm_head"
        elif "language_model" in name:
            b = "llm"
        else:
            b = "other"
        diff = z_t.float() - q_t.float()
        d_sq = float(torch.sum(diff * diff).item())
        b_sq = float(torch.sum(q_t.float() * q_t.float()).item())
        buckets[b]["delta_sq"] += d_sq
        buckets[b]["base_sq"] += b_sq
        buckets[b]["n_tensors"] += 1.0
        if d_sq > 0.0:
            buckets[b]["n_changed"] += 1.0

    summary: dict[str, Any] = {}
    for b, stats in buckets.items():
        d_norm = math.sqrt(stats["delta_sq"])
        b_norm = math.sqrt(stats["base_sq"])
        summary[b] = {
            "l2_delta": d_norm,
            "l2_base": b_norm,
            "rel_delta_pct": 100.0 * d_norm / max(b_norm, 1e-12),
            "n_tensors": int(stats["n_tensors"]),
            "n_changed": int(stats["n_changed"]),
        }
    return summary


def _run_zwz_swap_wave(
    *,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    """Wave P1d: 2x2 {Qwen, ZwZ}_ViT+merger x {Qwen, ZwZ}_LLM swap + ||ΔW|| + blind_vstar + DA/RP."""
    yield_if_gpu_contended(check_util=False, require_nvml=True)

    vstar_items = manifest["benchmarks"]["vstar_bench"][: (10 if smoke else None)]
    hr4k_items = build_balanced_hr4k_items(manifest["benchmarks"]["hrbench_4k"])[: (10 if smoke else None)]
    cf_items = vstar_items[: (10 if smoke else 100)]
    cat_by_vstar_id = {x["inference"]["id"]: x["inference"]["category"] for x in vstar_items}

    def _eval_cell(engine: DisentanglementVLMEngine, cell_name: str) -> dict[str, Any]:
        ckpt = ckpt_dir / f"p1d_{cell_name}.ckpt.jsonl"
        cache = _load_jsonl_ckpt(ckpt)
        nat_c, nat_da, nat_rp = [], [], []
        lr_c, lr_p1_c, lr_p1_vtok = [], [], []
        blind_vstar_c, blind_hr4k_c = [], []
        cf_clean, cf_tgt, cf_rnd = [], [], []

        for item in vstar_items:
            vid = item["inference"]["id"]
            key = f"v_{vid}"
            if key not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                prompt = _format_standard_prompt(inf, is_yesno=False)
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    r_nat = engine.score_forward(prompt, [rgb], labels, is_yesno=False)
                    r_lr = engine.score_forward(prompt, [_resize_max_side(rgb, 448)], labels, is_yesno=False)
                rec = {
                    "key": key,
                    "nat": int(r_nat["pred"] == gt_ans),
                    "lr": int(r_lr["pred"] == gt_ans),
                    "lr_vtok": int(r_lr["n_visual_tokens"]),
                }
                _append_jsonl_ckpt(ckpt, rec)
                cache[key] = rec
            nat_val = int(cache[key]["nat"])
            nat_c.append(nat_val)
            lr_c.append(int(cache[key]["lr"]))
            if cat_by_vstar_id.get(vid) == "direct_attributes":
                nat_da.append(nat_val)
            else:
                nat_rp.append(nat_val)

            # Supplement: unbiased blind_vstar (191 items, exact 25% balanced chance floor) & Phase 1 parity vstar_448
            bvs_key = f"bvstar_{vid}"
            if bvs_key not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                r_bv = engine.score_forward(_format_standard_prompt(inf, is_yesno=False), None, labels, is_yesno=False)
                rec_bv = {"key": bvs_key, "blind_vstar": int(r_bv["pred"] == gt_ans)}
                _append_jsonl_ckpt(ckpt, rec_bv)
                cache[bvs_key] = rec_bv
            blind_vstar_c.append(int(cache[bvs_key]["blind_vstar"]))

            # Reuse v2 v_{vid} lr when already computed under Phase-1-parity QWEN_MIN_PIXELS=3136 (avoids double pass)
            if "lr_vtok" in cache[key]:
                lr_p1_c.append(int(cache[key]["lr"]))
                lr_p1_vtok.append(float(cache[key]["lr_vtok"]))
            else:
                lr_p1_key = f"lr448p1_{vid}"
                if lr_p1_key not in cache:
                    yield_if_gpu_contended(check_util=False, require_nvml=True)
                    inf = item["inference"]
                    gt = item["gt_audit_only"]
                    assert_no_forbidden_metadata(inf)
                    labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                    gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                    with Image.open(data_root / inf["image_path"]) as im:
                        r_lr1 = engine.score_forward(
                            _format_standard_prompt(inf, is_yesno=False),
                            [_resize_max_side(im.convert("RGB"), 448)],
                            labels,
                            is_yesno=False,
                        )
                    rec_lr1 = {
                        "key": lr_p1_key,
                        "lr_p1": int(r_lr1["pred"] == gt_ans),
                        "n_vtok": int(r_lr1["n_visual_tokens"]),
                    }
                    _append_jsonl_ckpt(ckpt, rec_lr1)
                    cache[lr_p1_key] = rec_lr1
                lr_p1_c.append(int(cache[lr_p1_key]["lr_p1"]))
                lr_p1_vtok.append(float(cache[lr_p1_key]["n_vtok"]))

        for item in hr4k_items:
            key = f"b_bal_{item['inference']['id']}"
            if key not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                r_bld = engine.score_forward(_format_standard_prompt(inf, is_yesno=False), None, labels, is_yesno=False)
                rec = {"key": key, "blind": int(r_bld["pred"] == gt_ans)}
                _append_jsonl_ckpt(ckpt, rec)
                cache[key] = rec
            blind_hr4k_c.append(int(cache[key]["blind"]))

        for item_idx, item in enumerate(cf_items):
            key = f"cf_{item['inference']['id']}"
            if key not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
                prompt = _format_standard_prompt(inf, is_yesno=False)
                item_rng = random.Random(20261208 + item_idx)
                with Image.open(data_root / inf["image_path"]) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    h, w = arr.shape[:2]
                    tgt_arr = arr.copy()
                    rnd_arr = arr.copy()
                    for b in gt.get("bboxes_xywh", []):
                        x1, y1, x2, y2 = _expand_xywh_to_xyxy(b, w, h, pad_ratio=0.0, min_side=1)
                        tgt_arr[y1:y2, x1:x2] = 128
                        rx1 = item_rng.randint(0, max(0, w - (x2 - x1)))
                        ry1 = item_rng.randint(0, max(0, h - (y2 - y1)))
                        rnd_arr[ry1 : ry1 + (y2 - y1), rx1 : rx1 + (x2 - x1)] = 128
                    r_cln = engine.score_forward(prompt, [Image.fromarray(arr)], labels, is_yesno=False)
                    r_tgt = engine.score_forward(prompt, [Image.fromarray(tgt_arr)], labels, is_yesno=False)
                    r_rnd = engine.score_forward(prompt, [Image.fromarray(rnd_arr)], labels, is_yesno=False)
                rec = {
                    "key": key,
                    "clean": int(r_cln["pred"] == gt_ans),
                    "tgt": int(r_tgt["pred"] == gt_ans),
                    "rnd": int(r_rnd["pred"] == gt_ans),
                }
                _append_jsonl_ckpt(ckpt, rec)
                cache[key] = rec
            cf_clean.append(int(cache[key]["clean"]))
            cf_tgt.append(int(cache[key]["tgt"]))
            cf_rnd.append(int(cache[key]["rnd"]))

        drop_tgt = 100.0 * (float(np.mean(cf_clean)) - float(np.mean(cf_tgt)))
        drop_rnd = 100.0 * (float(np.mean(cf_clean)) - float(np.mean(cf_rnd)))
        return {
            "vstar_native_acc_pct": 100.0 * float(np.mean(nat_c)),
            "vstar_native_da_pct": 100.0 * float(np.mean(nat_da)) if nat_da else 0.0,
            "vstar_native_rp_pct": 100.0 * float(np.mean(nat_rp)) if nat_rp else 0.0,
            "vstar_448_p1parity_acc_pct": 100.0 * float(np.mean(lr_p1_c)),
            "vstar_448_p1parity_mean_vtok": float(np.mean(lr_p1_vtok)) if lr_p1_vtok else 0.0,
            "blind_vstar_acc_pct": 100.0 * float(np.mean(blind_vstar_c)),
            "blind_hr4k_balanced_acc_pct": 100.0 * float(np.mean(blind_hr4k_c)),
            "cf_gap_pp": drop_tgt - drop_rnd,
        }

    cells: dict[str, Any] = {}
    qwen_eng = DisentanglementVLMEngine(model_id=QWEN_ID)
    try:
        cells["qwen_vit__qwen_llm"] = _eval_cell(qwen_eng, "qwen_vit__qwen_llm")
        qwen_visual_cpu = {k: v.detach().cpu().clone() for k, v in qwen_eng.model.model.visual.state_dict().items()}
        qwen_full_cpu = {k: v.detach().cpu().clone() for k, v in qwen_eng.model.state_dict().items()}
    finally:
        qwen_eng.close()
        if purge_hf_cache:
            _purge_hf_model_cache(QWEN_ID)

    zwz_eng = DisentanglementVLMEngine(model_id=ZWZ_ID)
    try:
        zwz_full_cpu = {k: v.detach().cpu() for k, v in zwz_eng.model.state_dict().items()}
        weight_diff_norms = _compute_qwen_zwz_weight_diffs(qwen_full_cpu, zwz_full_cpu)
        del zwz_full_cpu

        cells["zwz_vit__zwz_llm"] = _eval_cell(zwz_eng, "zwz_vit__zwz_llm")
        zwz_visual_cpu = {k: v.detach().cpu().clone() for k, v in zwz_eng.model.model.visual.state_dict().items()}

        zwz_eng.model.model.visual.load_state_dict(qwen_visual_cpu, strict=True)
        cells["qwen_vit__zwz_llm"] = _eval_cell(zwz_eng, "qwen_vit__zwz_llm")

        zwz_eng.model.load_state_dict(qwen_full_cpu, strict=True)
        zwz_eng.model.model.visual.load_state_dict(zwz_visual_cpu, strict=True)
        cells["zwz_vit__qwen_llm"] = _eval_cell(zwz_eng, "zwz_vit__qwen_llm")
    finally:
        zwz_eng.close()
        del qwen_visual_cpu, qwen_full_cpu
        gc.collect()
        if purge_hf_cache:
            _purge_hf_model_cache(ZWZ_ID)

    out = {
        "wave": "zwz_swap",
        "protocol_version": "P2-00_v2",
        "smoke": smoke,
        "weight_diff_norms": weight_diff_norms,
        "cells": cells,
    }
    _atomic_write_json(ckpt_dir / "wave_zwz_swap.json", out)
    return out


def _merge_waves(ckpt_dir: Path, output_path: Path) -> dict[str, Any]:
    qwen = json.loads((ckpt_dir / "wave_qwen.json").read_text(encoding="utf-8"))
    zwz = json.loads((ckpt_dir / "wave_zwz_swap.json").read_text(encoding="utf-8"))
    llava = json.loads((ckpt_dir / "wave_llava.json").read_text(encoding="utf-8"))

    verdict_input = {
        "p1a": {
            "qwen_llm_prefill_frac": qwen["p1a"]["llm_prefill_frac"],
            "qwen_vit_frac": qwen["p1a"]["vit_frac"],
            "qwen_llm_prefill_gpu_frac": qwen["p1a"]["llm_prefill_gpu_frac"],
            "qwen_vit_gpu_frac": qwen["p1a"]["vit_gpu_frac"],
        },
        "p1b": {
            "qwen_cont_ge_0_5_pct": qwen["p1b"]["best"].get("cont_ge_0_5_pct", 0.0),
            "llava_cont_ge_0_5_pct": llava["p1b"]["best"].get("cont_ge_0_5_pct", 0.0),
            "qwen_dual_hit_pct": qwen["p1b"]["best"].get("dual_hit_pct", 0.0),
            "llava_dual_hit_pct": llava["p1b"]["best"].get("dual_hit_pct", 0.0),
            "qwen_mean_4k_ms": qwen["p1b"]["best"].get("mean_4k_ms", 9999.0),
            "llava_mean_4k_ms": llava["p1b"]["best"].get("mean_4k_ms", 9999.0),
        },
        "p2": {
            "native_qwen_rp_pct": qwen["p2"]["vstar"]["native_passive"]["rp"],
            "native_llava_rp_pct": llava["p2"]["vstar"]["native_passive"]["rp"],
            "track_a_qwen_rp_pct": qwen["p2"]["vstar"]["track_a_warp"]["rp"],
            "track_a_llava_rp_pct": llava["p2"]["vstar"]["track_a_warp"]["rp"],
            "track_a_qwen_da_pct": qwen["p2"]["vstar"]["track_a_warp"]["da"],
            "track_a_llava_da_pct": llava["p2"]["vstar"]["track_a_warp"]["da"],
            "track_a_ocr_drop_pp_max": max(
                qwen["p2"]["hr4k_ocr_subset"]["native"] - qwen["p2"]["hr4k_ocr_subset"]["track_a_warp"],
                llava["p2"]["hr4k_ocr_subset"]["native"] - llava["p2"]["hr4k_ocr_subset"]["track_a_warp"],
            ),
            "track_b_qwen_rp_pct": qwen["p2"]["vstar"]["track_b_token_pool"]["rp"],
            "track_b_llava_rp_pct": llava["p2"]["vstar"]["track_b_token_pool"]["rp"],
            "track_b_qwen_da_pct": qwen["p2"]["vstar"]["track_b_token_pool"]["da"],
            "track_b_llava_da_pct": llava["p2"]["vstar"]["track_b_token_pool"]["da"],
            "track_b_ocr_drop_pp_max": max(
                qwen["p2"]["hr4k_ocr_subset"]["native"] - qwen["p2"]["hr4k_ocr_subset"]["track_b_token_pool"],
                llava["p2"]["hr4k_ocr_subset"]["native"] - llava["p2"]["hr4k_ocr_subset"]["track_b_token_pool"],
            ),
        },
        "p3": {
            # P0-5 & P1-NEW-1 fix: matched-FPR comparison (pmi_tau05 vs raw_tau05) + diagnostic vs raw_zero
            "qwen_abs_stress_tau05_vs_raw_tau05_gain_pp": qwen["p3"]["vstar_absent_stress"]["pmi_tau05_present_acc_pct"]
            - qwen["p3"]["vstar_absent_stress"]["raw_tau05_present_acc_pct"],
            "llava_abs_stress_tau05_vs_raw_tau05_gain_pp": llava["p3"]["vstar_absent_stress"][
                "pmi_tau05_present_acc_pct"
            ]
            - llava["p3"]["vstar_absent_stress"]["raw_tau05_present_acc_pct"],
            "qwen_abs_stress_tau05_vs_raw_zero_gain_pp": qwen["p3"]["vstar_absent_stress"]["pmi_tau05_present_acc_pct"]
            - qwen["p3"]["vstar_absent_stress"]["raw_zero_present_acc_pct"],
            "llava_abs_stress_tau05_vs_raw_zero_gain_pp": llava["p3"]["vstar_absent_stress"][
                "pmi_tau05_present_acc_pct"
            ]
            - llava["p3"]["vstar_absent_stress"]["raw_zero_present_acc_pct"],
            "qwen_abs_stress_tau05_fp_pct": qwen["p3"]["vstar_absent_stress"]["pmi_tau05_absent_fp_pct"],
            "llava_abs_stress_tau05_fp_pct": llava["p3"]["vstar_absent_stress"]["pmi_tau05_absent_fp_pct"],
            "qwen_pope_tau05_fp_pct": qwen["p3"]["pope"]["pmi_tau05_absent_fp_pct"],
            "llava_pope_tau05_fp_pct": llava["p3"]["pope"]["pmi_tau05_absent_fp_pct"],
            "qwen_pope_tau05_pres_acc_pct": qwen["p3"]["pope"]["pmi_tau05_present_acc_pct"],
            "llava_pope_tau05_pres_acc_pct": llava["p3"]["pope"]["pmi_tau05_present_acc_pct"],
            "qwen_hr4k_delta_pp": qwen["p3"]["hrbench_4k_mcq_balanced"]["delta_pp"],
            "llava_hr4k_delta_pp": llava["p3"]["hrbench_4k_mcq_balanced"]["delta_pp"],
        },
    }
    verdicts = evaluate_p2_00_verdicts(verdict_input)

    # P1-1 fix: honest per-probe & top-level SupervisionTag provenance (Gate 2 / P01 compliance)
    probe_provs = {
        "p1a": ProvenanceRecord(name="p1a_component_timing", tags=frozenset({SupervisionTag.ZERO_SHOT})),
        "p1b": ProvenanceRecord(name="p1b_sdpa_localization", tags=frozenset({SupervisionTag.ZERO_SHOT})),
        "p1c": ProvenanceRecord(name="p1c_whole_upsample", tags=frozenset({SupervisionTag.ZERO_SHOT})),
        "p1d_zwz_swap": ProvenanceRecord(
            name="p1d_zwz_weight_swap",
            tags=frozenset({SupervisionTag.IMAGE_LABEL, SupervisionTag.GT_BBOX}),
        ),
        "p2_vstar_oracle": ProvenanceRecord(
            name="p2_vstar_oracle_geometry",
            tags=frozenset({SupervisionTag.ZERO_SHOT, SupervisionTag.GT_BBOX}),
        ),
        "p2_hr4k_ocr": ProvenanceRecord(
            name="p2_hr4k_ocr_sdpa_guided",
            tags=frozenset({SupervisionTag.ZERO_SHOT}),
        ),
        "p3a": ProvenanceRecord(name="p3a_visual_pmi", tags=frozenset({SupervisionTag.ZERO_SHOT})),
        "p3b": ProvenanceRecord(name="p3b_framing_control", tags=frozenset({SupervisionTag.ZERO_SHOT})),
    }
    top_prov = ProvenanceRecord(
        name="p2_00_v2_causal_disentanglement",
        upstream=tuple(probe_provs.values()),
    )

    final_report: dict[str, Any] = {
        "experiment": "P2-00_v2_causal_disentanglement_sprint",
        "charter_version": "v5.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tags": sorted(t.value for t in top_prov.effective_tags()),
        "probe_provenance": {k: sorted(t.value for t in r.effective_tags()) for k, r in probe_provs.items()},
        "fixed_T": {
            "T0_passive_qwen_vstar": qwen["p2"]["vstar"]["native_passive"]["all"],
            "T0_passive_llava_vstar": llava["p2"]["vstar"]["native_passive"]["all"],
        },
        "chance_floor": 35.9948,
        "hardware_profile_b1_e2e": qwen["p1a"]["hardware_profile_b1_e2e"],
        "backbones": {"qwen25vl_7b": qwen, "llava_ov_7b": llava},
        "p1d_zwz_weight_swap": zwz,
        "verdict_inputs": verdict_input,
        "verdicts": verdicts,
    }
    assert_complete_benchmark_report(final_report, require_quiescent_u1=True)
    _atomic_write_json(output_path, final_report)
    return final_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 3-Backbone Causal Disentanglement Evaluation")
    parser.add_argument("--manifest", default="results/manifests/vlm_phase1_frozen.json")
    parser.add_argument("--output", default="results/phase2/causal_disentanglement.json")
    parser.add_argument("--ckpt-dir", default="checkpoints/causal_disentanglement")
    parser.add_argument(
        "--wave",
        choices=("check_quiescence", "qwen", "zwz_swap", "llava", "merge", "all"),
        default="check_quiescence",
    )
    parser.add_argument("--smoke", action="store_true", help="Run 10-image smoke check per probe")
    parser.add_argument("--purge-hf-cache", action="store_true", help="Purge model HF cache after wave")
    args = parser.parse_args(argv)

    if args.wave == "check_quiescence":
        snap = check_gpu_quiescence(check_util=True)
        print(json.dumps(snap.to_dict(), indent=2))
        return 0 if snap.is_quiescent else EXIT_CODE_CONTENTION_YIELD

    data_root = resolve_data_root()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.wave != "merge":
            yield_if_gpu_contended(check_util=True, require_nvml=True)
        if args.wave in ("qwen", "all"):
            _run_backbone_wave(
                wave_name="qwen",
                model_id=QWEN_ID,
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache and (args.wave == "qwen"),
            )
        if args.wave in ("zwz_swap", "all"):
            _run_zwz_swap_wave(
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave in ("llava", "all"):
            _run_backbone_wave(
                wave_name="llava",
                model_id=LLAVA_ID,
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave in ("merge", "all"):
            report = _merge_waves(ckpt_dir, Path(args.output))
            print(json.dumps(report["verdicts"], indent=2))
    except GPUContentionError as exc:
        print(f"[YIELD-ON-ARRIVAL exit={exc.exit_code}] {exc}", file=sys.stderr)
        return exc.exit_code

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
