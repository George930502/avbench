#!/usr/bin/env python3
"""Phase 2 Causal Closure Evaluation (`E1`–`E5`) on `vlm_balanced_canonical.json`.

Executes:
  - `check_quiescence`: NVML quiescence verification.
  - `qwen_e1_e4`: Qwen2.5-VL-7B (`E1` stock vs batched-window SDPA + 8K scaling, `E2` M0/M1
    entity-decomposed localization, `E3` V* non-oracle + HR4K OCR 2x2 factorial, `E4` balanced
    Blind HR4K + P3b + ADE20K vs wildlife P3c + active-crop contrast).
  - `zwz_p1d_v3`: 6-cell `(vit_blocks, merger, llm)` weight swap between Qwen2.5-VL-7B and
    ZwZ-7B under unified `min=3136, max=16384*28*28` on V*191, balanced HR4K 200, and
    stratified DA50+RP50 `cf_gap_pp`.
  - `llava_e1_e4`: LLaVA-OV-7B (`E1`, `E2` M0/M1, `E3` V* non-oracle + HR4K OCR 2x2
    + `image_newline` all-row vs non-empty-row ablation, `E4` balanced manifest + P3b + P3c).
  - `merge`: Assembles and invariant-verifies `results/phase2/causal_closure.json`.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import json
import math
import random
import re
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from avbench.core.invariants import (
    SupervisionTag,
    U1Certification,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)
from avbench.core.metrics import (
    compute_auroc_and_tpr_at_fpr,
    compute_containment_xyxy,
    compute_dual_object_hit,
    compute_iou_xyxy,
    compute_mcnemar_summary,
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
    build_coordinate_anchored_pool_plan,
    build_isotropic_fovea_canvas,
    calibrate_null_quantile,
    classify_vstar_rp_distance_bin,
    compute_visual_pmi_yesno,
    extract_question_entity_phrases,
    extract_topk_heatmap_boxes_xyxy,
    format_three_way_absent_prompt,
    select_unique_stratified_items,
    separable_monotone_cdf_warp,
)
from benchmarks.phase2.eval_causal_disentanglement import (
    LLAVA_ID,
    QWEN_ID,
    ZWZ_ID,
    DisentanglementVLMEngine,
    _append_jsonl_ckpt,
    _atomic_write_json,
    _discover_external_null_images,
    _EarlyExitSignal,
    _format_standard_prompt,
    _get_mcq_option_items,
    _load_jsonl_ckpt,
    _normalize_gt,
    _purge_hf_model_cache,
    _resize_max_side,
    _rotate_half,
)

# Exact Phase 1 parity pixel bounds (fixes v2 1280*28*28*12 = 12,042,240 typo -> 12,845,056)
V3_QWEN_MIN_PIXELS = 4 * 28 * 28  # 3,136
V3_QWEN_NATIVE_MAX_PIXELS = 16384 * 28 * 28  # 12,845,056
DEEPEYES_ID = "ChenShawn/DeepEyes-7B"
GDINO_ID = "IDEA-Research/grounding-dino-base"
QWEN_FULLATTN_BLOCK_INDICES = frozenset({7, 15, 23, 31})
E2_DEEP_LAYERS = (16, 18, 20, 22, 24, 26)
E2_SIDES = (768, 1024)


def _safe_mean_pct(vals: Sequence[float | int | bool]) -> float:
    return round(100.0 * float(np.mean(vals)), 2) if vals else 0.0


def _smoke_stratified_slice(items: Sequence[Mapping[str, Any]], key_fn: Any, per_group: int) -> list[dict[str, Any]]:
    buckets: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in items:
        k = key_fn(item)
        if len(buckets[k]) < per_group:
            buckets[k].append(dict(item))
    out: list[dict[str, Any]] = []
    for k in sorted(buckets.keys(), key=str):
        out.extend(buckets[k])
    return out


def _xyxy_to_xywh(boxes_xyxy: Sequence[Sequence[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for b in boxes_xyxy:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        out.append([x1, y1, max(1e-4, x2 - x1), max(1e-4, y2 - y1)])
    return out


def _gt_xywh_to_xyxy_norm(bboxes_xywh: Sequence[Sequence[float]], img_w: int, img_h: int) -> list[list[float]]:
    out: list[list[float]] = []
    for box in bboxes_xywh:
        bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        else:
            x1, y1 = bx / float(max(img_w, 1)), by / float(max(img_h, 1))
            x2, y2 = (bx + bw) / float(max(img_w, 1)), (by + bh) / float(max(img_h, 1))
        out.append([max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)])
    return out


def _extract_queried_object_from_question(question: str) -> str:
    """Pure inference-only parser extracting queried object name from question text (zero GT access)."""
    q = str(question).strip()
    m = re.search(r"\bis\s+there\s+(?:an?|the)\s+(.+?)\s+(?:visible\s+)?in\s+(?:this|the)\s+image", q, flags=re.I)
    if m and m.group(1).strip():
        return m.group(1).strip()
    ents = extract_question_entity_phrases(q, max_entities=1)
    return ents[0] if ents else "object"


def _extract_boxes_norm(hmap: np.ndarray, *, k: int = 2, nms_radius_frac: float = 0.20) -> list[list[float]]:
    boxes_px, _ = extract_topk_heatmap_boxes_xyxy(hmap, 1000, 1000, k=k, nms_radius_frac=nms_radius_frac)
    return [[float(x) / 1000.0 for x in b[:4]] for b in boxes_px]


def _warp_track_a(img: Image.Image, bboxes_xywh: Sequence[Sequence[float]], out_max_side: int) -> Image.Image:
    warped, _, _ = separable_monotone_cdf_warp(img, bboxes_xywh, out_max_side=out_max_side)
    return warped


def _crop_pil_xyxy_norm(img: Image.Image, box_xyxy: Sequence[float], pad_frac: float = 0.08) -> Image.Image:
    w, h = img.size
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    bw, bh = max(1e-4, x2 - x1), max(1e-4, y2 - y1)
    px1 = max(0, int(math.floor((x1 - pad_frac * bw) * w)))
    py1 = max(0, int(math.floor((y1 - pad_frac * bh) * h)))
    px2 = min(w, int(math.ceil((x2 + pad_frac * bw) * w)))
    py2 = min(h, int(math.ceil((y2 + pad_frac * bh) * h)))
    if px2 <= px1 + 1 or py2 <= py1 + 1:
        return img.copy()
    return img.crop((px1, py1, px2, py2))


def _discover_ade20k_null_images(data_root: Path, limit: int = 100) -> list[Path]:
    """Discover cluttered-scene ADE20K validation images for E4 P3c cluttered-null calibration."""
    candidates = [
        data_root.parent / "data" / "ade20k" / "ADEChallengeData2016" / "images" / "validation",
        data_root / "ade20k" / "ADEChallengeData2016" / "images" / "validation",
        data_root.parent / "ade20k" / "ADEChallengeData2016" / "images" / "validation",
    ]
    for d in candidates:
        if d.is_dir():
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if len(imgs) >= limit:
                return imgs[:limit]
    raise RuntimeError(f"Could not locate >= {limit} ADE20K validation images under {candidates}")


@contextlib.contextmanager
def _batched_qwen_window_sdpa_context() -> Iterator[None]:
    """Context manager monkey-patching `Qwen2_5_VLVisionAttention.forward` to batch equal-length windows.

    Eliminates ~24,421 serial Python `torch.split` calls per 4K image in HF `transformers 5.26.0`
    `sdpa` mode with zero mathematical approximation. Always restores the original method in `finally:`.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLVisionAttention,
        apply_rotary_pos_emb_vision,
    )

    orig_forward = Qwen2_5_VLVisionAttention.forward

    def _batched_forward(
        self: Any,
        hidden_states: Any,
        cu_seqlens: Any,
        position_embeddings: tuple[Any, Any] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> Any:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        # Shape: [num_heads, seq_length, head_dim]
        q = query_states.transpose(0, 1)
        k = key_states.transpose(0, 1)
        v = value_states.transpose(0, 1)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        starts = cu_seqlens[:-1].tolist()

        if len(lengths) == 1:
            out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=False, scale=self.scaling
            )
            attn_output = out.squeeze(0).transpose(0, 1).reshape(seq_length, -1).contiguous()
            return self.proj(attn_output)

        # Zero-loop contiguous run-length merging: collapse adjacent equal-length windows
        # into single batched SDPA calls via zero-copy .view()
        num_heads, head_dim = self.num_heads, q.shape[-1]
        out_full = torch.empty((seq_length, num_heads, head_dim), dtype=q.dtype, device=q.device)
        idx = 0
        n_total = len(lengths)
        while idx < n_total:
            run_len = int(lengths[idx])
            run_start = int(starts[idx])
            run_cnt = 1
            while (idx + run_cnt) < n_total and int(lengths[idx + run_cnt]) == run_len:
                run_cnt += 1
            if run_len > 0:
                span = run_cnt * run_len
                seg_q = (
                    q[:, run_start : run_start + span, :].reshape(num_heads, run_cnt, run_len, head_dim).transpose(0, 1)
                )
                seg_k = (
                    k[:, run_start : run_start + span, :].reshape(num_heads, run_cnt, run_len, head_dim).transpose(0, 1)
                )
                seg_v = (
                    v[:, run_start : run_start + span, :].reshape(num_heads, run_cnt, run_len, head_dim).transpose(0, 1)
                )
                seg_o = F.scaled_dot_product_attention(seg_q, seg_k, seg_v, is_causal=False, scale=self.scaling)
                out_full[run_start : run_start + span] = seg_o.transpose(1, 2).reshape(span, num_heads, head_dim)
            idx += run_cnt

        attn_output = out_full.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)

    Qwen2_5_VLVisionAttention.forward = _batched_forward  # type: ignore[method-assign]
    try:
        yield
    finally:
        Qwen2_5_VLVisionAttention.forward = orig_forward  # type: ignore[method-assign]


class ClosureVLMEngine(DisentanglementVLMEngine):
    """P2-00 v3 hardened VLM engine with exact Phase-1 max_pixels, E1 4-stage CUDA timing,
    E2 entity-decomposed anti-sink attention, and E3 LLaVA image_newline ablation.
    """

    def __init__(self, model_id: str, device: str = "cuda:0") -> None:
        super().__init__(model_id=model_id, device=device)
        if self.is_qwen:
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "min_pixels"):
                    ip.min_pixels = V3_QWEN_MIN_PIXELS
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = V3_QWEN_NATIVE_MAX_PIXELS
                if hasattr(ip, "size") and isinstance(ip.size, dict):
                    ip.size["shortest_edge"] = V3_QWEN_MIN_PIXELS
                    ip.size["longest_edge"] = V3_QWEN_NATIVE_MAX_PIXELS

    def _get_lm_layers(self) -> Any:
        return self.model.model.language_model.layers

    def profile_qwen_4stage_e1(
        self,
        img_path: Path,
        prompt_text: str,
        *,
        upscale_to_wh: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Measure exact CUDA-event breakdown across vit_28_window, vit_4_fullattn, merger, llm_28."""
        torch = self.torch
        t_io0 = time.perf_counter()
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if upscale_to_wh is not None:
                rgb = rgb.resize(upscale_to_wh, Image.BICUBIC)
        inputs = self._prepare_inputs(prompt_text, [rgb])
        t_io1 = time.perf_counter()
        cpu_io_prep_ms = (t_io1 - t_io0) * 1000.0

        vis_win_events: list[tuple[Any, Any]] = []
        vis_full_events: list[tuple[Any, Any]] = []
        merger_events: list[tuple[Any, Any]] = []
        llm_events: list[tuple[Any, Any]] = []
        handles: list[Any] = []

        def _make_pair_hooks(store: list[tuple[Any, Any]]) -> tuple[Any, Any]:
            ev_box: list[Any] = []

            def _pre(_mod: Any, _inp: Any) -> None:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                ev_box.append(ev)

            def _post(_mod: Any, _inp: Any, _out: Any) -> None:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                if ev_box:
                    store.append((ev_box.pop(), ev))

            return _pre, _post

        visual = self.model.model.visual
        for b_idx, blk in enumerate(visual.blocks):
            target = vis_full_events if b_idx in QWEN_FULLATTN_BLOCK_INDICES else vis_win_events
            pre_h, post_h = _make_pair_hooks(target)
            handles.append(blk.register_forward_pre_hook(pre_h))
            handles.append(blk.register_forward_hook(post_h))

        pre_m, post_m = _make_pair_hooks(merger_events)
        handles.append(visual.merger.register_forward_pre_hook(pre_m))
        handles.append(visual.merger.register_forward_hook(post_m))

        lm_layers = self._get_lm_layers()
        for layer in lm_layers:
            pre_l, post_l = _make_pair_hooks(llm_events)
            handles.append(layer.register_forward_pre_hook(pre_l))
            handles.append(layer.register_forward_hook(post_l))

        torch.cuda.synchronize()
        t_fwd0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model(**inputs, use_cache=False, logits_to_keep=1)
                last_logits = out.logits[0, -1, :].float().detach().cpu()
            torch.cuda.synchronize()
            t_fwd1 = time.perf_counter()
        finally:
            for h in handles:
                h.remove()

        vit_win_ms = sum(float(s.elapsed_time(e)) for s, e in vis_win_events)
        vit_full_ms = sum(float(s.elapsed_time(e)) for s, e in vis_full_events)
        merger_ms = sum(float(s.elapsed_time(e)) for s, e in merger_events)
        llm_ms = sum(float(s.elapsed_time(e)) for s, e in llm_events)
        gpu_fwd_ms = (t_fwd1 - t_fwd0) * 1000.0
        total_e2e_ms = cpu_io_prep_ms + gpu_fwd_ms
        n_vtok = int((inputs["input_ids"][0] == self.image_token_id).sum().item())

        return {
            "cpu_io_prep_ms": cpu_io_prep_ms,
            "gpu_fwd_ms": gpu_fwd_ms,
            "total_e2e_ms": total_e2e_ms,
            "vit_28_window_ms": vit_win_ms,
            "vit_4_fullattn_ms": vit_full_ms,
            "vit_total_ms": vit_win_ms + vit_full_ms,
            "merger_ms": merger_ms,
            "llm_28_ms": llm_ms,
            "n_visual_tokens": n_vtok,
            "last_logits": last_logits,
        }

    def _extract_prompt_sdpa_maps_antisink(
        self,
        prompt_text: str,
        image: Image.Image,
        layers_to_hook: Sequence[int],
        *,
        sink_thresh: float = 0.30,
        cached_vis_feats: Any | None = None,
        cached_grid_hw: tuple[int, int] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], tuple[int, int], Any]:
        """Extract BOTH raw (all-head) and anti-sink-filtered attention maps in one early-exit pass.

        If `cached_vis_feats` is provided, reuses the ViT visual features (single shared-ViT pass!).
        """
        torch = self.torch
        inputs = self._prepare_inputs(prompt_text, [image])
        input_ids = inputs["input_ids"]
        vis_pos = torch.where(input_ids[0] == self.image_token_id)[0]
        if len(vis_pos) == 0:
            return {}, {}, (1, 1), cached_vis_feats

        n_vis = int(len(vis_pos))
        vis_start = int(vis_pos[0].item())
        vis_end = vis_start + n_vis
        is_llava_anyres = False
        llava_gh, llava_gw = 1, 1

        if self.is_qwen:
            merge = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
            gh = int(inputs["image_grid_thw"][0, 1].item()) // merge
            gw = int(inputs["image_grid_thw"][0, 2].item()) // merge
        elif self.is_llava:
            base_tokens = 729
            n_anyres = n_vis - base_tokens
            unpad_hw = self._resolve_llava_anyres_grid(inputs, n_anyres) if n_anyres > 0 else None
            if unpad_hw is not None:
                is_llava_anyres = True
                llava_gh, llava_gw = unpad_hw
                gh, gw = llava_gh, llava_gw
            else:
                gh = gw = int(math.isqrt(n_vis))
        else:
            gh = gw = int(math.isqrt(n_vis))

        max_layer = max(layers_to_hook)
        lm_layers = self._get_lm_layers()
        raw_maps: dict[int, np.ndarray] = {}
        antisink_maps: dict[int, np.ndarray] = {}
        handles: list[Any] = []

        def _make_hook(layer_idx: int) -> Any:
            def _hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None:
                    return
                pos_emb = kwargs.get("position_embeddings")
                attn = module.self_attn
                normed = module.input_layernorm(hidden)
                bsz, seq_len, _ = normed.shape
                head_dim = getattr(attn, "head_dim", attn.q_proj.out_features // attn.config.num_attention_heads)
                num_q_heads = attn.q_proj.out_features // head_dim
                num_kv_heads = attn.k_proj.out_features // head_dim
                n_rep = max(1, num_q_heads // num_kv_heads)

                q_last = attn.q_proj(normed[:, -1:, :]).view(bsz, 1, num_q_heads, head_dim).transpose(1, 2)
                k_all = attn.k_proj(normed).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

                if pos_emb is not None:
                    cos, sin = pos_emb
                    if cos.dim() == 2:
                        cos = cos.unsqueeze(0)
                        sin = sin.unsqueeze(0)
                    cos_q = cos[:, -1:, :].unsqueeze(1)
                    sin_q = sin[:, -1:, :].unsqueeze(1)
                    cos_k = cos.unsqueeze(1)
                    sin_k = sin.unsqueeze(1)
                    mrope_sec = getattr(self.model.config, "rope_scaling", None)
                    if isinstance(mrope_sec, dict) and "mrope_section" in mrope_sec and cos.dim() == 4:
                        sec = [int(x) for x in mrope_sec["mrope_section"]] * 2
                        cos_full = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1)
                        sin_full = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1)
                        cos_q = cos_full[:, -1:, :].unsqueeze(1)
                        sin_q = sin_full[:, -1:, :].unsqueeze(1)
                        cos_k = cos_full.unsqueeze(1)
                        sin_k = sin_full.unsqueeze(1)
                    q_last = (q_last * cos_q) + (_rotate_half(q_last) * sin_q)
                    k_all = (k_all * cos_k) + (_rotate_half(k_all) * sin_k)

                if n_rep > 1:
                    k_all = k_all.repeat_interleave(n_rep, dim=1)

                scores = torch.matmul(q_last.float(), k_all.float().transpose(-2, -1)) / math.sqrt(float(head_dim))
                probs = torch.softmax(scores, dim=-1)[0, :, 0, :]  # [num_q_heads, seq_len]

                # Anti-sink head filter: drop heads putting > sink_thresh mass on first 4 tokens
                sink_mass = probs[:, : min(4, seq_len)].sum(dim=-1)  # [num_q_heads]
                keep_mask = sink_mass <= sink_thresh
                if not bool(keep_mask.any().item()):
                    keep_mask = torch.ones_like(keep_mask, dtype=torch.bool)

                vis_probs_all = probs[:, vis_start:vis_end]  # [H, n_vis]
                vec_raw = vis_probs_all.mean(dim=0).detach().cpu().numpy()
                vec_as = vis_probs_all[keep_mask].mean(dim=0).detach().cpu().numpy()

                def _reshape_vec(vec: np.ndarray) -> np.ndarray:
                    if is_llava_anyres:
                        anyres_vec = vec[729 : 729 + llava_gh * (llava_gw + 1)]
                        return anyres_vec.reshape(llava_gh, llava_gw + 1)[:, :llava_gw].astype(np.float32)
                    if len(vec) >= gh * gw:
                        return vec[: gh * gw].reshape(gh, gw).astype(np.float32)
                    return vec.reshape(1, -1).astype(np.float32)

                raw_maps[layer_idx] = _reshape_vec(vec_raw)
                antisink_maps[layer_idx] = _reshape_vec(vec_as)
                if layer_idx == max_layer:
                    raise _EarlyExitSignal()

            return _hook

        for l_idx in layers_to_hook:
            if 0 <= l_idx < len(lm_layers):
                handles.append(lm_layers[l_idx].register_forward_pre_hook(_make_hook(l_idx), with_kwargs=True))

        try:
            with torch.inference_mode():
                if self.is_qwen and cached_vis_feats is not None:
                    # Reuse cached visual features (single shared-ViT pass!)
                    full_embeds = self.model.model.get_input_embeddings()(input_ids).clone()
                    full_embeds[0, vis_start:vis_end, :] = cached_vis_feats.to(full_embeds.dtype)
                    mm_types = inputs.get("mm_token_type_ids")
                    if mm_types is None:
                        mm_types = (input_ids == self.image_token_id).to(dtype=torch.int32)
                    pos_ids, _ = self.model.model.get_rope_index(
                        input_ids=input_ids,
                        mm_token_type_ids=mm_types,
                        image_grid_thw=inputs["image_grid_thw"],
                        attention_mask=inputs.get("attention_mask"),
                    )
                    self.model.model.language_model(
                        inputs_embeds=full_embeds,
                        position_ids=pos_ids,
                        attention_mask=inputs.get("attention_mask"),
                        use_cache=False,
                    )
                else:
                    if self.is_qwen:
                        vis_out = self.model.model.get_image_features(
                            inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]
                        )
                        cached_vis_feats = vis_out.pooler_output[0]
                        full_embeds = self.model.model.get_input_embeddings()(input_ids).clone()
                        full_embeds[0, vis_start:vis_end, :] = cached_vis_feats.to(full_embeds.dtype)
                        mm_types = inputs.get("mm_token_type_ids")
                        if mm_types is None:
                            mm_types = (input_ids == self.image_token_id).to(dtype=torch.int32)
                        pos_ids, _ = self.model.model.get_rope_index(
                            input_ids=input_ids,
                            mm_token_type_ids=mm_types,
                            image_grid_thw=inputs["image_grid_thw"],
                            attention_mask=inputs.get("attention_mask"),
                        )
                        self.model.model.language_model(
                            inputs_embeds=full_embeds,
                            position_ids=pos_ids,
                            attention_mask=inputs.get("attention_mask"),
                            use_cache=False,
                        )
                    else:
                        self.model(**inputs, use_cache=False, logits_to_keep=1)
        except _EarlyExitSignal:
            pass
        finally:
            for h in handles:
                h.remove()

        return raw_maps, antisink_maps, (gh, gw), cached_vis_feats

    def extract_e2_all_modes(
        self,
        img_path: Path,
        question: str,
        *,
        max_side: int = 768,
        layers: Sequence[int] = E2_DEEP_LAYERS,
    ) -> dict[str, Any]:
        """Single shared-ViT pass extracting M0 (monolithic) and M1 (entity-decomposed + anti-sink)."""
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            orig_wh = rgb.size
            resized = _resize_max_side(rgb, max_side)

        # 1. Generic baseline prompt (computes and caches ViT features once for Qwen)
        gen_raw, gen_as, grid_hw, cached_vis = self._extract_prompt_sdpa_maps_antisink(
            "Write a general description of the image.",
            resized,
            layers,
        )

        # 2. Monolithic question prompt (reuses cached ViT features)
        q_raw, q_as, _, _ = self._extract_prompt_sdpa_maps_antisink(
            f"{question}\n",
            resized,
            layers,
            cached_vis_feats=cached_vis,
            cached_grid_hw=grid_hw,
        )
        m0_rel_maps = {
            l_idx: (q_raw[l_idx] / (gen_raw[l_idx] + 1e-6)) for l_idx in layers if l_idx in q_raw and l_idx in gen_raw
        }

        # 3. Per-entity query decomposition + anti-sink head filtering (reuses cached ViT features)
        entities = extract_question_entity_phrases(question, max_entities=3)
        entity_rel_maps: list[dict[int, np.ndarray]] = []
        for ent in entities[:2]:
            e_prompt = f"Locate the {ent} in this image.\n"
            _, e_as, _, _ = self._extract_prompt_sdpa_maps_antisink(
                e_prompt,
                resized,
                layers,
                cached_vis_feats=cached_vis,
                cached_grid_hw=grid_hw,
            )
            rel_e = {
                l_idx: (e_as[l_idx] / (gen_as[l_idx] + 1e-6)) for l_idx in layers if l_idx in e_as and l_idx in gen_as
            }
            entity_rel_maps.append(rel_e)

        return {
            "orig_wh": orig_wh,
            "grid_hw": grid_hw,
            "entities": entities,
            "m0_rel_maps": m0_rel_maps,
            "entity_rel_maps": entity_rel_maps,
        }

    def score_llava_track_b_newline_ablation(
        self,
        prompt_text: str,
        image: Image.Image,
        bboxes_xywh_norm: Sequence[Sequence[float]],
        labels: Sequence[str],
        is_yesno: bool,
        *,
        newline_mode: str = "all_rows",
        pool_stride: int = 4,
    ) -> dict[str, Any]:
        """LLaVA-OV Track B `image_newline` ablation (`all_rows` vs `nonempty_rows`, fixes [AUDIT2-P0-7])."""
        if not self.is_llava or newline_mode == "nonempty_rows":
            return self.score_track_b_token_pooled(
                prompt_text,
                image,
                bboxes_xywh_norm,
                labels,
                is_yesno,
                pool_stride=pool_stride,
            )
        # `all_rows` mode: explicitly preserve the `image_newline` token for EVERY row `r in 0..gh-1`
        torch = self.torch
        t0 = time.perf_counter()
        inputs = self._prepare_inputs(prompt_text, [image])
        input_ids = inputs["input_ids"]
        vis_pos = torch.where(input_ids[0] == self.image_token_id)[0]
        if len(vis_pos) == 0:
            return self.score_forward(prompt_text, [image], labels, is_yesno)

        with torch.inference_mode():
            full_embeds = self.model.model.get_input_embeddings()(input_ids)
            vis_list = self.model.model.get_image_features(
                pixel_values=inputs["pixel_values"],
                image_sizes=inputs["image_sizes"],
            )
            vis_feats = vis_list[0] if isinstance(vis_list, (list, tuple)) else vis_list.pooler_output[0]
            vis_start = int(vis_pos[0].item())
            n_vis = int(len(vis_pos))
            vis_end = vis_start + n_vis
            base_tokens = 729
            n_anyres = n_vis - base_tokens
            unpad_hw = self._resolve_llava_anyres_grid(inputs, n_anyres) if n_anyres > 0 else None
            if unpad_hw is None:
                return self.score_track_b_token_pooled(
                    prompt_text, image, bboxes_xywh_norm, labels, is_yesno, pool_stride=pool_stride
                )

            gh, gw = unpad_hw
            plan = build_coordinate_anchored_pool_plan(gh, gw, bboxes_xywh_norm, pool_stride=pool_stride)
            anyres_feats = vis_feats[base_tokens : base_tokens + gh * (gw + 1)]

            tokens_by_row: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
            for tok in plan["tokens"]:
                tokens_by_row[int(tok["center_r"])].append(tok)

            compact_embeds_list: list[Any] = [vis_feats[i] for i in range(base_tokens)]
            compact_pos_list: list[int] = [vis_start + i for i in range(base_tokens)]

            for r in range(gh):
                row_toks = sorted(tokens_by_row.get(r, []), key=lambda t: int(t["center_c"]))
                for tok in row_toks:
                    idxs = [int(idx // gw) * (gw + 1) + int(idx % gw) for idx in tok["flat_indices"]]
                    if len(idxs) == 1:
                        compact_embeds_list.append(anyres_feats[idxs[0]])
                    else:
                        compact_embeds_list.append(anyres_feats[idxs].mean(dim=0))
                    orig_slot = base_tokens + int(tok["center_r"]) * (gw + 1) + int(tok["center_c"])
                    compact_pos_list.append(vis_start + orig_slot)
                # Always emit `image_newline` for EVERY row `r` (even if `row_toks` is empty!)
                nl_slot = base_tokens + r * (gw + 1) + gw
                compact_embeds_list.append(vis_feats[nl_slot])
                compact_pos_list.append(vis_start + nl_slot)

            compact_vis = torch.stack(compact_embeds_list, dim=0).unsqueeze(0).to(full_embeds.dtype)
            prefix_emb = full_embeds[:, :vis_start, :]
            suffix_emb = full_embeds[:, vis_end:, :]
            merged_embeds = torch.cat([prefix_emb, compact_vis, suffix_emb], dim=1)

            seq_len = int(input_ids.shape[1])
            pos_prefix = list(range(0, vis_start))
            pos_suffix = list(range(vis_end, seq_len))
            pos_ids = torch.tensor([pos_prefix + compact_pos_list + pos_suffix], dtype=torch.long, device=self.device)
            attn_mask = torch.ones((1, merged_embeds.shape[1]), dtype=torch.long, device=self.device)

            out = self.model.model.language_model(
                inputs_embeds=merged_embeds,
                position_ids=pos_ids,
                attention_mask=attn_mask,
                use_cache=False,
            )
            last_h = out.last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(last_h)[0, 0, :].float()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        pred, logprobs, probs = self._score_logits(logits, labels, is_yesno)
        return {
            "pred": pred,
            "logprobs": logprobs,
            "probs": probs,
            "conf": float(probs[pred]),
            "ms": dt_ms,
            "n_visual_tokens": int(compact_vis.shape[1]),
            "newline_mode": newline_mode,
        }


# ---------------------------------------------------------------------------
# GDINO Upper-Bound Box Cache (shared between Qwen & LLaVA in E3 HR4K OCR)
# ---------------------------------------------------------------------------
def _compute_or_load_gdino_hr4k_boxes(
    hr4k_items: Sequence[Mapping[str, Any]],
    data_root: Path,
    ckpt_dir: Path,
) -> dict[str, list[list[float]]]:
    """Run GroundingDINO once on HR4K v2 items using extracted question entities and cache boxes."""
    ckpt = ckpt_dir / "gdino_hr4k_boxes.ckpt.jsonl"
    cache = _load_jsonl_ckpt(ckpt)
    missing = [x for x in hr4k_items if str(x["inference"]["id"]) not in cache]
    if missing:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        processor = AutoProcessor.from_pretrained(GDINO_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to("cuda:0")
        model.eval()
        try:
            for item in missing:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                assert_no_forbidden_metadata(inf)
                iid = str(inf["id"])
                ents = extract_question_entity_phrases(str(inf["question"]), max_entities=3)
                text_prompt = " . ".join(ents) + "."
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    orig_w, orig_h = rgb.size
                    resized = _resize_max_side(rgb, 1024)
                inputs = processor(images=resized, text=text_prompt, return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    outputs = model(**inputs)
                res = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=0.15,
                    text_threshold=0.15,
                    target_sizes=[resized.size[::-1]],
                )[0]
                boxes_out: list[list[float]] = []
                scores = res.get("scores")
                boxes = res.get("boxes")
                if scores is not None and len(scores) > 0:
                    order = torch.argsort(scores, descending=True)[:2]
                    rw, rh = resized.size
                    for idx in order.tolist():
                        x1, y1, x2, y2 = [float(v) for v in boxes[idx].tolist()]
                        boxes_out.append(
                            [
                                max(0.0, x1 / float(rw)),
                                max(0.0, y1 / float(rh)),
                                min(1.0, x2 / float(rw)),
                                min(1.0, y2 / float(rh)),
                            ]
                        )
                rec = {"key": iid, "boxes_xyxy": boxes_out, "entities": ents}
                _append_jsonl_ckpt(ckpt, rec)
                cache[iid] = rec
        finally:
            del model, processor
            release_cuda_memory()

    return {str(k): list(v["boxes_xyxy"]) for k, v in cache.items()}


# ---------------------------------------------------------------------------
# Wave 1 / 2: Backbone E1-E4 (Qwen2.5-VL-7B & LLaVA-OV-7B)
# ---------------------------------------------------------------------------
def _run_backbone_e1_e4_wave(
    *,
    model_id: str,
    tag: str,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    yield_if_gpu_contended(check_util=False, require_nvml=True)

    if smoke:
        vstar_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_bench"], lambda x: x["gt_audit_only"]["rp_sub_type"], per_group=4
        )
        hr4k_items = _smoke_stratified_slice(
            manifest["benchmarks"]["hrbench_4k_v2"], lambda x: x["gt_audit_only"]["is_ocr_question_only"], per_group=6
        )
        pope_items = _smoke_stratified_slice(
            manifest["benchmarks"]["pope_v2"], lambda x: x["gt_audit_only"]["answer"], per_group=6
        )
        absent_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_absent_stress_v2"], lambda x: x["gt_audit_only"]["true_presence"], per_group=6
        )
    else:
        vstar_items = list(manifest["benchmarks"]["vstar_bench"])
        hr4k_items = list(manifest["benchmarks"]["hrbench_4k_v2"])
        pope_items = list(manifest["benchmarks"]["pope_v2"])
        absent_items = list(manifest["benchmarks"]["vstar_absent_stress_v2"])

    # Pre-compute shared GDINO upper-bound boxes for HR4K before loading 7B model (saves VRAM!)
    gdino_hr4k_boxes = _compute_or_load_gdino_hr4k_boxes(hr4k_items, data_root, ckpt_dir)

    engine = ClosureVLMEngine(model_id=model_id)
    try:
        # ------------------------------------------------------------------
        # E1: 4K-8K ViT Window-Loop Disentanglement & Amdahl Roofline
        # ------------------------------------------------------------------
        e1_items = select_unique_stratified_items(hr4k_items, n_total=5 if smoke else 30)
        e1_result: dict[str, Any] = {}
        if engine.is_qwen:
            # 1) Numerical equivalence canary (5 images)
            canary_diffs: list[float] = []
            for item in e1_items[:5]:
                inf = item["inference"]
                prompt = _format_standard_prompt(inf, is_yesno=False)
                p_img = data_root / inf["image_path"]
                r_stock = engine.profile_qwen_4stage_e1(p_img, prompt)
                with _batched_qwen_window_sdpa_context():
                    r_batch = engine.profile_qwen_4stage_e1(p_img, prompt)
                diff = float((r_stock["last_logits"] - r_batch["last_logits"]).abs().max().item())
                canary_diffs.append(diff)
            max_canary_diff = max(canary_diffs) if canary_diffs else 0.0
            if max_canary_diff > 1e-2:
                raise RuntimeError(
                    f"E1b batched-window SDPA canary FAILED: max_abs_logit_diff={max_canary_diff:.6f} > 1e-2"
                )

            def _profile_e1_mode(
                use_batched: bool, upscale_wh: tuple[int, int] | None, items_sub: Sequence[Mapping[str, Any]]
            ) -> dict[str, Any]:
                recs: list[dict[str, float]] = []
                # 1 warmup
                w_inf = items_sub[0]["inference"]
                with _batched_qwen_window_sdpa_context() if use_batched else contextlib.nullcontext():
                    _ = engine.profile_qwen_4stage_e1(
                        data_root / w_inf["image_path"],
                        _format_standard_prompt(w_inf, is_yesno=False),
                        upscale_to_wh=upscale_wh,
                    )
                mon = NVMLPowerMonitor(device_index=0, poll_hz=50.0)
                mon.start()
                t0_wall = time.perf_counter()
                with _batched_qwen_window_sdpa_context() if use_batched else contextlib.nullcontext():
                    for item in items_sub:
                        yield_if_gpu_contended(check_util=False, require_nvml=True)
                        inf = item["inference"]
                        assert_no_forbidden_metadata(inf)
                        r = engine.profile_qwen_4stage_e1(
                            data_root / inf["image_path"],
                            _format_standard_prompt(inf, is_yesno=False),
                            upscale_to_wh=upscale_wh,
                        )
                        recs.append({k: float(v) for k, v in r.items() if k != "last_logits"})
                wall_s = time.perf_counter() - t0_wall
                nvml_res = mon.stop()
                mean_e2e = float(np.mean([r["total_e2e_ms"] for r in recs]))
                mean_gpu = float(np.mean([r["gpu_fwd_ms"] for r in recs]))
                mean_win = float(np.mean([r["vit_28_window_ms"] for r in recs]))
                mean_full = float(np.mean([r["vit_4_fullattn_ms"] for r in recs]))
                mean_mrg = float(np.mean([r["merger_ms"] for r in recs]))
                mean_llm = float(np.mean([r["llm_28_ms"] for r in recs]))
                f_llm_e2e = mean_llm / max(mean_e2e, 1e-6)
                f_llm_gpu = mean_llm / max(mean_gpu, 1e-6)
                return {
                    "n_images": len(recs),
                    "mean_n_visual_tokens": round(float(np.mean([r["n_visual_tokens"] for r in recs])), 2),
                    "mean_e2e_ms": round(mean_e2e, 3),
                    "mean_cpu_io_prep_ms": round(float(np.mean([r["cpu_io_prep_ms"] for r in recs])), 3),
                    "mean_gpu_fwd_ms": round(mean_gpu, 3),
                    "mean_vit_28_window_ms": round(mean_win, 3),
                    "mean_vit_4_fullattn_ms": round(mean_full, 3),
                    "mean_vit_total_ms": round(mean_win + mean_full, 3),
                    "mean_merger_ms": round(mean_mrg, 3),
                    "mean_llm_28_ms": round(mean_llm, 3),
                    "vit_share_of_e2e_pct": round(100.0 * (mean_win + mean_full) / max(mean_e2e, 1e-6), 3),
                    "vit_4_fullattn_share_of_vit_pct": round(100.0 * mean_full / max(mean_win + mean_full, 1e-6), 3),
                    "llm_share_of_e2e_pct": round(100.0 * f_llm_e2e, 3),
                    "amdahl_post_vit_cap_e2e_x": round(1.0 / max(1.0 - f_llm_e2e, 1e-6), 4),
                    "amdahl_post_vit_cap_gpu_x": round(1.0 / max(1.0 - f_llm_gpu, 1e-6), 4),
                    "joules_per_image": round(float(nvml_res["total_joules"]) / float(len(recs)), 4),
                    "mean_power_watts": round(float(nvml_res["mean_power_watts"]), 3),
                    "peak_vram_mb": round(float(nvml_res["peak_vram_mb"]), 2),
                    "unexplained_vram_mb_max": round(float(nvml_res.get("unexplained_vram_mb_max", 0.0)), 2),
                    "external_compute_app_count_max": int(nvml_res.get("external_compute_app_count_max", 0)),
                    "external_graphics_app_count_max": int(nvml_res.get("external_graphics_app_count_max", 0)),
                    "u1_certification": str(
                        nvml_res.get("u1_certification", U1Certification.QUIESCENT_CERTIFIED.value)
                    ),
                    "wall_sec": round(wall_s, 3),
                }

            e1_result = {
                "canary_5img_max_abs_logit_diff": round(max_canary_diff, 8),
                "hr4k_stock_sdpa": _profile_e1_mode(False, None, e1_items),
                "hr4k_batched_window_sdpa": _profile_e1_mode(True, None, e1_items),
                "scale_8k_stock_sdpa": _profile_e1_mode(False, (7680, 4320), e1_items[: (2 if smoke else 5)]),
                "scale_8k_batched_window_sdpa": _profile_e1_mode(True, (7680, 4320), e1_items[: (2 if smoke else 5)]),
            }
        else:
            # LLaVA-OV P1a-v3 on the exact same 30 unique HR4K v2 images
            mon = NVMLPowerMonitor(device_index=0, poll_hz=50.0)
            mon.start()
            e2e_ms_list: list[float] = []
            vtok_list: list[int] = []
            for item in e1_items:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                assert_no_forbidden_metadata(inf)
                t0 = time.perf_counter()
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                r = engine.score_forward(_format_standard_prompt(inf, is_yesno=False), [rgb], list(MCQ_LETTERS), False)
                e2e_ms_list.append((time.perf_counter() - t0) * 1000.0)
                vtok_list.append(int(r["n_visual_tokens"]))
            nvml_res = mon.stop()
            e1_result = {
                "hr4k_native_passive": {
                    "n_images": len(e2e_ms_list),
                    "mean_n_visual_tokens": round(float(np.mean(vtok_list)), 2),
                    "mean_e2e_ms": round(float(np.mean(e2e_ms_list)), 3),
                    "joules_per_image": round(float(nvml_res["total_joules"]) / float(len(e2e_ms_list)), 4),
                    "mean_power_watts": round(float(nvml_res["mean_power_watts"]), 3),
                    "peak_vram_mb": round(float(nvml_res["peak_vram_mb"]), 2),
                    "unexplained_vram_mb_max": round(float(nvml_res.get("unexplained_vram_mb_max", 0.0)), 2),
                    "external_compute_app_count_max": int(nvml_res.get("external_compute_app_count_max", 0)),
                    "external_graphics_app_count_max": int(nvml_res.get("external_graphics_app_count_max", 0)),
                    "u1_certification": str(
                        nvml_res.get("u1_certification", U1Certification.QUIESCENT_CERTIFIED.value)
                    ),
                }
            }

        # ------------------------------------------------------------------
        # E2: Single-Query Attention Collapse Proof & Entity-Decomposed Fix
        # ------------------------------------------------------------------
        e2_ckpt = ckpt_dir / f"{tag}_e2.ckpt.jsonl"
        e2_cache = _load_jsonl_ckpt(e2_ckpt)
        e2_sides = (768,) if smoke else E2_SIDES

        for side in e2_sides:
            for item in vstar_items:
                vid = str(item["inference"]["id"])
                key = f"{vid}_s{side}"
                if key in e2_cache:
                    continue
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf = item["inference"]
                gt = item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                ext = engine.extract_e2_all_modes(
                    data_root / inf["image_path"],
                    str(inf["question"]),
                    max_side=side,
                    layers=E2_DEEP_LAYERS,
                )
                orig_w, orig_h = ext["orig_wh"]
                gt_xyxy = _gt_xywh_to_xyxy_norm(gt.get("bboxes_xywh", []), orig_w, orig_h)
                rp_sub = str(gt.get("rp_sub_type", "da"))
                dist_info = classify_vstar_rp_distance_bin(gt.get("bboxes_xywh", []), orig_w, orig_h)

                per_layer: dict[str, Any] = {}
                for l_idx in E2_DEEP_LAYERS:
                    l_str = str(l_idx)
                    m0_map = ext["m0_rel_maps"].get(l_idx)
                    if m0_map is None:
                        continue
                    b_m0_20 = _extract_boxes_norm(m0_map, k=2, nms_radius_frac=0.20)
                    b_m0_10 = _extract_boxes_norm(m0_map, k=2, nms_radius_frac=0.10)

                    # M1: fuse top-1 box from each entity map (with anti-sink head filter)
                    m1_boxes: list[list[float]] = []
                    for emap_dict in ext["entity_rel_maps"]:
                        emap = emap_dict.get(l_idx)
                        if emap is not None:
                            eb = _extract_boxes_norm(emap, k=1, nms_radius_frac=0.10)
                            if eb:
                                m1_boxes.append([float(v) for v in eb[0]])
                    if len(m1_boxes) < 2 and b_m0_10:
                        for fb in b_m0_10:
                            if len(m1_boxes) < 2:
                                m1_boxes.append([float(v) for v in fb])

                    def _eval_boxes(
                        pred_boxes: Sequence[Sequence[float]],
                        gt_boxes: Sequence[Sequence[float]] = gt_xyxy,
                    ) -> dict[str, Any]:
                        p1 = [list(b[:4]) for b in pred_boxes]
                        best_iou = max((compute_iou_xyxy(pb, gb) for pb in p1 for gb in gt_boxes), default=0.0)
                        best_cont = max((compute_containment_xyxy(pb, gb) for pb in p1 for gb in gt_boxes), default=0.0)
                        any1 = int(best_iou >= 0.10 or best_cont >= 0.50)
                        dual = (
                            int(
                                bool(
                                    compute_dual_object_hit(p1, gt_boxes, containment_threshold=0.50)["all_objects_hit"]
                                )
                            )
                            if len(gt_boxes) >= 2
                            else 0
                        )
                        return {
                            "iou_ge_01": int(best_iou >= 0.10),
                            "iou_ge_05": int(best_iou >= 0.50),
                            "cont_ge_05": int(best_cont >= 0.50),
                            "any1_hit": any1,
                            "dual_hit": dual,
                            "boxes_xyxy": [[round(float(x), 5) for x in b] for b in p1],
                        }

                    per_layer[l_str] = {
                        "M0_nms20": _eval_boxes(b_m0_20),
                        "M0_nms10": _eval_boxes(b_m0_10),
                        "M1_entity_decomp": _eval_boxes(m1_boxes),
                    }

                rec = {
                    "key": key,
                    "vid": vid,
                    "side": side,
                    "rp_sub_type": rp_sub,
                    "dist_bin": dist_info["bin"],
                    "center_dist_norm": dist_info["center_dist_norm"],
                    "entities": ext["entities"],
                    "per_layer": per_layer,
                }
                _append_jsonl_ckpt(e2_ckpt, rec)
                e2_cache[key] = rec

        # Aggregate E2 across sides, layers, modes, and strata
        e2_summary: dict[str, Any] = {}
        best_e2_key: tuple[int, int] = (e2_sides[0], E2_DEEP_LAYERS[0])
        best_e2_score = -1.0

        for side in e2_sides:
            side_recs = [
                e2_cache[f"{x['inference']['id']}_s{side}"]
                for x in vstar_items
                if f"{x['inference']['id']}_s{side}" in e2_cache
            ]
            side_out: dict[str, Any] = {}
            for l_idx in E2_DEEP_LAYERS:
                l_str = str(l_idx)
                layer_out: dict[str, Any] = {}
                for mode in ("M0_nms20", "M0_nms10", "M1_entity_decomp"):
                    strata_defs = {
                        "all": side_recs,
                        "da": [r for r in side_recs if r["rp_sub_type"] == "da"],
                        "rp_single": [r for r in side_recs if r["rp_sub_type"] == "rp_single"],
                        "rp_dual_all": [r for r in side_recs if r["rp_sub_type"] == "rp_dual"],
                        "rp_dual_dist_le_0125": [r for r in side_recs if r["dist_bin"] == "dist_le_0.125"],
                        "rp_dual_dist_0125_020": [r for r in side_recs if r["dist_bin"] == "dist_0.125_to_0.20"],
                        "rp_dual_dist_gt_020": [r for r in side_recs if r["dist_bin"] == "dist_gt_0.20"],
                    }
                    m_out: dict[str, Any] = {}
                    for s_name, s_list in strata_defs.items():
                        valid = [r["per_layer"][l_str][mode] for r in s_list if l_str in r["per_layer"]]
                        if not valid:
                            m_out[s_name] = {"n": 0, "iou_ge_01_pct": 0.0, "any1_hit_pct": 0.0, "dual_hit_pct": 0.0}
                        else:
                            m_out[s_name] = {
                                "n": len(valid),
                                "iou_ge_01_pct": round(100.0 * float(np.mean([v["iou_ge_01"] for v in valid])), 2),
                                "iou_ge_05_pct": round(100.0 * float(np.mean([v["iou_ge_05"] for v in valid])), 2),
                                "cont_ge_05_pct": round(100.0 * float(np.mean([v["cont_ge_05"] for v in valid])), 2),
                                "any1_hit_pct": round(100.0 * float(np.mean([v["any1_hit"] for v in valid])), 2),
                                "dual_hit_pct": round(100.0 * float(np.mean([v["dual_hit"] for v in valid])), 2),
                            }
                    layer_out[mode] = m_out
                    if mode == "M1_entity_decomp":
                        sc = m_out["all"]["any1_hit_pct"] + 0.5 * m_out["rp_dual_all"]["dual_hit_pct"]
                        if sc > best_e2_score:
                            best_e2_score = sc
                            best_e2_key = (side, l_idx)
                side_out[f"layer_{l_idx}"] = layer_out
            e2_summary[f"side_{side}"] = side_out

        best_side, best_layer = best_e2_key
        # Per-layer 4K E2E latency check for best_side
        e2_lat_ms: dict[str, float] = {}
        for l_idx in (16, 20, 24):
            t0 = time.perf_counter()
            for item in e1_items[: (2 if smoke else 5)]:
                inf = item["inference"]
                _ = engine.extract_e2_all_modes(
                    data_root / inf["image_path"], str(inf["question"]), max_side=best_side, layers=(l_idx,)
                )
            e2_lat_ms[f"layer_{l_idx}_ms"] = round(
                (time.perf_counter() - t0) * 1000.0 / float(len(e1_items[: (2 if smoke else 5)])), 2
            )
        e2_summary["best_m1_config"] = {"side": best_side, "layer": best_layer}
        e2_summary["e2e_4k_latency_ms"] = e2_lat_ms

        # ------------------------------------------------------------------
        # E3: Locator vs Carrier 2x2 Disentanglement + LLaVA image_newline
        # ------------------------------------------------------------------
        e3_vstar_ckpt = ckpt_dir / f"{tag}_e3_vstar.ckpt.jsonl"
        e3_vstar_cache = _load_jsonl_ckpt(e3_vstar_ckpt)
        for item in vstar_items:
            vid = str(item["inference"]["id"])
            if vid in e3_vstar_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            gt = item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
            gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
            prompt = _format_standard_prompt(inf, is_yesno=False)
            e2_rec = e2_cache[f"{vid}_s{best_side}"]
            pred_boxes = e2_rec["per_layer"][str(best_layer)]["M1_entity_decomp"]["boxes_xyxy"]
            pred_xywh = _xyxy_to_xywh(pred_boxes)

            with Image.open(data_root / inf["image_path"]) as im:
                rgb = im.convert("RGB")
                r_nat = engine.score_forward(prompt, [rgb], labels, False)
                r_u768 = engine.score_forward(prompt, [_resize_max_side(rgb, 768)], labels, False)
                crops = [_crop_pil_xyxy_norm(rgb, b) for b in pred_boxes[:2]] if pred_boxes else []
                r_det = engine.score_forward(
                    _format_standard_prompt(inf, False, "multi"), [_resize_max_side(rgb, 448)] + crops, labels, False
                )
                w768 = _warp_track_a(rgb, pred_xywh, out_max_side=768)
                w1024 = _warp_track_a(rgb, pred_xywh, out_max_side=1024)
                r_ta768 = engine.score_forward(prompt, [w768], labels, False)
                r_ta1024 = engine.score_forward(prompt, [w1024], labels, False)
                r_tb = engine.score_track_b_token_pooled(prompt, rgb, pred_xywh, labels, False, pool_stride=4)

            rec = {
                "key": vid,
                "rp_sub_type": str(gt.get("rp_sub_type", "da")),
                "native_passive": int(r_nat["pred"] == gt_ans),
                "uniform_768": int(r_u768["pred"] == gt_ans),
                "detached_e2": int(r_det["pred"] == gt_ans),
                "track_a_768_e2": int(r_ta768["pred"] == gt_ans),
                "track_a_1024_e2": int(r_ta1024["pred"] == gt_ans),
                "track_b_e2": int(r_tb["pred"] == gt_ans),
                "vtok_native": int(r_nat["n_visual_tokens"]),
                "vtok_ta768": int(r_ta768["n_visual_tokens"]),
                "vtok_ta1024": int(r_ta1024["n_visual_tokens"]),
                "vtok_tb": int(r_tb["n_visual_tokens"]),
            }
            _append_jsonl_ckpt(e3_vstar_ckpt, rec)
            e3_vstar_cache[vid] = rec

        # E3 Part B: HR4K v2 2x2 factorial ({GDINO, E2} x {native, u768, u1024, TA768/1024/1280, iso768, TB})
        e3_hr_ckpt = ckpt_dir / f"{tag}_e3_hr4k.ckpt.jsonl"
        e3_hr_cache = _load_jsonl_ckpt(e3_hr_ckpt)
        for item in hr4k_items:
            iid = str(item["inference"]["id"])
            if iid in e3_hr_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            gt = item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
            gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
            prompt = _format_standard_prompt(inf, is_yesno=False)
            p_img = data_root / inf["image_path"]

            # E2 zero-shot boxes for this HR4K item
            ext_hr = engine.extract_e2_all_modes(p_img, str(inf["question"]), max_side=best_side, layers=(best_layer,))
            e2_hr_boxes: list[list[float]] = []
            for emap_dict in ext_hr["entity_rel_maps"]:
                emap = emap_dict.get(best_layer)
                if emap is not None:
                    eb = _extract_boxes_norm(emap, k=1, nms_radius_frac=0.10)
                    if eb:
                        e2_hr_boxes.append([float(v) for v in eb[0]])
            if not e2_hr_boxes and best_layer in ext_hr["m0_rel_maps"]:
                e2_hr_boxes = _extract_boxes_norm(ext_hr["m0_rel_maps"][best_layer], k=2, nms_radius_frac=0.10)

            gd_hr_boxes = gdino_hr4k_boxes.get(iid, [])

            with Image.open(p_img) as im:
                rgb = im.convert("RGB")
                r_nat = engine.score_forward(prompt, [rgb], labels, False)
                r_u768 = engine.score_forward(prompt, [_resize_max_side(rgb, 768)], labels, False)
                r_u1024 = engine.score_forward(prompt, [_resize_max_side(rgb, 1024)], labels, False)

                rec: dict[str, Any] = {
                    "key": iid,
                    "is_ocr": bool(gt.get("is_ocr_question_only", False)),
                    "native_passive": int(r_nat["pred"] == gt_ans),
                    "uniform_768": int(r_u768["pred"] == gt_ans),
                    "uniform_1024": int(r_u1024["pred"] == gt_ans),
                }
                for loc_tag, boxes_xyxy in (("gdino", gd_hr_boxes), ("e2", e2_hr_boxes)):
                    b_xywh = _xyxy_to_xywh(boxes_xyxy)
                    rec[f"{loc_tag}_ta768"] = int(
                        engine.score_forward(prompt, [_warp_track_a(rgb, b_xywh, 768)], labels, False)["pred"] == gt_ans
                    )
                    rec[f"{loc_tag}_ta1024"] = int(
                        engine.score_forward(prompt, [_warp_track_a(rgb, b_xywh, 1024)], labels, False)["pred"]
                        == gt_ans
                    )
                    rec[f"{loc_tag}_ta1280"] = int(
                        engine.score_forward(prompt, [_warp_track_a(rgb, b_xywh, 1280)], labels, False)["pred"]
                        == gt_ans
                    )
                    rec[f"{loc_tag}_iso768"] = int(
                        engine.score_forward(
                            prompt, [build_isotropic_fovea_canvas(rgb, boxes_xyxy, target_side=768)], labels, False
                        )["pred"]
                        == gt_ans
                    )
                    rec[f"{loc_tag}_tb_nonempty"] = int(
                        engine.score_llava_track_b_newline_ablation(
                            prompt, rgb, b_xywh, labels, False, newline_mode="nonempty_rows"
                        )["pred"]
                        == gt_ans
                    )
                    if engine.is_llava:
                        rec[f"{loc_tag}_tb_allrows"] = int(
                            engine.score_llava_track_b_newline_ablation(
                                prompt, rgb, b_xywh, labels, False, newline_mode="all_rows"
                            )["pred"]
                            == gt_ans
                        )

            _append_jsonl_ckpt(e3_hr_ckpt, rec)
            e3_hr_cache[iid] = rec

        def _agg_e3(recs: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float]:
            return {
                k: round(100.0 * float(np.mean([r[k] for r in recs])), 2) if recs else 0.0
                for k in keys
                if recs and k in recs[0]
            }

        vstar_e3_recs = [e3_vstar_cache[str(x["inference"]["id"])] for x in vstar_items]
        vstar_arm_keys = [
            "native_passive",
            "uniform_768",
            "detached_e2",
            "track_a_768_e2",
            "track_a_1024_e2",
            "track_b_e2",
        ]
        hr_e3_recs = [e3_hr_cache[str(x["inference"]["id"])] for x in hr4k_items]
        hr_arm_keys = [
            "native_passive",
            "uniform_768",
            "uniform_1024",
            "gdino_ta768",
            "gdino_ta1024",
            "gdino_ta1280",
            "gdino_iso768",
            "gdino_tb_nonempty",
            "gdino_tb_allrows",
            "e2_ta768",
            "e2_ta1024",
            "e2_ta1280",
            "e2_iso768",
            "e2_tb_nonempty",
            "e2_tb_allrows",
        ]
        e3_summary = {
            "vstar_non_oracle_e2": {
                "overall": _agg_e3(vstar_e3_recs, vstar_arm_keys),
                "da": _agg_e3([r for r in vstar_e3_recs if r["rp_sub_type"] == "da"], vstar_arm_keys),
                "rp_dual": _agg_e3([r for r in vstar_e3_recs if r["rp_sub_type"] == "rp_dual"], vstar_arm_keys),
                "rp_single": _agg_e3([r for r in vstar_e3_recs if r["rp_sub_type"] == "rp_single"], vstar_arm_keys),
                "mean_vtok": {
                    "native": round(float(np.mean([r["vtok_native"] for r in vstar_e3_recs])), 1),
                    "track_a_768": round(float(np.mean([r["vtok_ta768"] for r in vstar_e3_recs])), 1),
                    "track_a_1024": round(float(np.mean([r["vtok_ta1024"] for r in vstar_e3_recs])), 1),
                    "track_b": round(float(np.mean([r["vtok_tb"] for r in vstar_e3_recs])), 1),
                },
            },
            "hr4k_v2_2x2_factorial": {
                "overall_200": _agg_e3(hr_e3_recs, hr_arm_keys),
                "ocr_subset": _agg_e3([r for r in hr_e3_recs if r["is_ocr"]], hr_arm_keys),
                "non_ocr_subset": _agg_e3([r for r in hr_e3_recs if not r["is_ocr"]], hr_arm_keys),
            },
        }

        # ------------------------------------------------------------------
        # E4: Clean Manifest v2 Balanced Blind HR4K, P3b, ADE20K vs Wildlife P3c
        # ------------------------------------------------------------------
        e4_blind_ckpt = ckpt_dir / f"{tag}_e4_blind_hr4k.ckpt.jsonl"
        e4_blind_cache = _load_jsonl_ckpt(e4_blind_ckpt)
        for item in hr4k_items:
            iid = str(item["inference"]["id"])
            if iid in e4_blind_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            gt = item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
            gt_ans = _normalize_gt(gt["answer"], is_yesno=False, options=inf.get("options"))
            r_bl = engine.score_forward(_format_standard_prompt(inf, False), None, labels, False)
            rec = {
                "key": iid,
                "is_ocr": bool(gt.get("is_ocr_question_only", False)),
                "gt": gt_ans,
                "pred": str(r_bl["pred"]),
                "correct": int(r_bl["pred"] == gt_ans),
            }
            _append_jsonl_ckpt(e4_blind_ckpt, rec)
            e4_blind_cache[iid] = rec

        bl_recs = [e4_blind_cache[str(x["inference"]["id"])] for x in hr4k_items]
        e4_blind_summary = {
            "overall_acc_pct": round(100.0 * float(np.mean([r["correct"] for r in bl_recs])), 2),
            "ocr_acc_pct": round(100.0 * float(np.mean([r["correct"] for r in bl_recs if r["is_ocr"]])), 2)
            if any(r["is_ocr"] for r in bl_recs)
            else 0.0,
            "non_ocr_acc_pct": round(100.0 * float(np.mean([r["correct"] for r in bl_recs if not r["is_ocr"]])), 2)
            if any(not r["is_ocr"] for r in bl_recs)
            else 0.0,
            "pred_distribution": dict(collections.Counter(r["pred"] for r in bl_recs)),
        }

        # Clean P3b 5-arm study + Active-Crop Contrast (Δ_local, Δ_global) on vstar_absent_stress_v2
        e4_abs_ckpt = ckpt_dir / f"{tag}_e4_absent_v2.ckpt.jsonl"
        e4_abs_cache = _load_jsonl_ckpt(e4_abs_ckpt)
        rng_crop = random.Random(20261209)

        for item in absent_items:
            aid = str(item["inference"]["id"])
            if aid in e4_abs_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            gt = item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            gt_ans = _normalize_gt(gt["answer"], is_yesno=True)
            p_img = data_root / inf["image_path"]
            q_str = str(inf["question"])
            obj_name = _extract_queried_object_from_question(q_str)

            # E2 attention box for this query
            ext_a = engine.extract_e2_all_modes(p_img, q_str, max_side=768, layers=(best_layer,))
            emap = ext_a["m0_rel_maps"].get(best_layer)
            sdpa_boxes = (
                _extract_boxes_norm(emap, k=1, nms_radius_frac=0.20) if emap is not None else [[0.25, 0.25, 0.75, 0.75]]
            )
            sdpa_box = [float(v) for v in sdpa_boxes[0]]
            rx = rng_crop.uniform(0.05, 0.65)
            ry = rng_crop.uniform(0.05, 0.65)
            rand_box = [rx, ry, min(0.98, rx + 0.25), min(0.98, ry + 0.25)]

            with Image.open(p_img) as im:
                rgb = im.convert("RGB")
                lr_img = _resize_max_side(rgb, 448)
                sdpa_crop = _crop_pil_xyxy_norm(rgb, sdpa_box)
                rand_crop = _crop_pil_xyxy_norm(rgb, rand_box)

                p_lr_only = format_three_way_absent_prompt(q_str, obj_name, "lr_only")
                p_neut = format_three_way_absent_prompt(q_str, obj_name, "neutral")
                p_presup = format_three_way_absent_prompt(q_str, obj_name, "presuppositional")
                p_sel_aware = format_three_way_absent_prompt(q_str, obj_name, "selection_aware")

                r_lr = engine.score_forward(p_lr_only, [lr_img], ["Yes", "No"], True)
                r_crop_only = engine.score_forward(p_lr_only, [sdpa_crop], ["Yes", "No"], True)
                r_rand = engine.score_forward(p_neut, [lr_img, rand_crop], ["Yes", "No"], True)
                r_sdpa = engine.score_forward(p_neut, [lr_img, sdpa_crop], ["Yes", "No"], True)
                r_presup = engine.score_forward(p_presup, [lr_img, sdpa_crop], ["Yes", "No"], True)
                r_sel = engine.score_forward(p_sel_aware, [lr_img, sdpa_crop], ["Yes", "No"], True)
                r_blind = engine.score_forward(p_lr_only, None, ["Yes", "No"], True)

                pmi_lr = compute_visual_pmi_yesno(r_lr["logprobs"], r_blind["logprobs"])
                delta_local = float(
                    (r_crop_only["logprobs"]["Yes"] - r_crop_only["logprobs"]["No"])
                    - (r_lr["logprobs"]["Yes"] - r_lr["logprobs"]["No"])
                )
                delta_global = float(
                    (r_sdpa["logprobs"]["Yes"] - r_sdpa["logprobs"]["No"])
                    - (r_lr["logprobs"]["Yes"] - r_lr["logprobs"]["No"])
                )

            rec = {
                "key": aid,
                "is_present": int(gt_ans == "Yes"),
                "gdino_score": float(gt.get("gdino_max_box_score", -1.0)),
                "lr_neutral_yes": int(r_lr["pred"] == "Yes"),
                "rand_crop_neutral_yes": int(r_rand["pred"] == "Yes"),
                "sdpa_neutral_yes": int(r_sdpa["pred"] == "Yes"),
                "sdpa_presup_yes": int(r_presup["pred"] == "Yes"),
                "sdpa_3way_yes": int(r_sel["pred"] == "Yes"),
                "pmi_lr": float(pmi_lr),
                "raw_yes_logit": float(r_lr["logprobs"]["Yes"] - r_lr["logprobs"]["No"]),
                "delta_local": round(delta_local, 6),
                "delta_global": round(delta_global, 6),
            }
            _append_jsonl_ckpt(e4_abs_ckpt, rec)
            e4_abs_cache[aid] = rec

        # Evaluate POPE v2 (300 unique images) PMI + active-crop contrast
        e4_pope_ckpt = ckpt_dir / f"{tag}_e4_pope_v2.ckpt.jsonl"
        e4_pope_cache = _load_jsonl_ckpt(e4_pope_ckpt)
        for item in pope_items:
            pid = str(item["inference"]["id"])
            if pid in e4_pope_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf = item["inference"]
            gt = item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            gt_ans = _normalize_gt(gt["answer"], is_yesno=True)
            p_text = _format_standard_prompt(inf, is_yesno=True)
            with Image.open(data_root / inf["image_path"]) as im:
                rgb = im.convert("RGB")
                r_vis = engine.score_forward(p_text, [rgb], ["Yes", "No"], True)
            r_bl = engine.score_forward(p_text, None, ["Yes", "No"], True)
            pmi = compute_visual_pmi_yesno(r_vis["logprobs"], r_bl["logprobs"])
            rec = {
                "key": pid,
                "category": str(inf["category"]),
                "is_present": int(gt_ans == "Yes"),
                "pred_yes": int(r_vis["pred"] == "Yes"),
                "correct": int(r_vis["pred"] == gt_ans),
                "pmi": float(pmi),
                "raw_margin": float(r_vis["logprobs"]["Yes"] - r_vis["logprobs"]["No"]),
            }
            _append_jsonl_ckpt(e4_pope_ckpt, rec)
            e4_pope_cache[pid] = rec

        # P3c Conformal Null Calibration: Cluttered ADE20K vs Wildlife ImageNet-V2
        n_cal = 10 if smoke else 100
        ade_nulls = _discover_ade20k_null_images(data_root, limit=n_cal)
        eval_rel_set = {str(x["inference"]["image_path"]) for x in vstar_items + hr4k_items + pope_items + absent_items}
        wild_nulls = _discover_external_null_images(data_root, eval_rel_set, limit=n_cal)

        # Draw null calibration queries strictly from GDINO-clean rare absent-item queries
        rare_absent_queries = [x for x in absent_items if x["gt_audit_only"].get("true_presence") == "target_absent"]
        if not rare_absent_queries:
            rare_absent_queries = list(absent_items)

        def _score_null_pool(null_paths: Sequence[Path], pool_name: str) -> dict[str, Any]:
            n_ckpt = ckpt_dir / f"{tag}_e4_null_{pool_name}.ckpt.jsonl"
            n_cache = _load_jsonl_ckpt(n_ckpt)
            q_cycle = rare_absent_queries * ((len(null_paths) // max(1, len(rare_absent_queries))) + 1)
            for idx, (npth, q_item) in enumerate(zip(null_paths, q_cycle, strict=False)):
                k = f"{pool_name}_{idx:03d}"
                if k in n_cache:
                    continue
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                q_str_cal = str(q_item["inference"]["question"])
                obj_name_cal = _extract_queried_object_from_question(q_str_cal)
                p_cal = format_three_way_absent_prompt(q_str_cal, obj_name_cal, "lr_only")
                with Image.open(npth) as im:
                    rgb = _resize_max_side(im.convert("RGB"), 448)
                r_v = engine.score_forward(p_cal, [rgb], ["Yes", "No"], True)
                r_b = engine.score_forward(p_cal, None, ["Yes", "No"], True)
                pmi = compute_visual_pmi_yesno(r_v["logprobs"], r_b["logprobs"])
                rec = {"key": k, "pmi": float(pmi)}
                _append_jsonl_ckpt(n_ckpt, rec)
                n_cache[k] = rec
            scores = [float(n_cache[f"{pool_name}_{i:03d}"]["pmi"]) for i in range(len(null_paths))]
            tau_05 = float(calibrate_null_quantile(scores, alpha=0.05))
            return {"n_cal": len(scores), "tau_05": round(tau_05, 6), "mean_pmi": round(float(np.mean(scores)), 6)}

        null_ade = _score_null_pool(ade_nulls, "ade20k_cluttered")
        null_wild = _score_null_pool(wild_nulls, "wildlife_in2")

        abs_recs = [e4_abs_cache[str(x["inference"]["id"])] for x in absent_items]
        abs_only_all = [r for r in abs_recs if r["is_present"] == 0]
        abs_only_strict = [r for r in abs_only_all if r["gdino_score"] < 0.15]
        pres_only = [r for r in abs_recs if r["is_present"] == 1]

        def _summarize_p3b(sub_abs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            arms = ["lr_neutral_yes", "rand_crop_neutral_yes", "sdpa_neutral_yes", "sdpa_presup_yes", "sdpa_3way_yes"]
            fp_pct = {a: round(100.0 * float(np.mean([r[a] for r in sub_abs])), 2) if sub_abs else 0.0 for a in arms}
            return {
                "n_absent": len(sub_abs),
                "absent_fp_pct": fp_pct,
                "mcnemar_sdpa_neut_vs_rand_neut": compute_mcnemar_summary(
                    [bool(r["sdpa_neutral_yes"]) for r in sub_abs], [bool(r["rand_crop_neutral_yes"]) for r in sub_abs]
                ),
                "mcnemar_presup_vs_sdpa_neut": compute_mcnemar_summary(
                    [bool(r["sdpa_presup_yes"]) for r in sub_abs], [bool(r["sdpa_neutral_yes"]) for r in sub_abs]
                ),
                "mcnemar_3way_vs_presup": compute_mcnemar_summary(
                    [bool(r["sdpa_3way_yes"]) for r in sub_abs], [bool(r["sdpa_presup_yes"]) for r in sub_abs]
                ),
            }

        pope_recs = [e4_pope_cache[str(x["inference"]["id"])] for x in pope_items]
        e4_summary = {
            "balanced_blind_hr4k_v2": e4_blind_summary,
            "p3b_vstar_absent_v2_full_gdino_lt_025": _summarize_p3b(abs_only_all),
            "p3b_vstar_absent_v2_strict_gdino_lt_015": _summarize_p3b(abs_only_strict),
            "p3b_present_recall_pct": {
                a: round(100.0 * float(np.mean([r[a] for r in pres_only])), 2) if pres_only else 0.0
                for a in (
                    "lr_neutral_yes",
                    "rand_crop_neutral_yes",
                    "sdpa_neutral_yes",
                    "sdpa_presup_yes",
                    "sdpa_3way_yes",
                )
            },
            "pope_v2_300": {
                "overall_acc_pct": _safe_mean_pct([r["correct"] for r in pope_recs]),
                "absent_fp_pct": _safe_mean_pct([r["pred_yes"] for r in pope_recs if r["is_present"] == 0]),
                "present_recall_pct": _safe_mean_pct([r["pred_yes"] for r in pope_recs if r["is_present"] == 1]),
                "pmi_auroc_tpr5": compute_auroc_and_tpr_at_fpr(
                    [r["pmi"] for r in pope_recs], [r["is_present"] for r in pope_recs]
                ),
            },
            "p3c_conformal_and_active_crop_contrast": {
                "null_ade20k_cluttered": null_ade,
                "null_wildlife_in2": null_wild,
                "vstar_absent_v2_fp_at_ade_tau05_pct": _safe_mean_pct(
                    [r["pmi_lr"] > null_ade["tau_05"] for r in abs_only_all]
                ),
                "vstar_absent_v2_fp_at_wild_tau05_pct": _safe_mean_pct(
                    [r["pmi_lr"] > null_wild["tau_05"] for r in abs_only_all]
                ),
                "vstar_present_v2_recall_at_ade_tau05_pct": _safe_mean_pct(
                    [r["pmi_lr"] > null_ade["tau_05"] for r in pres_only]
                ),
                "vstar_present_v2_recall_at_wild_tau05_pct": _safe_mean_pct(
                    [r["pmi_lr"] > null_wild["tau_05"] for r in pres_only]
                ),
                "pmi_lr_auroc_tpr5": compute_auroc_and_tpr_at_fpr(
                    [r["pmi_lr"] for r in abs_recs], [r["is_present"] for r in abs_recs]
                ),
                "delta_local_auroc_tpr5": compute_auroc_and_tpr_at_fpr(
                    [r["delta_local"] for r in abs_recs], [r["is_present"] for r in abs_recs]
                ),
                "delta_global_auroc_tpr5": compute_auroc_and_tpr_at_fpr(
                    [r["delta_global"] for r in abs_recs], [r["is_present"] for r in abs_recs]
                ),
            },
        }

        out = {
            "model_id": model_id,
            "tag": tag,
            "smoke": smoke,
            "E1": e1_result,
            "E2": e2_summary,
            "E3": e3_summary,
            "E4": e4_summary,
        }
        _atomic_write_json(ckpt_dir / f"wave_{tag}_e1_e4.json", out)
        return out
    finally:
        engine.close()
        if purge_hf_cache:
            _purge_hf_model_cache(model_id)
            if tag == "llava":
                _purge_hf_model_cache(GDINO_ID)


# ---------------------------------------------------------------------------
# Wave E5: 6-Cell P1d-v3 (vit_blocks vs merger vs llm) on Qwen2.5-VL & ZwZ
# ---------------------------------------------------------------------------
def _run_zwz_p1d_v3_wave(
    *,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    """6-cell `(vit_blocks, merger, llm)` swap under unified `min=3136, max=16384*28*28`."""
    import torch

    yield_if_gpu_contended(check_util=False, require_nvml=True)
    if smoke:
        vstar_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_bench"], lambda x: x["gt_audit_only"]["rp_sub_type"], per_group=4
        )
        hr4k_items = _smoke_stratified_slice(
            manifest["benchmarks"]["hrbench_4k_v2"], lambda x: x["gt_audit_only"]["is_ocr_question_only"], per_group=6
        )
    else:
        vstar_items = list(manifest["benchmarks"]["vstar_bench"])
        hr4k_items = list(manifest["benchmarks"]["hrbench_4k_v2"])
    # Stratified DA 50 + RP 50 counterfactual masking set (fixes v2 100% DA bias!)
    da_all = [x for x in vstar_items if x["inference"]["category"] == "direct_attributes"]
    rp_all = [x for x in vstar_items if x["inference"]["category"] == "relative_position"]
    cf_items = da_all[: (4 if smoke else 50)] + rp_all[: (4 if smoke else 50)]

    def _eval_cell(engine: ClosureVLMEngine, cell_name: str) -> dict[str, Any]:
        ckpt = ckpt_dir / f"p1d_v3_{cell_name}.ckpt.jsonl"
        cache = _load_jsonl_ckpt(ckpt)
        v_nat, v_da, v_rp, v_448, v_bl = [], [], [], [], []
        h_nat, h_ocr, h_non, h_bl = [], [], [], []
        cf_clean, cf_tgt, cf_rnd = [], [], []

        for item in vstar_items:
            vid = str(item["inference"]["id"])
            k = f"v_{vid}"
            if k not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf, gt = item["inference"], item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], False, inf.get("options"))
                prompt = _format_standard_prompt(inf, False)
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    r_n = engine.score_forward(prompt, [rgb], labels, False)
                    r_4 = engine.score_forward(prompt, [_resize_max_side(rgb, 448)], labels, False)
                r_b = engine.score_forward(prompt, None, labels, False)
                rec = {
                    "key": k,
                    "cat": str(inf["category"]),
                    "nat": int(r_n["pred"] == gt_ans),
                    "lr448": int(r_4["pred"] == gt_ans),
                    "blind": int(r_b["pred"] == gt_ans),
                }
                _append_jsonl_ckpt(ckpt, rec)
                cache[k] = rec
            r = cache[k]
            v_nat.append(r["nat"])
            v_448.append(r["lr448"])
            v_bl.append(r["blind"])
            (v_da if r["cat"] == "direct_attributes" else v_rp).append(r["nat"])

        for item in hr4k_items:
            hid = str(item["inference"]["id"])
            k = f"h_{hid}"
            if k not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf, gt = item["inference"], item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], False, inf.get("options"))
                prompt = _format_standard_prompt(inf, False)
                with Image.open(data_root / inf["image_path"]) as im:
                    r_n = engine.score_forward(prompt, [im.convert("RGB")], labels, False)
                r_b = engine.score_forward(prompt, None, labels, False)
                rec = {
                    "key": k,
                    "is_ocr": bool(gt.get("is_ocr_question_only", False)),
                    "nat": int(r_n["pred"] == gt_ans),
                    "blind": int(r_b["pred"] == gt_ans),
                }
                _append_jsonl_ckpt(ckpt, rec)
                cache[k] = rec
            r = cache[k]
            h_nat.append(r["nat"])
            h_bl.append(r["blind"])
            (h_ocr if r["is_ocr"] else h_non).append(r["nat"])

        rng_cf = random.Random(20261209)
        for item in cf_items:
            cid = str(item["inference"]["id"])
            k = f"cf_{cid}"
            if k not in cache:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf, gt = item["inference"], item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], False, inf.get("options"))
                prompt = _format_standard_prompt(inf, False)
                with Image.open(data_root / inf["image_path"]) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    arr_t = np.asarray(rgb).copy()
                    arr_r = np.asarray(rgb).copy()
                    mean_rgb = arr_t.mean(axis=(0, 1)).astype(np.uint8)
                    for bx, by, bw, bh in gt.get("bboxes_xywh", []):
                        x1, y1, x2, y2 = int(bx), int(by), min(w, int(bx + bw)), min(h, int(by + bh))
                        arr_t[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = mean_rgb
                        rx1 = rng_cf.randint(0, max(0, w - max(1, x2 - x1)))
                        ry1 = rng_cf.randint(0, max(0, h - max(1, y2 - y1)))
                        arr_r[ry1 : ry1 + max(1, y2 - y1), rx1 : rx1 + max(1, x2 - x1)] = mean_rgb
                    r_t = engine.score_forward(prompt, [Image.fromarray(arr_t)], labels, False)
                    r_r = engine.score_forward(prompt, [Image.fromarray(arr_r)], labels, False)
                rec = {
                    "key": k,
                    "clean": int(cache[f"v_{cid}"]["nat"]),
                    "tgt": int(r_t["pred"] == gt_ans),
                    "rnd": int(r_r["pred"] == gt_ans),
                }
                _append_jsonl_ckpt(ckpt, rec)
                cache[k] = rec
            r = cache[k]
            cf_clean.append(r["clean"])
            cf_tgt.append(r["tgt"])
            cf_rnd.append(r["rnd"])

        return {
            "vstar_native_acc_pct": round(100.0 * float(np.mean(v_nat)), 2),
            "vstar_da_acc_pct": round(100.0 * float(np.mean(v_da)), 2) if v_da else 0.0,
            "vstar_rp_acc_pct": round(100.0 * float(np.mean(v_rp)), 2) if v_rp else 0.0,
            "vstar_448_acc_pct": round(100.0 * float(np.mean(v_448)), 2),
            "vstar_blind_acc_pct": round(100.0 * float(np.mean(v_bl)), 2),
            "hr4k_v2_native_acc_pct": round(100.0 * float(np.mean(h_nat)), 2),
            "hr4k_v2_ocr_acc_pct": round(100.0 * float(np.mean(h_ocr)), 2) if h_ocr else 0.0,
            "hr4k_v2_non_ocr_acc_pct": round(100.0 * float(np.mean(h_non)), 2) if h_non else 0.0,
            "hr4k_v2_blind_acc_pct": round(100.0 * float(np.mean(h_bl)), 2),
            "cf_stratified_n": len(cf_clean),
            "cf_clean_acc_pct": round(100.0 * float(np.mean(cf_clean)), 2),
            "cf_tgt_masked_acc_pct": round(100.0 * float(np.mean(cf_tgt)), 2),
            "cf_rnd_masked_acc_pct": round(100.0 * float(np.mean(cf_rnd)), 2),
            "cf_gap_pp": round(100.0 * (float(np.mean(cf_rnd)) - float(np.mean(cf_tgt))), 2),
        }

    cells: dict[str, Any] = {}
    qwen_eng = ClosureVLMEngine(model_id=QWEN_ID)
    zwz_visual_sd: dict[str, Any] = {}
    zwz_merger_sd: dict[str, Any] = {}
    qwen_visual_sd: dict[str, Any] = {}
    qwen_merger_sd: dict[str, Any] = {}
    try:
        # 1. Pure Qwen (Q, Q, Q)
        cells["Q_Q_Q"] = _eval_cell(qwen_eng, "Q_Q_Q")
        qwen_visual_sd = {
            k: v.detach().cpu().clone() for k, v in qwen_eng.model.model.visual.blocks.state_dict().items()
        }
        qwen_merger_sd = {
            k: v.detach().cpu().clone() for k, v in qwen_eng.model.model.visual.merger.state_dict().items()
        }
        qwen_eng.close()

        # 2. Load ZwZ (Z, Z, Z) + extract ZwZ visual.blocks & visual.merger state dicts on CPU
        zwz_eng = ClosureVLMEngine(model_id=ZWZ_ID)
        try:
            cells["Z_Z_Z"] = _eval_cell(zwz_eng, "Z_Z_Z")
            zwz_visual_sd = {
                k: v.detach().cpu().clone() for k, v in zwz_eng.model.model.visual.blocks.state_dict().items()
            }
            zwz_merger_sd = {
                k: v.detach().cpu().clone() for k, v in zwz_eng.model.model.visual.merger.state_dict().items()
            }

            # 3. (Q, Q, Z): swap Qwen vit_blocks + Qwen merger onto ZwZ LLM
            zwz_eng.model.model.visual.blocks.load_state_dict(qwen_visual_sd)
            zwz_eng.model.model.visual.merger.load_state_dict(qwen_merger_sd)
            cells["Q_Q_Z"] = _eval_cell(zwz_eng, "Q_Q_Z")
        finally:
            zwz_eng.close()

        # 4. Reload Qwen LLM to test (Z, Q, Q), (Q, Z, Q), (Z, Z, Q)
        qwen_eng2 = ClosureVLMEngine(model_id=QWEN_ID)
        try:
            qwen_eng2.model.model.visual.blocks.load_state_dict(zwz_visual_sd)
            cells["Z_Q_Q"] = _eval_cell(qwen_eng2, "Z_Q_Q")

            qwen_eng2.model.model.visual.blocks.load_state_dict(qwen_visual_sd)
            qwen_eng2.model.model.visual.merger.load_state_dict(zwz_merger_sd)
            cells["Q_Z_Q"] = _eval_cell(qwen_eng2, "Q_Z_Q")

            qwen_eng2.model.model.visual.blocks.load_state_dict(zwz_visual_sd)
            cells["Z_Z_Q"] = _eval_cell(qwen_eng2, "Z_Z_Q")
        finally:
            qwen_eng2.close()
    finally:
        del zwz_visual_sd, zwz_merger_sd, qwen_visual_sd, qwen_merger_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if purge_hf_cache:
            _purge_hf_model_cache(QWEN_ID)
            _purge_hf_model_cache(ZWZ_ID)

    out = {
        "unified_min_pixels": V3_QWEN_MIN_PIXELS,
        "unified_max_pixels": V3_QWEN_NATIVE_MAX_PIXELS,
        "cells": cells,
    }
    _atomic_write_json(ckpt_dir / "wave_zwz_p1d_v3.json", out)
    return out


# ---------------------------------------------------------------------------
# Wave Merge: Assemble & Validate Sanitized Causal Closure JSON
# ---------------------------------------------------------------------------
def _merge_closure_waves(
    *,
    ckpt_dir: Path,
    output_closure: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    qwen_w = json.loads((ckpt_dir / "wave_qwen_e1_e4.json").read_text(encoding="utf-8"))
    llava_w = json.loads((ckpt_dir / "wave_llava_e1_e4.json").read_text(encoding="utf-8"))
    zwz_w = json.loads((ckpt_dir / "wave_zwz_p1d_v3.json").read_text(encoding="utf-8"))

    q_e1 = qwen_w["E1"]["hr4k_batched_window_sdpa"]
    now_iso = datetime.now(timezone.utc).isoformat()

    closure_payload: dict[str, Any] = {
        "experiment_id": "causal-closure-e1-e5",
        "schema_version": "p2_00_v3.0",
        "timestamp_utc": now_iso,
        "manifest_v2": str(manifest_path),
        "provenance": {
            "E1_E2_E4_E5": [SupervisionTag.ZERO_SHOT.value],
            "E3_gdino_upper_bound": [SupervisionTag.GT_BBOX.value],
            "E3_e2_zero_shot": [SupervisionTag.ZERO_SHOT.value],
        },
        "hardware_profile_b1_e2e": {
            "ms_per_image": float(q_e1["mean_e2e_ms"]),
            "joules_per_image": float(q_e1["joules_per_image"]),
            "mean_power_watts": float(q_e1["mean_power_watts"]),
            "peak_vram_mb": float(q_e1["peak_vram_mb"]),
            "unexplained_vram_mb_max": float(q_e1["unexplained_vram_mb_max"]),
            "external_compute_app_count_max": int(q_e1.get("external_compute_app_count_max", 0)),
            "external_graphics_app_count_max": int(q_e1.get("external_graphics_app_count_max", 0)),
            "includes_cpu_crop_and_io": True,
            "u1_certification": str(q_e1["u1_certification"]),
        },
        "passive_baseline": {
            "qwen_hr4k_v2_native_acc_pct": float(
                qwen_w["E3"]["hr4k_v2_2x2_factorial"]["overall_200"]["native_passive"]
            ),
            "llava_hr4k_v2_native_acc_pct": float(
                llava_w["E3"]["hr4k_v2_2x2_factorial"]["overall_200"]["native_passive"]
            ),
        },
        "fixed_T": {
            "T0_qwen_vstar_native_acc_pct": float(qwen_w["E3"]["vstar_non_oracle_e2"]["overall"]["native_passive"]),
            "T0_llava_vstar_native_acc_pct": float(llava_w["E3"]["vstar_non_oracle_e2"]["overall"]["native_passive"]),
        },
        "chance_floor": 0.25,
        "backbones": {
            QWEN_ID: qwen_w,
            LLAVA_ID: llava_w,
        },
        "E5_zwz_p1d_v3_6cell": zwz_w,
    }

    assert_no_null_or_nonfinite(closure_payload, path="causal_closure", allow_none=False)
    assert_complete_benchmark_report(closure_payload, require_quiescent_u1=True)

    _atomic_write_json(output_closure, closure_payload)
    print(f"[MERGE] Wrote {output_closure} (all invariants PASSED)")
    return closure_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Causal Closure Evaluation (E1-E5)")
    parser.add_argument(
        "--wave",
        required=True,
        choices=["check_quiescence", "qwen_e1_e4", "zwz_p1d_v3", "llava_e1_e4", "merge", "all"],
    )
    parser.add_argument("--manifest", type=Path, default=Path("results/manifests/vlm_balanced_canonical.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/causal_closure"))
    parser.add_argument("--output", type=Path, default=Path("results/phase2/causal_closure.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--purge-hf-cache", action="store_true")
    args = parser.parse_args(argv)

    if args.wave == "check_quiescence":
        q = check_gpu_quiescence()
        print(json.dumps(q.to_dict(), indent=2))
        return 0 if q.is_quiescent else EXIT_CODE_CONTENTION_YIELD

    data_root = resolve_data_root()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.wave in ("qwen_e1_e4", "all"):
            _run_backbone_e1_e4_wave(
                model_id=QWEN_ID,
                tag="qwen",
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache and (args.wave == "qwen_e1_e4"),
            )
        if args.wave in ("zwz_p1d_v3", "all"):
            _run_zwz_p1d_v3_wave(
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave in ("llava_e1_e4", "all"):
            _run_backbone_e1_e4_wave(
                model_id=LLAVA_ID,
                tag="llava",
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave in ("merge", "all"):
            _merge_closure_waves(
                ckpt_dir=args.ckpt_dir,
                output_closure=args.output,
                manifest_path=args.manifest,
            )
    except GPUContentionError as exc:
        print(f"[YIELD] {exc}", file=sys.stderr)
        return EXIT_CODE_CONTENTION_YIELD

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
