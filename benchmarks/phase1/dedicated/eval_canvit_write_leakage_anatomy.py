#!/usr/bin/env python3
"""Cycle 2.5 Diag-C: CanViT Internal Write-0/1/2 Norm Anatomy, Low-Overhead Internal Damping
& Honest Strict No-Revisit ADE20K Where-to-Look Ceiling.

Runs on frozen CanViT-B (ADE20K val, s512_c32 & s512_c64, bfloat16, seed=42):
  Part 1 — Internal Write-0/1/2 Residual & Canvas Norm Anatomy:
    - Inspects canvit_pytorch's exact Read/Write schedule and hooks every Write layer (Write-0/1/2)
      during Repeat-Crop (k=0..16, from_T1_full__identical_fine_crop) and full 2,000-img EG-C2F (T=1..21)
      on both s512_c32 and s512_c64.
    - Logs per-layer write residual L2 norms (Inside-ROI, Outside-ROI, Registers), Inside-ROI vs
      Outside-ROI canvas token L2 norms ||C_t(u)||_2, and fraction of spatial write update energy
      leaking Outside-ROI vs step k / t.

  Part 2 — Low-Overhead Internal Precision-Damped Write Scaling:
    - Injects zero-parameter internal write residual scaling directly inside CanViT's write path
      using fused `torch.addcmul(canvas, delta, gate)` with a preallocated [B, N, 1] gate buffer
      (zero torch.cat, zero [B, N, D] extra copies/casts).
    - Compares:
        * raw:                  unmodified CanViT-B baseline (verified 0.000000 pp parity)
        * int_write_b000:       internal Write-0/1/2 precision-damped (inside=alpha_prec, outside=0.0, reg=alpha_reg)
        * int_write_b010:       internal Write-0/1/2 precision-damped (inside=alpha_prec, outside=0.10, reg=alpha_reg)
        * int_write_unit_b010:  internal Write-0/1/2 unit-inside damped (inside=1.0, outside=0.10, reg=s^2; zero precision state)
        * ext_prec_b010_lerp:   zero-copy external `torch.lerp` post-step prec_res_b010 (isolates engineering speedup vs internal Read-1/2 coupling)
    - Evaluates Repeat-Crop Inside & Outside ROI mIoU (k=0..16), full 2,000-img EG-C2F & C2F (T=1..21),
      AND real Blackwell B=32 & B=1 CUDA Event ms/img + 50 Hz NVML Joules/img overhead (target < 1.5%).

  Part 3 — Honest Strict No-Revisit ADE20K Where-to-Look Ceiling:
    - Reuses the EXACT SAME 200 stratified image indices from cycle1_5_d3_ade20k_where_oracle.json (s512_c32).
    - Runs STRICT NO-REVISIT (0.0% tile revisit rate) Oracle-CE and Oracle-mIoU over quadtree_20 and
      multiscale_58 (T=1..8), comparing directly against Cycle 1.5 D3a's revisit-allowed Oracles.
    - Evaluates 3 zero-training, strictly causal, strictly no-revisit cross-scale uncertainty /
      epistemic disagreement policies (cs_entropy_mean, cs_resgap_entropy, cs_spatial_jsd_resgap)
      against F-IID, C2F, EG-C2F, and the Strict No-Revisit Oracles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from canvit_pytorch import CanViTForSemanticSegmentation
from canvit_pytorch.benchmarks import ade20k
from canvit_pytorch.benchmarks.ade20k.classes import IGNORE_LABEL, NUM_CLASSES
from canvit_pytorch.episode import take_glimpse
from canvit_pytorch.evaluate.config import EpisodeConfig
from canvit_pytorch.hub import repos
from canvit_pytorch.model.canvit import CanViT, CanViTOutput, RecurrentState, grid_coords, viewpoint_grid_coords
from canvit_pytorch.model.rope import compute_2d_rope, make_rope_periods
from canvit_pytorch.policies import POLICIES, PolicyName, make_policy
from canvit_pytorch.policies.quadtree import quadtree_level
from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint


NUM_GLIMPSES = 21
REPEAT_KS = [0, 1, 2, 4, 8, 16]
PROFILE_TS = [1, 4, 8, 16, 21]
PART2_VARIANTS = [
    "raw",
    "int_write_b000",
    "int_write_b010",
    "int_write_unit_b010",
    "ext_prec_b010_lerp",
]
STRESS_CONFIGS = [
    ("from_T1_full", "identical_fine_crop"),
    ("from_T4_c2f", "single_quadrant_distinct"),
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def upsample_logits(logits: Tensor, *, size_px: int) -> Tensor:
    if logits.shape[-2:] != (size_px, size_px):
        return F.interpolate(logits.float(), size=(size_px, size_px), mode="bilinear", align_corners=False)
    return logits.float()


def predicted_labels(logits: Tensor, *, size_px: int) -> Tensor:
    return upsample_logits(logits, size_px=size_px).argmax(dim=1)


def per_image_inter_union(
    preds: Tensor,
    labels: Tensor,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_label: int = IGNORE_LABEL,
) -> tuple[Tensor, Tensor]:
    bsz = preds.shape[0]
    valid = labels != ignore_label
    preds_flat = preds.reshape(bsz, -1)
    labels_flat = labels.reshape(bsz, -1)
    valid_flat = valid.reshape(bsz, -1)

    inter = torch.zeros((bsz, num_classes), dtype=torch.int64, device=preds.device)
    union = torch.zeros((bsz, num_classes), dtype=torch.int64, device=preds.device)
    for b in range(bsz):
        v = valid_flat[b]
        p = preds_flat[b][v]
        g = labels_flat[b][v]
        match = p == g
        inter[b] = torch.bincount(g[match], minlength=num_classes)
        pred_cnt = torch.bincount(p, minlength=num_classes)
        gt_cnt = torch.bincount(g, minlength=num_classes)
        union[b] = pred_cnt + gt_cnt - inter[b]
    return inter, union


def miou_from_inter_union(inter: Tensor, union: Tensor) -> Tensor:
    present = union > 0
    iou = torch.where(present, inter.float() / union.clamp(min=1).float(), torch.zeros_like(inter, dtype=torch.float32))
    counts = present.sum(dim=1).clamp(min=1).float()
    return iou.sum(dim=1) / counts


def valid_pixel_ce_per_image(
    logits_up: Tensor,
    labels: Tensor,
    *,
    ignore_label: int = IGNORE_LABEL,
) -> Tensor:
    per_px = F.cross_entropy(logits_up, labels, ignore_index=ignore_label, reduction="none")
    valid = (labels != ignore_label).float()
    denom = valid.sum(dim=(1, 2)).clamp(min=1.0)
    return (per_px * valid).sum(dim=(1, 2)) / denom


# ---------------------------------------------------------------------------
# NVML 50 Hz Power Monitor (exact parity with Cycle 1 / Exp 2A)
# ---------------------------------------------------------------------------

class NVMLPowerMonitor:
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
            "num_samples": int(len(ws)),
        }


# ---------------------------------------------------------------------------
# Stress Viewpoints (exact parity with Cycle 1.5 D2 / Exp 2A)
# ---------------------------------------------------------------------------

def make_stress_viewpoints(
    mode: str, *, batch_size: int, max_k: int, device: torch.device
) -> tuple[list[Viewpoint], tuple[int, int, int, int]]:
    if mode == "identical_fine_crop":
        vp = Viewpoint(
            centers=torch.tensor([[-0.75, -0.75]], device=device, dtype=torch.float32).expand(batch_size, -1),
            scales=torch.full((batch_size,), 0.25, device=device, dtype=torch.float32),
        )
        return [vp] * max_k, (0, 0, 1, 1)
    elif mode == "single_quadrant_distinct":
        grid_vals = np.linspace(-0.75, -0.25, 4)
        coords = [(float(r), float(c)) for r in grid_vals for c in grid_vals]
        vps = [
            Viewpoint(
                centers=torch.tensor([[r, c]], device=device, dtype=torch.float32).expand(batch_size, -1),
                scales=torch.full((batch_size,), 0.25, device=device, dtype=torch.float32),
            )
            for (r, c) in coords[:max_k]
        ]
        return vps, (0, 0, 2, 2)
    else:
        raise ValueError(mode)


# ---------------------------------------------------------------------------
# Part 1: Internal Write-0/1/2 Residual & Canvas Norm Anatomy
# ---------------------------------------------------------------------------

class WriteAnatomyCollector:
    """Hooks CanViT's canvas_writes[0..L-1] to measure per-layer residual norms,
    canvas token norms, and fraction of spatial write energy leaking Outside-ROI."""

    def __init__(self, canvit: CanViT, *, num_steps: int, canvas_grid_size: int, device: torch.device) -> None:
        self.canvit = canvit
        self.n_writes = len(canvit.canvas_writes)
        self.n_reg = canvit.config.num_canvas_registers
        self.G = canvas_grid_size
        self.num_steps = num_steps
        self.device = device

        coords = grid_coords(size=canvas_grid_size, device=device)  # [G, G, 2]
        self.cell_r_flat = coords[:, :, 0].reshape(1, -1)  # [1, G*G]
        self.cell_c_flat = coords[:, :, 1].reshape(1, -1)  # [1, G*G]

        self._cur_step: int = -1
        self._cur_roi_flat: Tensor | None = None  # [B, G*G] bool
        self._handles: list[Any] = []

        # Accumulators: [step][layer_idx] -> sums
        self.stats: list[list[dict[str, float]]] = [
            [
                {
                    "res_l2_in_sum": 0.0,
                    "res_l2_out_sum": 0.0,
                    "res_l2_reg_sum": 0.0,
                    "res_sq_in_sum": 0.0,
                    "res_sq_out_sum": 0.0,
                    "canvas_after_l2_in_sum": 0.0,
                    "canvas_after_l2_out_sum": 0.0,
                    "canvas_after_l2_reg_sum": 0.0,
                    "n_in_imgs": 0.0,
                    "n_out_imgs": 0.0,
                    "n_imgs": 0.0,
                }
                for _ in range(self.n_writes)
            ]
            for _ in range(num_steps)
        ]

    def attach(self) -> None:
        for layer_idx, write_mod in enumerate(self.canvit.canvas_writes):
            def _make_hook(l_idx: int):
                def _hook(_mod: Any, _args: Any, kwargs: dict[str, Any], output: Tensor) -> None:
                    if self._cur_step < 0 or self._cur_roi_flat is None:
                        return
                    st = self.stats[self._cur_step][l_idx]
                    query = kwargs["query"]  # [B, n_reg + G*G, D]
                    delta = output           # [B, n_reg + G*G, D]
                    canvas_after = query + delta
                    bsz = delta.shape[0]
                    n_reg = self.n_reg

                    # Token-wise L2 norms in float32
                    d_norm = delta.float().norm(dim=-1)          # [B, N]
                    c_norm = canvas_after.float().norm(dim=-1)   # [B, N]

                    d_reg = d_norm[:, :n_reg]
                    c_reg = c_norm[:, :n_reg]
                    d_sp = d_norm[:, n_reg:]     # [B, G*G]
                    c_sp = c_norm[:, n_reg:]     # [B, G*G]
                    d_sp_sq = d_sp * d_sp        # [B, G*G]

                    roi = self._cur_roi_flat     # [B, G*G] bool
                    roi_f = roi.float()
                    out_f = (~roi).float()
                    in_cnt = roi_f.sum(dim=1)    # [B]
                    out_cnt = out_f.sum(dim=1)   # [B]

                    st["res_l2_reg_sum"] += float(d_reg.mean(dim=1).sum().item())
                    st["canvas_after_l2_reg_sum"] += float(c_reg.mean(dim=1).sum().item())
                    st["n_imgs"] += float(bsz)

                    has_in = in_cnt > 0
                    if bool(has_in.any().item()):
                        in_mean_d = (d_sp * roi_f).sum(dim=1)[has_in] / in_cnt[has_in]
                        in_mean_c = (c_sp * roi_f).sum(dim=1)[has_in] / in_cnt[has_in]
                        st["res_l2_in_sum"] += float(in_mean_d.sum().item())
                        st["canvas_after_l2_in_sum"] += float(in_mean_c.sum().item())
                        st["n_in_imgs"] += float(has_in.sum().item())

                    has_out = out_cnt > 0
                    if bool(has_out.any().item()):
                        out_mean_d = (d_sp * out_f).sum(dim=1)[has_out] / out_cnt[has_out]
                        out_mean_c = (c_sp * out_f).sum(dim=1)[has_out] / out_cnt[has_out]
                        st["res_l2_out_sum"] += float(out_mean_d.sum().item())
                        st["canvas_after_l2_out_sum"] += float(out_mean_c.sum().item())
                        st["n_out_imgs"] += float(has_out.sum().item())

                    st["res_sq_in_sum"] += float((d_sp_sq * roi_f).sum().item())
                    st["res_sq_out_sum"] += float((d_sp_sq * out_f).sum().item())
                return _hook

            self._handles.append(write_mod.register_forward_hook(_make_hook(layer_idx), with_kwargs=True))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def set_step(self, step_idx: int, viewpoint: Viewpoint) -> None:
        self._cur_step = step_idx
        c_r = viewpoint.centers[:, 0].view(-1, 1)
        c_c = viewpoint.centers[:, 1].view(-1, 1)
        sc = viewpoint.scales.view(-1, 1)
        self._cur_roi_flat = ((self.cell_r_flat - c_r).abs() <= sc + 1e-6) & (
            (self.cell_c_flat - c_c).abs() <= sc + 1e-6
        )

    def set_step_fixed_mask(self, step_idx: int, roi_flat: Tensor) -> None:
        self._cur_step = step_idx
        self._cur_roi_flat = roi_flat

    def summarize(self, step_labels: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s_idx, label in enumerate(step_labels):
            layers_out: dict[str, Any] = {}
            for l_idx in range(self.n_writes):
                st = self.stats[s_idx][l_idx]
                n_img = max(st["n_imgs"], 1.0)
                n_in = st["n_in_imgs"]
                n_out = st["n_out_imgs"]
                res_in = st["res_l2_in_sum"] / n_in if n_in > 0 else None
                res_out = st["res_l2_out_sum"] / n_out if n_out > 0 else None
                can_in = st["canvas_after_l2_in_sum"] / n_in if n_in > 0 else None
                can_out = st["canvas_after_l2_out_sum"] / n_out if n_out > 0 else None
                tot_sq = st["res_sq_in_sum"] + st["res_sq_out_sum"]
                out_energy_frac = (st["res_sq_out_sum"] / tot_sq) if tot_sq > 0 else None
                per_tok_ratio = (res_out / res_in) if (res_in is not None and res_out is not None and res_in > 0) else None
                layers_out[f"write_{l_idx}"] = {
                    "block_index": int(self.canvit.write_after_blocks[l_idx]),
                    "res_l2_in": round(res_in, 4) if res_in is not None else None,
                    "res_l2_out": round(res_out, 4) if res_out is not None else None,
                    "res_l2_reg": round(st["res_l2_reg_sum"] / n_img, 4),
                    "out_energy_frac": round(out_energy_frac, 6) if out_energy_frac is not None else None,
                    "out_to_in_per_token_norm_ratio": round(per_tok_ratio, 4) if per_tok_ratio is not None else None,
                    "canvas_after_l2_in": round(can_in, 4) if can_in is not None else None,
                    "canvas_after_l2_out": round(can_out, 4) if can_out is not None else None,
                    "canvas_after_l2_reg": round(st["canvas_after_l2_reg_sum"] / n_img, 4),
                }
            out[label] = layers_out
        return out


@torch.inference_mode()
def run_part1_write_anatomy(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    canvas_grid_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Run Part 1 Write-0/1/2 anatomy for Repeat-Crop (k=0..16) and EG-C2F (T=1..21)."""
    canvit = seg.canvit
    arch_info = {
        "num_blocks": len(canvit.backbone.blocks),
        "rw_stride": canvit.config.rw_stride,
        "read_after_blocks": list(canvit.read_after_blocks),
        "write_after_blocks": list(canvit.write_after_blocks),
        "num_writes": len(canvit.canvas_writes),
        "num_canvas_registers": canvit.config.num_canvas_registers,
        "canvas_dim": canvit.canvas_dim,
        "backbone_dim": canvit.backbone_dim,
        "write_class": type(canvit.canvas_writes[0]).__name__,
    }

    # --- 1A. Repeat-Crop Anatomy (from_T1_full__identical_fine_crop, k=0..16) ---
    set_seed(seed)
    max_k = 16
    rc_collector = WriteAnatomyCollector(canvit, num_steps=max_k + 1, canvas_grid_size=canvas_grid_size, device=device)
    rc_collector.attach()

    # Fixed ROI mask matching top-left s=0.25 tile
    roi_g = canvas_grid_size // 4
    grid_roi = torch.zeros((1, canvas_grid_size, canvas_grid_size), dtype=torch.bool, device=device)
    grid_roi[:, :roi_g, :roi_g] = True
    grid_roi_flat_1 = grid_roi.reshape(1, -1)

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, _ in tqdm(loader, desc=f"Part1 Repeat-Crop Anatomy c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            roi_flat = grid_roi_flat_1.expand(bsz, -1)
            state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)

            # k=0: T=1 full scene (measure relative to the same top-left ROI box so k=0..16 norms are directly comparable!)
            vp0 = Viewpoint.full_scene(batch_size=bsz, device=device)
            rc_collector.set_step_fixed_mask(0, roi_flat)
            state = take_glimpse(
                canvit=canvit, images=images, state=state, viewpoint=vp0,
                glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
            ).state

            stress_vps, _ = make_stress_viewpoints("identical_fine_crop", batch_size=bsz, max_k=max_k, device=device)
            for k in range(1, max_k + 1):
                rc_collector.set_step_fixed_mask(k, roi_flat)
                state = take_glimpse(
                    canvit=canvit, images=images, state=state, viewpoint=stress_vps[k - 1],
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                ).state
    torch.cuda.synchronize()
    rc_wall = time.perf_counter() - t0
    rc_collector.detach()
    rc_summary = rc_collector.summarize([f"k{k}" for k in range(max_k + 1)])

    # --- 1B. EG-C2F Anatomy (T=1..21, full 2,000 images) ---
    set_seed(seed)
    eg_collector = WriteAnatomyCollector(canvit, num_steps=NUM_GLIMPSES, canvas_grid_size=canvas_grid_size, device=device)
    eg_collector.attach()

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, _ in tqdm(loader, desc=f"Part1 EG-C2F Anatomy c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            policy = make_policy(
                "entropy_coarse_to_fine",
                batch_size=bsz,
                device=device,
                num_glimpses=NUM_GLIMPSES,
                canvas_grid_size=canvas_grid_size,
                canvas_logits=seg.logits,
            )
            state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
            for t in range(NUM_GLIMPSES):
                vp = policy.step(t, state)
                eg_collector.set_step(t, vp)
                state = take_glimpse(
                    canvit=canvit, images=images, state=state, viewpoint=vp,
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                ).state
    torch.cuda.synchronize()
    eg_wall = time.perf_counter() - t0
    eg_collector.detach()
    eg_summary = eg_collector.summarize([f"T{t + 1}" for t in range(NUM_GLIMPSES)])

    # Compact headline metrics
    k0_out_norm = rc_summary["k0"]["write_2"]["canvas_after_l2_out"]
    k16_out_norm = rc_summary["k16"]["write_2"]["canvas_after_l2_out"]
    k0_in_norm = rc_summary["k0"]["write_2"]["canvas_after_l2_in"]
    k16_in_norm = rc_summary["k16"]["write_2"]["canvas_after_l2_in"]

    eg_fine_out_energy_by_layer = {}
    for l_idx in range(len(canvit.canvas_writes)):
        vals = [eg_summary[f"T{t}"][f"write_{l_idx}"]["out_energy_frac"] for t in range(6, 22)]
        ratios = [eg_summary[f"T{t}"][f"write_{l_idx}"]["out_to_in_per_token_norm_ratio"] for t in range(6, 22)]
        eg_fine_out_energy_by_layer[f"write_{l_idx}"] = {
            "mean_out_energy_frac_T6_to_T21": round(float(np.mean(vals)), 6),
            "mean_out_to_in_per_token_norm_ratio_T6_to_T21": round(float(np.mean(ratios)), 4),
        }

    return {
        "architecture": arch_info,
        "repeat_crop_identical_fine_wall_sec": round(rc_wall, 2),
        "repeat_crop_identical_fine": rc_summary,
        "eg_c2f_wall_sec": round(eg_wall, 2),
        "eg_c2f": eg_summary,
        "headline": {
            "repeat_crop_k0_to_k16_out_canvas_l2_ratio": round(k16_out_norm / max(k0_out_norm, 1e-8), 4),
            "repeat_crop_k0_to_k16_in_canvas_l2_ratio": round(k16_in_norm / max(k0_in_norm, 1e-8), 4),
            "repeat_crop_k1_out_energy_frac_by_write": {
                f"write_{l}": rc_summary["k1"][f"write_{l}"]["out_energy_frac"] for l in range(len(canvit.canvas_writes))
            },
            "repeat_crop_k16_out_energy_frac_by_write": {
                f"write_{l}": rc_summary["k16"][f"write_{l}"]["out_energy_frac"] for l in range(len(canvit.canvas_writes))
            },
            "eg_c2f_fine_steps_T6_to_T21_by_write": eg_fine_out_energy_by_layer,
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Low-Overhead Internal Precision-Damped Write Scaling
# ---------------------------------------------------------------------------

class FastWriteGateController:
    """Zero-parameter, zero-cat, preallocated-buffer spatial/precision write gate controller.

    Produces a [B, n_reg + G*G, 1] gate tensor matching canvas.dtype with minimal kernel overhead.
    """

    def __init__(
        self,
        *,
        variant: str,
        num_registers: int,
        canvas_grid_size: int,
        batch_size: int,
        device: torch.device,
        canvas_dtype: torch.dtype,
    ) -> None:
        self.variant = variant
        self.num_registers = num_registers
        self.G = canvas_grid_size
        self.N_sp = canvas_grid_size * canvas_grid_size
        self.B = batch_size
        self.device = device
        self.dtype = canvas_dtype

        coords = grid_coords(size=canvas_grid_size, device=device)  # [G, G, 2]
        self.cell_r_flat = coords[:, :, 0].reshape(1, self.N_sp, 1)  # [1, G*G, 1]
        self.cell_c_flat = coords[:, :, 1].reshape(1, self.N_sp, 1)  # [1, G*G, 1]

        self.beta = 0.0 if variant == "int_write_b000" else 0.10
        self.use_precision = variant in ("int_write_b000", "int_write_b010", "ext_prec_b010_lerp")
        self.is_internal = variant in ("int_write_b000", "int_write_b010", "int_write_unit_b010")

        self._zero_f32 = torch.zeros(1, 1, 1, device=device, dtype=torch.float32)
        self._one_dt = torch.ones(1, 1, 1, device=device, dtype=canvas_dtype)
        self._beta_dt = torch.full((1, 1, 1), self.beta, device=device, dtype=canvas_dtype)

        self._gate_buf = torch.empty((batch_size, num_registers + self.N_sp, 1), device=device, dtype=canvas_dtype)
        self.precision: Tensor | None = None
        self.reg_precision: Tensor | None = None

    def compute_gate(self, *, step_idx: int, viewpoint: Viewpoint) -> Tensor | None:
        """Return [B, n_reg + G*G, 1] gate tensor (or None at step_idx=0 / raw)."""
        if self.variant == "raw":
            return None

        bsz = viewpoint.scales.shape[0]
        if step_idx == 0:
            if self.use_precision:
                s2 = (viewpoint.scales * viewpoint.scales).view(bsz, 1, 1).float()
                self.precision = (1.0 / s2).expand(bsz, self.N_sp, 1).clone()
                self.reg_precision = s2.clone()
            return None

        c_r = viewpoint.centers[:, 0].view(bsz, 1, 1)
        c_c = viewpoint.centers[:, 1].view(bsz, 1, 1)
        sc = viewpoint.scales.view(bsz, 1, 1)
        roi_flat = ((self.cell_r_flat - c_r).abs() <= sc + 1e-6) & ((self.cell_c_flat - c_c).abs() <= sc + 1e-6)

        gate = self._gate_buf[:bsz]
        n_reg = self.num_registers
        s2 = (viewpoint.scales * viewpoint.scales).view(bsz, 1, 1).float()

        if self.use_precision:
            assert self.precision is not None and self.reg_precision is not None
            inv_s2 = 1.0 / s2
            w = torch.where(roi_flat, inv_s2, self._zero_f32)
            self.precision.add_(w)
            alpha_sp = (w / self.precision).to(self.dtype)
            if self.beta > 0.0:
                torch.where(roi_flat, alpha_sp, self._beta_dt, out=gate[:, n_reg:, :])
            else:
                gate[:, n_reg:, :].copy_(alpha_sp)
            self.reg_precision.add_(s2)
            gate[:, :n_reg, :].copy_((s2 / self.reg_precision).to(self.dtype))
        else:
            # int_write_unit_b010: zero precision state, inside=1.0, outside=beta, reg=s^2
            torch.where(roi_flat, self._one_dt, self._beta_dt, out=gate[:, n_reg:, :])
            gate[:, :n_reg, :].copy_(s2.to(self.dtype))

        return gate


def canvit_forward_with_write_gate(
    canvit: CanViT,
    *,
    glimpse: Tensor,
    state: RecurrentState,
    viewpoint: Viewpoint,
    write_gate: Tensor | None,
) -> CanViTOutput:
    """Exact CanViT.forward with a single fused `torch.addcmul(canvas, delta, write_gate)`
    replacing `canvas = canvas + delta` at every Write layer (zero extra [B, N, D] allocations)."""
    if write_gate is None:
        return canvit(glimpse=glimpse, state=state, viewpoint=viewpoint)

    B, _, height, width = glimpse.shape
    glimpse_grid = height // canvit.patch_size

    patches = canvit.backbone.patch_embed(glimpse)
    prefix = [state.recurrent_cls, canvit.backbone_registers.expand(B, -1, -1)]
    if canvit.vpe is not None:
        prefix.insert(0, canvit.vpe(viewpoint).unsqueeze(1).to(patches.dtype))
    n_prefix = sum(t.shape[1] for t in prefix)
    tokens = torch.cat([*prefix, patches], dim=1)

    spec = canvit.backbone.spec
    backbone_periods = make_rope_periods(head_dim=spec.head_dim, base=spec.rope_base, device=glimpse.device)
    canvas_periods = make_rope_periods(head_dim=canvit.config.canvas_head_dim, base=spec.rope_base, device=glimpse.device)
    glimpse_positions = viewpoint_grid_coords(viewpoint, size=glimpse_grid).flatten(1, 2)
    glimpse_rope = compute_2d_rope(positions=glimpse_positions, periods=backbone_periods)
    glimpse_rope_canvas = compute_2d_rope(positions=glimpse_positions, periods=canvas_periods)

    canvas = state.canvas
    canvas_grid = math.isqrt(canvas.shape[1] - canvit.config.num_canvas_registers)
    canvas_positions = grid_coords(size=canvas_grid, device=canvas.device).flatten(0, 1).unsqueeze(0).expand(B, -1, -1)
    canvas_rope = compute_2d_rope(positions=canvas_positions, periods=canvas_periods)

    read_after_block = dict(zip(canvit.read_after_blocks, canvit.canvas_reads))
    write_after_block = dict(zip(canvit.write_after_blocks, canvit.canvas_writes))
    for i, block in enumerate(canvit.backbone.blocks):
        tokens = block(tokens, glimpse_rope)
        if (read := read_after_block.get(i)) is not None:
            tokens = tokens + read(query=tokens, kv=canvas, query_rope=glimpse_rope_canvas, kv_rope=canvas_rope)
        if (write := write_after_block.get(i)) is not None:
            delta = write(query=canvas, kv=tokens, query_rope=canvas_rope, kv_rope=glimpse_rope_canvas)
            canvas = torch.addcmul(canvas, delta, write_gate)

    cls_index = 1 if canvit.vpe is not None else 0
    return CanViTOutput(
        state=RecurrentState(canvas=canvas, recurrent_cls=tokens[:, cls_index : cls_index + 1].contiguous()),
        glimpse_patches=tokens[:, n_prefix:].contiguous(),
        vpe=tokens[:, 0] if canvit.vpe is not None else None,
    )


def step_canvit_variant(
    *,
    canvit: CanViT,
    images: Tensor,
    state: RecurrentState,
    viewpoint: Viewpoint,
    step_idx: int,
    controller: FastWriteGateController,
    glimpse_size_px: int = repos.RELEASED_GLIMPSE_SIZE_PX,
) -> RecurrentState:
    """Execute one glimpse step for any Part 2 variant."""
    if controller.variant == "raw":
        return take_glimpse(
            canvit=canvit, images=images, state=state, viewpoint=viewpoint, glimpse_size_px=glimpse_size_px,
        ).state

    gate = controller.compute_gate(step_idx=step_idx, viewpoint=viewpoint)
    if controller.is_internal:
        glimpse = sample_at_viewpoint(spatial=images, viewpoint=viewpoint, glimpse_size_px=glimpse_size_px)
        return canvit_forward_with_write_gate(
            canvit, glimpse=glimpse, state=state, viewpoint=viewpoint, write_gate=gate,
        ).state
    else:
        # ext_prec_b010_lerp: unmodified take_glimpse + single fused torch.lerp
        raw_state = take_glimpse(
            canvit=canvit, images=images, state=state, viewpoint=viewpoint, glimpse_size_px=glimpse_size_px,
        ).state
        if gate is None:
            return raw_state
        new_canvas = torch.lerp(state.canvas, raw_state.canvas, gate)
        return RecurrentState(canvas=new_canvas, recurrent_cls=raw_state.recurrent_cls)


@torch.inference_mode()
def run_part2_repeat_crop(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    variant: str,
    start_mode: str,
    crop_mode: str,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    canvit = seg.canvit
    n_reg = canvit.config.num_canvas_registers
    max_k = max(REPEAT_KS)
    k_set = set(REPEAT_KS)

    _, _, bq, rq = make_stress_viewpoints(crop_mode, batch_size=1, max_k=max_k, device=device)[1]
    roi_px_h = scene_size_px * bq // 4
    roi_px_w = scene_size_px * rq // 4
    roi_g_h = canvas_grid_size * bq // 4
    roi_g_w = canvas_grid_size * rq // 4

    px_roi_mask = torch.zeros((1, scene_size_px, scene_size_px), dtype=torch.bool, device=device)
    px_roi_mask[:, :roi_px_h, :roi_px_w] = True
    grid_roi_mask = torch.zeros((1, canvas_grid_size, canvas_grid_size), dtype=torch.bool, device=device)
    grid_roi_mask[:, :roi_g_h, :roi_g_w] = True

    out_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS}
    in_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS}
    full_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS}
    feat_acc = {k: {"out_cos": 0.0, "out_rel_l2": 0.0, "in_cos": 0.0, "in_rel_l2": 0.0, "n": 0} for k in REPEAT_KS}

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"P2 Stress {variant} {start_mode}/{crop_mode} c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
            ctrl = FastWriteGateController(
                variant=variant,
                num_registers=n_reg,
                canvas_grid_size=canvas_grid_size,
                batch_size=bsz,
                device=device,
                canvas_dtype=state.canvas.dtype,
            )

            if start_mode == "from_T1_full":
                vp0 = Viewpoint.full_scene(batch_size=bsz, device=device)
                state = step_canvit_variant(
                    canvit=canvit, images=images, state=state, viewpoint=vp0, step_idx=0, controller=ctrl,
                )
                base_offset = 1
            elif start_mode == "from_T4_c2f":
                c2f_pol = make_policy(
                    "coarse_to_fine", batch_size=bsz, device=device, num_glimpses=4,
                    canvas_grid_size=canvas_grid_size, canvas_logits=None,
                )
                for t in range(4):
                    vp = c2f_pol.step(t, state)
                    state = step_canvit_variant(
                        canvit=canvit, images=images, state=state, viewpoint=vp, step_idx=t, controller=ctrl,
                    )
                base_offset = 4
            else:
                raise ValueError(start_mode)

            ref_grid = canvit.canvas_patch_grid(state.canvas).float()
            out_mask_g = (~grid_roi_mask).expand(bsz, -1, -1)
            in_mask_g = grid_roi_mask.expand(bsz, -1, -1)
            ref_out = ref_grid[out_mask_g].view(bsz, -1, ref_grid.shape[-1])
            ref_in = ref_grid[in_mask_g].view(bsz, -1, ref_grid.shape[-1])
            ref_out_norm = ref_out.norm(dim=(1, 2)).clamp(min=1e-8)
            ref_in_norm = ref_in.norm(dim=(1, 2)).clamp(min=1e-8)

            out_labels = torch.where(~px_roi_mask, labels, torch.full_like(labels, IGNORE_LABEL))
            in_labels = torch.where(px_roi_mask, labels, torch.full_like(labels, IGNORE_LABEL))

            def record_step(k_val: int, st: RecurrentState) -> None:
                cur_grid = canvit.canvas_patch_grid(st.canvas).float()
                cur_out = cur_grid[out_mask_g].view(bsz, -1, cur_grid.shape[-1])
                cur_in = cur_grid[in_mask_g].view(bsz, -1, cur_grid.shape[-1])
                cos_out = F.cosine_similarity(cur_out, ref_out, dim=-1).mean(dim=-1)
                cos_in = F.cosine_similarity(cur_in, ref_in, dim=-1).mean(dim=-1)
                rel_out = (cur_out - ref_out).norm(dim=(1, 2)) / ref_out_norm
                rel_in = (cur_in - ref_in).norm(dim=(1, 2)) / ref_in_norm

                acc = feat_acc[k_val]
                acc["out_cos"] += float(cos_out.sum().item())
                acc["out_rel_l2"] += float(rel_out.sum().item())
                acc["in_cos"] += float(cos_in.sum().item())
                acc["in_rel_l2"] += float(rel_in.sum().item())
                acc["n"] += bsz

                preds = predicted_labels(seg.logits(st.canvas), size_px=scene_size_px)
                out_mious[k_val].update(preds, out_labels)
                in_mious[k_val].update(preds, in_labels)
                full_mious[k_val].update(preds, labels)

            record_step(0, state)
            stress_vps, _ = make_stress_viewpoints(crop_mode, batch_size=bsz, max_k=max_k, device=device)
            for step_i in range(1, max_k + 1):
                vp = stress_vps[step_i - 1]
                state = step_canvit_variant(
                    canvit=canvit, images=images, state=state, viewpoint=vp,
                    step_idx=base_offset + step_i - 1, controller=ctrl,
                )
                if step_i in k_set:
                    record_step(step_i, state)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    by_k: dict[str, Any] = {}
    base_out = 100.0 * float(out_mious[0].compute())
    base_in = 100.0 * float(in_mious[0].compute())
    base_full = 100.0 * float(full_mious[0].compute())

    for k in REPEAT_KS:
        acc = feat_acc[k]
        n = max(acc["n"], 1)
        om = 100.0 * float(out_mious[k].compute())
        im = 100.0 * float(in_mious[k].compute())
        fm = 100.0 * float(full_mious[k].compute())
        by_k[f"k{k}"] = {
            "outside_roi_feat_cos_sim": round(acc["out_cos"] / n, 6),
            "outside_roi_feat_rel_l2": round(acc["out_rel_l2"] / n, 6),
            "inside_roi_feat_cos_sim": round(acc["in_cos"] / n, 6),
            "inside_roi_feat_rel_l2": round(acc["in_rel_l2"] / n, 6),
            "outside_roi_miou_pct": round(om, 4),
            "outside_roi_delta_pp": round(om - base_out, 4),
            "inside_roi_miou_pct": round(im, 4),
            "inside_roi_delta_pp": round(im - base_in, 4),
            "full_image_miou_pct": round(fm, 4),
            "full_image_delta_pp": round(fm - base_full, 4),
        }

    out_deltas = [by_k[f"k{k}"]["outside_roi_delta_pp"] for k in REPEAT_KS if k > 0]
    return {
        "variant": variant,
        "start_mode": start_mode,
        "crop_mode": crop_mode,
        "wall_time_sec": round(wall_sec, 2),
        "max_outside_roi_drop_pp": round(min(out_deltas), 4),
        "max_abs_outside_roi_drift_pp": round(max(abs(d) for d in out_deltas), 4),
        "by_k": by_k,
    }


@torch.inference_mode()
def run_part2_policy(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    variant: str,
    policy_name: PolicyName,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    canvit = seg.canvit
    n_reg = canvit.config.num_canvas_registers
    mious = [ade20k.MeanIoU(device=device) for _ in range(NUM_GLIMPSES)]

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(
            loader, desc=f"P2 Policy {variant} {POLICIES[policy_name].paper_name} c{canvas_grid_size}", leave=False
        ):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            policy = make_policy(
                policy_name,
                batch_size=bsz,
                device=device,
                num_glimpses=NUM_GLIMPSES,
                canvas_grid_size=canvas_grid_size,
                canvas_logits=seg.logits,
            )
            state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
            ctrl = FastWriteGateController(
                variant=variant,
                num_registers=n_reg,
                canvas_grid_size=canvas_grid_size,
                batch_size=bsz,
                device=device,
                canvas_dtype=state.canvas.dtype,
            )
            for t in range(NUM_GLIMPSES):
                vp = policy.step(t, state)
                state = step_canvit_variant(
                    canvit=canvit, images=images, state=state, viewpoint=vp, step_idx=t, controller=ctrl,
                )
                preds = predicted_labels(seg.logits(state.canvas), size_px=scene_size_px)
                mious[t].update(preds, labels)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    curve = {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)}
    vals = [curve[f"T{t}"] for t in range(1, NUM_GLIMPSES + 1)]
    peak_idx = int(np.argmax(vals))
    return {
        "variant": variant,
        "policy": policy_name,
        "paper_name": POLICIES[policy_name].paper_name,
        "wall_time_sec": round(wall_sec, 2),
        "miou_by_T_pct": curve,
        "peak_miou_pct": vals[peak_idx],
        "peak_T": peak_idx + 1,
        "T16_to_T21_delta_pp": round(curve["T21"] - curve["T16"], 4),
        "peak_to_T21_delta_pp": round(curve["T21"] - vals[peak_idx], 4),
    }


@torch.inference_mode()
def profile_variant_hardware(
    seg: CanViTForSemanticSegmentation,
    sample_images: Tensor,
    *,
    variant: str,
    policy_name: PolicyName,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    min_measure_sec: float = 2.5,
    warmup_iters: int = 3,
) -> dict[str, Any]:
    bsz = sample_images.shape[0]
    canvit = seg.canvit
    n_reg = canvit.config.num_canvas_registers
    monitor = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
    init_dtype = canvit.init_canvas_patch.dtype
    ctrl = FastWriteGateController(
        variant=variant,
        num_registers=n_reg,
        canvas_grid_size=canvas_grid_size,
        batch_size=bsz,
        device=device,
        canvas_dtype=init_dtype,
    )
    results: dict[str, Any] = {}

    def run_once(num_glimpses: int) -> Tensor:
        policy = make_policy(
            policy_name,
            batch_size=bsz,
            device=device,
            num_glimpses=num_glimpses,
            canvas_grid_size=canvas_grid_size,
            canvas_logits=seg.logits,
        )
        state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
        for t in range(num_glimpses):
            vp = policy.step(t, state)
            state = step_canvit_variant(
                canvit=canvit, images=sample_images, state=state, viewpoint=vp, step_idx=t, controller=ctrl,
            )
        return predicted_labels(seg.logits(state.canvas), size_px=scene_size_px)

    for num_glimpses in PROFILE_TS:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(warmup_iters):
                _ = run_once(num_glimpses)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        iters = 0
        monitor.start()
        t_wall_start = time.perf_counter()
        start_evt.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            while True:
                _ = run_once(num_glimpses)
                iters += 1
                torch.cuda.synchronize()
                if (time.perf_counter() - t_wall_start) >= min_measure_sec and iters >= 5:
                    break
        end_evt.record()
        torch.cuda.synchronize()
        pwr = monitor.stop()

        cuda_ms = float(start_evt.elapsed_time(end_evt))
        total_images = iters * bsz
        ms_per_img = cuda_ms / total_images
        joules_per_img = pwr["energy_joules"] / total_images
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        results[f"T{num_glimpses}"] = {
            "batch_size": bsz,
            "iters": iters,
            "total_images": total_images,
            "ms_per_image": round(ms_per_img, 4),
            "images_per_sec": round(1000.0 / ms_per_img, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "avg_power_w": round(pwr["avg_power_w"], 2),
            "peak_power_w": round(pwr["peak_power_w"], 2),
            "joules_per_image": round(joules_per_img, 5),
            "measure_duration_sec": round(pwr["duration_sec"], 3),
            "nvml_samples": pwr["num_samples"],
        }
    return results


def compute_overhead_summary(raw_prof: dict[str, Any], var_prof: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lat_overheads = []
    eng_overheads = []
    for t in PROFILE_TS:
        tk = f"T{t}"
        r_ms = raw_prof[tk]["ms_per_image"]
        v_ms = var_prof[tk]["ms_per_image"]
        r_j = raw_prof[tk]["joules_per_image"]
        v_j = var_prof[tk]["joules_per_image"]
        lat_pct = 100.0 * (v_ms - r_ms) / max(r_ms, 1e-9)
        eng_pct = 100.0 * (v_j - r_j) / max(r_j, 1e-9)
        lat_overheads.append(lat_pct)
        eng_overheads.append(eng_pct)
        out[tk] = {
            "raw_ms_per_image": r_ms,
            "variant_ms_per_image": v_ms,
            "latency_overhead_pct": round(lat_pct, 3),
            "raw_joules_per_image": r_j,
            "variant_joules_per_image": v_j,
            "energy_overhead_pct": round(eng_pct, 3),
        }
    out["mean_latency_overhead_pct"] = round(float(np.mean(lat_overheads)), 3)
    out["max_latency_overhead_pct"] = round(float(np.max(lat_overheads)), 3)
    out["T21_latency_overhead_pct"] = out["T21"]["latency_overhead_pct"]
    out["mean_energy_overhead_pct"] = round(float(np.mean(eng_overheads)), 3)
    out["T21_energy_overhead_pct"] = out["T21"]["energy_overhead_pct"]
    return out


# ---------------------------------------------------------------------------
# Part 3: Honest Strict No-Revisit ADE20K Where-to-Look Ceiling (200 Stratified Images)
# ---------------------------------------------------------------------------

def build_candidate_pool(pool_name: Literal["multiscale_58", "quadtree_20"]) -> tuple[list[tuple[float, float, float]], dict[str, Any]]:
    candidates: list[tuple[float, float, float]] = []
    if pool_name == "quadtree_20":
        for level in (1, 2):
            for tile in quadtree_level(level):
                candidates.append((float(tile.row), float(tile.col), float(tile.scale)))
        meta = {
            "name": "quadtree_20",
            "description": "Exact C2F/EG-C2F Level-1 (2x2 at s=0.5) + Level-2 (4x4 at s=0.25) tiles, unlocked across scales, STRICT NO-REVISIT.",
            "num_candidates": len(candidates),
        }
    elif pool_name == "multiscale_58":
        s05_centers = [-0.5, 0.0, 0.5]
        for r in s05_centers:
            for c in s05_centers:
                candidates.append((r, c, 0.5))
        s025_centers = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
        for r in s025_centers:
            for c in s025_centers:
                candidates.append((r, c, 0.25))
        meta = {
            "name": "multiscale_58",
            "description": "Dense overlapping multiscale grid: 3x3 at s=0.5 (9) + 7x7 at s=0.25 (49), STRICT NO-REVISIT.",
            "num_candidates": len(candidates),
        }
    else:
        raise ValueError(pool_name)
    return candidates, meta


def precompute_candidate_masks(
    candidates: list[tuple[float, float, float]],
    *,
    canvas_grid_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Return bool masks [K, G, G] and resolution capacities kappa [K] = 1/s."""
    coords = grid_coords(size=canvas_grid_size, device=device)  # [G, G, 2]
    cell_r = coords[:, :, 0].unsqueeze(0)  # [1, G, G]
    cell_c = coords[:, :, 1].unsqueeze(0)  # [1, G, G]
    tab = torch.tensor(candidates, dtype=torch.float32, device=device)
    c_r = tab[:, 0].view(-1, 1, 1)
    c_c = tab[:, 1].view(-1, 1, 1)
    sc = tab[:, 2].view(-1, 1, 1)
    masks = ((cell_r - c_r).abs() <= sc + 1e-6) & ((cell_c - c_c).abs() <= sc + 1e-6)  # [K, G, G]
    kappas = (1.0 / tab[:, 2])  # [K]
    return masks, kappas


@torch.inference_mode()
def evaluate_baseline_subset(
    seg: CanViTForSemanticSegmentation,
    subset: Subset,
    *,
    policy_name: PolicyName,
    num_glimpses: int,
    canvas_grid_size: int,
    scene_size_px: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    deciles: list[int],
) -> dict[str, Any]:
    set_seed(seed)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    ep_cfg = EpisodeConfig(
        policy=policy_name,
        num_glimpses=num_glimpses,
        canvas_grid_size=canvas_grid_size,
        glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
    )
    n_imgs = len(subset)
    mious = [ade20k.MeanIoU(device=device) for _ in range(num_glimpses)]
    per_img_miou = np.zeros((n_imgs, num_glimpses), dtype=np.float64)
    per_img_ce = np.zeros((n_imgs, num_glimpses), dtype=np.float64)

    t0 = time.perf_counter()
    offset = 0
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"P3 Baseline {POLICIES[policy_name].paper_name}", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            steps = ep_cfg.rollout(canvit=seg.canvit, images=images, canvas_logits=seg.logits)
            for step in steps:
                logits_up = upsample_logits(seg.logits(step.state.canvas), size_px=scene_size_px)
                preds = logits_up.argmax(dim=1)
                mious[step.t].update(preds, labels)
                inter, union = per_image_inter_union(preds, labels)
                per_img_miou[offset : offset + bsz, step.t] = miou_from_inter_union(inter, union).cpu().numpy()
                per_img_ce[offset : offset + bsz, step.t] = valid_pixel_ce_per_image(logits_up, labels).cpu().numpy()
            offset += bsz

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    deciles_arr = np.array(deciles, dtype=np.int64)
    return {
        "policy": policy_name,
        "paper_name": POLICIES[policy_name].paper_name,
        "n_images": n_imgs,
        "wall_time_sec": round(wall_sec, 3),
        "dataset_miou_by_T_pct": {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)},
        "per_image_mean_miou_by_T_pct": {
            f"T{t + 1}": round(100.0 * float(per_img_miou[:, t].mean()), 4) for t in range(num_glimpses)
        },
        "mean_valid_ce_by_T": {f"T{t + 1}": round(float(per_img_ce[:, t].mean()), 5) for t in range(num_glimpses)},
        "per_decile_mean_miou_T4_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 3].mean()), 4) for d in range(10)
        },
        "per_decile_mean_miou_T8_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 7].mean()), 4) for d in range(10)
        },
    }


@torch.inference_mode()
def evaluate_strict_norevisit_oracle(
    seg: CanViTForSemanticSegmentation,
    subset: Subset,
    *,
    candidates: list[tuple[float, float, float]],
    pool_meta: dict[str, Any],
    objective: Literal["ce", "miou"],
    num_glimpses: int,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    deciles: list[int],
    eval_chunk_size: int = 16,
) -> dict[str, Any]:
    """1-Step Greedy Where-to-Look Oracle with STRICT NO-REVISIT (0.0% tile revisit rate)."""
    n_imgs = len(subset)
    n_cand = len(candidates)

    cand_table = torch.tensor(candidates, dtype=torch.float32, device=device)
    cand_vp = Viewpoint(centers=cand_table[:, :2].contiguous(), scales=cand_table[:, 2].contiguous())
    cand_scales_np = np.array([c[2] for c in candidates], dtype=np.float64)

    mious = [ade20k.MeanIoU(device=device) for _ in range(num_glimpses)]
    per_img_miou = np.zeros((n_imgs, num_glimpses), dtype=np.float64)
    per_img_ce = np.zeros((n_imgs, num_glimpses), dtype=np.float64)
    chosen_cand_indices = np.full((n_imgs, num_glimpses - 1), -1, dtype=np.int32)
    vp_full_single = Viewpoint.full_scene(batch_size=1, device=device)

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for img_i in tqdm(range(n_imgs), desc=f"P3 StrictNoRevisit Oracle-{objective.upper()} ({pool_meta['name']})", leave=False):
            image, label = subset[img_i]
            image = image.unsqueeze(0).to(device, non_blocking=True)
            label = label.unsqueeze(0).to(device, non_blocking=True)
            valid_mask = label[0] != IGNORE_LABEL
            label_valid = label[0][valid_mask]
            gt_cnt_single = torch.bincount(label_valid, minlength=NUM_CLASSES)

            state = seg.canvit.init_state(batch_size=1, canvas_grid_size=canvas_grid_size)
            state = take_glimpse(
                canvit=seg.canvit, images=image, state=state, viewpoint=vp_full_single,
                glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
            ).state
            logits0_up = upsample_logits(seg.logits(state.canvas), size_px=scene_size_px)
            preds0 = logits0_up.argmax(dim=1)
            mious[0].update(preds0, label)
            inter0, union0 = per_image_inter_union(preds0, label)
            per_img_miou[img_i, 0] = float(miou_from_inter_union(inter0, union0)[0].item())
            per_img_ce[img_i, 0] = float(valid_pixel_ce_per_image(logits0_up, label)[0].item())

            images_exp = image.expand(n_cand, -1, -1, -1)
            all_glimpses = sample_at_viewpoint(
                spatial=images_exp, viewpoint=cand_vp, glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
            )
            visited = torch.zeros(n_cand, dtype=torch.bool, device=device)

            for t in range(1, num_glimpses):
                # Only evaluate unvisited candidates (both faster AND guarantees strict 0% revisit!)
                avail_idx = torch.nonzero(~visited, as_tuple=False).squeeze(1)
                n_avail = int(avail_idx.shape[0])
                avail_vp = Viewpoint(
                    centers=cand_table[avail_idx, :2].contiguous(),
                    scales=cand_table[avail_idx, 2].contiguous(),
                )
                state_exp = RecurrentState(
                    canvas=state.canvas.expand(n_avail, -1, -1),
                    recurrent_cls=state.recurrent_cls.expand(n_avail, -1, -1),
                )
                cand_out = seg.canvit(glimpse=all_glimpses[avail_idx], state=state_exp, viewpoint=avail_vp)
                cand_canvas_logits = seg.logits(cand_out.state.canvas)

                cand_ce = torch.empty(n_avail, dtype=torch.float32, device=device)
                cand_miou = torch.empty(n_avail, dtype=torch.float32, device=device)

                for s0 in range(0, n_avail, eval_chunk_size):
                    s1 = min(s0 + eval_chunk_size, n_avail)
                    c_len = s1 - s0
                    logits_up = upsample_logits(cand_canvas_logits[s0:s1], size_px=scene_size_px)
                    label_rep = label.expand(c_len, -1, -1)
                    cand_ce[s0:s1] = valid_pixel_ce_per_image(logits_up, label_rep)
                    preds_chunk = logits_up.argmax(dim=1)
                    for local_k in range(c_len):
                        p_val = preds_chunk[local_k][valid_mask]
                        match = p_val == label_valid
                        inter_k = torch.bincount(label_valid[match], minlength=NUM_CLASSES)
                        pred_cnt_k = torch.bincount(p_val, minlength=NUM_CLASSES)
                        union_k = pred_cnt_k + gt_cnt_single - inter_k
                        present_k = union_k > 0
                        iou_k = torch.where(
                            present_k,
                            inter_k.float() / union_k.clamp(min=1).float(),
                            torch.zeros_like(inter_k, dtype=torch.float32),
                        )
                        cand_miou[s0 + local_k] = iou_k.sum() / present_k.sum().clamp(min=1).float()

                best_local = int(torch.argmin(cand_ce).item()) if objective == "ce" else int(torch.argmax(cand_miou).item())
                best_global = int(avail_idx[best_local].item())
                assert not bool(visited[best_global].item()), "Strict no-revisit violated!"
                visited[best_global] = True
                chosen_cand_indices[img_i, t - 1] = best_global

                state = RecurrentState(
                    canvas=cand_out.state.canvas[best_local : best_local + 1].contiguous(),
                    recurrent_cls=cand_out.state.recurrent_cls[best_local : best_local + 1].contiguous(),
                )
                best_logits_up = upsample_logits(cand_canvas_logits[best_local : best_local + 1], size_px=scene_size_px)
                mious[t].update(best_logits_up.argmax(dim=1), label)
                per_img_miou[img_i, t] = float(cand_miou[best_local].item())
                per_img_ce[img_i, t] = float(cand_ce[best_local].item())

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    deciles_arr = np.array(deciles, dtype=np.int64)

    scale_frac_by_T: dict[str, dict[str, float]] = {}
    revisit_rate_by_T: dict[str, float] = {}
    unique_scales = sorted(set(cand_scales_np.tolist()), reverse=True)
    for t_step in range(1, num_glimpses):
        picks = chosen_cand_indices[:, t_step - 1]
        picked_scales = cand_scales_np[picks]
        scale_frac_by_T[f"T{t_step + 1}"] = {
            f"s{sc:g}": round(100.0 * float(np.mean(picked_scales == sc)), 2) for sc in unique_scales
        }
        if t_step == 1:
            revisit_rate_by_T[f"T{t_step + 1}"] = 0.0
        else:
            prev_picks = chosen_cand_indices[:, : t_step - 1]
            revisited = np.any(prev_picks == picks[:, None], axis=1)
            revisit_rate_by_T[f"T{t_step + 1}"] = round(100.0 * float(np.mean(revisited)), 2)

    assert all(v == 0.0 for v in revisit_rate_by_T.values()), f"Revisit rate not 0%: {revisit_rate_by_T}"

    return {
        "oracle_name": f"StrictNoRevisit-Oracle-{objective.upper()}-{pool_meta['name']}",
        "objective": objective,
        "strict_no_revisit": True,
        "candidate_pool": pool_meta,
        "n_images": n_imgs,
        "wall_time_sec": round(wall_sec, 3),
        "dataset_miou_by_T_pct": {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)},
        "per_image_mean_miou_by_T_pct": {
            f"T{t + 1}": round(100.0 * float(per_img_miou[:, t].mean()), 4) for t in range(num_glimpses)
        },
        "mean_valid_ce_by_T": {f"T{t + 1}": round(float(per_img_ce[:, t].mean()), 5) for t in range(num_glimpses)},
        "per_decile_mean_miou_T4_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 3].mean()), 4) for d in range(10)
        },
        "per_decile_mean_miou_T8_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 7].mean()), 4) for d in range(10)
        },
        "scale_selection_pct_by_T": scale_frac_by_T,
        "revisit_rate_pct_by_T": revisit_rate_by_T,
    }


@torch.inference_mode()
def evaluate_zero_training_cross_scale_policy(
    seg: CanViTForSemanticSegmentation,
    subset: Subset,
    *,
    candidates: list[tuple[float, float, float]],
    pool_meta: dict[str, Any],
    policy_mode: Literal["cs_entropy_mean", "cs_resgap_entropy", "cs_spatial_jsd_resgap"],
    num_glimpses: int,
    canvas_grid_size: int,
    scene_size_px: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    deciles: list[int],
) -> dict[str, Any]:
    """Zero-training, strictly causal, strictly no-revisit cross-scale uncertainty / epistemic disagreement policy.

    Modes:
      - cs_entropy_mean:       Unlocked cross-scale mean spatial entropy H(P_t(u)) inside ROI R(a).
      - cs_resgap_entropy:     CMSI Primitive-2 acquisition: sum_{u in R(a)} H(P_t(u)) * max(0, kappa(a) - Pi_t(u))
                               normalized by |R(a)| (or total sum), where kappa(a) = 1/s_a.
      - cs_spatial_jsd_resgap: Cross-scale epistemic spatial disagreement (Jensen-Shannon divergence
                               between pixel posteriors P_t(u) and ROI-averaged posterior P_bar(R(a)),
                               i.e. spatial mutual information I(Y; U | U in R(a))), weighted by mean
                               resolution gap max(0, kappa(a) - Pi_t(u)).
    """
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    n_imgs = len(subset)
    n_cand = len(candidates)

    cand_table = torch.tensor(candidates, dtype=torch.float32, device=device)  # [K, 3]
    cand_masks, cand_kappas = precompute_candidate_masks(candidates, canvas_grid_size=canvas_grid_size, device=device)
    cand_masks_f = cand_masks.float()  # [K, G, G]
    cand_areas = cand_masks_f.sum(dim=(1, 2)).clamp(min=1.0)  # [K]
    cand_scales_np = np.array([c[2] for c in candidates], dtype=np.float64)

    mious = [ade20k.MeanIoU(device=device) for _ in range(num_glimpses)]
    per_img_miou = np.zeros((n_imgs, num_glimpses), dtype=np.float64)
    per_img_ce = np.zeros((n_imgs, num_glimpses), dtype=np.float64)
    chosen_cand_indices = np.full((n_imgs, num_glimpses - 1), -1, dtype=np.int32)

    t0 = time.perf_counter()
    offset = 0
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"P3 ZeroTrain {policy_mode} ({pool_meta['name']})", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            state = seg.canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
            visited = torch.zeros((bsz, n_cand), dtype=torch.bool, device=device)
            # Resolution frontier Pi_t(u) initialized at 1.0 after T=1 full scene
            pi_res = torch.ones((bsz, canvas_grid_size, canvas_grid_size), dtype=torch.float32, device=device)

            # T=1: full scene
            vp0 = Viewpoint.full_scene(batch_size=bsz, device=device)
            state = take_glimpse(
                canvit=seg.canvit, images=images, state=state, viewpoint=vp0,
                glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
            ).state

            for t in range(num_glimpses):
                canvas_logits = seg.logits(state.canvas).float()  # [B, C, G, G]
                logits_up = upsample_logits(canvas_logits, size_px=scene_size_px)
                preds = logits_up.argmax(dim=1)
                mious[t].update(preds, labels)
                inter, union = per_image_inter_union(preds, labels)
                per_img_miou[offset : offset + bsz, t] = miou_from_inter_union(inter, union).cpu().numpy()
                per_img_ce[offset : offset + bsz, t] = valid_pixel_ce_per_image(logits_up, labels).cpu().numpy()

                if t == num_glimpses - 1:
                    break

                # Compute causal acquisition score strictly from current state.canvas logits + pi_res
                probs = F.softmax(canvas_logits, dim=1)  # [B, C, G, G]
                ent = -(probs * probs.clamp(min=1e-8).log()).sum(dim=1)  # [B, G, G]

                if policy_mode == "cs_entropy_mean":
                    # [B, K]: mean spatial entropy inside candidate ROI
                    scores = torch.einsum("bhw,khw->bk", ent, cand_masks_f) / cand_areas.unsqueeze(0)
                elif policy_mode == "cs_resgap_entropy":
                    # CMSI integral: sum_{u in R(a)} H(P_t(u)) * max(0, kappa(a) - Pi_t(u))
                    # res_gap[b, k, h, w] = max(0, kappa[k] - pi_res[b, h, w]) * cand_masks_f[k, h, w]
                    res_gap = (cand_kappas.view(1, n_cand, 1, 1) - pi_res.unsqueeze(1)).clamp(min=0.0)
                    scores = (ent.unsqueeze(1) * res_gap * cand_masks_f.unsqueeze(0)).sum(dim=(2, 3))
                elif policy_mode == "cs_spatial_jsd_resgap":
                    # Spatial JSD = H(mean_{u in R(a)} P_t(u)) - mean_{u in R(a)} H(P_t(u))
                    # Weighted by total resolution gap sum_{u in R(a)} max(0, kappa(a) - Pi_t(u))
                    mean_probs = torch.einsum("bchw,khw->bkc", probs, cand_masks_f) / cand_areas.view(1, n_cand, 1)
                    h_mean_p = -(mean_probs * mean_probs.clamp(min=1e-8).log()).sum(dim=-1)  # [B, K]
                    mean_h = torch.einsum("bhw,khw->bk", ent, cand_masks_f) / cand_areas.unsqueeze(0)  # [B, K]
                    jsd = (h_mean_p - mean_h).clamp(min=0.0)  # [B, K]
                    res_gap_sum = (
                        (cand_kappas.view(1, n_cand, 1, 1) - pi_res.unsqueeze(1)).clamp(min=0.0) * cand_masks_f.unsqueeze(0)
                    ).sum(dim=(2, 3))  # [B, K]
                    scores = jsd * res_gap_sum
                else:
                    raise ValueError(policy_mode)

                scores = scores.masked_fill(visited, -1e9)
                chosen = scores.argmax(dim=1)  # [B]
                for b in range(bsz):
                    c_idx = int(chosen[b].item())
                    assert not bool(visited[b, c_idx].item()), "Strict no-revisit violated!"
                    visited[b, c_idx] = True
                    # Update resolution frontier Pi_t(u) = max(Pi_t(u), kappa(a)) inside R(a)
                    pi_res[b] = torch.where(
                        cand_masks[c_idx],
                        torch.maximum(pi_res[b], cand_kappas[c_idx]),
                        pi_res[b],
                    )
                chosen_cand_indices[offset : offset + bsz, t] = chosen.cpu().numpy()

                vp_next = Viewpoint(
                    centers=cand_table[chosen, :2].contiguous(),
                    scales=cand_table[chosen, 2].contiguous(),
                )
                state = take_glimpse(
                    canvit=seg.canvit, images=images, state=state, viewpoint=vp_next,
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                ).state

            offset += bsz

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    deciles_arr = np.array(deciles, dtype=np.int64)

    scale_frac_by_T: dict[str, dict[str, float]] = {}
    revisit_rate_by_T: dict[str, float] = {}
    unique_scales = sorted(set(cand_scales_np.tolist()), reverse=True)
    for t_step in range(1, num_glimpses):
        picks = chosen_cand_indices[:, t_step - 1]
        picked_scales = cand_scales_np[picks]
        scale_frac_by_T[f"T{t_step + 1}"] = {
            f"s{sc:g}": round(100.0 * float(np.mean(picked_scales == sc)), 2) for sc in unique_scales
        }
        if t_step == 1:
            revisit_rate_by_T[f"T{t_step + 1}"] = 0.0
        else:
            prev_picks = chosen_cand_indices[:, : t_step - 1]
            revisited = np.any(prev_picks == picks[:, None], axis=1)
            revisit_rate_by_T[f"T{t_step + 1}"] = round(100.0 * float(np.mean(revisited)), 2)

    assert all(v == 0.0 for v in revisit_rate_by_T.values())
    return {
        "policy_name": f"{policy_mode}_{pool_meta['name']}",
        "policy_mode": policy_mode,
        "strict_no_revisit": True,
        "causal_zero_training": True,
        "candidate_pool": pool_meta,
        "n_images": n_imgs,
        "wall_time_sec": round(wall_sec, 3),
        "dataset_miou_by_T_pct": {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)},
        "per_image_mean_miou_by_T_pct": {
            f"T{t + 1}": round(100.0 * float(per_img_miou[:, t].mean()), 4) for t in range(num_glimpses)
        },
        "mean_valid_ce_by_T": {f"T{t + 1}": round(float(per_img_ce[:, t].mean()), 5) for t in range(num_glimpses)},
        "per_decile_mean_miou_T4_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 3].mean()), 4) for d in range(10)
        },
        "per_decile_mean_miou_T8_pct": {
            f"D{d}": round(100.0 * float(per_img_miou[deciles_arr == d, 7].mean()), 4) for d in range(10)
        },
        "scale_selection_pct_by_T": scale_frac_by_T,
        "revisit_rate_pct_by_T": revisit_rate_by_T,
    }


def summarize_where_delta(
    res: dict[str, Any],
    eg_c2f: dict[str, Any],
    c2f: dict[str, Any],
    d3a_revisit_oracle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t_key in ("T4", "T8"):
        ds = res["dataset_miou_by_T_pct"][t_key]
        eg_ds = eg_c2f["dataset_miou_by_T_pct"][t_key]
        c2f_ds = c2f["dataset_miou_by_T_pct"][t_key]
        pi = res["per_image_mean_miou_by_T_pct"][t_key]
        eg_pi = eg_c2f["per_image_mean_miou_by_T_pct"][t_key]
        entry: dict[str, Any] = {
            "dataset_miou_pct": ds,
            "delta_vs_eg_c2f_pp": round(ds - eg_ds, 4),
            "delta_vs_c2f_pp": round(ds - c2f_ds, 4),
            "per_image_miou_pct": pi,
            "delta_per_image_vs_eg_c2f_pp": round(pi - eg_pi, 4),
        }
        if d3a_revisit_oracle is not None:
            d3a_ds = d3a_revisit_oracle["dataset_miou_by_T_pct"][t_key]
            entry["cycle1_5_d3a_revisit_allowed_dataset_miou_pct"] = d3a_ds
            entry["delta_strict_norevisit_vs_d3a_revisit_pp"] = round(ds - d3a_ds, 4)
        out[t_key] = entry
    return out


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ade20k-root", type=str, required=True)
    parser.add_argument("--d3a-json", type=str, required=True, help="Cycle 1.5 D3a JSON (exact 200 stratified indices)")
    parser.add_argument("--baseline-json", type=str, default=None, help="Cycle 1 baseline JSON for exact raw parity")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--scene-size", type=int, default=512)
    parser.add_argument("--canvas-grids", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["ADE20K_ROOT"] = args.ade20k_root
    device = torch.device("cuda")
    pynvml.nvmlInit()
    t_total = time.perf_counter()

    d3a_data = json.loads(Path(args.d3a_json).read_text(encoding="utf-8"))
    selected_indices: list[int] = list(d3a_data["stratification"]["selected_indices"])
    selected_deciles: list[int] = list(d3a_data["stratification"]["selected_deciles"])
    assert len(selected_indices) == 200 and len(set(selected_indices)) == 200
    indices_sha256 = hashlib.sha256(json.dumps(selected_indices).encode("utf-8")).hexdigest()

    baseline_data = None
    if args.baseline_json and Path(args.baseline_json).exists():
        baseline_data = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))

    try:
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        idle_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0

        dataset = ade20k.validation_set(size_px=args.scene_size)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )
        sample_batch_imgs, _ = next(iter(loader))
        sample_batch_imgs = sample_batch_imgs.to(device)
        sample_single_img = sample_batch_imgs[:1].contiguous()

        payload: dict[str, Any] = {
            "metadata": {
                "diagnostic": "Cycle 2.5 Diag-C: CanViT Internal Write-0/1/2 Norm Anatomy, Low-Overhead Internal Damping & Honest Strict No-Revisit ADE20K Where Ceiling",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "host": platform.node(),
                "gpu_name": gpu_name,
                "compute_capability": f"{cap[0]}.{cap[1]}",
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "idle_power_w": round(idle_w, 2),
                "pretrained_repo": repos.FLAGSHIP,
                "scene_size_px": args.scene_size,
                "glimpse_size_px": repos.RELEASED_GLIMPSE_SIZE_PX,
                "n_val_images": len(dataset),
                "batch_size": args.batch_size,
                "precision": "bfloat16",
                "seed": args.seed,
                "part2_variants": PART2_VARIANTS,
                "d3a_indices_source": args.d3a_json,
                "d3a_indices_count": len(selected_indices),
                "d3a_indices_sha256": indices_sha256,
                "diag_c_targets": {
                    "b32_latency_overhead_target_lt_pct": 1.5,
                    "strict_no_revisit_rate_pct": 0.0,
                },
            },
            "part1_write_norm_anatomy": {},
            "part2_internal_write_damping": {},
            "part3_strict_norevisit_where_ceiling_s512_c32": {},
        }

        for grid in args.canvas_grids:
            cfg_key = f"s{args.scene_size}_c{grid}"
            probe_repo = repos.released_ade20k_probe("in21k", scene_size_px=args.scene_size, canvas_grid_size=grid)
            print(f"\n================ {cfg_key} (CanViT-B + {probe_repo}) ================", flush=True)
            seg = CanViTForSemanticSegmentation.from_pretrained_with_probe(
                pretrained_repo=repos.FLAGSHIP,
                probe_repo=probe_repo,
            ).to(device).eval()

            # ---------------------------------------------------------------
            # PART 1: Write-0/1/2 Residual & Canvas Norm Anatomy
            # ---------------------------------------------------------------
            print(f"[Part 1] Running Write-0/1/2 Norm Anatomy on {cfg_key}...", flush=True)
            p1 = run_part1_write_anatomy(seg, loader, canvas_grid_size=grid, device=device, seed=args.seed)
            payload["part1_write_norm_anatomy"][cfg_key] = p1
            print(
                f"  -> {cfg_key} Repeat-Crop k0->k16 Out-ROI norm ratio={p1['headline']['repeat_crop_k0_to_k16_out_canvas_l2_ratio']:.3f}x, "
                f"In-ROI ratio={p1['headline']['repeat_crop_k0_to_k16_in_canvas_l2_ratio']:.3f}x | "
                f"EG-C2F T6..21 Out-ROI write energy frac={p1['headline']['eg_c2f_fine_steps_T6_to_T21_by_write']}",
                flush=True,
            )

            # ---------------------------------------------------------------
            # PART 2: Low-Overhead Internal Precision-Damped Write Scaling
            # ---------------------------------------------------------------
            print(f"[Part 2] Running Internal Write Damping suite on {cfg_key}...", flush=True)
            p2: dict[str, Any] = {
                "probe_repo": probe_repo,
                "raw_parity_check": {},
                "policies": {},
                "repeat_crop_stress": {},
                "variant_summary": {},
                "hardware_profile": {"batch_32": {}, "batch_1": {}, "overhead_vs_raw": {"batch_32": {}, "batch_1": {}}},
            }

            for vname in PART2_VARIANTS:
                p2["policies"][vname] = {}
                pols_to_run: tuple[PolicyName, ...] = (
                    ("entropy_coarse_to_fine", "coarse_to_fine")
                    if vname in ("raw", "int_write_b010", "int_write_unit_b010", "ext_prec_b010_lerp")
                    else ("entropy_coarse_to_fine",)
                )
                for pname in pols_to_run:
                    paper_name = POLICIES[pname].paper_name
                    res_p = run_part2_policy(
                        seg, loader, variant=vname, policy_name=pname,
                        canvas_grid_size=grid, scene_size_px=args.scene_size, device=device, seed=args.seed,
                    )
                    p2["policies"][vname][paper_name] = res_p
                    print(
                        f"  [P2 Policy] {cfg_key} {vname:20s} {paper_name:6s}: "
                        f"T16={res_p['miou_by_T_pct']['T16']:.4f}% T21={res_p['miou_by_T_pct']['T21']:.4f}% "
                        f"(T16->21={res_p['T16_to_T21_delta_pp']:+.4f} pp, peak={res_p['peak_miou_pct']:.4f}%@T{res_p['peak_T']})",
                        flush=True,
                    )

                p2["repeat_crop_stress"][vname] = {}
                for smode, cmode in STRESS_CONFIGS:
                    skey = f"{smode}__{cmode}"
                    res_s = run_part2_repeat_crop(
                        seg, loader, variant=vname, start_mode=smode, crop_mode=cmode,
                        canvas_grid_size=grid, scene_size_px=args.scene_size, device=device, seed=args.seed,
                    )
                    p2["repeat_crop_stress"][vname][skey] = res_s
                    print(
                        f"  [P2 Stress] {cfg_key} {vname:20s} {skey}: "
                        f"max_out_drop={res_s['max_outside_roi_drop_pp']:+.4f} pp, "
                        f"k16_in={res_s['by_k']['k16']['inside_roi_miou_pct']:.4f}%, "
                        f"k16_out_cos={res_s['by_k']['k16']['outside_roi_feat_cos_sim']:.6f}",
                        flush=True,
                    )

            # Exact raw parity check vs Cycle 1 baseline JSON
            if baseline_data is not None and cfg_key in baseline_data.get("configurations", {}):
                ref_cfg = baseline_data["configurations"][cfg_key]
                max_diff = 0.0
                for paper_name in ("EG-C2F", "C2F"):
                    ref_curve = ref_cfg["policies"][paper_name]["miou_by_T_pct"]
                    cur_curve = p2["policies"]["raw"][paper_name]["miou_by_T_pct"]
                    for t in range(1, NUM_GLIMPSES + 1):
                        max_diff = max(max_diff, abs(cur_curve[f"T{t}"] - ref_curve[f"T{t}"]))
                p2["raw_parity_check"] = {
                    "baseline_json": args.baseline_json,
                    "max_abs_diff_pp": round(max_diff, 6),
                    "exact_parity_passed": max_diff <= 1e-4,
                }
                print(f"  [Parity] {cfg_key} raw max_abs_diff_pp={max_diff:.6f}", flush=True)

            # Variant summaries (including worst Inside-ROI delta vs raw)
            raw_stress = p2["repeat_crop_stress"]["raw"]
            raw_eg_t21 = p2["policies"]["raw"]["EG-C2F"]["miou_by_T_pct"]["T21"]
            for vname in PART2_VARIANTS:
                eg = p2["policies"][vname]["EG-C2F"]
                c2f_t21 = p2["policies"][vname]["C2F"]["miou_by_T_pct"]["T21"] if "C2F" in p2["policies"][vname] else None
                worst_out = min(
                    p2["repeat_crop_stress"][vname][f"{sm}__{cm}"]["max_outside_roi_drop_pp"]
                    for sm, cm in STRESS_CONFIGS
                )
                worst_in_vs_raw = 0.0
                for sm, cm in STRESS_CONFIGS:
                    skey = f"{sm}__{cm}"
                    for k in REPEAT_KS:
                        if k == 0:
                            continue
                        d_in = (
                            p2["repeat_crop_stress"][vname][skey]["by_k"][f"k{k}"]["inside_roi_miou_pct"]
                            - raw_stress[skey]["by_k"][f"k{k}"]["inside_roi_miou_pct"]
                        )
                        worst_in_vs_raw = min(worst_in_vs_raw, d_in)
                p2["variant_summary"][vname] = {
                    "eg_c2f_T21_miou_pct": eg["miou_by_T_pct"]["T21"],
                    "eg_c2f_T21_vs_raw_pp": round(eg["miou_by_T_pct"]["T21"] - raw_eg_t21, 4),
                    "eg_c2f_T16_to_T21_delta_pp": eg["T16_to_T21_delta_pp"],
                    "c2f_T21_miou_pct": c2f_t21,
                    "worst_outside_roi_drop_pp": round(worst_out, 4),
                    "worst_inside_roi_vs_raw_pp": round(worst_in_vs_raw, 4),
                }

            # Real Blackwell Hardware Profiling (B=32 and B=1, CUDA Events + 50 Hz NVML)
            print(f"[Part 2 HW] Profiling Blackwell B=32 & B=1 CUDA/NVML on {cfg_key}...", flush=True)
            for vname in PART2_VARIANTS:
                prof_32 = profile_variant_hardware(
                    seg, sample_batch_imgs, variant=vname, policy_name="entropy_coarse_to_fine",
                    canvas_grid_size=grid, scene_size_px=args.scene_size, device=device, min_measure_sec=2.5,
                )
                prof_1 = profile_variant_hardware(
                    seg, sample_single_img, variant=vname, policy_name="entropy_coarse_to_fine",
                    canvas_grid_size=grid, scene_size_px=args.scene_size, device=device, min_measure_sec=2.0,
                )
                p2["hardware_profile"]["batch_32"][vname] = prof_32
                p2["hardware_profile"]["batch_1"][vname] = prof_1

            raw_32 = p2["hardware_profile"]["batch_32"]["raw"]
            raw_1 = p2["hardware_profile"]["batch_1"]["raw"]
            for vname in PART2_VARIANTS:
                if vname == "raw":
                    continue
                ov32 = compute_overhead_summary(raw_32, p2["hardware_profile"]["batch_32"][vname])
                ov1 = compute_overhead_summary(raw_1, p2["hardware_profile"]["batch_1"][vname])
                p2["hardware_profile"]["overhead_vs_raw"]["batch_32"][vname] = ov32
                p2["hardware_profile"]["overhead_vs_raw"]["batch_1"][vname] = ov1
                print(
                    f"  [HW] {cfg_key} {vname:20s}: "
                    f"B=32 T21 lat={ov32['T21_latency_overhead_pct']:+.3f}% (mean={ov32['mean_latency_overhead_pct']:+.3f}%), "
                    f"eng={ov32['T21_energy_overhead_pct']:+.3f}% | "
                    f"B=1 T21 lat={ov1['T21_latency_overhead_pct']:+.3f}% (mean={ov1['mean_latency_overhead_pct']:+.3f}%)",
                    flush=True,
                )

            payload["part2_internal_write_damping"][cfg_key] = p2

            # ---------------------------------------------------------------
            # PART 3: Honest Strict No-Revisit ADE20K Where-to-Look Ceiling (s512_c32)
            # ---------------------------------------------------------------
            if grid == 32:
                print("\n[Part 3] Running Honest Strict No-Revisit ADE20K Where Ceiling on exact 200 D3a indices...", flush=True)
                subset = Subset(dataset, selected_indices)
                p3: dict[str, Any] = {
                    "indices_verification": {
                        "source_json": args.d3a_json,
                        "n_selected": len(selected_indices),
                        "indices_sha256": indices_sha256,
                        "selected_indices": selected_indices,
                        "selected_deciles": selected_deciles,
                    },
                    "baselines": {},
                    "baseline_parity_vs_d3a": {},
                    "strict_norevisit_oracles": {},
                    "zero_training_cross_scale_policies": {},
                    "comparisons_summary": {},
                }

                for pname in ("full_then_random", "coarse_to_fine", "entropy_coarse_to_fine"):
                    res_b = evaluate_baseline_subset(
                        seg, subset, policy_name=pname, num_glimpses=8,
                        canvas_grid_size=grid, scene_size_px=args.scene_size,
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        seed=args.seed, device=device, deciles=selected_deciles,
                    )
                    paper_name = POLICIES[pname].paper_name
                    p3["baselines"][paper_name] = res_b
                    ref_b = d3a_data["baselines"][paper_name]["dataset_miou_by_T_pct"]
                    max_b_diff = max(abs(res_b["dataset_miou_by_T_pct"][f"T{t}"] - ref_b[f"T{t}"]) for t in range(1, 9))
                    p3["baseline_parity_vs_d3a"][paper_name] = {
                        "max_abs_diff_pp": round(max_b_diff, 6),
                        "exact_parity_passed": max_b_diff <= 1e-4,
                    }
                    print(
                        f"  [P3 Baseline] {paper_name:6s}: T4={res_b['dataset_miou_by_T_pct']['T4']:.4f}% "
                        f"T8={res_b['dataset_miou_by_T_pct']['T8']:.4f}% (parity diff={max_b_diff:.6f} pp)",
                        flush=True,
                    )

                eg_b = p3["baselines"]["EG-C2F"]
                c2f_b = p3["baselines"]["C2F"]

                for pool_name in ("quadtree_20", "multiscale_58"):
                    candidates, pool_meta = build_candidate_pool(pool_name)  # type: ignore[arg-type]
                    for objective in ("ce", "miou"):
                        key = f"strict_norevisit_oracle_{objective}_{pool_name}"
                        d3a_key = f"oracle_{objective}_{pool_name}"
                        res_o = evaluate_strict_norevisit_oracle(
                            seg, subset, candidates=candidates, pool_meta=pool_meta,
                            objective=objective,  # type: ignore[arg-type]
                            num_glimpses=8, canvas_grid_size=grid, scene_size_px=args.scene_size,
                            device=device, deciles=selected_deciles, eval_chunk_size=16,
                        )
                        p3["strict_norevisit_oracles"][key] = res_o
                        comp = summarize_where_delta(res_o, eg_b, c2f_b, d3a_data["oracles"].get(d3a_key))
                        p3["comparisons_summary"][key] = comp
                        print(
                            f"  [P3 Oracle] {key:42s}: "
                            f"T4={comp['T4']['dataset_miou_pct']:.4f}% (ΔEG={comp['T4']['delta_vs_eg_c2f_pp']:+.4f} pp, "
                            f"vs D3a={comp['T4']['delta_strict_norevisit_vs_d3a_revisit_pp']:+.4f} pp) | "
                            f"T8={comp['T8']['dataset_miou_pct']:.4f}% (ΔEG={comp['T8']['delta_vs_eg_c2f_pp']:+.4f} pp, "
                            f"vs D3a={comp['T8']['delta_strict_norevisit_vs_d3a_revisit_pp']:+.4f} pp)",
                            flush=True,
                        )

                    for pmode in ("cs_entropy_mean", "cs_resgap_entropy", "cs_spatial_jsd_resgap"):
                        key = f"{pmode}_{pool_name}"
                        res_z = evaluate_zero_training_cross_scale_policy(
                            seg, subset, candidates=candidates, pool_meta=pool_meta,
                            policy_mode=pmode,  # type: ignore[arg-type]
                            num_glimpses=8, canvas_grid_size=grid, scene_size_px=args.scene_size,
                            batch_size=args.batch_size, num_workers=args.num_workers,
                            device=device, deciles=selected_deciles,
                        )
                        p3["zero_training_cross_scale_policies"][key] = res_z
                        comp = summarize_where_delta(res_z, eg_b, c2f_b)
                        p3["comparisons_summary"][key] = comp
                        print(
                            f"  [P3 ZeroTr] {key:42s}: "
                            f"T4={comp['T4']['dataset_miou_pct']:.4f}% (ΔEG={comp['T4']['delta_vs_eg_c2f_pp']:+.4f} pp) | "
                            f"T8={comp['T8']['dataset_miou_pct']:.4f}% (ΔEG={comp['T8']['delta_vs_eg_c2f_pp']:+.4f} pp)",
                            flush=True,
                        )

                payload["part3_strict_norevisit_where_ceiling_s512_c32"] = p3

            del seg
            torch.cuda.empty_cache()

        payload["metadata"]["total_wall_time_sec"] = round(time.perf_counter() - t_total, 2)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved Cycle 2.5 Diag-C results to {out_path} in {payload['metadata']['total_wall_time_sec']:.1f}s", flush=True)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
