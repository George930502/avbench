#!/usr/bin/env python3
"""Cycle 1.5 Diagnostic D2: EG-C2F Over-Glimpsing Degradation Anatomy (M1 vs M2).

Tests two competing mechanisms behind EG-C2F's late-step (T > 16) mIoU degradation
and gap vs C2F on ADE20K val (2,000 images, frozen CanViT-B, s512_c32 & s512_c64):
  - M1 (Policy Aleatoric Trap / Entropy Ordering): late glimpses target uninformative /
    irreducible-entropy or low-entropy regions and degrade local predictions.
  - M2 (Backbone Canvas Overwrite Drift): repeated fine-scale writes to CanViT's
    recurrent canvas cause Outside-ROI semantic drift / forgetting.

Components:
  1. Entropy-Decile Pixel Flip Matrix (T1->T8, T8->T16, T16->T21) for EG-C2F & C2F,
     plus Inside-ROI vs Outside-ROI T16->T21 breakdown and late-step spatial revisit /
     tile-entropy statistics.
  2. Coverage-Penalized & Entropy-Gated EG-C2F variants (+ Reverse-Entropy causal control)
     across T=1..21.
  3. Repeat-Crop Stress Test (from T=1 full view and from T=4 C2F):
     (a) identical fine crop (s=0.25) repeated k in {0,1,2,4,8,16} times;
     (b) k distinct fine crops (s=0.25) strictly inside one quadrant;
     measuring strictly Outside-ROI mIoU and Outside-ROI canvas feature drift.
  4. canvitb16-abl-no-vpe Repeat-Crop Stress Test (probe mIoU + feature drift on s512_c32;
     feature drift only on s512_c64 where no official probe exists).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from canvit_pytorch import CanViTForSemanticSegmentation
from canvit_pytorch.benchmarks import ade20k
from canvit_pytorch.benchmarks.ade20k.classes import IGNORE_LABEL, NUM_CLASSES
from canvit_pytorch.episode import run_episode, take_glimpse
from canvit_pytorch.evaluate.config import EpisodeConfig
from canvit_pytorch.hub import repos
from canvit_pytorch.model.canvit import CanViT, RecurrentState
from canvit_pytorch.model.pretraining import CanViTForPretraining
from canvit_pytorch.policies import POLICIES, PolicyName, make_policy
from canvit_pytorch.policies.entropy import CanvasLogits, predictive_entropy, tile_masks
from canvit_pytorch.policies.quadtree import levels_covering, quadtree_level
from canvit_pytorch.pretrain.ablations import ABLATIONS
from canvit_pytorch.viewpoint import Viewpoint, crop_box_px


NUM_GLIMPSES = 21
TRANSITIONS = [("T1_to_T8", 0, 7), ("T8_to_T16", 7, 15), ("T16_to_T21", 15, 20)]
REPEAT_KS = [0, 1, 2, 4, 8, 16]
N_HIST_BINS = 1000
MAX_ENTROPY_NATS = math.log(NUM_CLASSES)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def upsample_logits(logits: Tensor, *, size_px: int) -> Tensor:
    if logits.shape[-2:] != (size_px, size_px):
        return F.interpolate(logits.float(), size=(size_px, size_px), mode="bilinear", align_corners=False)
    return logits.float()


def predicted_labels(logits: Tensor, *, size_px: int) -> Tensor:
    return upsample_logits(logits, size_px=size_px).argmax(dim=1)


def pixel_entropy_chunked(logits: Tensor, *, size_px: int, chunk_size: int = 8) -> Tensor:
    """Compute exact per-pixel predictive entropy [B, size_px, size_px] in float32 with bounded VRAM."""
    outs: list[Tensor] = []
    for start in range(0, logits.shape[0], chunk_size):
        sub = upsample_logits(logits[start : start + chunk_size], size_px=size_px)
        log_p = F.log_softmax(sub, dim=1)
        ent = -(log_p.exp() * log_p).sum(dim=1)
        outs.append(ent)
    return torch.cat(outs, dim=0)


def build_box_mask_px(viewpoints: list[Viewpoint], *, size_px: int, device: torch.device) -> Tensor:
    """Boolean mask [B, size_px, size_px] True inside the union of viewpoints' crops."""
    bsz = viewpoints[0].centers.shape[0]
    mask = torch.zeros((bsz, size_px, size_px), dtype=torch.bool, device=device)
    for vp in viewpoints:
        boxes = crop_box_px(vp, image_size_px=size_px)  # [B, 4]: top, left, bottom, right
        top = boxes[:, 0].floor().long().clamp(0, size_px)
        left = boxes[:, 1].floor().long().clamp(0, size_px)
        bottom = boxes[:, 2].ceil().long().clamp(0, size_px)
        right = boxes[:, 3].ceil().long().clamp(0, size_px)
        for b in range(bsz):
            mask[b, top[b] : bottom[b], left[b] : right[b]] = True
    return mask


# ---------------------------------------------------------------------------
# Requirement 1: Entropy-Decile Pixel Flip Matrix & Late-Step Revisit Stats
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_req1_flip_and_revisit(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    policy_name: PolicyName,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    ep_cfg = EpisodeConfig(
        policy=policy_name,
        num_glimpses=NUM_GLIMPSES,
        canvas_grid_size=canvas_grid_size,
        glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
    )
    mious = [ade20k.MeanIoU(device=device) for _ in range(NUM_GLIMPSES)]

    # Fine-grained entropy histogram accumulators on GPU for exact global deciles
    hist_total = torch.zeros(N_HIST_BINS, dtype=torch.int64, device=device)
    hist_ent_sum = torch.zeros(N_HIST_BINS, dtype=torch.float64, device=device)
    trans_stats: dict[str, dict[str, Tensor]] = {}
    for tname, _, _ in TRANSITIONS:
        trans_stats[tname] = {
            "c2w": torch.zeros(N_HIST_BINS, dtype=torch.int64, device=device),
            "w2c": torch.zeros(N_HIST_BINS, dtype=torch.int64, device=device),
            "corr_a": torch.zeros(N_HIST_BINS, dtype=torch.int64, device=device),
            "corr_b": torch.zeros(N_HIST_BINS, dtype=torch.int64, device=device),
        }

    # Inside vs Outside T17..T21 ROI flip & mIoU breakdown for T16 -> T21
    roi_flips = {
        "inside_T17_21_roi": {"valid": 0, "c2w": 0, "w2c": 0, "corr_16": 0, "corr_21": 0},
        "outside_T17_21_roi": {"valid": 0, "c2w": 0, "w2c": 0, "corr_16": 0, "corr_21": 0},
    }
    miou_in_16 = ade20k.MeanIoU(device=device)
    miou_in_21 = ade20k.MeanIoU(device=device)
    miou_out_16 = ade20k.MeanIoU(device=device)
    miou_out_21 = ade20k.MeanIoU(device=device)

    # Spatial revisit & chosen-tile entropy statistics
    chosen_tile_ent_sum = np.zeros(NUM_GLIMPSES, dtype=np.float64)
    chosen_tile_ent_cnt = np.zeros(NUM_GLIMPSES, dtype=np.int64)
    exact_revisit_T16_21 = 0
    same_scale_overlap_sum_T16_21 = 0.0
    any_scale_overlap_sum_T16_21 = 0.0
    total_late_steps = 0
    # Quadrant visit counts during T=6..15 (early L2) vs T=16..21 (late L2)
    early_l2_quad_entropy_sum = 0.0
    late_l2_quad_entropy_sum = 0.0
    n_images_seen = 0

    cell_coords = torch.linspace(-1 + 1 / canvas_grid_size, 1 - 1 / canvas_grid_size, canvas_grid_size, device=device)
    rr, cc = torch.meshgrid(cell_coords, cell_coords, indexing="ij")  # [G, G]

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"Req1 {POLICIES[policy_name].paper_name} c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            n_images_seen += bsz
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            steps = ep_cfg.rollout(canvit=seg.canvit, images=images, canvas_logits=seg.logits)

            # Evaluate mIoU at all T and cache predictions at T1, T8, T16, T21
            key_preds: dict[int, Tensor] = {}
            prev_ent_grid: Tensor | None = None
            for step in steps:
                logits_grid = seg.logits(step.state.canvas)
                preds = predicted_labels(logits_grid, size_px=scene_size_px)
                mious[step.t].update(preds, labels)
                if step.t in (0, 7, 15, 20):
                    key_preds[step.t] = preds

                # Chosen-tile mean predictive entropy BEFORE taking step.t (using prev_ent_grid)
                if step.t > 0 and prev_ent_grid is not None:
                    c_r = step.viewpoint.centers[:, 0].view(bsz, 1, 1)
                    c_c = step.viewpoint.centers[:, 1].view(bsz, 1, 1)
                    sc = step.viewpoint.scales.view(bsz, 1, 1)
                    tmask = ((rr.unsqueeze(0) - c_r).abs() <= sc + 1e-5) & ((cc.unsqueeze(0) - c_c).abs() <= sc + 1e-5)
                    tmask_f = tmask.float()
                    mean_ent = (prev_ent_grid * tmask_f).sum(dim=(1, 2)) / tmask_f.sum(dim=(1, 2)).clamp(min=1.0)
                    chosen_tile_ent_sum[step.t] += float(mean_ent.sum().item())
                    chosen_tile_ent_cnt[step.t] += bsz
                prev_ent_grid = predictive_entropy(logits_grid)

            # Spatial revisit / overlap stats for steps t=15..20 (T=16..21)
            # Represent viewpoints on CPU for exact overlap & quadrant accounting
            centers_all = torch.stack([s.viewpoint.centers for s in steps], dim=1).cpu().numpy()  # [B, 21, 2]
            scales_all = torch.stack([s.viewpoint.scales for s in steps], dim=1).cpu().numpy()    # [B, 21]
            for b in range(bsz):
                # Quadrant distribution in early L2 (t=5..14, T=6..15) and late L2 (t=15..20, T=16..21)
                for seg_slice, is_early in ((slice(5, 15), True), (slice(15, 21), False)):
                    q_cnt = np.zeros(4, dtype=np.float64)
                    for tt in range(*seg_slice.indices(NUM_GLIMPSES)):
                        qr = 0 if centers_all[b, tt, 0] < 0 else 1
                        qc = 0 if centers_all[b, tt, 1] < 0 else 1
                        q_cnt[qr * 2 + qc] += 1
                    p_q = q_cnt / max(q_cnt.sum(), 1.0)
                    h_q = -float(np.sum(np.where(p_q > 0, p_q * np.log(np.maximum(p_q, 1e-12)), 0.0)))
                    if is_early:
                        early_l2_quad_entropy_sum += h_q
                    else:
                        late_l2_quad_entropy_sum += h_q

                # Check late steps t=15..20 (T=16..21) against all prior steps 0..t-1
                for tt in range(15, 21):
                    r, c = centers_all[b, tt]
                    s = scales_all[b, tt]
                    total_late_steps += 1
                    # Exact revisit
                    exact = False
                    same_scale_ov = 0.0
                    any_scale_ov = 0.0
                    for prev in range(tt):
                        pr, pc = centers_all[b, prev]
                        ps = scales_all[b, prev]
                        if abs(r - pr) < 1e-4 and abs(c - pc) < 1e-4 and abs(s - ps) < 1e-4:
                            exact = True
                        # Box intersection fraction of current tile area (2s)^2
                        ov_r = max(0.0, min(r + s, pr + ps) - max(r - s, pr - ps))
                        ov_c = max(0.0, min(c + s, pc + ps) - max(c - s, pc - ps))
                        frac = (ov_r * ov_c) / max((2.0 * s) ** 2, 1e-9)
                        if frac > any_scale_ov:
                            any_scale_ov = frac
                        if abs(s - ps) < 1e-4 and frac > same_scale_ov:
                            same_scale_ov = frac
                    if exact:
                        exact_revisit_T16_21 += 1
                    same_scale_overlap_sum_T16_21 += float(same_scale_ov)
                    any_scale_overlap_sum_T16_21 += float(any_scale_ov)

            # Terminal entropy H(P_21) at pixel resolution
            ent21 = pixel_entropy_chunked(seg.logits(steps[20].state.canvas), size_px=scene_size_px)
            valid = labels != IGNORE_LABEL
            ent_v = ent21[valid]
            bin_v = (ent_v / MAX_ENTROPY_NATS * N_HIST_BINS).long().clamp(0, N_HIST_BINS - 1)
            hist_total += torch.bincount(bin_v, minlength=N_HIST_BINS)
            hist_ent_sum.scatter_add_(0, bin_v, ent_v.double())

            for tname, ta, tb in TRANSITIONS:
                corr_a = (key_preds[ta] == labels)[valid]
                corr_b = (key_preds[tb] == labels)[valid]
                c2w = corr_a & (~corr_b)
                w2c = (~corr_a) & corr_b
                trans_stats[tname]["c2w"] += torch.bincount(bin_v[c2w], minlength=N_HIST_BINS)
                trans_stats[tname]["w2c"] += torch.bincount(bin_v[w2c], minlength=N_HIST_BINS)
                trans_stats[tname]["corr_a"] += torch.bincount(bin_v[corr_a], minlength=N_HIST_BINS)
                trans_stats[tname]["corr_b"] += torch.bincount(bin_v[corr_b], minlength=N_HIST_BINS)

            # Inside vs Outside T17..T21 ROI breakdown for T16 -> T21
            late_roi_mask = build_box_mask_px([steps[t].viewpoint for t in range(16, 21)], size_px=scene_size_px, device=device)
            p16 = key_preds[15]
            p21 = key_preds[20]
            for region_key, rmask, m16, m21 in [
                ("inside_T17_21_roi", late_roi_mask, miou_in_16, miou_in_21),
                ("outside_T17_21_roi", ~late_roi_mask, miou_out_16, miou_out_21),
            ]:
                v_reg = valid & rmask
                c16 = (p16 == labels) & v_reg
                c21 = (p21 == labels) & v_reg
                roi_flips[region_key]["valid"] += int(v_reg.sum().item())
                roi_flips[region_key]["corr_16"] += int(c16.sum().item())
                roi_flips[region_key]["corr_21"] += int(c21.sum().item())
                roi_flips[region_key]["c2w"] += int((c16 & (~c21) & v_reg).sum().item())
                roi_flips[region_key]["w2c"] += int(((~c16) & c21 & v_reg).sum().item())

                masked_labels = torch.where(rmask, labels, torch.full_like(labels, IGNORE_LABEL))
                m16.update(p16, masked_labels)
                m21.update(p21, masked_labels)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0

    # Aggregate fine histogram into 10 exact global deciles
    h_tot = hist_total.cpu().numpy()
    h_ent = hist_ent_sum.cpu().numpy()
    total_valid_px = int(h_tot.sum())
    cdf = np.cumsum(h_tot) / max(total_valid_px, 1)
    decile_bounds = [0]
    for d in range(1, 10):
        idx = int(np.searchsorted(cdf, d / 10.0))
        decile_bounds.append(min(max(idx, decile_bounds[-1] + 1), N_HIST_BINS - (10 - d)))
    decile_bounds.append(N_HIST_BINS)

    decile_flip_matrix: dict[str, list[dict[str, Any]]] = {}
    overall_transitions: dict[str, dict[str, float]] = {}
    for tname, _, _ in TRANSITIONS:
        c2w_arr = trans_stats[tname]["c2w"].cpu().numpy()
        w2c_arr = trans_stats[tname]["w2c"].cpu().numpy()
        ca_arr = trans_stats[tname]["corr_a"].cpu().numpy()
        cb_arr = trans_stats[tname]["corr_b"].cpu().numpy()

        overall_c2w = 100.0 * float(c2w_arr.sum()) / max(total_valid_px, 1)
        overall_w2c = 100.0 * float(w2c_arr.sum()) / max(total_valid_px, 1)
        overall_transitions[tname] = {
            "correct_to_wrong_pct": round(overall_c2w, 4),
            "wrong_to_correct_pct": round(overall_w2c, 4),
            "net_acc_delta_pp": round(overall_w2c - overall_c2w, 4),
            "acc_start_pct": round(100.0 * float(ca_arr.sum()) / max(total_valid_px, 1), 4),
            "acc_end_pct": round(100.0 * float(cb_arr.sum()) / max(total_valid_px, 1), 4),
        }

        rows: list[dict[str, Any]] = []
        for d in range(10):
            lo, hi = decile_bounds[d], decile_bounds[d + 1]
            n_px = int(h_tot[lo:hi].sum())
            ent_mean = float(h_ent[lo:hi].sum() / max(n_px, 1))
            c2w_r = 100.0 * float(c2w_arr[lo:hi].sum()) / max(n_px, 1)
            w2c_r = 100.0 * float(w2c_arr[lo:hi].sum()) / max(n_px, 1)
            rows.append({
                "decile": d + 1,
                "entropy_range_nats": [
                    round(lo / N_HIST_BINS * MAX_ENTROPY_NATS, 4),
                    round(hi / N_HIST_BINS * MAX_ENTROPY_NATS, 4),
                ],
                "entropy_mean_nats": round(ent_mean, 4),
                "n_valid_pixels": n_px,
                "correct_to_wrong_pct": round(c2w_r, 4),
                "wrong_to_correct_pct": round(w2c_r, 4),
                "net_acc_delta_pp": round(w2c_r - c2w_r, 4),
                "acc_start_pct": round(100.0 * float(ca_arr[lo:hi].sum()) / max(n_px, 1), 4),
                "acc_end_pct": round(100.0 * float(cb_arr[lo:hi].sum()) / max(n_px, 1), 4),
            })
        decile_flip_matrix[tname] = rows

    # Summarize T16->T21 Inside vs Outside ROI
    roi_summary: dict[str, Any] = {}
    for region_key, m16, m21 in [
        ("inside_T17_21_roi", miou_in_16, miou_in_21),
        ("outside_T17_21_roi", miou_out_16, miou_out_21),
    ]:
        rf = roi_flips[region_key]
        v = max(rf["valid"], 1)
        c2w_r = 100.0 * rf["c2w"] / v
        w2c_r = 100.0 * rf["w2c"] / v
        mi16 = 100.0 * float(m16.compute())
        mi21 = 100.0 * float(m21.compute())
        roi_summary[region_key] = {
            "n_valid_pixels": rf["valid"],
            "pixel_fraction_pct": round(100.0 * rf["valid"] / max(total_valid_px, 1), 2),
            "correct_to_wrong_pct": round(c2w_r, 4),
            "wrong_to_correct_pct": round(w2c_r, 4),
            "net_acc_delta_pp": round(w2c_r - c2w_r, 4),
            "miou_T16_pct": round(mi16, 4),
            "miou_T21_pct": round(mi21, 4),
            "miou_delta_pp": round(mi21 - mi16, 4),
        }

    miou_curve = {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)}
    chosen_ent_curve = {
        f"T{t + 1}": round(float(chosen_tile_ent_sum[t] / max(chosen_tile_ent_cnt[t], 1)), 4)
        for t in range(1, NUM_GLIMPSES)
    }

    return {
        "policy": policy_name,
        "paper_name": POLICIES[policy_name].paper_name,
        "wall_time_sec": round(wall_sec, 2),
        "miou_by_T_pct": miou_curve,
        "overall_transitions": overall_transitions,
        "entropy_decile_flip_matrix": decile_flip_matrix,
        "T16_to_T21_spatial_roi_breakdown": roi_summary,
        "spatial_revisit_and_tile_stats": {
            "exact_tile_revisit_rate_T16_21": round(exact_revisit_T16_21 / max(total_late_steps, 1), 6),
            "mean_max_same_scale_overlap_T16_21": round(same_scale_overlap_sum_T16_21 / max(total_late_steps, 1), 6),
            "mean_max_any_scale_overlap_T16_21": round(any_scale_overlap_sum_T16_21 / max(total_late_steps, 1), 6),
            "early_L2_T6_15_quadrant_entropy_nats": round(early_l2_quad_entropy_sum / max(n_images_seen, 1), 4),
            "late_L2_T16_21_quadrant_entropy_nats": round(late_l2_quad_entropy_sum / max(n_images_seen, 1), 4),
            "max_possible_quadrant_entropy_nats": round(math.log(4.0), 4),
            "chosen_tile_mean_entropy_before_glimpse_nats": chosen_ent_curve,
        },
    }


# ---------------------------------------------------------------------------
# Requirement 2: Coverage-Penalized, Entropy-Gated, and Reverse-Entropy EG-C2F
# ---------------------------------------------------------------------------

class QuadrantBalancedEGC2F:
    """Coverage-penalized EG-C2F: within Level 2, restricts selection to least-visited quadrants."""

    def __init__(
        self, *, batch_size: int, device: torch.device, num_glimpses: int,
        canvas_grid_size: int, canvas_logits: CanvasLogits,
    ) -> None:
        self.batch_size = batch_size
        self.device = device
        self.canvas_logits = canvas_logits
        self.levels = [quadtree_level(level) for level in range(levels_covering(num_glimpses))]
        self.level_start = [sum(len(tiles) for tiles in self.levels[:i]) for i in range(len(self.levels))]
        self.masks = [tile_masks(tiles, canvas_grid_size=canvas_grid_size, device=device) for tiles in self.levels]
        self.visited: Tensor | None = None
        self.quad_visits: Tensor | None = None
        # Precompute parent quadrant (0..3) for each Level-2 tile
        l2_tiles = self.levels[2]
        self.l2_quad_idx = torch.tensor(
            [(0 if t.row < 0 else 1) * 2 + (0 if t.col < 0 else 1) for t in l2_tiles],
            dtype=torch.long, device=device,
        )  # [16]

    def step(self, t: int, state: RecurrentState) -> Viewpoint:
        level = max(i for i, start in enumerate(self.level_start) if t >= start)
        tiles = self.levels[level]
        if level == 0:
            row, col, scale = tiles[0]
            return Viewpoint(
                centers=torch.tensor([[row, col]], device=self.device).expand(self.batch_size, -1),
                scales=torch.full((self.batch_size,), scale, device=self.device),
            )
        if t == self.level_start[level]:
            self.visited = torch.zeros(self.batch_size, len(tiles), dtype=torch.bool, device=self.device)
            if level == 2:
                self.quad_visits = torch.zeros(self.batch_size, 4, dtype=torch.long, device=self.device)
        assert self.visited is not None
        masks = self.masks[level]
        cells_per_tile = masks.sum(dim=(1, 2)).clamp(min=1).float()
        entropy = predictive_entropy(self.canvas_logits(state.canvas))
        mean_entropy = (entropy.unsqueeze(1) * masks.unsqueeze(0).float()).sum(dim=(2, 3)) / cells_per_tile.unsqueeze(0)

        ineligible = self.visited.clone()
        if level == 2 and self.quad_visits is not None:
            min_q = self.quad_visits.min(dim=1, keepdim=True).values  # [B, 1]
            tile_q_visits = self.quad_visits[:, self.l2_quad_idx]     # [B, 16]
            ineligible = ineligible | (tile_q_visits > min_q)

        chosen = mean_entropy.masked_fill(ineligible, float("-inf")).argmax(dim=1)
        self.visited.scatter_(1, chosen.unsqueeze(1), True)
        if level == 2 and self.quad_visits is not None:
            chosen_q = self.l2_quad_idx[chosen]
            self.quad_visits.scatter_add_(1, chosen_q.unsqueeze(1), torch.ones_like(chosen_q).unsqueeze(1))

        selected = torch.tensor(tiles, device=self.device)[chosen]
        return Viewpoint(centers=selected[:, :2], scales=selected[:, 2])


class ReverseEGC2F:
    """Causal control: visits quadtree levels in order, picking LOWEST-entropy unvisited tile first."""

    def __init__(
        self, *, batch_size: int, device: torch.device, num_glimpses: int,
        canvas_grid_size: int, canvas_logits: CanvasLogits,
    ) -> None:
        self.batch_size = batch_size
        self.device = device
        self.canvas_logits = canvas_logits
        self.levels = [quadtree_level(level) for level in range(levels_covering(num_glimpses))]
        self.level_start = [sum(len(tiles) for tiles in self.levels[:i]) for i in range(len(self.levels))]
        self.masks = [tile_masks(tiles, canvas_grid_size=canvas_grid_size, device=device) for tiles in self.levels]
        self.visited: Tensor | None = None

    def step(self, t: int, state: RecurrentState) -> Viewpoint:
        level = max(i for i, start in enumerate(self.level_start) if t >= start)
        tiles = self.levels[level]
        if level == 0:
            row, col, scale = tiles[0]
            return Viewpoint(
                centers=torch.tensor([[row, col]], device=self.device).expand(self.batch_size, -1),
                scales=torch.full((self.batch_size,), scale, device=self.device),
            )
        if t == self.level_start[level]:
            self.visited = torch.zeros(self.batch_size, len(tiles), dtype=torch.bool, device=self.device)
        assert self.visited is not None
        masks = self.masks[level]
        cells_per_tile = masks.sum(dim=(1, 2)).clamp(min=1).float()
        entropy = predictive_entropy(self.canvas_logits(state.canvas))
        mean_entropy = (entropy.unsqueeze(1) * masks.unsqueeze(0).float()).sum(dim=(2, 3)) / cells_per_tile.unsqueeze(0)
        chosen = mean_entropy.masked_fill(self.visited, float("inf")).argmin(dim=1)
        self.visited.scatter_(1, chosen.unsqueeze(1), True)
        selected = torch.tensor(tiles, device=self.device)[chosen]
        return Viewpoint(centers=selected[:, :2], scales=selected[:, 2])


@torch.inference_mode()
def evaluate_custom_policy(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    variant_name: str,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int,
    min_entropy_gate: float | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    mious = [ade20k.MeanIoU(device=device) for _ in range(NUM_GLIMPSES)]
    total_executed_glimpses = 0
    n_images = 0
    t0 = time.perf_counter()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"Req2 {variant_name} c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            n_images += bsz
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            init_state = seg.canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)

            if min_entropy_gate is None:
                if variant_name == "EG-C2F-CovBal":
                    policy = QuadrantBalancedEGC2F(
                        batch_size=bsz, device=device, num_glimpses=NUM_GLIMPSES,
                        canvas_grid_size=canvas_grid_size, canvas_logits=seg.logits,
                    )
                elif variant_name == "Rev-EG-C2F":
                    policy = ReverseEGC2F(
                        batch_size=bsz, device=device, num_glimpses=NUM_GLIMPSES,
                        canvas_grid_size=canvas_grid_size, canvas_logits=seg.logits,
                    )
                else:
                    raise ValueError(variant_name)
                steps = run_episode(
                    canvit=seg.canvit, images=images, policy=policy, num_glimpses=NUM_GLIMPSES,
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX, initial_state=init_state,
                )
                total_executed_glimpses += bsz * NUM_GLIMPSES
                for step in steps:
                    preds = predicted_labels(seg.logits(step.state.canvas), size_px=scene_size_px)
                    mious[step.t].update(preds, labels)
            else:
                # EG-C2F with Level-2 min-entropy gate: suppress fine writes on already-confident tiles
                levels = [quadtree_level(lv) for lv in range(levels_covering(NUM_GLIMPSES))]
                level_start = [sum(len(tiles) for tiles in levels[:i]) for i in range(len(levels))]
                masks_list = [tile_masks(tiles, canvas_grid_size=canvas_grid_size, device=device) for tiles in levels]
                visited: Tensor | None = None
                state = init_state

                for t in range(NUM_GLIMPSES):
                    level = max(i for i, start in enumerate(level_start) if t >= start)
                    tiles = levels[level]
                    if level == 0:
                        row, col, scale = tiles[0]
                        vp = Viewpoint(
                            centers=torch.tensor([[row, col]], device=device).expand(bsz, -1),
                            scales=torch.full((bsz,), scale, device=device),
                        )
                        out = take_glimpse(
                            canvit=seg.canvit, images=images, state=state, viewpoint=vp,
                            glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                        )
                        state = out.state
                        total_executed_glimpses += bsz
                    else:
                        if t == level_start[level]:
                            visited = torch.zeros(bsz, len(tiles), dtype=torch.bool, device=device)
                        assert visited is not None
                        masks = masks_list[level]
                        cells_per_tile = masks.sum(dim=(1, 2)).clamp(min=1).float()
                        entropy = predictive_entropy(seg.logits(state.canvas))
                        mean_ent = (entropy.unsqueeze(1) * masks.unsqueeze(0).float()).sum(dim=(2, 3)) / cells_per_tile.unsqueeze(0)
                        masked_ent = mean_ent.masked_fill(visited, float("-inf"))
                        max_ent, chosen = masked_ent.max(dim=1)
                        visited.scatter_(1, chosen.unsqueeze(1), True)
                        selected = torch.tensor(tiles, device=device)[chosen]
                        vp = Viewpoint(centers=selected[:, :2], scales=selected[:, 2])

                        active = torch.ones(bsz, dtype=torch.bool, device=device) if level < 2 else (max_ent >= min_entropy_gate)
                        total_executed_glimpses += int(active.sum().item())
                        if active.any():
                            out = take_glimpse(
                                canvit=seg.canvit, images=images, state=state, viewpoint=vp,
                                glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                            )
                            new_canvas = torch.where(active.view(bsz, 1, 1), out.state.canvas, state.canvas)
                            new_cls = torch.where(active.view(bsz, 1, 1), out.state.recurrent_cls, state.recurrent_cls)
                            state = RecurrentState(canvas=new_canvas, recurrent_cls=new_cls)

                    preds = predicted_labels(seg.logits(state.canvas), size_px=scene_size_px)
                    mious[t].update(preds, labels)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    curve = {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)}
    vals = [curve[f"T{t}"] for t in range(1, NUM_GLIMPSES + 1)]
    peak_idx = int(np.argmax(vals))
    return {
        "variant": variant_name,
        "min_entropy_gate_nats": min_entropy_gate,
        "mean_executed_glimpses": round(total_executed_glimpses / max(n_images, 1), 3),
        "wall_time_sec": round(wall_sec, 2),
        "miou_by_T_pct": curve,
        "peak_miou_pct": vals[peak_idx],
        "peak_T": peak_idx + 1,
        "T16_to_T21_delta_pp": round(curve["T21"] - curve["T16"], 4),
        "peak_to_T21_delta_pp": round(curve["T21"] - vals[peak_idx], 4),
    }


# ---------------------------------------------------------------------------
# Requirement 3 & 4: Repeat-Crop Stress Test (Decisive M2 Test)
# ---------------------------------------------------------------------------

def make_stress_viewpoints(mode: str, *, batch_size: int, max_k: int, device: torch.device) -> tuple[list[Viewpoint], tuple[int, int, int, int]]:
    """Return (list of max_k viewpoints, (top_frac_num, left_frac_num, bottom_frac_num, right_frac_num) in quarters).

    - identical_fine_crop: top-left sixteenth center=(-0.75, -0.75), scale=0.25 -> ROI [0, 0, 1/4, 1/4].
    - single_quadrant_distinct: 16 distinct crops (scale=0.25) with centers in [-0.75, -0.25]^2
      -> every crop lies strictly inside top-left quadrant ROI [0, 0, 1/2, 1/2].
    """
    if mode == "identical_fine_crop":
        vp = Viewpoint(
            centers=torch.tensor([[-0.75, -0.75]], device=device, dtype=torch.float32).expand(batch_size, -1),
            scales=torch.full((batch_size,), 0.25, device=device, dtype=torch.float32),
        )
        return [vp] * max_k, (0, 0, 1, 1)  # 1/4 of image height & width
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
        return vps, (0, 0, 2, 2)  # 2/4 = 1/2 of image height & width
    else:
        raise ValueError(mode)


@torch.inference_mode()
def run_repeat_crop_stress(
    canvit: CanViT,
    seg: CanViTForSemanticSegmentation | None,
    loader: DataLoader,
    *,
    start_mode: str,  # "from_T1_full" or "from_T4_c2f"
    crop_mode: str,   # "identical_fine_crop" or "single_quadrant_distinct"
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int,
    label_prefix: str,
) -> dict[str, Any]:
    set_seed(seed)
    max_k = max(REPEAT_KS)
    k_set = set(REPEAT_KS)

    # Quarter-unit ROI bounds
    _, _, bq, rq = make_stress_viewpoints(crop_mode, batch_size=1, max_k=max_k, device=device)[1]
    roi_px_h = scene_size_px * bq // 4
    roi_px_w = scene_size_px * rq // 4
    roi_g_h = canvas_grid_size * bq // 4
    roi_g_w = canvas_grid_size * rq // 4

    px_roi_mask = torch.zeros((1, scene_size_px, scene_size_px), dtype=torch.bool, device=device)
    px_roi_mask[:, :roi_px_h, :roi_px_w] = True
    grid_roi_mask = torch.zeros((1, canvas_grid_size, canvas_grid_size), dtype=torch.bool, device=device)
    grid_roi_mask[:, :roi_g_h, :roi_g_w] = True

    out_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS} if seg is not None else None
    in_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS} if seg is not None else None
    full_mious = {k: ade20k.MeanIoU(device=device) for k in REPEAT_KS} if seg is not None else None

    feat_acc = {
        k: {"out_cos": 0.0, "out_rel_l2": 0.0, "in_cos": 0.0, "in_rel_l2": 0.0, "n": 0}
        for k in REPEAT_KS
    }

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"{label_prefix} {start_mode}/{crop_mode} c{canvas_grid_size}", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Build starting state (T=1 full view or T=4 C2F)
            init_state = canvit.init_state(batch_size=bsz, canvas_grid_size=canvas_grid_size)
            if start_mode == "from_T1_full":
                vp0 = Viewpoint.full_scene(batch_size=bsz, device=device)
                state = take_glimpse(
                    canvit=canvit, images=images, state=init_state, viewpoint=vp0,
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                ).state
            elif start_mode == "from_T4_c2f":
                c2f_pol = make_policy(
                    "coarse_to_fine", batch_size=bsz, device=device, num_glimpses=4,
                    canvas_grid_size=canvas_grid_size, canvas_logits=None,
                )
                init_steps = run_episode(
                    canvit=canvit, images=images, policy=c2f_pol, num_glimpses=4,
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX, initial_state=init_state,
                )
                state = init_steps[-1].state
            else:
                raise ValueError(start_mode)

            # Reference canvas features at k=0: [B, G, G, D] float32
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

                cos_out = F.cosine_similarity(cur_out, ref_out, dim=-1).mean(dim=-1)  # [B]
                cos_in = F.cosine_similarity(cur_in, ref_in, dim=-1).mean(dim=-1)     # [B]
                rel_out = (cur_out - ref_out).norm(dim=(1, 2)) / ref_out_norm         # [B]
                rel_in = (cur_in - ref_in).norm(dim=(1, 2)) / ref_in_norm             # [B]

                acc = feat_acc[k_val]
                acc["out_cos"] += float(cos_out.sum().item())
                acc["out_rel_l2"] += float(rel_out.sum().item())
                acc["in_cos"] += float(cos_in.sum().item())
                acc["in_rel_l2"] += float(rel_in.sum().item())
                acc["n"] += bsz

                if seg is not None and out_mious is not None and in_mious is not None and full_mious is not None:
                    preds = predicted_labels(seg.logits(st.canvas), size_px=scene_size_px)
                    out_mious[k_val].update(preds, out_labels)
                    in_mious[k_val].update(preds, in_labels)
                    full_mious[k_val].update(preds, labels)

            record_step(0, state)
            stress_vps, _ = make_stress_viewpoints(crop_mode, batch_size=bsz, max_k=max_k, device=device)
            for step_i in range(1, max_k + 1):
                state = take_glimpse(
                    canvit=canvit, images=images, state=state, viewpoint=stress_vps[step_i - 1],
                    glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
                ).state
                if step_i in k_set:
                    record_step(step_i, state)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0

    by_k: dict[str, Any] = {}
    base_out_miou = 100.0 * float(out_mious[0].compute()) if out_mious is not None else None
    base_in_miou = 100.0 * float(in_mious[0].compute()) if in_mious is not None else None
    base_full_miou = 100.0 * float(full_mious[0].compute()) if full_mious is not None else None

    for k in REPEAT_KS:
        acc = feat_acc[k]
        n = max(acc["n"], 1)
        entry: dict[str, Any] = {
            "outside_roi_feat_cos_sim": round(acc["out_cos"] / n, 6),
            "outside_roi_feat_rel_l2": round(acc["out_rel_l2"] / n, 6),
            "inside_roi_feat_cos_sim": round(acc["in_cos"] / n, 6),
            "inside_roi_feat_rel_l2": round(acc["in_rel_l2"] / n, 6),
        }
        if out_mious is not None and in_mious is not None and full_mious is not None:
            om = 100.0 * float(out_mious[k].compute())
            im = 100.0 * float(in_mious[k].compute())
            fm = 100.0 * float(full_mious[k].compute())
            assert base_out_miou is not None and base_in_miou is not None and base_full_miou is not None
            entry.update({
                "outside_roi_miou_pct": round(om, 4),
                "outside_roi_delta_pp": round(om - base_out_miou, 4),
                "inside_roi_miou_pct": round(im, 4),
                "inside_roi_delta_pp": round(im - base_in_miou, 4),
                "full_image_miou_pct": round(fm, 4),
                "full_image_delta_pp": round(fm - base_full_miou, 4),
            })
        by_k[f"k{k}"] = entry

    max_outside_drop_pp = None
    if base_out_miou is not None:
        deltas = [by_k[f"k{k}"]["outside_roi_delta_pp"] for k in REPEAT_KS if k > 0]
        max_outside_drop_pp = round(min(deltas), 4)  # negative means drop

    return {
        "start_mode": start_mode,
        "crop_mode": crop_mode,
        "roi_box_px": [0, 0, roi_px_h, roi_px_w],
        "outside_roi_area_pct": round(100.0 * (1.0 - (roi_px_h * roi_px_w) / (scene_size_px ** 2)), 2),
        "wall_time_sec": round(wall_sec, 2),
        "max_outside_roi_drop_pp": max_outside_drop_pp,
        "by_k": by_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ade20k-root", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--scene-size", type=int, default=512)
    parser.add_argument("--canvas-grids", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-ent-gate", type=float, default=0.35)
    args = parser.parse_args()

    os.environ["ADE20K_ROOT"] = args.ade20k_root
    device = torch.device("cuda")
    t_total_start = time.perf_counter()

    dataset = ade20k.validation_set(size_px=args.scene_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    no_vpe_abl = ABLATIONS["no-vpe"]
    no_vpe_repo = no_vpe_abl.released_repo
    no_vpe_c32_probe = repos.released_ade20k_probe(no_vpe_abl.probe_model_name, scene_size_px=args.scene_size, canvas_grid_size=32)

    payload: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "pretrained_repo": repos.FLAGSHIP,
            "no_vpe_repo": no_vpe_repo,
            "no_vpe_c32_probe": no_vpe_c32_probe,
            "scene_size_px": args.scene_size,
            "glimpse_size_px": repos.RELEASED_GLIMPSE_SIZE_PX,
            "n_val_images": len(dataset),
            "batch_size": args.batch_size,
            "precision": "bfloat16",
            "seed": args.seed,
            "min_ent_gate_nats": args.min_ent_gate,
            "charter_thresholds": {
                "M1_supported_outside_roi_drift_lt_pp": 0.3,
                "M2_supported_outside_roi_drift_gt_pp": 0.5,
            },
        },
        "configurations": {},
        "no_vpe_ablation": {},
    }

    # --- Flagship CanViT-B across canvas grids ---
    for grid in args.canvas_grids:
        cfg_key = f"s{args.scene_size}_c{grid}"
        probe_repo = repos.released_ade20k_probe("in21k", scene_size_px=args.scene_size, canvas_grid_size=grid)
        print(f"\n================ {cfg_key} (Flagship CanViT-B) ================", flush=True)
        seg = CanViTForSemanticSegmentation.from_pretrained_with_probe(
            pretrained_repo=repos.FLAGSHIP, probe_repo=probe_repo,
        ).to(device).eval()

        cfg_out: dict[str, Any] = {
            "probe_repo": probe_repo,
            "canvas_grid_size": grid,
            "req1_flip_and_revisit": {},
            "req2_policy_variants": {},
            "req3_repeat_crop_stress": {},
        }

        # Requirement 1: EG-C2F & C2F flip matrix + revisit/tile-entropy stats
        for pname in ("entropy_coarse_to_fine", "coarse_to_fine"):
            paper_name = POLICIES[pname].paper_name
            print(f"[Req1] {cfg_key} {paper_name}...", flush=True)
            res = run_req1_flip_and_revisit(
                seg, loader, policy_name=pname, canvas_grid_size=grid,
                scene_size_px=args.scene_size, device=device, seed=args.seed,
            )
            cfg_out["req1_flip_and_revisit"][paper_name] = res
            t16_21 = res["overall_transitions"]["T16_to_T21"]
            print(
                f"  -> {paper_name}: T16={res['miou_by_T_pct']['T16']:.2f}%, T21={res['miou_by_T_pct']['T21']:.2f}%, "
                f"T16->T21 net_acc={t16_21['net_acc_delta_pp']:+.4f}pp "
                f"(c2w={t16_21['correct_to_wrong_pct']:.3f}%, w2c={t16_21['wrong_to_correct_pct']:.3f}%)",
                flush=True,
            )

        # Requirement 2: Coverage-balanced, Entropy-gated, and Reverse-entropy EG-C2F
        for vname, gate in [
            ("EG-C2F-CovBal", None),
            ("EG-C2F-MinEntGate", args.min_ent_gate),
            ("Rev-EG-C2F", None),
        ]:
            print(f"[Req2] {cfg_key} {vname}...", flush=True)
            vres = evaluate_custom_policy(
                seg, loader, variant_name=vname, canvas_grid_size=grid,
                scene_size_px=args.scene_size, device=device, seed=args.seed,
                min_entropy_gate=gate,
            )
            cfg_out["req2_policy_variants"][vname] = vres
            print(
                f"  -> {vname}: T16={vres['miou_by_T_pct']['T16']:.2f}%, T21={vres['miou_by_T_pct']['T21']:.2f}%, "
                f"peak={vres['peak_miou_pct']:.2f}% (T{vres['peak_T']}), T16->T21={vres['T16_to_T21_delta_pp']:+.3f}pp, "
                f"mean_T={vres['mean_executed_glimpses']:.2f}",
                flush=True,
            )

        # Requirement 3: Repeat-Crop Stress Test
        for smode in ("from_T1_full", "from_T4_c2f"):
            for cmode in ("identical_fine_crop", "single_quadrant_distinct"):
                key = f"{smode}__{cmode}"
                print(f"[Req3] {cfg_key} {key}...", flush=True)
                sres = run_repeat_crop_stress(
                    seg.canvit, seg, loader, start_mode=smode, crop_mode=cmode,
                    canvas_grid_size=grid, scene_size_px=args.scene_size,
                    device=device, seed=args.seed, label_prefix="Req3",
                )
                cfg_out["req3_repeat_crop_stress"][key] = sres
                k16 = sres["by_k"]["k16"]
                print(
                    f"  -> {key}: Outside-ROI mIoU k0={sres['by_k']['k0']['outside_roi_miou_pct']:.2f}% -> "
                    f"k16={k16['outside_roi_miou_pct']:.2f}% ({k16['outside_roi_delta_pp']:+.3f}pp, "
                    f"max_drop={sres['max_outside_roi_drop_pp']:+.3f}pp), "
                    f"cos={k16['outside_roi_feat_cos_sim']:.4f}, relL2={k16['outside_roi_feat_rel_l2']:.4f}",
                    flush=True,
                )

        payload["configurations"][cfg_key] = cfg_out
        del seg
        torch.cuda.empty_cache()

    # --- Requirement 4: canvitb16-abl-no-vpe Check ---
    print("\n================ Req4: canvitb16-abl-no-vpe ================", flush=True)
    for grid in args.canvas_grids:
        cfg_key = f"s{args.scene_size}_c{grid}"
        if grid == 32:
            seg_nv = CanViTForSemanticSegmentation.from_pretrained_with_probe(
                pretrained_repo=no_vpe_repo, probe_repo=no_vpe_c32_probe,
            ).to(device).eval()
            canvit_nv = seg_nv.canvit
            probe_info: dict[str, Any] = {
                "probe_repo": no_vpe_c32_probe,
                "probe_available": True,
                "probe_miou_skipped_reason": None,
            }
        else:
            seg_nv = None
            canvit_nv = CanViTForPretraining.from_pretrained(no_vpe_repo).canvit.to(device).eval()
            probe_info = {
                "probe_repo": None,
                "probe_available": False,
                "probe_miou_skipped_reason": (
                    f"Official probe canvit/probe-ade20k-40k-s{args.scene_size}-c{grid}-abl-no-vpe "
                    "does not exist on HuggingFace Hub (RepositoryNotFoundError); probe mIoU skipped "
                    "to avoid mismatched-probe artifacts; canvas feature drift measured directly."
                ),
            }

        nv_out: dict[str, Any] = {**probe_info, "repeat_crop_stress": {}}
        for smode in ("from_T1_full", "from_T4_c2f"):
            for cmode in ("identical_fine_crop", "single_quadrant_distinct"):
                key = f"{smode}__{cmode}"
                print(f"[Req4] no-vpe {cfg_key} {key}...", flush=True)
                sres = run_repeat_crop_stress(
                    canvit_nv, seg_nv, loader, start_mode=smode, crop_mode=cmode,
                    canvas_grid_size=grid, scene_size_px=args.scene_size,
                    device=device, seed=args.seed, label_prefix="Req4-noVPE",
                )
                nv_out["repeat_crop_stress"][key] = sres
                k16 = sres["by_k"]["k16"]
                msg = f"cos={k16['outside_roi_feat_cos_sim']:.4f}, relL2={k16['outside_roi_feat_rel_l2']:.4f}"
                if "outside_roi_delta_pp" in k16:
                    msg = f"Outside-ROI delta={k16['outside_roi_delta_pp']:+.3f}pp (max_drop={sres['max_outside_roi_drop_pp']:+.3f}pp), " + msg
                print(f"  -> {key}: {msg}", flush=True)

        payload["no_vpe_ablation"][cfg_key] = nv_out
        del seg_nv, canvit_nv
        torch.cuda.empty_cache()

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    payload["metadata"]["total_wall_time_sec"] = round(time.perf_counter() - t_total_start, 2)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nSaved D2 diagnostic results to {out_path} ({payload['metadata']['total_wall_time_sec']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
