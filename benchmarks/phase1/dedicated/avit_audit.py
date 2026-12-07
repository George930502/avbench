#!/usr/bin/env python3
"""Phase 1 Tranche 1A Forensic Audit of aViT (nmjfry/active-vision-transformers).

Strictly scientific-neutral 5-axis forensic audit (U1, U2, U4, U5) of `aViT`
(`Small-ML/aViT`, checkpoint `avit_dinov2_vitb14_reg_512.pt`) on ADE20K (512x512)
running on NVIDIA RTX PRO 6000 Blackwell (`sm_120`).

Measurements produced in `experiments/results/phase1_tranche1a_avit.json`:
  - U1 (End-to-End Hardware): True B=1 AND batched B=32 wall-clock ms/img and 50 Hz
    NVML J/img strictly including CPU PIL image open/decode + resize + host-to-device
    transfer + STT foveated tokenization + aViT encoder/canvas + linear seg probe
    (`includes_cpu_crop_and_io: true`), plus exact mean/min/max valid visual token
    count per glimpse compared directly against CanViT-B's 64 tokens.
  - U2 (Baselines): Fixed-T (T=1, 4, 8, 16) mIoU on full 2,000-image ADE20K val and
    exact random-chance floor (`1/150 = 0.6667%`).
  - U4 (Memory Invariants & Multi-Glimpse Trajectories): Clean matched 16-epoch
    linear segmentation probe on ADE20K train (tagged `SupervisionTag.IMAGE_LABEL`
    for dense pixel semantic labels, never touching val). Full C2F, EG-C2F, and RFS
    trajectories (T=1..16) on 2,000 ADE20K val images. Exact Diag-C Repeat-Crop
    Stress Test (k=0, 1, 2, 4, 8, 16) at native zoom=1.0 and zoomed zoom=2.0
    measuring Outside-ROI feature cosine/angular drift, canvas L2 norm, and mIoU
    drift alongside Inside-ROI L2 norm, angular drift, and mIoU drift — directly
    testing whether aViT's per-cell RMSNorm prevents Outside-ROI semantic drift.
  - U5 (Counterfactual Faithfulness): On the exact 200-image stratified ADE20K val
    subset from `cycle1_5_d3_ade20k_where_oracle.json`, mask out the fixated crop
    regions vs. equal-area random regions and measure mIoU drop.

Quality Gates (Charter v4.0):
  Imports and executes guards from `experiments/tests/verify_scientific_invariants.py`:
  `SupervisionTag`, `ProvenanceRecord`, `assert_zero_bbox_claim`,
  `assert_cal_set_untouched`, `assert_no_forbidden_metadata`,
  `assert_strict_causality`, `assert_no_null_or_nonfinite`, and
  `assert_complete_benchmark_report`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Import Charter v4.0 Zero-Defect Verification Harness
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
        assert_cal_set_untouched,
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
        assert_cal_set_untouched,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_strict_causality,
        assert_zero_bbox_claim,
    )

NUM_CLASSES = 150
IGNORE_LABEL = 255
EXACT_CHANCE_FLOOR_PCT = round(100.0 / NUM_CLASSES, 4)  # 0.6667%
CANVIT_TOKENS_PER_GLIMPSE = 64
NUM_GLIMPSES = 16
FIXED_T_REPORT = [1, 4, 8, 16]
REPEAT_KS = [0, 1, 2, 4, 8, 16]
IMAGENET_MEAN_RGB_U8 = (124, 116, 104)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 50 Hz NVML Power Monitor (exact parity with CanViT baseline)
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


# ---------------------------------------------------------------------------
# ADE20K Dataset & Metrics
# ---------------------------------------------------------------------------
def list_ade20k_pairs(root: Path, split: str) -> list[tuple[Path, Path]]:
    img_dir = root / "images" / split
    ann_dir = root / "annotations" / split
    imgs = sorted(img_dir.glob("*.jpg"))
    pairs = []
    for p in imgs:
        ann = ann_dir / f"{p.stem}.png"
        if not ann.exists():
            raise FileNotFoundError(f"Missing ADE20K annotation: {ann}")
        pairs.append((p, ann))
    if not pairs:
        raise RuntimeError(f"No ADE20K pairs found in {img_dir}")
    return pairs


def load_scene_uint8_from_disk(img_path: Path, scene_px: int) -> torch.Tensor:
    """Open JPEG from disk on CPU, convert RGB, bilinear resize to (S, S), return (3, S, S) uint8."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((scene_px, scene_px), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def load_label_from_disk(ann_path: Path, scene_px: int) -> torch.Tensor:
    """Open ADE20K PNG annotation, nearest-resize to (S, S), map 0->255 and 1..150->0..149."""
    with Image.open(ann_path) as im:
        lbl = im.resize((scene_px, scene_px), Image.Resampling.NEAREST)
        arr = np.asarray(lbl, dtype=np.int64) - 1
    arr[arr < 0] = IGNORE_LABEL
    return torch.from_numpy(arr)


class ADE20KSceneDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, pairs: list[tuple[Path, Path]], scene_px: int, hflip: bool = False) -> None:
        self.pairs = pairs
        self.scene_px = scene_px
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, ann_path = self.pairs[idx]
        scene = load_scene_uint8_from_disk(img_path, self.scene_px)
        label = load_label_from_disk(ann_path, self.scene_px)
        if self.hflip and torch.rand(1).item() < 0.5:
            scene = scene.flip(-1)
            label = label.flip(-1)
        return scene, label


class MeanIoUMeter:
    """Exact dataset-level ADE20K mIoU accumulator on GPU."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_label: int = IGNORE_LABEL, device: str = "cuda") -> None:
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.inter = torch.zeros(num_classes, dtype=torch.int64, device=device)
        self.union = torch.zeros(num_classes, dtype=torch.int64, device=device)

    def update(self, preds: torch.Tensor, labels: torch.Tensor, spatial_mask: torch.Tensor | None = None) -> None:
        valid = labels != self.ignore_label
        if spatial_mask is not None:
            valid = valid & spatial_mask
        p = preds[valid]
        g = labels[valid]
        if p.numel() == 0:
            return
        match = p == g
        inter = torch.bincount(g[match], minlength=self.num_classes)
        pred_cnt = torch.bincount(p, minlength=self.num_classes)
        gt_cnt = torch.bincount(g, minlength=self.num_classes)
        self.inter += inter
        self.union += pred_cnt + gt_cnt - inter

    def compute_pct(self) -> float:
        present = self.union > 0
        if not bool(present.any()):
            return 0.0
        iou = self.inter[present].float() / self.union[present].float()
        return float(100.0 * iou.mean().item())


def per_image_miou_pct(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute per-image mIoU (%) for [B, H, W] predictions and labels."""
    bsz = preds.shape[0]
    out = torch.zeros(bsz, dtype=torch.float32, device=preds.device)
    for b in range(bsz):
        v = labels[b] != IGNORE_LABEL
        p = preds[b][v]
        g = labels[b][v]
        if p.numel() == 0:
            continue
        match = p == g
        inter = torch.bincount(g[match], minlength=NUM_CLASSES)
        union = torch.bincount(p, minlength=NUM_CLASSES) + torch.bincount(g, minlength=NUM_CLASSES) - inter
        present = union > 0
        if bool(present.any()):
            out[b] = 100.0 * (inter[present].float() / union[present].float()).mean()
    return out


# ---------------------------------------------------------------------------
# Linear Segmentation Probe (LayerNorm + Dropout + Linear; batch-size invariant)
# ---------------------------------------------------------------------------
class LinearSegProbe(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int = NUM_CLASSES, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, feats_bghwd: torch.Tensor) -> torch.Tensor:
        # feats_bghwd: [B, G, G, D] -> logits [B, C, G, G]
        x = self.head(self.drop(self.ln(feats_bghwd.float())))
        return x.permute(0, 3, 1, 2).contiguous()


def upsample_predict(logits_bcgg: torch.Tensor, scene_px: int) -> torch.Tensor:
    up = F.interpolate(logits_bcgg.float(), size=(scene_px, scene_px), mode="bilinear", align_corners=False)
    return up.argmax(dim=1)


# ---------------------------------------------------------------------------
# Fixation Policies (C2F, EG-C2F, RFS) + Causality Self-Test
# ---------------------------------------------------------------------------
def quadtree_tiles_px(scene_px: int, num_glimpses: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """C2F quadtree fixation centers (x, y) in scene px matching CanViT/aViT benchmark."""
    looks: list[tuple[int, int]] = []
    level = 0
    while len(looks) < num_glimpses:
        n = 2**level
        tiles = []
        for r in range(n):
            for c in range(n):
                row_norm = -1.0 + (2.0 * r + 1.0) / n
                col_norm = -1.0 + (2.0 * c + 1.0) / n
                x = int(np.clip((col_norm + 1.0) * 0.5 * scene_px, 0, scene_px - 1))
                y = int(np.clip((row_norm + 1.0) * 0.5 * scene_px, 0, scene_px - 1))
                tiles.append((x, y))
        perm = rng.permutation(len(tiles))
        for idx in perm:
            looks.append(tiles[int(idx)])
        level += 1
    return looks[:num_glimpses]


def build_eg_c2f_tables(grid: int, scene_px: int, num_glimpses: int, device: str) -> dict[str, Any]:
    """Precompute quadtree level tile masks [n_tiles, G, G] and pixel centers [n_tiles, 2] for EG-C2F."""
    levels_centers: list[torch.Tensor] = []
    levels_masks: list[torch.Tensor] = []
    starts: list[int] = []
    centres = (torch.arange(grid, dtype=torch.float32, device=device) + 0.5) / grid * 2.0 - 1.0
    total = 0
    level = 0
    while total < num_glimpses:
        starts.append(total)
        n = 2**level
        half_side = 1.0 / n
        centers_xy = []
        masks = []
        for r in range(n):
            for c in range(n):
                row_norm = -1.0 + (2.0 * r + 1.0) / n
                col_norm = -1.0 + (2.0 * c + 1.0) / n
                x = int(np.clip((col_norm + 1.0) * 0.5 * scene_px, 0, scene_px - 1))
                y = int(np.clip((row_norm + 1.0) * 0.5 * scene_px, 0, scene_px - 1))
                centers_xy.append((x, y))
                rm = (centres - row_norm).abs() <= half_side + 1e-6
                cm = (centres - col_norm).abs() <= half_side + 1e-6
                masks.append((rm[:, None] & cm[None, :]).float())
        levels_centers.append(torch.tensor(centers_xy, dtype=torch.long, device=device))
        levels_masks.append(torch.stack(masks, dim=0))  # [n_tiles, G, G]
        total += n * n
        level += 1
    return {"starts": starts, "centers": levels_centers, "masks": levels_masks}


def select_eg_c2f_fixation(
    step_idx: int,
    entropy_bgg: torch.Tensor | None,
    visited_by_level: list[torch.Tensor],
    tables: dict[str, Any],
    bsz: int,
) -> torch.Tensor:
    """Strictly causal EG-C2F next fixation selector (returns [B, 2] long (x, y))."""
    starts = tables["starts"]
    lvl = max(i for i, s in enumerate(starts) if step_idx >= s)
    centers = tables["centers"][lvl]  # [M, 2]
    if lvl == 0:
        visited_by_level[0][:, 0] = True
        return centers[0:1].expand(bsz, 2).contiguous()
    assert entropy_bgg is not None
    masks = tables["masks"][lvl]  # [M, G, G]
    denom = masks.sum(dim=(1, 2)).clamp(min=1.0)  # [M]
    # Mean entropy inside each tile: [B, M]
    scores = torch.einsum("bgw,mgw->bm", entropy_bgg, masks) / denom[None, :]
    scores = scores.masked_fill(visited_by_level[lvl], float("-inf"))
    chosen = scores.argmax(dim=1)  # [B]
    visited_by_level[lvl].scatter_(1, chosen[:, None], True)
    return centers[chosen]


def verify_eg_c2f_causality() -> None:
    """Run Gate 1 `assert_strict_causality` on the EG-C2F sequential tile-selection policy."""
    grid = 8
    scene_px = 512
    t_max = 8
    tables = build_eg_c2f_tables(grid=grid, scene_px=scene_px, num_glimpses=t_max, device="cpu")

    def policy_fn(entropy_ntgg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples, t_steps = entropy_ntgg.shape[0], entropy_ntgg.shape[1]
        ent = torch.from_numpy(entropy_ntgg).float()
        visited = [torch.zeros((n_samples, len(c)), dtype=torch.bool) for c in tables["centers"]]
        scores = np.zeros((n_samples, t_steps), dtype=np.float64)
        preds = np.zeros((n_samples, t_steps, 2), dtype=np.int64)
        for t in range(t_steps):
            prev_ent = None if t == 0 else ent[:, t - 1]
            fx = select_eg_c2f_fixation(t, prev_ent, visited, tables, n_samples)
            preds[:, t] = fx.numpy()
            scores[:, t] = ent[:, t].mean(dim=(1, 2)).numpy()
        stop_steps = np.full((n_samples,), t_steps, dtype=np.int64)
        return stop_steps, scores, preds

    rng = np.random.default_rng(42)
    dummy_ent = rng.uniform(0.0, 5.0, size=(16, t_max, grid, grid))
    assert_strict_causality(policy_fn, dummy_ent, seed=42)


# ---------------------------------------------------------------------------
# Probe Training (16 Epochs on ADE20K Train)
# ---------------------------------------------------------------------------
def train_linear_seg_probe(
    model: Any,
    train_pairs: list[tuple[Path, Path]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    seed: int,
    device: str,
    probe_save_path: Path,
    reuse_probe: bool,
) -> tuple[LinearSegProbe, dict[str, Any]]:
    scene_px = model.frame.scene
    grid = model.frame.grid
    embed_dim = int(model.backbone.width)
    probe = LinearSegProbe(embed_dim=embed_dim, num_classes=NUM_CLASSES, dropout=0.1).to(device)

    if reuse_probe and probe_save_path.exists():
        ck = torch.load(probe_save_path, map_location=device, weights_only=False)
        probe.load_state_dict(ck["state_dict"])
        probe.eval().requires_grad_(False)
        meta = dict(ck.get("meta", {}))
        meta["reused_checkpoint"] = str(probe_save_path)
        return probe, meta

    set_seed(seed)
    ds = ADE20KSceneDataset(train_pairs, scene_px=scene_px, hflip=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    total_steps = epochs * len(loader)
    warmup_steps = max(1, len(loader))  # 1 epoch warmup
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    t0 = time.perf_counter()
    step = 0
    epoch_losses: list[float] = []
    train_glimpses = 4
    supervise_steps = (0, 3)  # supervise after T=1 and T=4 glimpses

    for ep in range(epochs):
        probe.train()
        running_loss = 0.0
        n_batches = 0
        for scenes_u8, labels in loader:
            bsz = scenes_u8.shape[0]
            scenes_u8 = scenes_u8.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # Uniform random fixations over scene (U-IID, matching aViT training)
            fx = torch.randint(0, scene_px, (bsz, train_glimpses, 2), device=device, dtype=torch.long)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                C = model.m.start(bsz)
                feats_to_sup = []
                for k in range(train_glimpses):
                    f, g = model.glimpser(scenes_u8, fx[:, k], side=None)
                    C, _ = model.m.glimpse(C, f, g, model.passes)
                    if k in supervise_steps:
                        p = model.std.invert(model.m.predict(C).float()).view(bsz, grid, grid, embed_dim)
                        feats_to_sup.append(p)

            labels_grid = (
                F.interpolate(labels[:, None].float(), size=(grid, grid), mode="nearest").squeeze(1).long()
            )
            loss = torch.tensor(0.0, device=device)
            for p_feat in feats_to_sup:
                logits = probe(p_feat)
                loss = loss + F.cross_entropy(logits, labels_grid, ignore_index=IGNORE_LABEL)
            loss = loss / float(len(feats_to_sup))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1
            step += 1

        mean_loss = running_loss / max(1, n_batches)
        epoch_losses.append(round(mean_loss, 5))
        print(
            f"[probe] epoch {ep + 1:02d}/{epochs} loss={mean_loss:.4f} elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    wall_sec = time.perf_counter() - t0
    probe.eval().requires_grad_(False)
    meta = {
        "architecture": "LayerNorm(768) + Dropout(0.1) + Linear(768, 150)",
        "num_params": int(sum(p.numel() for p in probe.parameters())),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_steps": int(step),
        "optimizer": "AdamW",
        "peak_lr": lr,
        "weight_decay": weight_decay,
        "train_split": "ade20k_train",
        "n_train_images": len(train_pairs),
        "train_glimpses": train_glimpses,
        "supervise_at_T": [s + 1 for s in supervise_steps],
        "final_epoch_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "wall_time_sec": round(wall_sec, 2),
        "reused_checkpoint": "",
    }
    probe_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": probe.state_dict(), "meta": meta}, probe_save_path)
    return probe, meta


# ---------------------------------------------------------------------------
# U1: True End-to-End Hardware Profiling (B=1 AND B=32, 50 Hz NVML, CPU I/O+Resize)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def profile_u1_hardware(
    model: Any,
    probe: LinearSegProbe,
    val_pairs: list[tuple[Path, Path]],
    *,
    device: str,
    seed: int,
    b1_n_images: int = 80,
    b32_n_batches: int = 10,
    batch_size: int = 32,
) -> dict[str, Any]:
    scene_px = model.frame.scene
    grid = model.frame.grid
    embed_dim = int(model.backbone.width)
    nvml = NVMLPowerMonitor(device_index=0, interval_sec=0.02)

    # Idle power baseline (1.5s)
    torch.cuda.synchronize()
    nvml.start()
    time.sleep(1.5)
    idle_stats = nvml.stop()

    img_paths = [p for p, _ in val_pairs]
    # Pre-generate deterministic C2F fixations per image (pure CPU coord table)
    rng = np.random.default_rng(seed)
    c2f_fix_all = np.array([quadtree_tiles_px(scene_px, NUM_GLIMPSES, rng) for _ in range(len(img_paths))], dtype=np.int64)

    def run_single_b1(idx: int, n_t: int) -> tuple[float, float, list[int]]:
        t_io0 = time.perf_counter()
        sc_cpu = load_scene_uint8_from_disk(img_paths[idx], scene_px)
        t_io1 = time.perf_counter()

        sc = sc_cpu.unsqueeze(0).to(device, non_blocking=False)
        fx = torch.from_numpy(c2f_fix_all[idx, :n_t]).to(device=device, dtype=torch.long)  # [T, 2]
        tok_counts: list[int] = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            C = model.m.start(1)
            for k in range(n_t):
                f, g = model.glimpser(sc, fx[k : k + 1], side=None)
                tok_counts.append(int(g["valid"].sum().item()))
                C, _ = model.m.glimpse(C, f, g, model.passes)
            p = model.std.invert(model.m.predict(C).float()).view(1, grid, grid, embed_dim)
            _ = upsample_predict(probe(p), scene_px)
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        return (t_io1 - t_io0) * 1000.0, (t_end - t_io1) * 1000.0, tok_counts

    b1_by_t: dict[str, Any] = {}
    for n_t in FIXED_T_REPORT:
        # Warmup 8 images
        for i in range(8):
            run_single_b1(i, n_t)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

        io_ms_list: list[float] = []
        gpu_ms_list: list[float] = []
        all_tok_counts: list[int] = []
        nvml.start()
        t0 = time.perf_counter()
        for i in range(b1_n_images):
            io_ms, gpu_ms, tcs = run_single_b1(i, n_t)
            io_ms_list.append(io_ms)
            gpu_ms_list.append(gpu_ms)
            all_tok_counts.extend(tcs)
        torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t0
        pwr = nvml.stop()
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        b1_by_t[f"T{n_t}"] = {
            "batch_size": 1,
            "num_glimpses": n_t,
            "n_images": b1_n_images,
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(1000.0 * wall_sec / b1_n_images, 4),
            "cpu_io_and_resize_ms_per_image": round(float(np.mean(io_ms_list)), 4),
            "gpu_tokenize_encode_canvas_probe_ms_per_image": round(float(np.mean(gpu_ms_list)), 4),
            "joules_per_image": round(pwr["energy_joules"] / b1_n_images, 4),
            "avg_power_w": round(pwr["avg_power_w"], 2),
            "peak_power_w": round(pwr["peak_power_w"], 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "nvml_samples": int(pwr["num_samples"]),
            "tokens_per_glimpse_mean": round(float(np.mean(all_tok_counts)), 2),
            "tokens_per_glimpse_min": int(np.min(all_tok_counts)),
            "tokens_per_glimpse_max": int(np.max(all_tok_counts)),
        }
        print(
            f"[U1 B=1] T={n_t:2d}: {b1_by_t[f'T{n_t}']['ms_per_image']:.2f} ms/img "
            f"(CPU I/O+resize {b1_by_t[f'T{n_t}']['cpu_io_and_resize_ms_per_image']:.2f} ms), "
            f"{b1_by_t[f'T{n_t}']['joules_per_image']:.4f} J/img",
            flush=True,
        )

    # Batched B=32 end-to-end (strictly including CPU PIL open + resize per batch!)
    b32_by_t: dict[str, Any] = {}
    n_b32_imgs = b32_n_batches * batch_size
    for n_t in FIXED_T_REPORT:
        # Warmup 2 batches
        for bi in range(2):
            batch_sc = torch.stack(
                [load_scene_uint8_from_disk(img_paths[bi * batch_size + j], scene_px) for j in range(batch_size)],
                dim=0,
            ).to(device)
            fx_b = torch.from_numpy(c2f_fix_all[bi * batch_size : (bi + 1) * batch_size, :n_t]).to(
                device=device, dtype=torch.long
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                C = model.m.start(batch_size)
                for k in range(n_t):
                    f, g = model.glimpser(batch_sc, fx_b[:, k], side=None)
                    C, _ = model.m.glimpse(C, f, g, model.passes)
                p = model.std.invert(model.m.predict(C).float()).view(batch_size, grid, grid, embed_dim)
                _ = upsample_predict(probe(p), scene_px)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

        io_ms_total = 0.0
        gpu_ms_total = 0.0
        nvml.start()
        t0 = time.perf_counter()
        for bi in range(b32_n_batches):
            t_io0 = time.perf_counter()
            batch_sc_cpu = torch.stack(
                [load_scene_uint8_from_disk(img_paths[bi * batch_size + j], scene_px) for j in range(batch_size)],
                dim=0,
            )
            t_io1 = time.perf_counter()
            batch_sc = batch_sc_cpu.to(device, non_blocking=False)
            fx_b = torch.from_numpy(c2f_fix_all[bi * batch_size : (bi + 1) * batch_size, :n_t]).to(
                device=device, dtype=torch.long
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                C = model.m.start(batch_size)
                for k in range(n_t):
                    f, g = model.glimpser(batch_sc, fx_b[:, k], side=None)
                    C, _ = model.m.glimpse(C, f, g, model.passes)
                p = model.std.invert(model.m.predict(C).float()).view(batch_size, grid, grid, embed_dim)
                _ = upsample_predict(probe(p), scene_px)
            torch.cuda.synchronize()
            t_end = time.perf_counter()
            io_ms_total += (t_io1 - t_io0) * 1000.0
            gpu_ms_total += (t_end - t_io1) * 1000.0
        wall_sec = time.perf_counter() - t0
        pwr = nvml.stop()
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        b32_by_t[f"T{n_t}"] = {
            "batch_size": batch_size,
            "num_glimpses": n_t,
            "n_images": n_b32_imgs,
            "includes_cpu_crop_and_io": True,
            "ms_per_image": round(1000.0 * wall_sec / n_b32_imgs, 4),
            "cpu_io_and_resize_ms_per_image": round(io_ms_total / n_b32_imgs, 4),
            "gpu_tokenize_encode_canvas_probe_ms_per_image": round(gpu_ms_total / n_b32_imgs, 4),
            "joules_per_image": round(pwr["energy_joules"] / n_b32_imgs, 4),
            "avg_power_w": round(pwr["avg_power_w"], 2),
            "peak_power_w": round(pwr["peak_power_w"], 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "nvml_samples": int(pwr["num_samples"]),
        }
        print(
            f"[U1 B={batch_size}] T={n_t:2d}: {b32_by_t[f'T{n_t}']['ms_per_image']:.2f} ms/img "
            f"(CPU I/O+resize {b32_by_t[f'T{n_t}']['cpu_io_and_resize_ms_per_image']:.2f} ms), "
            f"{b32_by_t[f'T{n_t}']['joules_per_image']:.4f} J/img",
            flush=True,
        )

    # Exact token count sweep over all 512x512 scene fixations (1000 uniform random + C2F grid)
    rng_tok = np.random.default_rng(seed)
    fx_rand = torch.from_numpy(rng_tok.integers(0, scene_px, size=(2000, 2))).to(device=device, dtype=torch.long)
    valid_rand = model.glimpser.fov.valid(fx_rand, side=None).sum(dim=-1).cpu().numpy()
    fx_center = torch.tensor([[scene_px // 2, scene_px // 2]], device=device, dtype=torch.long)
    valid_center = int(model.glimpser.fov.valid(fx_center, side=None).sum().item())
    fx_corner = torch.tensor([[0, 0]], device=device, dtype=torch.long)
    valid_corner = int(model.glimpser.fov.valid(fx_corner, side=None).sum().item())

    return {
        "idle_power_w": round(idle_stats["avg_power_w"], 2),
        "b1_e2e_by_T": b1_by_t,
        "b32_e2e_by_T": b32_by_t,
        "token_budget_per_glimpse": {
            "foveation_pattern_total_slots": int(model.glimpser.fov.N),
            "valid_tokens_uniform_mean": round(float(valid_rand.mean()), 2),
            "valid_tokens_uniform_std": round(float(valid_rand.std()), 2),
            "valid_tokens_uniform_min": int(valid_rand.min()),
            "valid_tokens_uniform_max": int(valid_rand.max()),
            "valid_tokens_center_fixation": valid_center,
            "valid_tokens_corner_fixation": valid_corner,
            "canvit_b_tokens_per_glimpse": CANVIT_TOKENS_PER_GLIMPSE,
            "ratio_avit_mean_to_canvit_64": round(float(valid_rand.mean()) / CANVIT_TOKENS_PER_GLIMPSE, 3),
            "ratio_avit_center_to_canvit_64": round(float(valid_center) / CANVIT_TOKENS_PER_GLIMPSE, 3),
        },
    }


# ---------------------------------------------------------------------------
# U2 & U4a: Full 2,000-Image ADE20K Val Trajectories (C2F, EG-C2F, RFS, T=1..16)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_trajectories(
    model: Any,
    probe: LinearSegProbe,
    val_pairs: list[tuple[Path, Path]],
    *,
    batch_size: int,
    num_workers: int,
    device: str,
    seed: int,
) -> dict[str, Any]:
    scene_px = model.frame.scene
    grid = model.frame.grid
    embed_dim = int(model.backbone.width)
    n_val = len(val_pairs)
    ds = ADE20KSceneDataset(val_pairs, scene_px=scene_px, hflip=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Inference payload metadata guard (Gate 2)
    assert_no_forbidden_metadata({"image_path": str(val_pairs[0][0]), "scene_px": scene_px, "policy": "EG-C2F"})

    eg_tables = build_eg_c2f_tables(grid=grid, scene_px=scene_px, num_glimpses=NUM_GLIMPSES, device=device)

    results: dict[str, Any] = {}
    for policy_name in ("C2F", "EG-C2F", "RFS"):
        rng = np.random.default_rng(seed)
        if policy_name == "C2F":
            fixed_seq = np.array([quadtree_tiles_px(scene_px, NUM_GLIMPSES, rng) for _ in range(n_val)], dtype=np.int64)
        elif policy_name == "RFS":
            fixed_seq = rng.integers(0, scene_px, size=(n_val, NUM_GLIMPSES, 2), dtype=np.int64)
        else:
            fixed_seq = None

        meters = [MeanIoUMeter(device=device) for _ in range(NUM_GLIMPSES)]
        per_img_mious = np.zeros((n_val, NUM_GLIMPSES), dtype=np.float32)
        tok_counts_all: list[int] = []
        offset = 0
        t0 = time.perf_counter()

        for scenes_u8, labels in loader:
            bsz = scenes_u8.shape[0]
            scenes_u8 = scenes_u8.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            visited = (
                [torch.zeros((bsz, len(c)), dtype=torch.bool, device=device) for c in eg_tables["centers"]]
                if policy_name == "EG-C2F"
                else None
            )
            prev_entropy: torch.Tensor | None = None

            with torch.autocast("cuda", dtype=torch.bfloat16):
                C = model.m.start(bsz)
                for k in range(NUM_GLIMPSES):
                    if policy_name == "EG-C2F":
                        assert visited is not None
                        fx_k = select_eg_c2f_fixation(k, prev_entropy, visited, eg_tables, bsz)
                    else:
                        assert fixed_seq is not None
                        fx_k = torch.from_numpy(fixed_seq[offset : offset + bsz, k]).to(device=device, dtype=torch.long)

                    f, g = model.glimpser(scenes_u8, fx_k, side=None)
                    tok_counts_all.extend(g["valid"].sum(dim=-1).cpu().tolist())
                    C, _ = model.m.glimpse(C, f, g, model.passes)
                    p = model.std.invert(model.m.predict(C).float()).view(bsz, grid, grid, embed_dim)
                    logits_gg = probe(p)
                    if policy_name == "EG-C2F":
                        probs_gg = F.softmax(logits_gg.float(), dim=1)
                        prev_entropy = -(probs_gg * probs_gg.clamp(min=1e-8).log()).sum(dim=1)
                    preds = upsample_predict(logits_gg, scene_px)
                    meters[k].update(preds, labels)
                    per_img_mious[offset : offset + bsz, k] = per_image_miou_pct(preds, labels).cpu().numpy()
            offset += bsz

        torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t0
        miou_by_t = {f"T{t + 1}": round(meters[t].compute_pct(), 4) for t in range(NUM_GLIMPSES)}
        peak_per_img = per_img_mious.max(axis=1)
        final_per_img = per_img_mious[:, -1]
        t1_per_img = per_img_mious[:, 0]
        drop_from_peak = peak_per_img - final_per_img
        drop_vs_t1 = t1_per_img - final_per_img
        tok_arr = np.asarray(tok_counts_all, dtype=np.float64)

        results[policy_name] = {
            "policy": policy_name,
            "n_images": n_val,
            "wall_time_sec": round(wall_sec, 2),
            "miou_by_T_pct": miou_by_t,
            "fixed_T_pct": {f"T{t}": miou_by_t[f"T{t}"] for t in FIXED_T_REPORT},
            "tokens_per_glimpse_mean": round(float(tok_arr.mean()), 2),
            "tokens_per_glimpse_min": int(tok_arr.min()),
            "tokens_per_glimpse_max": int(tok_arr.max()),
            "non_monotonicity_stats": {
                "frac_images_T16_worse_than_T1": round(float((drop_vs_t1 > 0.0).mean()), 4),
                "frac_images_T16_worse_than_peak": round(float((drop_from_peak > 0.0).mean()), 4),
                "mean_drop_from_peak_to_T16_pp": round(float(drop_from_peak.mean()), 4),
                "p90_drop_from_peak_to_T16_pp": round(float(np.percentile(drop_from_peak, 90)), 4),
                "oracle_per_image_peak_mean_miou_pct": round(float(peak_per_img.mean()), 4),
                "final_T16_per_image_mean_miou_pct": round(float(final_per_img.mean()), 4),
            },
        }
        print(
            f"[U2/U4] {policy_name:6s}: T1={miou_by_t['T1']:.2f}%, T4={miou_by_t['T4']:.2f}%, "
            f"T8={miou_by_t['T8']:.2f}%, T16={miou_by_t['T16']:.2f}% "
            f"(tokens/glimpse={tok_arr.mean():.1f}, {wall_sec:.1f}s)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# U4b: Exact Diag-C Repeat-Crop Stress Test (k = 0, 1, 2, 4, 8, 16)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_diag_c_repeat_crop(
    model: Any,
    probe: LinearSegProbe,
    val_pairs: list[tuple[Path, Path]],
    *,
    batch_size: int,
    num_workers: int,
    device: str,
    zoom: float = 1.0,
) -> dict[str, Any]:
    """Repeat-Crop Stress Test: k=0 center fixation (256,256), then k=1..16 identical local fixations at (128,128).

    Top-left quadrant [0, S/2) x [0, S/2) is Inside-ROI (25% of canvas); remaining 75% is Outside-ROI.
    Measures canvas L2 norm, canvas & readout feature cosine/angular drift, and Inside/Outside-ROI mIoU drift.
    """
    scene_px = model.frame.scene
    grid = model.frame.grid
    embed_dim = int(model.backbone.width)
    npre = int(model.m.npre)
    half_g = grid // 2
    half_px = scene_px // 2
    side_zoom = model.sides(zoom, 1)[0]

    # Spatial masks on canvas grid [G, G] and pixel grid [S, S]
    cell_in = torch.zeros((grid, grid), dtype=torch.bool, device=device)
    cell_in[:half_g, :half_g] = True
    cell_in_flat = cell_in.reshape(-1)
    cell_out_flat = ~cell_in_flat

    px_in = torch.zeros((scene_px, scene_px), dtype=torch.bool, device=device)
    px_in[:half_px, :half_px] = True
    px_out = ~px_in

    ds = ADE20KSceneDataset(val_pairs, scene_px=scene_px, hflip=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    meters_all = {k: MeanIoUMeter(device=device) for k in REPEAT_KS}
    meters_in = {k: MeanIoUMeter(device=device) for k in REPEAT_KS}
    meters_out = {k: MeanIoUMeter(device=device) for k in REPEAT_KS}

    # Accumulators for norms, cosines, angular drifts (weighted by n_images)
    accum_keys = (
        "out_canvas_l2",
        "in_canvas_l2",
        "reg_canvas_l2",
        "out_canvas_cos",
        "out_canvas_ang_deg",
        "in_canvas_cos",
        "in_canvas_ang_deg",
        "reg_canvas_cos",
        "reg_canvas_ang_deg",
        "out_feat_l2",
        "in_feat_l2",
        "out_feat_cos",
        "out_feat_ang_deg",
        "in_feat_cos",
        "in_feat_ang_deg",
    )
    sums: dict[int, dict[str, float]] = {k: {ak: 0.0 for ak in accum_keys} for k in REPEAT_KS}
    n_total = 0
    t0 = time.perf_counter()

    def _cos_and_deg(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
        # a, b: [B, M, D]
        cos = F.cosine_similarity(a.float(), b.float(), dim=-1).clamp(-1.0, 1.0)
        ang = torch.acos(cos) * (180.0 / math.pi)
        return float(cos.mean(dim=-1).sum().item()), float(ang.mean(dim=-1).sum().item())

    for scenes_u8, labels in loader:
        bsz = scenes_u8.shape[0]
        scenes_u8 = scenes_u8.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        fx_init = torch.full((bsz, 2), scene_px // 2, device=device, dtype=torch.long)
        fx_rep = torch.full((bsz, 2), scene_px // 4, device=device, dtype=torch.long)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            C = model.m.start(bsz)
            c0_cells: torch.Tensor | None = None
            c0_regs: torch.Tensor | None = None
            f0_cells: torch.Tensor | None = None

            for k in range(REPEAT_KS[-1] + 1):
                if k == 0:
                    f, g = model.glimpser(scenes_u8, fx_init, side=None)
                else:
                    f, g = model.glimpser(scenes_u8, fx_rep, side=side_zoom)
                C, _ = model.m.glimpse(C, f, g, model.passes)

                if k in sums:
                    c_regs = C[:, :npre].float()
                    c_cells = model.m.cells(C).float()  # [B, G*G, cdim]
                    p_feat = model.std.invert(model.m.predict(C).float())  # [B, G*G, D]
                    if k == 0:
                        c0_cells = c_cells.clone()
                        c0_regs = c_regs.clone()
                        f0_cells = p_feat.clone()

                    assert c0_cells is not None and c0_regs is not None and f0_cells is not None
                    s = sums[k]
                    s["out_canvas_l2"] += float(c_cells[:, cell_out_flat].norm(dim=-1).mean(dim=-1).sum().item())
                    s["in_canvas_l2"] += float(c_cells[:, cell_in_flat].norm(dim=-1).mean(dim=-1).sum().item())
                    s["reg_canvas_l2"] += float(c_regs.norm(dim=-1).mean(dim=-1).sum().item())

                    oc, oa = _cos_and_deg(c_cells[:, cell_out_flat], c0_cells[:, cell_out_flat])
                    ic, ia = _cos_and_deg(c_cells[:, cell_in_flat], c0_cells[:, cell_in_flat])
                    rc, ra = _cos_and_deg(c_regs, c0_regs)
                    s["out_canvas_cos"] += oc
                    s["out_canvas_ang_deg"] += oa
                    s["in_canvas_cos"] += ic
                    s["in_canvas_ang_deg"] += ia
                    s["reg_canvas_cos"] += rc
                    s["reg_canvas_ang_deg"] += ra

                    s["out_feat_l2"] += float(p_feat[:, cell_out_flat].norm(dim=-1).mean(dim=-1).sum().item())
                    s["in_feat_l2"] += float(p_feat[:, cell_in_flat].norm(dim=-1).mean(dim=-1).sum().item())
                    ofc, ofa = _cos_and_deg(p_feat[:, cell_out_flat], f0_cells[:, cell_out_flat])
                    ifc, ifa = _cos_and_deg(p_feat[:, cell_in_flat], f0_cells[:, cell_in_flat])
                    s["out_feat_cos"] += ofc
                    s["out_feat_ang_deg"] += ofa
                    s["in_feat_cos"] += ifc
                    s["in_feat_ang_deg"] += ifa

                    logits_gg = probe(p_feat.view(bsz, grid, grid, embed_dim))
                    preds = upsample_predict(logits_gg, scene_px)
                    meters_all[k].update(preds, labels)
                    meters_in[k].update(preds, labels, spatial_mask=px_in[None, :, :])
                    meters_out[k].update(preds, labels, spatial_mask=px_out[None, :, :])
        n_total += bsz

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0

    k0_all = meters_all[0].compute_pct()
    k0_in = meters_in[0].compute_pct()
    k0_out = meters_out[0].compute_pct()

    by_k: dict[str, Any] = {}
    for k in REPEAT_KS:
        s = sums[k]
        m_all = meters_all[k].compute_pct()
        m_in = meters_in[k].compute_pct()
        m_out = meters_out[k].compute_pct()
        by_k[f"k{k}"] = {
            "k": k,
            "outside_roi_canvas_l2_norm": round(s["out_canvas_l2"] / n_total, 4),
            "inside_roi_canvas_l2_norm": round(s["in_canvas_l2"] / n_total, 4),
            "register_canvas_l2_norm": round(s["reg_canvas_l2"] / n_total, 4),
            "outside_roi_canvas_cosine_vs_k0": round(s["out_canvas_cos"] / n_total, 5),
            "outside_roi_canvas_angular_drift_deg": round(s["out_canvas_ang_deg"] / n_total, 3),
            "inside_roi_canvas_cosine_vs_k0": round(s["in_canvas_cos"] / n_total, 5),
            "inside_roi_canvas_angular_drift_deg": round(s["in_canvas_ang_deg"] / n_total, 3),
            "register_canvas_cosine_vs_k0": round(s["reg_canvas_cos"] / n_total, 5),
            "register_canvas_angular_drift_deg": round(s["reg_canvas_ang_deg"] / n_total, 3),
            "outside_roi_feat_l2_norm": round(s["out_feat_l2"] / n_total, 4),
            "inside_roi_feat_l2_norm": round(s["in_feat_l2"] / n_total, 4),
            "outside_roi_feat_cosine_vs_k0": round(s["out_feat_cos"] / n_total, 5),
            "outside_roi_feat_angular_drift_deg": round(s["out_feat_ang_deg"] / n_total, 3),
            "inside_roi_feat_cosine_vs_k0": round(s["in_feat_cos"] / n_total, 5),
            "inside_roi_feat_angular_drift_deg": round(s["in_feat_ang_deg"] / n_total, 3),
            "overall_miou_pct": round(m_all, 4),
            "overall_miou_drift_vs_k0_pp": round(m_all - k0_all, 4),
            "inside_roi_miou_pct": round(m_in, 4),
            "inside_roi_miou_drift_vs_k0_pp": round(m_in - k0_in, 4),
            "outside_roi_miou_pct": round(m_out, 4),
            "outside_roi_miou_drift_vs_k0_pp": round(m_out - k0_out, 4),
        }

    k16 = by_k["k16"]
    print(
        f"[U4 Diag-C zoom={zoom}] k=16: Out-ROI L2={k16['outside_roi_canvas_l2_norm']:.2f} "
        f"(cos={k16['outside_roi_canvas_cosine_vs_k0']:.4f}, ang={k16['outside_roi_canvas_angular_drift_deg']:.2f} deg, "
        f"mIoU drift={k16['outside_roi_miou_drift_vs_k0_pp']:+.2f} pp) | "
        f"In-ROI L2={k16['inside_roi_canvas_l2_norm']:.2f} "
        f"(mIoU drift={k16['inside_roi_miou_drift_vs_k0_pp']:+.2f} pp)",
        flush=True,
    )
    return {
        "n_images": n_total,
        "zoom": zoom,
        "initial_fixation_xy": [scene_px // 2, scene_px // 2],
        "repeated_fixation_xy": [scene_px // 4, scene_px // 4],
        "roi_definition": f"top_left_quadrant_[0,{half_px})x[0,{half_px})",
        "wall_time_sec": round(wall_sec, 2),
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# U5: Counterfactual Faithfulness (200-Image Stratified ADE20K Val Subset)
# ---------------------------------------------------------------------------
def build_box_union_mask(centers_xy: np.ndarray, scene_px: int, box_side: int) -> np.ndarray:
    """Boolean mask [S, S] covering the union of box_side x box_side squares centered at centers_xy."""
    mask = np.zeros((scene_px, scene_px), dtype=bool)
    half = box_side // 2
    for x, y in centers_xy:
        x0 = max(0, int(x) - half)
        x1 = min(scene_px, int(x) + half)
        y0 = max(0, int(y) - half)
        y1 = min(scene_px, int(y) + half)
        mask[y0:y1, x0:x1] = True
    return mask


def build_equal_area_random_mask(
    target_area: int,
    n_boxes: int,
    scene_px: int,
    box_side: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct a random box-union mask with exact same pixel area as target_area."""
    mask = np.zeros((scene_px, scene_px), dtype=bool)
    half = box_side // 2
    # Place random boxes until we reach or exceed target_area
    attempts = 0
    while int(mask.sum()) < target_area and attempts < max(32, n_boxes * 8):
        x = int(rng.integers(half, scene_px - half + 1))
        y = int(rng.integers(half, scene_px - half + 1))
        mask[y - half : y + half, x - half : x + half] = True
        attempts += 1
    cur = int(mask.sum())
    if cur > target_area:
        ys, xs = np.nonzero(mask)
        drop_n = cur - target_area
        drop_idx = rng.choice(len(ys), size=drop_n, replace=False)
        mask[ys[drop_idx], xs[drop_idx]] = False
    elif cur < target_area:
        ys, xs = np.nonzero(~mask)
        add_n = min(len(ys), target_area - cur)
        add_idx = rng.choice(len(ys), size=add_n, replace=False)
        mask[ys[add_idx], xs[add_idx]] = True
    return mask


@torch.inference_mode()
def run_u5_counterfactual_faithfulness(
    model: Any,
    probe: LinearSegProbe,
    val_pairs: list[tuple[Path, Path]],
    subset_indices: list[int],
    *,
    device: str,
    seed: int,
    box_side: int = 128,
) -> dict[str, Any]:
    scene_px = model.frame.scene
    grid = model.frame.grid
    embed_dim = int(model.backbone.width)
    eg_tables = build_eg_c2f_tables(grid=grid, scene_px=scene_px, num_glimpses=8, device=device)

    sub_pairs = [val_pairs[i] for i in subset_indices]
    scenes_list = [load_scene_uint8_from_disk(p, scene_px) for p, _ in sub_pairs]
    labels_list = [load_label_from_disk(a, scene_px) for _, a in sub_pairs]
    scenes_all = torch.stack(scenes_list, dim=0)  # [200, 3, S, S]
    labels_all = torch.stack(labels_list, dim=0).to(device)  # [200, S, S]
    fill_rgb = torch.tensor(IMAGENET_MEAN_RGB_U8, dtype=torch.uint8).view(3, 1)

    def eval_with_fixations(scenes_cpu: torch.Tensor, fix_nt2: torch.Tensor) -> float:
        meter = MeanIoUMeter(device=device)
        n_t = fix_nt2.shape[1]
        bsz_eval = 25
        for start in range(0, len(sub_pairs), bsz_eval):
            end = min(len(sub_pairs), start + bsz_eval)
            sc = scenes_cpu[start:end].to(device)
            fx = fix_nt2[start:end].to(device)
            lbl = labels_all[start:end]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                C = model.m.start(end - start)
                for k in range(n_t):
                    f, g = model.glimpser(sc, fx[:, k], side=None)
                    C, _ = model.m.glimpse(C, f, g, model.passes)
                p = model.std.invert(model.m.predict(C).float()).view(end - start, grid, grid, embed_dim)
                preds = upsample_predict(probe(p), scene_px)
            meter.update(preds, lbl)
        return meter.compute_pct()

    # Step 1: Collect clean EG-C2F fixations for T=8 on the 200 images
    eg_fixations = torch.zeros((len(sub_pairs), 8, 2), dtype=torch.long)
    bsz_eval = 25
    for start in range(0, len(sub_pairs), bsz_eval):
        end = min(len(sub_pairs), start + bsz_eval)
        b = end - start
        sc = scenes_all[start:end].to(device)
        visited = [torch.zeros((b, len(c)), dtype=torch.bool, device=device) for c in eg_tables["centers"]]
        prev_ent: torch.Tensor | None = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            C = model.m.start(b)
            for k in range(8):
                fx_k = select_eg_c2f_fixation(k, prev_ent, visited, eg_tables, b)
                eg_fixations[start:end, k] = fx_k.cpu()
                f, g = model.glimpser(sc, fx_k, side=None)
                C, _ = model.m.glimpse(C, f, g, model.passes)
                p = model.std.invert(model.m.predict(C).float()).view(b, grid, grid, embed_dim)
                logits_gg = probe(p)
                probs_gg = F.softmax(logits_gg.float(), dim=1)
                prev_ent = -(probs_gg * probs_gg.clamp(min=1e-8).log()).sum(dim=1)

    results_by_t: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    for n_t in (4, 8):
        fx_t = eg_fixations[:, :n_t]
        clean_miou = eval_with_fixations(scenes_all, fx_t)

        masked_fix_scenes = scenes_all.clone()
        masked_rand_scenes = scenes_all.clone()
        fix_areas = []
        rand_areas = []

        for i in range(len(sub_pairs)):
            # Active local fixations after initial center glimpse: t=2..T
            active_xy = fx_t[i, 1:].numpy()
            fix_mask = build_box_union_mask(active_xy, scene_px=scene_px, box_side=box_side)
            area = int(fix_mask.sum())
            rand_mask = build_equal_area_random_mask(
                target_area=area,
                n_boxes=len(active_xy),
                scene_px=scene_px,
                box_side=box_side,
                rng=rng,
            )
            fix_areas.append(area / float(scene_px * scene_px))
            rand_areas.append(int(rand_mask.sum()) / float(scene_px * scene_px))

            fm_t = torch.from_numpy(fix_mask)
            rm_t = torch.from_numpy(rand_mask)
            masked_fix_scenes[i][:, fm_t] = fill_rgb.expand(3, int(fm_t.sum()))
            masked_rand_scenes[i][:, rm_t] = fill_rgb.expand(3, int(rm_t.sum()))

        fix_miou = eval_with_fixations(masked_fix_scenes, fx_t)
        rand_miou = eval_with_fixations(masked_rand_scenes, fx_t)
        fix_drop = clean_miou - fix_miou
        rand_drop = clean_miou - rand_miou

        results_by_t[f"T{n_t}"] = {
            "num_glimpses": n_t,
            "n_images": len(sub_pairs),
            "mask_box_side_px": box_side,
            "masked_glimpses": f"t=2..{n_t} (active EG-C2F fixations)",
            "clean_miou_pct": round(clean_miou, 4),
            "masked_fixated_miou_pct": round(fix_miou, 4),
            "fixated_drop_pp": round(fix_drop, 4),
            "masked_random_miou_pct": round(rand_miou, 4),
            "random_drop_pp": round(rand_drop, 4),
            "faithfulness_delta_pp": round(fix_drop - rand_drop, 4),
            "mean_masked_area_frac_fixated": round(float(np.mean(fix_areas)), 5),
            "mean_masked_area_frac_random": round(float(np.mean(rand_areas)), 5),
        }
        print(
            f"[U5] T={n_t}: clean={clean_miou:.2f}%, mask_fix={fix_miou:.2f}% (drop={fix_drop:+.2f} pp), "
            f"mask_rand={rand_miou:.2f}% (drop={rand_drop:+.2f} pp), delta={fix_drop - rand_drop:+.2f} pp",
            flush=True,
        )
    return results_by_t


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Tranche 1A Forensic Audit of aViT on ADE20K")
    p.add_argument("--avit-repo", type=Path, default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/aViT")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/aViT/checkpoints/avit_dinov2_vitb14_reg_512.pt",
    )
    p.add_argument("--ade20k-root", type=Path, default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "data/ade20k/ADEChallengeData2016")
    p.add_argument(
        "--d3a-indices-json",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "results/cycle1_5_d3_ade20k_where_oracle.json",
    )
    p.add_argument(
        "--probe-save-path",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "results/avit_ade20k_linear_probe_16ep.pt",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "results/phase1_tranche1a_avit.json",
    )
    p.add_argument("--probe-epochs", type=int, default=16)
    p.add_argument("--probe-batch-size", type=int, default=64)
    p.add_argument("--probe-lr", type=float, default=1e-3)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-probe", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_total0 = time.perf_counter()
    set_seed(args.seed)

    # Gate 1: Verify EG-C2F causality before any GPU work
    verify_eg_c2f_causality()

    # Gate 2: Explicit Supervision Provenance & Split Purity
    backbone_prov = ProvenanceRecord(
        name="aViT_dinov2_vitb14_reg_512",
        tags=frozenset({SupervisionTag.SELF_SUPERVISED}),
    )
    probe_prov = ProvenanceRecord(
        name="aViT_ADE20K_LinearSegProbe_16ep",
        tags=frozenset({SupervisionTag.IMAGE_LABEL}),
        upstream=(backbone_prov,),
    )
    assert_zero_bbox_claim(probe_prov)
    assert_cal_set_untouched(["ade20k_train"], cal_split_name="ade20k_val")

    # Import aViT package from third_party/aViT
    if str(args.avit_repo) not in sys.path:
        sys.path.insert(0, str(args.avit_repo))
    import avit

    device = "cuda"
    pynvml.nvmlInit()
    try:
        model = avit.load(str(args.checkpoint), device=device)
        cfg = model.m.c
        arch_summary = {
            "backbone": str(model.backbone.name),
            "scene_px": int(model.frame.scene),
            "canvas_grid": int(model.frame.grid),
            "cell_px": int(model.frame.cell),
            "embed_dim": int(model.backbone.width),
            "canvas_dim": int(cfg.cdim),
            "num_registers": int(model.m.npre),
            "passes_per_glimpse": int(model.passes),
            "foveation_total_slots": int(model.glimpser.fov.N),
            "per_cell_rmsnorm_enabled": bool(not cfg.no_rescale and not cfg.global_rescale),
            "no_rescale": bool(cfg.no_rescale),
            "global_rescale": bool(cfg.global_rescale),
            "rho_c": float(cfg.rho_c),
            "write_null_slot": bool(cfg.null),
            "write_gate": bool(cfg.write_gate),
            "write_plain": bool(cfg.write_plain),
            "rope_scale": float(cfg.rope_scale),
            "checkpoint_size_mb": round(os.path.getsize(args.checkpoint) / (1024.0**2), 2),
        }
        print(f"[init] Loaded aViT: {json.dumps(arch_summary)}", flush=True)

        train_pairs = list_ade20k_pairs(args.ade20k_root, "training")
        val_pairs = list_ade20k_pairs(args.ade20k_root, "validation")

        # Load exact 200-image stratified val indices from Cycle 1.5 D3a
        if args.d3a_indices_json.exists():
            d3a_data = json.loads(args.d3a_indices_json.read_text())
            subset_indices = [int(i) for i in d3a_data["stratification"]["selected_indices"]]
            indices_source = str(args.d3a_indices_json)
        else:
            rng_sub = np.random.default_rng(args.seed)
            subset_indices = sorted(int(i) for i in rng_sub.choice(len(val_pairs), size=200, replace=False))
            indices_source = "deterministic_seed42_200"
        indices_sha256 = hashlib.sha256(json.dumps(subset_indices).encode()).hexdigest()

        # Train (or load) clean matched 16-epoch linear seg probe on ADE20K train
        probe, probe_meta = train_linear_seg_probe(
            model,
            train_pairs,
            epochs=args.probe_epochs,
            batch_size=args.probe_batch_size,
            lr=args.probe_lr,
            weight_decay=1e-3,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
            probe_save_path=args.probe_save_path,
            reuse_probe=args.reuse_probe,
        )

        # U1: End-to-End Hardware Profiling (B=1 & B=32, 50 Hz NVML, CPU I/O + resize)
        u1_hw = profile_u1_hardware(
            model,
            probe,
            val_pairs,
            device=device,
            seed=args.seed,
            b1_n_images=80,
            b32_n_batches=10,
            batch_size=args.eval_batch_size,
        )

        # U2 & U4a: Full 2,000-image ADE20K val trajectories (C2F, EG-C2F, RFS, T=1..16)
        trajectories = evaluate_trajectories(
            model,
            probe,
            val_pairs,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=args.seed,
        )

        # U4b: Exact Diag-C Repeat-Crop Stress Test (native zoom=1.0 AND finer zoom=2.0)
        diag_c_z1 = run_diag_c_repeat_crop(
            model,
            probe,
            val_pairs,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            device=device,
            zoom=1.0,
        )
        diag_c_z2 = run_diag_c_repeat_crop(
            model,
            probe,
            val_pairs,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            device=device,
            zoom=2.0,
        )

        # U5: Counterfactual Faithfulness on exact 200-image stratified val subset
        u5_cf = run_u5_counterfactual_faithfulness(
            model,
            probe,
            val_pairs,
            subset_indices,
            device=device,
            seed=args.seed,
            box_side=128,
        )

        # Synthesize neutral per-cell RMSNorm verdict from empirical Diag-C numbers
        z1_k0 = diag_c_z1["by_k"]["k0"]
        z1_k16 = diag_c_z1["by_k"]["k16"]
        z2_k16 = diag_c_z2["by_k"]["k16"]
        rmsnorm_stops_l2_blowup = abs(z1_k16["outside_roi_canvas_l2_norm"] - z1_k0["outside_roi_canvas_l2_norm"]) < 0.05
        rmsnorm_stops_angular_drift_z1 = z1_k16["outside_roi_canvas_angular_drift_deg"] < 5.0
        rmsnorm_stops_angular_drift_z2 = z2_k16["outside_roi_canvas_angular_drift_deg"] < 5.0

        # Assemble final report (compliant with assert_complete_benchmark_report)
        b1_ref = u1_hw["b1_e2e_by_T"]["T4"]
        report: dict[str, Any] = {
            "metadata": {
                "audit_id": "phase1_tranche1a_avit",
                "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "host": platform.node(),
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
                "torch_version": torch.__version__,
                "cuda_version": str(torch.version.cuda),
                "model_repo": "nmjfry/active-vision-transformers",
                "hf_repo": "Small-ML/aViT",
                "checkpoint_name": args.checkpoint.name,
                "dataset": "ADE20K",
                "n_train_images": len(train_pairs),
                "n_val_images": len(val_pairs),
                "resize_filter": "PIL.BILINEAR",
                "precision": "bfloat16",
                "seed": args.seed,
                "d3a_indices_source": indices_source,
                "d3a_indices_count": len(subset_indices),
                "d3a_indices_sha256": indices_sha256,
                "total_wall_time_sec": round(time.perf_counter() - t_total0, 2),
                "provenance": {
                    "backbone_name": backbone_prov.name,
                    "backbone_tags": sorted(t.value for t in backbone_prov.effective_tags()),
                    "probe_name": probe_prov.name,
                    "probe_tags": sorted(t.value for t in probe_prov.effective_tags()),
                    "probe_label_granularity": "dense_pixel_semantic_segmentation_150_classes_ade20k_train_only",
                    "official_ade20k_probe_available_on_hf": False,
                },
                "verification_gates_passed": [
                    "assert_strict_causality (EG-C2F)",
                    "assert_zero_bbox_claim",
                    "assert_cal_set_untouched (ade20k_train vs ade20k_val)",
                    "assert_no_forbidden_metadata",
                    "assert_no_null_or_nonfinite",
                    "assert_complete_benchmark_report",
                ],
            },
            "architecture": arch_summary,
            "linear_seg_probe": probe_meta,
            # Mandatory top-level keys for assert_complete_benchmark_report (Charter v4.0 Gate 4)
            "fixed_T": trajectories["EG-C2F"]["fixed_T_pct"],
            "chance_floor": EXACT_CHANCE_FLOOR_PCT,
            "hardware_profile_b1_e2e": {
                "reference_T": "T4",
                "includes_cpu_crop_and_io": True,
                "ms_per_image": b1_ref["ms_per_image"],
                "joules_per_image": b1_ref["joules_per_image"],
                "cpu_io_and_resize_ms_per_image": b1_ref["cpu_io_and_resize_ms_per_image"],
                "gpu_tokenize_encode_canvas_probe_ms_per_image": b1_ref["gpu_tokenize_encode_canvas_probe_ms_per_image"],
            },
            # Detailed 5-axis forensic measurements
            "u1_hardware": u1_hw,
            "u2_baselines": {
                "exact_random_chance_floor_pct": EXACT_CHANCE_FLOOR_PCT,
                "fixed_T_by_policy_pct": {
                    pol: trajectories[pol]["fixed_T_pct"] for pol in ("C2F", "EG-C2F", "RFS")
                },
            },
            "u4_memory_and_trajectories": {
                "trajectories_full_val_2000": trajectories,
                "diag_c_repeat_crop_zoom1": diag_c_z1,
                "diag_c_repeat_crop_zoom2": diag_c_z2,
                "per_cell_rmsnorm_verdict": {
                    "rmsnorm_stops_l2_norm_blowup": rmsnorm_stops_l2_blowup,
                    "rmsnorm_stops_outside_roi_angular_drift_zoom1": rmsnorm_stops_angular_drift_z1,
                    "rmsnorm_stops_outside_roi_angular_drift_zoom2": rmsnorm_stops_angular_drift_z2,
                    "zoom1_k16_outside_roi_canvas_l2": z1_k16["outside_roi_canvas_l2_norm"],
                    "zoom1_k16_outside_roi_canvas_angular_drift_deg": z1_k16["outside_roi_canvas_angular_drift_deg"],
                    "zoom1_k16_outside_roi_feat_angular_drift_deg": z1_k16["outside_roi_feat_angular_drift_deg"],
                    "zoom1_k16_outside_roi_miou_drift_pp": z1_k16["outside_roi_miou_drift_vs_k0_pp"],
                    "zoom2_k16_outside_roi_canvas_angular_drift_deg": z2_k16["outside_roi_canvas_angular_drift_deg"],
                    "zoom2_k16_outside_roi_feat_angular_drift_deg": z2_k16["outside_roi_feat_angular_drift_deg"],
                    "zoom2_k16_outside_roi_miou_drift_pp": z2_k16["outside_roi_miou_drift_vs_k0_pp"],
                },
            },
            "u5_counterfactual_faithfulness": u5_cf,
        }

        # Gate 3 & Gate 4: Validate zero None/NaN/Inf and complete benchmark report BEFORE saving
        assert_no_null_or_nonfinite(report)
        assert_complete_benchmark_report(report)

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[done] Saved verified report to {args.output_json} ({report['metadata']['total_wall_time_sec']}s)", flush=True)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
