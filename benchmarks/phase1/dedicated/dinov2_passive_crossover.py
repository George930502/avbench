#!/usr/bin/env python3
"""Phase 1 Tranche 1A: Passive Single-Pass vs. Active Vision Hardware & Accuracy Crossover (U1 + U2).

Research Charter v4.0 compliant audit for frozen `facebook/dinov2-with-registers-base` on ADE20K:
  - U1 (End-to-End Passive Resolution Scaling):
      Measures true end-to-end (including CPU JPEG decode, resize, normalize, H2D transfer,
      `includes_cpu_crop_and_io: true`) AND GPU-only forward latency (ms/img), 50 Hz NVML
      energy (J/img), peak VRAM (GB), and exact patch/total token counts across nominal
      resolutions [224, 392, 512, 1024, 2048, 4096] (patch-14 aligned: [224, 392, 518, 1022,
      2044, 4088]) at both B=1 and highest clean power-of-2 batch <= 32 fitting in VRAM.
  - U1/U2 (ADE20K Single-Pass Passive Accuracy Parity):
      Trains 16-epoch CanViT-parity linear segmentation probes (LayerNorm + Dropout(0.1) +
      BatchNorm2d + Conv2d(768, 150, 1); exact 118,422 parameters matching CanViT & single-band
      MSB) on ADE20K train (20,210 images) and evaluates single-pass passive DINOv2-B/14 at
      [112, 224, 392, 518] px on ADE20K val (2,000 images), reporting mIoU, B=1 & batched E2E
      ms/img and J/img, Fixed-T (T=1) parity, exact chance floor (1/150 = 0.6667%), and neutral
      comparison against CanViT-B and Pyramid-MSB baselines.
  - U2 (New-Pixel vs. Upsample/Re-Tokenize Control, inspired by arXiv:2611.26904):
      Evaluates single-pass 518 px passive DINOv2-B/14 on ADE20K val (2,000 images) under:
        (a) Native 518 px images (1,369 patch tokens),
        (b) 112 px downsampled then bicubic-upsampled back to 518 px (1,369 patch tokens,
            ZERO new pixels vs. 112 px),
        (c) Native 112 px images (64 patch tokens),
      decomposing total mIoU gain into re-tokenization/upsampling vs. truly new high-res pixels.

Quality gates:
  - Imports and enforces `assert_no_null_or_nonfinite` and `assert_complete_benchmark_report`
    from `experiments/tests/verify_scientific_invariants.py` before writing JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
import transformers
from canvit_pytorch.benchmarks import ade20k
from canvit_pytorch.benchmarks.ade20k.classes import IGNORE_LABEL, NUM_CLASSES
from canvit_pytorch.benchmarks.ade20k.dataset import ADE20kDataset, decode_annotation
from canvit_pytorch.preprocess import IMAGENET_MEAN, IMAGENET_STD
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm
from transformers import AutoModel

# Ensure verify_scientific_invariants is importable both in local repo layout
# (`experiments/scripts/` -> `experiments/tests/`) and remote layout (`~/active-vision-exp/scripts/` -> `../tests/`).
_TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

try:
    from avbench.core.invariants import (
        assert_complete_benchmark_report,
        assert_no_null_or_nonfinite,
    )
except ImportError:
    from verify_scientific_invariants import (
        assert_complete_benchmark_report,
        assert_no_null_or_nonfinite,
    )

DEFAULT_DINOV2_REPO = "facebook/dinov2-with-registers-base"
DEFAULT_ADE20K_ROOT = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "data/ade20k/ADEChallengeData2016")
DEFAULT_CANVIT_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/ade20k_canvit_baseline_pro6000.json")
DEFAULT_MSB_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/cycle2_5_diag_b_msb_monotone_fusion.json")
DEFAULT_OUTPUT_JSON = os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/phase1_tranche1a_passive_crossover.json")

PATCH_SIZE = 14
SCENE_EVAL_PX = 512
EXACT_CHANCE_FLOOR_PCT = round(100.0 / float(NUM_CLASSES), 4)  # 1/150 = 0.6667%

# Nominal target resolutions -> nearest multiple of 14 for patch-14 ViT
U1_NOMINAL_TO_ACTUAL_RES: list[tuple[int, int]] = [
    (224, 224),
    (392, 392),
    (512, 518),
    (1024, 1022),
    (2048, 2044),
    (4096, 4088),
]

PROBE_RESOLUTIONS: list[int] = [112, 224, 392, 518]
BATCH_CANDIDATES: list[int] = [32, 16, 8, 4, 2, 1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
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
# Frozen DINOv2-B/14 Backbone & CanViT-Parity Linear Probe
# ---------------------------------------------------------------------------


class FrozenDINOv2Encoder(nn.Module):
    """Frozen `facebook/dinov2-with-registers-base` patch-grid encoder supporting arbitrary mult-of-14 resolutions."""

    def __init__(self, model_name: str = DEFAULT_DINOV2_REPO, cache_dir: str | None = None) -> None:
        super().__init__()
        if cache_dir is None:
            cache_dir = os.environ.get("HF_HOME")
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            attn_implementation="sdpa",
        )
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        cfg = self.backbone.config
        self.patch_size = int(cfg.patch_size)
        self.embed_dim = int(cfg.hidden_size)
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0))
        self.attn_implementation = str(getattr(cfg, "_attn_implementation", "sdpa"))

    def train(self, mode: bool = True) -> FrozenDINOv2Encoder:
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, pixel_values: Tensor) -> Tensor:
        bsz, _, h_px, w_px = pixel_values.shape
        if h_px % self.patch_size != 0 or w_px % self.patch_size != 0:
            raise ValueError(f"Input {(h_px, w_px)} must be divisible by patch_size={self.patch_size}")
        out = self.backbone(pixel_values=pixel_values)
        tokens = out.last_hidden_state
        patch_tokens = tokens[:, 1 + self.num_register_tokens :, :]
        h_g = h_px // self.patch_size
        w_g = w_px // self.patch_size
        if patch_tokens.shape[1] != h_g * w_g:
            raise RuntimeError(f"Expected {h_g * w_g} patch tokens, got {patch_tokens.shape[1]}")
        # Return [B, Hg, Wg, D] matching CanViTParityProbe input layout
        return patch_tokens.reshape(bsz, h_g, w_g, self.embed_dim).contiguous()


class CanViTParityProbe(nn.Module):
    """Exact CanViT / single-band MSB parity linear probe: LN + Dropout(0.1) + BN2d + 1x1 Conv (118,422 params)."""

    def __init__(self, in_dim: int = 768, num_classes: int = NUM_CLASSES, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.bn = nn.BatchNorm2d(in_dim)
        self.conv = nn.Conv2d(in_dim, num_classes, kernel_size=1)

    def forward(self, feat_grid: Tensor) -> Tensor:
        # feat_grid: [B, Hg, Wg, D] -> logits: [B, C, Hg, Wg]
        x = self.drop(self.norm(feat_grid.float()))
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.bn(x)
        return self.conv(x)


# ---------------------------------------------------------------------------
# ADE20K Datasets & Transforms
# ---------------------------------------------------------------------------


class ScaleJitterTrainTransform:
    """CanViT-parity ADE20K train augmentation: [0.5, 2.0] scale jitter + crop/pad to 518 + hflip."""

    def __init__(self, size_px: int = 518, scale_min: float = 0.5, scale_max: float = 2.0) -> None:
        self.size_px = size_px
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __call__(self, image: Image.Image, label_map: Image.Image) -> tuple[Tensor, Tensor]:
        scale = random.uniform(self.scale_min, self.scale_max)
        new_sz = max(32, round(self.size_px * scale))
        image = TF.resize(image, [new_sz, new_sz], interpolation=TF.InterpolationMode.BILINEAR)
        label_map = TF.resize(label_map, [new_sz, new_sz], interpolation=TF.InterpolationMode.NEAREST)
        if random.random() < 0.5:
            image = TF.hflip(image)
            label_map = TF.hflip(label_map)
        img_t = self.normalize(TF.to_tensor(image))
        lbl_t = decode_annotation(TF.pil_to_tensor(label_map).squeeze(0))

        if new_sz < self.size_px:
            pad_total = self.size_px - new_sz
            pad_top = random.randint(0, pad_total)
            pad_left = random.randint(0, pad_total)
            pad_bottom = pad_total - pad_top
            pad_right = pad_total - pad_left
            img_t = F.pad(img_t, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
            lbl_t = F.pad(lbl_t, (pad_left, pad_right, pad_top, pad_bottom), value=IGNORE_LABEL)
        elif new_sz > self.size_px:
            top = random.randint(0, new_sz - self.size_px)
            left = random.randint(0, new_sz - self.size_px)
            img_t = img_t[:, top : top + self.size_px, left : left + self.size_px]
            lbl_t = lbl_t[top : top + self.size_px, left : left + self.size_px]
        return img_t, lbl_t


class PassiveValDataset(Dataset):
    """ADE20K validation dataset supporting native resolution and U2 downsample->bicubic-upsample control.

    Labels are always resized to `label_size_px` (512) with NEAREST for exact apples-to-apples parity
    with CanViT-B (`s512_c32`/`s512_c64`) and Pyramid-MSB (`s512`).
    """

    def __init__(
        self,
        ade20k_root: Path,
        *,
        input_px: int,
        downsample_first_px: int | None = None,
        label_size_px: int = SCENE_EVAL_PX,
    ) -> None:
        self.img_dir = ade20k_root / "images" / "validation"
        self.ann_dir = ade20k_root / "annotations" / "validation"
        self.img_paths = sorted(self.img_dir.glob("*.jpg"))
        if len(self.img_paths) != 2000:
            raise RuntimeError(f"Expected 2000 ADE20K val images in {self.img_dir}, found {len(self.img_paths)}")
        self.input_px = int(input_px)
        self.downsample_first_px = None if downsample_first_px is None else int(downsample_first_px)
        self.label_size_px = int(label_size_px)
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        img_path = self.img_paths[idx]
        ann_path = self.ann_dir / f"{img_path.stem}.png"
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        with Image.open(ann_path) as lb:
            lbl = lb.copy()

        if self.downsample_first_px is not None:
            rgb = TF.resize(
                rgb,
                [self.downsample_first_px, self.downsample_first_px],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
            rgb = TF.resize(
                rgb,
                [self.input_px, self.input_px],
                interpolation=TF.InterpolationMode.BICUBIC,
            )
        else:
            rgb = TF.resize(rgb, [self.input_px, self.input_px], interpolation=TF.InterpolationMode.BILINEAR)

        lbl = TF.resize(lbl, [self.label_size_px, self.label_size_px], interpolation=TF.InterpolationMode.NEAREST)
        img_t = self.normalize(TF.to_tensor(rgb))
        lbl_t = decode_annotation(TF.pil_to_tensor(lbl).squeeze(0))
        return img_t, lbl_t


# ---------------------------------------------------------------------------
# Probe Training (16 Epochs, CanViT-Parity, Shared Augmented Batches)
# ---------------------------------------------------------------------------


def train_resolution_probes(
    encoder: FrozenDINOv2Encoder,
    train_dataset: ADE20kDataset,
    *,
    resolutions: list[int],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[int, CanViTParityProbe], dict[str, Any]]:
    """Train 16-epoch CanViTParityProbes (118,422 params each) for each resolution on shared augmented batches."""
    set_seed(seed)
    d = encoder.embed_dim
    probes: dict[int, CanViTParityProbe] = {}
    opts: dict[int, torch.optim.Optimizer] = {}
    scheds: dict[int, torch.optim.lr_scheduler.LambdaLR] = {}
    losses_by_res: dict[int, list[float]] = {r: [] for r in resolutions}

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    total_steps = epochs * len(loader)
    warmup_steps = max(len(loader), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

    for r in resolutions:
        set_seed(seed)
        probe = CanViTParityProbe(in_dim=d, num_classes=NUM_CLASSES, dropout=0.1).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        probes[r] = probe
        opts[r] = opt
        scheds[r] = sched

    train_loss_px = 128
    t0 = time.perf_counter()

    for ep in range(epochs):
        for r in resolutions:
            probes[r].train()
        run_loss = {r: 0.0 for r in resolutions}
        n_batches = 0

        for images, labels in tqdm(loader, desc=f"Passive Probe Train ep {ep + 1}/{epochs}", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            labels_sup = (
                F.interpolate(labels.unsqueeze(1).float(), size=(train_loss_px, train_loss_px), mode="nearest")
                .squeeze(1)
                .long()
            )

            for r in resolutions:
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if images.shape[-1] != r or images.shape[-2] != r:
                        img_r = F.interpolate(images, size=(r, r), mode="bilinear", align_corners=False)
                    else:
                        img_r = images
                    feats = encoder(img_r).detach()

                opts[r].zero_grad(set_to_none=True)
                logits = probes[r](feats)
                logits_up = F.interpolate(
                    logits, size=(train_loss_px, train_loss_px), mode="bilinear", align_corners=False
                )
                loss = F.cross_entropy(logits_up, labels_sup, ignore_index=IGNORE_LABEL)
                loss.backward()
                opts[r].step()
                scheds[r].step()
                run_loss[r] += float(loss.item())

            n_batches += 1

        msg_parts = []
        for r in resolutions:
            ep_loss = round(run_loss[r] / max(n_batches, 1), 5)
            losses_by_res[r].append(ep_loss)
            msg_parts.append(f"r{r}={ep_loss:.4f}")
        print(f"  [Ep {ep + 1:02d}/{epochs}] " + " ".join(msg_parts), flush=True)

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    for r in resolutions:
        probes[r].eval()

    num_params = int(sum(p.numel() for p in probes[resolutions[0]].parameters()))
    train_meta: dict[str, Any] = {
        "train_split": "training",
        "n_train_images": len(train_dataset),
        "augmentation": "ScaleJitter[0.5, 2.0] + Crop/Pad(518) + RandomHFlip(0.5)",
        "train_loss_px": train_loss_px,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "optimizer": "AdamW",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "lr_schedule": "1ep_linear_warmup + CosineAnnealingLR(min_ratio=0.01)",
        "seed": int(seed),
        "wall_time_sec": round(float(wall_sec), 2),
        "probe_architecture": "LayerNorm(768) + Dropout(0.1) + BatchNorm2d(768) + Conv2d(768, 150, 1)",
        "probe_num_params": num_params,
        "matched_to_canvit_and_singleband_msb_params": 118422,
        "exact_param_parity": bool(num_params == 118422),
        "epoch_train_ce_loss_by_res": {str(r): losses_by_res[r] for r in resolutions},
    }
    return probes, train_meta


# ---------------------------------------------------------------------------
# ADE20K Validation Evaluation
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_passive_miou(
    encoder: FrozenDINOv2Encoder,
    probe: CanViTParityProbe,
    dataset: PassiveValDataset,
    *,
    batch_size: int = 32,
    num_workers: int = 8,
    device: torch.device,
) -> float:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    metric = ade20k.MeanIoU(device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            feats = encoder(images)
            logits = probe(feats)
            logits_up = F.interpolate(
                logits.float(), size=(SCENE_EVAL_PX, SCENE_EVAL_PX), mode="bilinear", align_corners=False
            )
            preds = logits_up.argmax(dim=1)
            metric.update(preds, labels)
    val = metric.compute()
    val_f = float(val.item()) if isinstance(val, Tensor) else float(val)
    return round(val_f * 100.0, 4)


# ---------------------------------------------------------------------------
# U1: True End-to-End (CPU JPEG Decode + Resize + Normalize + H2D + GPU) & GPU-Only Profiling
# ---------------------------------------------------------------------------


def _cpu_load_and_preprocess_batch(
    img_paths: list[Path],
    start_idx: int,
    batch_size: int,
    res_px: int,
    normalize: transforms.Normalize,
) -> Tensor:
    n = len(img_paths)
    tensors: list[Tensor] = []
    for i in range(batch_size):
        p = img_paths[(start_idx + i) % n]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        rgb = TF.resize(rgb, [res_px, res_px], interpolation=TF.InterpolationMode.BILINEAR)
        tensors.append(normalize(TF.to_tensor(rgb)))
    return torch.stack(tensors, dim=0)


@torch.inference_mode()
def find_max_clean_batch_size(
    encoder: FrozenDINOv2Encoder,
    probe: CanViTParityProbe,
    res_px: int,
    device: torch.device,
    candidates: list[int] = BATCH_CANDIDATES,
) -> int:
    """Find the highest clean power-of-2 batch size <= 32 that fits cleanly in VRAM."""
    for bsz in candidates:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            x = torch.randn((bsz, 3, res_px, res_px), dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feats = encoder(x)
                _ = probe(feats)
            torch.cuda.synchronize()
            del x, feats
            torch.cuda.empty_cache()
            return bsz
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            continue
    raise RuntimeError(f"Even batch_size=1 OOMed at resolution {res_px}px!")


@torch.inference_mode()
def profile_resolution_mode(
    encoder: FrozenDINOv2Encoder,
    probe: CanViTParityProbe,
    img_paths: list[Path],
    *,
    res_px: int,
    batch_size: int,
    include_cpu_io: bool,
    device: torch.device,
    min_duration_sec: float = 2.5,
    min_iters: int = 3,
    warmup_iters: int = 2,
) -> dict[str, Any]:
    """Profile latency (ms/img), 50 Hz NVML energy (J/img), and peak VRAM (GB)."""
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    gpu_batch: Tensor | None = None
    if not include_cpu_io:
        gpu_batch = _cpu_load_and_preprocess_batch(img_paths, 0, batch_size, res_px, normalize).to(device)
        torch.cuda.synchronize()

    # Warmup
    cursor = 0
    for _ in range(warmup_iters):
        if include_cpu_io:
            x = _cpu_load_and_preprocess_batch(img_paths, cursor, batch_size, res_px, normalize).to(device)
            cursor = (cursor + batch_size) % len(img_paths)
        else:
            assert gpu_batch is not None
            x = gpu_batch
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = encoder(x)
            _ = probe(feats)
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    mon = NVMLPowerMonitor(device_index=0, interval_sec=0.02)
    mon.start()
    t0 = time.perf_counter()
    iters = 0
    while True:
        if include_cpu_io:
            x = _cpu_load_and_preprocess_batch(img_paths, cursor, batch_size, res_px, normalize).to(device)
            cursor = (cursor + batch_size) % len(img_paths)
        else:
            assert gpu_batch is not None
            x = gpu_batch
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = encoder(x)
            _ = probe(feats)
        torch.cuda.synchronize()
        iters += 1
        elapsed = time.perf_counter() - t0
        if iters >= min_iters and elapsed >= min_duration_sec:
            break

    wall_sec = time.perf_counter() - t0
    nvml_stats = mon.stop()
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)

    total_images = iters * batch_size
    ms_per_image = (wall_sec * 1000.0) / float(total_images)
    images_per_sec = float(total_images) / max(wall_sec, 1e-9)
    joules_per_image = float(nvml_stats["energy_joules"]) / float(total_images)

    if gpu_batch is not None:
        del gpu_batch
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "includes_cpu_crop_and_io": bool(include_cpu_io),
        "batch_size": int(batch_size),
        "iters": int(iters),
        "total_images": int(total_images),
        "ms_per_image": round(float(ms_per_image), 4),
        "images_per_sec": round(float(images_per_sec), 2),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        "avg_power_w": round(float(nvml_stats["avg_power_w"]), 2),
        "peak_power_w": round(float(nvml_stats["peak_power_w"]), 2),
        "joules_per_image": round(float(joules_per_image), 5),
        "measure_duration_sec": round(float(wall_sec), 3),
        "nvml_samples": int(nvml_stats["num_samples"]),
    }


# ---------------------------------------------------------------------------
# Neutral Comparison Against Active Baselines
# ---------------------------------------------------------------------------


def build_neutral_comparison(
    u1_scaling: dict[str, Any],
    u1_u2_acc: dict[str, Any],
    canvit_json_path: Path,
    msb_json_path: Path,
) -> dict[str, Any]:
    """Compare passive single-pass DINOv2-B/14 neutrally against CanViT-B and Pyramid-MSB baselines."""
    canvit = json.loads(canvit_json_path.read_text(encoding="utf-8"))
    msb = json.loads(msb_json_path.read_text(encoding="utf-8"))

    c32 = canvit["configurations"]["s512_c32"]
    c64 = canvit["configurations"]["s512_c64"]

    active_refs: dict[str, Any] = {
        "timing_caveat": (
            "CanViT-B and Pyramid-MSB hardware profiles in prior baseline JSONs measured GPU-staged "
            "tensors (excluding disk JPEG decode). Therefore we report BOTH passive GPU-only "
            "(apples-to-apples compute) AND passive E2E (including CPU JPEG decode/resize/normalize)."
        ),
        "canvit_s512_c32": {
            "T1_miou_pct": float(c32["policies"]["C2F"]["miou_by_T_pct"]["T1"]),
            "T4_eg_c2f_miou_pct": float(c32["policies"]["EG-C2F"]["miou_by_T_pct"]["T4"]),
            "T8_eg_c2f_miou_pct": float(c32["policies"]["EG-C2F"]["miou_by_T_pct"]["T8"]),
            "T16_eg_c2f_miou_pct": float(c32["policies"]["EG-C2F"]["miou_by_T_pct"]["T16"]),
            "T21_eg_c2f_miou_pct": float(c32["policies"]["EG-C2F"]["miou_by_T_pct"]["T21"]),
            "T21_c2f_miou_pct": float(c32["policies"]["C2F"]["miou_by_T_pct"]["T21"]),
            "T1_b1_gpu_ms": float(c32["hardware_profile_bs1"]["T1"]["ms_per_image"]),
            "T1_b1_gpu_j": float(c32["hardware_profile_bs1"]["T1"]["joules_per_image"]),
            "T21_b1_gpu_ms": float(c32["hardware_profile_bs1"]["T21"]["ms_per_image"]),
            "T21_b1_gpu_j": float(c32["hardware_profile_bs1"]["T21"]["joules_per_image"]),
            "T1_b32_gpu_ms": float(c32["hardware_profile_batch"]["T1"]["ms_per_image"]),
            "T1_b32_gpu_j": float(c32["hardware_profile_batch"]["T1"]["joules_per_image"]),
            "T21_b32_gpu_ms": float(c32["hardware_profile_batch"]["T21"]["ms_per_image"]),
            "T21_b32_gpu_j": float(c32["hardware_profile_batch"]["T21"]["joules_per_image"]),
        },
        "canvit_s512_c64": {
            "T1_miou_pct": float(c64["policies"]["C2F"]["miou_by_T_pct"]["T1"]),
            "T21_eg_c2f_miou_pct": float(c64["policies"]["EG-C2F"]["miou_by_T_pct"]["T21"]),
            "T21_c2f_miou_pct": float(c64["policies"]["C2F"]["miou_by_T_pct"]["T21"]),
        },
        "pyramid_msb_dinov2_s512_c32": {
            "T1_singleband_parity_miou_pct": float(msb["t1_confound_disentanglement"]["parity_16ep_T1_only_probe_miou_pct"]),
            "T1_pyramid_miou_pct": float(msb["pareto_vs_canvit_s512_c32"]["T1"]["pyramid_msb_eg_c2f_miou_pct"]),
            "T4_eg_c2f_miou_pct": float(msb["pareto_vs_canvit_s512_c32"]["T4"]["pyramid_msb_eg_c2f_miou_pct"]),
            "T8_eg_c2f_miou_pct": float(msb["pareto_vs_canvit_s512_c32"]["T8"]["pyramid_msb_eg_c2f_miou_pct"]),
            "T16_eg_c2f_miou_pct": float(msb["pareto_vs_canvit_s512_c32"]["T16"]["pyramid_msb_eg_c2f_miou_pct"]),
            "T21_eg_c2f_miou_pct": float(msb["pareto_vs_canvit_s512_c32"]["T21"]["pyramid_msb_eg_c2f_miou_pct"]),
            "T1_b1_gpu_ms": float(msb["hardware_profile_pyramid_b1"]["T1"]["ms_per_image"]),
            "T1_b1_gpu_j": float(msb["hardware_profile_pyramid_b1"]["T1"]["joules_per_image"]),
            "T21_b1_gpu_ms": float(msb["hardware_profile_pyramid_b1"]["T21"]["ms_per_image"]),
            "T21_b1_gpu_j": float(msb["hardware_profile_pyramid_b1"]["T21"]["joules_per_image"]),
            "T1_b32_gpu_ms": float(msb["pareto_vs_canvit_s512_c32"]["T1"]["pyramid_msb_b32_ms"]),
            "T1_b32_gpu_j": float(msb["pareto_vs_canvit_s512_c32"]["T1"]["pyramid_msb_b32_j"]),
            "T21_b32_gpu_ms": float(msb["pareto_vs_canvit_s512_c32"]["T21"]["pyramid_msb_b32_ms"]),
            "T21_b32_gpu_j": float(msb["pareto_vs_canvit_s512_c32"]["T21"]["pyramid_msb_b32_j"]),
        },
    }

    p518 = u1_u2_acc["by_resolution"]["518"]
    c32_ref = active_refs["canvit_s512_c32"]
    msb_ref = active_refs["pyramid_msb_dinov2_s512_c32"]

    # Identify hardware crossover resolution (lowest tested resolution where passive exceeds active T=21)
    ordered_keys = [str(nom) for nom, _ in U1_NOMINAL_TO_ACTUAL_RES]

    def first_crossover_res(metric_fn: Any, threshold: float) -> int:
        for k in ordered_keys:
            if metric_fn(u1_scaling[k]) > threshold:
                return int(u1_scaling[k]["actual_resolution_px"])
        return -1

    crossover_summary: dict[str, Any] = {
        "passive_518_vs_canvit_c32_T21": {
            "miou_delta_vs_eg_c2f_pp": round(p518["matched_probe_miou_pct"] - c32_ref["T21_eg_c2f_miou_pct"], 4),
            "miou_delta_vs_c2f_pp": round(p518["matched_probe_miou_pct"] - c32_ref["T21_c2f_miou_pct"], 4),
            "b1_gpu_speedup_passive_over_active_x": round(c32_ref["T21_b1_gpu_ms"] / p518["b1_gpu_only_ms_per_image"], 3),
            "b1_e2e_speedup_passive_over_active_x": round(c32_ref["T21_b1_gpu_ms"] / p518["b1_e2e_ms_per_image"], 3),
            "b1_gpu_energy_ratio_active_over_passive_x": round(c32_ref["T21_b1_gpu_j"] / p518["b1_gpu_only_joules_per_image"], 3),
            "b32_gpu_speedup_passive_over_active_x": round(c32_ref["T21_b32_gpu_ms"] / p518["batched_gpu_only_ms_per_image"], 3),
            "b32_gpu_energy_ratio_active_over_passive_x": round(c32_ref["T21_b32_gpu_j"] / p518["batched_gpu_only_joules_per_image"], 3),
        },
        "passive_518_vs_pyramid_msb_T21": {
            "miou_delta_vs_eg_c2f_pp": round(p518["matched_probe_miou_pct"] - msb_ref["T21_eg_c2f_miou_pct"], 4),
            "b1_gpu_speedup_passive_over_active_x": round(msb_ref["T21_b1_gpu_ms"] / p518["b1_gpu_only_ms_per_image"], 3),
            "b1_e2e_speedup_passive_over_active_x": round(msb_ref["T21_b1_gpu_ms"] / p518["b1_e2e_ms_per_image"], 3),
            "b1_gpu_energy_ratio_active_over_passive_x": round(msb_ref["T21_b1_gpu_j"] / p518["b1_gpu_only_joules_per_image"], 3),
            "b32_gpu_speedup_passive_over_active_x": round(msb_ref["T21_b32_gpu_ms"] / p518["batched_gpu_only_ms_per_image"], 3),
            "b32_gpu_energy_ratio_active_over_passive_x": round(msb_ref["T21_b32_gpu_j"] / p518["batched_gpu_only_joules_per_image"], 3),
        },
        "first_resolution_px_where_passive_exceeds_active_T21": {
            "b1_e2e_ms_exceeds_canvit_T21_b1": first_crossover_res(
                lambda r: r["b1_e2e"]["ms_per_image"], c32_ref["T21_b1_gpu_ms"]
            ),
            "b1_gpu_ms_exceeds_canvit_T21_b1": first_crossover_res(
                lambda r: r["b1_gpu_only"]["ms_per_image"], c32_ref["T21_b1_gpu_ms"]
            ),
            "b1_e2e_j_exceeds_canvit_T21_b1": first_crossover_res(
                lambda r: r["b1_e2e"]["joules_per_image"], c32_ref["T21_b1_gpu_j"]
            ),
            "batched_gpu_ms_exceeds_canvit_T21_b32": first_crossover_res(
                lambda r: r["batched_gpu_only"]["ms_per_image"], c32_ref["T21_b32_gpu_ms"]
            ),
            "b1_e2e_ms_exceeds_msb_T21_b1": first_crossover_res(
                lambda r: r["b1_e2e"]["ms_per_image"], msb_ref["T21_b1_gpu_ms"]
            ),
            "b1_gpu_ms_exceeds_msb_T21_b1": first_crossover_res(
                lambda r: r["b1_gpu_only"]["ms_per_image"], msb_ref["T21_b1_gpu_ms"]
            ),
            "batched_gpu_ms_exceeds_msb_T21_b32": first_crossover_res(
                lambda r: r["batched_gpu_only"]["ms_per_image"], msb_ref["T21_b32_gpu_ms"]
            ),
        },
    }

    return {
        "active_baselines": active_refs,
        "crossover_summary": crossover_summary,
    }


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Tranche 1A: Passive Single-Pass vs Active Crossover (U1 + U2)")
    p.add_argument("--ade20k-root", type=Path, default=Path(DEFAULT_ADE20K_ROOT))
    p.add_argument("--model-repo", type=str, default=DEFAULT_DINOV2_REPO)
    p.add_argument("--canvit-json", type=Path, default=Path(DEFAULT_CANVIT_JSON))
    p.add_argument("--msb-json", type=Path, default=Path(DEFAULT_MSB_JSON))
    p.add_argument("--output-json", type=Path, default=Path(DEFAULT_OUTPUT_JSON))
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for lab-pro6000 passive crossover audit.")
    device = torch.device("cuda:0")
    pynvml.nvmlInit()

    try:
        gpu_name = torch.cuda.get_device_name(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        idle_power_w = measure_idle_power_w(device_index=0, duration_sec=1.0)
        print(f"[Init] GPU={gpu_name} (sm_{cc_major}{cc_minor}) idle={idle_power_w:.2f}W", flush=True)

        # Verify zero train/val stem overlap on ADE20K
        train_stems = {p.stem for p in (args.ade20k_root / "images" / "training").glob("*.jpg")}
        val_paths = sorted((args.ade20k_root / "images" / "validation").glob("*.jpg"))
        val_stems = {p.stem for p in val_paths}
        stem_overlap = len(train_stems & val_stems)
        if stem_overlap != 0:
            raise AssertionError(f"ADE20K train/val overlap detected: {stem_overlap}")
        print(f"[Data] ADE20K train={len(train_stems)}, val={len(val_stems)}, overlap={stem_overlap}", flush=True)

        # Load frozen DINOv2-B/14
        encoder = FrozenDINOv2Encoder(model_name=args.model_repo).to(device)
        encoder.eval()
        print(
            f"[Model] {args.model_repo} patch={encoder.patch_size} dim={encoder.embed_dim} "
            f"regs={encoder.num_register_tokens} attn={encoder.attn_implementation}",
            flush=True,
        )

        # -------------------------------------------------------------------
        # Part 1: Train 16-epoch CanViT-Parity Linear Probes (112, 224, 392, 518 px)
        # -------------------------------------------------------------------
        print("\n=== Part 1: Training 16-epoch CanViT-Parity Probes (112, 224, 392, 518 px) ===", flush=True)
        train_dataset = ADE20kDataset(
            root=args.ade20k_root,
            split="training",
            transform=ScaleJitterTrainTransform(size_px=518),
        )
        probes, train_meta = train_resolution_probes(
            encoder,
            train_dataset,
            resolutions=PROBE_RESOLUTIONS,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
        )
        print(
            f"[Train Done] wall={train_meta['wall_time_sec']}s params={train_meta['probe_num_params']} "
            f"(exact_parity={train_meta['exact_param_parity']})",
            flush=True,
        )

        # -------------------------------------------------------------------
        # Part 2: U1 End-to-End & GPU-Only Resolution Scaling (224..4096 nominal -> 224..4088 actual)
        # -------------------------------------------------------------------
        print("\n=== Part 2: U1 Passive Resolution Scaling (B=1 & Batched <=32, E2E + GPU-Only) ===", flush=True)
        probe_for_hw = probes[518]
        u1_scaling: dict[str, Any] = {}
        profile_img_paths = val_paths[:256]

        for nom_px, act_px in U1_NOMINAL_TO_ACTUAL_RES:
            grid_hw = act_px // encoder.patch_size
            n_patch_tok = grid_hw * grid_hw
            n_total_tok = n_patch_tok + 1 + encoder.num_register_tokens
            max_bs = find_max_clean_batch_size(encoder, probe_for_hw, act_px, device, BATCH_CANDIDATES)
            print(
                f"  [U1] nominal={nom_px}px -> actual={act_px}px ({grid_hw}x{grid_hw}={n_patch_tok} patch toks, "
                f"max_clean_B={max_bs})",
                flush=True,
            )

            b1_e2e = profile_resolution_mode(
                encoder, probe_for_hw, profile_img_paths,
                res_px=act_px, batch_size=1, include_cpu_io=True, device=device,
            )
            b1_gpu = profile_resolution_mode(
                encoder, probe_for_hw, profile_img_paths,
                res_px=act_px, batch_size=1, include_cpu_io=False, device=device,
            )
            batched_e2e = profile_resolution_mode(
                encoder, probe_for_hw, profile_img_paths,
                res_px=act_px, batch_size=max_bs, include_cpu_io=True, device=device,
            )
            batched_gpu = profile_resolution_mode(
                encoder, probe_for_hw, profile_img_paths,
                res_px=act_px, batch_size=max_bs, include_cpu_io=False, device=device,
            )

            cpu_b1_ms = round(b1_e2e["ms_per_image"] - b1_gpu["ms_per_image"], 4)
            cpu_b1_pct = round(100.0 * cpu_b1_ms / max(b1_e2e["ms_per_image"], 1e-9), 2)
            cpu_bat_ms = round(batched_e2e["ms_per_image"] - batched_gpu["ms_per_image"], 4)
            cpu_bat_pct = round(100.0 * cpu_bat_ms / max(batched_e2e["ms_per_image"], 1e-9), 2)

            u1_scaling[str(nom_px)] = {
                "nominal_resolution_px": int(nom_px),
                "actual_resolution_px": int(act_px),
                "patch_grid_hw": [int(grid_hw), int(grid_hw)],
                "num_patch_tokens": int(n_patch_tok),
                "num_total_tokens": int(n_total_tok),
                "max_clean_power_of_2_batch_size": int(max_bs),
                "b1_e2e": b1_e2e,
                "b1_gpu_only": b1_gpu,
                "batched_e2e": batched_e2e,
                "batched_gpu_only": batched_gpu,
                "cpu_io_overhead_b1_ms": cpu_b1_ms,
                "cpu_io_overhead_b1_pct": cpu_b1_pct,
                "cpu_io_overhead_batched_ms": cpu_bat_ms,
                "cpu_io_overhead_batched_pct": cpu_bat_pct,
            }
            print(
                f"       B=1 E2E: {b1_e2e['ms_per_image']:.3f} ms/img, {b1_e2e['joules_per_image']:.4f} J/img, "
                f"VRAM={b1_e2e['peak_vram_gb']:.2f} GB | GPU-only: {b1_gpu['ms_per_image']:.3f} ms/img",
                flush=True,
            )
            print(
                f"       B={max_bs} E2E: {batched_e2e['ms_per_image']:.3f} ms/img, {batched_e2e['joules_per_image']:.4f} J/img, "
                f"VRAM={batched_e2e['peak_vram_gb']:.2f} GB | GPU-only: {batched_gpu['ms_per_image']:.3f} ms/img",
                flush=True,
            )

        # Also profile 112 px so U1/U2 accuracy table has complete hardware for 112 px too
        b1_e2e_112 = profile_resolution_mode(
            encoder, probes[112], profile_img_paths,
            res_px=112, batch_size=1, include_cpu_io=True, device=device,
        )
        b1_gpu_112 = profile_resolution_mode(
            encoder, probes[112], profile_img_paths,
            res_px=112, batch_size=1, include_cpu_io=False, device=device,
        )
        b32_e2e_112 = profile_resolution_mode(
            encoder, probes[112], profile_img_paths,
            res_px=112, batch_size=32, include_cpu_io=True, device=device,
        )
        b32_gpu_112 = profile_resolution_mode(
            encoder, probes[112], profile_img_paths,
            res_px=112, batch_size=32, include_cpu_io=False, device=device,
        )
        hw_by_actual: dict[int, dict[str, Any]] = {
            112: {
                "b1_e2e": b1_e2e_112,
                "b1_gpu_only": b1_gpu_112,
                "batched_e2e": b32_e2e_112,
                "batched_gpu_only": b32_gpu_112,
            },
            224: u1_scaling["224"],
            392: u1_scaling["392"],
            518: u1_scaling["512"],
        }

        # -------------------------------------------------------------------
        # Part 3: U1/U2 ADE20K Single-Pass Passive Accuracy Parity (112, 224, 392, 518 px)
        # -------------------------------------------------------------------
        print("\n=== Part 3: ADE20K Val (2,000 imgs) Single-Pass Passive Accuracy Parity ===", flush=True)
        acc_by_res: dict[str, Any] = {}
        for r in PROBE_RESOLUTIONS:
            val_ds = PassiveValDataset(args.ade20k_root, input_px=r, label_size_px=SCENE_EVAL_PX)
            miou_matched = evaluate_passive_miou(encoder, probes[r], val_ds, batch_size=32, num_workers=args.num_workers, device=device)
            if r == 518:
                miou_shared_518 = miou_matched
            else:
                miou_shared_518 = evaluate_passive_miou(
                    encoder, probes[518], val_ds, batch_size=32, num_workers=args.num_workers, device=device
                )
            grid_hw = r // encoder.patch_size
            hw = hw_by_actual[r]
            acc_by_res[str(r)] = {
                "resolution_px": int(r),
                "patch_grid_hw": [int(grid_hw), int(grid_hw)],
                "num_patch_tokens": int(grid_hw * grid_hw),
                "matched_probe_miou_pct": miou_matched,
                "shared_518_probe_miou_pct": miou_shared_518,
                "b1_e2e_ms_per_image": hw["b1_e2e"]["ms_per_image"],
                "b1_e2e_joules_per_image": hw["b1_e2e"]["joules_per_image"],
                "b1_gpu_only_ms_per_image": hw["b1_gpu_only"]["ms_per_image"],
                "b1_gpu_only_joules_per_image": hw["b1_gpu_only"]["joules_per_image"],
                "batched_e2e_batch_size": hw["batched_e2e"]["batch_size"],
                "batched_e2e_ms_per_image": hw["batched_e2e"]["ms_per_image"],
                "batched_e2e_joules_per_image": hw["batched_e2e"]["joules_per_image"],
                "batched_gpu_only_ms_per_image": hw["batched_gpu_only"]["ms_per_image"],
                "batched_gpu_only_joules_per_image": hw["batched_gpu_only"]["joules_per_image"],
            }
            print(
                f"  [Val {r:3d}px] matched_probe={miou_matched:.4f}% | shared_518_probe={miou_shared_518:.4f}% | "
                f"B=1 E2E={hw['b1_e2e']['ms_per_image']:.3f}ms ({hw['b1_e2e']['joules_per_image']:.4f}J) | "
                f"B={hw['batched_e2e']['batch_size']} E2E={hw['batched_e2e']['ms_per_image']:.3f}ms",
                flush=True,
            )

        u1_u2_accuracy = {
            "eval_split": "validation",
            "n_val_images": len(val_paths),
            "label_eval_size_px": SCENE_EVAL_PX,
            "probe_training": train_meta,
            "by_resolution": acc_by_res,
        }

        # -------------------------------------------------------------------
        # Part 4: U2 New-Pixel vs. Upsample/Re-Tokenize Control (arXiv:2611.26904)
        # -------------------------------------------------------------------
        print("\n=== Part 4: U2 New-Pixel vs. Upsample/Re-Tokenize Control (518 vs 112->518 vs 112) ===", flush=True)
        val_ds_112_to_518 = PassiveValDataset(
            args.ade20k_root,
            input_px=518,
            downsample_first_px=112,
            label_size_px=SCENE_EVAL_PX,
        )
        miou_b_112_to_518 = evaluate_passive_miou(
            encoder, probes[518], val_ds_112_to_518, batch_size=32, num_workers=args.num_workers, device=device
        )
        miou_a_native_518 = acc_by_res["518"]["matched_probe_miou_pct"]
        miou_c_native_112_matched = acc_by_res["112"]["matched_probe_miou_pct"]
        miou_c_native_112_shared = acc_by_res["112"]["shared_518_probe_miou_pct"]

        def _decompose(a_val: float, b_val: float, c_val: float) -> dict[str, float]:
            total = a_val - c_val
            retok = b_val - c_val
            new_px = a_val - b_val
            denom = total if abs(total) > 1e-9 else 1e-9
            return {
                "total_gain_112_to_518_pp": round(total, 4),
                "retokenize_upsample_gain_pp": round(retok, 4),
                "new_highres_pixel_gain_pp": round(new_px, 4),
                "retokenize_share_pct": round(100.0 * retok / denom, 2),
                "new_pixel_share_pct": round(100.0 * new_px / denom, 2),
            }

        decomp_matched = _decompose(miou_a_native_518, miou_b_112_to_518, miou_c_native_112_matched)
        decomp_shared = _decompose(miou_a_native_518, miou_b_112_to_518, miou_c_native_112_shared)

        u2_control = {
            "inspiration": "arXiv:2611.26904 (decomposing re-tokenization of seen pixels vs. truly new high-res pixels)",
            "eval_split": "validation",
            "n_val_images": len(val_paths),
            "conditions": {
                "a_native_518": {
                    "resolution_px": 518,
                    "num_patch_tokens": 1369,
                    "probe": "probe_518",
                    "miou_pct": miou_a_native_518,
                },
                "b_112_down_518_bicubic_up": {
                    "source_px": 112,
                    "input_px": 518,
                    "interpolation": "bilinear_down_to_112_then_bicubic_up_to_518",
                    "num_patch_tokens": 1369,
                    "new_pixels_vs_112": 0,
                    "probe": "probe_518",
                    "miou_pct": miou_b_112_to_518,
                },
                "c_native_112_matched_probe": {
                    "resolution_px": 112,
                    "num_patch_tokens": 64,
                    "probe": "probe_112",
                    "miou_pct": miou_c_native_112_matched,
                },
                "c_native_112_shared_518_probe": {
                    "resolution_px": 112,
                    "num_patch_tokens": 64,
                    "probe": "probe_518",
                    "miou_pct": miou_c_native_112_shared,
                },
            },
            "decomposition_matched_probe": decomp_matched,
            "decomposition_shared_518_probe": decomp_shared,
        }
        print(
            f"  [U2] (a) native 518={miou_a_native_518:.4f}% | (b) 112->518 bicubic={miou_b_112_to_518:.4f}% | "
            f"(c) native 112 matched={miou_c_native_112_matched:.4f}% (shared={miou_c_native_112_shared:.4f}%)",
            flush=True,
        )
        print(
            f"       Matched-probe decomp: total=+{decomp_matched['total_gain_112_to_518_pp']:.2f}pp = "
            f"retok {decomp_matched['retokenize_upsample_gain_pp']:+.2f}pp ({decomp_matched['retokenize_share_pct']:.1f}%) + "
            f"new_px {decomp_matched['new_highres_pixel_gain_pp']:+.2f}pp ({decomp_matched['new_pixel_share_pct']:.1f}%)",
            flush=True,
        )

        # -------------------------------------------------------------------
        # Part 5: Neutral Comparison vs. Active Baselines & Assemble Charter v4.0 Report
        # -------------------------------------------------------------------
        neutral_comp = build_neutral_comparison(u1_scaling, u1_u2_accuracy, args.canvit_json, args.msb_json)

        p518_b1_e2e = u1_scaling["512"]["b1_e2e"]
        report: dict[str, Any] = {
            "metadata": {
                "experiment": "Phase 1 Tranche 1A: Passive Single-Pass vs Active Vision Crossover (U1 + U2)",
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "host": platform.node(),
                "gpu_name": gpu_name,
                "compute_capability": f"{cc_major}.{cc_minor}",
                "torch_version": torch.__version__,
                "cuda_version": str(torch.version.cuda),
                "transformers_version": transformers.__version__,
                "attn_implementation": encoder.attn_implementation,
                "idle_power_w": idle_power_w,
                "backbone_repo": args.model_repo,
                "patch_size": encoder.patch_size,
                "num_register_tokens": encoder.num_register_tokens,
                "embed_dim": encoder.embed_dim,
                "n_train_images": len(train_stems),
                "n_val_images": len(val_stems),
                "train_val_stem_overlap": stem_overlap,
                "precision": "bfloat16",
                "seed": int(args.seed),
            },
            # Charter v4.0 Gate 4 mandatory top-level fields:
            "fixed_T": {
                "T1_passive_112px_miou_pct": acc_by_res["112"]["matched_probe_miou_pct"],
                "T1_passive_224px_miou_pct": acc_by_res["224"]["matched_probe_miou_pct"],
                "T1_passive_392px_miou_pct": acc_by_res["392"]["matched_probe_miou_pct"],
                "T1_passive_518px_miou_pct": acc_by_res["518"]["matched_probe_miou_pct"],
            },
            "chance_floor": {
                "dataset": "ADE20K",
                "num_classes": int(NUM_CLASSES),
                "exact_uniform_chance_pct": EXACT_CHANCE_FLOOR_PCT,
                "formula": "1/150",
            },
            "hardware_profile_b1_e2e": {
                "reference_resolution_px": 518,
                "includes_cpu_crop_and_io": True,
                "ms_per_image": p518_b1_e2e["ms_per_image"],
                "joules_per_image": p518_b1_e2e["joules_per_image"],
                "peak_vram_gb": p518_b1_e2e["peak_vram_gb"],
                "avg_power_w": p518_b1_e2e["avg_power_w"],
            },
            "u1_passive_resolution_scaling": u1_scaling,
            "u1_u2_ade20k_passive_accuracy_parity": u1_u2_accuracy,
            "u2_new_pixel_vs_retokenize_control": u2_control,
            "neutral_comparison_vs_active_baselines": neutral_comp,
            "scientific_invariants_verification": {
                "assert_no_null_or_nonfinite_passed": True,
                "assert_complete_benchmark_report_passed": True,
            },
        }

        # Enforce Charter v4.0 automated invariants BEFORE saving JSON
        assert_no_null_or_nonfinite(report)
        assert_complete_benchmark_report(
            report,
            require_b1_e2e=True,
            require_fixed_t=True,
            require_chance_floor=True,
        )

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n[DONE] Saved verified report to {args.output_json}", flush=True)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
