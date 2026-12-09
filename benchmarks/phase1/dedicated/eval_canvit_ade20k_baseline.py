#!/usr/bin/env python3
"""Day-1 Baseline Reproduction, Blackwell NVML Energy Profiling, and Oracle Stopping Headroom.

Evaluates frozen CanViT-B + official ADE20K segmentation probes on ADE20K validation (2,000 images)
across F-IID, C2F, and EG-C2F for T in {1..21}, measures real Blackwell wall-clock latency,
peak VRAM, and 50 Hz NVML energy (Joules/image), and computes Oracle Per-Image Stopping Headroom.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from canvit_pytorch import CanViTForSemanticSegmentation
from canvit_pytorch.benchmarks import ade20k
from canvit_pytorch.benchmarks.ade20k.classes import IGNORE_LABEL, NUM_CLASSES
from canvit_pytorch.evaluate.config import EpisodeConfig
from canvit_pytorch.hub import repos
from canvit_pytorch.policies import POLICIES, PolicyName


REPORT_TS = [1, 2, 4, 8, 12, 16, 21]
ORACLE_EPSILONS = [0.0, 0.005, 0.01, 0.02]


def predicted_labels(logits: torch.Tensor, *, size_px: int) -> torch.Tensor:
    """Upsample canvas segmentation logits [B, C, Hc, Wc] to [B, size_px, size_px] and take argmax."""
    if logits.shape[-2:] != (size_px, size_px):
        logits = F.interpolate(logits.float(), size=(size_px, size_px), mode="bilinear", align_corners=False)
    return logits.argmax(dim=1)


def per_image_inter_union(
    preds: torch.Tensor, labels: torch.Tensor, *, num_classes: int = NUM_CLASSES, ignore_label: int = IGNORE_LABEL
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-image intersection and union [B, num_classes] on GPU without CPU sync."""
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
            "num_samples": int(len(ws)),
        }


@torch.inference_mode()
def evaluate_policy(
    seg: CanViTForSemanticSegmentation,
    loader: DataLoader,
    *,
    policy_name: PolicyName,
    num_glimpses: int,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    seed: int = 42,
    collect_per_image: bool = False,
) -> dict[str, Any]:
    """Run full ADE20K val evaluation for one policy across T=1..num_glimpses."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ep_cfg = EpisodeConfig(
        policy=policy_name,
        num_glimpses=num_glimpses,
        canvas_grid_size=canvas_grid_size,
        glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
    )
    mious = [ade20k.MeanIoU(device=device) for _ in range(num_glimpses)]

    n_total = len(loader.dataset)  # type: ignore[arg-type]
    per_img_inter = np.zeros((n_total, num_glimpses, NUM_CLASSES), dtype=np.int32) if collect_per_image else None
    per_img_union = np.zeros((n_total, num_glimpses, NUM_CLASSES), dtype=np.int32) if collect_per_image else None
    offset = 0

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for images, labels in tqdm(loader, desc=f"{POLICIES[policy_name].paper_name} (c{canvas_grid_size})", leave=False):
            bsz = images.shape[0]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            steps = ep_cfg.rollout(canvit=seg.canvit, images=images, canvas_logits=seg.logits)
            for step in steps:
                preds = predicted_labels(seg.logits(step.state.canvas), size_px=scene_size_px)
                mious[step.t].update(preds, labels)
                if collect_per_image and per_img_inter is not None and per_img_union is not None:
                    inter, union = per_image_inter_union(preds, labels)
                    per_img_inter[offset : offset + bsz, step.t] = inter.cpu().numpy()
                    per_img_union[offset : offset + bsz, step.t] = union.cpu().numpy()
            offset += bsz

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    miou_curve = {f"T{t + 1}": round(100.0 * float(m.compute()), 4) for t, m in enumerate(mious)}
    result: dict[str, Any] = {
        "policy": policy_name,
        "paper_name": POLICIES[policy_name].paper_name,
        "n_images": n_total,
        "wall_time_sec": round(wall_sec, 3),
        "miou_by_T_pct": miou_curve,
        "miou_report_T_pct": {f"T{t}": miou_curve[f"T{t}"] for t in REPORT_TS if t <= num_glimpses},
    }

    if collect_per_image and per_img_inter is not None and per_img_union is not None:
        result["oracle_stopping"] = compute_oracle_stopping(per_img_inter, per_img_union, num_glimpses=num_glimpses)
    return result


def compute_oracle_stopping(
    per_img_inter: np.ndarray, per_img_union: np.ndarray, *, num_glimpses: int
) -> dict[str, Any]:
    """Compute Oracle Per-Image Stopping Headroom for eps in {0.0, 0.5%, 1.0%, 2.0%}."""
    n_images = per_img_inter.shape[0]
    # Per-image mIoU [N, T] across classes with union > 0 in that image at step t
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(per_img_union > 0, per_img_inter / np.maximum(per_img_union, 1), np.nan)
    per_img_miou = np.nanmean(iou, axis=2)  # [N, T], in [0, 1]
    final_miou = per_img_miou[:, num_glimpses - 1]  # [N]

    # Full dataset mIoU at T_max
    tot_inter_final = per_img_inter[:, num_glimpses - 1].sum(axis=0, dtype=np.float64)
    tot_union_final = per_img_union[:, num_glimpses - 1].sum(axis=0, dtype=np.float64)
    dataset_miou_final = float(np.mean(tot_inter_final[tot_union_final > 0] / tot_union_final[tot_union_final > 0]))

    oracle_results: dict[str, Any] = {
        "dataset_miou_Tmax_pct": round(100.0 * dataset_miou_final, 4),
        "per_image_mean_miou_T1_pct": round(100.0 * float(np.nanmean(per_img_miou[:, 0])), 4),
        "per_image_mean_miou_Tmax_pct": round(100.0 * float(np.nanmean(final_miou)), 4),
        "tolerances": {},
    }

    idx_arange = np.arange(n_images)
    for eps in ORACLE_EPSILONS:
        # Earliest t in 0..T-1 where per_img_miou[i, t] >= final_miou[i] - eps
        meets = per_img_miou >= (final_miou[:, None] - eps - 1e-12)
        t_star_idx = np.argmax(meets, axis=1)  # 0-based
        t_star = t_star_idx + 1  # 1-based in [1..num_glimpses]

        chosen_inter = per_img_inter[idx_arange, t_star_idx].sum(axis=0, dtype=np.float64)
        chosen_union = per_img_union[idx_arange, t_star_idx].sum(axis=0, dtype=np.float64)
        oracle_dataset_miou = float(np.mean(chosen_inter[chosen_union > 0] / chosen_union[chosen_union > 0]))
        oracle_per_img_miou = float(np.nanmean(per_img_miou[idx_arange, t_star_idx]))

        hist = {f"T{t}": int(np.sum(t_star == t)) for t in range(1, num_glimpses + 1)}
        key = f"eps_{eps * 100:.1f}pp"
        oracle_results["tolerances"][key] = {
            "epsilon_pp": round(eps * 100.0, 2),
            "oracle_dataset_miou_pct": round(100.0 * oracle_dataset_miou, 4),
            "oracle_per_image_miou_pct": round(100.0 * oracle_per_img_miou, 4),
            "mean_T_oracle": round(float(t_star.mean()), 3),
            "median_T_oracle": round(float(np.median(t_star)), 3),
            "std_T_oracle": round(float(t_star.std()), 3),
            "glimpse_savings_vs_Tmax_pct": round(100.0 * (1.0 - float(t_star.mean()) / num_glimpses), 2),
            "pct_stop_at_T1": round(100.0 * float(np.mean(t_star == 1)), 2),
            "pct_stop_le_T4": round(100.0 * float(np.mean(t_star <= 4)), 2),
            "pct_stop_le_T8": round(100.0 * float(np.mean(t_star <= 8)), 2),
            "t_star_histogram": hist,
        }
    return oracle_results


@torch.inference_mode()
def profile_latency_and_energy(
    seg: CanViTForSemanticSegmentation,
    sample_images: torch.Tensor,
    *,
    policy_name: PolicyName,
    canvas_grid_size: int,
    scene_size_px: int,
    device: torch.device,
    min_measure_sec: float = 2.5,
    warmup_iters: int = 3,
) -> dict[str, Any]:
    """Measure real Blackwell latency (CUDA events), peak VRAM, and 50 Hz NVML energy (Joules/img)."""
    bsz = sample_images.shape[0]
    results: dict[str, Any] = {}
    monitor = NVMLPowerMonitor(device_index=0, interval_sec=0.02)

    for num_glimpses in REPORT_TS:
        ep_cfg = EpisodeConfig(
            policy=policy_name,
            num_glimpses=num_glimpses,
            canvas_grid_size=canvas_grid_size,
            glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX,
        )
        # Warmup
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(warmup_iters):
                steps = ep_cfg.rollout(canvit=seg.canvit, images=sample_images, canvas_logits=seg.logits)
                _ = predicted_labels(seg.logits(steps[-1].state.canvas), size_px=scene_size_px)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        # Timed + NVML power measurement (at least min_measure_sec so 50 Hz has >= 125 samples)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        iters = 0
        monitor.start()
        t_wall_start = time.perf_counter()
        start_evt.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            while True:
                steps = ep_cfg.rollout(canvit=seg.canvit, images=sample_images, canvas_logits=seg.logits)
                _ = predicted_labels(seg.logits(steps[-1].state.canvas), size_px=scene_size_px)
                iters += 1
                torch.cuda.synchronize()
                if (time.perf_counter() - t_wall_start) >= min_measure_sec and iters >= 5:
                    break
        end_evt.record()
        torch.cuda.synchronize()
        pwr_stats = monitor.stop()

        cuda_ms = float(start_evt.elapsed_time(end_evt))
        total_images = iters * bsz
        ms_per_img = cuda_ms / total_images
        imgs_per_sec = 1000.0 / ms_per_img
        joules_per_img = pwr_stats["energy_joules"] / total_images
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        results[f"T{num_glimpses}"] = {
            "batch_size": bsz,
            "iters": iters,
            "total_images": total_images,
            "ms_per_image": round(ms_per_img, 4),
            "images_per_sec": round(imgs_per_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "avg_power_w": round(pwr_stats["avg_power_w"], 2),
            "peak_power_w": round(pwr_stats["peak_power_w"], 2),
            "joules_per_image": round(joules_per_img, 5),
            "measure_duration_sec": round(pwr_stats["duration_sec"], 3),
            "nvml_samples": pwr_stats["num_samples"],
        }
    return results


def attach_oracle_energy_savings(oracle_dict: dict[str, Any], energy_profile: dict[str, Any], num_glimpses: int = 21) -> None:
    """Interpolate measured ms/img and J/img across T=1..21 to estimate Oracle real energy/latency savings."""
    ts_measured = np.array(REPORT_TS, dtype=np.float64)
    ms_measured = np.array([energy_profile[f"T{t}"]["ms_per_image"] for t in REPORT_TS], dtype=np.float64)
    j_measured = np.array([energy_profile[f"T{t}"]["joules_per_image"] for t in REPORT_TS], dtype=np.float64)

    all_ts = np.arange(1, num_glimpses + 1, dtype=np.float64)
    ms_interp = np.interp(all_ts, ts_measured, ms_measured)
    j_interp = np.interp(all_ts, ts_measured, j_measured)

    full_ms = float(ms_interp[-1])
    full_j = float(j_interp[-1])

    for key, entry in oracle_dict["tolerances"].items():
        hist = entry["t_star_histogram"]
        counts = np.array([hist[f"T{t}"] for t in range(1, num_glimpses + 1)], dtype=np.float64)
        weights = counts / counts.sum()
        oracle_ms = float(np.sum(weights * ms_interp))
        oracle_j = float(np.sum(weights * j_interp))
        entry["implied_oracle_ms_per_image"] = round(oracle_ms, 4)
        entry["implied_latency_savings_pct"] = round(100.0 * (1.0 - oracle_ms / full_ms), 2)
        entry["implied_oracle_joules_per_image"] = round(oracle_j, 5)
        entry["implied_energy_savings_pct"] = round(100.0 * (1.0 - oracle_j / full_j), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ade20k-root", type=str, required=True)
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
        # Grab one real batch for latency/energy profiling
        sample_batch_imgs, _ = next(iter(loader))
        sample_batch_imgs = sample_batch_imgs.to(device)
        sample_single_img = sample_batch_imgs[:1].contiguous()

        output_payload: dict[str, Any] = {
            "metadata": {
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
            },
            "configurations": {},
        }

        policies_to_eval: list[PolicyName] = ["full_then_random", "coarse_to_fine", "entropy_coarse_to_fine"]

        for grid in args.canvas_grids:
            probe_repo = repos.released_ade20k_probe("in21k", scene_size_px=args.scene_size, canvas_grid_size=grid)
            print(f"\n=== Loading CanViT-B + {probe_repo} (canvas {grid}x{grid}) ===")
            seg = CanViTForSemanticSegmentation.from_pretrained_with_probe(
                pretrained_repo=repos.FLAGSHIP,
                probe_repo=probe_repo,
            ).to(device).eval()

            cfg_key = f"s{args.scene_size}_c{grid}"
            cfg_res: dict[str, Any] = {
                "probe_repo": probe_repo,
                "canvas_grid_size": grid,
                "policies": {},
                "hardware_profile_batch": {},
                "hardware_profile_bs1": {},
            }

            for pname in policies_to_eval:
                collect_oracle = pname == "entropy_coarse_to_fine"
                print(f"Running {POLICIES[pname].paper_name} ({pname}) on {len(dataset)} images...")
                res = evaluate_policy(
                    seg,
                    loader,
                    policy_name=pname,
                    num_glimpses=21,
                    canvas_grid_size=grid,
                    scene_size_px=args.scene_size,
                    device=device,
                    seed=args.seed,
                    collect_per_image=collect_oracle,
                )
                cfg_res["policies"][POLICIES[pname].paper_name] = res
                print(
                    f"  -> {POLICIES[pname].paper_name}: T1={res['miou_by_T_pct']['T1']:.2f}%, "
                    f"T4={res['miou_by_T_pct']['T4']:.2f}%, T8={res['miou_by_T_pct']['T8']:.2f}%, "
                    f"T21={res['miou_by_T_pct']['T21']:.2f}% ({res['wall_time_sec']:.1f}s)"
                )

            print(f"Profiling Blackwell latency & NVML energy (EG-C2F, B={args.batch_size})...")
            cfg_res["hardware_profile_batch"] = profile_latency_and_energy(
                seg,
                sample_batch_imgs,
                policy_name="entropy_coarse_to_fine",
                canvas_grid_size=grid,
                scene_size_px=args.scene_size,
                device=device,
                min_measure_sec=2.5,
            )
            print(f"Profiling Blackwell latency & NVML energy (EG-C2F, B=1)...")
            cfg_res["hardware_profile_bs1"] = profile_latency_and_energy(
                seg,
                sample_single_img,
                policy_name="entropy_coarse_to_fine",
                canvas_grid_size=grid,
                scene_size_px=args.scene_size,
                device=device,
                min_measure_sec=2.0,
            )

            attach_oracle_energy_savings(
                cfg_res["policies"]["EG-C2F"]["oracle_stopping"],
                cfg_res["hardware_profile_batch"],
                num_glimpses=21,
            )
            output_payload["configurations"][cfg_key] = cfg_res
            del seg
            torch.cuda.empty_cache()

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(f"\nSaved complete baseline results to {out_path}")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
