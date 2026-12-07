"""Phase 1 Tranche 1A: 5-Axis Forensic Audit (U1-U5) of GFNet & AdaptiveNN.

Charter v4.0 compliant (strict scientific neutrality, zero-defect verification harness).
Evaluates two landmark dedicated glance/saccade active-vision models on ImageNet-V2
(1000-class native domain) and sequence-disjoint STSD road scenes:
  1. GFNet (ResNet-50, 96x96 patch, T=5; NeurIPS 2020 / TPAMI 2022)
  2. AdaptiveNN (DeiT-S, 112x112 glance/focus on 288x288, T=5 [1+4]; Nature MI 2025)
Compared directly against passive single-pass ResNet-50 (224^2) and DeiT-S (224^2)
on the exact same hardware (RTX PRO 6000 Blackwell).

Axes:
  U1: True end-to-end B=1 and B=32 ms/img & 50 Hz NVML J/img (including CPU decode/
      resize/crop/policy), plus GPU-only breakdown vs. passive ResNet-50 & DeiT-S.
  U2: Fixed-T (T=1..T_max) accuracy curves, exact random-chance floor (0.1%), and
      upsampled-low-res vs. true high-res crop decomposition (2611.26904 style).
  U3: Target-absent / OOD / vertical spatial shift (Delta_y in {-0.20, +0.20})
      stopping audit across confidence & value-net thresholds + strict causality gate.
  U4: Multi-glimpse monotonicity & Repeat-Crop Stress Test (k=1..16 identical crops)
      measuring internal state L2 norm growth (AdaptiveNN Eq. 20-23 additive update
      vs. GFNet GRU hidden state) and prediction logit drift.
  U5: Counterfactual faithfulness — masking exact fixated crops vs. equal-area random
      crops on 500 ImageNet-V2 images.
"""

from __future__ import annotations

import os
import argparse
import importlib
import importlib.util
import json
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image
from torch import nn

# Ensure repo root is on sys.path for verify_scientific_invariants
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from avbench.core.invariants import (
        ProvenanceRecord,
        SupervisionTag,
        assert_cal_set_untouched,
        assert_complete_benchmark_report,
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
        assert_session_disjoint_splits,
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
        assert_session_disjoint_splits,
        assert_strict_causality,
        assert_zero_bbox_claim,
    )

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 1000
EXACT_CHANCE_FLOOR_PCT = 100.0 / NUM_CLASSES  # 0.1%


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
            "avg_power_w": avg_w,
            "peak_power_w": float(ws.max()),
            "num_samples": len(ws),
        }


# ---------------------------------------------------------------------------
# Dataset Helpers (ImageNet-V2 & Sequence-Disjoint STSD)
# ---------------------------------------------------------------------------


def load_imagenetv2_stratified(root: Path, per_class: int = 1) -> list[tuple[Path, int]]:
    """Load deterministic stratified ImageNet-V2 (integer class folders 0..999)."""
    items: list[tuple[Path, int]] = []
    for cls_id in range(NUM_CLASSES):
        cls_dir = root / str(cls_id)
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing ImageNet-V2 class directory: {cls_dir}")
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
        if len(imgs) < per_class:
            raise RuntimeError(f"Class {cls_id} has only {len(imgs)} images, expected >= {per_class}")
        for p in imgs[:per_class]:
            items.append((p, cls_id))
    return items


def parse_stsd_sequence(path_or_name: str) -> str:
    """Parse STSD video sequence prefix (e.g. '1277381655Image000022.jpg' -> '1277381655')."""
    name = Path(path_or_name).name
    m = re.match(r"^(\d+)Image", name)
    if not m:
        raise ValueError(f"Cannot parse STSD sequence ID from filename: {name}")
    return m.group(1)


def build_sequence_disjoint_stsd_splits(stsd_root: Path) -> dict[str, Any]:
    """Construct and verify 100% sequence-disjoint Set1_train / Set1_cal / Set2 splits."""
    set1_dir = stsd_root / "Set1"
    set2_dir = stsd_root / "Set2"
    set1_files = sorted(str(p) for p in set1_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    set2_files = sorted(str(p) for p in set2_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    set2_seqs = {parse_stsd_sequence(p) for p in set2_files}
    set1_seqs_all = sorted({parse_stsd_sequence(p) for p in set1_files})
    overlap_1_2 = sorted(set(set1_seqs_all) & set2_seqs)
    set1_seqs_clean = [s for s in set1_seqs_all if s not in set2_seqs]

    # Deterministic 80/20 sequence-level split of Set1 into Set1_train and Set1_cal
    n_train_seqs = round(0.8 * len(set1_seqs_clean))
    train_seqs = set(set1_seqs_clean[:n_train_seqs])
    cal_seqs = set(set1_seqs_clean[n_train_seqs:])

    set1_train = [p for p in set1_files if parse_stsd_sequence(p) in train_seqs]
    set1_cal = [p for p in set1_files if parse_stsd_sequence(p) in cal_seqs]

    splits = {
        "Set1_train": set1_train,
        "Set1_cal": set1_cal,
        "Set2": set2_files,
    }
    # Mandatory Charter v4.0 Gate 2 checks
    assert_session_disjoint_splits(splits, parse_stsd_sequence)
    assert_cal_set_untouched(["Set1_train"], cal_split_name="Set1_cal")

    return {
        "splits": splits,
        "summary": {
            "set1_total_images": len(set1_files),
            "set2_total_images": len(set2_files),
            "set1_total_sequences": len(set1_seqs_all),
            "set2_total_sequences": len(set2_seqs),
            "raw_set1_set2_sequence_overlap": len(overlap_1_2),
            "set1_train_images": len(set1_train),
            "set1_train_sequences": len(train_seqs),
            "set1_cal_images": len(set1_cal),
            "set1_cal_sequences": len(cal_seqs),
            "set2_eval_images": len(set2_files),
            "assert_session_disjoint_splits_passed": True,
            "assert_cal_set_untouched_passed": True,
        },
    }


def make_transform(input_size: int, crop_pct: float = 0.875, interp: T.InterpolationMode = T.InterpolationMode.BILINEAR) -> T.Compose:
    resize_size = int(input_size / crop_pct)
    return T.Compose(
        [
            T.Resize(resize_size, interpolation=interp),
            T.CenterCrop(input_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_ood_stress_tensors(
    inv2_items: list[tuple[Path, int]],
    stsd_set2_paths: list[str],
    transform: T.Compose,
    input_size: int,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Build 4 Target-Absent / OOD stress suites as normalized [N, 3, H, W] CPU tensors."""
    rng = np.random.default_rng(seed)

    # 1. Blank / constant gray images (100 images with gray level in [0.2, 0.8])
    blank_list = []
    for i in range(100):
        val = round((0.2 + 0.6 * (i / 99.0)) * 255)
        img = Image.fromarray(np.full((input_size, input_size, 3), val, dtype=np.uint8))
        blank_list.append(transform(img))
    blank_t = torch.stack(blank_list, dim=0)

    # 2. Gaussian noise images (100 images)
    noise_list = []
    for _ in range(100):
        arr = np.clip(rng.normal(127.5, 50.0, size=(input_size, input_size, 3)), 0, 255).astype(np.uint8)
        noise_list.append(transform(Image.fromarray(arr)))
    noise_t = torch.stack(noise_list, dim=0)

    # 3. 4x4 Scrambled-patch ImageNet-V2 images (100 images)
    scram_list = []
    tile = input_size // 4
    for idx in range(0, 1000, 10):
        path = inv2_items[idx][0]
        assert_no_forbidden_metadata({"image_path": str(path), "suite": "scrambled_4x4"})
        x = transform(Image.open(path).convert("RGB"))  # [3, H, W]
        patches = []
        for r in range(4):
            for c in range(4):
                patches.append(x[:, r * tile : (r + 1) * tile, c * tile : (c + 1) * tile].clone())
        perm = rng.permutation(16)
        out = torch.zeros_like(x)
        for k, p_idx in enumerate(perm):
            r, c = divmod(k, 4)
            out[:, r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = patches[int(p_idx)]
        scram_list.append(out)
    scram_t = torch.stack(scram_list, dim=0)

    # 4. Real-world non-ImageNet STSD Set2 road scenes (200 sequence-disjoint frames)
    step = max(1, len(stsd_set2_paths) // 200)
    chosen_stsd = stsd_set2_paths[::step][:200]
    stsd_list = []
    for p in chosen_stsd:
        assert_no_forbidden_metadata({"image_path": p, "suite": "stsd_set2_road"})
        stsd_list.append(transform(Image.open(p).convert("RGB")))
    stsd_t = torch.stack(stsd_list, dim=0)

    return {
        "blank_gray": blank_t,
        "gaussian_noise": noise_t,
        "scrambled_4x4": scram_t,
        "stsd_set2_road": stsd_t,
    }


def apply_vertical_shift(x: torch.Tensor, delta_y: float) -> torch.Tensor:
    """Shift tensor [B, C, H, W] vertically by round(delta_y * H) with edge-replication padding."""
    _, _, h, _ = x.shape
    dy = round(delta_y * h)
    if dy == 0:
        return x.clone()
    if dy > 0:
        # Shift content downward by dy pixels (replicate top edge)
        pad = x[:, :, :1, :].expand(-1, -1, dy, -1)
        return torch.cat([pad, x[:, :, : h - dy, :]], dim=2)
    # dy < 0: shift content upward by |dy| pixels (replicate bottom edge)
    ady = -dy
    pad = x[:, :, -1:, :].expand(-1, -1, ady, -1)
    return torch.cat([x[:, :, ady:, :], pad], dim=2)


# ---------------------------------------------------------------------------
# Model Loaders (Passive Baselines, GFNet, AdaptiveNN)
# ---------------------------------------------------------------------------


def load_passive_baselines(device: torch.device) -> tuple[nn.Module, nn.Module]:
    """Load passive single-pass ResNet-50 (224^2) and DeiT-S (224^2) before vendored timm."""
    import timm

    resnet50 = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1).to(device).eval()
    deits = timm.create_model("deit_small_patch16_224", pretrained=True).to(device).eval()
    return resnet50, deits


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


class GFNetWrapper:
    """Official GFNet (ResNet-50, 96x96 patch, T=5) clean inference wrapper."""

    def __init__(self, gfnet_repo: Path, ckpt_path: Path, device: torch.device) -> None:
        self.device = device
        repo_str = str(gfnet_repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import network as gf_network
        import utils as gf_utils

        import configs as gf_configs

        resnet_spec = importlib.util.spec_from_file_location("gf_resnet", gfnet_repo / "models" / "resnet.py")
        if resnet_spec is None or resnet_spec.loader is None:
            raise ImportError(f"Cannot load GFNet resnet from {gfnet_repo / 'models' / 'resnet.py'}")
        gf_resnet = importlib.util.module_from_spec(resnet_spec)
        resnet_spec.loader.exec_module(gf_resnet)

        self.gf_utils = gf_utils
        self.gf_network = gf_network

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model_arch: str = str(ckpt["model_name"])
        self.patch_size: int = int(ckpt["patch_size"])
        self.prime_size: int = int(ckpt["patch_size"])
        self.t_max: int = len(ckpt["flops"])
        self.official_flops: list[int] = [int(f) for f in ckpt["flops"]]
        self.official_anytime_in1k: list[float] = [float(a) for a in ckpt["anytime_classification"]]
        self.official_dynamic_thresholds: list[list[float]] = [
            [float(v) for v in row] for row in ckpt["dynamic_threshold"]
        ]

        cfg = gf_configs.model_configurations[self.model_arch]
        self.image_size: int = int(cfg["image_size"])
        self.crop_pct: float = float(cfg["crop_pct"])
        self.prime_interp: str = str(cfg["prime_interpolation"])

        state_dim = cfg["feature_map_channels"] * math.ceil(self.patch_size / 32) * math.ceil(self.patch_size / 32)
        self.model = gf_resnet.resnet50(pretrained=False).to(device).eval()
        self.model_prime = gf_resnet.resnet50(pretrained=False).to(device).eval()
        self.policy = (
            gf_network.ActorCritic(
                cfg["feature_map_channels"],
                state_dim,
                cfg["policy_hidden_dim"],
                cfg["policy_conv"],
            )
            .to(device)
            .eval()
        )
        self.fc = (
            gf_network.Full_layer(
                cfg["feature_num"],
                cfg["fc_hidden_dim"],
                cfg["fc_rnn"],
            )
            .to(device)
            .eval()
        )

        self.model.load_state_dict(_strip_module_prefix(ckpt["model_state_dict"]), strict=True)
        self.model_prime.load_state_dict(_strip_module_prefix(ckpt["model_prime_state_dict"]), strict=True)
        self.fc.load_state_dict(ckpt["fc"], strict=True)
        self.policy.load_state_dict(ckpt["policy"], strict=True)
        self.transform = make_transform(self.image_size, self.crop_pct, T.InterpolationMode.BILINEAR)

    @torch.inference_mode()
    def forward_all_steps(
        self,
        x: torch.Tensor,
        *,
        max_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run GFNet rollout for T=1..max_steps (optional B=1 early exit)."""
        steps = self.t_max if max_steps is None else max_steps
        bsz = x.size(0)
        memory = self.gf_network.Memory()
        logits_steps: list[torch.Tensor] = []
        actions_steps: list[torch.Tensor] = []

        input_prime = self.gf_utils.get_prime(x, self.prime_size, self.prime_interp)
        out_feat, state = self.model_prime(input_prime)
        out_logits = self.fc(out_feat, restart=True)
        logits_steps.append(out_logits)

        stopped_step = 1
        if early_exit_threshold is not None and bsz == 1:
            conf = float(F.softmax(out_logits, dim=1).max(dim=1).values.item())
            if conf >= early_exit_threshold or steps == 1:
                memory.clear_memory()
                return {
                    "logits": torch.stack(logits_steps, dim=1),
                    "actions": torch.zeros((1, 0, 2), device=x.device),
                    "stopped_step": stopped_step,
                }

        for patch_step in range(1, steps):
            action = self.policy.act(state, memory, restart_batch=(patch_step == 1), training=False)
            actions_steps.append(action)
            patches = self.gf_utils.get_patch(x, action, self.patch_size)
            out_feat, state = self.model(patches)
            out_logits = self.fc(out_feat, restart=False)
            logits_steps.append(out_logits)
            stopped_step = patch_step + 1
            if early_exit_threshold is not None and bsz == 1:
                conf = float(F.softmax(out_logits, dim=1).max(dim=1).values.item())
                if conf >= early_exit_threshold:
                    break

        memory.clear_memory()
        actions_tensor = torch.stack(actions_steps, dim=1) if actions_steps else torch.zeros((bsz, 0, 2), device=x.device)
        return {
            "logits": torch.stack(logits_steps, dim=1),  # [B, T, 1000]
            "actions": actions_tensor,  # [B, T-1, 2]
            "stopped_step": stopped_step,
        }

    @torch.inference_mode()
    def repeat_crop_stress(self, x: torch.Tensor, k_max: int = 16) -> dict[str, np.ndarray]:
        """U4 Repeat-Crop Stress Test: feed identical crop a_1 for k=1..k_max steps."""
        memory = self.gf_network.Memory()
        input_prime = self.gf_utils.get_prime(x, self.prime_size, self.prime_interp)
        out_feat, state0 = self.model_prime(input_prime)
        logits_0 = self.fc(out_feat, restart=True)
        h0 = self.fc.hidden.squeeze(0).clone()  # [B, 1024]

        action_1 = self.policy.act(state0, memory, restart_batch=True, training=False)
        patch_1 = self.gf_utils.get_patch(x, action_1, self.patch_size)
        feat_1, state_1 = self.model(patch_1)

        fc_norms = [h0.norm(dim=1).cpu().numpy()]
        pol_norms = [memory.hidden[-1].squeeze(0).norm(dim=1).cpu().numpy()]
        logits_all = [logits_0.cpu().numpy()]
        h_list = [h0.cpu().numpy()]

        # Step k=1 uses feat_1, then k=2..k_max feed the exact same feat_1 / state_1
        for k in range(1, k_max + 1):
            if k > 1:
                _ = self.policy.act(state_1, memory, restart_batch=False, training=False)
            out_logits = self.fc(feat_1, restart=False)
            hk = self.fc.hidden.squeeze(0).clone()
            fc_norms.append(hk.norm(dim=1).cpu().numpy())
            pol_norms.append(memory.hidden[-1].squeeze(0).norm(dim=1).cpu().numpy())
            logits_all.append(out_logits.cpu().numpy())
            h_list.append(hk.cpu().numpy())

        memory.clear_memory()
        return {
            "fc_norms": np.stack(fc_norms, axis=1),  # [B, k_max+1]
            "pol_norms": np.stack(pol_norms, axis=1),  # [B, k_max+1]
            "logits": np.stack(logits_all, axis=1),  # [B, k_max+1, 1000]
            "fc_hidden": np.stack(h_list, axis=1),  # [B, k_max+1, 1024]
        }


class AdaptiveNNWrapper:
    """Official AdaptiveNN (DeiT-S, 112x112 glance/focus on 288x288, T=5) wrapper."""

    def __init__(self, adaptivenn_repo: Path, ckpt_path: Path, device: torch.device) -> None:
        self.device = device
        self.image_size = 288
        self.glance_input_size = 112
        self.focus_patch_size = 112
        self.seq_len = 4
        self.t_max = self.seq_len + 1  # 1 glance + 4 focus = 5
        self.crop_pct = 224.0 / 256.0

        # Swap in AdaptiveNN's vendored timm cleanly without breaking already-instantiated passive models
        for mod_name in list(sys.modules.keys()):
            if mod_name == "timm" or mod_name.startswith("timm."):
                del sys.modules[mod_name]

        models_dir = str(adaptivenn_repo / "models")
        if models_dir not in sys.path:
            sys.path.insert(0, models_dir)

        dyn_mod = importlib.import_module("dynamic_deitS")
        self.model = dyn_mod.dynamic_deitS(
            seq_len=self.seq_len,
            feature_in_chans=384,
            recover_n=5,
            remaining_blocks=4,
            glance_input_size=self.glance_input_size,
            glance_net_depth=12,
            glance_net_mlp_ratio=4,
            glance_net_drop_path=0.1,
            focus_patch_size=self.focus_patch_size,
            focus_net_reg_size=160,
            focus_net_depth=12,
            focus_net_mlp_ratio=4,
            focus_net_drop_path=0.1,
            multi_cls_drop_path=0.1,
            policy_net_hidden_chans=128,
            policy_net_kernel_size=3,
            pretrained=False,
            num_classes=NUM_CLASSES,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model", ckpt)
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(device).eval()
        self.transform = make_transform(self.image_size, self.crop_pct, T.InterpolationMode.BICUBIC)

    @torch.inference_mode()
    def forward_all_steps(
        self,
        imgs: torch.Tensor,
        *,
        max_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Inference rollout for AdaptiveNN (skips training-only infer_focus_net_only)."""
        m = self.model
        steps = self.t_max if max_steps is None else max_steps
        bsz = imgs.size(0)

        with torch.amp.autocast("cuda", enabled=True):
            x = F.interpolate(imgs, size=(m.glance_input_size, m.glance_input_size), mode="bicubic")
            global_features = m.glance_net(x, remaining_blocks=m.remaining_blocks)

            x_glance = m.policy_net_norm[0](m.glance_net(global_features, remaining_blocks=-m.remaining_blocks))
            x_glance = torch.flatten(m.policy_net_avgpool(x_glance.transpose(1, 2)), 1)
            x_glance = m.policy_net_head[0](m.policy_net_pre_logits(x_glance))

            logits_steps: list[torch.Tensor] = [x_glance.float()]
            actions_steps: list[torch.Tensor] = []
            state_values_steps: list[torch.Tensor] = []
            stopped_step = 1

            if early_exit_threshold is not None and bsz == 1:
                conf = float(F.softmax(x_glance.float(), dim=1).max(dim=1).values.item())
                if conf >= early_exit_threshold or steps == 1:
                    return {
                        "logits": torch.stack(logits_steps, dim=1),
                        "actions": torch.zeros((1, 0, 2), device=imgs.device),
                        "state_values": torch.zeros((1, 0), device=imgs.device),
                        "stopped_step": stopped_step,
                    }

            updated_features = global_features
            for focus_step_index in range(min(steps - 1, self.seq_len)):
                b_cur, l_tok, c_dim = updated_features.shape
                h_feat = int(l_tok**0.5)
                sv = m.policy_net_patch_stateV(
                    m.policy_net_patch_norm_list_stateV[focus_step_index](updated_features)
                    .permute(0, 2, 1)
                    .reshape(b_cur, c_dim, h_feat, h_feat)
                    .contiguous(),
                    focus_step_index,
                )
                actions_2d = m.policy_net_patch(
                    m.policy_net_patch_norm_list[focus_step_index](updated_features)
                    .permute(0, 2, 1)
                    .reshape(b_cur, c_dim, h_feat, h_feat)
                    .contiguous(),
                    focus_step_index,
                )
                state_values_steps.append(sv.squeeze(-1).float())
                actions_steps.append(actions_2d.float())

                actions_4d = torch.cat([actions_2d, torch.ones_like(actions_2d)], dim=1)
                x_patch, reuse_feat_grid, grid = m.get_img_patches(imgs, actions_4d, m.focus_patch_size, imgs.shape[-1])
                feat_to_reuse = m.policy_net_recover_reuseMLP(
                    m.policy_net_recover_reuseMLP_preLN_list[focus_step_index](
                        m.get_reuse_faet(
                            input_faet=updated_features,
                            reuse_feat_grid=reuse_feat_grid,
                            focus_step_index=focus_step_index,
                        )
                    )
                )
                local_features = m.focus_net(x_patch, remaining_blocks=0, context_embed=feat_to_reuse)
                _, whww, _ = local_features.shape
                recover_policy_weight = m.policy_net_recover(
                    m.policy_net_recover_preLN_list[focus_step_index](local_features)
                )
                neighbor_coords_index, outlier_mask = m.window_neighbor_grid(
                    b_cur, grid, m.focus_feature_size, m.glance_feature_size
                )
                recover_policy_weight = recover_policy_weight * outlier_mask
                relative_position_weight = (
                    torch.zeros(
                        (b_cur, whww, m.glance_feature_size**2),
                        device=recover_policy_weight.device,
                        dtype=recover_policy_weight.dtype,
                    )
                    .scatter_add_(dim=2, index=neighbor_coords_index, src=recover_policy_weight)
                    .permute(0, 2, 1)
                )
                # Additive state update (AdaptiveNN Nature MI 2025, Eq. 20-23)
                updated_features = relative_position_weight @ local_features + updated_features

                x_cls = m.policy_net_norm[focus_step_index + 1](
                    m.policy_net_classifier_list[focus_step_index](updated_features)
                )
                x_cls = torch.flatten(m.policy_net_avgpool(x_cls.transpose(1, 2)), 1)
                x_cls = m.policy_net_head[focus_step_index + 1](m.policy_net_pre_logits(x_cls))
                logits_steps.append(x_cls.float())
                stopped_step = focus_step_index + 2

                if early_exit_threshold is not None and bsz == 1:
                    conf = float(F.softmax(x_cls.float(), dim=1).max(dim=1).values.item())
                    if conf >= early_exit_threshold:
                        break

        actions_tensor = torch.stack(actions_steps, dim=1) if actions_steps else torch.zeros((bsz, 0, 2), device=imgs.device)
        sv_tensor = (
            torch.stack(state_values_steps, dim=1) if state_values_steps else torch.zeros((bsz, 0), device=imgs.device)
        )
        return {
            "logits": torch.stack(logits_steps, dim=1),  # [B, T, 1000]
            "actions": actions_tensor,  # [B, T-1, 2]
            "state_values": sv_tensor,  # [B, T-1]
            "stopped_step": stopped_step,
        }

    @torch.inference_mode()
    def repeat_crop_stress(self, imgs: torch.Tensor, k_max: int = 16) -> dict[str, np.ndarray]:
        """U4 Repeat-Crop Stress Test: feed identical crop a_1 for k=1..k_max additive updates."""
        m = self.model
        with torch.amp.autocast("cuda", enabled=True):
            x = F.interpolate(imgs, size=(m.glance_input_size, m.glance_input_size), mode="bicubic")
            global_features = m.glance_net(x, remaining_blocks=m.remaining_blocks)

            x_glance = m.policy_net_norm[0](m.glance_net(global_features, remaining_blocks=-m.remaining_blocks))
            x_glance = torch.flatten(m.policy_net_avgpool(x_glance.transpose(1, 2)), 1)
            x_glance = m.policy_net_head[0](m.policy_net_pre_logits(x_glance))

            updated_features = global_features.clone()
            b_cur, l_tok, c_dim = updated_features.shape
            h_feat = int(l_tok**0.5)

            # Fix crop to step 0's selected action a_1
            actions_2d = m.policy_net_patch(
                m.policy_net_patch_norm_list[0](updated_features)
                .permute(0, 2, 1)
                .reshape(b_cur, c_dim, h_feat, h_feat)
                .contiguous(),
                0,
            )
            actions_4d = torch.cat([actions_2d, torch.ones_like(actions_2d)], dim=1)
            x_patch_1, reuse_feat_grid_1, grid_1 = m.get_img_patches(imgs, actions_4d, m.focus_patch_size, imgs.shape[-1])
            neighbor_coords_index_1, outlier_mask_1 = m.window_neighbor_grid(
                b_cur, grid_1, m.focus_feature_size, m.glance_feature_size
            )

            norms = [updated_features.float().flatten(1).norm(dim=1).cpu().numpy()]
            states_flat = [updated_features.float().flatten(1).cpu().numpy()]
            logits_all = [x_glance.float().cpu().numpy()]

            for k in range(1, k_max + 1):
                step_idx = min(k - 1, self.seq_len - 1)
                feat_to_reuse = m.policy_net_recover_reuseMLP(
                    m.policy_net_recover_reuseMLP_preLN_list[step_idx](
                        m.get_reuse_faet(
                            input_faet=updated_features,
                            reuse_feat_grid=reuse_feat_grid_1,
                            focus_step_index=step_idx,
                        )
                    )
                )
                local_features = m.focus_net(x_patch_1, remaining_blocks=0, context_embed=feat_to_reuse)
                _, whww, _ = local_features.shape
                recover_policy_weight = m.policy_net_recover(
                    m.policy_net_recover_preLN_list[step_idx](local_features)
                )
                recover_policy_weight = recover_policy_weight * outlier_mask_1
                relative_position_weight = (
                    torch.zeros(
                        (b_cur, whww, m.glance_feature_size**2),
                        device=recover_policy_weight.device,
                        dtype=recover_policy_weight.dtype,
                    )
                    .scatter_add_(dim=2, index=neighbor_coords_index_1, src=recover_policy_weight)
                    .permute(0, 2, 1)
                )
                updated_features = relative_position_weight @ local_features + updated_features

                x_cls = m.policy_net_norm[step_idx + 1](m.policy_net_classifier_list[step_idx](updated_features))
                x_cls = torch.flatten(m.policy_net_avgpool(x_cls.transpose(1, 2)), 1)
                x_cls = m.policy_net_head[step_idx + 1](m.policy_net_pre_logits(x_cls))

                norms.append(updated_features.float().flatten(1).norm(dim=1).cpu().numpy())
                states_flat.append(updated_features.float().flatten(1).cpu().numpy())
                logits_all.append(x_cls.float().cpu().numpy())

        return {
            "state_norms": np.stack(norms, axis=1),  # [B, k_max+1]
            "states_flat": np.stack(states_flat, axis=1),  # [B, k_max+1, 49*384]
            "logits": np.stack(logits_all, axis=1),  # [B, k_max+1, 1000]
        }


# ---------------------------------------------------------------------------
# U1: True End-to-End Hardware Profiling (B=1 & B=32, 50 Hz NVML)
# ---------------------------------------------------------------------------


def profile_e2e_and_gpu(
    image_paths: list[Path],
    transform: T.Compose,
    forward_fn: Any,
    device: torch.device,
    *,
    batch_size: int,
    warmup_batches: int = 2,
    use_autocast: bool = False,
) -> dict[str, Any]:
    """Measure true end-to-end wall-clock ms/img & 50 Hz NVML J/img including CPU decode/crop."""
    n_imgs = len(image_paths)
    assert n_imgs >= batch_size and n_imgs % batch_size == 0

    # Warmup (end-to-end)
    with torch.inference_mode():
        for w in range(warmup_batches):
            batch_paths = image_paths[(w * batch_size) % n_imgs : ((w * batch_size) % n_imgs) + batch_size]
            imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in batch_paths], dim=0).to(
                device, non_blocking=True
            )
            with torch.amp.autocast("cuda", enabled=use_autocast):
                _ = forward_fn(imgs)
        torch.cuda.synchronize()

    # Measured End-to-End run (includes PIL disk decode + CPU resize/crop/normalize + H2D + GPU forward + policy)
    mon = NVMLPowerMonitor()
    mon.start()
    t0 = time.perf_counter()
    step_counts: list[int] = []
    with torch.inference_mode():
        for start in range(0, n_imgs, batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in batch_paths], dim=0).to(
                device, non_blocking=True
            )
            with torch.amp.autocast("cuda", enabled=use_autocast):
                out = forward_fn(imgs)
            if isinstance(out, dict) and "stopped_step" in out:
                step_counts.append(int(out["stopped_step"]))
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    pwr = mon.stop()

    e2e_ms_per_img = (t1 - t0) * 1000.0 / n_imgs
    e2e_j_per_img = pwr["energy_joules"] / n_imgs

    # Separate GPU-only forward timing (all n_imgs preloaded on GPU so dynamic stopping matches E2E exactly)
    preloaded_all = torch.stack([transform(Image.open(p).convert("RGB")) for p in image_paths], dim=0).to(device)
    with torch.inference_mode():
        for w in range(warmup_batches):
            s_idx = (w * batch_size) % n_imgs
            with torch.amp.autocast("cuda", enabled=use_autocast):
                _ = forward_fn(preloaded_all[s_idx : s_idx + batch_size])
        torch.cuda.synchronize()
        g0 = time.perf_counter()
        for start in range(0, n_imgs, batch_size):
            with torch.amp.autocast("cuda", enabled=use_autocast):
                _ = forward_fn(preloaded_all[start : start + batch_size])
        torch.cuda.synchronize()
        g1 = time.perf_counter()
    del preloaded_all
    gpu_only_ms_per_img = (g1 - g0) * 1000.0 / n_imgs
    cpu_overhead_ms = max(0.0, e2e_ms_per_img - gpu_only_ms_per_img)

    res: dict[str, Any] = {
        "batch_size": int(batch_size),
        "num_images": int(n_imgs),
        "includes_cpu_crop_and_io": True,
        "ms_per_image": round(e2e_ms_per_img, 4),
        "joules_per_image": round(e2e_j_per_img, 5),
        "gpu_only_ms_per_image": round(gpu_only_ms_per_img, 4),
        "cpu_io_overhead_ms_per_image": round(cpu_overhead_ms, 4),
        "cpu_io_overhead_share_pct": round(100.0 * cpu_overhead_ms / max(e2e_ms_per_img, 1e-9), 2),
        "avg_power_w": round(pwr["avg_power_w"], 2),
        "peak_power_w": round(pwr["peak_power_w"], 2),
        "nvml_samples": int(pwr["num_samples"]),
    }
    if step_counts:
        res["mean_executed_steps"] = round(float(np.mean(step_counts)), 4)
    return res


# ---------------------------------------------------------------------------
# Causal Stopping Policies & Gate 1 Verification (U3)
# ---------------------------------------------------------------------------


def make_causal_conf_policy(thresholds: np.ndarray) -> Any:
    """Strict causal threshold policy on softmax probabilities [N, T, C]."""
    thresh = np.asarray(thresholds, dtype=np.float64)

    def policy_fn(probs_ntc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, t_max, _ = probs_ntc.shape
        confs = probs_ntc.max(axis=2)  # [N, T]
        preds = probs_ntc.argmax(axis=2).astype(np.float64)  # [N, T]
        running_max = np.maximum.accumulate(confs, axis=1)
        hit = np.zeros((n, t_max), dtype=bool)
        for t in range(t_max):
            hit[:, t] = confs[:, t] >= thresh[t]
        stop_steps = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max).astype(np.int64)
        return stop_steps, running_max, preds

    return policy_fn


def make_causal_value_policy(threshold: float) -> Any:
    """Strict causal stopping policy on AdaptiveNN PPO value-net scores [N, T_val]."""

    def policy_fn(values_nt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, t_max = values_nt.shape
        running_min = np.minimum.accumulate(values_nt, axis=1)
        # Lower remaining expected value => stop early
        hit = values_nt <= threshold
        stop_steps = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, t_max + 1).astype(np.int64)
        return stop_steps, running_min, values_nt

    return policy_fn


def evaluate_stopping_curve(
    probs_ntc: np.ndarray,
    targets: np.ndarray | None,
    thresholds_list: list[tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Evaluate causal stopping across threshold vectors; returns accuracy/steps/histogram."""
    n, t_max, _ = probs_ntc.shape
    results = []
    for label, thresh_vec in thresholds_list:
        policy_fn = make_causal_conf_policy(thresh_vec)
        stop_steps, _, preds_nt = policy_fn(probs_ntc)
        chosen_preds = preds_nt[np.arange(n), stop_steps - 1].astype(np.int64)
        hist = [int(np.sum(stop_steps == t)) for t in range(1, t_max + 1)]
        row: dict[str, Any] = {
            "threshold_label": label,
            "thresholds": [round(float(v), 5) for v in thresh_vec],
            "mean_steps": round(float(np.mean(stop_steps)), 4),
            "early_exit_rate_pct": round(100.0 * float(np.mean(stop_steps < t_max)), 2),
            "exit_at_t1_rate_pct": round(100.0 * float(np.mean(stop_steps == 1)), 2),
            "first_hit_histogram": hist,
        }
        if targets is not None:
            row["top1_acc_pct"] = round(100.0 * float(np.mean(chosen_preds == targets)), 3)
        results.append(row)
    return results


# ---------------------------------------------------------------------------
# Batched Inference Helpers
# ---------------------------------------------------------------------------


def run_active_dataset(
    wrapper: GFNetWrapper | AdaptiveNNWrapper,
    tensors_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Run full-T rollout over a CPU tensor dataset [N, 3, H, W]."""
    n = tensors_cpu.size(0)
    logits_chunks = []
    actions_chunks = []
    sv_chunks = []
    for start in range(0, n, batch_size):
        batch = tensors_cpu[start : start + batch_size].to(device, non_blocking=True)
        out = wrapper.forward_all_steps(batch)
        logits_chunks.append(out["logits"].cpu().numpy())
        actions_chunks.append(out["actions"].cpu().numpy())
        if "state_values" in out:
            sv_chunks.append(out["state_values"].cpu().numpy())
    res: dict[str, np.ndarray] = {
        "logits": np.concatenate(logits_chunks, axis=0),  # [N, T, 1000]
        "actions": np.concatenate(actions_chunks, axis=0),  # [N, T-1, 2]
    }
    if sv_chunks:
        res["state_values"] = np.concatenate(sv_chunks, axis=0)
    return res


@torch.inference_mode()
def run_passive_accuracy(
    model: nn.Module,
    tensors_cpu: torch.Tensor,
    targets: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    use_autocast: bool = False,
) -> float:
    preds_all = []
    for start in range(0, tensors_cpu.size(0), batch_size):
        batch = tensors_cpu[start : start + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_autocast):
            logits = model(batch)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_all, axis=0)
    return round(100.0 * float(np.mean(preds == targets)), 3)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# U4: Monotonicity & Repeat-Crop Summary
# ---------------------------------------------------------------------------


def compute_monotonicity_stats(logits_ntc: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    preds = logits_ntc.argmax(axis=2)  # [N, T]
    correct = preds == targets[:, None]
    _, t_max = correct.shape

    per_step_acc = {f"T{t + 1}": round(100.0 * float(correct[:, t].mean()), 3) for t in range(t_max)}
    c1_to_wt = float(np.mean(correct[:, 0] & (~correct[:, -1])))
    w1_to_ct = float(np.mean((~correct[:, 0]) & correct[:, -1]))
    t1_correct_count = max(1, int(correct[:, 0].sum()))
    c1_degrade_given_c1 = float(np.sum(correct[:, 0] & (~correct[:, -1])) / t1_correct_count)

    step_transitions = []
    for t in range(t_max - 1):
        cw = 100.0 * float(np.mean(correct[:, t] & (~correct[:, t + 1])))
        wc = 100.0 * float(np.mean((~correct[:, t]) & correct[:, t + 1]))
        step_transitions.append(
            {
                "from_step": t + 1,
                "to_step": t + 2,
                "correct_to_wrong_pct": round(cw, 3),
                "wrong_to_correct_pct": round(wc, 3),
                "net_gain_pct": round(wc - cw, 3),
            }
        )
    return {
        "fixed_T_acc_pct": per_step_acc,
        "correct_t1_to_wrong_tmax_all_pct": round(100.0 * c1_to_wt, 3),
        "correct_t1_to_wrong_tmax_given_t1_correct_pct": round(100.0 * c1_degrade_given_c1, 3),
        "wrong_t1_to_correct_tmax_all_pct": round(100.0 * w1_to_ct, 3),
        "step_transitions": step_transitions,
    }


def summarize_repeat_crop(
    norms: np.ndarray,
    states: np.ndarray,
    logits: np.ndarray,
    targets: np.ndarray,
    extra_norms: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Summarize Repeat-Crop Stress Test across k=0..k_max."""
    _, k_plus_1 = norms.shape
    ref_norm_k0 = np.maximum(norms[:, 0], 1e-8)
    s1 = states[:, 1, :]
    s1_norm = np.maximum(np.linalg.norm(s1, axis=1), 1e-8)
    l1 = logits[:, 1, :]
    p1 = l1.argmax(axis=1)

    rows = []
    for k in range(k_plus_1):
        sk = states[:, k, :]
        sk_norm = np.maximum(np.linalg.norm(sk, axis=1), 1e-8)
        cos_vs_k1 = float(np.mean(np.sum(sk * s1, axis=1) / (sk_norm * s1_norm)))
        lk = logits[:, k, :]
        logit_drift = float(np.mean(np.linalg.norm(lk - l1, axis=1)))
        pk = lk.argmax(axis=1)
        flip_vs_k1 = 100.0 * float(np.mean(pk != p1))
        acc_k = 100.0 * float(np.mean(pk == targets))
        row: dict[str, Any] = {
            "k": int(k),
            "state_l2_norm_mean": round(float(np.mean(norms[:, k])), 4),
            "state_l2_ratio_vs_k0": round(float(np.mean(norms[:, k] / ref_norm_k0)), 4),
            "state_cos_vs_k1": round(cos_vs_k1, 5),
            "logit_l2_drift_vs_k1": round(logit_drift, 4),
            "pred_flip_vs_k1_pct": round(flip_vs_k1, 2),
            "top1_acc_pct": round(acc_k, 2),
        }
        if extra_norms is not None:
            row["policy_gru_l2_norm_mean"] = round(float(np.mean(extra_norms[:, k])), 4)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# U5: Counterfactual Faithfulness (Fixated-Crop Mask vs Equal-Area Random Mask)
# ---------------------------------------------------------------------------


def build_counterfactual_masked_tensors(
    tensors_cpu: torch.Tensor,
    actions_nt2: np.ndarray,
    patch_size: int,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Mask union of fixated crops vs equal-area random mask (0 in normalized space = channel mean)."""
    rng = np.random.default_rng(seed)
    n, _, h, w = tensors_cpu.shape
    fix_masked = tensors_cpu.clone()
    rnd_masked = tensors_cpu.clone()
    fix_area_fracs = []
    rnd_area_fracs = []

    for i in range(n):
        fmask = np.zeros((h, w), dtype=bool)
        for t in range(actions_nt2.shape[1]):
            ay, ax = float(actions_nt2[i, t, 0]), float(actions_nt2[i, t, 1])
            y1 = int(np.clip(math.floor(ay * (h - patch_size)), 0, h - patch_size))
            x1 = int(np.clip(math.floor(ax * (w - patch_size)), 0, w - patch_size))
            fmask[y1 : y1 + patch_size, x1 : x1 + patch_size] = True

        target_pixels = int(fmask.sum())
        rmask = np.zeros((h, w), dtype=bool)
        # Place random patch_size x patch_size rectangles until reaching >= target_pixels, then trim excess
        attempts = 0
        while int(rmask.sum()) < target_pixels and attempts < 64:
            ry = int(rng.integers(0, h - patch_size + 1))
            rx = int(rng.integers(0, w - patch_size + 1))
            rmask[ry : ry + patch_size, rx : rx + patch_size] = True
            attempts += 1
        cur_pixels = int(rmask.sum())
        if cur_pixels > target_pixels:
            ys, xs = np.where(rmask)
            drop_idx = rng.choice(len(ys), size=cur_pixels - target_pixels, replace=False)
            rmask[ys[drop_idx], xs[drop_idx]] = False
        elif cur_pixels < target_pixels:
            ys, xs = np.where(~rmask)
            add_idx = rng.choice(len(ys), size=target_pixels - cur_pixels, replace=False)
            rmask[ys[add_idx], xs[add_idx]] = True

        fix_masked[i, :, torch.from_numpy(fmask)] = 0.0
        rnd_masked[i, :, torch.from_numpy(rmask)] = 0.0
        fix_area_fracs.append(float(fmask.mean()))
        rnd_area_fracs.append(float(rmask.mean()))

    stats = {
        "mean_fixated_area_pct": round(100.0 * float(np.mean(fix_area_fracs)), 2),
        "mean_random_area_pct": round(100.0 * float(np.mean(rnd_area_fracs)), 2),
        "max_abs_area_diff_pct": round(
            100.0 * float(np.max(np.abs(np.array(fix_area_fracs) - np.array(rnd_area_fracs)))), 4
        ),
    }
    return fix_masked, rnd_masked, stats


# ---------------------------------------------------------------------------
# Main Audit Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Tranche 1A: 5-Axis Forensic Audit of GFNet & AdaptiveNN")
    p.add_argument(
        "--imagenetv2-dir",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "datasets/imagenetv2/imagenetv2-matched-frequency-format-val",
    )
    p.add_argument("--stsd-dir", type=Path, default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "datasets/stsd")
    p.add_argument("--gfnet-repo", type=Path, default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/GFNet")
    p.add_argument("--adaptivenn-repo", type=Path, default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/AdaptiveNN")
    p.add_argument(
        "--gfnet-ckpt",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/checkpoints/gfnet_resnet50_96.pth.tar",
    )
    p.add_argument(
        "--adaptivenn-ckpt",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")) / "third_party/checkpoints/adaptivenn_deits.pth",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/results/phase1_tranche1a_gfnet_adaptivenn.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pynvml.nvmlInit()
    gpu_name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8")

    print(f"[INFO] Device: {device} ({gpu_name})")

    # Provenance records (Charter v4.0 Gate 2)
    gfnet_prov = ProvenanceRecord(name="GFNet-ResNet50-96", tags=frozenset({SupervisionTag.IMAGE_LABEL}))
    adaptivenn_prov = ProvenanceRecord(name="AdaptiveNN-DeiT-S-112", tags=frozenset({SupervisionTag.IMAGE_LABEL}))
    assert_zero_bbox_claim(gfnet_prov)
    assert_zero_bbox_claim(adaptivenn_prov)

    # 1. Datasets: ImageNet-V2 (1,000 stratified, 1 per class) & Sequence-Disjoint STSD
    print("[STEP 1] Loading ImageNet-V2 stratified (1,000 imgs, 1/class) & verifying sequence-disjoint STSD...")
    inv2_items = load_imagenetv2_stratified(args.imagenetv2_dir, per_class=1)
    inv2_paths = [p for p, _ in inv2_items]
    inv2_targets = np.array([y for _, y in inv2_items], dtype=np.int64)
    idx_500 = np.arange(0, 1000, 2)
    idx_200 = np.arange(0, 1000, 5)
    hw_paths_128 = inv2_paths[:128]

    stsd_info = build_sequence_disjoint_stsd_splits(args.stsd_dir)
    print(f"  STSD verified sequence-disjoint: {stsd_info['summary']}")

    # 2. Load Passive Baselines first (before AdaptiveNN's vendored timm)
    print("[STEP 2] Loading passive ResNet-50 (224^2) & DeiT-S (224^2) baselines...")
    passive_resnet50, passive_deits = load_passive_baselines(device)
    tf_224_bilinear = make_transform(224, 0.875, T.InterpolationMode.BILINEAR)
    tf_224_bicubic = make_transform(224, 0.875, T.InterpolationMode.BICUBIC)

    # Pre-load 1,000 ImageNet-V2 tensors for 224 (GFNet/ResNet50), 224-bicubic (DeiT-S), 288-bicubic (AdaptiveNN)
    print("[STEP 2b] Decoding 1,000 ImageNet-V2 images into CPU tensors...")
    x_224_bil = torch.stack([tf_224_bilinear(Image.open(p).convert("RGB")) for p in inv2_paths], dim=0)
    x_224_bic = torch.stack([tf_224_bicubic(Image.open(p).convert("RGB")) for p in inv2_paths], dim=0)

    passive_r50_acc = run_passive_accuracy(passive_resnet50, x_224_bil, inv2_targets, device, batch_size=64)
    passive_deits_acc = run_passive_accuracy(
        passive_deits, x_224_bic, inv2_targets, device, batch_size=64, use_autocast=True
    )
    print(f"  Passive ResNet-50 (224^2) ImageNet-V2 Top-1: {passive_r50_acc:.3f}%")
    print(f"  Passive DeiT-S    (224^2) ImageNet-V2 Top-1: {passive_deits_acc:.3f}%")

    # U1 Passive hardware profiles (B=1 & B=32)
    print("[STEP 3] U1 Hardware Profiling: Passive ResNet-50 & DeiT-S (B=1 & B=32)...")
    hw_passive_r50_b1 = profile_e2e_and_gpu(hw_paths_128, tf_224_bilinear, passive_resnet50, device, batch_size=1)
    hw_passive_r50_b32 = profile_e2e_and_gpu(hw_paths_128, tf_224_bilinear, passive_resnet50, device, batch_size=32)
    hw_passive_deit_b1 = profile_e2e_and_gpu(
        hw_paths_128, tf_224_bicubic, passive_deits, device, batch_size=1, use_autocast=True
    )
    hw_passive_deit_b32 = profile_e2e_and_gpu(
        hw_paths_128, tf_224_bicubic, passive_deits, device, batch_size=32, use_autocast=True
    )

    # 3. Load GFNet & AdaptiveNN
    print("[STEP 4] Loading GFNet (ResNet-50 96x96, T=5) & AdaptiveNN (DeiT-S 112x112 on 288^2, T=5)...")
    gfnet = GFNetWrapper(args.gfnet_repo, args.gfnet_ckpt, device)
    adaptivenn = AdaptiveNNWrapper(args.adaptivenn_repo, args.adaptivenn_ckpt, device)
    x_288_bic = torch.stack([adaptivenn.transform(Image.open(p).convert("RGB")) for p in inv2_paths], dim=0)

    # -----------------------------------------------------------------------
    # U1: Active Models End-to-End Hardware (B=1 & B=32)
    # -----------------------------------------------------------------------
    print("[STEP 5] U1 Hardware Profiling: GFNet & AdaptiveNN (B=1 & B=32, T=1, T=5, Dynamic Early-Exit)...")
    hw_gfnet_t5_b1 = profile_e2e_and_gpu(
        hw_paths_128, gfnet.transform, lambda z: gfnet.forward_all_steps(z, max_steps=5), device, batch_size=1
    )
    hw_gfnet_t5_b32 = profile_e2e_and_gpu(
        hw_paths_128, gfnet.transform, lambda z: gfnet.forward_all_steps(z, max_steps=5), device, batch_size=32
    )
    hw_gfnet_t1_b1 = profile_e2e_and_gpu(
        hw_paths_128, gfnet.transform, lambda z: gfnet.forward_all_steps(z, max_steps=1), device, batch_size=1
    )
    hw_gfnet_dyn80_b1 = profile_e2e_and_gpu(
        hw_paths_128,
        gfnet.transform,
        lambda z: gfnet.forward_all_steps(z, max_steps=5, early_exit_threshold=0.80),
        device,
        batch_size=1,
    )

    hw_adnn_t5_b1 = profile_e2e_and_gpu(
        hw_paths_128, adaptivenn.transform, lambda z: adaptivenn.forward_all_steps(z, max_steps=5), device, batch_size=1
    )
    hw_adnn_t5_b32 = profile_e2e_and_gpu(
        hw_paths_128, adaptivenn.transform, lambda z: adaptivenn.forward_all_steps(z, max_steps=5), device, batch_size=32
    )
    hw_adnn_t1_b1 = profile_e2e_and_gpu(
        hw_paths_128, adaptivenn.transform, lambda z: adaptivenn.forward_all_steps(z, max_steps=1), device, batch_size=1
    )
    hw_adnn_dyn80_b1 = profile_e2e_and_gpu(
        hw_paths_128,
        adaptivenn.transform,
        lambda z: adaptivenn.forward_all_steps(z, max_steps=5, early_exit_threshold=0.80),
        device,
        batch_size=1,
    )

    # -----------------------------------------------------------------------
    # U2: Fixed-T Accuracy Curves & Upsampled-Low-Res Control (2611.26904)
    # -----------------------------------------------------------------------
    print("[STEP 6] U2: Full Fixed-T (1,000 imgs) & Upsampled-Low-Res vs True High-Res Control (500 imgs)...")
    gf_clean = run_active_dataset(gfnet, x_224_bil, device, batch_size=64)
    ad_clean = run_active_dataset(adaptivenn, x_288_bic, device, batch_size=64)

    gf_probs = softmax_np(gf_clean["logits"])
    ad_probs = softmax_np(ad_clean["logits"])

    gf_mono = compute_monotonicity_stats(gf_clean["logits"], inv2_targets)
    ad_mono = compute_monotonicity_stats(ad_clean["logits"], inv2_targets)
    print(f"  GFNet Fixed-T:      {gf_mono['fixed_T_acc_pct']}")
    print(f"  AdaptiveNN Fixed-T: {ad_mono['fixed_T_acc_pct']}")

    # Upsampled-low-res control on 500 stratified images (same compute/policy, ZERO new high-res pixels)
    x_gf_500 = x_224_bil[idx_500]
    x_gf_500_up = F.interpolate(
        F.interpolate(x_gf_500, size=(96, 96), mode="bilinear", align_corners=True),
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
    )
    gf_up_out = run_active_dataset(gfnet, x_gf_500_up, device, batch_size=64)
    gf_true_500_acc = compute_monotonicity_stats(gf_clean["logits"][idx_500], inv2_targets[idx_500])["fixed_T_acc_pct"]
    gf_up_500_acc = compute_monotonicity_stats(gf_up_out["logits"], inv2_targets[idx_500])["fixed_T_acc_pct"]

    x_ad_500 = x_288_bic[idx_500]
    x_ad_500_up = F.interpolate(
        F.interpolate(x_ad_500, size=(112, 112), mode="bicubic", align_corners=False),
        size=(288, 288),
        mode="bicubic",
        align_corners=False,
    )
    ad_up_out = run_active_dataset(adaptivenn, x_ad_500_up, device, batch_size=64)
    ad_true_500_acc = compute_monotonicity_stats(ad_clean["logits"][idx_500], inv2_targets[idx_500])["fixed_T_acc_pct"]
    ad_up_500_acc = compute_monotonicity_stats(ad_up_out["logits"], inv2_targets[idx_500])["fixed_T_acc_pct"]

    def _decompose_new_pixel(true_acc: dict[str, float], up_acc: dict[str, float]) -> dict[str, Any]:
        total_gain = true_acc["T5"] - true_acc["T1"]
        recompute_gain = up_acc["T5"] - up_acc["T1"]
        new_pixel_gain = true_acc["T5"] - up_acc["T5"]
        share = (100.0 * new_pixel_gain / total_gain) if abs(total_gain) > 1e-6 else 0.0
        return {
            "num_images": 500,
            "true_highres_fixed_T_pct": true_acc,
            "upsampled_lowres_fixed_T_pct": up_acc,
            "total_gain_T5_minus_T1_pp": round(total_gain, 3),
            "upsample_recompute_gain_pp": round(recompute_gain, 3),
            "true_new_pixel_gain_pp": round(new_pixel_gain, 3),
            "true_new_pixel_share_of_total_gain_pct": round(share, 2),
        }

    gf_u2_decomp = _decompose_new_pixel(gf_true_500_acc, gf_up_500_acc)
    ad_u2_decomp = _decompose_new_pixel(ad_true_500_acc, ad_up_500_acc)

    # -----------------------------------------------------------------------
    # U3: Target-Absent / OOD / Spatial-Shift Stopping + Gate 1 Causality
    # -----------------------------------------------------------------------
    print("[STEP 7] U3: Target-Absent / OOD / Spatial-Shift Stopping & Strict Causality Gate...")
    thresh_grid = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    const_thresh_list = [(f"tau={t:.2f}", np.array([t, t, t, t, -1.0])) for t in thresh_grid]

    # Gate 1: Verify strict causality on ALL stopping policies
    assert_strict_causality(make_causal_conf_policy(np.array([0.80, 0.80, 0.80, 0.80, -1.0])), gf_probs[:64])
    assert_strict_causality(make_causal_conf_policy(np.array([0.80, 0.80, 0.80, 0.80, -1.0])), ad_probs[:64])
    assert_strict_causality(
        make_causal_conf_policy(np.array(gfnet.official_dynamic_thresholds[15])), gf_probs[:64]
    )
    ad_sv_clean = ad_clean["state_values"]  # [1000, 4]
    sv_med = float(np.median(ad_sv_clean))
    assert_strict_causality(make_causal_value_policy(sv_med), ad_sv_clean[:64])
    print("  [GATE 1 PASSED] assert_strict_causality passed on GFNet conf, GFNet official, AdaptiveNN conf & value-net!")

    # Clean threshold sweeps
    gf_u3_clean = evaluate_stopping_curve(gf_probs, inv2_targets, const_thresh_list)
    ad_u3_clean = evaluate_stopping_curve(ad_probs, inv2_targets, const_thresh_list)

    # GFNet official ImageNet-1k dynamic thresholds (indices 5, 10, 15, 20, 25, 30, 35)
    gf_official_thresh_list = [
        (f"official_idx_{idx}", np.array(gfnet.official_dynamic_thresholds[idx]))
        for idx in (5, 10, 15, 20, 25, 30, 35)
    ]
    gf_u3_official_clean = evaluate_stopping_curve(gf_probs, inv2_targets, gf_official_thresh_list)

    # AdaptiveNN native PPO value-net stopping sweep (quantiles of clean state values)
    ad_sv_quantiles = [float(np.quantile(ad_sv_clean[:, 0], q)) for q in (0.20, 0.40, 0.60, 0.80)]
    ad_sv_clean_sweep = []
    for q, thr in zip((0.20, 0.40, 0.60, 0.80), ad_sv_quantiles, strict=True):
        tau_sv, _, _ = make_causal_value_policy(thr)(ad_sv_clean)
        preds_sv = ad_probs.argmax(axis=2)[np.arange(len(inv2_targets)), tau_sv - 1]
        ad_sv_clean_sweep.append(
            {
                "clean_t1_quantile": q,
                "value_threshold": round(thr, 5),
                "mean_steps": round(float(np.mean(tau_sv)), 4),
                "early_exit_rate_pct": round(100.0 * float(np.mean(tau_sv < 5)), 2),
                "top1_acc_pct": round(100.0 * float(np.mean(preds_sv == inv2_targets)), 3),
            }
        )

    # OOD / Target-Absent stress suites
    ood_224 = build_ood_stress_tensors(inv2_items, stsd_info["splits"]["Set2"], gfnet.transform, 224)
    ood_288 = build_ood_stress_tensors(inv2_items, stsd_info["splits"]["Set2"], adaptivenn.transform, 288)
    ood_eval_thresh = [(f"tau={t:.2f}", np.array([t, t, t, t, -1.0])) for t in (0.70, 0.80, 0.90, 0.95)]

    gf_u3_ood: dict[str, Any] = {}
    ad_u3_ood: dict[str, Any] = {}
    for suite_name in ("blank_gray", "gaussian_noise", "scrambled_4x4", "stsd_set2_road"):
        gf_out_s = run_active_dataset(gfnet, ood_224[suite_name], device, batch_size=64)
        gf_p_s = softmax_np(gf_out_s["logits"])
        gf_u3_ood[suite_name] = {
            "num_images": int(gf_p_s.shape[0]),
            "mean_max_conf_t1": round(float(gf_p_s[:, 0, :].max(axis=1).mean()), 4),
            "mean_max_conf_t5": round(float(gf_p_s[:, -1, :].max(axis=1).mean()), 4),
            "const_threshold_stopping": evaluate_stopping_curve(gf_p_s, None, ood_eval_thresh),
            "official_idx_15_stopping": evaluate_stopping_curve(
                gf_p_s, None, [("official_idx_15", np.array(gfnet.official_dynamic_thresholds[15]))]
            )[0],
        }

        ad_out_s = run_active_dataset(adaptivenn, ood_288[suite_name], device, batch_size=64)
        ad_p_s = softmax_np(ad_out_s["logits"])
        sv_s = ad_out_s["state_values"]
        tau_sv_ood, _, _ = make_causal_value_policy(ad_sv_quantiles[1])(sv_s)  # clean 40th percentile
        ad_u3_ood[suite_name] = {
            "num_images": int(ad_p_s.shape[0]),
            "mean_max_conf_t1": round(float(ad_p_s[:, 0, :].max(axis=1).mean()), 4),
            "mean_max_conf_t5": round(float(ad_p_s[:, -1, :].max(axis=1).mean()), 4),
            "const_threshold_stopping": evaluate_stopping_curve(ad_p_s, None, ood_eval_thresh),
            "value_net_q40_stopping": {
                "value_threshold": round(ad_sv_quantiles[1], 5),
                "mean_steps": round(float(np.mean(tau_sv_ood)), 4),
                "early_exit_rate_pct": round(100.0 * float(np.mean(tau_sv_ood < 5)), 2),
                "mean_sv_t1": round(float(sv_s[:, 0].mean()), 5),
            },
        }

    # Vertical Spatial Shift (Delta_y in {-0.20, +0.20}) on 500 ImageNet-V2 images
    gf_u3_shift: dict[str, Any] = {}
    ad_u3_shift: dict[str, Any] = {}
    t500 = inv2_targets[idx_500]
    gf_act_clean_500 = gf_clean["actions"][idx_500]  # [500, 4, 2]
    ad_act_clean_500 = ad_clean["actions"][idx_500]  # [500, 4, 2]

    for dy in (-0.20, 0.20):
        key = f"dy_{dy:+.2f}"
        gf_sh = run_active_dataset(gfnet, apply_vertical_shift(x_gf_500, dy), device, batch_size=64)
        gf_sh_p = softmax_np(gf_sh["logits"])
        gf_u3_shift[key] = {
            "num_images": 500,
            "fixed_T_acc_pct": compute_monotonicity_stats(gf_sh["logits"], t500)["fixed_T_acc_pct"],
            "stopping_tau80_90": evaluate_stopping_curve(
                gf_sh_p,
                t500,
                [("tau=0.80", np.array([0.8, 0.8, 0.8, 0.8, -1.0])), ("tau=0.90", np.array([0.9, 0.9, 0.9, 0.9, -1.0]))],
            ),
            "mean_action_y_shift": round(float(np.mean(gf_sh["actions"][:, :, 0] - gf_act_clean_500[:, :, 0])), 4),
        }

        ad_sh = run_active_dataset(adaptivenn, apply_vertical_shift(x_ad_500, dy), device, batch_size=64)
        ad_sh_p = softmax_np(ad_sh["logits"])
        ad_u3_shift[key] = {
            "num_images": 500,
            "fixed_T_acc_pct": compute_monotonicity_stats(ad_sh["logits"], t500)["fixed_T_acc_pct"],
            "stopping_tau80_90": evaluate_stopping_curve(
                ad_sh_p,
                t500,
                [("tau=0.80", np.array([0.8, 0.8, 0.8, 0.8, -1.0])), ("tau=0.90", np.array([0.9, 0.9, 0.9, 0.9, -1.0]))],
            ),
            "mean_action_y_shift": round(float(np.mean(ad_sh["actions"][:, :, 0] - ad_act_clean_500[:, :, 0])), 4),
        }

    # -----------------------------------------------------------------------
    # U4: Repeat-Crop Stress Test (k=1..16 identical crops, 200 images)
    # -----------------------------------------------------------------------
    print("[STEP 8] U4: Repeat-Crop Stress Test (k=1..16 identical crops on 200 images)...")
    t200 = inv2_targets[idx_200]
    gf_rep_chunks: list[dict[str, np.ndarray]] = []
    ad_rep_chunks: list[dict[str, np.ndarray]] = []
    for s in range(0, 200, 50):
        sub_idx = idx_200[s : s + 50]
        gf_rep_chunks.append(gfnet.repeat_crop_stress(x_224_bil[sub_idx].to(device), k_max=16))
        ad_rep_chunks.append(adaptivenn.repeat_crop_stress(x_288_bic[sub_idx].to(device), k_max=16))

    gf_rep_summary = summarize_repeat_crop(
        np.concatenate([c["fc_norms"] for c in gf_rep_chunks], axis=0),
        np.concatenate([c["fc_hidden"] for c in gf_rep_chunks], axis=0),
        np.concatenate([c["logits"] for c in gf_rep_chunks], axis=0),
        t200,
        extra_norms=np.concatenate([c["pol_norms"] for c in gf_rep_chunks], axis=0),
    )
    ad_rep_summary = summarize_repeat_crop(
        np.concatenate([c["state_norms"] for c in ad_rep_chunks], axis=0),
        np.concatenate([c["states_flat"] for c in ad_rep_chunks], axis=0),
        np.concatenate([c["logits"] for c in ad_rep_chunks], axis=0),
        t200,
    )
    print(
        f"  GFNet GRU k=16 norm ratio vs k=0: {gf_rep_summary[-1]['state_l2_ratio_vs_k0']}x, "
        f"logit drift: {gf_rep_summary[-1]['logit_l2_drift_vs_k1']}, flip: {gf_rep_summary[-1]['pred_flip_vs_k1_pct']}%"
    )
    print(
        f"  AdaptiveNN Additive k=16 norm ratio vs k=0: {ad_rep_summary[-1]['state_l2_ratio_vs_k0']}x, "
        f"logit drift: {ad_rep_summary[-1]['logit_l2_drift_vs_k1']}, flip: {ad_rep_summary[-1]['pred_flip_vs_k1_pct']}%"
    )

    # -----------------------------------------------------------------------
    # U5: Counterfactual Faithfulness (500 images)
    # -----------------------------------------------------------------------
    print("[STEP 9] U5: Counterfactual Faithfulness (Fixated-Crop Mask vs Equal-Area Random Mask, 500 imgs)...")
    gf_fix_m, gf_rnd_m, gf_m_stats = build_counterfactual_masked_tensors(x_gf_500, gf_act_clean_500, patch_size=96)
    gf_fix_out = run_active_dataset(gfnet, gf_fix_m, device, batch_size=64)
    gf_rnd_out = run_active_dataset(gfnet, gf_rnd_m, device, batch_size=64)
    gf_fix_acc_t5 = compute_monotonicity_stats(gf_fix_out["logits"], t500)["fixed_T_acc_pct"]["T5"]
    gf_rnd_acc_t5 = compute_monotonicity_stats(gf_rnd_out["logits"], t500)["fixed_T_acc_pct"]["T5"]
    gf_ref_clean = run_passive_accuracy(passive_resnet50, x_gf_500, t500, device)
    gf_ref_fix = run_passive_accuracy(passive_resnet50, gf_fix_m, t500, device)
    gf_ref_rnd = run_passive_accuracy(passive_resnet50, gf_rnd_m, t500, device)

    gf_u5 = {
        "num_images": 500,
        "mask_area_stats": gf_m_stats,
        "self_model_T5": {
            "clean_acc_pct": gf_true_500_acc["T5"],
            "fixated_masked_acc_pct": gf_fix_acc_t5,
            "random_masked_acc_pct": gf_rnd_acc_t5,
            "drop_fixated_pp": round(gf_true_500_acc["T5"] - gf_fix_acc_t5, 3),
            "drop_random_pp": round(gf_true_500_acc["T5"] - gf_rnd_acc_t5, 3),
            "faithfulness_delta_pp": round((gf_true_500_acc["T5"] - gf_fix_acc_t5) - (gf_true_500_acc["T5"] - gf_rnd_acc_t5), 3),
        },
        "passive_resnet50_ref": {
            "clean_acc_pct": gf_ref_clean,
            "fixated_masked_acc_pct": gf_ref_fix,
            "random_masked_acc_pct": gf_ref_rnd,
            "drop_fixated_pp": round(gf_ref_clean - gf_ref_fix, 3),
            "drop_random_pp": round(gf_ref_clean - gf_ref_rnd, 3),
            "faithfulness_delta_pp": round((gf_ref_clean - gf_ref_fix) - (gf_ref_clean - gf_ref_rnd), 3),
        },
    }

    ad_fix_m, ad_rnd_m, ad_m_stats = build_counterfactual_masked_tensors(x_ad_500, ad_act_clean_500, patch_size=112)
    ad_fix_out = run_active_dataset(adaptivenn, ad_fix_m, device, batch_size=64)
    ad_rnd_out = run_active_dataset(adaptivenn, ad_rnd_m, device, batch_size=64)
    ad_fix_acc_t5 = compute_monotonicity_stats(ad_fix_out["logits"], t500)["fixed_T_acc_pct"]["T5"]
    ad_rnd_acc_t5 = compute_monotonicity_stats(ad_rnd_out["logits"], t500)["fixed_T_acc_pct"]["T5"]
    # Evaluate passive DeiT-S (224^2) on downsampled 288->224 masked images
    ad_ref_clean = run_passive_accuracy(
        passive_deits, F.interpolate(x_ad_500, size=(224, 224), mode="bicubic", align_corners=False), t500, device, use_autocast=True
    )
    ad_ref_fix = run_passive_accuracy(
        passive_deits, F.interpolate(ad_fix_m, size=(224, 224), mode="bicubic", align_corners=False), t500, device, use_autocast=True
    )
    ad_ref_rnd = run_passive_accuracy(
        passive_deits, F.interpolate(ad_rnd_m, size=(224, 224), mode="bicubic", align_corners=False), t500, device, use_autocast=True
    )

    ad_u5 = {
        "num_images": 500,
        "mask_area_stats": ad_m_stats,
        "self_model_T5": {
            "clean_acc_pct": ad_true_500_acc["T5"],
            "fixated_masked_acc_pct": ad_fix_acc_t5,
            "random_masked_acc_pct": ad_rnd_acc_t5,
            "drop_fixated_pp": round(ad_true_500_acc["T5"] - ad_fix_acc_t5, 3),
            "drop_random_pp": round(ad_true_500_acc["T5"] - ad_rnd_acc_t5, 3),
            "faithfulness_delta_pp": round((ad_true_500_acc["T5"] - ad_fix_acc_t5) - (ad_true_500_acc["T5"] - ad_rnd_acc_t5), 3),
        },
        "passive_deits_ref": {
            "clean_acc_pct": ad_ref_clean,
            "fixated_masked_acc_pct": ad_ref_fix,
            "random_masked_acc_pct": ad_ref_rnd,
            "drop_fixated_pp": round(ad_ref_clean - ad_ref_fix, 3),
            "drop_random_pp": round(ad_ref_clean - ad_ref_rnd, 3),
            "faithfulness_delta_pp": round((ad_ref_clean - ad_ref_fix) - (ad_ref_clean - ad_ref_rnd), 3),
        },
    }

    # -----------------------------------------------------------------------
    # Assemble Report & Run All 4 Scientific-Invariant Verification Gates
    # -----------------------------------------------------------------------
    gfnet_report: dict[str, Any] = {
        "model_id": "GFNet-ResNet50-96x96-T5",
        "repo": "blackfeather-wang/GFNet-Pytorch",
        "supervision_provenance": sorted(t.value for t in gfnet_prov.effective_tags()),
        "checkpoint": str(args.gfnet_ckpt.name),
        "input_size": gfnet.image_size,
        "patch_size": gfnet.patch_size,
        "T_max": gfnet.t_max,
        "official_imagenet1k_anytime_acc_pct": gfnet.official_anytime_in1k,
        "official_flops_per_step": gfnet.official_flops,
        "fixed_T": gf_mono["fixed_T_acc_pct"],
        "chance_floor": EXACT_CHANCE_FLOOR_PCT,
        "hardware_profile_b1_e2e": hw_gfnet_t5_b1,
        "U1_hardware": {
            "T5_B1_e2e": hw_gfnet_t5_b1,
            "T5_B32_e2e": hw_gfnet_t5_b32,
            "T1_glance_B1_e2e": hw_gfnet_t1_b1,
            "dynamic_tau80_B1_e2e": hw_gfnet_dyn80_b1,
            "speedup_vs_passive_resnet50_B1": {
                "T5_ratio_ms": round(hw_gfnet_t5_b1["ms_per_image"] / hw_passive_r50_b1["ms_per_image"], 3),
                "T5_ratio_j": round(hw_gfnet_t5_b1["joules_per_image"] / hw_passive_r50_b1["joules_per_image"], 3),
                "dyn80_ratio_ms": round(hw_gfnet_dyn80_b1["ms_per_image"] / hw_passive_r50_b1["ms_per_image"], 3),
                "dyn80_ratio_j": round(hw_gfnet_dyn80_b1["joules_per_image"] / hw_passive_r50_b1["joules_per_image"], 3),
            },
            "speedup_vs_passive_resnet50_B32": {
                "T5_ratio_ms": round(hw_gfnet_t5_b32["ms_per_image"] / hw_passive_r50_b32["ms_per_image"], 3),
                "T5_ratio_j": round(hw_gfnet_t5_b32["joules_per_image"] / hw_passive_r50_b32["joules_per_image"], 3),
            },
        },
        "U2_baselines_and_upsample_control": {
            "fixed_T_imagenetv2_1000_pct": gf_mono["fixed_T_acc_pct"],
            "passive_resnet50_224_acc_pct": passive_r50_acc,
            "exact_chance_floor_pct": EXACT_CHANCE_FLOOR_PCT,
            "upsampled_lowres_vs_true_highres": gf_u2_decomp,
        },
        "U3_stopping_ood_and_shift": {
            "clean_const_threshold_sweep": gf_u3_clean,
            "clean_official_threshold_sweep": gf_u3_official_clean,
            "ood_target_absent_suites": gf_u3_ood,
            "vertical_spatial_shift_500": gf_u3_shift,
            "assert_strict_causality_passed": True,
        },
        "U4_monotonicity_and_repeat_crop": {
            "multi_glimpse_monotonicity": gf_mono,
            "state_update_mechanism": "GRU (bounded recurrent gating in Full_layer & ActorCritic)",
            "repeat_crop_k1_to_16_200imgs": gf_rep_summary,
        },
        "U5_counterfactual_faithfulness": gf_u5,
    }

    adaptivenn_report: dict[str, Any] = {
        "model_id": "AdaptiveNN-DeiT-S-112x112-T5",
        "repo": "LeapLabTHU/AdaptiveNN",
        "supervision_provenance": sorted(t.value for t in adaptivenn_prov.effective_tags()),
        "checkpoint": str(args.adaptivenn_ckpt.name),
        "stsd_public_checkpoint_available": False,
        "stsd_checkpoint_note": (
            "Official LeapLabTHU/AdaptiveNN repository publishes only the ImageNet-1k dynamic_deitS "
            "checkpoint (no public STSD weights). Audited using official ImageNet-1k weights on "
            "ImageNet-V2 + sequence-disjoint STSD Set2 target-absent/OOD stopping stress tests."
        ),
        "inference_note": (
            "Training-only regularization branch infer_focus_net_only (160x160 auxiliary forward) "
            "is omitted during inference for strict hardware fairness."
        ),
        "input_size": adaptivenn.image_size,
        "glance_input_size": adaptivenn.glance_input_size,
        "focus_patch_size": adaptivenn.focus_patch_size,
        "T_max": adaptivenn.t_max,
        "fixed_T": ad_mono["fixed_T_acc_pct"],
        "chance_floor": EXACT_CHANCE_FLOOR_PCT,
        "hardware_profile_b1_e2e": hw_adnn_t5_b1,
        "U1_hardware": {
            "T5_B1_e2e": hw_adnn_t5_b1,
            "T5_B32_e2e": hw_adnn_t5_b32,
            "T1_glance_B1_e2e": hw_adnn_t1_b1,
            "dynamic_tau80_B1_e2e": hw_adnn_dyn80_b1,
            "speedup_vs_passive_deits_B1": {
                "T5_ratio_ms": round(hw_adnn_t5_b1["ms_per_image"] / hw_passive_deit_b1["ms_per_image"], 3),
                "T5_ratio_j": round(hw_adnn_t5_b1["joules_per_image"] / hw_passive_deit_b1["joules_per_image"], 3),
                "dyn80_ratio_ms": round(hw_adnn_dyn80_b1["ms_per_image"] / hw_passive_deit_b1["ms_per_image"], 3),
                "dyn80_ratio_j": round(hw_adnn_dyn80_b1["joules_per_image"] / hw_passive_deit_b1["joules_per_image"], 3),
            },
            "speedup_vs_passive_deits_B32": {
                "T5_ratio_ms": round(hw_adnn_t5_b32["ms_per_image"] / hw_passive_deit_b32["ms_per_image"], 3),
                "T5_ratio_j": round(hw_adnn_t5_b32["joules_per_image"] / hw_passive_deit_b32["joules_per_image"], 3),
            },
        },
        "U2_baselines_and_upsample_control": {
            "fixed_T_imagenetv2_1000_pct": ad_mono["fixed_T_acc_pct"],
            "passive_deits_224_acc_pct": passive_deits_acc,
            "exact_chance_floor_pct": EXACT_CHANCE_FLOOR_PCT,
            "upsampled_lowres_vs_true_highres": ad_u2_decomp,
        },
        "U3_stopping_ood_and_shift": {
            "clean_const_threshold_sweep": ad_u3_clean,
            "clean_value_net_sweep": ad_sv_clean_sweep,
            "ood_target_absent_suites": ad_u3_ood,
            "vertical_spatial_shift_500": ad_u3_shift,
            "assert_strict_causality_passed": True,
        },
        "U4_monotonicity_and_repeat_crop": {
            "multi_glimpse_monotonicity": ad_mono,
            "state_update_mechanism": (
                "Unbounded additive spatial feature accumulation "
                "(updated_features = relative_position_weight @ local_features + updated_features, Eq. 20-23)"
            ),
            "repeat_crop_k1_to_16_200imgs": ad_rep_summary,
        },
        "U5_counterfactual_faithfulness": ad_u5,
    }

    report: dict[str, Any] = {
        "audit_id": "phase1_tranche1a_gfnet_adaptivenn",
        "charter_version": "v4.0",
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
            "runtime_sec": round(time.perf_counter() - t_start, 2),
        },
        "datasets": {
            "imagenetv2_stratified": {
                "variant": "matched-frequency",
                "num_classes": NUM_CLASSES,
                "num_images": len(inv2_items),
                "per_class": 1,
                "exact_chance_floor_pct": EXACT_CHANCE_FLOOR_PCT,
            },
            "stsd_sequence_disjoint": stsd_info["summary"],
        },
        "passive_baselines": {
            "resnet50_224": {
                "top1_acc_imagenetv2_1000_pct": passive_r50_acc,
                "B1_e2e": hw_passive_r50_b1,
                "B32_e2e": hw_passive_r50_b32,
            },
            "deits_224": {
                "top1_acc_imagenetv2_1000_pct": passive_deits_acc,
                "B1_e2e": hw_passive_deit_b1,
                "B32_e2e": hw_passive_deit_b32,
            },
        },
        "fixed_T": {
            "gfnet_resnet50_96": gf_mono["fixed_T_acc_pct"],
            "adaptivenn_deits_112": ad_mono["fixed_T_acc_pct"],
        },
        "chance_floor": EXACT_CHANCE_FLOOR_PCT,
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": hw_gfnet_t5_b1["ms_per_image"],
            "joules_per_image": hw_gfnet_t5_b1["joules_per_image"],
            "adaptivenn_ms_per_image": hw_adnn_t5_b1["ms_per_image"],
            "adaptivenn_joules_per_image": hw_adnn_t5_b1["joules_per_image"],
        },
        "models": {
            "gfnet": gfnet_report,
            "adaptivenn": adaptivenn_report,
        },
        "verification_gates": {
            "gate1_assert_strict_causality": True,
            "gate2_assert_session_disjoint_splits": True,
            "gate2_assert_cal_set_untouched": True,
            "gate2_assert_zero_bbox_claim": True,
            "gate2_assert_no_forbidden_metadata": True,
            "gate3_assert_no_null_or_nonfinite": True,
            "gate4_assert_complete_benchmark_report": True,
        },
    }

    # Execute Charter v4.0 Gates 3 & 4 before writing JSON
    assert_no_null_or_nonfinite(report)
    assert_complete_benchmark_report(report)
    assert_complete_benchmark_report(gfnet_report)
    assert_complete_benchmark_report(adaptivenn_report)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pynvml.nvmlShutdown()
    print(f"[DONE] Saved verified Phase 1 Tranche 1A report to {args.output_json} in {report['hardware']['runtime_sec']}s")


if __name__ == "__main__":
    main()
