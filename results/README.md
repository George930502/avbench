# Phase 1 Verified Benchmark Results (`results/`)

This directory holds all **14 sanitized, independently verified JSON artifacts** produced during Phase 1 of the `avbench` cross-4-paradigm active-vision forensic benchmark. Every numerical metric cited in the repository `README.md` and the four Traditional Chinese forensic reports (`reports/00..03_*.md`) traces verbatim to these files.

---

## Quick Leaderboard Inspection

Print the verbatim Phase 1 cross-paradigm leaderboard directly from these JSON files using the `avbench` CLI:

```bash
avbench leaderboard
# or via Makefile:
make leaderboard
```

---

## Hygiene & Integrity Guarantees

All 14 JSON files in `results/` are enforced by `scripts/check_repo_hygiene.py` and `pytest`:

- **Size Hygiene**: Every tracked JSON file is **`<= 1 MB`** (largest artifact is `manifests/vlm_benchmark_manifest.json` at `619 KB`; no raw image blobs, checkpoints, or `.pt` tensors are tracked).
- **Zero `None` / `NaN` / `Inf`**: All metric payloads pass `assert_no_null_or_nonfinite` from [`src/avbench/core/invariants.py`](../src/avbench/core/invariants.py).
- **Zero Personal Paths**: All dataset references use portable relative or `$AVBENCH_DATA_ROOT` paths (zero host-specific home-directory paths).
- **Zero Inference Leakage**: The canonical VLM manifest (`manifests/vlm_benchmark_manifest.json`) physically separates inference inputs (`{id, image_path, question, options, category}`) from `gt_audit_only` (`target_objects`, `bboxes`, `answer`), enforced by `assert_no_forbidden_metadata`.

---

## Canonical VLM Benchmark Manifest (`manifests/`)

| File | Size | Description |
| :--- | :---: | :--- |
| [`manifests/vlm_benchmark_manifest.json`](./manifests/vlm_benchmark_manifest.json) | `619 KB` | Deterministic, zero-leakage **1,091-image** VLM evaluation manifest (`seed=20261205`, `sha256=e5735e1cf4e419d4`) shared verbatim across all Paradigm 2, 3, and 4 VLM audits: `vstar_bench` (`191`), `hrbench_4k` (`400`), `pope` (`300`), and `vstar_absent_stress` (`200`). |

---

## Verified Result JSON Index (13 Audit Artifacts)

### Paradigm 1: Dedicated Active Vision & Passive Crossover (`dedicated/`)

Detailed analysis in [`reports/01_dedicated_active_vision_audit.md`](../reports/01_dedicated_active_vision_audit.md).

| File | Size | Models & Benchmarks Covered |
| :--- | :---: | :--- |
| [`dedicated/dinov2_passive_crossover.json`](./dedicated/dinov2_passive_crossover.json) | `23 KB` | Passive `DINOv2-B/14` scaling (`112 px` → `4088 px`, `B=1` & `B=32`, 50 Hz NVML), ADE20K linear probe parity (`47.76%`), and `112→518` re-tokenization control (`86.24%` re-tok). |
| [`dedicated/avit.json`](./dedicated/avit.json) | `27 KB` | `aViT` (`Small-ML/aViT`, `512 px`) ADE20K `U1`–`U5` audit, including per-cell RMSNorm repeat-crop angular drift (`21.35°` / `14.71°`) and counterfactual masking. |
| [`dedicated/gfnet_adaptivenn.json`](./dedicated/gfnet_adaptivenn.json) | `68 KB` | `GFNet` (`ResNet50-96`) & `AdaptiveNN` (`DeiT-S-112`) vs. passive `ResNet-50`/`DeiT-S` on ImageNet-V2 (`1,000` imgs) & session-disjoint STSD (`U1`–`U5`). |
| [`dedicated/canvit_ade20k_baseline.json`](./dedicated/canvit_ade20k_baseline.json) | `29 KB` | `CanViT-B` (`s512_c32` / `s512_c64`) ADE20K baseline (`C2F` / `EG-C2F` `T1`–`T21`) and Blackwell NVML energy profiling. |
| [`dedicated/canvit_repeat_crop_anatomy.json`](./dedicated/canvit_repeat_crop_anatomy.json) | `125 KB` | `CanViT-B` `k=1..16` repeat-crop degradation anatomy and VPE ablation. |
| [`dedicated/canvit_write_leakage_anatomy.json`](./dedicated/canvit_write_leakage_anatomy.json) | `305 KB` | `CanViT-B` internal `Write-0/1/2` Out-ROI leakage (`83.2%–95.3%`), internal damping, and strict `0.0%` revisit Where ceiling. |
| [`dedicated/stsd_sequence_audit.json`](./dedicated/stsd_sequence_audit.json) | `6.5 KB` | Pure-CPU preflight & STSD session-disjoint split verification (`Set1_train 243`, `Set1_cal 61`, `Set2 178` sequences; `0` overlap). |

### Paradigm 2 & 3: Passive VLM Controls & Training-Free Active Search (`vlm_training_free/`)

Detailed analysis in [`reports/02_vlm_training_free_audit.md`](../reports/02_vlm_training_free_audit.md). All files include both `Qwen2.5-VL-7B` (Wave 1) and `LLaVA-OneVision-7B` (Wave 2) under zero per-backbone hyperparameter retuning (`U6`).

| File | Size | Models & Benchmarks Covered |
| :--- | :---: | :--- |
| [`vlm_training_free/passive_controls.json`](./vlm_training_free/passive_controls.json) | `61 KB` | Native high-res passive, `448 px` low-res, blind text-only, and matched-token oracle re-tokenization controls across all `1,091` images (`Qwen2.5-VL-7B` & `LLaVA-OV-7B`). |
| [`vlm_training_free/vicrop_zoomeye.json`](./vlm_training_free/vicrop_zoomeye.json) | `65 KB` | `ViCrop` (`rel_att`, ICLR'25) and `ZoomEye` (EMNLP'25) full `U1`–`U6` audit across both backbones, plus `ZoomEye` uncapped AnyRes probe. |
| [`vlm_training_free/dyfo.json`](./vlm_training_free/dyfo.json) | `34 KB` | `DyFo` (CVPR'25, MCTS + `grounding-dino-base`) full `U1`–`U6` audit across both backbones, plus uncapped 4K and AnyRes probes. |

### Paradigm 4: RL, Distilled & Trained Active VLMs (`vlm_trained/`)

Detailed analysis in [`reports/03_vlm_rl_and_trained_audit.md`](../reports/03_vlm_rl_and_trained_audit.md). All files cover the identical `1,091`-image manifest.

| File | Size | Models & Benchmarks Covered |
| :--- | :---: | :--- |
| [`vlm_trained/deepeyes_7b.json`](./vlm_trained/deepeyes_7b.json) | `22 KB` | `DeepEyes-7B` (ICLR'26 RL multi-turn zoom on `Qwen2.5-VL-7B`) full `U1`–`U6` audit (`100%` forced zoom rate, `IoU≥0.1 76.44%`, counterfactual `+55.0 pp`). |
| [`vlm_trained/zwz_7b.json`](./vlm_trained/zwz_7b.json) | `54 KB` | `ZwZ-7B` (single-pass region-to-full RL distillation on `Qwen2.5-VL-7B`; both `no-CoT` and official `CoT`) full `U1`–`U6` audit + exact McNemar test (`p=0.6358`). |
| [`vlm_trained/vstar_seal.json`](./vlm_trained/vstar_seal.json) | `18 KB` | `V*/SEAL` (CVPR'24 2×7B `VQA_LLM` + `VSM` + OWL-ViT + SAM, `{GT_BBOX, IMAGE_LABEL}`) full `U1`–`U6` audit (`IoU≥0.5 57.07%`, `POPE` `15.5×` absent search waste). |
