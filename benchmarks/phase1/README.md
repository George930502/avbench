# Phase 1 Forensic Benchmark Runners (`benchmarks/phase1/`)

This directory contains all **14 reproducible Phase 1 forensic audit runners** spanning **4 active-vision paradigms** (dedicated active-vision backbones, passive high-resolution VLM controls, training-free VLM active search, and RL/distilled/trained active VLMs) across the **6 diagnostic axes (`U1`–`U6`)**.

Every runner integrates the automated scientific invariant gates in [`src/avbench/core/invariants.py`](../../src/avbench/core/invariants.py) (zero GT metadata leakage, honest `SupervisionTag` provenance, strict policy causality, true `B=1` E2E timing with CPU I/O & cropping, 50 Hz NVML energy integration, and zero `None`/`NaN`/`Inf` outputs).

---

## Environment & Data Root Setup

All scripts read external datasets, checkpoints, and third-party model repos from `AVBENCH_DATA_ROOT` (defaulting to `./data` if unset):

```bash
export AVBENCH_DATA_ROOT=/path/to/avbench_data
export HF_HOME="${AVBENCH_DATA_ROOT}/hf_cache"
```

### Hardware & Software Notes

- **Reference Hardware**: Single NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, `sm_120`), PyTorch `2.11.0+cu128`, 50 Hz NVML trapezoidal energy integration.
- **Main Environment (`.venv`)**: Python 3.10+, `transformers 5.26.0`, used for all Dedicated Active Vision runners, `Qwen/Qwen2.5-VL-7B-Instruct`, `llava-hf/llava-onevision-qwen2-7b-ov-hf`, `ChenShawn/DeepEyes-7B`, and `inclusionAI/ZwZ-7B`.
- **Isolated `V*/SEAL` Environment (`.venv_seal`)**: `V*/SEAL` (`craigwu/seal_vqa_7b` + `seal_vsm_7b` + OWL-ViT + SAM + spaCy) requires legacy `transformers==4.34.1` and ~28.0 GB VRAM (`~14.5B` combined parameters). Run [`vlm_trained/vstar_seal_audit.py`](./vlm_trained/vstar_seal_audit.py) inside `.venv_seal` so the main `.venv` stays clean.
- **Zero Per-Backbone Retuning (`U6`)**: Training-free VLM runners hold all search hyperparameters strictly frozen when transferring from `Qwen2.5-VL-7B` to `LLaVA-OneVision-7B`.

---

## Runner Index (14 Scripts)

### 0. Data Preparation & Preflight Utilities

| Script | Purpose | Example CLI Invocation |
| :--- | :--- | :--- |
| [`prepare_vlm_benchmarks.py`](./prepare_vlm_benchmarks.py) | Materializes the canonical 1,091-image zero-leakage VLM manifest (`vstar_bench 191`, `hrbench_4k 400`, `pope 300`, `vstar_absent_stress 200`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/prepare_vlm_benchmarks.py --exp-root "$AVBENCH_DATA_ROOT" --seed 20261205` |
| [`preflight_readiness.py`](./preflight_readiness.py) | Pure-CPU preflight check verifying STSD session-disjoint splits (`Set1_train`/`Set1_cal`/`Set2`), repo availability, and environment readiness. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/preflight_readiness.py` |

### 1. Dedicated Active Vision & Passive Crossover (`dedicated/`)

Evaluates dedicated active-vision models and passive single-pass resolution scaling (`112 px` → `4088 px`) on ADE20K, ImageNet-V2, and session-disjoint STSD. See [Report 01](../../reports/01_dedicated_active_vision_audit.md).

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`dedicated/dinov2_passive_crossover.py`](./dedicated/dinov2_passive_crossover.py) | Passive `DINOv2-B/14` resolution scaling (`112`–`4088 px`), ADE20K linear probe parity, and `112→518` re-tokenization control (`U1`–`U2`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/dinov2_passive_crossover.py --output-json results/dedicated/dinov2_passive_crossover.json` |
| [`dedicated/avit_audit.py`](./dedicated/avit_audit.py) | `aViT` (`Small-ML/aViT`, `dinov2_vitb14_reg_512`) ADE20K `U1`–`U5` audit including RMSNorm repeat-crop angular drift. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/avit_audit.py` |
| [`dedicated/gfnet_adaptivenn_audit.py`](./dedicated/gfnet_adaptivenn_audit.py) | `GFNet` (`ResNet50-96`) & `AdaptiveNN` (`DeiT-S-112`) vs. passive `ResNet-50`/`DeiT-S` on ImageNet-V2 & STSD (`U1`–`U5`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/gfnet_adaptivenn_audit.py` |
| [`dedicated/canvit_ade20k_baseline.py`](./dedicated/canvit_ade20k_baseline.py) | `CanViT-B` (`s512_c32` / `s512_c64`) ADE20K baseline, NVML energy profiling, and `C2F`/`EG-C2F` trajectories. | `python benchmarks/phase1/dedicated/canvit_ade20k_baseline.py --ade20k-root "$AVBENCH_DATA_ROOT/data/ade20k/ADEChallengeData2016" --output results/dedicated/canvit_ade20k_baseline.json` |
| [`dedicated/canvit_repeat_crop_anatomy.py`](./dedicated/canvit_repeat_crop_anatomy.py) | `CanViT-B` `k=1..16` repeat-crop degradation anatomy (`EG-C2F` over-glimpsing & VPE ablation). | `python benchmarks/phase1/dedicated/canvit_repeat_crop_anatomy.py --ade20k-root "$AVBENCH_DATA_ROOT/data/ade20k/ADEChallengeData2016" --output results/dedicated/canvit_repeat_crop_anatomy.json` |
| [`dedicated/canvit_write_leakage_anatomy.py`](./dedicated/canvit_write_leakage_anatomy.py) | `CanViT-B` internal `Write-0/1/2` norm leakage (`83%–95%` Out-ROI) & strict zero-revisit Where ceiling. | `python benchmarks/phase1/dedicated/canvit_write_leakage_anatomy.py --ade20k-root "$AVBENCH_DATA_ROOT/data/ade20k/ADEChallengeData2016" --d3a-json "$AVBENCH_DATA_ROOT/results/d3a_subset.json" --output results/dedicated/canvit_write_leakage_anatomy.json` |

### 2. Passive VLM Controls & Training-Free Active VLM Search (`vlm_training_free/`)

Evaluates passive controls and training-free VLM search across both `Qwen/Qwen2.5-VL-7B-Instruct` and `llava-hf/llava-onevision-qwen2-7b-ov-hf` on the 1,091-image manifest. See [Report 02](../../reports/02_vlm_training_free_audit.md).

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`vlm_training_free/passive_controls_audit.py`](./vlm_training_free/passive_controls_audit.py) | Native high-res passive, `448px` low-res, blind text-only, and matched-token oracle re-tokenization controls (`U1`–`U4`, `U6`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/passive_controls_audit.py --backbone Qwen/Qwen2.5-VL-7B-Instruct --manifest results/manifests/vlm_benchmark_manifest.json --output-json results/vlm_training_free/passive_controls.json` |
| [`vlm_training_free/vicrop_zoomeye_audit.py`](./vlm_training_free/vicrop_zoomeye_audit.py) | `ViCrop` (`rel_att`, ICLR'25) and `ZoomEye` (EMNLP'25) full `U1`–`U6` audit (pass `--append-json` for Wave 2 `LLaVA-OV-7B`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/vicrop_zoomeye_audit.py --backbone Qwen/Qwen2.5-VL-7B-Instruct --manifest results/manifests/vlm_benchmark_manifest.json --output-json results/vlm_training_free/vicrop_zoomeye.json` |
| [`vlm_training_free/dyfo_audit.py`](./vlm_training_free/dyfo_audit.py) | `DyFo` (CVPR'25, MCTS + frozen `grounding-dino-base`) full `U1`–`U6` audit + uncapped 4K/AnyRes probes. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/dyfo_audit.py --backbone Qwen/Qwen2.5-VL-7B-Instruct --manifest results/manifests/vlm_benchmark_manifest.json --output-json results/vlm_training_free/dyfo.json` |

### 3. RL, Distilled & Trained Active VLMs (`vlm_trained/`)

Evaluates trained active-vision VLMs on the identical 1,091-image zero-leakage manifest. See [Report 03](../../reports/03_vlm_rl_and_trained_audit.md).

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`vlm_trained/deepeyes_7b_audit.py`](./vlm_trained/deepeyes_7b_audit.py) | `DeepEyes-7B` (`ChenShawn/DeepEyes-7B`, ICLR'26 RL multi-turn zoom) full `U1`–`U6` audit (`--smoke` for 10-image check). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_trained/deepeyes_7b_audit.py --manifest results/manifests/vlm_benchmark_manifest.json --output results/vlm_trained/deepeyes_7b.json` |
| [`vlm_trained/zwz_7b_audit.py`](./vlm_trained/zwz_7b_audit.py) | `ZwZ-7B` (`inclusionAI/ZwZ-7B`, single-pass region-to-full RL distillation; both `no-CoT` and official `CoT`) full `U1`–`U6` audit. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_trained/zwz_7b_audit.py --manifest results/manifests/vlm_benchmark_manifest.json --output-json results/vlm_trained/zwz_7b.json` |
| [`vlm_trained/vstar_seal_audit.py`](./vlm_trained/vstar_seal_audit.py) | `V*/SEAL` (`craigwu/seal_vqa_7b` + `seal_vsm_7b`, CVPR'24, `GT_BBOX` + `IMAGE_LABEL`) full `U1`–`U6` audit (**run in `.venv_seal`**). | `AVBENCH_DATA_ROOT=/path/to/data .venv_seal/bin/python benchmarks/phase1/vlm_trained/vstar_seal_audit.py --manifest results/manifests/vlm_benchmark_manifest.json --output results/vlm_trained/vstar_seal.json` |

---

## Related Documentation

- **Verified Phase 1 JSON Artifacts**: [`results/README.md`](../../results/README.md)
- **Cross-Paradigm Forensic Synthesis (Traditional Chinese)**: [`reports/00_cross_paradigm_synthesis.md`](../../reports/00_cross_paradigm_synthesis.md)
- **Research Charter & Invariants**: [`docs/CHARTER.md`](../../docs/CHARTER.md)
