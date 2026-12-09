# Phase 1 Forensic Benchmark Runners (`benchmarks/phase1/`)

This directory contains the reproducible Phase 1 forensic evaluation runners spanning 4 active-vision paradigms (dedicated active-vision backbones, passive high-resolution VLM controls, training-free VLM active search, and RL/distilled/trained active VLMs) across the 6 diagnostic axes (`U1`–`U6`).

Every runner enforces the automated scientific invariant gates in [`src/avbench/core/invariants.py`](../../src/avbench/core/invariants.py).

---

## Environment & Data Root Setup

All scripts read external datasets, checkpoints, and third-party model repositories from `AVBENCH_DATA_ROOT` (defaulting to `./data` if unset):

```bash
export AVBENCH_DATA_ROOT=/path/to/avbench_data
export HF_HOME="${AVBENCH_DATA_ROOT}/hf_cache"
```

- **Main Environment (`.venv`)**: Python 3.10+, `transformers >= 4.49`, used for all Dedicated Active Vision runners, `Qwen/Qwen2.5-VL-7B-Instruct`, `llava-hf/llava-onevision-qwen2-7b-ov-hf`, `ChenShawn/DeepEyes-7B`, and `inclusionAI/ZwZ-7B`.
- **Isolated `V*/SEAL` Environment (`.venv_seal`)**: `V*/SEAL` (`craigwu/seal_vqa_7b` + `seal_vsm_7b` + OWL-ViT + SAM + spaCy) requires `transformers==4.34.1` (~28 GB VRAM). Run [`vlm_trained/eval_vstar_seal.py`](./vlm_trained/eval_vstar_seal.py) inside `.venv_seal`.
- **Zero Per-Backbone Retuning (`U6`)**: Training-free VLM runners hold all search hyperparameters frozen when transferring from `Qwen2.5-VL-7B` to `LLaVA-OneVision-7B`.

---

## Runner Index

### 0. Frozen Phase 1 Manifest Builder

| Script | Purpose | Example CLI Invocation |
| :--- | :--- | :--- |
| [`build_phase1_vlm_manifest.py`](./build_phase1_vlm_manifest.py) | Materializes the frozen 1,091-query (385 unique images) zero-leakage Phase 1 VLM manifest (`results/manifests/vlm_phase1_frozen.json`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/build_phase1_vlm_manifest.py --exp-root "$AVBENCH_DATA_ROOT" --seed 20261205` |

### 1. Dedicated Active Vision & Passive Crossover (`dedicated/`)

See [Report 01](../../reports/01_dedicated_active_vision_audit.md).

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`dedicated/eval_dinov2_passive_crossover.py`](./dedicated/eval_dinov2_passive_crossover.py) | Passive `DINOv2-B/14` resolution scaling (`112`–`4088 px`), ADE20K linear probe parity, and `112->518` re-tokenization control. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/eval_dinov2_passive_crossover.py --output-json results/dedicated/dinov2_passive_crossover.json` |
| [`dedicated/eval_avit_ade20k.py`](./dedicated/eval_avit_ade20k.py) | `aViT` (`Small-ML/aViT`, `dinov2_vitb14_reg_512`) ADE20K `U1`–`U5` audit. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/eval_avit_ade20k.py` |
| [`dedicated/eval_gfnet_adaptivenn.py`](./dedicated/eval_gfnet_adaptivenn.py) | `GFNet` (`ResNet50-96`) & `AdaptiveNN` (`DeiT-S-112`) vs. passive `ResNet-50`/`DeiT-S` on ImageNet-V2 & STSD. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/dedicated/eval_gfnet_adaptivenn.py` |
| [`dedicated/eval_canvit_ade20k_baseline.py`](./dedicated/eval_canvit_ade20k_baseline.py) | `CanViT-B` (`s512_c32` / `s512_c64`) ADE20K baseline, NVML profiling, and `C2F`/`EG-C2F` trajectories. | `python benchmarks/phase1/dedicated/eval_canvit_ade20k_baseline.py --ade20k-root "$AVBENCH_DATA_ROOT/ade20k/ADEChallengeData2016" --output results/dedicated/canvit_ade20k_baseline.json` |
| [`dedicated/eval_canvit_repeat_crop_anatomy.py`](./dedicated/eval_canvit_repeat_crop_anatomy.py) | `CanViT-B` `k=1..16` repeat-crop degradation anatomy. | `python benchmarks/phase1/dedicated/eval_canvit_repeat_crop_anatomy.py --ade20k-root "$AVBENCH_DATA_ROOT/ade20k/ADEChallengeData2016" --output results/dedicated/canvit_repeat_crop_anatomy.json` |
| [`dedicated/eval_canvit_write_leakage_anatomy.py`](./dedicated/eval_canvit_write_leakage_anatomy.py) | `CanViT-B` internal `Write-0/1/2` outside-ROI energy leakage & zero-revisit Where ceiling. | `python benchmarks/phase1/dedicated/eval_canvit_write_leakage_anatomy.py --ade20k-root "$AVBENCH_DATA_ROOT/ade20k/ADEChallengeData2016" --d3a-json "$AVBENCH_DATA_ROOT/results/d3a_subset.json" --output results/dedicated/canvit_write_leakage_anatomy.json` |

### 2. Passive VLM Controls & Training-Free Active VLM Search (`vlm_training_free/`)

See [Report 02](../../reports/02_vlm_training_free_audit.md). Valid `--backbone` keys are `qwen2_5_vl_7b` and `llava_ov_7b`.

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`vlm_training_free/eval_passive_vlm_controls.py`](./vlm_training_free/eval_passive_vlm_controls.py) | Native high-res passive, `448px` low-res, blind text-only, and matched-token oracle re-tokenization controls. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py --backbone qwen2_5_vl_7b --manifest results/manifests/vlm_phase1_frozen.json --output-json results/vlm_training_free/passive_vlm_controls.json` |
| [`vlm_training_free/eval_vicrop_zoomeye.py`](./vlm_training_free/eval_vicrop_zoomeye.py) | `ViCrop` (`rel_att`) and `ZoomEye` full `U1`–`U6` audit (pass `--append-json` for Wave 2 `llava_ov_7b`). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py --backbone qwen2_5_vl_7b --manifest results/manifests/vlm_phase1_frozen.json --output-json results/vlm_training_free/vicrop_zoomeye.json` |
| [`vlm_training_free/eval_dyfo.py`](./vlm_training_free/eval_dyfo.py) | `DyFo` (MCTS + frozen `grounding-dino-base`) full `U1`–`U6` audit + uncapped 4K/AnyRes probes. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_training_free/eval_dyfo.py --backbone qwen2_5_vl_7b --manifest results/manifests/vlm_phase1_frozen.json --output-json results/vlm_training_free/dyfo.json` |

### 3. RL, Distilled & Trained Active VLMs (`vlm_trained/`)

See [Report 03](../../reports/03_vlm_rl_and_trained_audit.md).

| Script | Models & Scope | Example CLI Invocation |
| :--- | :--- | :--- |
| [`vlm_trained/eval_deepeyes_7b.py`](./vlm_trained/eval_deepeyes_7b.py) | `DeepEyes-7B` (RL multi-turn zoom) full `U1`–`U6` audit (`--smoke` for 10-image check). | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_trained/eval_deepeyes_7b.py --manifest results/manifests/vlm_phase1_frozen.json --output results/vlm_trained/deepeyes_7b.json` |
| [`vlm_trained/eval_zwz_7b.py`](./vlm_trained/eval_zwz_7b.py) | `ZwZ-7B` (single-pass region-to-full RL distillation; `no-CoT` & `CoT`) full `U1`–`U6` audit. | `AVBENCH_DATA_ROOT=/path/to/data python benchmarks/phase1/vlm_trained/eval_zwz_7b.py --manifest results/manifests/vlm_phase1_frozen.json --output-json results/vlm_trained/zwz_7b.json` |
| [`vlm_trained/eval_vstar_seal.py`](./vlm_trained/eval_vstar_seal.py) | `V*/SEAL` (`GT_BBOX` + `IMAGE_LABEL`) full `U1`–`U6` audit (**run in `.venv_seal`**). | `AVBENCH_DATA_ROOT=/path/to/data .venv_seal/bin/python benchmarks/phase1/vlm_trained/eval_vstar_seal.py --manifest results/manifests/vlm_phase1_frozen.json --output results/vlm_trained/vstar_seal.json` |
