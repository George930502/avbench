# Verified Benchmark Artifacts (`results/`)

This directory is the **sole numeric Source of Truth (SSOT)** for `avbench`. Every JSON artifact here is sanitized (zero personal paths, zero `NaN`/`Inf`, `<= 1.0 MiB`) and verified by `avbench check` and `scripts/check_repo_hygiene.py`.

---

## Manifests (`results/manifests/`)

| Artifact | Builder Script | Description |
| :--- | :--- | :--- |
| [`vlm_phase1_frozen.json`](manifests/vlm_phase1_frozen.json) | [`build_phase1_vlm_manifest.py`](../benchmarks/phase1/build_phase1_vlm_manifest.py) | Frozen Phase 1 zero-leakage VLM manifest (1,091 queries across 385 unique images: `vstar_bench`, `hrbench_4k`, `pope`, `vstar_absent_stress`). |
| [`vlm_balanced_canonical.json`](manifests/vlm_balanced_canonical.json) | [`build_balanced_vlm_manifest.py`](../benchmarks/phase2/build_balanced_vlm_manifest.py) | Canonical balanced VLM manifest (`V*Bench` 191 with `rp_sub_type`, deduplicated 50/50/50/50 `HR-Bench 4K` 200 balanced within OCR/non-OCR, 300/300 unique-image `POPE`, GDINO-verified `V* Absent Stress` 200). |

---

## Phase 1: Dedicated Active Vision & Passive Crossover (`results/dedicated/`)

| Artifact | Runner Script | Description |
| :--- | :--- | :--- |
| [`dinov2_passive_crossover.json`](dedicated/dinov2_passive_crossover.json) | [`eval_dinov2_passive_crossover.py`](../benchmarks/phase1/dedicated/eval_dinov2_passive_crossover.py) | Passive `DINOv2-B/14` resolution scaling (`112`–`4088 px`), ADE20K linear probe (`47.76%` at `518px`), and `112->518` re-tokenization control. |
| [`avit_ade20k.json`](dedicated/avit_ade20k.json) | [`eval_avit_ade20k.py`](../benchmarks/phase1/dedicated/eval_avit_ade20k.py) | `aViT` (`Small-ML/aViT`) ADE20K `U1`–`U5` audit (`T16 = 42.90%`, RMSNorm repeat-crop angular drift, counterfactual faithfulness). |
| [`gfnet_adaptivenn.json`](dedicated/gfnet_adaptivenn.json) | [`eval_gfnet_adaptivenn.py`](../benchmarks/phase1/dedicated/eval_gfnet_adaptivenn.py) | `GFNet` (`ResNet50-96`) & `AdaptiveNN` (`DeiT-S-112`) vs. passive `ResNet-50`/`DeiT-S` on ImageNet-V2 & session-disjoint STSD. |
| [`canvit_ade20k_baseline.json`](dedicated/canvit_ade20k_baseline.json) | [`eval_canvit_ade20k_baseline.py`](../benchmarks/phase1/dedicated/eval_canvit_ade20k_baseline.py) | `CanViT-B` (`s512_c32` / `s512_c64`) ADE20K `C2F` / `EG-C2F` trajectories and hardware profiling. |
| [`canvit_repeat_crop_anatomy.json`](dedicated/canvit_repeat_crop_anatomy.json) | [`eval_canvit_repeat_crop_anatomy.py`](../benchmarks/phase1/dedicated/eval_canvit_repeat_crop_anatomy.py) | `CanViT-B` `k=1..16` repeat-crop degradation anatomy (legacy `null` allowlisted for N/A fields). |
| [`canvit_write_leakage_anatomy.json`](dedicated/canvit_write_leakage_anatomy.json) | [`eval_canvit_write_leakage_anatomy.py`](../benchmarks/phase1/dedicated/eval_canvit_write_leakage_anatomy.py) | `CanViT-B` internal `Write-0/1/2` outside-ROI energy leakage & zero-revisit Where ceiling (legacy `null` allowlisted). |
| [`stsd_sequence_splits.json`](dedicated/stsd_sequence_splits.json) | — (frozen historical audit) | Session-disjoint STSD split verification and pitch-shift audit (`Set1_train`/`Set1_cal`/`Set2`). |

---

## Phase 1: Passive VLM Controls & Training-Free Active VLM (`results/vlm_training_free/`)

| Artifact | Runner Script | Description |
| :--- | :--- | :--- |
| [`passive_vlm_controls.json`](vlm_training_free/passive_vlm_controls.json) | [`eval_passive_vlm_controls.py`](../benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py) | Native high-res passive, `448px` low-res, blind text-only, and matched-token oracle re-tokenization controls (`Qwen2.5-VL-7B` & `LLaVA-OV-7B`). |
| [`vicrop_zoomeye.json`](vlm_training_free/vicrop_zoomeye.json) | [`eval_vicrop_zoomeye.py`](../benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py) | `ViCrop` (`rel_att`) and `ZoomEye` full `U1`–`U6` zero-retuning cross-backbone audit (`Qwen2.5-VL-7B` & `LLaVA-OV-7B`). |
| [`dyfo.json`](vlm_training_free/dyfo.json) | [`eval_dyfo.py`](../benchmarks/phase1/vlm_training_free/eval_dyfo.py) | `DyFo` (MCTS + frozen `grounding-dino-base`) full `U1`–`U6` audit + uncapped 4K/AnyRes probes. |

---

## Phase 1: Trained / RL / Distilled Active VLM (`results/vlm_trained/`)

| Artifact | Runner Script | Description |
| :--- | :--- | :--- |
| [`deepeyes_7b.json`](vlm_trained/deepeyes_7b.json) | [`eval_deepeyes_7b.py`](../benchmarks/phase1/vlm_trained/eval_deepeyes_7b.py) | `DeepEyes-7B` (RL multi-turn zoom) full `U1`–`U6` audit on `vlm_phase1_frozen.json`. |
| [`zwz_7b.json`](vlm_trained/zwz_7b.json) | [`eval_zwz_7b.py`](../benchmarks/phase1/vlm_trained/eval_zwz_7b.py) | `ZwZ-7B` (single-pass region-to-full RL distillation; both `no-CoT` and official `CoT`) full `U1`–`U6` audit. |
| [`vstar_seal.json`](vlm_trained/vstar_seal.json) | [`eval_vstar_seal.py`](../benchmarks/phase1/vlm_trained/eval_vstar_seal.py) | `V*/SEAL` (`seal_vqa_7b` + `seal_vsm_7b`, `GT_BBOX` + `IMAGE_LABEL`) full `U1`–`U6` audit. |

---

## Phase 2: Causal Disentanglement, Closure & Parity (`results/phase2/`)

| Artifact | Runner Script | U1 Certification | Description |
| :--- | :--- | :---: | :--- |
| [`causal_disentanglement.json`](phase2/causal_disentanglement.json) | [`eval_causal_disentanglement.py`](../benchmarks/phase2/eval_causal_disentanglement.py) | `QUIESCENT_CERTIFIED` | 3-backbone zero-training causal probes (`P1a`–`P3b`) on `vlm_phase1_frozen.json`. |
| [`causal_closure.json`](phase2/causal_closure.json) | [`eval_causal_closure.py`](../benchmarks/phase2/eval_causal_closure.py) | `QUIESCENT_CERTIFIED` | First-principles causal closure (`E1`–`E5`: 4K/8K batched-window SDPA, entity-decomposed localization, Locator×Carrier 2×2, cluttered-null conformal calibration, 6-cell `Qwen↔ZwZ` weight swap). |
| [`phase1_parity_verification.json`](phase2/phase1_parity_verification.json) | [`eval_phase1_parity.py`](../benchmarks/phase2/eval_phase1_parity.py) | `TIER1_FUNCTIONAL_ONLY` | Functional parity audit (`aViT` aligned `CanViTParityProbe` `44.27%`, `DeepEyes-7B` true 448px re-localization & `no-CoT` calibration, `V*/SEAL` `expand2square` paired check). |
