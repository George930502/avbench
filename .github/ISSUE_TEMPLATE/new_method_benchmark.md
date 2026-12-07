---
name: New Method / Benchmark Proposal
about: Propose adding a new active-vision adapter, Phase 2 method, or forensic benchmark
title: "[Method]: "
labels: enhancement
---

## Method / Benchmark Overview
- **Name**:
- **Paradigm**:
  - [ ] Paradigm 1: Dedicated Active Vision
  - [ ] Paradigm 2: Native High-Resolution Passive VLM
  - [ ] Paradigm 3: Training-Free Active VLM
  - [ ] Paradigm 4: Trained / RL / Distilled VLM
  - [ ] Phase 2 Original Method (`src/avbench/methods/`)
- **Paper / Repository Link**:
- **Supervision Provenance (`SupervisionTag`)**: (e.g. `ZERO_SHOT`, `IMAGE_LABEL`, `GT_BBOX`, `RL_REWARD`)

## Target Forensic Axes (`U1`–`U6`)
- [ ] `U1`: True `B=1` E2E Latency & Energy (`includes_cpu_crop_and_io=True`, 50 Hz NVML)
- [ ] `U2`: Accuracy + Blind & Zero-New-Pixel Re-Tokenization Control
- [ ] `U3`: Target-Absent / OOD Stopping, Calibration, and Dual-Object Completeness
- [ ] `U4`: Multi-Step Monotonicity, Global Context Loss, and `k=1..16` Repeat-Crop Stability
- [ ] `U5`: Spatial Localization (`IoU >= 0.1 / 0.5`), Counterfactual Masking, and Vertical Shift Tracking
- [ ] `U6`: Zero-Retuning Cross-Backbone / Cross-Task Portability

## Implementation Plan
- Adapter module path: `src/avbench/adapters/<name>.py` (or `src/avbench/methods/<name>/`)
- Expected results JSON path (`<= 1 MB`, sanitized): `results/<paradigm>/<name>.json`
- Required optional dependencies / external checkpoints:
