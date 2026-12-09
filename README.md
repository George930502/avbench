# `avbench` — Scientific-Neutral Active-Vision Benchmark & Evaluation Harness

[![CI](https://github.com/George930502/avbench/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/avbench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`avbench` is an end-to-end, scientific-neutral forensic evaluation harness and active-vision research codebase spanning **4 paradigms**, **6 diagnostic axes (`U1`–`U6`)**, and **4 automated scientific-integrity gates**.

---

## Quick Start

```bash
git clone https://github.com/George930502/avbench.git
cd avbench
make setup                # uv sync --frozen --extra dev + configure .githooks
make check                # lint, format, py_compile, CPU-only import check, pytest, avbench check, hygiene
```

Inspect the repository artifacts and live leaderboard directly from verified JSONs:

```bash
.venv/bin/avbench info
.venv/bin/avbench check
.venv/bin/avbench leaderboard
```

To reproduce Phase 1 quantitative figures from `results/**/*.json` (writes to gitignored `assets/`):

```bash
uv sync --extra viz
.venv/bin/python scripts/plot_phase1_figures.py --quantitative-only
```

---

## Core Findings Summary

All numbers are sourced verbatim from [`results/`](results/README.md) (detailed Traditional Chinese forensic reports in [`reports/`](reports/00_cross_paradigm_synthesis.md)):

- **Phase 1 Cross-4-Paradigm Audit (`U1`–`U6`)**: Evaluated 12 mainstream active/passive vision models across dedicated active vision (`CanViT-B`, `aViT`, `GFNet`, `AdaptiveNN`, passive `DINOv2-B/14` `112–4088 px`), training-free active VLMs (`ViCrop`, `ZoomEye`, `DyFo` on `Qwen2.5-VL-7B` & `LLaVA-OV-7B`), and trained/RL/distilled VLMs (`DeepEyes-7B`, `ZwZ-7B`, `V*/SEAL`).
  - Identified 4 universal bottlenecks: `U1` real `B=1` E2E compute paradox (`2K–4K` active search often slower than native passive), `U2` re-tokenization dominance (`59%–79%` of VLM zoom rescue requires zero new pixels), `U3` absent-target hallucination & wasted compute, and `U3`/`U4` dual-object & global-context breakdown.
- **Phase 2 First-Principles Causal Closure & Parity Verification**:
  - **Pre-ViT Physical Wall (`E1`)**: Even after eliminating serial HF SDPA window loops (`-212.2 / -240.7 ms` in `vit_28_window`, `-160.3 / -198.2 ms` E2E), ViT still bounds post-ViT compression to `1.80×` (4K) / `1.63×` (8K) Amdahl ceilings.
  - **Readout > Feature (`E5`)**: 6-cell `(vit_blocks, merger, llm)` weight swaps between `Qwen2.5-VL-7B` and `ZwZ-7B` show the LLM readout alone accounts for `88.2%` of `V*Bench` and `87.5%` of `HR-Bench 4K` gains.
  - **Order-Preserving 2D Manifold (`E3`)**: Monotone 2D foveation (`Track A` Oracle `93.7%–95.3%`) outperforms detached crops (`56.6%–60.5%`), and non-oracle `LLaVA Track A 1024` beats native passive (`76.96%` vs `73.30%`, `+3.66 pp`).
  - **Conformal Absent Gating (`E4`)**: Gricean presuppositional framing drives `+30.0 pp` absent FP (`p = 1.86e-9`); selection-aware framing + cluttered-scene `ADE20K` conformal calibration restores `<= 5%` FP (`Qwen 3.0%`, `LLaVA 5.0%`).
  - **Phase 1 Parity Closure**: Aligned `CanViTParityProbe` updates `aViT` from `42.90%` to `44.27%` (`-3.49 pp` vs `DINOv2 47.76%`); `DeepEyes` true 448px re-localization confirms `45.49%` unified re-tokenization net-gain ratio; `V*/SEAL` `expand2square` paired check confirms `p = 1.0`.

---

## Package Architecture (`src/avbench/`)

`avbench` is a **CPU-only core package** (zero top-level `torch`/`transformers`/`pynvml` imports):

| Module | Responsibility |
| :--- | :--- |
| `avbench.core` | Scientific invariants (`invariants.py`), metrics (`metrics.py`), 50 Hz NVML + quiescence profiling (`profiling.py`), dataclasses (`schema.py`) |
| `avbench.datasets` | Zero-leakage manifest loader (`manifest.py`) and deterministic transforms (`transforms.py`) — with `avbench.benchmarks` compatibility shim |
| `avbench.protocol` | Six-axis `U1`–`U6` evaluator (`axes.py`) and crash-proof JSONL `CheckpointRunner` (`runner.py`) |
| `avbench.adapters` | `ActiveVisionAdapter` ABC, `@register_adapter`, and `entry_points(group="avbench.adapters")` plugin discovery |
| `avbench.methods.components` | Reusable CPU-only building blocks (entity parser, HR4K 4-cycle balancer, AnyRes/heatmap geometry, spatial carriers, Visual PMI & conformal calibration) |
| `avbench.cli` | Zero-extra-dependency CLI (`avbench info`, `avbench check`, `avbench leaderboard`) |

---

## Documentation & Navigation

- **Verified Results Index (English)**: [`results/README.md`](results/README.md)
- **Benchmark Runners (English)**: [`benchmarks/phase1/README.md`](benchmarks/phase1/README.md) · [`benchmarks/phase2/README.md`](benchmarks/phase2/README.md)
- **Forensic Reports (Traditional Chinese)**:
  - [`reports/00_cross_paradigm_synthesis.md`](reports/00_cross_paradigm_synthesis.md) — Phase 1 Cross-4-Paradigm Synthesis
  - [`reports/01_dedicated_active_vision_audit.md`](reports/01_dedicated_active_vision_audit.md) — Dedicated Active Vision & Passive Crossover
  - [`reports/02_vlm_training_free_audit.md`](reports/02_vlm_training_free_audit.md) — Training-Free Active VLMs
  - [`reports/03_vlm_rl_and_trained_audit.md`](reports/03_vlm_rl_and_trained_audit.md) — RL, Distilled & Trained Active VLMs
  - [`reports/04_causal_disentanglement_and_parity_audit.md`](reports/04_causal_disentanglement_and_parity_audit.md) — Phase 2 Causal Disentanglement, Closure & Parity Audit
- **Governance & Knowledge Base (Traditional Chinese)**: [`docs/CHARTER.md`](docs/CHARTER.md) · [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · [`docs/PITFALLS.md`](docs/PITFALLS.md) · [`docs/REPO_STANDARDS.md`](docs/REPO_STANDARDS.md) · [`docs/decisions/`](docs/decisions/README.md)
- **Contributing & Changelog (English)**: [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for BibTeX / CFF citation metadata.
