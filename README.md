# `avbench` — Active-Vision Forensic Benchmark & Evaluation Harness

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/Code%20style-ruff-D7FF64.svg)](pyproject.toml)
[![Tests: pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC.svg)](tests/)

**A problem-first, scientifically neutral six-axis (`U1`–`U6`) forensic benchmark and extensible evaluation harness for active vision across four paradigms.**

`avbench` provides a unified, zero-leakage benchmark suite, automated scientific invariant gates, end-to-end `B=1` latency/energy profiling (including CPU crop/IO and 50 Hz NVML power sampling), and a lightweight plugin interface (`ActiveVisionAdapter`) so researchers can evaluate existing methods and Phase 2 original architectures under identical, reproducible controls.

---

## Overview & Motivation

Active vision methods—spanning dedicated foveated backbones, training-free VLM search loops, and RL/distilled/trained active VLMs—frequently report headline accuracy gains without isolating:

1. **True `B=1` end-to-end hardware cost** (wall-clock latency and Joules including CPU crop/resize/IO),
2. **Zero-new-pixel re-tokenization effects** (allocating more visual tokens to already-seen low-res pixels vs. introducing genuinely new high-resolution pixels),
3. **Target-absent / OOD stopping and confirmation-bias hallucination**,
4. **Multi-step trajectory monotonicity, global-context preservation, and repeat-crop idempotence**,
5. **Spatial localization and counterfactual causal faithfulness**, and
6. **Zero-retuning cross-backbone and cross-task portability**.

Phase 1 of `avbench` audits **11 mainstream open-source active-vision models** alongside native high-resolution passive, blind text-only, and zero-new-pixel re-tokenization controls across **4 paradigms** on a single hardware platform (`NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB, 50 Hz NVML`). Every reported metric is 100% verbatim-sourced from sanitized, invariant-verified JSON artifacts in [`results/`](results/).

---

## Phase 1 Cross-4-Paradigm Highlights & Verbatim Leaderboard

### 4-Way Controlled `Qwen2.5-VL-7B` Leaderboard (`1,091`-Image Unified Zero-Leakage Manifest)

All six rows below share the exact same base VLM family (`Qwen2.5-VL-7B-Instruct`) and canonical zero-leakage manifest ([`results/manifests/vlm_benchmark_manifest.json`](results/manifests/vlm_benchmark_manifest.json)). Every number is verbatim from [`results/vlm_training_free/`](results/vlm_training_free/) and [`results/vlm_trained/`](results/vlm_trained/).

| Paradigm | Method | `V*Bench` (`191`) | `HR-Bench 4K` (`400`) | `POPE` (`300`) / Abs FP | `vstar_absent_stress` (`200`) / Abs FP | `HR4K B=1` E2E (`ms` / `J`) | `U2` Re-Tok Share (`V*`) | `U5` Localization / Counterfactual |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **2. Passive VLM** | **Native Passive** | `80.10%` | `71.00%` | `89.00%` / `4.00%` | `80.50%` / `7.00%` | `2,816 ms` / `806.0 J` | `79.10%` *(Oracle)* | Single-pass baseline |
| **3. Training-Free** | **`ViCrop`** *(ICLR'25)* | `59.69%` | `53.25%` | `85.67%` / `4.67%` | `62.50%` / `3.00%` *(Pres `28.0%`)* | **`330 ms`** / **`70.7 J`** | `77.50%` | `IoU≥0.1 11.52%`, CF `+27.0 pp` |
| **3. Training-Free** | **`ZoomEye`** *(EMNLP'25)* | `74.87%` | `66.25%` | `89.00%` / `4.00%` | `67.50%` / `5.00%` *(Pres `40.0%`)* | `11,950 ms` / `3,032.8 J` | `64.38%` | `IoU≥0.1 0.52%`, CF `+5.0 pp` |
| **3. Training-Free** | **`DyFo`** *(CVPR'25)* | `74.35%` | `66.75%` | `88.00%` / `4.00%` | `72.50%` / `3.00%` *(Pres FN `52.0%`)* | `6,067 ms` / `1,652.8 J` | `63.33%` | `IoU≥0.1 34.03%`, CF `+20.0 pp` |
| **4. Trained (RL)** | **`DeepEyes-7B`** *(ICLR'26)* | `84.82%` | `73.75%` | `87.33%` / `17.33%` | `85.50%` / `26.00%` | `8,537 ms` / `2,458.8 J` | `100.0%` native / `70.69%` @448px | **`IoU≥0.1 76.44%`**, CF `+55.0 pp` |
| **4. Trained (Distill)** | **`ZwZ-7B`** *(`no-CoT` / `CoT`)* | **`89.01%`** / `88.48%` | **`77.00%`** / `77.00%` | `90.00%` (**`92.00%`**) / `4.00%` | **`87.00%`** (`86.50%`) / `13.00%` (`10.00%`) | `4,091 ms` / `1,189.6 J` *(`CoT 4,500 ms`)* | `63.49%` | Implicit CF **`+56.0 pp`** (**`+63.0 pp`** `CoT`, `0.20%` mask) |

### Additional Paradigms: `V*/SEAL` & Dedicated Active Vision Highlights

- **`V*/SEAL` (`2×7B VQA+VSM`, `GT_BBOX`, [`results/vlm_trained/vstar_seal.json`](results/vlm_trained/vstar_seal.json))**: Delivers genuine resolution compensation over its `224 px` encoder on `V*Bench` (`62.83%`, `+19.90 pp` vs. `T0 42.93%`; `59.57%` rescue re-tokenization share) and strong explicit grounding (`IoU≥0.5 57.07%`, `IoU≥0.1 71.20%`, CF `+37.0 pp`), but requires `28.0 GB` VRAM (`V* 4,049 ms` / `1,197.4 J`), spends `15.48×` VSM search on absent `POPE` items (`POPE 59.67%`, `72.67%` absent FP; `vstar_absent_stress 52.00%`, `90.0%` absent FP), and suffers SFT trigger collapse on OOD tasks (`97.38% → 8.00%`).
- **Dedicated Active Vision & Passive `DINOv2-B/14` Crossover ([`results/dedicated/`](results/dedicated/))**:
  - At standard resolutions (`518 px`), passive `DINOv2-B/14` (`47.76%` ADE20K mIoU, `6.15 ms`, `1.39 J`, `86.24%` re-tokenization share from `112→518 px`) outperforms `CanViT-B` (`44.23%`, `101 ms`) and `aViT` (`42.90%`, `T4 24.82 ms`).
  - **Verified Hardware Crossover (`>= 2044 px`)**: Once passive `DINOv2-B/14` enters `2044 px` (`21,316` patch tokens, `179.3 ms`, `40.3 J`, `19.59 GB` batched VRAM) and `4088 px` (`85,264` patch tokens, `1,622.5 ms`, `408.7 J`, `77.33 GB` batched VRAM), constant-token active models (`CanViT-B` `0.70 GB`, `aViT` `0.57 GB`) achieve clear hardware and memory dominance.
  - Small-crop classifiers **`GFNet`** (`63.5%` ImageNet-V2, `13.46 ms`, `92.86%` true new-pixel share) and **`AdaptiveNN`** (`69.9%`, `20.69 ms`, `86.05%` true new-pixel share) confirm genuine new-pixel gain, yet exhibit non-idempotent repeat-crop drift (`25.0%` / `17.5%` flips) and OOD early-stopping vulnerabilities.

### Four Empirically Validated Universal Cross-Paradigm Pain Points

Maintaining strict scientific neutrality (acknowledging both verified operating strengths above and recurring failure modes), four structural pain points replicated across at least three paradigms:

1. **Target-Absent / OOD Stopping & Confirmation-Bias Hallucination (`U3`)**: Dedicated value-nets/KL monitors, training-free MCTS/tree search (`DyFo` wasting `11.5–11.8/12` sims; `ZoomEye` LLaVA burning `88` passes and `25.0%` FP), and RL/SFT multi-turn VLMs (`DeepEyes-7B` `100%` compulsive zoom raising `POPE` FP `4.0% → 17.33%` and `AbsStress` FP `7.0% → 26.0%`; `V*/SEAL` `72.67%` / `90.0%` FP) all lack calibrated absence-stopping. Single-pass `ZwZ-7B` (`POPE` FP `4.0%`) confirms the root cause lies in multi-step search/tool decision policies.
2. **The `B=1` End-to-End Compute Paradox (`U1`)**: At `224–518 px` (dedicated) and `2K–4K` (VLM), nearly all multi-step active methods are slower and consume more Joules than native passive inference. Only `ViCrop` on `Qwen2.5-VL` is faster on 4K (`330 ms`, `8.53×`), at a `-17.75` to `-20.41 pp` accuracy penalty; no audited method yet dominates native passive on both 4K accuracy and 4K latency simultaneously.
3. **Re-Tokenization Dominance Over True New Pixels (`U2`)**: Across passive `DINOv2` (`86.24%`), passive VLM Oracle (`79.10%` Qwen / `59.57%` LLaVA), training-free VLMs (`59.1–77.5%`), and trained VLMs (`DeepEyes-7B` `100%` native / `70.69%` @448px; `ZwZ-7B` `63.49%`; `V*/SEAL` `59.57%` rescue share), `60–80%+` of zoom rescues stem from allocating more tokens to already-seen pixels rather than acquiring new high-resolution pixels.
4. **Dual-Object Completeness & Global-Context Erosion (`U3`/`U4`)**: Single-box or sequential cropping misses paired targets on `V*Bench relative_position` (`ViCrop` `0.0–7.4%`, `DeepEyes-7B` `9.26%`, `DyFo` `18.5–25.9%` dual-bbox hit), and dropping global context (`crop_only` vs. `full+crop`) degrades relational accuracy (`DeepEyes-7B` `-17.11 pp`), whereas preserving full high-res context (`Qwen` `76.3%`, `ZwZ-7B` `86.8%`) outperforms Oracle single-crop baselines.

---

## Six Forensic Diagnostic Axes (`U1`–`U6`) & Four Invariant Gates

| Axis | Diagnostic Question | Core Controls & Metrics |
| :---: | :--- | :--- |
| **`U1`** | True `B=1` E2E Latency & Energy | Wall-clock `ms/img` & `J/img` (`includes_cpu_crop_and_io=True`), 50 Hz NVML, peak VRAM |
| **`U2`** | True New-Pixel Gain vs. Re-Tokenization | Native passive, blind text-only, and matched-token `0`-new-pixel upsample controls |
| **`U3`** | Target-Absent / OOD Stopping & Dual-Object | `POPE` & `vstar_absent_stress` absent FP/compute asymmetry, ECE/AUROC, dual-bbox hit |
| **`U4`** | Trajectory Monotonicity & Repeat-Crop | `C1→W_final` vs. `W1→C_final` transitions, `crop_only` context loss, `k=1..16` repeat stability |
| **`U5`** | Spatial Grounding & Causal Faithfulness | `IoU≥0.1/0.5` & containment, counterfactual target vs. random masking, `±20%` vertical shift |
| **`U6`** | Zero-Retuning Portability | Identical frozen hyperparameters across dual VLM families (`Qwen2.5-VL` & `LLaVA-OV`) and 4 tasks |

Every benchmark runner is guarded by **four automated scientific invariant gates** in [`src/avbench/core/invariants.py`](src/avbench/core/invariants.py):
1. **Strict Online Causality** (`assert_strict_causality`) — verifies stopping and predictions at step `t` never peek at future steps `> t`.
2. **Supervision Provenance & Zero-Leakage Isolation** (`ProvenanceRecord`, `assert_zero_bbox_claim`, `assert_session_disjoint_splits`, `assert_cal_set_untouched`, `assert_no_forbidden_metadata`).
3. **Proper Calibration / Pinball Minimization** (`assert_pinball_minimizer_proper`).
4. **Non-Null / Finite Report Completeness** (`assert_no_null_or_nonfinite`, `assert_complete_benchmark_report`) + CI repository hygiene ([`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py)).

---

## Quickstart

### 1. Clone, Install & Run Full Verification

```bash
git clone https://github.com/George930502/avbench.git
cd avbench
uv sync --extra dev
make install-hooks
make check
avbench leaderboard
```

> Set `AVBENCH_DATA_ROOT=/path/to/datasets` when running full GPU benchmarks (defaults to `./data`). Core package imports, unit tests, and `avbench leaderboard` require **no GPU**.

### 2. Plug In a New Active-Vision Method (`ActiveVisionAdapter`)

Implement a single `ActiveVisionAdapter` subclass and register it with `@register_adapter` to run through the `U1`–`U6` harness:

```python
from PIL import Image
from avbench.adapters.base import ActiveVisionAdapter, register_adapter
from avbench.core.invariants import ProvenanceRecord, SupervisionTag
from avbench.core.schema import AdapterOutput, InferenceSample, StepTrace

@register_adapter("my_active_method")
class MyActiveMethodAdapter(ActiveVisionAdapter):
    name = "my_active_method"
    paradigm = "phase2"
    provenance = ProvenanceRecord(
        name="my_active_method",
        tags=frozenset({SupervisionTag.ZERO_SHOT}),
    )

    def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
        # sample is guaranteed free of ground-truth answers, bboxes, and target_objects.
        w, h = image.size
        crop_box = (0.25 * w, 0.25 * h, 0.75 * w, 0.75 * h)
        trace = StepTrace(step=1, prediction="A", confidence=0.92, crop_bbox_xyxy=crop_box, stopped=True)
        return AdapterOutput(sample_id=sample.sample_id, prediction="A", confidence=0.92, step_traces=(trace,))
```

---

## Coding Agent Harness (Antigravity / Gemini & Cross-Tool)

`avbench` ships a lightweight, 4-layer coding agent harness designed for Antigravity / Gemini and cross-tool workflows so AI assistants follow scientific invariants deterministically without context bloat (see [ADR-0004](docs/decisions/0004-coding-agent-harness-architecture.md)):

1. **Hierarchical `AGENTS.md` Rules**: An ultra-lean root [`AGENTS.md`](AGENTS.md) (`< 80` lines) paired with three scoped subdirectory guides—[`src/avbench/AGENTS.md`](src/avbench/AGENTS.md), [`benchmarks/AGENTS.md`](benchmarks/AGENTS.md), and [`reports/AGENTS.md`](reports/AGENTS.md)—so agents load only domain-relevant constraints.
2. **Progressive-Disclosure Skills (`.agents/skills/avbench-*/`)**: Three on-demand operational runbooks loaded only when needed:
   - [`avbench-new-method`](.agents/skills/avbench-new-method/SKILL.md) — implementing `ActiveVisionAdapter` / Phase 2 methods with Red-Green TDD and all 4 invariant gates.
   - [`avbench-gpu-experiment`](.agents/skills/avbench-gpu-experiment/SKILL.md) — HDRC Gate 1 approval, `HF_HOME` / `flock` GPU locking, 10-image smoke checks, checkpointing, NVML profiling, and Gate 3 review.
   - [`avbench-report-and-closeout`](.agents/skills/avbench-report-and-closeout/SKILL.md) — verbatim JSON-to-report auditing, ledger/pitfall/ADR updates, and Gate 4 hygiene closeout.
3. **Deterministic Verification Loop ([`.agents/hooks.json`](.agents/hooks.json))**:
   - `PreToolUse` (`scripts/hooks/pre_tool_guard.py`) blocks destructive shell commands, `--no-verify` hook bypasses, force-pushes, and staging of local/secret paths.
   - `Stop` (`scripts/hooks/stop_verify_gate.py`) automatically runs `ruff check`, `pytest`, and `scripts/check_repo_hygiene.py` whenever tracked files change, feeding actionable failures back into the agent loop while staying silent on clean runs.
4. **Local Git Pre-Commit Gate**: Run `make install-hooks` to install [`scripts/hooks/git_pre_commit.sh`](scripts/hooks/git_pre_commit.sh) into `.git/hooks/pre-commit`, enforcing lint and repository hygiene on every commit.

---

## Repository Architecture

```text
.
├── AGENTS.md                  # Root AI coding agent contract (< 80 lines)
├── .agents/                   # Shared Antigravity harness (personal skills remain gitignored)
│   ├── hooks.json             # Deterministic PreToolUse safety guard & Stop verification gate
│   └── skills/avbench-*/      # 3 progressive-disclosure skills (new-method, gpu-experiment, report-and-closeout)
├── src/avbench/               # Core Python package (zero GPU required; scoped AGENTS.md)
│   ├── core/                  # invariants.py, schema.py, metrics.py, profiling.py
│   ├── benchmarks/            # manifest.py (zero-leakage loader), transforms.py
│   ├── adapters/              # base.py (ActiveVisionAdapter + @register_adapter)
│   ├── protocol/              # axes.py (SixAxisEvaluator), runner.py (CheckpointRunner)
│   ├── methods/               # Reserved for Phase 2 original methods
│   └── cli.py                 # `avbench info | check | leaderboard`
├── benchmarks/phase1/         # Reproducible Phase 1 runners (scoped benchmarks/AGENTS.md)
├── results/                   # Sanitized, invariant-verified JSON artifacts (<= 1 MB each)
│   ├── manifests/             # Canonical 1,091-image zero-leakage VLM manifest
│   ├── dedicated/             # Paradigm 1 JSONs (CanViT-B, aViT, GFNet, AdaptiveNN, DINOv2)
│   ├── vlm_training_free/     # Paradigm 2 & 3 JSONs (Passive controls, ViCrop, ZoomEye, DyFo)
│   └── vlm_trained/           # Paradigm 4 JSONs (DeepEyes-7B, ZwZ-7B, V*/SEAL)
├── reports/                   # Traditional Chinese forensic audit reports (00..03; scoped AGENTS.md)
├── docs/                      # Governance, engineering standards, experiment ledger, pitfalls, ADRs
├── scripts/                   # check_repo_hygiene.py & scripts/hooks/ (agent + Git pre-commit hooks)
└── tests/                     # Unit tests for invariants, metrics, protocol, hooks, CLI, and hygiene
```

---

## Documentation & Forensic Reports

### Research Reports (Traditional Chinese)
- [**Cross-4-Paradigm × 6-Axis Synthesis Report**](reports/00_cross_paradigm_synthesis.md) — Executive heatmap, 4-way taxonomy of findings, and Phase 1 closeout synthesis.
- [**Report 01: Dedicated Active Vision & Passive Crossover Audit**](reports/01_dedicated_active_vision_audit.md) — `CanViT-B`, `aViT`, `GFNet`, `AdaptiveNN`, and passive `DINOv2-B/14` (`112→4088 px`).
- [**Report 02: Training-Free Active VLM & Dual-Backbone Audit**](reports/02_vlm_training_free_audit.md) — Native passive controls, `ViCrop`, `ZoomEye`, and `DyFo` across `Qwen2.5-VL-7B` & `LLaVA-OV-7B`.
- [**Report 03: Trained / RL / Distilled Active VLM Audit**](reports/03_vlm_rl_and_trained_audit.md) — `DeepEyes-7B`, `ZwZ-7B`, and `V*/SEAL`.

### Governance & Engineering Guides
- [**Research Charter (`v5.0`)**](docs/CHARTER.md) — Problem-first governance, 4 verification gates, neutrality, and HDRC cadence.
- [**Repository & Engineering Standards**](docs/REPO_STANDARDS.md) — Hybrid plugin architecture, semantic naming, `.gitignore` boundary, and Gate 4 tech-debt closeout.
- [**Experiment Ledger**](docs/EXPERIMENTS.md) — Structured registry of all verified Phase 1 artifacts and Phase 2 entry template.
- [**Experimental Pitfalls & Postmortems**](docs/PITFALLS.md) — Catalog of `P01`–`P09` historical bugs and their automated invariant gates.
- [**Architecture Decision Records (ADRs)**](docs/decisions/README.md) — Permanent rationale for major research and architecture decisions.
- [**Contributing Guide**](CONTRIBUTING.md) & [**AI Assistant Guide (`AGENTS.md`)**](AGENTS.md).

---

## Citation

If you use `avbench`, its six-axis (`U1`–`U6`) protocol, or the Phase 1 cross-paradigm audit results, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{avbench2026,
  title   = {avbench: Six-Axis Forensic Benchmark and Active-Vision Evaluation Harness},
  author  = {{Active-Vision Forensic Benchmark Contributors}},
  version = {0.1.0},
  year    = {2026},
  month   = {12},
  url     = {https://github.com/George930502/avbench},
  license = {MIT}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
