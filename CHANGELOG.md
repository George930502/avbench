# Changelog

All notable changes to `avbench` (Active-Vision Forensic Benchmark & Evaluation Harness)
are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-09

### Added

- **Phase 2 First-Principles Causal Closure & Phase 1 Parity Verification**:
  - Built canonical balanced VLM manifest (`results/manifests/vlm_balanced_canonical.json`)
    with deduplicated 50/50/50/50 `HR-Bench 4K` (balanced within OCR/non-OCR), 300/300
    unique-image `POPE`, and GroundingDINO-verified `V* Absent Stress`.
  - Published `QUIESCENT_CERTIFIED` causal disentanglement (`results/phase2/causal_disentanglement.json`),
    causal closure (`results/phase2/causal_closure.json`), and `TIER1_FUNCTIONAL_ONLY` Phase 1
    parity verification (`results/phase2/phase1_parity_verification.json`) alongside
    `reports/04_causal_disentanglement_and_parity_audit.md`.
- **Refined Hybrid Package Architecture (`src/avbench/`)**:
  - Promoted all reusable CPU-only Phase 2 primitives (entity parser, HR4K 4-cycle balancer,
    AnyRes/heatmap geometry, spatial carriers, Visual PMI & conformal calibration) into
    `src/avbench/methods/components/` and statistical utilities into `src/avbench/core/metrics.py`.
  - Added `src/avbench/datasets/` (with `src/avbench/benchmarks/` compatibility shim) and
    `discover_entry_point_adapters()` (`avbench.adapters` entry-point plugin discovery).
- **Permanent Scientific Repository Infrastructure (`ADR-0006`)**:
  - Enforced 100% uniform semantic naming across Phase 1 and Phase 2 (`eval_<subject>.py` ↔
    `results/<group>/<subject>.json`), 7-Layer SSOT documentation, and 100% AI-tool-agnostic
    Git boundaries (personal AI configs and heavy `assets/` PNGs gitignored).
  - Tracked `uv.lock` and `.python-version` (`3.12`), added `.pre-commit-config.yaml`,
    `.githooks/pre-commit`, `.github/dependabot.yml`, and upgraded GitHub Actions CI to
    Python `3.10 / 3.12 / 3.13` with `uv sync --frozen --extra dev` and `uv build`.

### Fixed

- `NVMLPowerMonitor.__exit__` now stores `self.result = self.stop()`.
- `avbench leaderboard` fixed inverted `Gate` labels (`PASS`/`TIER1`/`LEGACY`/`UNVERIFIED-U1`)
  and normalized `chance_floor` percentage units.
- `CheckpointRunner.build_and_save_report` now asserts `sample_id` alignment across
  `samples`, `outputs`, and `ground_truths`.
- Corrected verbatim report numbers in `reports/00..04` against `results/**/*.json`
  (including `aViT` `42.90% -> 44.27%` vs `DINOv2 47.76%`).
- Removed unused `pyyaml` dependency and added `[viz]` extra in `pyproject.toml`.

## [0.1.0] - 2026-12-07

### Added

- **Phase 1 Cross-4-Paradigm × 6-Axis (`U1`–`U6`) Forensic Benchmark Completion**:
  - Audited 10 mainstream active-vision models plus 2 native passive VLM baselines
    (and 3 dedicated passive controls) across 4 paradigms on unified, zero-leakage
    benchmarks (`ADE20K 2,000`, `ImageNet-V2 1,000`, session-disjoint `STSD Set2 1,807`,
    and the frozen 1,091-query / 385-unique-image high-resolution VLM manifest).
  - Published 13 sanitized, invariant-verified JSON artifacts in `results/` and
    4 Traditional Chinese forensic audit reports (`reports/00` through `reports/03`).
- **`avbench` Core Python Package (`src/avbench/`)**:
  - Automated scientific invariant gates in `avbench.core.invariants`, 50 Hz NVML
    profiling in `avbench.core.profiling`, `ActiveVisionAdapter` registry, Six-Axis
    evaluator, crash-proof `CheckpointRunner`, and `avbench` CLI.
- **Governance, Documentation, and CI Infrastructure**:
  - Permanent knowledge base (`docs/CHARTER.md`, `docs/REPO_STANDARDS.md`,
    `docs/EXPERIMENTS.md`, `docs/PITFALLS.md`, `docs/decisions/`), `Makefile`,
    automated repository hygiene gate, `CONTRIBUTING.md`, `CITATION.cff`, and MIT `LICENSE`.
