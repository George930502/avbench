# Changelog

All notable changes to `avbench` (Active-Vision Forensic Benchmark & Evaluation Harness)
are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added

- **Phase 1 Cross-4-Paradigm × 6-Axis (`U1`–`U6`) Forensic Benchmark Completion**:
  - Audited 11 mainstream active-vision models plus native passive, blind, and
    zero-new-pixel re-tokenization controls across 4 paradigms on unified,
    zero-leakage benchmarks (`ADE20K 2,000`, `ImageNet-V2 1,000`,
    session-disjoint `STSD Set2 1,807`, and the canonical `1,091`-image
    high-resolution VLM manifest spanning `V*Bench 191`, `HR-Bench 4K 400`,
    `POPE 300`, and `vstar_absent_stress 200`).
  - Published 13 sanitized, invariant-verified JSON artifacts in `results/` and
    4 Traditional Chinese forensic audit reports in `reports/00_cross_paradigm_synthesis.md`
    through `reports/03_vlm_rl_and_trained_audit.md`.
- **`avbench` Core Python Package (`src/avbench/`)**:
  - Hybrid Core-by-Capability + Plugin-by-Paradigm architecture (`core/`,
    `benchmarks/`, `adapters/`, `protocol/`, `methods/`, `cli.py`).
  - Automated scientific invariant gates in `avbench.core.invariants`
    (strict online causality, supervision provenance & zero-bbox claims,
    session-disjoint split integrity, forbidden metadata blocking, proper
    pinball minimization, and non-null/finite report completeness).
  - End-to-end `B=1` hardware profiling (`avbench.core.profiling`) with 50 Hz
    NVML power sampling and CPU/macOS graceful fallback.
  - Extensible `ActiveVisionAdapter` interface and `@register_adapter` registry
    (`avbench.adapters.base`) for plugging new methods into the `U1`–`U6` harness.
  - Zero-extra-dependency CLI (`avbench info`, `avbench check`, `avbench leaderboard`).
- **Governance, Documentation, and CI Infrastructure**:
  - Permanent governance and knowledge base: `docs/CHARTER.md` (`v5.0`),
    `docs/REPO_STANDARDS.md`, `docs/EXPERIMENTS.md`, `docs/PITFALLS.md`,
    `docs/decisions/` (ADRs `0001`–`0004`), and `AGENTS.md`.
  - 4-layer Coding Agent Harness (Antigravity / Gemini & cross-tool):
    hierarchical `AGENTS.md` (root `AGENTS.md` + scoped `src/avbench/AGENTS.md`,
    `benchmarks/AGENTS.md`, `reports/AGENTS.md`), 3 progressive-disclosure skills
    in `.agents/skills/avbench-*/` (`avbench-new-method`, `avbench-gpu-experiment`,
    `avbench-report-and-closeout`), deterministic `.agents/hooks.json`
    (`scripts/hooks/pre_tool_guard.py` `PreToolUse` guard and
    `scripts/hooks/stop_verify_gate.py` `Stop` verification loop), Git pre-commit
    hook (`scripts/hooks/git_pre_commit.sh` via `make install-hooks`), and
    `docs/decisions/0004-coding-agent-harness-architecture.md`.
  - Automated repository hygiene gate (`scripts/check_repo_hygiene.py`) blocking
    personal absolute paths, `file://` URI links, broken relative Markdown links,
    legacy opaque filenames, and oversized or non-finite result JSONs.
  - `Makefile`, GitHub Actions CI (`.github/workflows/ci.yml`), issue/PR
    templates, `CONTRIBUTING.md`, `CITATION.cff`, and `LICENSE` (MIT).
