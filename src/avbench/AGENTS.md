# src/avbench/AGENTS.md — Core Library & Phase 2 Methods Rules

Scoped rules for all Python modules under `src/avbench/` (inherits root [AGENTS.md](../../AGENTS.md)).

- **Zero Top-Level GPU Dependencies**: `avbench.core`, `avbench.benchmarks`, `avbench.adapters`, `avbench.protocol`, and `avbench.cli` must import cleanly on CPU-only hosts (`numpy`, `pillow`, `pyyaml` only). Lazy-import `torch`, `transformers`, or `pynvml` inside optional methods/adapters.
- **Plugin Contract**: Implement new models in `src/avbench/adapters/` and Gate 1-approved Phase 2 single-first-principle methods in `src/avbench/methods/` by subclassing `ActiveVisionAdapter` and registering with `@register_adapter` (see [adapters/base.py](adapters/base.py)).
- **Truthful Provenance & Zero Leakage**: Declare accurate `ProvenanceRecord` + `SupervisionTag` (`GT_BBOX`, `IMAGE_LABEL`, `ZERO_SHOT`, `SELF_SUPERVISED`). Never read GT fields inside `predict(sample, image)`.
- **TDD & All 4 Invariant Gates**: Add unit tests in `tests/` before/alongside implementation and verify all 4 gates in [core/invariants.py](core/invariants.py) (`assert_strict_causality`, `assert_no_forbidden_metadata`, `assert_pinball_minimizer_proper`, `assert_complete_benchmark_report`).
- **Code Hygiene**: English-only code, docstrings, and CLI output; zero personal paths; pass `ruff check`, `ruff format --check`, and `pytest -v`.
- **Full Runbook**: Follow [avbench-new-method](../../.agents/skills/avbench-new-method/SKILL.md).
