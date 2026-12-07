---
name: avbench-new-method
description: Implements a new ActiveVisionAdapter or Gate 1-approved Phase 2 original method in src/avbench/ with Red-Green TDD tests and all four scientific invariant gates. Use when adding a new model adapter, passive baseline, or Phase 2 active-vision method.
---

# Runbook: Implementing a New Method or Adapter in `avbench`

Follow this workflow when adding a model adapter under `src/avbench/adapters/` or an original Phase 2 method under `src/avbench/methods/`.

## Steps

1. **Verify Gate 1 Charter & First-Principle Discipline**
   - For any Phase 2 original method, confirm the problem and single irreducible first-principle design are registered in [docs/EXPERIMENTS.md](../../../docs/EXPERIMENTS.md) and approved by the user.
   - Ensure every constant/hyperparameter complies with Tier 1–3 governance in [docs/CHARTER.md](../../../docs/CHARTER.md) (no unmanaged Tier-4 magic numbers).

2. **Write Failing Unit Tests First (Red TDD)**
   - Create `tests/test_<method_name>.py` before implementing the production module.
   - Cover:
     - CPU-only top-level import (no hard `torch` / `transformers` / `pynvml` import at module load).
     - `ActiveVisionAdapter` registration via `get_adapter("<method_name>")`.
     - Deterministic `predict(sample, image) -> AdapterOutput` on a synthetic `InferenceSample` + PIL `Image`.
     - Perturbation causality, zero-leakage payload checks, and numerical finiteness.
   - Run `pytest tests/test_<method_name>.py` and confirm it fails as expected.

3. **Implement the Plugin (`ActiveVisionAdapter` + `@register_adapter`)**
   - Add `src/avbench/adapters/<name>.py` (existing model/baseline) or `src/avbench/methods/<name>.py` (Phase 2 original method).
   - Subclass `ActiveVisionAdapter` from [src/avbench/adapters/base.py](../../../src/avbench/adapters/base.py) and decorate with `@register_adapter("<name>")`.
   - Declare an honest `ProvenanceRecord` with the exact `SupervisionTag` (`GT_BBOX`, `IMAGE_LABEL`, `ZERO_SHOT`, or `SELF_SUPERVISED`).
   - Lazy-import GPU/heavy dependencies inside `__init__` or `predict` so CPU-only hosts and CI stay fast.
   - Never read ground-truth fields (`target_objects`, `bboxes`, `bboxes_xywh`, `gt_mask`, `label`) inside `predict()`.

4. **Wire & Pass All 4 Scientific Invariant Gates**
   - Import and enforce all 4 gates from [src/avbench/core/invariants.py](../../../src/avbench/core/invariants.py) in unit tests and evaluation runners:
     1. **Causality**: `assert_strict_causality` (bit-identical past decisions under future-step perturbation).
     2. **Split & Provenance**: `assert_session_disjoint_splits`, `assert_cal_set_untouched`, `assert_zero_bbox_claim`, `assert_no_forbidden_metadata`.
     3. **Mathematical & Numerical**: `assert_pinball_minimizer_proper`, `assert_no_null_or_nonfinite`.
     4. **Hardware & Analytical Completeness**: `assert_complete_benchmark_report` (`includes_cpu_crop_and_io=True`, `Fixed-T`, exact chance floor, Blind baseline for VLMs).

5. **Green Verification**
   - Run `make check` (`ruff check`, `ruff format --check`, `pytest -v`, `python scripts/check_repo_hygiene.py`).
   - Do not claim completion until `make check` exits `0`.

## Validation Checklist

- [ ] Top-level `import avbench` and `from avbench.adapters import get_adapter` succeed without GPU packages.
- [ ] Adapter is registered via `@register_adapter` with truthful `SupervisionTag`.
- [ ] All 4 invariant gates from `avbench.core.invariants` are tested and passing.
- [ ] `make check` exits `0` with zero skipped tests or suppressed warnings.
