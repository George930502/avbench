---
name: Bug Report
about: Report a bug in avbench, a benchmark runner, or a scientific invariant gate
title: "[Bug]: "
labels: bug
---

## Summary
A concise description of the bug or unexpected behavior.

## Affected Component
- [ ] `src/avbench/core/` (invariants, schema, metrics, profiling)
- [ ] `src/avbench/benchmarks/` (manifest loader, transforms)
- [ ] `src/avbench/adapters/` or `src/avbench/protocol/`
- [ ] `benchmarks/phase1/` runner
- [ ] `scripts/check_repo_hygiene.py` or CI
- [ ] Documentation or results JSON

## Steps to Reproduce
1. Command or minimal Python snippet:
   ```bash
   # paste exact command here
   ```
2. Expected behavior:
3. Actual behavior / traceback:

## Environment
- OS:
- Python version:
- GPU / CUDA / PyTorch version (if applicable):
- Commit SHA:

## Scientific Integrity Impact
Does this affect any published metric in `results/**/*.json` or any invariant gate in `src/avbench/core/invariants.py`?
- [ ] Yes (describe scope and whether a pitfall entry in `docs/PITFALLS.md` is needed)
- [ ] No
