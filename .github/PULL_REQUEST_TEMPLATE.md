## Summary
Briefly describe what this PR changes and why.

## Related Documentation / ADRs
- Links to relevant ADR (`docs/decisions/NNNN-*.md`), pitfall (`docs/PITFALLS.md`), or issue:

## Mandatory Pre-Merge Verification Checklist

### Automated Quality & Hygiene Gates
- [ ] `make check` passes 100% locally (`ruff check`, `ruff format --check`, `pytest -v`, `python scripts/check_repo_hygiene.py`).
- [ ] All modified/added benchmark scripts pass `python3 -m py_compile`.

### Scientific Invariants & Neutrality
- [ ] Zero forbidden metadata leakage (`assert_no_forbidden_metadata`) and accurate `ProvenanceRecord` / `SupervisionTag` declarations.
- [ ] Strict online causality (`assert_strict_causality`) verified for any multi-step / stopping policy.
- [ ] End-to-end `B=1` profiling includes CPU crop/resize/IO (`includes_cpu_crop_and_io=True`).
- [ ] All reported numbers in Markdown tables/reports are 100% verbatim-sourced from verified `results/**/*.json` files (zero NaN/Inf, `<= 1 MB` per JSON).

### Repository Hygiene & Tech-Debt Discipline
- [ ] **Zero personal absolute paths**: no machine-local home directory paths anywhere in tracked files (use `$AVBENCH_DATA_ROOT`).
- [ ] **Relative Markdown links only**: zero `file://` URI links; all relative links resolve to existing repository files.
- [ ] **Semantic naming**: no opaque prefixes (`cycle*`, `tranche*`, `diag_2_5_*`, `tmp_*`, `v2_final`) in filenames.
- [ ] Updated `docs/EXPERIMENTS.md`, `docs/PITFALLS.md`, `docs/decisions/`, or `CHANGELOG.md` if applicable.
