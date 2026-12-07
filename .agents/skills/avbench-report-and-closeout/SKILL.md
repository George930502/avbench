---
name: avbench-report-and-closeout
description: Authors scientifically neutral Traditional Chinese forensic reports from verified JSON artifacts and executes HDRC Gate 4 tech-debt closeout. Use after Gate 3 scientific review to publish reports, update permanent governance docs, and prepare a clean commit.
---

# Runbook: Forensic Reporting & HDRC Gate 4 Closeout

Follow this workflow after Gate 3 scientific review to publish findings and close out technical debt.

## Steps

1. **Verbatim JSON-to-Report Line-by-Line Verification**
   - Read every cited `results/<paradigm>/<model>.json` directly from disk.
   - Verify every reported metric, sample count, subgroup breakdown, and statistical test verbatim against JSON keys (zero memory rounding, zero unverified log citations).

2. **Author or Update Forensic Report (`reports/NN_<semantic_topic>.md`)**
   - Write narrative analysis in Traditional Chinese (`繁體中文`), keeping English technical terms, model names, metric symbols (`U1`–`U6`, `ms/img`, `J/img`, `ECE`, `AUROC`), JSON keys, and repository-relative links verbatim.
   - Enforce strict scientific neutrality: report both strengths and failure modes for every evaluated model; never cherry-pick favorable subgroups or hide regressions.
   - Use semantic filenames (`reports/NN_<topic>.md`); never use `cycle*`, `tranche*`, `diag_*`, or `v*_final`.

3. **Update Permanent Knowledge & Governance Docs**
   - [docs/EXPERIMENTS.md](../../../docs/EXPERIMENTS.md): register completed JSON artifacts, benchmark scripts, and verbatim headline metrics.
   - [docs/PITFALLS.md](../../../docs/PITFALLS.md): record any newly discovered scientific or engineering failure mode, root cause, and its automated prevention gate.
   - [docs/decisions/README.md](../../../docs/decisions/README.md): for any significant architectural or methodological decision, add `docs/decisions/NNNN-<kebab-case-slug>.md` and register it in the ADR index.

4. **Run Full Gate 4 Automated Verification (`make check`)**
   - Execute:
     ```bash
     make check
     avbench leaderboard
     ```
   - Confirm `ruff check`, `ruff format --check`, `pytest -v`, and `python scripts/check_repo_hygiene.py` all pass with `0` violations (exit code `0`).

5. **Clean Commit & Storage Hygiene Verification**
   - Inspect `git status` to verify zero `*_ckpt.json`, `.local/`, personal paths, or opaque filenames are staged.
   - Confirm remote GPU storage (`lab-pro6000`) is cleaned below `< 45 GB / 250 GB`.
   - Write a concise English Git commit message and commit without `--no-verify`.

## Validation Checklist

- [ ] Every report figure matches `results/**/*.json` 100% verbatim.
- [ ] All Markdown links are repository-relative (zero `file://` URIs, personal paths, or links to `.local/`).
- [ ] `docs/EXPERIMENTS.md`, `docs/PITFALLS.md`, and `docs/decisions/README.md` (when applicable) updated.
- [ ] `make check` and `avbench leaderboard` exit `0`.
