# reports/AGENTS.md — Forensic Report Authoring Rules

Scoped rules for all forensic reports under `reports/` (inherits root [AGENTS.md](../AGENTS.md)).

- **Traditional Chinese (`繁體中文`)**: Write all narrative analysis in Traditional Chinese while keeping English technical terms, model names, metric symbols (`U1`–`U6`, `ms/img`, `J/img`, `ECE`, `AUROC`), JSON keys, and relative paths verbatim.
- **100% Verbatim JSON Verification**: Cross-check every reported number, sample count, and subgroup figure line-by-line against `results/**/*.json`. Never round from memory or cite unverified logs.
- **Strict Scientific Neutrality**: Present both strengths and failure modes of every evaluated model. Never cherry-pick favorable subgroups or hide regressions.
- **Relative Links & Zero Personal Paths**: Use strictly repository-relative Markdown links (e.g., `../results/vlm_trained/zwz_7b.json`). Never use `file://` URIs, personal paths, or links to gitignored `.local/`.
- **Semantic Naming Only**: Name reports `reports/NN_<semantic_topic>.md` (`00` for cross-paradigm synthesis). Never use `cycle*`, `tranche*`, `diag_*`, or `v*_final`.
- **Full Runbook**: Follow [avbench-report-and-closeout](../.agents/skills/avbench-report-and-closeout/SKILL.md) for Gate 4 closeout.
