# AGENTS.md — AI Coding Agent Guide for `avbench`

`avbench` (`003-Human-Vision-Research`) is a scientifically neutral, six-axis (`U1`–`U6`) forensic benchmark and extensible evaluation harness for active-vision foundation models.

## 1. Hard Constraints ("Never" List & Anti-Rationalization)

- **Never claim done unless `make check` exits `0`** (`ruff check`, `ruff format --check`, `pytest -v`, `check_repo_hygiene.py`).
- **Never silence/skip tests, suppress lint rules, or bypass hooks** (`git commit --no-verify` / `-n` is forbidden).
- **Never leak GT metadata into inference** (`target_objects`, `bboxes`, `bboxes_xywh`, `gt_mask`, `label`) or write personal home paths / `file://` URIs in tracked files.
- **Never run GPU jobs or download large weights before HDRC Gate 1 approval** (register in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) first).
- **Never auto-advance past HDRC Gate 3** — pause after every experiment to review raw JSON metrics with the user.
- **Never create tracked filenames with opaque tags** (`cycle*`, `tranche*`, `diag_*`, `tmp_*`, `v*_final`). Follow [docs/REPO_STANDARDS.md](docs/REPO_STANDARDS.md).
- **Never violate the bilingual split**: English for code, tests, CLI, `AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and commits; Traditional Chinese (`繁體中文`) for `reports/*.md` and `docs/**/*.md` (keep technical terms, model names, metric symbols, and JSON keys verbatim).
- **Anti-rationalization**: "It's a small doc edit", "tests take a few seconds", or "I'll fix it next turn" are never valid exemptions. Run `make check` and obey all 4 invariant gates in [src/avbench/core/invariants.py](src/avbench/core/invariants.py) every time.

## 2. Exact Verification Commands

```bash
make check           # Full gate: ruff check + ruff format --check + pytest -v + repo hygiene
make install-hooks   # Install deterministic Git pre-commit hook (.git/hooks/pre-commit)
avbench leaderboard  # Verify sanitized results/**/*.json render cleanly
```

## 3. Preferred vs. Avoid Micro-Patterns

| Area | Preferred | Avoid |
| :--- | :--- | :--- |
| **Dataset Paths** | `os.environ.get("AVBENCH_DATA_ROOT", "./data")` | Hardcoded personal or server absolute paths |
| **Markdown Links** | Repository-relative `[CHARTER.md](docs/CHARTER.md)` | `file://` URIs or links to gitignored `.local/` |
| **New Methods / Evals** | `ActiveVisionAdapter` + `@register_adapter` + `avbench.core.invariants` | Copy-pasted standalone scripts bypassing the 4 invariant gates |

## 4. Progressive-Disclosure Index

- **Governance & Knowledge (繁體中文)**:
  - [docs/CHARTER.md](docs/CHARTER.md) — Research Constitution (`v5.0`), `U1`–`U6` axes, HDRC 4-Gate cadence, Pillar 6.
  - [docs/REPO_STANDARDS.md](docs/REPO_STANDARDS.md) — Hybrid layout, semantic naming, `.gitignore` boundary, Gate 4 checklist.
  - [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Experiment ledger & verified Phase 1 artifacts.
  - [docs/PITFALLS.md](docs/PITFALLS.md) — Historical bugs (`P01`–`P09`) & automated prevention gates.
  - [docs/decisions/README.md](docs/decisions/README.md) — Architecture Decision Records (`ADR-0001`..`0004`).
- **Scoped Subdirectory Rules**:
  - [src/avbench/AGENTS.md](src/avbench/AGENTS.md) — Core library & Phase 2 plugin rules (zero top-level GPU deps, TDD, invariants).
  - [benchmarks/AGENTS.md](benchmarks/AGENTS.md) — Benchmark runner rules (`$AVBENCH_DATA_ROOT`, 10-img smoke check, checkpointing, NVML).
  - [reports/AGENTS.md](reports/AGENTS.md) — Traditional Chinese forensic reporting & verbatim JSON verification rules.
- **On-Demand Runbook Skills**:
  - [avbench-new-method](.agents/skills/avbench-new-method/SKILL.md) — Implementing a new `ActiveVisionAdapter` or Phase 2 method with TDD + 4 gates.
  - [avbench-gpu-experiment](.agents/skills/avbench-gpu-experiment/SKILL.md) — Remote GPU execution (`flock`, `HF_HOME`, 50 Hz NVML, cache hygiene, Gate 3 stop).
  - [avbench-report-and-closeout](.agents/skills/avbench-report-and-closeout/SKILL.md) — Forensic report authoring & Gate 4 tech-debt closeout.
- **Deterministic Hooks**: [.agents/hooks.json](.agents/hooks.json) (`PreToolUse` safety guard + `Stop` verification loop).
