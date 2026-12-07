# Contributing to `avbench`

Thank you for contributing to `avbench`! This guide explains how teammates add new active-vision adapters, develop Phase 2 original methods, and satisfy our automated scientific invariant and repository hygiene gates.

For full governance and repository standards, see [`docs/CHARTER.md`](docs/CHARTER.md) and [`docs/REPO_STANDARDS.md`](docs/REPO_STANDARDS.md).

---

## 1. Local Development Setup

```bash
uv sync --extra dev
make install-hooks
make check
```

`make install-hooks` installs [`scripts/hooks/git_pre_commit.sh`](scripts/hooks/git_pre_commit.sh) to `.git/hooks/pre-commit` so `ruff check` and `scripts/check_repo_hygiene.py` run automatically before every local commit.

Optional dependency groups in [`pyproject.toml`](pyproject.toml):
- `dev`: `pytest`, `ruff` (required for all contributors)
- `profiling`: `nvidia-ml-py` (for 50 Hz NVML GPU power profiling)
- `vlm`: `torch`, `transformers`, `accelerate`, `qwen-vl-utils`, `datasets`, `einops`, `tqdm`
- `dedicated`: `torch`, `torchvision`, `timm`, `scipy`, `tqdm`

Point `AVBENCH_DATA_ROOT` to your local dataset directory (defaults to `./data`):

```bash
export AVBENCH_DATA_ROOT=/path/to/your/datasets
```

---

## 2. Adding a New Active-Vision Adapter or Phase 2 Method

`avbench` uses a **Hybrid Core-by-Capability + Plugin-by-Paradigm** layout:

- **External / Baseline Adapters** go in `src/avbench/adapters/<method_name>.py`.
- **Phase 2 Original Methods** go in `src/avbench/methods/<method_name>/` (with a thin adapter wrapper registered via `@register_adapter`).

### Implementation Contract

1. Subclass `ActiveVisionAdapter` from `avbench.adapters.base` and register it with `@register_adapter("<method_name>")`.
2. Declare accurate `paradigm` and `provenance = ProvenanceRecord(name=..., tags=frozenset({...}))` using `SupervisionTag` (`ZERO_SHOT`, `SELF_SUPERVISED`, `IMAGE_LABEL`, or `GT_BBOX`).
3. Implement `predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput`:
   - Never read ground-truth answers, `target_objects`, or bounding boxes at inference time.
   - Populate `step_traces` (`StepTrace`) for multi-step policies so `U3`, `U4`, and `U5` metrics are computed automatically.
   - Ensure any stopping or multi-step policy passes `assert_strict_causality` from `avbench.core.invariants`.
4. Add unit tests in `tests/` (core tests must run on CPU without requiring GPU weights or external network calls).
5. Save sanitized benchmark outputs (`<= 1 MB`, zero `NaN`/`Inf`, zero personal paths) under `results/<paradigm>/<method_name>.json` and register them in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## 3. Mandatory Verification Workflow

Before opening a pull request or closing a milestone, run:

```bash
make check
```

This executes all four mandatory checks (mirrored in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

1. `make lint` — `ruff check src tests scripts`
2. `make format-check` — `ruff format --check src tests scripts`
3. `make test` — `pytest -v`
4. `make check-hygiene` — `python scripts/check_repo_hygiene.py`

If you modify or add any runner under `benchmarks/`, also verify syntax compilation:

```bash
python3 -m py_compile benchmarks/phase1/**/*.py
```

---

## 4. Repository Rules & Naming Conventions

- **Semantic Naming Only**: Never use opaque version/cycle prefixes in tracked filenames (`cycle*`, `tranche*`, `diag_2_5_*`, `tmp_*`, `temp_*`, `v2_final`). Name files by paradigm, model, or capability (e.g., `results/vlm_trained/zwz_7b.json`, `docs/decisions/0004-my-decision.md`).
- **Zero Personal Paths**: Never hardcode machine-local absolute home paths (macOS, Linux, or Windows user directories) in any tracked file. Always use `$AVBENCH_DATA_ROOT` or repository-relative paths.
- **Repository-Relative Markdown Links**: Never use `file://` URI schemes in tracked Markdown files. Every relative Markdown link must resolve to an existing file in the repository.
- **Bilingual Documentation Split**:
  - **English**: `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `AGENTS.md`, source code, docstrings, CLI output, and Git commit messages.
  - **Traditional Chinese**: Research reports (`reports/`) and governance/knowledge docs (`docs/`).
- **Permanent Knowledge Recording**:
  - Record major architectural or research-direction decisions as an ADR in [`docs/decisions/`](docs/decisions/README.md).
  - Record any subtle experimental bug or methodological trap (and its automated prevention gate) in [`docs/PITFALLS.md`](docs/PITFALLS.md).
  - Update [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) whenever new verified `results/**/*.json` artifacts are added.

---

## 5. HDRC 4-Gate Review Cadence

All major research and engineering milestones follow the 4-Gate cadence defined in [`docs/CHARTER.md`](docs/CHARTER.md):

- **Gate 1 (Plan & Invariants)**: Define the problem, controls, and required `avbench.core.invariants` assertions before running GPU experiments.
- **Gate 2 (Independent Verification)**: Verify `results/**/*.json` verbatim against raw logs, invariant checks, and zero-leakage controls.
- **Gate 3 (Scientific Review)**: Review neutral empirical findings (both verified strengths and failure modes) before committing to new design directions.
- **Gate 4 (Tech-Debt & Hygiene Closeout)**: Run `make check`, update `docs/EXPERIMENTS.md`, `docs/PITFALLS.md`, ADRs, and `CHANGELOG.md`, and confirm zero leftover temporary or personal files.

---

## 6. Coding Agent Harness (`AGENTS.md`, Skills & Deterministic Hooks)

Contributors using AI coding assistants (Antigravity / Gemini or cross-tool agents) benefit from the repository's 4-layer harness (documented in [ADR-0004](docs/decisions/0004-coding-agent-harness-architecture.md)):

- **Hierarchical `AGENTS.md`**: Root [`AGENTS.md`](AGENTS.md) defines global hard constraints and verification commands, while [`src/avbench/AGENTS.md`](src/avbench/AGENTS.md), [`benchmarks/AGENTS.md`](benchmarks/AGENTS.md), and [`reports/AGENTS.md`](reports/AGENTS.md) scope module-specific rules.
- **3 Progressive-Disclosure Skills**: On-demand workflows in `.agents/skills/avbench-*/SKILL.md`:
  - [`avbench-new-method`](.agents/skills/avbench-new-method/SKILL.md) (adapter/method implementation + TDD + 4 invariants)
  - [`avbench-gpu-experiment`](.agents/skills/avbench-gpu-experiment/SKILL.md) (Gate 1 approval, `HF_HOME`, `flock`, checkpointing, NVML, Gate 3 review)
  - [`avbench-report-and-closeout`](.agents/skills/avbench-report-and-closeout/SKILL.md) (verbatim JSON auditing + Gate 4 closeout)
- **Deterministic Hooks ([`.agents/hooks.json`](.agents/hooks.json))**: Automatically enforces `PreToolUse` safety guards (`scripts/hooks/pre_tool_guard.py`) and a `Stop` verification gate (`scripts/hooks/stop_verify_gate.py`) running `ruff`, `pytest`, and repository hygiene checks whenever files are modified. Local Git commits are guarded identically via `make install-hooks`.
