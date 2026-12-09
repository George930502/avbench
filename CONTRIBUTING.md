# Contributing to `avbench`

Thank you for contributing to `avbench`! This repository serves both as a **scientific-neutral active-vision evaluation harness** (`U1`–`U6`) and as our shared research codebase for Phase 2 original methods.

---

## 1. Development Setup

```bash
git clone https://github.com/George930502/avbench.git
cd avbench
make setup          # installs locked dev env via `uv sync --frozen --extra dev` and wires `.githooks`
make check          # runs lint, format, py_compile, CPU-only import check, pytest, avbench check, hygiene
```

Optional extras in `pyproject.toml`:
- `uv sync --extra viz` — `matplotlib` for reproducing figures via `scripts/plot_phase1_figures.py --quantitative-only`
- `uv sync --extra profiling` — `nvidia-ml-py` for 50 Hz NVML power & quiescence profiling
- `uv sync --extra vlm` / `--extra dedicated` — GPU model evaluation dependencies

---

## 2. Adding a New Active-Vision Method or Adapter

`avbench` uses a **Refined Hybrid** layout under `src/avbench/`:
- `core/` — CPU-only invariants, metrics, profiling, schemas (zero `torch`/`transformers` top-level imports)
- `datasets/` — zero-leakage manifest loader and deterministic image transforms
- `protocol/` — `SixAxisEvaluator` (`U1`–`U6`) and `CheckpointRunner`
- `adapters/` — `ActiveVisionAdapter` ABC, `@register_adapter`, and `avbench.adapters` entry-point discovery
- `methods/` — reusable pure-CPU components (`methods/components/`) and Phase 2 method modules

### Minimal Adapter Skeleton

```python
from PIL import Image
from avbench import (
    ActiveVisionAdapter,
    AdapterOutput,
    InferenceSample,
    ProvenanceRecord,
    SupervisionTag,
    register_adapter,
)

@register_adapter("my_method")
class MyMethodAdapter(ActiveVisionAdapter):
    name = "my_method"
    paradigm = "phase2"
    provenance = ProvenanceRecord(
        name="my_method",
        tags=frozenset({SupervisionTag.ZERO_SHOT}),
    )

    def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
        # NEVER read gt_audit_only fields; return deterministic AdapterOutput.
        ...
```

External packages can also register adapters automatically via `pyproject.toml` entry points:

```toml
[project.entry-points."avbench.adapters"]
my_method = "my_pkg.adapter:MyMethodAdapter"
```

---

## 3. Non-Negotiable Repository Standards

1. **Semantic Filenames Only**: Use `eval_<subject>.py` ↔ `results/<group>/<subject>.json`. Never commit opaque version tags (`_v2`, `_v3`, `_final`, `_fixed`, `_sprint`, `cycle*`, `tranche*`, `diag_*`, `tmp_*`).
2. **Bilingual Documentation Split**:
   - **English**: code, tests, CLI, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `results/README.md`, `benchmarks/*/README.md`, and commits.
   - **Traditional Chinese (`繁體中文`)**: `docs/**/*.md` and `reports/*.md`.
3. **Personal vs. Shared Git Boundary**: Keep personal AI tool configs (`.agents/`, `.claude/`, `.cursor/`, `.windsurf/`, `AGENTS.md`, `CLAUDE.md`, `.local/`) local-only and gitignored. Never commit personal paths, hostnames, `file://` URIs, or files `> 1.0 MiB`.
4. **Scientific Invariants**: Every new method or evaluation script must pass `avbench.core.invariants` (Gates 1–4), `require_quiescent_u1=True` for official `U1` hardware claims (or `TIER1_FUNCTIONAL_ONLY` for functional-only runs), and verbatim JSON verification before updating reports.
5. **Pre-PR Gate**: Run `make check` and confirm `0` errors before opening a Pull Request. Never use `git commit --no-verify`.
