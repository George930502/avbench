# benchmarks/AGENTS.md — Benchmark Runner Rules

Scoped rules for all evaluation scripts under `benchmarks/` (inherits root [AGENTS.md](../AGENTS.md)).

- **Portable Paths Only**: Resolve all datasets strictly via `$AVBENCH_DATA_ROOT` (default `./data`). Never hardcode personal or server home paths.
- **Mandatory 4 Invariant Gates**: Import and enforce [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) before writing any citable result JSON (`<= 1.0 MB`, zero `NaN`/`Inf`/`None`).
- **10-Image Smoke Check & Checkpointing**: Run a 10-image timing smoke check first (extrapolated wall-clock `<= 120 min`). Save per-stage crash-proof checkpoints to `*_ckpt.json` (gitignored) and delete them after the final verified JSON is written.
- **Hardware & VLM Completeness**: Measure real `B=1` E2E wall-clock `ms/img` & 50 Hz NVML `J/img` with `includes_cpu_crop_and_io=True`. Always report `Fixed-T`, exact chance floor, Blind language-prior baseline, and independent `no-CoT` single-token calibration for VLMs.
- **Preserve Phase 1 Inner Loops**: Never refactor verified numerical/GPU inner loops under `benchmarks/phase1/`; keep Phase 1 results 100% reproducible.
- **Full Runbook**: Follow [avbench-gpu-experiment](../.agents/skills/avbench-gpu-experiment/SKILL.md) before any GPU run.
