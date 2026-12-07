---
name: avbench-gpu-experiment
description: Executes remote GPU active-vision benchmarks (such as on lab-pro6000) under HDRC Gate 1-3 discipline, exclusive GPU locking, NVML profiling, crash-proof checkpointing, and NVMe cache hygiene. Use before launching any GPU evaluation job or downloading large model weights.
---

# Runbook: Remote GPU Experiment Execution (`lab-pro6000` / GPU Nodes)

Follow this workflow for every GPU evaluation or weight download.

## Steps

1. **HDRC Gate 1 Pre-Registration & User Approval (Hard Prerequisite)**
   - Register the hypothesis, model/dataset scope, and expected metrics in [docs/EXPERIMENTS.md](../../../docs/EXPERIMENTS.md).
   - Obtain explicit user approval **before** launching any GPU job or downloading model weights.

2. **Configure Portable Paths & `HF_HOME` Safely**
   - Export `$AVBENCH_DATA_ROOT` pointing to the dataset root (never hardcode personal/server home paths inside tracked scripts).
   - Set `HF_HOME` once via environment variable. **Never pass `cache_dir=os.environ["HF_HOME"]`** to HuggingFace `from_pretrained(...)` (causes double-nested cache duplication and silent NVMe exhaustion).

3. **Acquire Exclusive GPU Lock (`flock .gpu.lock`)**
   - Wrap every GPU command with `flock .gpu.lock <cmd>` so concurrent jobs cannot cause OOM or contaminate 50 Hz NVML energy/latency readings.

4. **Run Mandatory 10-Image Timing Smoke Check**
   - Execute a 10-image dry run first and verify:
     - All 4 invariant gates in [src/avbench/core/invariants.py](../../../src/avbench/core/invariants.py) execute without error.
     - Extrapolated full-run wall-clock time is `<= 120 min` (if higher, stop and report to the user before running full scale).

5. **Execute Full Run with Per-Stage Crash-Proof Checkpointing**
   - Flush intermediate results per stage to `*_ckpt.json` (gitignored) so crashes or timeouts never lose completed stages.
   - Measure real `B=1` E2E wall-clock `ms/img` and 50 Hz NVML `J/img` with `includes_cpu_crop_and_io=True`.
   - For VLMs, include `Fixed-T`, exact chance floor, Blind language-prior baseline, and an independent `no-CoT` single-token calibration pass (zero CoT logit artifacts).
   - After writing and verifying the final sanitized JSON (`<= 1.0 MB`, zero `NaN`/`Inf`/`None`, zero personal paths) under `results/<paradigm>/<model>.json`, delete temporary `*_ckpt.json` files.

6. **Sequential HF Cache Cleanup (NVMe `< 45 GB / 250 GB`)**
   - Immediately after verifying each 16–28 GB VLM result JSON on disk, remove that model's HuggingFace weight cache (`du -sh` check) to keep remote workspace `< 45 GB / 250 GB` (resting `< 20 GB`).

7. **HDRC Gate 3 Hard Stop (Mandatory Pause)**
   - **STOP immediately** once raw JSON metrics are verified and synced.
   - Present raw verbatim JSON numbers (strengths and failure modes) to the user for joint scientific review. Never auto-advance to the next experiment or write conclusions without user sign-off.

## Validation Checklist

- [ ] Gate 1 approved in `docs/EXPERIMENTS.md` prior to execution.
- [ ] `HF_HOME` set without `cache_dir=HF_HOME`; wrapped in `flock .gpu.lock`.
- [ ] 10-image smoke check `<= 120 min`; `*_ckpt.json` cleaned after verified final write.
- [ ] `B=1` E2E `ms/img` + 50 Hz NVML `J/img` (`includes_cpu_crop_and_io=True`) + VLM `no-CoT` calibration recorded.
- [ ] Remote NVMe usage verified `< 45 GB / 250 GB`; paused cleanly at Gate 3.
