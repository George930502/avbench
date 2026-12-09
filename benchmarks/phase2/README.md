# Phase 2 Causal Disentanglement, Closure & Parity Runners (`benchmarks/phase2/`)

This directory contains the reproducible Phase 2 manifest builder and evaluation runners. All reusable CPU-only geometry, entity-parsing, carrier, balancing, and calibration primitives live in [`src/avbench/methods/components/`](../../src/avbench/methods/components/) and are unit-tested on CPU via `pytest`.

---

## Environment Setup

```bash
export AVBENCH_DATA_ROOT=/path/to/avbench_data
export AVBENCH_THIRD_PARTY_ROOT=/path/to/third_party   # required for SEAL / aViT parity waves
export HF_HOME="${AVBENCH_DATA_ROOT}/hf_cache"
```

All GPU waves enforce [`ADR-0005`](../../docs/decisions/0005-shared-gpu-quiescence-and-yield-protocol.md) NVML quiescence (`--wave check_quiescence`) and Yield-on-Arrival (`exit 75`) with resumable JSONL checkpoints under `checkpoints/` (gitignored).

---

## Runner Index

| Script | Output Artifact | Waves / Usage |
| :--- | :--- | :--- |
| [`build_balanced_vlm_manifest.py`](./build_balanced_vlm_manifest.py) | [`results/manifests/vlm_balanced_canonical.json`](../../results/manifests/vlm_balanced_canonical.json) | Builds the deduplicated, 4-cycle balanced, GDINO-verified canonical VLM manifest from `vlm_phase1_frozen.json` and HF `lmms-lab/POPE`. |
| [`eval_causal_disentanglement.py`](./eval_causal_disentanglement.py) | [`results/phase2/causal_disentanglement.json`](../../results/phase2/causal_disentanglement.json) | `--wave {check_quiescence,qwen,zwz_swap,llava,merge,all}` — 3-backbone zero-training probes (`P1a`–`P3b`). |
| [`eval_causal_closure.py`](./eval_causal_closure.py) | [`results/phase2/causal_closure.json`](../../results/phase2/causal_closure.json) | `--wave {check_quiescence,qwen_e1_e4,zwz_p1d_v3,llava_e1_e4,merge,all}` — First-principles causal closure (`E1`–`E5`) on `vlm_balanced_canonical.json`. |
| [`eval_phase1_parity.py`](./eval_phase1_parity.py) | [`results/phase2/phase1_parity_verification.json`](../../results/phase2/phase1_parity_verification.json) | `--wave {check_quiescence,parity_deepeyes,parity_seal,parity_avit,merge,all}` — Functional parity verification (`TIER1_FUNCTIONAL_ONLY`; run `parity_seal` in `.venv_seal`). |

See [Report 04](../../reports/04_causal_disentanglement_and_parity_audit.md) for the complete forensic analysis of all Phase 2 artifacts.
