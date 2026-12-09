"""Backwards-compatible re-export shim for `avbench.datasets` (deprecated import path)."""

from __future__ import annotations

from avbench.datasets import (
    DEFAULT_MANIFEST_PATH,
    BenchmarkManifest,
    apply_counterfactual_mask,
    apply_retokenization_upsample,
    apply_vertical_shift,
    load_benchmark_manifest,
    resolve_data_root,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "BenchmarkManifest",
    "apply_counterfactual_mask",
    "apply_retokenization_upsample",
    "apply_vertical_shift",
    "load_benchmark_manifest",
    "resolve_data_root",
]
