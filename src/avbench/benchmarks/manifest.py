"""Backwards-compatible re-export shim for `avbench.datasets.manifest`."""

from __future__ import annotations

from avbench.datasets.manifest import (
    DEFAULT_MANIFEST_PATH,
    BenchmarkManifest,
    load_benchmark_manifest,
    resolve_data_root,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "BenchmarkManifest",
    "load_benchmark_manifest",
    "resolve_data_root",
]
