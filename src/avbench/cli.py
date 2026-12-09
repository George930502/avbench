"""Zero-extra-dependency CLI for `avbench` (`info`, `check`, `leaderboard`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from avbench import __version__ as VERSION
from avbench.adapters.base import discover_entry_point_adapters, list_adapters
from avbench.core.invariants import (
    LEGACY_NULL_ALLOWED_JSONS,
    MAX_RESULT_JSON_BYTES,
    U1Certification,
    assert_no_null_or_nonfinite,
)
from avbench.datasets.manifest import resolve_data_root


def _iter_result_jsons(results_dir: Path, *, include_manifests: bool = False) -> list[Path]:
    if not results_dir.is_dir():
        return []
    files = sorted(results_dir.rglob("*.json"))
    if not include_manifests:
        files = [p for p in files if "manifests" not in p.parts]
    return files


def _extract_hw_field(data: dict[str, Any], key: str) -> str:
    hw = data.get("hardware_profile_b1_e2e")
    if isinstance(hw, dict) and key in hw and isinstance(hw[key], (int, float)):
        return f"{float(hw[key]):.2f}"
    return "-"


def _extract_summary_note(data: dict[str, Any]) -> str:
    if "u2_accuracy" in data and isinstance(data["u2_accuracy"], dict):
        m = data["u2_accuracy"].get("metrics", {})
        if isinstance(m, dict) and "accuracy" in m:
            return f"acc={float(m['accuracy']) * 100:.1f}%"
    if "chance_floor" in data and isinstance(data["chance_floor"], (int, float)):
        cf = float(data["chance_floor"])
        # Phase 2 JSONs store fractional chance_floor (0.25 / 0.5); Phase 1 dedicated JSONs store percent (0.1% / 0.667% / 35.995%)
        cf_pct = cf * 100.0 if cf in (0.25, 0.5) else cf
        return f"chance={cf_pct:.2f}%" if cf_pct < 1.0 else f"chance={cf_pct:.1f}%"
    if "backbones" in data and isinstance(data["backbones"], dict):
        return f"backbones={len(data['backbones'])}"
    if "configurations" in data and isinstance(data["configurations"], (dict, list)):
        return f"configs={len(data['configurations'])}"
    return f"keys={len(data)}"


def _cmd_info(args: argparse.Namespace) -> int:
    discover_entry_point_adapters()
    results_dir = Path(args.results_dir)
    result_files = _iter_result_jsons(results_dir, include_manifests=False)
    manifest_files = (
        [p for p in sorted(results_dir.rglob("*.json")) if "manifests" in p.parts] if results_dir.is_dir() else []
    )

    print(f"avbench v{VERSION}")
    print(f"  data_root       : {resolve_data_root()}")
    print(f"  results_dir     : {results_dir}")
    print(f"  result_jsons    : {len(result_files)}")
    print(f"  manifest_jsons  : {len(manifest_files)}")
    print(f"  adapters        : {list_adapters() or ['(none registered)']}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"[ERROR] Results directory not found: {results_dir}", file=sys.stderr)
        return 1

    files = _iter_result_jsons(results_dir, include_manifests=True)
    failures: list[str] = []

    for path in files:
        size = path.stat().st_size
        if size > MAX_RESULT_JSON_BYTES:
            failures.append(f"{path}: size {size} bytes exceeds 1.0 MB limit ({MAX_RESULT_JSON_BYTES})")
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            failures.append(f"{path}: invalid JSON ({exc})")
            continue
        try:
            assert_no_null_or_nonfinite(data, path=str(path), allow_none=(path.name in LEGACY_NULL_ALLOWED_JSONS))
        except AssertionError as exc:
            failures.append(f"{path}: {exc}")

    if failures:
        print(f"[FAIL] {len(failures)} integrity issue(s) across {len(files)} JSON file(s):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"[PASS] Verified {len(files)} JSON file(s) in {results_dir} (valid JSON, finite, <= 1.0 MB).")
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    files = _iter_result_jsons(results_dir, include_manifests=False)
    if not files:
        print(f"No result JSON files found under {results_dir}.")
        return 0

    rows: list[tuple[str, str, str, str, str, str]] = []
    for path in files:
        rel = path.relative_to(results_dir)
        paradigm = rel.parts[0] if len(rel.parts) > 1 else "root"
        artifact = path.stem
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            assert_no_null_or_nonfinite(data, allow_none=(path.name in LEGACY_NULL_ALLOWED_JSONS))
            hw = data.get("hardware_profile_b1_e2e")
            hw_cert = hw.get("u1_certification") if isinstance(hw, dict) else None
            top_cert = data.get("u1_certification")
            if hw_cert == U1Certification.CONTENTION_DETECTED.value:
                status = "UNVERIFIED-U1"
                ms_img = "CONTAM"
                j_img = "CONTAM"
            elif not isinstance(hw, dict) and top_cert == U1Certification.TIER1_FUNCTIONAL_ONLY.value:
                status = "TIER1"
                ms_img = "-"
                j_img = "-"
            elif isinstance(hw, dict) and hw_cert == U1Certification.QUIESCENT_CERTIFIED.value:
                status = "PASS"
                ms_img = _extract_hw_field(data, "ms_per_image")
                j_img = _extract_hw_field(data, "joules_per_image")
            elif isinstance(hw, dict):
                status = "LEGACY"
                ms_img = _extract_hw_field(data, "ms_per_image")
                j_img = _extract_hw_field(data, "joules_per_image")
            else:
                status = "LEGACY"
                ms_img = "-"
                j_img = "-"
            summary = _extract_summary_note(data)
        except Exception:
            status = "INVALID"
            ms_img = "-"
            j_img = "-"
            summary = "parse/integrity error"
        rows.append((paradigm, artifact, status, ms_img, j_img, summary))

    headers = ("Paradigm", "Artifact", "Gate", "B=1 ms/img", "B=1 J/img", "Summary")
    if args.format == "markdown":
        print(f"| {' | '.join(headers)} |")
        print(f"| {' | '.join(['---'] * len(headers))} |")
        for row in rows:
            print(f"| {' | '.join(row)} |")
    else:
        widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        print(sep)
        print("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        print(sep)
        for row in rows:
            print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        print(sep)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avbench",
        description="avbench: Scientific-Neutral Six-Axis Active-Vision Evaluation Harness CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Display package version, environment, and artifact counts")
    p_info.add_argument("--results-dir", default="results", help="Path to results directory (default: results)")
    p_info.set_defaults(func=_cmd_info)

    p_check = sub.add_parser("check", help="Verify all results/**/*.json for validity, finiteness, and size")
    p_check.add_argument("--results-dir", default="results", help="Path to results directory (default: results)")
    p_check.set_defaults(func=_cmd_check)

    p_lb = sub.add_parser("leaderboard", help="Print a summary table directly from results/**/*.json")
    p_lb.add_argument("--results-dir", default="results", help="Path to results directory (default: results)")
    p_lb.add_argument("--format", choices=("markdown", "ascii"), default="markdown", help="Table output format")
    p_lb.set_defaults(func=_cmd_leaderboard)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
