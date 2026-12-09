#!/usr/bin/env python3
"""Automated Repository Hygiene & Scientific Integrity Enforcer.

Checks all tracked repository files (via `git ls-files`, with a filesystem walk
fallback for temporary/non-git test directories) against permanent rules:
  1. Zero tracked gitignored files (`git ls-files -ci --exclude-standard` empty).
  2. Zero personal absolute paths, hostnames, or `file://` URIs in tracked text files.
  3. Zero broken relative Markdown links or links to gitignored personal/AI paths.
  4. Global `<= 1.0 MiB` (1,048,576 bytes) size cap on ALL tracked files.
  5. Permanent semantic filename enforcement (bans `_v2`/`_v3`/`_final`/`_fixed`/
     `_sprint`/`cycle*`/`tranche*`/`diag_*`/`tmp_*`/`wip_*`/`backup_*`).
  6. Zero internal development jargon in `reports/*.md` and `docs/**/*.md`
     (excluding immutable historical ADR records `0001..0005`).
  7. `results/**/*.json` integrity: valid JSON, zero `None`/`NaN`/`Inf`
     (strict `LEGACY_NULL_ALLOWED_JSONS` allowlist), zero `CONTENTION_DETECTED`
     in `hardware_profile_b1_e2e.u1_certification`, and zero forbidden GT metadata
     in `results/manifests/*.json` inference payloads.
  8. 100% disk-to-index synchronization for `results/README.md` and
     `docs/decisions/README.md`.

Exits 0 when clean, or 1 with exact `file:line` violations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from avbench.core.invariants import (
    LEGACY_NULL_ALLOWED_JSONS,
    MAX_RESULT_JSON_BYTES,
    U1Certification,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)

EXCLUDED_DIRS = frozenset(
    {
        ".local",
        ".agents",
        ".claude",
        ".cursor",
        ".windsurf",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "build",
        "dist",
        "assets",
        "checkpoints",
    }
)

TEXT_CHECK_EXTENSIONS = frozenset({".md", ".py", ".json", ".yml", ".yaml", ".toml", ".sh"})
TEXT_CHECK_FILENAMES = frozenset({"Makefile", "pre-commit"})

PERSONAL_PATH_SELF_EXEMPT = frozenset(
    {
        "scripts/check_repo_hygiene.py",
        "tests/test_repo_hygiene.py",
    }
)

# Generic personal path / workstation / URI pattern (zero hardcoded personal usernames)
PERSONAL_PATH_PATTERN = re.compile(
    r"(/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|file:///|C:\\{1,2}Users\\{1,2}|"
    r"~/active-vision-exp|\blab-pro6000\b|\bhmi-pro6000\b)",
    re.IGNORECASE,
)

# Semantic filename ban on tracked source, benchmark, result, report, script, and test files
SEMANTIC_NAME_CHECK_ROOTS = ("benchmarks/", "results/", "reports/", "scripts/", "src/", "tests/")
OPAQUE_NAME_PATTERN = re.compile(
    r"(^|/)(cycle\d+|tranche\w*|diag_\w*|tmp_|temp_|wip_|backup_)"
    r"|(_v\d+|_sprint|_final|_fixed)(?=\.[^/]+$|$)",
    re.IGNORECASE,
)

# Internal development jargon banned from reports/ and active docs/
INTERNAL_JARGON_PATTERN = re.compile(
    r"(\bTranche\s+1[ABC]\b|\bverifier-1[abc]\b|\bAUDIT2-P\d+\b|\bNEW-P0-\d+\b|"
    r"\bCharter\s+v[45]\.[01]\b)",
    re.IGNORECASE,
)
IMMUTABLE_HISTORICAL_ADRS = frozenset(
    {
        "docs/decisions/0001-problem-first-reset-over-cmsi.md",
        "docs/decisions/0002-six-axis-forensic-protocol.md",
        "docs/decisions/0003-avbench-hybrid-plugin-architecture.md",
        "docs/decisions/0004-coding-agent-harness-architecture.md",
        "docs/decisions/0005-shared-gpu-quiescence-and-yield-protocol.md",
    }
)

FORBIDDEN_PERSONAL_LINK_PREFIXES = (
    ".local/",
    ".agents/",
    ".claude/",
    ".cursor/",
    ".windsurf/",
)
FORBIDDEN_PERSONAL_LINK_NAMES = frozenset(
    {".local", ".agents", ".claude", ".cursor", ".windsurf", "AGENTS.md", "CLAUDE.md"}
)

MD_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True)
class HygieneViolation:
    rule: str
    rel_path: str
    line: int | None
    detail: str

    def format(self) -> str:
        loc = f"{self.rel_path}:{self.line}" if self.line is not None else self.rel_path
        return f"[{self.rule}] {loc}: {self.detail}"


def _is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS or name.startswith(".venv") or name.endswith(".egg-info")


def _is_git_repo(root: Path) -> bool:
    return (root / ".git").exists()


def _iter_repo_files(root: Path) -> list[Path]:
    if _is_git_repo(root):
        try:
            proc = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=str(root),
                check=True,
                capture_output=True,
            )
            entries = sorted({e.decode("utf-8", errors="replace") for e in proc.stdout.split(b"\0") if e})
            files = [root / rel for rel in entries if (root / rel).is_file()]
            return files
        except (OSError, subprocess.SubprocessError):
            pass

    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))
        for fname in sorted(filenames):
            if fname in (".DS_Store", "AGENTS.md", "CLAUDE.md"):
                continue
            files.append(Path(dirpath) / fname)
    return files


def _check_tracked_gitignored(root: Path) -> list[HygieneViolation]:
    if not _is_git_repo(root):
        return []
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-ci", "--exclude-standard"],
            cwd=str(root),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    violations: list[HygieneViolation] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if rel:
            violations.append(
                HygieneViolation(
                    "GITIGNORE_VIOLATION",
                    rel,
                    None,
                    "file is tracked by git despite matching .gitignore (untrack via `git rm --cached`)",
                )
            )
    return violations


def _check_ignored_source_files(root: Path) -> list[HygieneViolation]:
    """Ensure no Python source file under src/, tests/, scripts/, or benchmarks/ is swallowed by .gitignore."""
    if not _is_git_repo(root):
        return []
    candidates: list[str] = []
    for top in ("src", "tests", "scripts", "benchmarks"):
        base = root / top
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    candidates.append((Path(dirpath) / fname).relative_to(root).as_posix())
    if not candidates:
        return []
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            input="\n".join(candidates) + "\n",
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    violations: list[HygieneViolation] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if rel:
            violations.append(
                HygieneViolation(
                    "GITIGNORED_SOURCE",
                    rel,
                    None,
                    "Python source file is matched by .gitignore (anchor top-level data/artifact dirs with leading '/')",
                )
            )
    return violations


def _check_file_size(path: Path, rel_posix: str) -> list[HygieneViolation]:
    size = path.stat().st_size
    if size > MAX_RESULT_JSON_BYTES:
        return [
            HygieneViolation(
                "FILE_SIZE_LIMIT",
                rel_posix,
                None,
                f"tracked file size {size} bytes exceeds 1.0 MiB limit ({MAX_RESULT_JSON_BYTES} bytes)",
            )
        ]
    return []


def _check_personal_paths(path: Path, rel_posix: str) -> list[HygieneViolation]:
    if rel_posix in PERSONAL_PATH_SELF_EXEMPT:
        return []
    if path.suffix.lower() not in TEXT_CHECK_EXTENSIONS and path.name not in TEXT_CHECK_FILENAMES:
        return []

    violations: list[HygieneViolation] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [HygieneViolation("PERSONAL_PATH", rel_posix, None, f"unreadable file: {exc}")]

    for lineno, line in enumerate(text.splitlines(), start=1):
        match = PERSONAL_PATH_PATTERN.search(line)
        if match:
            violations.append(
                HygieneViolation(
                    "PERSONAL_PATH",
                    rel_posix,
                    lineno,
                    f"forbidden personal/local absolute path or hostname token '{match.group(0)}'",
                )
            )
    return violations


def _check_internal_jargon(path: Path, rel_posix: str) -> list[HygieneViolation]:
    if path.suffix.lower() != ".md":
        return []
    if not (rel_posix.startswith("reports/") or rel_posix.startswith("docs/")):
        return []
    if rel_posix in IMMUTABLE_HISTORICAL_ADRS:
        return []

    violations: list[HygieneViolation] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = INTERNAL_JARGON_PATTERN.search(line)
        if match:
            violations.append(
                HygieneViolation(
                    "INTERNAL_JARGON",
                    rel_posix,
                    lineno,
                    f"forbidden internal jargon '{match.group(0)}' in tracked documentation",
                )
            )
    return violations


def _clean_md_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        parts = target.split()
        target = parts[0] if parts else ""
    if "#" in target:
        target = target.split("#", 1)[0]
    return unquote(target).strip()


def _is_forbidden_link_target(resolved: Path, root: Path) -> str | None:
    try:
        rel_target = resolved.relative_to(root).as_posix()
    except ValueError:
        return None
    if resolved.name in FORBIDDEN_PERSONAL_LINK_NAMES or rel_target in FORBIDDEN_PERSONAL_LINK_NAMES:
        return f"forbidden link to gitignored personal/AI path '{rel_target}'"
    for prefix in FORBIDDEN_PERSONAL_LINK_PREFIXES:
        if rel_target.startswith(prefix):
            return f"forbidden link to gitignored personal/AI path '{rel_target}'"
    return None


def _check_markdown_links(path: Path, rel_posix: str, root: Path) -> list[HygieneViolation]:
    if path.suffix.lower() != ".md":
        return []

    violations: list[HygieneViolation] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [HygieneViolation("BROKEN_LINK", rel_posix, None, f"unreadable file: {exc}")]

    in_fence = False
    fence_char = ""
    fence_len = 0

    for lineno, line in enumerate(lines, start=1):
        fence_match = FENCE_PATTERN.match(line)
        if fence_match:
            token = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = token[0]
                fence_len = len(token)
            elif token[0] == fence_char and len(token) >= fence_len:
                in_fence = False
            continue

        if in_fence:
            continue

        cleaned_line = INLINE_CODE_PATTERN.sub("", line)
        for m in MD_LINK_PATTERN.finditer(cleaned_line):
            raw = m.group(1).strip()
            if not raw or raw.startswith(("#", "http://", "https://", "mailto:", "tel:", "data:")):
                continue
            target = _clean_md_target(raw)
            if not target:
                continue
            if target.startswith("/"):
                resolved = (root / target.lstrip("/")).resolve()
            else:
                resolved = (path.parent / target).resolve()
            forbidden_msg = _is_forbidden_link_target(resolved, root)
            if forbidden_msg is not None:
                violations.append(
                    HygieneViolation(
                        "FORBIDDEN_LINK",
                        rel_posix,
                        lineno,
                        f"{forbidden_msg} (link '{raw}')",
                    )
                )
                continue
            if not resolved.exists():
                violations.append(
                    HygieneViolation(
                        "BROKEN_LINK",
                        rel_posix,
                        lineno,
                        f"broken relative link target '{raw}' (resolved to '{target}')",
                    )
                )
    return violations


def _check_result_json(path: Path, rel_posix: str) -> list[HygieneViolation]:
    if not (rel_posix.startswith("results/") and path.suffix.lower() == ".json"):
        return []

    violations: list[HygieneViolation] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            data: Any = json.load(fh)
    except Exception as exc:
        violations.append(HygieneViolation("RESULT_JSON_PARSE", rel_posix, None, f"invalid JSON: {exc}"))
        return violations

    try:
        assert_no_null_or_nonfinite(data, path=rel_posix, allow_none=(path.name in LEGACY_NULL_ALLOWED_JSONS))
    except AssertionError as exc:
        violations.append(HygieneViolation("RESULT_JSON_FINITE", rel_posix, None, str(exc)))

    if isinstance(data, dict):
        hw = data.get("hardware_profile_b1_e2e")
        if isinstance(hw, dict) and hw.get("u1_certification") == U1Certification.CONTENTION_DETECTED.value:
            violations.append(
                HygieneViolation(
                    "CONTENTION_U1",
                    rel_posix,
                    None,
                    "hardware_profile_b1_e2e.u1_certification is CONTENTION_DETECTED",
                )
            )

        if rel_posix.startswith("results/manifests/") and isinstance(data.get("benchmarks"), dict):
            for bench_name, items in data["benchmarks"].items():
                if not isinstance(items, list):
                    continue
                for idx, item in enumerate(items):
                    if isinstance(item, dict) and isinstance(item.get("inference"), dict):
                        try:
                            assert_no_forbidden_metadata(item["inference"])
                        except AssertionError as exc:
                            violations.append(
                                HygieneViolation(
                                    "MANIFEST_LEAKAGE",
                                    rel_posix,
                                    None,
                                    f"{bench_name}[{idx}].inference: {exc}",
                                )
                            )
                            break

    return violations


def _check_semantic_naming(rel_posix: str) -> list[HygieneViolation]:
    if not rel_posix.startswith(SEMANTIC_NAME_CHECK_ROOTS):
        return []
    match = OPAQUE_NAME_PATTERN.search(rel_posix)
    if match:
        token = match.group(2) or match.group(3) or match.group(0)
        return [
            HygieneViolation(
                "OPAQUE_NAME",
                rel_posix,
                None,
                f"opaque version/legacy filename token '{token}' is disallowed",
            )
        ]
    return []


def _check_index_sync(root: Path, files: list[Path]) -> list[HygieneViolation]:
    violations: list[HygieneViolation] = []
    rel_set = [p.relative_to(root).as_posix() for p in files]

    results_readme = root / "results" / "README.md"
    if results_readme.is_file():
        text = results_readme.read_text(encoding="utf-8", errors="replace")
        for rel in rel_set:
            if rel.startswith("results/") and rel.endswith(".json"):
                short = rel.removeprefix("results/")
                if short not in text and Path(rel).name not in text:
                    violations.append(
                        HygieneViolation(
                            "INDEX_SYNC",
                            "results/README.md",
                            None,
                            f"artifact '{rel}' is missing from results/README.md",
                        )
                    )

    decisions_readme = root / "docs" / "decisions" / "README.md"
    if decisions_readme.is_file():
        text = decisions_readme.read_text(encoding="utf-8", errors="replace")
        for rel in rel_set:
            if rel.startswith("docs/decisions/") and rel.endswith(".md") and Path(rel).name != "README.md":
                fname = Path(rel).name
                if fname not in text:
                    violations.append(
                        HygieneViolation(
                            "INDEX_SYNC",
                            "docs/decisions/README.md",
                            None,
                            f"ADR '{rel}' is missing from docs/decisions/README.md",
                        )
                    )

    return violations


def check_repo_hygiene(root: str | Path) -> tuple[list[HygieneViolation], int]:
    """Run all repository hygiene checks across `root`. Returns `(violations, files_checked)`."""
    root_path = Path(root).resolve()
    files = _iter_repo_files(root_path)
    violations: list[HygieneViolation] = []

    violations.extend(_check_tracked_gitignored(root_path))
    violations.extend(_check_ignored_source_files(root_path))

    for path in files:
        rel_posix = path.relative_to(root_path).as_posix()
        violations.extend(_check_file_size(path, rel_posix))
        violations.extend(_check_semantic_naming(rel_posix))
        violations.extend(_check_personal_paths(path, rel_posix))
        violations.extend(_check_internal_jargon(path, rel_posix))
        violations.extend(_check_markdown_links(path, rel_posix, root_path))
        violations.extend(_check_result_json(path, rel_posix))

    violations.extend(_check_index_sync(root_path, files))

    return violations, len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repository hygiene and results integrity enforcer.")
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root directory to scan (default: current directory)",
    )
    args = parser.parse_args(argv)

    violations, files_checked = check_repo_hygiene(args.root)
    if violations:
        print(
            f"[FAIL] Repo hygiene check found {len(violations)} violation(s) across {files_checked} file(s):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v.format()}", file=sys.stderr)
        return 1

    print(f"[PASS] Repo hygiene clean: 0 violations across {files_checked} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
