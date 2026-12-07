#!/usr/bin/env python3
"""Automated Gate 4 Repository Hygiene & Integrity Enforcer.

Checks all non-ignored repository files (including tracked `.agents/hooks.json`
and `.agents/skills/avbench-*/`, while excluding `.local/`,
`.agents/skills/s2-literature-pipeline/`, `.agents/rules/`, `.git/`,
`.venv*/`, `__pycache__/`) against five automated rules:
  1. Zero personal absolute paths (`/Users/`, `/home/george`, `file:///`, `C:\\Users\\`)
     in `.md`, `.py`, `.json`, `.yml`, `.yaml`, `.toml`, and `Makefile`.
  2. Zero broken or forbidden relative Markdown links `[...](...)` in all `.md` files
     (ignoring external URLs, `mailto:`, `#anchors`, and fenced/inline code; allowing
     tracked `.agents/hooks.json` & `.agents/skills/avbench-*/`, while forbidding links
     to `.local/` or personal `.agents/` paths).
  3. Verified `results/**/*.json` integrity: valid JSON, zero `None`/`NaN`/`Inf`
     via `assert_no_null_or_nonfinite`, and file size <= 1.0 MB (1,048,576 bytes).
  4. Semantic naming enforcement: rejects legacy opaque filenames matching
     `(^|/)(cycle\\d+|tranche\\d+|diag_\\d+_\\d+|tmp_|temp_)` outside `.local/`.
  5. Antigravity `.agents/hooks.json` integrity (when present): valid JSON object and
     every referenced `../scripts/hooks/...` script exists on disk.

Exits 0 with a summary when clean, or 1 with exact `file:line` violations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

try:
    from avbench.core.invariants import assert_no_null_or_nonfinite
except ImportError:  # pragma: no cover - fallback when invoked without editable install

    def assert_no_null_or_nonfinite(obj: Any, path: str = "root", *, allow_none: bool = False) -> None:
        if obj is None:
            if not allow_none:
                raise AssertionError(f"NULL METRIC VIOLATION at '{path}': value is None.")
            return
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                raise AssertionError(f"NON-FINITE METRIC VIOLATION at '{path}': value is {obj}.")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                assert_no_null_or_nonfinite(v, f"{path}.{k}", allow_none=allow_none)
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                assert_no_null_or_nonfinite(v, f"{path}[{idx}]", allow_none=allow_none)


MAX_RESULT_JSON_BYTES = 1_048_576  # 1.0 MB

EXCLUDED_DIRS = frozenset(
    {
        ".local",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "build",
        "dist",
    }
)

TEXT_CHECK_EXTENSIONS = frozenset({".md", ".py", ".json", ".yml", ".yaml", ".toml"})
TEXT_CHECK_FILENAMES = frozenset({"Makefile"})

# Files that legitimately contain the regex pattern literals for Rule 1
PERSONAL_PATH_SELF_EXEMPT = frozenset(
    {
        "scripts/check_repo_hygiene.py",
        "tests/test_repo_hygiene.py",
    }
)

PERSONAL_PATH_PATTERN = re.compile(
    r"(/Users/|/home/george|file:///|C:\\{1,2}Users\\{1,2})",
    re.IGNORECASE,
)

LEGACY_NAME_PATTERN = re.compile(
    r"(^|/)(cycle\d+|tranche\d+|diag_\d+_\d+|tmp_|temp_)",
    re.IGNORECASE,
)

# Matches standard markdown links [text](target) and image links ![alt](target)
MD_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")
HOOK_SCRIPT_REF_PATTERN = re.compile(r"\.\./scripts/hooks/[A-Za-z0-9_.-]+")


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


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))

        if rel_dir == ".agents":
            dirnames[:] = [d for d in dirnames if d == "skills"]
            filenames = [f for f in filenames if f == "hooks.json"]
        elif rel_dir == ".agents/skills":
            dirnames[:] = [d for d in dirnames if d.startswith("avbench-")]
            filenames = []

        for fname in sorted(filenames):
            if fname == ".DS_Store":
                continue
            files.append(Path(dirpath) / fname)
    return files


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
                    f"forbidden personal/local absolute path token '{match.group(0)}'",
                )
            )
    return violations


def _clean_md_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        # Strip optional title after whitespace, e.g., `path/to/file.md "Title"`
        parts = target.split()
        target = parts[0] if parts else ""
    # Strip anchor fragment
    if "#" in target:
        target = target.split("#", 1)[0]
    return unquote(target).strip()


def _is_forbidden_link_target(resolved: Path, root: Path) -> str | None:
    try:
        rel_target = resolved.relative_to(root).as_posix()
    except ValueError:
        return None
    if rel_target == ".local" or rel_target.startswith(".local/"):
        return f"forbidden link to gitignored local path '{rel_target}'"
    if rel_target == ".agents" or rel_target.startswith(".agents/"):
        if rel_target == ".agents/hooks.json" or rel_target.startswith(".agents/skills/avbench-"):
            return None
        return f"forbidden link to gitignored personal agent path '{rel_target}'"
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

        # Strip inline code spans before scanning for markdown links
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
    size = path.stat().st_size
    if size > MAX_RESULT_JSON_BYTES:
        violations.append(
            HygieneViolation(
                "RESULT_JSON_SIZE",
                rel_posix,
                None,
                f"file size {size} bytes exceeds 1.0 MB limit ({MAX_RESULT_JSON_BYTES} bytes)",
            )
        )

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        violations.append(HygieneViolation("RESULT_JSON_PARSE", rel_posix, None, f"invalid JSON: {exc}"))
        return violations

    try:
        assert_no_null_or_nonfinite(data, path=rel_posix, allow_none=True)
    except AssertionError as exc:
        violations.append(HygieneViolation("RESULT_JSON_FINITE", rel_posix, None, str(exc)))

    return violations


def _check_semantic_naming(rel_posix: str) -> list[HygieneViolation]:
    match = LEGACY_NAME_PATTERN.search(rel_posix)
    if match:
        return [
            HygieneViolation(
                "LEGACY_NAME",
                rel_posix,
                None,
                f"legacy opaque filename pattern '{match.group(2)}' is disallowed outside .local/",
            )
        ]
    return []


def _extract_hook_commands(obj: Any) -> list[str]:
    commands: list[str] = []
    if isinstance(obj, dict):
        cmd = obj.get("command")
        if isinstance(cmd, str):
            commands.append(cmd)
        for value in obj.values():
            commands.extend(_extract_hook_commands(value))
    elif isinstance(obj, list):
        for item in obj:
            commands.extend(_extract_hook_commands(item))
    return commands


def _check_hooks_json(root: Path) -> list[HygieneViolation]:
    hooks_path = root / ".agents" / "hooks.json"
    if not hooks_path.is_file():
        return []

    rel_posix = ".agents/hooks.json"
    try:
        data = json.loads(hooks_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [HygieneViolation("HOOKS_CONFIG", rel_posix, None, f"invalid JSON: {exc}")]

    if not isinstance(data, dict):
        return [HygieneViolation("HOOKS_CONFIG", rel_posix, None, "top-level hooks.json value must be a JSON object")]

    violations: list[HygieneViolation] = []
    seen_refs: set[str] = set()
    for cmd in _extract_hook_commands(data):
        for ref in HOOK_SCRIPT_REF_PATTERN.findall(cmd):
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            resolved = (hooks_path.parent / ref).resolve()
            if not resolved.is_file():
                violations.append(
                    HygieneViolation(
                        "HOOKS_CONFIG",
                        rel_posix,
                        None,
                        f"referenced hook script '{ref}' does not exist on disk",
                    )
                )
    return violations


def check_repo_hygiene(root: str | Path) -> tuple[list[HygieneViolation], int]:
    """Run all Gate 4 hygiene checks across `root`. Returns `(violations, files_checked)`."""
    root_path = Path(root).resolve()
    files = _iter_repo_files(root_path)
    violations: list[HygieneViolation] = []

    for path in files:
        rel_posix = path.relative_to(root_path).as_posix()
        violations.extend(_check_semantic_naming(rel_posix))
        violations.extend(_check_personal_paths(path, rel_posix))
        violations.extend(_check_markdown_links(path, rel_posix, root_path))
        violations.extend(_check_result_json(path, rel_posix))

    violations.extend(_check_hooks_json(root_path))

    return violations, len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 4 repository hygiene and results integrity enforcer.")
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
