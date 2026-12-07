#!/usr/bin/env python3
"""Antigravity Stop verification gate.

Runs fast repository verification (`ruff check`, `pytest -q`, and
`scripts/check_repo_hygiene.py`) only when the agent completes normally
(`terminationReason == "NO_TOOL_CALL"`), is not already in a Stop continuation
loop (`continuationActive` is False), and has modified or untracked files
outside `.local/`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_REASON_OUTPUT_CHARS = 1500


def _resolve_repo_root(cwd_value: Any) -> Path:
    if isinstance(cwd_value, str) and cwd_value.strip():
        candidate = Path(cwd_value).expanduser()
        if candidate.is_dir():
            resolved = candidate.resolve()
            if (resolved / ".git").exists():
                return resolved
            proc = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=resolved,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return Path(proc.stdout.strip()).resolve()
    return Path(__file__).resolve().parents[2]


def _has_relevant_changes(repo_root: Path) -> bool:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False

    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        path_part = line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        path_part = path_part.strip('"')
        if path_part == ".local" or path_part.startswith(".local/"):
            continue
        return True
    return False


def _select_python(repo_root: Path) -> str:
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable


def _select_ruff_cmd(repo_root: Path, python_exe: str) -> list[str]:
    venv_ruff = repo_root / ".venv" / "bin" / "ruff"
    if venv_ruff.is_file() and os.access(venv_ruff, os.X_OK):
        return [str(venv_ruff)]
    sibling_ruff = Path(python_exe).resolve().parent / "ruff"
    if sibling_ruff.is_file() and os.access(sibling_ruff, os.X_OK):
        return [str(sibling_ruff)]
    return [python_exe, "-m", "ruff"]


def _run_verification_checks(repo_root: Path) -> list[str]:
    python_exe = _select_python(repo_root)
    ruff_cmd = _select_ruff_cmd(repo_root, python_exe)

    checks: list[tuple[str, list[str]]] = [
        ("ruff check src tests scripts", [*ruff_cmd, "check", "src", "tests", "scripts"]),
        ("pytest -q", [python_exe, "-m", "pytest", "-q"]),
        ("python scripts/check_repo_hygiene.py", [python_exe, "scripts/check_repo_hygiene.py"]),
    ]

    failures: list[str] = []
    for label, cmd in checks:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            combined = "\n".join(part.strip() for part in (proc.stdout, proc.stderr) if part.strip())
            failures.append(f"$ {label} (exit {proc.returncode})\n{combined}")
    return failures


def evaluate_stop(payload: dict[str, Any]) -> dict[str, str]:
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {}
    if bool(payload.get("continuationActive")):
        return {}

    repo_root = _resolve_repo_root(payload.get("cwd"))
    if not _has_relevant_changes(repo_root):
        return {}

    failures = _run_verification_checks(repo_root)
    if not failures:
        return {}

    raw_output = "\n\n".join(failures).strip()
    if len(raw_output) > MAX_REASON_OUTPUT_CHARS:
        raw_output = raw_output[: MAX_REASON_OUTPUT_CHARS - 14] + "\n...[truncated]"

    reason = (
        f"Harness Stop-Gate failed:\n{raw_output}\nPlease fix these failures and re-run `make check` before concluding."
    )
    return {"decision": "continue", "reason": reason}


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        print("{}")
        return 0

    print(json.dumps(evaluate_stop(payload)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
