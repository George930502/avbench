"""Unit tests for Antigravity coding-agent hooks (`pre_tool_guard.py`, `stop_verify_gate.py`)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PRE_TOOL_SCRIPT = REPO_ROOT / "scripts" / "hooks" / "pre_tool_guard.py"
STOP_GATE_SCRIPT = REPO_ROOT / "scripts" / "hooks" / "stop_verify_gate.py"
HYGIENE_SCRIPT = REPO_ROOT / "scripts" / "check_repo_hygiene.py"


def _run_hook(script: Path, payload: dict[str, Any], cwd: Path | None = None) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        cwd=cwd or (REPO_ROOT / ".agents"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Hook failed with exit {proc.returncode}: {proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "rm -rf /*",
        "rm -rf ~",
        "rm -rf ~/",
        "rm -rf $HOME",
        'rm -rf "$HOME"',
        "rm -fr ${HOME}",
        "rm -r -f /",
        "git push --force origin main",
        "git push -f",
        "git commit --no-verify -m 'bypass'",
        "git commit -n -m 'bypass'",
        "git commit -an -m 'bypass'",
        "git add -f .local/notes.md",
        "git add --force .env",
        "git add -f .agents/skills/s2-literature-pipeline/SKILL.md",
    ],
)
def test_pre_tool_guard_denies_dangerous_commands(command: str) -> None:
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "toolu_01",
            "name": "run_command",
            "args": {"CommandLine": command},
        },
    }
    result = _run_hook(PRE_TOOL_SCRIPT, payload)
    assert result["decision"] == "deny"
    assert result.get("reason")


@pytest.mark.parametrize(
    "command",
    [
        "git reset --hard",
        "git reset --hard HEAD~1",
        "git clean -fdx",
        "git clean -f -d -x",
    ],
)
def test_pre_tool_guard_asks_for_risky_git_commands(command: str) -> None:
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "toolu_02",
            "name": "run_command",
            "args": {"CommandLine": command},
        },
    }
    result = _run_hook(PRE_TOOL_SCRIPT, payload)
    assert result["decision"] == "ask"
    assert result.get("reason")


@pytest.mark.parametrize(
    "command",
    [
        "make check",
        "pytest -q",
        "rm -rf ./build",
        "rm -rf /tmp/avbench_test_dir",
        "git status --short",
        'git commit -m "docs: mention -n flag in README"',
        "git add src/avbench/core/invariants.py",
        "git add -f .env.example",
    ],
)
def test_pre_tool_guard_allows_safe_commands(command: str) -> None:
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "toolu_03",
            "name": "run_command",
            "args": {"CommandLine": command},
        },
    }
    result = _run_hook(PRE_TOOL_SCRIPT, payload)
    assert result == {"decision": "allow"}


def test_pre_tool_guard_accepts_lowercase_command_arg() -> None:
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "toolu_04",
            "name": "run_command",
            "args": {"command": "git push --force"},
        },
    }
    result = _run_hook(PRE_TOOL_SCRIPT, payload)
    assert result["decision"] == "deny"


def _init_temp_git_repo(repo: Path) -> None:
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "scripts").mkdir()
    (repo / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length = 120\n\n[tool.ruff.lint]\nselect = ["E", "F"]\n', encoding="utf-8"
    )
    (repo / "src" / "ok.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "test_ok.py").write_text("def test_ok() -> None:\n    assert True\n", encoding="utf-8")
    dst_hygiene = repo / "scripts" / "check_repo_hygiene.py"
    shutil.copy2(HYGIENE_SCRIPT, dst_hygiene)
    dst_hygiene.chmod(0o755)

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def test_stop_verify_gate_bypasses_on_continuation_active(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    (tmp_path / "src" / "broken.py").write_text("import unused_mod\n", encoding="utf-8")

    payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": True,
        "fullyIdle": True,
        "cwd": str(tmp_path),
    }
    assert _run_hook(STOP_GATE_SCRIPT, payload) == {}


@pytest.mark.parametrize("reason", ["USER_CANCELED", "ERROR", "MAX_INVOCATIONS"])
def test_stop_verify_gate_bypasses_on_non_normal_termination(tmp_path: Path, reason: str) -> None:
    _init_temp_git_repo(tmp_path)
    (tmp_path / "src" / "broken.py").write_text("import unused_mod\n", encoding="utf-8")

    payload = {
        "hookEventName": "Stop",
        "terminationReason": reason,
        "continuationActive": False,
        "fullyIdle": True,
        "cwd": str(tmp_path),
    }
    assert _run_hook(STOP_GATE_SCRIPT, payload) == {}


def test_stop_verify_gate_bypasses_when_clean_or_only_local_changes(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    (tmp_path / ".local").mkdir()
    (tmp_path / ".local" / "scratch.md").write_text("personal notes\n", encoding="utf-8")

    payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "fullyIdle": True,
        "cwd": str(tmp_path),
    }
    assert _run_hook(STOP_GATE_SCRIPT, payload) == {}


def test_stop_verify_gate_blocks_on_failing_checks(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    # Introduce a ruff lint error (unused import) and a failing pytest test
    (tmp_path / "src" / "bad.py").write_text("import os\n", encoding="utf-8")
    (tmp_path / "tests" / "test_ok.py").write_text("def test_ok() -> None:\n    assert False\n", encoding="utf-8")

    payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "fullyIdle": True,
        "cwd": str(tmp_path),
    }
    result = _run_hook(STOP_GATE_SCRIPT, payload)
    assert result["decision"] == "continue"
    assert "Harness Stop-Gate failed:" in result["reason"]
    assert "make check" in result["reason"]


def test_stop_verify_gate_silent_success_when_modified_repo_passes(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    (tmp_path / "src" / "ok.py").write_text("VALUE = 2\n", encoding="utf-8")

    payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "fullyIdle": True,
        "cwd": str(tmp_path),
    }
    assert _run_hook(STOP_GATE_SCRIPT, payload) == {}
