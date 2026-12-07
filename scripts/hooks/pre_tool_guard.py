#!/usr/bin/env python3
"""Antigravity PreToolUse safety guard for `run_command`.

Stdlib-only, low-latency (<20 ms) command gate enforcing repository safety
boundaries via the Antigravity camelCase JSON stdin/stdout contract.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from typing import Any

SEGMENT_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")

FORBIDDEN_RM_TARGETS = frozenset(
    {
        "/",
        "/*",
        "~",
        "~/",
        "~/*",
        "$HOME",
        "${HOME}",
        "$HOME/",
        "${HOME}/",
        "$HOME/*",
        "${HOME}/*",
    }
)

GIT_GLOBAL_OPTS_WITH_ARG = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
    }
)


def _split_tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _strip_wrappers(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in {"sudo", "env", "command", "nohup", "time"}:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            continue
        break
    return tokens[idx:]


def _check_rm(args: list[str]) -> tuple[str, str] | None:
    has_recursive = False
    has_force = False
    targets: list[str] = []
    after_double_dash = False

    for tok in args:
        if not after_double_dash and tok == "--":
            after_double_dash = True
            continue
        if not after_double_dash and tok.startswith("--"):
            if tok == "--recursive":
                has_recursive = True
            elif tok == "--force":
                has_force = True
        elif not after_double_dash and tok.startswith("-") and len(tok) > 1:
            flags = tok[1:]
            if "r" in flags or "R" in flags:
                has_recursive = True
            if "f" in flags:
                has_force = True
        else:
            targets.append(tok)

    if has_recursive and has_force:
        for target in targets:
            cleaned = target.strip("\"'")
            if cleaned in FORBIDDEN_RM_TARGETS:
                return (
                    "deny",
                    f"Blocked destructive recursive delete targeting '{cleaned}'.",
                )
    return None


def _is_forbidden_stage_target(target: str) -> bool:
    norm = target.strip("\"'")
    while norm.startswith("./"):
        norm = norm[2:]
    if norm == ".local" or norm.startswith(".local/") or "/.local/" in f"/{norm}/":
        return True
    if norm == ".env" or (norm.startswith(".env.") and norm != ".env.example"):
        return True
    if norm.endswith("/.env"):
        return True
    if norm == ".agents/skills/s2-literature-pipeline" or norm.startswith(".agents/skills/s2-literature-pipeline/"):
        return True
    if norm == ".agents/rules" or norm.startswith(".agents/rules/"):
        return True
    return False


def _parse_git_subcommand(args: list[str]) -> tuple[str, list[str]]:
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in GIT_GLOBAL_OPTS_WITH_ARG:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok, args[idx + 1 :]
    return "", []


def _check_git(args: list[str]) -> tuple[str, str] | None:
    subcmd, subargs = _parse_git_subcommand(args)
    if not subcmd:
        return None

    if subcmd == "push":
        for tok in subargs:
            if tok in {"-f", "--force"} or tok.startswith("--force="):
                return (
                    "deny",
                    "Blocked `git push --force`/`-f` to prevent destructive remote history rewrites.",
                )
            if tok.startswith("-") and not tok.startswith("--") and "f" in tok[1:]:
                return (
                    "deny",
                    "Blocked `git push -f` to prevent destructive remote history rewrites.",
                )

    elif subcmd == "commit":
        skip_next = False
        for tok in subargs:
            if skip_next:
                skip_next = False
                continue
            if tok in {"-m", "--message", "-F", "--file", "-C", "-c", "--author", "--date"}:
                skip_next = True
                continue
            if tok == "--no-verify":
                return (
                    "deny",
                    "Blocked `git commit --no-verify`: pre-commit verification hooks must not be bypassed.",
                )
            if tok.startswith("-") and not tok.startswith("--"):
                flags = tok[1:]
                # Stop checking short flags after 'm' since anything following -m is message text
                before_m = flags.split("m", 1)[0]
                if "n" in before_m:
                    return (
                        "deny",
                        "Blocked `git commit -n` (`--no-verify`): pre-commit hooks must not be bypassed.",
                    )

    elif subcmd == "add":
        has_force = False
        targets: list[str] = []
        after_dd = False
        for tok in subargs:
            if not after_dd and tok == "--":
                after_dd = True
                continue
            if not after_dd and tok == "--force":
                has_force = True
            elif not after_dd and tok.startswith("-") and not tok.startswith("--"):
                if "f" in tok[1:]:
                    has_force = True
            elif not after_dd and tok.startswith("-"):
                continue
            else:
                targets.append(tok)
        if has_force:
            for target in targets:
                if _is_forbidden_stage_target(target):
                    return (
                        "deny",
                        f"Blocked force-staging private/secret path '{target}' with `git add -f`.",
                    )

    elif subcmd == "reset":
        if "--hard" in subargs:
            return (
                "ask",
                "`git reset --hard` discards uncommitted working-tree changes. Please confirm.",
            )

    elif subcmd == "clean":
        flags = set()
        for tok in subargs:
            if tok == "--force":
                flags.add("f")
            elif tok.startswith("-") and not tok.startswith("--"):
                flags.update(tok[1:])
        if {"f", "d", "x"}.issubset(flags):
            return (
                "ask",
                "`git clean -fdx` permanently deletes untracked and ignored files. Please confirm.",
            )

    return None


def evaluate_command(command: str) -> dict[str, str]:
    if not command or not command.strip():
        return {"decision": "allow"}

    pending_ask: str | None = None
    for segment in SEGMENT_SPLIT_RE.split(command):
        if not segment.strip():
            continue
        tokens = _strip_wrappers(_split_tokens(segment))
        if not tokens:
            continue
        cmd = tokens[0]
        args = tokens[1:]

        verdict: tuple[str, str] | None = None
        if cmd == "rm":
            verdict = _check_rm(args)
        elif cmd == "git":
            verdict = _check_git(args)

        if verdict is not None:
            decision, reason = verdict
            if decision == "deny":
                return {"decision": "deny", "reason": reason}
            if decision == "ask" and pending_ask is None:
                pending_ask = reason

    if pending_ask is not None:
        return {"decision": "ask", "reason": pending_ask}
    return {"decision": "allow"}


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        print(json.dumps({"decision": "allow"}))
        return 0

    tool_call = payload.get("toolCall")
    args = tool_call.get("args") if isinstance(tool_call, dict) else None
    command = ""
    if isinstance(args, dict):
        cmd_val = args.get("CommandLine") or args.get("command") or ""
        if isinstance(cmd_val, str):
            command = cmd_val

    print(json.dumps(evaluate_command(command)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
