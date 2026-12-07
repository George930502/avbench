"""Unit tests for Gate 4 automated repository hygiene checker (`scripts/check_repo_hygiene.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _load_hygiene_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_clean_synthetic_repo_passes(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()

    (tmp_path / "docs").mkdir()
    (tmp_path / "results" / "dedicated").mkdir(parents=True)
    (tmp_path / ".local").mkdir()

    (tmp_path / "docs" / "guide.md").write_text("# Guide\n\nAll good.\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# Repo\n\n"
        "See [Guide](docs/guide.md#guide) and [External](https://example.com).\n\n"
        "```markdown\n"
        "[Ignored](nonexistent/in_code_fence.md)\n"
        "```\n",
        encoding="utf-8",
    )
    (tmp_path / "results" / "dedicated" / "clean.json").write_text(
        json.dumps({"accuracy": 0.75, "n": 100}), encoding="utf-8"
    )
    # .local/ is excluded from all checks
    (tmp_path / ".local" / "cycle1_tmp_notes.md").write_text("/Users/someone/secret\n", encoding="utf-8")

    violations, count = hygiene.check_repo_hygiene(tmp_path)
    assert count == 3
    assert violations == []
    assert hygiene.main(["--root", str(tmp_path)]) == 0


def test_catches_personal_paths(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / "notes.md").write_text("Data lives at /Users/alice/data\n", encoding="utf-8")
    (tmp_path / "script.py").write_text('PATH = "/home/george/exp"\n', encoding="utf-8")
    (tmp_path / "win.toml").write_text('p = "C:\\\\Users\\\\bob\\\\data"\n', encoding="utf-8")

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    rules = [v.rule for v in violations]
    assert rules.count("PERSONAL_PATH") == 3
    assert hygiene.main(["--root", str(tmp_path)]) == 1


def test_catches_broken_markdown_links(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / "README.md").write_text(
        "Valid anchor [A](#sec)\nBroken [B](docs/missing.md)\n",
        encoding="utf-8",
    )

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "BROKEN_LINK"
    assert violations[0].line == 2


def test_catches_nonfinite_and_oversized_result_jsons(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    res = tmp_path / "results" / "vlm"
    res.mkdir(parents=True)

    # Structural null fields in archival JSONs are allowed; NaN/Inf and >1MB are rejected
    (res / "structural_null.json").write_text('{"score": 0.85, "skipped_reason": null}\n', encoding="utf-8")
    (res / "nan_metric.json").write_text('{"score": NaN}\n', encoding="utf-8")
    (res / "inf_metric.json").write_text('{"score": Infinity}\n', encoding="utf-8")
    (res / "huge.json").write_text('{"blob": "' + ("x" * 1_100_000) + '"}\n', encoding="utf-8")

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert all("structural_null.json" not in v.rel_path for v in violations)
    rules = [v.rule for v in violations]
    assert rules.count("RESULT_JSON_FINITE") == 2
    assert rules.count("RESULT_JSON_SIZE") == 1


def test_catches_legacy_opaque_filenames(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "cycle3_summary.md").write_text("# Old\n", encoding="utf-8")
    (tmp_path / "tranche1a_notes.md").write_text("# Old\n", encoding="utf-8")
    (tmp_path / "diag_2_6.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tmp_debug.py").write_text("x = 1\n", encoding="utf-8")

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    legacy = [v for v in violations if v.rule == "LEGACY_NAME"]
    assert len(legacy) == 4


def test_scans_tracked_agents_harness_and_skips_personal_agent_files(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()

    (tmp_path / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / "scripts" / "hooks" / "pre_tool_guard.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (tmp_path / ".agents" / "skills" / "avbench-new-method").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "s2-literature-pipeline").mkdir(parents=True)
    (tmp_path / ".agents" / "rules").mkdir(parents=True)
    (tmp_path / ".local").mkdir()

    (tmp_path / ".agents" / "hooks.json").write_text(
        json.dumps(
            {
                "guard": {
                    "PreToolUse": [
                        {
                            "matcher": "run_command",
                            "hooks": [{"type": "command", "command": "python3 ../scripts/hooks/pre_tool_guard.py"}],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / ".agents" / "skills" / "avbench-new-method" / "SKILL.md").write_text(
        "# Skill\n\nSee [Hooks](../../hooks.json).\n",
        encoding="utf-8",
    )
    # Personal agent files must remain excluded from scanning
    (tmp_path / ".agents" / "skills" / "s2-literature-pipeline" / "SKILL.md").write_text(
        "/Users/someone/private\n[Broken](missing.md)\n",
        encoding="utf-8",
    )
    (tmp_path / ".agents" / "rules" / "personal.md").write_text(
        "/Users/someone/private\n",
        encoding="utf-8",
    )
    (tmp_path / ".local" / "notes.md").write_text("/Users/someone/private\n", encoding="utf-8")

    # Relative links to tracked harness files are allowed
    (tmp_path / "README.md").write_text(
        "See [Hooks](.agents/hooks.json) and [Skill](.agents/skills/avbench-new-method/SKILL.md).\n",
        encoding="utf-8",
    )

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert violations == []


def test_catches_personal_paths_and_forbidden_links_in_agents_harness(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()

    (tmp_path / ".agents" / "skills" / "avbench-gpu-experiment").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "s2-literature-pipeline").mkdir(parents=True)
    (tmp_path / ".local").mkdir()
    (tmp_path / ".agents" / "skills" / "s2-literature-pipeline" / "SKILL.md").write_text(
        "# Private\n", encoding="utf-8"
    )
    (tmp_path / ".local" / "notes.md").write_text("# Local\n", encoding="utf-8")

    (tmp_path / ".agents" / "skills" / "avbench-gpu-experiment" / "SKILL.md").write_text(
        "Bad path: /Users/alice/exp\nBad link: [Missing](missing.md)\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "[Local](.local/notes.md)\n[PrivateSkill](.agents/skills/s2-literature-pipeline/SKILL.md)\n",
        encoding="utf-8",
    )

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    rules = [v.rule for v in violations]
    assert rules.count("PERSONAL_PATH") == 1
    assert rules.count("BROKEN_LINK") == 1
    assert rules.count("FORBIDDEN_LINK") == 2


def test_catches_invalid_hooks_json_and_missing_hook_script(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / ".agents").mkdir()

    # Missing referenced script
    (tmp_path / ".agents" / "hooks.json").write_text(
        json.dumps(
            {
                "guard": {
                    "Stop": [{"type": "command", "command": "python3 ../scripts/hooks/does_not_exist.py"}],
                }
            }
        ),
        encoding="utf-8",
    )
    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert [v.rule for v in violations] == ["HOOKS_CONFIG"]

    # Invalid JSON
    (tmp_path / ".agents" / "hooks.json").write_text("{not valid json", encoding="utf-8")
    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert [v.rule for v in violations] == ["HOOKS_CONFIG"]
