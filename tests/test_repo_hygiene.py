"""Unit tests for automated repository hygiene checker (`scripts/check_repo_hygiene.py`)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_hygiene_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_live_repository_passes_hygiene_cleanly() -> None:
    hygiene = _load_hygiene_module()
    violations, count = hygiene.check_repo_hygiene(REPO_ROOT)
    assert count > 20
    assert violations == [], "\n".join(v.format() for v in violations)


def test_clean_synthetic_repo_passes(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()

    (tmp_path / "docs" / "decisions").mkdir(parents=True)
    (tmp_path / "results" / "dedicated").mkdir(parents=True)
    (tmp_path / ".local").mkdir()
    (tmp_path / ".agents").mkdir()

    (tmp_path / "docs" / "guide.md").write_text("# Guide\n\nAll good.\n", encoding="utf-8")
    (tmp_path / "docs" / "decisions" / "0001-init.md").write_text("# ADR-0001\n", encoding="utf-8")
    (tmp_path / "docs" / "decisions" / "README.md").write_text("[0001](0001-init.md)\n", encoding="utf-8")
    (tmp_path / "results" / "dedicated" / "clean.json").write_text(
        json.dumps({"accuracy": 0.75, "n": 100}), encoding="utf-8"
    )
    (tmp_path / "results" / "README.md").write_text("[clean](dedicated/clean.json)\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# Repo\n\n"
        "See [Guide](docs/guide.md#guide) and [External](https://example.com).\n\n"
        "```markdown\n"
        "[Ignored](nonexistent/in_code_fence.md)\n"
        "```\n",
        encoding="utf-8",
    )
    # Excluded personal directories are ignored
    (tmp_path / ".local" / "cycle1_tmp_notes.md").write_text("/Users/alice/secret\n", encoding="utf-8")
    (tmp_path / ".agents" / "hooks.json").write_text("/Users/alice/secret\n", encoding="utf-8")

    violations, count = hygiene.check_repo_hygiene(tmp_path)
    assert count == 6
    assert violations == []
    assert hygiene.main(["--root", str(tmp_path)]) == 0


def test_catches_personal_paths_and_hostnames(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / "notes.md").write_text("Data lives at /Users/alice/data\n", encoding="utf-8")
    (tmp_path / "script.py").write_text('PATH = "/home/bob/exp"\n', encoding="utf-8")
    (tmp_path / "win.toml").write_text('p = "C:\\\\Users\\\\bob\\\\data"\n', encoding="utf-8")
    (tmp_path / "host.md").write_text("Ran on lab-pro6000 workstation.\n", encoding="utf-8")

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    rules = [v.rule for v in violations]
    assert rules.count("PERSONAL_PATH") == 4
    assert hygiene.main(["--root", str(tmp_path)]) == 1


def test_catches_broken_and_forbidden_personal_links(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / ".local").mkdir()
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".local" / "notes.md").write_text("# Local\n", encoding="utf-8")
    (tmp_path / ".agents" / "hooks.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# Personal\n", encoding="utf-8")

    (tmp_path / "README.md").write_text(
        "Valid anchor [A](#sec)\n"
        "Broken [B](docs/missing.md)\n"
        "Local [C](.local/notes.md)\n"
        "Agent [D](.agents/hooks.json)\n"
        "AgentsMd [E](AGENTS.md)\n",
        encoding="utf-8",
    )

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    rules = [v.rule for v in violations]
    assert rules.count("BROKEN_LINK") == 1
    assert rules.count("FORBIDDEN_LINK") == 3


def test_catches_nonfinite_oversized_contention_and_manifest_leakage(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    res = tmp_path / "results" / "vlm"
    mf_dir = tmp_path / "results" / "manifests"
    res.mkdir(parents=True)
    mf_dir.mkdir(parents=True)

    (res / "canvit_write_leakage_anatomy.json").write_text(
        '{"score": 0.85, "skipped_reason": null}\n', encoding="utf-8"
    )
    (res / "null_bad.json").write_text('{"score": 0.85, "bad_metric": null}\n', encoding="utf-8")
    (res / "nan_metric.json").write_text('{"score": NaN}\n', encoding="utf-8")
    (res / "inf_metric.json").write_text('{"score": Infinity}\n', encoding="utf-8")
    (res / "huge.json").write_text('{"blob": "' + ("x" * 1_100_000) + '"}\n', encoding="utf-8")
    (res / "contended.json").write_text(
        json.dumps({"hardware_profile_b1_e2e": {"u1_certification": "CONTENTION_DETECTED"}}),
        encoding="utf-8",
    )
    (mf_dir / "leaky.json").write_text(
        json.dumps({"benchmarks": {"demo": [{"inference": {"id": "1", "target_objects": ["car"]}}]}}),
        encoding="utf-8",
    )

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert all("canvit_write_leakage_anatomy.json" not in v.rel_path for v in violations)
    rules = [v.rule for v in violations]
    assert rules.count("RESULT_JSON_FINITE") == 3
    assert rules.count("FILE_SIZE_LIMIT") == 1
    assert rules.count("CONTENTION_U1") == 1
    assert rules.count("MANIFEST_LEAKAGE") == 1


def test_catches_opaque_filenames_internal_jargon_and_index_drift(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    (tmp_path / "reports").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "results" / "phase2").mkdir(parents=True)
    (tmp_path / "docs" / "decisions").mkdir(parents=True)

    (tmp_path / "reports" / "cycle3_summary.md").write_text("# Old\n", encoding="utf-8")
    (tmp_path / "scripts" / "eval_demo_v2.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "scripts" / "eval_demo_final.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "reports" / "01_clean.md").write_text("See Tranche 1A and verifier-1c.\n", encoding="utf-8")
    (tmp_path / "results" / "README.md").write_text("# Results\n", encoding="utf-8")
    (tmp_path / "results" / "phase2" / "unlisted.json").write_text('{"ok": true}\n', encoding="utf-8")
    (tmp_path / "docs" / "decisions" / "README.md").write_text("# ADRs\n", encoding="utf-8")
    (tmp_path / "docs" / "decisions" / "0099-unlisted.md").write_text("# ADR\n", encoding="utf-8")

    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    rules = [v.rule for v in violations]
    assert rules.count("OPAQUE_NAME") == 3
    assert rules.count("INTERNAL_JARGON") == 1
    assert rules.count("INDEX_SYNC") == 2


def test_catches_gitignored_source_files(tmp_path: Path) -> None:
    hygiene = _load_hygiene_module()
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    (tmp_path / "src" / "pkg" / "datasets").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "datasets" / "mod.py").write_text("x = 1\n", encoding="utf-8")

    # Unanchored `datasets/` swallows src/pkg/datasets/mod.py
    (tmp_path / ".gitignore").write_text("datasets/\n", encoding="utf-8")
    violations, _ = hygiene.check_repo_hygiene(tmp_path)
    assert [v.rule for v in violations] == ["GITIGNORED_SOURCE"]
    assert violations[0].rel_path == "src/pkg/datasets/mod.py"

    # Root-anchored `/datasets/` allows src/pkg/datasets/mod.py
    (tmp_path / ".gitignore").write_text("/datasets/\n", encoding="utf-8")
    violations_clean, _ = hygiene.check_repo_hygiene(tmp_path)
    assert violations_clean == []
