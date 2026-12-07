"""Unit tests for portable manifest loading, adapter registry, SixAxisEvaluator, CheckpointRunner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from avbench.adapters.base import (
    ADAPTER_REGISTRY,
    ActiveVisionAdapter,
    get_adapter,
    list_adapters,
    register_adapter,
)
from avbench.benchmarks.manifest import load_benchmark_manifest, resolve_data_root
from avbench.cli import main as cli_main
from avbench.core.invariants import ProvenanceRecord, SupervisionTag
from avbench.core.profiling import measure_b1_e2e_profile
from avbench.core.schema import AdapterOutput, AuditGroundTruth, InferenceSample, StepTrace
from avbench.protocol.axes import SixAxisEvaluator
from avbench.protocol.runner import CheckpointRunner


def _write_synthetic_manifest(path: Path, *, leaky: bool = False) -> None:
    inf_entry: dict[str, object] = {
        "id": "sample_0",
        "image_path": "vstar_bench/img0.png",
        "question": "What color is the sign?",
        "options": {"A": "red", "B": "blue"},
        "category": "direct_attributes",
    }
    if leaky:
        inf_entry["target_objects"] = ["sign"]

    manifest = {
        "schema_version": "test_v1",
        "seed": 123,
        "summary": {
            "vstar_bench": {
                "count": 1,
                "chance_floor": 0.5,
            }
        },
        "benchmarks": {
            "vstar_bench": [
                {
                    "inference": inf_entry,
                    "gt_audit_only": {
                        "answer": "A",
                        "bboxes_xywh": [[10.0, 10.0, 20.0, 20.0]],
                        "target_objects": ["sign"],
                    },
                }
            ]
        },
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_manifest_resolves_env_data_root_and_rejects_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_file = tmp_path / "manifest.json"
    _write_synthetic_manifest(manifest_file, leaky=False)

    custom_root = tmp_path / "custom_data"
    monkeypatch.setenv("AVBENCH_DATA_ROOT", str(custom_root))
    assert resolve_data_root() == custom_root

    mf = load_benchmark_manifest(manifest_file)
    assert mf.benchmark_names == ("vstar_bench",)
    assert mf.chance_floor("vstar_bench") == pytest.approx(0.5)

    pairs = list(mf.iter_benchmark("vstar_bench"))
    assert len(pairs) == 1
    sample, gt = pairs[0]
    assert sample.image_path == str(custom_root / "vstar_bench/img0.png")
    assert gt.answer == "A"
    assert gt.bboxes_xyxy == ((10.0, 10.0, 30.0, 30.0),)

    # Leaky manifest MUST fail Gate 2
    leaky_file = tmp_path / "leaky_manifest.json"
    _write_synthetic_manifest(leaky_file, leaky=True)
    leaky_mf = load_benchmark_manifest(leaky_file)
    with pytest.raises(AssertionError, match="GT METADATA LEAKAGE"):
        list(leaky_mf.iter_benchmark("vstar_bench"))


def test_real_repo_manifest_loads_cleanly() -> None:
    real_manifest = Path("results/manifests/vlm_benchmark_manifest.json")
    if not real_manifest.is_file():
        pytest.skip("Repository manifest not present in cwd")
    mf = load_benchmark_manifest(real_manifest, data_root="/tmp/avbench_test_data")
    assert "vstar_bench" in mf.benchmark_names
    samples = list(mf.iter_inference_only("vstar_bench", limit=5))
    assert len(samples) == 5
    assert samples[0].image_path.startswith("/tmp/avbench_test_data/")


def test_adapter_registry_evaluator_and_checkpoint_runner(tmp_path: Path) -> None:
    adapter_key = "dummy_test_adapter_unit"
    ADAPTER_REGISTRY.pop(adapter_key, None)

    @register_adapter(adapter_key)
    class DummyAdapter(ActiveVisionAdapter):
        name = adapter_key
        paradigm = "phase2"
        provenance = ProvenanceRecord(name=adapter_key, tags=frozenset({SupervisionTag.ZERO_SHOT}))

        def __init__(self) -> None:
            self.calls = 0

        def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
            self.calls += 1
            pred = "A" if sample.sample_id != "s2" else "B"
            init_pred = "B" if sample.sample_id == "s1" else pred
            return AdapterOutput(
                sample_id=sample.sample_id,
                prediction=pred,
                confidence=0.85 if pred == "A" else 0.30,
                initial_prediction=init_pred,
                step_traces=(
                    StepTrace(step=1, prediction=init_pred, confidence=0.5, crop_bbox_xyxy=(5.0, 5.0, 35.0, 35.0)),
                    StepTrace(step=2, prediction=pred, confidence=0.85, crop_bbox_xyxy=(50.0, 50.0, 90.0, 90.0)),
                ),
                abstained=(sample.sample_id == "s2"),
                total_tokens=128,
                latency_ms=4.2,
            )

    try:
        assert adapter_key in list_adapters()
        cls = get_adapter(adapter_key)
        adapter = cls()

        # Create 3 tiny images
        img_paths: list[Path] = []
        for i in range(3):
            p = tmp_path / f"img_{i}.png"
            Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), mode="RGB").save(p)
            img_paths.append(p)

        samples = [
            InferenceSample(
                sample_id="s0", benchmark="demo", image_path=str(img_paths[0]), question="q0", category="single"
            ),
            InferenceSample(
                sample_id="s1", benchmark="demo", image_path=str(img_paths[1]), question="q1", category="dual"
            ),
            InferenceSample(
                sample_id="s2", benchmark="demo", image_path=str(img_paths[2]), question="q2", category="absent"
            ),
        ]
        gts = [
            AuditGroundTruth(
                sample_id="s0", answer="A", bboxes_xywh=((10.0, 10.0, 15.0, 15.0),), is_target_present=True
            ),
            AuditGroundTruth(
                sample_id="s1",
                answer="A",
                bboxes_xywh=((10.0, 10.0, 15.0, 15.0), (60.0, 60.0, 20.0, 20.0)),
                is_target_present=True,
            ),
            AuditGroundTruth(sample_id="s2", answer="B", bboxes_xywh=(), is_target_present=False),
        ]

        out_json = tmp_path / "report.json"
        runner = CheckpointRunner(adapter, out_json)
        outputs = runner.run_samples(samples)
        assert len(outputs) == 3
        assert adapter.calls == 3

        # Re-running with resume=True should hit checkpoint with 0 new calls
        outputs_resumed = runner.run_samples(samples, resume=True)
        assert len(outputs_resumed) == 3
        assert adapter.calls == 3

        hw = measure_b1_e2e_profile(
            lambda s: adapter.predict(s, Image.open(s.image_path).convert("RGB")),
            samples,
            warmup=1,
        )
        report = runner.build_and_save_report(
            samples=samples,
            outputs=outputs,
            ground_truths=gts,
            fixed_t_baseline={"T1": 0.67},
            chance_floor=0.5,
            hardware_profile=hw,
        )
        assert out_json.is_file()
        assert report["u2_accuracy"]["metrics"]["accuracy"] == pytest.approx(1.0)
        assert report["u3_absent_and_dual"]["metrics"]["dual_object_all_hit_rate"] == pytest.approx(1.0)
        assert report["u4_trajectory"]["metrics"]["w1_c_final"] == 1

        # U5 counterfactual faithfulness check
        wrong_outputs = [AdapterOutput(sample_id=s.sample_id, prediction="Z", confidence=0.5) for s in samples]
        u5 = SixAxisEvaluator.evaluate_u5_spatial_faithfulness(outputs, wrong_outputs, outputs, gts)
        assert u5.metrics["spatial_faithfulness_gap"] == pytest.approx(1.0)
    finally:
        ADAPTER_REGISTRY.pop(adapter_key, None)


def test_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res_dir = tmp_path / "results"
    (res_dir / "dedicated").mkdir(parents=True)
    sample_report = {
        "fixed_T": {"T1": 0.5},
        "chance_floor": 0.25,
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": 10.5,
            "joules_per_image": 1.25,
        },
    }
    (res_dir / "dedicated" / "demo_model.json").write_text(json.dumps(sample_report), encoding="utf-8")

    assert cli_main(["info", "--results-dir", str(res_dir)]) == 0
    assert "avbench v0.1.0" in capsys.readouterr().out

    assert cli_main(["check", "--results-dir", str(res_dir)]) == 0
    assert "[PASS]" in capsys.readouterr().out

    assert cli_main(["leaderboard", "--results-dir", str(res_dir), "--format", "markdown"]) == 0
    out_md = capsys.readouterr().out
    assert "| dedicated | demo_model | PASS | 10.50 | 1.25 |" in out_md

    assert cli_main(["leaderboard", "--results-dir", str(res_dir), "--format", "ascii"]) == 0
    out_ascii = capsys.readouterr().out
    assert "demo_model" in out_ascii
