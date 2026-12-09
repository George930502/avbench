"""Unit tests for portable manifest loading, adapter registry, SixAxisEvaluator, CheckpointRunner, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from avbench.adapters.base import (
    ADAPTER_REGISTRY,
    ActiveVisionAdapter,
    discover_entry_point_adapters,
    get_adapter,
    list_adapters,
    register_adapter,
)
from avbench.benchmarks.manifest import load_benchmark_manifest as shim_load_manifest
from avbench.cli import main as cli_main
from avbench.core.invariants import ProvenanceRecord, SupervisionTag
from avbench.core.profiling import NVMLPowerMonitor, measure_b1_e2e_profile
from avbench.core.schema import AdapterOutput, AuditGroundTruth, InferenceSample, StepTrace
from avbench.datasets.manifest import load_benchmark_manifest, resolve_data_root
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
    real_manifest = Path(__file__).resolve().parents[1] / "results" / "manifests" / "vlm_phase1_frozen.json"
    assert real_manifest.is_file()
    mf = load_benchmark_manifest(real_manifest, data_root="/tmp/avbench_test_data")
    assert shim_load_manifest is load_benchmark_manifest
    assert "vstar_bench" in mf.benchmark_names
    samples = list(mf.iter_inference_only("vstar_bench", limit=5))
    assert len(samples) == 5
    assert samples[0].image_path.startswith("/tmp/avbench_test_data/")

    # P0-8 regression: ALL 4 benchmarks (including list-option pope & vstar_absent_stress) must load
    # cleanly with exact present/absent counts (pope: 150/150, vstar_absent_stress: 100/100)
    pope_pairs = list(mf.iter_benchmark("pope"))
    assert len(pope_pairs) == 300
    assert pope_pairs[0][0].options == {"Yes": "Yes", "No": "No"}
    assert sum(1 for _, gt in pope_pairs if gt.is_target_present) == 150
    assert sum(1 for _, gt in pope_pairs if not gt.is_target_present) == 150

    abs_pairs = list(mf.iter_benchmark("vstar_absent_stress"))
    assert len(abs_pairs) == 200
    assert sum(1 for _, gt in abs_pairs if gt.is_target_present) == 100
    assert sum(1 for _, gt in abs_pairs if not gt.is_target_present) == 100


def test_u3_presence_auroc_polarity_for_perfect_binary_classifier() -> None:
    """P0-9 regression: a 100%-accurate Yes/No model with high confidence on both Yes and No must score AUROC=1.0."""
    gts = [
        AuditGroundTruth(sample_id="p1", answer="Yes", is_target_present=True),
        AuditGroundTruth(sample_id="p2", answer="Yes", is_target_present=True),
        AuditGroundTruth(sample_id="a1", answer="No", is_target_present=False),
        AuditGroundTruth(sample_id="a2", answer="No", is_target_present=False),
    ]
    # Implicit derived P(Yes) from prediction + confidence (confidence is higher on No than Yes!)
    outs_implicit = [
        AdapterOutput(sample_id="p1", prediction="Yes", confidence=0.80),
        AdapterOutput(sample_id="p2", prediction="Yes", confidence=0.85),
        AdapterOutput(sample_id="a1", prediction="No", confidence=0.98),
        AdapterOutput(sample_id="a2", prediction="No", confidence=0.99),
    ]
    u3_imp = SixAxisEvaluator.evaluate_u3_absent_and_dual(outs_implicit, gts)
    assert u3_imp.metrics["presence_confidence_auroc"] == pytest.approx(1.0)

    # Explicit continuous presence_score (e.g. Visual PMI or P(Yes))
    outs_explicit = [
        AdapterOutput(sample_id="p1", prediction="Yes", confidence=0.80, presence_score=2.5),
        AdapterOutput(sample_id="p2", prediction="Yes", confidence=0.85, presence_score=1.8),
        AdapterOutput(sample_id="a1", prediction="No", confidence=0.98, presence_score=-1.2),
        AdapterOutput(sample_id="a2", prediction="No", confidence=0.99, presence_score=-2.4),
    ]
    u3_exp = SixAxisEvaluator.evaluate_u3_absent_and_dual(outs_explicit, gts)
    assert u3_exp.metrics["presence_confidence_auroc"] == pytest.approx(1.0)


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

        # Re-running with resume=True should hit checkpoint with 0 new calls AND preserve step_traces (P1-6)
        outputs_resumed = runner.run_samples(samples, resume=True)
        assert len(outputs_resumed) == 3
        assert adapter.calls == 3
        assert all(len(o.step_traces) == 2 for o in outputs_resumed)
        u4_resumed = SixAxisEvaluator.evaluate_u4_trajectory(outputs_resumed, gts)
        assert u4_resumed.metrics["mean_steps"] == pytest.approx(2.0)

        # Tier-1 functional-only report build works without HardwareProfile (P1-6)
        tier1_json = tmp_path / "tier1_report.json"
        tier1_runner = CheckpointRunner(adapter, tier1_json)
        t1_report = tier1_runner.build_and_save_report(
            samples=samples,
            outputs=outputs_resumed,
            ground_truths=gts,
            fixed_t_baseline={"T1": 0.67},
            chance_floor=0.5,
            analytical_u1_proxies={
                "mean_visual_tokens": 512.0,
                "mean_forward_passes": 2.0,
                "process_peak_vram_alloc_mb": 4096.0,
            },
        )
        assert t1_report["u1_certification"] == "TIER1_FUNCTIONAL_ONLY"
        assert tier1_json.is_file()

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
            "u1_certification": "QUIESCENT_CERTIFIED",
        },
    }
    legacy_report = {
        "fixed_T": {"T1": 0.5},
        "chance_floor": 0.25,
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": 12.0,
            "joules_per_image": 2.0,
        },
    }
    (res_dir / "dedicated" / "demo_model.json").write_text(json.dumps(sample_report), encoding="utf-8")
    (res_dir / "dedicated" / "legacy_model.json").write_text(json.dumps(legacy_report), encoding="utf-8")

    assert cli_main(["info", "--results-dir", str(res_dir)]) == 0
    assert "avbench v0.2.0" in capsys.readouterr().out

    assert cli_main(["check", "--results-dir", str(res_dir)]) == 0
    assert "[PASS]" in capsys.readouterr().out

    assert cli_main(["leaderboard", "--results-dir", str(res_dir), "--format", "markdown"]) == 0
    out_md = capsys.readouterr().out
    assert "| dedicated | demo_model | PASS | 10.50 | 1.25 |" in out_md
    assert "| dedicated | legacy_model | LEGACY | 12.00 | 2.00 |" in out_md
    assert "chance=25.0%" in out_md

    # Strict allow_none=False for non-whitelisted JSONs (AUDIT2-P0-5)
    null_report = {"fixed_T": {"T1": 0.5}, "bad_metric": None}
    (res_dir / "dedicated" / "null_model.json").write_text(json.dumps(null_report), encoding="utf-8")
    assert cli_main(["check", "--results-dir", str(res_dir)]) == 1
    assert "NULL METRIC" in capsys.readouterr().err
    (res_dir / "dedicated" / "null_model.json").unlink()

    assert cli_main(["leaderboard", "--results-dir", str(res_dir), "--format", "ascii"]) == 0
    out_ascii = capsys.readouterr().out
    assert "demo_model" in out_ascii

    # Verify CONTENTION_DETECTED and TIER1_FUNCTIONAL_ONLY leaderboard rendering (ADR-0005)
    contam_report = {
        "fixed_T": {"T1": 0.5},
        "chance_floor": 0.25,
        "hardware_profile_b1_e2e": {
            "includes_cpu_crop_and_io": True,
            "ms_per_image": 99.0,
            "joules_per_image": 30.0,
            "u1_certification": "CONTENTION_DETECTED",
        },
    }
    tier1_report = {
        "fixed_T": {"T1": 0.5},
        "chance_floor": 0.25,
        "u1_certification": "TIER1_FUNCTIONAL_ONLY",
    }
    no_hw_legacy_report = {"fixed_T": {"T1": 0.5}, "chance_floor": 35.995}
    (res_dir / "dedicated" / "contam_model.json").write_text(json.dumps(contam_report), encoding="utf-8")
    (res_dir / "dedicated" / "tier1_model.json").write_text(json.dumps(tier1_report), encoding="utf-8")
    (res_dir / "dedicated" / "no_hw_legacy.json").write_text(json.dumps(no_hw_legacy_report), encoding="utf-8")
    assert cli_main(["leaderboard", "--results-dir", str(res_dir), "--format", "markdown"]) == 0
    out_guard = capsys.readouterr().out
    assert "| dedicated | contam_model | UNVERIFIED-U1 | CONTAM | CONTAM |" in out_guard
    assert "| dedicated | tier1_model | TIER1 | - | - |" in out_guard
    assert "| dedicated | no_hw_legacy | LEGACY | - | - | chance=36.0% |" in out_guard


def test_nvml_power_monitor_context_manager_populates_result() -> None:
    with NVMLPowerMonitor() as mon:
        assert mon.result is None
    assert isinstance(mon.result, dict)
    assert "elapsed_s" in mon.result and "u1_certification" in mon.result


def test_checkpoint_runner_rejects_misaligned_sample_ids(tmp_path: Path) -> None:
    class _MiniAdapter(ActiveVisionAdapter):
        name = "mini"
        paradigm = "phase2"
        provenance = ProvenanceRecord(name="mini", tags=frozenset({SupervisionTag.ZERO_SHOT}))

        def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
            return AdapterOutput(sample_id=sample.sample_id, prediction="A", confidence=0.9)

    runner = CheckpointRunner(_MiniAdapter(), tmp_path / "out.json")
    samples = [InferenceSample(sample_id="s0", benchmark="b", image_path="x.png", question="q")]
    outputs = [AdapterOutput(sample_id="s_wrong", prediction="A", confidence=0.9)]
    gts = [AuditGroundTruth(sample_id="s0", answer="A")]
    with pytest.raises(ValueError, match="sample_id misalignment"):
        runner.build_and_save_report(
            samples=samples,
            outputs=outputs,
            ground_truths=gts,
            fixed_t_baseline={"T1": 0.5},
            chance_floor=0.5,
            analytical_u1_proxies={"mean_visual_tokens": 100.0},
        )


def test_discover_entry_point_adapters_and_cpu_only_import_isolation() -> None:
    discovered = discover_entry_point_adapters(group="avbench.nonexistent_test_group")
    assert discovered == []

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, avbench; "
                "banned = {'torch', 'transformers', 'timm', 'pynvml'} & set(sys.modules); "
                "assert not banned, f'GPU deps imported: {banned}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
