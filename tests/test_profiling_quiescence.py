"""Unit tests for ADR-0005 4-check GPU quiescence guard, process-local VRAM, and Yield-on-Arrival."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from avbench.adapters.base import ActiveVisionAdapter
from avbench.core.invariants import ProvenanceRecord, SupervisionTag, U1Certification
from avbench.core.profiling import (
    EXIT_CODE_CONTENTION_YIELD,
    GPUContentionError,
    check_gpu_quiescence,
    measure_b1_e2e_profile,
    yield_if_gpu_contended,
)
from avbench.core.schema import AdapterOutput, InferenceSample
from avbench.protocol.runner import CheckpointRunner


@dataclass
class _FakeProc:
    pid: int
    usedGpuMemory: int


@dataclass
class _FakeMem:
    used: int
    total: int = 96 * 1024 * 1024 * 1024


@dataclass
class _FakeUtil:
    gpu: int
    memory: int


class _FakeNVML:
    """Deterministic fake NVML backend for CPU-only unit testing."""

    NVML_CLOCK_SM = 1

    def __init__(
        self,
        *,
        compute_procs: list[_FakeProc] | None = None,
        graphics_procs: list[_FakeProc] | None = None,
        device_used_mb: float = 578.0,
        gpu_util: int = 0,
        mem_util: int = 0,
        power_watts: float = 12.0,
        sm_clock_mhz: float = 2500.0,
        throttle_reasons: int = 0,
    ) -> None:
        self.compute_procs: list[_FakeProc] = list(compute_procs or [])
        self.graphics_procs: list[_FakeProc] = list(graphics_procs or [])
        self.device_used_mb = float(device_used_mb)
        self.gpu_util = int(gpu_util)
        self.mem_util = int(mem_util)
        self.power_watts = float(power_watts)
        self.sm_clock_mhz = float(sm_clock_mhz)
        self.throttle_reasons = int(throttle_reasons)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        return f"fake-gpu-{index}"

    def nvmlDeviceGetName(self, handle: Any) -> bytes:
        return b"NVIDIA RTX PRO 6000 Fake"

    def nvmlDeviceGetComputeRunningProcesses(self, handle: Any) -> list[_FakeProc]:
        return list(self.compute_procs)

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle: Any) -> list[_FakeProc]:
        return list(self.graphics_procs)

    def nvmlDeviceGetMemoryInfo(self, handle: Any) -> _FakeMem:
        return _FakeMem(used=int(self.device_used_mb * 1024 * 1024))

    def nvmlDeviceGetUtilizationRates(self, handle: Any) -> _FakeUtil:
        return _FakeUtil(gpu=self.gpu_util, memory=self.mem_util)

    def nvmlDeviceGetPowerUsage(self, handle: Any) -> int:
        return int(self.power_watts * 1000.0)

    def nvmlDeviceGetClockInfo(self, handle: Any, clock_type: int) -> int:
        return int(self.sm_clock_mhz)

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, handle: Any) -> int:
        return self.throttle_reasons


def test_quiescence_passes_clean_gpu_with_xorg_and_our_own_pid() -> None:
    mib = 1024 * 1024
    fake = _FakeNVML(
        compute_procs=[_FakeProc(pid=1001, usedGpuMemory=20_000 * mib)],
        graphics_procs=[_FakeProc(pid=42, usedGpuMemory=4 * mib)],
        device_used_mb=20_582.0,  # 20,000 (ours) + 582 (driver + Xorg) <= 1024 unexplained
        gpu_util=0,
        mem_util=1,
        power_watts=8.5,
    )
    snap = check_gpu_quiescence(
        our_pid=1001,
        proc_name_fn=lambda pid: "Xorg" if pid == 42 else "python",
        nvml_override=fake,
    )
    assert snap.is_quiescent is True
    assert snap.u1_certification == U1Certification.QUIESCENT_CERTIFIED.value
    assert snap.external_compute_pids == ()
    assert snap.external_graphics_pids == ()
    assert snap.our_pid_nvml_used_mb == pytest.approx(20_000.0)
    assert snap.unexplained_vram_mb == pytest.approx(582.0)


def test_quiescence_catches_all_four_contention_vectors() -> None:
    mib = 1024 * 1024

    # 1. External compute PID
    s1 = check_gpu_quiescence(
        our_pid=1001,
        nvml_override=_FakeNVML(compute_procs=[_FakeProc(pid=2002, usedGpuMemory=17_832 * mib)], device_used_mb=18_410),
    )
    assert not s1.is_quiescent
    assert s1.external_compute_pids == (2002,)
    assert "external_compute_pids" in s1.reason

    # 2. Non-Xorg graphics PID and oversized Xorg (> 64 MiB)
    s2a = check_gpu_quiescence(
        our_pid=1001,
        proc_name_fn=lambda pid: "blender" if pid == 3003 else "",
        nvml_override=_FakeNVML(graphics_procs=[_FakeProc(pid=3003, usedGpuMemory=32 * mib)]),
    )
    assert not s2a.is_quiescent
    assert s2a.external_graphics_pids == (3003,)

    s2b = check_gpu_quiescence(
        our_pid=1001,
        proc_name_fn=lambda pid: "Xorg" if pid == 42 else "",
        nvml_override=_FakeNVML(graphics_procs=[_FakeProc(pid=42, usedGpuMemory=128 * mib)]),
    )
    assert not s2b.is_quiescent
    assert s2b.external_graphics_pids == (42,)

    # 3. Hidden container / paused-epoch VRAM conservation check (0% util, 0 visible PIDs, > 1024 MiB used)
    s3 = check_gpu_quiescence(
        our_pid=1001,
        nvml_override=_FakeNVML(device_used_mb=18_400.0, gpu_util=0, mem_util=0),
    )
    assert not s3.is_quiescent
    assert "unexplained_vram_mb" in s3.reason

    # 4. Pre-slice utilization > 2%
    s4 = check_gpu_quiescence(
        our_pid=1001,
        nvml_override=_FakeNVML(device_used_mb=578.0, gpu_util=12, mem_util=0),
    )
    assert not s4.is_quiescent
    assert "util_pct" in s4.reason


def test_measure_profile_isolates_process_vram_and_yields_on_mid_slice_arrival() -> None:
    mib = 1024 * 1024
    # Clean quiescent run: process-local VRAM (1800 MiB) != whole-device VRAM (2378 MiB)
    clean_nvml = _FakeNVML(
        compute_procs=[_FakeProc(pid=1001, usedGpuMemory=1800 * mib)],
        device_used_mb=2378.0,
        gpu_util=0,
        mem_util=0,
        power_watts=120.0,
        sm_clock_mhz=2650.0,
    )
    hw = measure_b1_e2e_profile(
        lambda x: time.sleep(0.005),
        [0, 1, 2],
        warmup=1,
        poll_hz=50.0,
        quiescence_poll_interval_s=0.01,
        require_quiescent=True,
        our_pid=1001,
        nvml_override=clean_nvml,
    )
    assert hw.u1_certification == U1Certification.QUIESCENT_CERTIFIED.value
    assert hw.peak_vram_mb == pytest.approx(1800.0)
    assert hw.device_peak_vram_used_mb == pytest.approx(2378.0)
    assert hw.unexplained_vram_mb_max == pytest.approx(578.0)
    assert hw.external_compute_app_count_max == 0
    assert hw.sm_clock_mhz_max == pytest.approx(2650.0)

    # Pre-slice busy GPU raises GPUContentionError(exit_code=75)
    busy_nvml = _FakeNVML(
        compute_procs=[_FakeProc(pid=9999, usedGpuMemory=17_832 * mib)],
        device_used_mb=18_410.0,
        gpu_util=85,
        mem_util=20,
    )
    with pytest.raises(GPUContentionError) as exc_pre:
        measure_b1_e2e_profile(
            lambda x: x,
            [0, 1],
            warmup=0,
            require_quiescent=True,
            our_pid=1001,
            nvml_override=busy_nvml,
        )
    assert exc_pre.value.exit_code == EXIT_CODE_CONTENTION_YIELD

    # Mid-slice teammate arrival triggers Yield-on-Arrival (exit_code=75)
    mid_nvml = _FakeNVML(
        compute_procs=[_FakeProc(pid=1001, usedGpuMemory=1800 * mib)],
        device_used_mb=2378.0,
        gpu_util=0,
        mem_util=0,
    )

    def _work_and_inject_teammate(idx: int) -> None:
        if idx == 1:
            mid_nvml.compute_procs.append(_FakeProc(pid=8888, usedGpuMemory=16_000 * mib))
            mid_nvml.device_used_mb = 18_378.0
        time.sleep(0.025)

    with pytest.raises(GPUContentionError) as exc_mid:
        measure_b1_e2e_profile(
            _work_and_inject_teammate,
            [0, 1, 2, 3],
            warmup=0,
            poll_hz=50.0,
            quiescence_poll_interval_s=0.01,
            require_quiescent=True,
            our_pid=1001,
            nvml_override=mid_nvml,
        )
    assert exc_mid.value.exit_code == EXIT_CODE_CONTENTION_YIELD


def test_checkpoint_runner_yields_cleanly_and_resumes_with_zero_recompute(tmp_path: Path) -> None:
    mib = 1024 * 1024

    class _CountingAdapter(ActiveVisionAdapter):
        name = "counting_yield_adapter"
        paradigm = "phase2"
        provenance = ProvenanceRecord(name="counting_yield_adapter", tags=frozenset({SupervisionTag.ZERO_SHOT}))

        def __init__(self) -> None:
            self.seen: list[str] = []

        def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
            self.seen.append(sample.sample_id)
            return AdapterOutput(sample_id=sample.sample_id, prediction="A", confidence=0.9)

    img_path = tmp_path / "img.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(img_path)
    samples = [
        InferenceSample(sample_id=f"s{i}", benchmark="demo", image_path=str(img_path), question="q") for i in range(3)
    ]
    adapter = _CountingAdapter()
    runner = CheckpointRunner(adapter, tmp_path / "out.json")

    fake = _FakeNVML(compute_procs=[_FakeProc(pid=1001, usedGpuMemory=1000 * mib)], device_used_mb=1500.0)
    calls = 0

    def _guard() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            # Teammate arrives before sample s1
            fake.compute_procs.append(_FakeProc(pid=7777, usedGpuMemory=12_000 * mib))
            fake.device_used_mb = 13_500.0
        yield_if_gpu_contended(our_pid=1001, nvml_override=fake)

    with pytest.raises(GPUContentionError) as exc:
        runner.run_samples(samples, quiescence_guard=_guard)
    assert exc.value.exit_code == EXIT_CODE_CONTENTION_YIELD
    assert adapter.seen == ["s0"]

    # Teammate finishes -> resume picks up s1 and s2 with zero recompute of s0
    fake.compute_procs = [_FakeProc(pid=1001, usedGpuMemory=1000 * mib)]
    fake.device_used_mb = 1500.0
    outputs = runner.run_samples(
        samples,
        resume=True,
        quiescence_guard=lambda: yield_if_gpu_contended(our_pid=1001, nvml_override=fake),
    )
    assert [o.sample_id for o in outputs] == ["s0", "s1", "s2"]
    assert adapter.seen == ["s0", "s1", "s2"]


def test_profiling_fails_closed_on_nvml_unavailable_and_poll_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-5 regression: require_quiescent/require_nvml must fail closed if NVML fails, and power errors must not mask quiescence."""
    import builtins

    real_import = builtins.__import__

    def _fail_pynvml(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pynvml":
            raise ImportError("simulated missing pynvml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_pynvml)

    with pytest.raises(GPUContentionError) as exc_yield:
        yield_if_gpu_contended(require_nvml=True)
    assert exc_yield.value.exit_code == EXIT_CODE_CONTENTION_YIELD

    with pytest.raises(GPUContentionError) as exc_prof:
        measure_b1_e2e_profile(lambda x: x, [0], warmup=0, require_quiescent=True)
    assert exc_prof.value.exit_code == EXIT_CODE_CONTENTION_YIELD

    # Isolated quiescence polling: even if power query raises, external compute PID must still set contention!
    mib = 1024 * 1024

    class _PowerBrokenNVML(_FakeNVML):
        def nvmlDeviceGetPowerUsage(self, handle: Any) -> int:
            raise RuntimeError("transient NVML power error")

    broken = _PowerBrokenNVML(
        compute_procs=[_FakeProc(pid=1001, usedGpuMemory=1000 * mib)],
        device_used_mb=1500.0,
    )

    def _work_and_contend(idx: int) -> None:
        if idx == 1:
            broken.compute_procs.append(_FakeProc(pid=5555, usedGpuMemory=12_000 * mib))
            broken.device_used_mb = 13_500.0
        time.sleep(0.025)

    with pytest.raises(GPUContentionError) as exc_iso:
        measure_b1_e2e_profile(
            _work_and_contend,
            [0, 1, 2],
            warmup=0,
            poll_hz=50.0,
            quiescence_poll_interval_s=0.01,
            require_quiescent=True,
            our_pid=1001,
            nvml_override=broken,
        )
    assert exc_iso.value.exit_code == EXIT_CODE_CONTENTION_YIELD

    # P1-NEW-5 regression: stop() must NOT swallow final quiescence errors or certify with 0 polls
    class _FinalPollBrokenNVML(_FakeNVML):
        def __init__(self) -> None:
            super().__init__(compute_procs=[_FakeProc(pid=1001, usedGpuMemory=1000 * mib)], device_used_mb=1500.0)
            self._calls = 0

        def nvmlDeviceGetComputeRunningProcesses(self, handle: Any) -> list[_FakeProc]:
            self._calls += 1
            if self._calls >= 2:
                raise RuntimeError("nvml mid/final query failed")
            return super().nvmlDeviceGetComputeRunningProcesses(handle)

    with pytest.raises(GPUContentionError) as exc_final:
        measure_b1_e2e_profile(
            lambda x: x,
            [0],
            warmup=0,
            poll_hz=50.0,
            quiescence_poll_interval_s=10.0,
            require_quiescent=True,
            our_pid=1001,
            nvml_override=_FinalPollBrokenNVML(),
        )
    assert exc_final.value.exit_code == EXIT_CODE_CONTENTION_YIELD
