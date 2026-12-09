"""End-to-end B=1 hardware latency, energy, and shared-GPU quiescence profiling (U1 axis).

Provides:
- `check_gpu_quiescence(...)`: 4-check NVML quiescence predicate (ADR-0005) closing
  external compute, non-Xorg graphics, container/paused-epoch VRAM conservation, and
  pre-slice utilization loopholes.
- `NVMLPowerMonitor`: 50 Hz background power monitor with continuous quiescence polling,
  process-local VRAM isolation, clock/throttle telemetry, and Yield-on-Arrival signaling.
- `measure_b1_e2e_profile(...)`: wall-clock `ms_per_image` and `joules_per_image`
  including CPU image decode, crop, resize, and I/O (`includes_cpu_crop_and_io=True`).
- `GPUContentionError` / `EXIT_CODE_CONTENTION_YIELD = 75` / `yield_if_gpu_contended(...)`.

Zero top-level GPU dependencies: `pynvml` and `torch` are lazy-imported only when invoked.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from avbench.core.invariants import U1Certification
from avbench.core.schema import HardwareProfile, QuiescenceSnapshot

T = TypeVar("T")

EXIT_CODE_CONTENTION_YIELD = 75
DEFAULT_MAX_UNEXPLAINED_VRAM_MB = 1024.0
DEFAULT_MAX_IDLE_UTIL_PCT = 2.0
DEFAULT_XORG_MAX_VRAM_MB = 64.0

# NVML clock throttle reason bitmasks (nvmlClocksThrottleReason*)
_NVML_THROTTLE_SW_POWER_CAP = 0x0000000000000004
_NVML_THROTTLE_HW_THERMAL_SLOWDOWN = 0x0000000000000040
_NVML_THROTTLE_SW_THERMAL_SLOWDOWN = 0x0000000000000020


class GPUContentionError(RuntimeError):
    """Raised when an external GPU workload is detected under strict quiescence governance."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = EXIT_CODE_CONTENTION_YIELD,
        snapshot: QuiescenceSnapshot | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)
        self.snapshot = snapshot


def _default_proc_name(pid: int) -> str:
    """Best-effort OS process name lookup (Linux `/proc/<pid>/comm`, safe fallback elsewhere)."""
    comm_path = Path(f"/proc/{pid}/comm")
    try:
        if comm_path.is_file():
            return comm_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    return ""


def _is_cuda_available() -> bool:
    """Return True iff PyTorch CUDA is available in this runtime (lazy import)."""
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _maybe_reset_cuda_peak_memory() -> None:
    """Reset process-local PyTorch CUDA peak memory trackers at the start of a profiled slice."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _get_process_cuda_vram_mb() -> tuple[float, float]:
    """Return process-local `(max_memory_allocated_mb, max_memory_reserved_mb)` via lazy `torch`."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            res_mb = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            return alloc_mb, res_mb
    except Exception:
        pass
    return 0.0, 0.0


def release_cuda_memory() -> None:
    """Aggressively release process-local CUDA allocator caches when yielding a shared GPU."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_proc_vram_mb(proc_entry: Any) -> float:
    raw = getattr(proc_entry, "usedGpuMemory", 0)
    if raw is None:
        return 0.0
    try:
        val = float(raw)
        # NVML sentinel for unavailable memory is ~2^64-1
        if val < 0.0 or val > 1e15:
            return 0.0
        return val / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _query_quiescence_on_handle(
    nvml: Any,
    handle: Any,
    *,
    our_pid: int | None = None,
    proc_name_fn: Callable[[int], str] | None = None,
    check_util: bool = True,
    max_unexplained_vram_mb: float = DEFAULT_MAX_UNEXPLAINED_VRAM_MB,
    max_idle_util_pct: float = DEFAULT_MAX_IDLE_UTIL_PCT,
    xorg_max_vram_mb: float = DEFAULT_XORG_MAX_VRAM_MB,
) -> QuiescenceSnapshot:
    """Evaluate the 4-check ADR-0005 quiescence predicate against an initialized NVML handle."""
    pid_self = os.getpid() if our_pid is None else int(our_pid)
    resolve_name = _default_proc_name if proc_name_fn is None else proc_name_fn

    comp_procs = list(nvml.nvmlDeviceGetComputeRunningProcesses(handle))
    try:
        gfx_procs = list(nvml.nvmlDeviceGetGraphicsRunningProcesses(handle))
    except Exception:
        gfx_procs = []

    external_compute: list[int] = []
    our_pid_vram_mb = 0.0
    for p in comp_procs:
        pid = int(getattr(p, "pid", -1))
        used_mb = _extract_proc_vram_mb(p)
        if pid == pid_self:
            our_pid_vram_mb = max(our_pid_vram_mb, used_mb)
        elif pid >= 0:
            external_compute.append(pid)

    external_graphics: list[int] = []
    for p in gfx_procs:
        pid = int(getattr(p, "pid", -1))
        used_mb = _extract_proc_vram_mb(p)
        if pid == pid_self:
            our_pid_vram_mb = max(our_pid_vram_mb, used_mb)
            continue
        if pid < 0:
            continue
        pname = resolve_name(pid).lower()
        if pname == "xorg" and used_mb <= xorg_max_vram_mb:
            continue
        external_graphics.append(pid)

    mem = nvml.nvmlDeviceGetMemoryInfo(handle)
    device_vram_used_mb = float(mem.used) / (1024.0 * 1024.0)
    unexplained_vram_mb = max(0.0, device_vram_used_mb - our_pid_vram_mb)

    gpu_util_pct = 0.0
    mem_util_pct = 0.0
    try:
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        gpu_util_pct = float(util.gpu)
        mem_util_pct = float(util.memory)
    except Exception:
        pass

    power_watts = 0.0
    try:
        power_watts = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        pass

    sm_clock_mhz = 0.0
    try:
        clock_sm = getattr(nvml, "NVML_CLOCK_SM", 1)
        sm_clock_mhz = float(nvml.nvmlDeviceGetClockInfo(handle, clock_sm))
    except Exception:
        pass

    sw_power_cap_active = False
    thermal_slowdown_active = False
    try:
        reasons = int(nvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
        sw_power_cap_active = bool(reasons & _NVML_THROTTLE_SW_POWER_CAP)
        thermal_slowdown_active = bool(
            reasons & (_NVML_THROTTLE_HW_THERMAL_SLOWDOWN | _NVML_THROTTLE_SW_THERMAL_SLOWDOWN)
        )
    except Exception:
        pass

    violations: list[str] = []
    if external_compute:
        violations.append(f"external_compute_pids={sorted(external_compute)}")
    if external_graphics:
        violations.append(f"external_graphics_pids={sorted(external_graphics)}")
    if unexplained_vram_mb > max_unexplained_vram_mb:
        violations.append(f"unexplained_vram_mb={unexplained_vram_mb:.1f}>{max_unexplained_vram_mb:.1f}")
    if check_util and (gpu_util_pct > max_idle_util_pct or mem_util_pct > max_idle_util_pct):
        violations.append(f"util_pct=(gpu={gpu_util_pct:.1f},mem={mem_util_pct:.1f})>{max_idle_util_pct:.1f}")

    is_quiescent = len(violations) == 0
    cert = U1Certification.QUIESCENT_CERTIFIED.value if is_quiescent else U1Certification.CONTENTION_DETECTED.value
    return QuiescenceSnapshot(
        is_quiescent=is_quiescent,
        u1_certification=cert,
        external_compute_pids=tuple(sorted(external_compute)),
        external_graphics_pids=tuple(sorted(external_graphics)),
        device_vram_used_mb=device_vram_used_mb,
        our_pid_nvml_used_mb=our_pid_vram_mb,
        unexplained_vram_mb=unexplained_vram_mb,
        gpu_util_pct=gpu_util_pct,
        mem_util_pct=mem_util_pct,
        power_watts=power_watts,
        sm_clock_mhz=sm_clock_mhz,
        sw_power_cap_active=sw_power_cap_active,
        thermal_slowdown_active=thermal_slowdown_active,
        reason="; ".join(violations),
    )


def check_gpu_quiescence(
    *,
    device_index: int = 0,
    our_pid: int | None = None,
    proc_name_fn: Callable[[int], str] | None = None,
    check_util: bool = True,
    max_unexplained_vram_mb: float = DEFAULT_MAX_UNEXPLAINED_VRAM_MB,
    max_idle_util_pct: float = DEFAULT_MAX_IDLE_UTIL_PCT,
    xorg_max_vram_mb: float = DEFAULT_XORG_MAX_VRAM_MB,
    nvml_override: Any = None,
    handle_override: Any = None,
) -> QuiescenceSnapshot:
    """Run the 4-check ADR-0005 GPU quiescence guard (supports injected NVML for CPU tests)."""
    if nvml_override is not None:
        handle = (
            handle_override if handle_override is not None else nvml_override.nvmlDeviceGetHandleByIndex(device_index)
        )
        return _query_quiescence_on_handle(
            nvml_override,
            handle,
            our_pid=our_pid,
            proc_name_fn=proc_name_fn,
            check_util=check_util,
            max_unexplained_vram_mb=max_unexplained_vram_mb,
            max_idle_util_pct=max_idle_util_pct,
            xorg_max_vram_mb=xorg_max_vram_mb,
        )

    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:
        return QuiescenceSnapshot(
            is_quiescent=False,
            u1_certification=U1Certification.UNVERIFIED_LEGACY.value,
            reason="nvml_unavailable",
        )

    nvml_inited = False
    try:
        pynvml.nvmlInit()
        nvml_inited = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        return _query_quiescence_on_handle(
            pynvml,
            handle,
            our_pid=our_pid,
            proc_name_fn=proc_name_fn,
            check_util=check_util,
            max_unexplained_vram_mb=max_unexplained_vram_mb,
            max_idle_util_pct=max_idle_util_pct,
            xorg_max_vram_mb=xorg_max_vram_mb,
        )
    except Exception as exc:
        return QuiescenceSnapshot(
            is_quiescent=False,
            u1_certification=U1Certification.UNVERIFIED_LEGACY.value,
            reason=f"nvml_init_or_query_failed:{type(exc).__name__}",
        )
    finally:
        if nvml_inited:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def yield_if_gpu_contended(
    *,
    monitor: NVMLPowerMonitor | None = None,
    device_index: int = 0,
    our_pid: int | None = None,
    proc_name_fn: Callable[[int], str] | None = None,
    check_util: bool = False,
    max_unexplained_vram_mb: float = DEFAULT_MAX_UNEXPLAINED_VRAM_MB,
    require_nvml: bool = False,
    nvml_override: Any = None,
    handle_override: Any = None,
) -> QuiescenceSnapshot | None:
    """Check for external GPU contention; if detected, release CUDA memory and raise `GPUContentionError`."""
    if monitor is not None:
        if monitor.contention_detected:
            release_cuda_memory()
            monitor.raise_if_contended()
        return monitor.last_quiescence_snapshot

    snap = check_gpu_quiescence(
        device_index=device_index,
        our_pid=our_pid,
        proc_name_fn=proc_name_fn,
        check_util=check_util,
        max_unexplained_vram_mb=max_unexplained_vram_mb,
        nvml_override=nvml_override,
        handle_override=handle_override,
    )
    fail_closed_unverified = require_nvml or _is_cuda_available()
    if not snap.is_quiescent and (
        snap.u1_certification == U1Certification.CONTENTION_DETECTED.value or fail_closed_unverified
    ):
        release_cuda_memory()
        raise GPUContentionError(
            f"GPU contention/unverified NVML detected (Yield-on-Arrival exit {EXIT_CODE_CONTENTION_YIELD}): "
            f"{snap.reason}",
            exit_code=EXIT_CODE_CONTENTION_YIELD,
            snapshot=snap,
        )
    return snap


class NVMLPowerMonitor:
    """50 Hz GPU power monitor with continuous ADR-0005 quiescence polling and process-local VRAM."""

    def __init__(
        self,
        device_index: int = 0,
        poll_hz: float = 50.0,
        fallback_watts: float = 15.0,
        *,
        quiescence_poll_interval_s: float = 0.5,
        our_pid: int | None = None,
        proc_name_fn: Callable[[int], str] | None = None,
        max_unexplained_vram_mb: float = DEFAULT_MAX_UNEXPLAINED_VRAM_MB,
        max_idle_util_pct: float = DEFAULT_MAX_IDLE_UTIL_PCT,
        xorg_max_vram_mb: float = DEFAULT_XORG_MAX_VRAM_MB,
        nvml_override: Any = None,
        handle_override: Any = None,
    ) -> None:
        self.device_index = device_index
        self.poll_interval = 1.0 / max(poll_hz, 1.0)
        self.fallback_watts = float(fallback_watts)
        self.quiescence_poll_interval_s = max(float(quiescence_poll_interval_s), self.poll_interval)
        self.our_pid = our_pid
        self.proc_name_fn = proc_name_fn
        self.max_unexplained_vram_mb = float(max_unexplained_vram_mb)
        self.max_idle_util_pct = float(max_idle_util_pct)
        self.xorg_max_vram_mb = float(xorg_max_vram_mb)
        self._nvml_override = nvml_override
        self._handle_override = handle_override

        self._stop_event = threading.Event()
        self._contention_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples_watts: list[float] = []
        self._device_peak_vram_used_mb: float = 0.0
        self._our_pid_peak_nvml_vram_mb: float = 0.0
        self._process_peak_vram_alloc_mb: float = 0.0
        self._process_peak_vram_reserved_mb: float = 0.0
        self._external_compute_app_count_max: int = 0
        self._external_graphics_app_count_max: int = 0
        self._unexplained_vram_mb_max: float = 0.0
        self._sm_clocks_mhz: list[float] = []
        self._quiescence_polls: int = 0
        self._sw_power_cap_hits: int = 0
        self._thermal_slowdown_hits: int = 0
        self._last_snapshot: QuiescenceSnapshot | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._owns_nvml_init: bool = False
        self._backend: str = "cpu_fallback"
        self._device_name: str = "cpu"
        self._start_time: float = 0.0
        self._elapsed_s: float = 0.0
        self.result: dict[str, Any] | None = None

    @property
    def contention_detected(self) -> bool:
        return self._contention_event.is_set()

    @property
    def last_quiescence_snapshot(self) -> QuiescenceSnapshot | None:
        return self._last_snapshot

    def raise_if_contended(self) -> None:
        if self._contention_event.is_set():
            snap = self._last_snapshot
            reason = snap.reason if snap is not None else "external GPU contention detected"
            raise GPUContentionError(
                f"Mid-slice GPU contention detected (Yield-on-Arrival exit {EXIT_CODE_CONTENTION_YIELD}): {reason}",
                exit_code=EXIT_CODE_CONTENTION_YIELD,
                snapshot=snap,
            )

    def _try_init_nvml(self) -> bool:
        if self._nvml_override is not None:
            self._nvml = self._nvml_override
            self._handle = (
                self._handle_override
                if self._handle_override is not None
                else self._nvml_override.nvmlDeviceGetHandleByIndex(self.device_index)
            )
            raw_name = self._nvml.nvmlDeviceGetName(self._handle)
            self._device_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            self._backend = "nvml"
            self._owns_nvml_init = False
            return True

        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            device_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            self._nvml = pynvml
            self._handle = handle
            self._backend = "nvml"
            self._device_name = device_name
            self._owns_nvml_init = True
            return True
        except Exception:
            self._nvml = None
            self._handle = None
            self._backend = "cpu_fallback"
            self._device_name = "cpu"
            self._owns_nvml_init = False
            return False

    def _record_quiescence_sample(self) -> None:
        if self._nvml is None or self._handle is None:
            return
        snap = _query_quiescence_on_handle(
            self._nvml,
            self._handle,
            our_pid=self.our_pid,
            proc_name_fn=self.proc_name_fn,
            check_util=False,
            max_unexplained_vram_mb=self.max_unexplained_vram_mb,
            max_idle_util_pct=self.max_idle_util_pct,
            xorg_max_vram_mb=self.xorg_max_vram_mb,
        )
        self._last_snapshot = snap
        self._quiescence_polls += 1
        if snap.device_vram_used_mb > self._device_peak_vram_used_mb:
            self._device_peak_vram_used_mb = snap.device_vram_used_mb
        if snap.our_pid_nvml_used_mb > self._our_pid_peak_nvml_vram_mb:
            self._our_pid_peak_nvml_vram_mb = snap.our_pid_nvml_used_mb
        self._external_compute_app_count_max = max(
            self._external_compute_app_count_max, len(snap.external_compute_pids)
        )
        self._external_graphics_app_count_max = max(
            self._external_graphics_app_count_max, len(snap.external_graphics_pids)
        )
        if snap.unexplained_vram_mb > self._unexplained_vram_mb_max:
            self._unexplained_vram_mb_max = snap.unexplained_vram_mb
        if snap.sm_clock_mhz > 0.0:
            self._sm_clocks_mhz.append(snap.sm_clock_mhz)
        if snap.sw_power_cap_active:
            self._sw_power_cap_hits += 1
        if snap.thermal_slowdown_active:
            self._thermal_slowdown_hits += 1
        if not snap.is_quiescent:
            self._contention_event.set()

    def _poll_loop(self) -> None:
        next_q_poll = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            if self._nvml is not None and self._handle is not None:
                try:
                    mw = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle))
                    self._samples_watts.append(mw / 1000.0)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    used_mb = float(mem.used) / (1024.0 * 1024.0)
                    if used_mb > self._device_peak_vram_used_mb:
                        self._device_peak_vram_used_mb = used_mb
                except Exception:
                    self._samples_watts.append(self.fallback_watts)
                if now >= next_q_poll:
                    try:
                        self._record_quiescence_sample()
                    except Exception as exc:
                        self._last_snapshot = QuiescenceSnapshot(
                            is_quiescent=False,
                            u1_certification=U1Certification.CONTENTION_DETECTED.value,
                            reason=f"quiescence_poll_error:{type(exc).__name__}",
                        )
                        self._contention_event.set()
                    next_q_poll = now + self.quiescence_poll_interval_s
            else:
                self._samples_watts.append(self.fallback_watts)
            self._stop_event.wait(self.poll_interval)

    def start(self) -> None:
        """Start background power and continuous quiescence polling."""
        self._samples_watts = []
        self._device_peak_vram_used_mb = 0.0
        self._our_pid_peak_nvml_vram_mb = 0.0
        self._process_peak_vram_alloc_mb = 0.0
        self._process_peak_vram_reserved_mb = 0.0
        self._external_compute_app_count_max = 0
        self._external_graphics_app_count_max = 0
        self._unexplained_vram_mb_max = 0.0
        self._sm_clocks_mhz = []
        self._quiescence_polls = 0
        self._sw_power_cap_hits = 0
        self._thermal_slowdown_hits = 0
        self._last_snapshot = None
        self._stop_event.clear()
        self._contention_event.clear()
        _maybe_reset_cuda_peak_memory()
        self._try_init_nvml()
        self._start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Stop background polling and return summary power, process-local VRAM, and quiescence telemetry."""
        self._elapsed_s = max(time.perf_counter() - self._start_time, 1e-9)
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        # Final post-slice quiescence sample while handle is still active
        if self._nvml is not None and self._handle is not None:
            try:
                self._record_quiescence_sample()
            except Exception as exc:
                self._last_snapshot = QuiescenceSnapshot(
                    is_quiescent=False,
                    u1_certification=U1Certification.CONTENTION_DETECTED.value,
                    reason=f"final_quiescence_poll_error:{type(exc).__name__}",
                )
                self._contention_event.set()
            if self._owns_nvml_init:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
            self._nvml = None
            self._handle = None
            self._owns_nvml_init = False

        alloc_mb, res_mb = _get_process_cuda_vram_mb()
        self._process_peak_vram_alloc_mb = alloc_mb
        self._process_peak_vram_reserved_mb = res_mb
        process_peak_vram_mb = alloc_mb if alloc_mb > 0.0 else self._our_pid_peak_nvml_vram_mb

        mean_watts = sum(self._samples_watts) / len(self._samples_watts) if self._samples_watts else self.fallback_watts
        total_joules = mean_watts * self._elapsed_s
        n_q = max(self._quiescence_polls, 1)
        if self._backend == "nvml":
            if self._contention_event.is_set():
                u1_cert = U1Certification.CONTENTION_DETECTED.value
            elif self._quiescence_polls > 0:
                u1_cert = U1Certification.QUIESCENT_CERTIFIED.value
            else:
                u1_cert = U1Certification.UNVERIFIED_LEGACY.value
        else:
            u1_cert = U1Certification.UNVERIFIED_LEGACY.value

        return {
            "elapsed_s": self._elapsed_s,
            "mean_power_watts": float(mean_watts),
            "total_joules": float(total_joules),
            "peak_vram_mb": float(process_peak_vram_mb),
            "process_peak_vram_alloc_mb": float(self._process_peak_vram_alloc_mb),
            "process_peak_vram_reserved_mb": float(self._process_peak_vram_reserved_mb),
            "device_peak_vram_used_mb": float(self._device_peak_vram_used_mb),
            "u1_certification": u1_cert,
            "external_compute_app_count_max": int(self._external_compute_app_count_max),
            "external_graphics_app_count_max": int(self._external_graphics_app_count_max),
            "unexplained_vram_mb_max": float(self._unexplained_vram_mb_max),
            "sm_clock_mhz_min": float(min(self._sm_clocks_mhz)) if self._sm_clocks_mhz else 0.0,
            "sm_clock_mhz_max": float(max(self._sm_clocks_mhz)) if self._sm_clocks_mhz else 0.0,
            "sw_power_cap_active_frac": float(self._sw_power_cap_hits / n_q),
            "thermal_slowdown_active_frac": float(self._thermal_slowdown_hits / n_q),
            "num_power_samples": len(self._samples_watts),
            "backend": self._backend,
            "device_name": self._device_name,
        }

    def __enter__(self) -> NVMLPowerMonitor:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.result = self.stop()


def _maybe_sync_cuda() -> None:
    """Synchronize CUDA stream if torch.cuda is available and initialized."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def measure_b1_e2e_profile(
    fn: Callable[[T], Any],
    items: Sequence[T],
    *,
    warmup: int = 2,
    device_index: int = 0,
    poll_hz: float = 50.0,
    fallback_watts: float = 15.0,
    require_quiescent: bool = False,
    pre_slice_wait_s: float = 0.0,
    quiescence_poll_interval_s: float = 0.5,
    our_pid: int | None = None,
    proc_name_fn: Callable[[int], str] | None = None,
    nvml_override: Any = None,
    handle_override: Any = None,
) -> HardwareProfile:
    """Measure end-to-end batch-size-1 latency (`ms_per_image`) and energy (`joules_per_image`).

    `fn(item)` MUST include the full CPU image load, crop, resize, and model forward pass so
    the resulting `HardwareProfile` satisfies `includes_cpu_crop_and_io=True`.

    When `require_quiescent=True` on an NVML-backed GPU, enforces the 4-check ADR-0005
    quiescence guard pre-slice and continuously during execution, raising
    `GPUContentionError(exit_code=75)` immediately if an external GPU workload is detected.
    """
    if not items:
        raise ValueError("`items` must be non-empty to measure B=1 end-to-end profile.")

    pre_snap = check_gpu_quiescence(
        device_index=device_index,
        our_pid=our_pid,
        proc_name_fn=proc_name_fn,
        check_util=True,
        nvml_override=nvml_override,
        handle_override=handle_override,
    )
    if pre_slice_wait_s > 0.0 and pre_snap.u1_certification != U1Certification.UNVERIFIED_LEGACY.value:
        time.sleep(pre_slice_wait_s)
        pre_snap = check_gpu_quiescence(
            device_index=device_index,
            our_pid=our_pid,
            proc_name_fn=proc_name_fn,
            check_util=True,
            nvml_override=nvml_override,
            handle_override=handle_override,
        )

    if require_quiescent and not pre_snap.is_quiescent:
        release_cuda_memory()
        raise GPUContentionError(
            f"Pre-slice GPU contention or unverified NVML detected (Yield-on-Arrival exit {EXIT_CODE_CONTENTION_YIELD}): "
            f"{pre_snap.reason}",
            exit_code=EXIT_CODE_CONTENTION_YIELD,
            snapshot=pre_snap,
        )

    n_warmup = min(max(warmup, 0), len(items))
    for i in range(n_warmup):
        fn(items[i])
    _maybe_sync_cuda()

    monitor = NVMLPowerMonitor(
        device_index=device_index,
        poll_hz=poll_hz,
        fallback_watts=fallback_watts,
        quiescence_poll_interval_s=quiescence_poll_interval_s,
        our_pid=our_pid,
        proc_name_fn=proc_name_fn,
        nvml_override=nvml_override,
        handle_override=handle_override,
    )
    monitor.start()
    t0 = time.perf_counter()
    try:
        for item in items:
            fn(item)
            if require_quiescent and monitor.contention_detected:
                break
        _maybe_sync_cuda()
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
    finally:
        stats = monitor.stop()

    if require_quiescent and stats["u1_certification"] != U1Certification.QUIESCENT_CERTIFIED.value:
        release_cuda_memory()
        raise GPUContentionError(
            f"Mid-slice GPU contention or unverified NVML detected (Yield-on-Arrival exit {EXIT_CODE_CONTENTION_YIELD}): "
            f"{monitor.last_quiescence_snapshot.reason if monitor.last_quiescence_snapshot else stats['u1_certification']}",
            exit_code=EXIT_CODE_CONTENTION_YIELD,
            snapshot=monitor.last_quiescence_snapshot,
        )

    u1_cert = str(stats["u1_certification"])
    if pre_snap.u1_certification == U1Certification.CONTENTION_DETECTED.value:
        u1_cert = U1Certification.CONTENTION_DETECTED.value

    n = len(items)
    ms_per_image = (elapsed_s * 1000.0) / n
    joules_per_image = (stats["mean_power_watts"] * elapsed_s) / n

    return HardwareProfile(
        ms_per_image=float(ms_per_image),
        joules_per_image=float(joules_per_image),
        includes_cpu_crop_and_io=True,
        mean_power_watts=float(stats["mean_power_watts"]),
        peak_vram_mb=float(stats["peak_vram_mb"]),
        num_samples=n,
        backend=str(stats["backend"]),
        device_name=str(stats["device_name"]),
        process_peak_vram_alloc_mb=float(stats["process_peak_vram_alloc_mb"]),
        process_peak_vram_reserved_mb=float(stats["process_peak_vram_reserved_mb"]),
        device_peak_vram_used_mb=float(stats["device_peak_vram_used_mb"]),
        u1_certification=u1_cert,
        external_compute_app_count_max=max(
            int(stats["external_compute_app_count_max"]), len(pre_snap.external_compute_pids)
        ),
        external_graphics_app_count_max=max(
            int(stats["external_graphics_app_count_max"]), len(pre_snap.external_graphics_pids)
        ),
        unexplained_vram_mb_max=max(float(stats["unexplained_vram_mb_max"]), float(pre_snap.unexplained_vram_mb)),
        pre_slice_gpu_util_pct=float(pre_snap.gpu_util_pct),
        pre_slice_mem_util_pct=float(pre_snap.mem_util_pct),
        baseline_power_watts=float(pre_snap.power_watts),
        sm_clock_mhz_min=float(stats["sm_clock_mhz_min"]),
        sm_clock_mhz_max=float(stats["sm_clock_mhz_max"]),
        sw_power_cap_active_frac=float(stats["sw_power_cap_active_frac"]),
        thermal_slowdown_active_frac=float(stats["thermal_slowdown_active_frac"]),
    )
