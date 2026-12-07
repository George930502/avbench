"""End-to-end B=1 hardware latency and energy profiling (U1 axis).

Provides `NVMLPowerMonitor` (50 Hz background polling with graceful CPU/no-NVML
fallback on macOS/CPU-only environments) and `measure_b1_e2e_profile(...)` which
strictly measures wall-clock `ms_per_image` and `joules_per_image` including
CPU image decode, crop, resize, and I/O (`includes_cpu_crop_and_io=True`).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from avbench.core.schema import HardwareProfile

T = TypeVar("T")


class NVMLPowerMonitor:
    """50 Hz GPU power monitor via `pynvml` with graceful fallback when NVML is unavailable."""

    def __init__(
        self,
        device_index: int = 0,
        poll_hz: float = 50.0,
        fallback_watts: float = 15.0,
    ) -> None:
        self.device_index = device_index
        self.poll_interval = 1.0 / max(poll_hz, 1.0)
        self.fallback_watts = float(fallback_watts)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples_watts: list[float] = []
        self._peak_vram_mb: float = 0.0
        self._nvml: Any = None
        self._handle: Any = None
        self._backend: str = "cpu_fallback"
        self._device_name: str = "cpu"
        self._start_time: float = 0.0
        self._elapsed_s: float = 0.0

    def _try_init_nvml(self) -> bool:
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
            return True
        except Exception:
            self._nvml = None
            self._handle = None
            self._backend = "cpu_fallback"
            self._device_name = "cpu"
            return False

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._nvml is not None and self._handle is not None:
                try:
                    mw = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle))
                    self._samples_watts.append(mw / 1000.0)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    used_mb = float(mem.used) / (1024.0 * 1024.0)
                    if used_mb > self._peak_vram_mb:
                        self._peak_vram_mb = used_mb
                except Exception:
                    self._samples_watts.append(self.fallback_watts)
            else:
                self._samples_watts.append(self.fallback_watts)
            self._stop_event.wait(self.poll_interval)

    def start(self) -> None:
        """Start background power polling."""
        self._samples_watts = []
        self._peak_vram_mb = 0.0
        self._stop_event.clear()
        self._try_init_nvml()
        self._start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Stop background polling and return summary power/energy statistics."""
        self._elapsed_s = max(time.perf_counter() - self._start_time, 1e-9)
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None

        mean_watts = sum(self._samples_watts) / len(self._samples_watts) if self._samples_watts else self.fallback_watts
        total_joules = mean_watts * self._elapsed_s
        return {
            "elapsed_s": self._elapsed_s,
            "mean_power_watts": float(mean_watts),
            "total_joules": float(total_joules),
            "peak_vram_mb": float(self._peak_vram_mb),
            "num_power_samples": len(self._samples_watts),
            "backend": self._backend,
            "device_name": self._device_name,
        }

    def __enter__(self) -> NVMLPowerMonitor:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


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
) -> HardwareProfile:
    """Measure end-to-end batch-size-1 latency (`ms_per_image`) and energy (`joules_per_image`).

    `fn(item)` MUST include the full CPU image load, crop, resize, and model forward pass so
    the resulting `HardwareProfile` satisfies `includes_cpu_crop_and_io=True`.
    """
    if not items:
        raise ValueError("`items` must be non-empty to measure B=1 end-to-end profile.")

    n_warmup = min(max(warmup, 0), len(items))
    for i in range(n_warmup):
        fn(items[i])
    _maybe_sync_cuda()

    monitor = NVMLPowerMonitor(device_index=device_index, poll_hz=poll_hz, fallback_watts=fallback_watts)
    monitor.start()
    t0 = time.perf_counter()
    for item in items:
        fn(item)
    _maybe_sync_cuda()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    stats = monitor.stop()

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
    )
