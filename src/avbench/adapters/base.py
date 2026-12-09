"""Plugin-by-Paradigm adapter interface and global registry.

Teammates and Phase 2 methods implement a single `ActiveVisionAdapter` subclass
(~100 lines) and register it via `@register_adapter("my_method")` to run through
the complete Six-Axis (U1-U6) forensic evaluation harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import TypeVar

from PIL import Image

from avbench.core.invariants import ProvenanceRecord
from avbench.core.schema import AdapterOutput, InferenceSample

AdapterT = TypeVar("AdapterT", bound="ActiveVisionAdapter")


class ActiveVisionAdapter(ABC):
    """Abstract base class for all active-vision and passive-baseline adapters."""

    name: str
    paradigm: str  # e.g., "dedicated", "vlm_training_free", "vlm_trained", "passive", "phase2"
    provenance: ProvenanceRecord

    @abstractmethod
    def predict(self, sample: InferenceSample, image: Image.Image) -> AdapterOutput:
        """Run inference on a single zero-leakage `InferenceSample` and decoded PIL `Image`.

        Implementations MUST NEVER read ground-truth labels or bounding boxes.
        """


ADAPTER_REGISTRY: dict[str, type[ActiveVisionAdapter]] = {}


def register_adapter(name: str | None = None) -> Callable[[type[AdapterT]], type[AdapterT]]:
    """Class decorator registering an `ActiveVisionAdapter` subclass by name."""

    def decorator(cls: type[AdapterT]) -> type[AdapterT]:
        if not (isinstance(cls, type) and issubclass(cls, ActiveVisionAdapter)):
            raise TypeError(f"{cls!r} must subclass ActiveVisionAdapter")
        key = name or getattr(cls, "name", None) or cls.__name__
        if key in ADAPTER_REGISTRY and ADAPTER_REGISTRY[key] is not cls:
            raise ValueError(f"Adapter '{key}' is already registered by {ADAPTER_REGISTRY[key].__name__}")
        ADAPTER_REGISTRY[key] = cls
        return cls

    return decorator


def get_adapter(name: str) -> type[ActiveVisionAdapter]:
    """Look up a registered `ActiveVisionAdapter` class by name."""
    if name not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown adapter '{name}'. Registered adapters: {sorted(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[name]


def list_adapters() -> list[str]:
    """Return sorted names of all registered adapters."""
    return sorted(ADAPTER_REGISTRY.keys())


def discover_entry_point_adapters(group: str = "avbench.adapters") -> list[str]:
    """Load external adapter plugins registered via ``pyproject.toml`` entry points.

    Each entry point should resolve to an ``ActiveVisionAdapter`` subclass (or a
    module that registers adapters via ``@register_adapter`` on import). Returns the
    names of newly registered adapters.
    """
    before = set(ADAPTER_REGISTRY.keys())
    for ep in entry_points(group=group):
        loaded = ep.load()
        if isinstance(loaded, type) and issubclass(loaded, ActiveVisionAdapter):
            if ep.name not in ADAPTER_REGISTRY:
                ADAPTER_REGISTRY[ep.name] = loaded
    return sorted(set(ADAPTER_REGISTRY.keys()) - before)
