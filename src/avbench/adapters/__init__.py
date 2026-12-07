"""Adapter base interface and plugin registry for active-vision paradigms."""

from avbench.adapters.base import (
    ADAPTER_REGISTRY,
    ActiveVisionAdapter,
    get_adapter,
    list_adapters,
    register_adapter,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "ActiveVisionAdapter",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
