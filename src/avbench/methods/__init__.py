"""Reserved namespace for Phase 2 original active-vision methods.

All Phase 2 algorithms should subclass `avbench.adapters.ActiveVisionAdapter`,
declare their explicit `ProvenanceRecord`, and register via `@register_adapter(...)`
so they automatically inherit the full U1-U6 forensic evaluation harness and
Charter v4.0 scientific invariant gates.
"""

__all__: list[str] = []
