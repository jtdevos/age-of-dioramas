"""Offline AoE2:DE map knowledge base and MapGrid intelligence analyzer."""

from aoe2previewz.knowledge.loader import (
    VALID_ARCHETYPES,
    CivPick,
    MapIntel,
    ResourceProfile,
    count_grid_resources,
    get_map_intel,
    infer_map_size,
    list_curated_maps,
    normalize_map_key,
)

__all__ = [
    "VALID_ARCHETYPES",
    "CivPick",
    "MapIntel",
    "ResourceProfile",
    "count_grid_resources",
    "get_map_intel",
    "infer_map_size",
    "list_curated_maps",
    "normalize_map_key",
]
