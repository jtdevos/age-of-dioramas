"""Locate local AoE2:DE sprite (.sld/.smx) and terrain texture (.dds) directories."""

from __future__ import annotations

from pathlib import Path

from aoe2previewz.models import ObjectKind, TerrainKind
from aoe2previewz.steam import _candidate_aoe2de_roots

_GRAPHICS_SUBDIRS: tuple[Path, ...] = (
    Path("AgeOfEmpires2Data/resources/_common/drs/graphics"),
    Path("resources/_common/drs/graphics"),
    Path("drs/graphics"),
    Path("graphics"),
)

_TERRAIN_SUBDIRS: tuple[Path, ...] = (
    Path("AgeOfEmpires2Data/resources/_common/terrain/textures/2x"),
    Path("AgeOfEmpires2Data/resources/_common/terrain/textures/1x"),
    Path("AgeOfEmpires2Data/resources/_common/terrain/textures"),
    Path("resources/_common/terrain/textures/2x"),
    Path("resources/_common/terrain/textures/1x"),
    Path("resources/_common/terrain/textures"),
    Path("terrain/textures/2x"),
    Path("terrain/textures/1x"),
    Path("terrain/textures"),
    Path("textures/2x"),
    Path("textures"),
)

OBJECT_SPRITE_CANDIDATES: dict[ObjectKind, tuple[str, ...]] = {
    ObjectKind.TOWN_CENTER: (
        "b_west_town_center_age2_x1.sld",
        "b_west_town_center_age2_main_x1.sld",
        "b_medi_town_center_age2_x1.sld",
    ),
    ObjectKind.CASTLE: (
        "b_west_castle_age3_x1.sld",
        "b_medi_castle_age3_x1.sld",
        "b_east_castle_age3_x1.sld",
    ),
    ObjectKind.WATCH_TOWER: (
        "b_west_tower_age2_x1.sld",
        "b_west_tower_age3_x1.sld",
        "b_medi_tower_age2_x1.sld",
    ),
    ObjectKind.HOUSE: (
        "b_west_house_age2_x1.sld",
        "b_west_house_age3_x1.sld",
        "b_medi_house_age2_x1.sld",
    ),
    ObjectKind.MILL: (
        "b_west_mill_age2_x1.sld",
        "b_west_mill_age3_x1.sld",
        "b_medi_mill_age2_x1.sld",
    ),
    ObjectKind.BARRACKS: (
        "b_west_barracks_age2_x1.sld",
        "b_west_barracks_age3_x1.sld",
    ),
    ObjectKind.STONE_WALL: (
        "b_west_wall_stone_x1.sld",
        "b_medi_wall_stone_x1.sld",
        "b_east_wall_stone_x1.sld",
    ),
    ObjectKind.PALISADE_WALL: (
        "b_dark_wall_palisade_x1.sld",
        "b_archaic_wall_palisade_x1.sld",
    ),
    ObjectKind.GOLD: ("n_mine_gold_x1.sld", "n_mine_gold_66_x1.sld"),
    ObjectKind.STONE: ("n_mine_stone_x1.sld", "n_mine_stone_66_x1.sld"),
    ObjectKind.FORAGE: ("n_forage_bush_x1.sld", "n_forage_fruit_x1.sld"),
    ObjectKind.RELIC: ("u_misc_relic_x1.sld",),
    ObjectKind.TREE_OAK: ("n_tree_oak_x1.sld",),
    ObjectKind.TREE_PINE: ("n_tree_pine_x1.sld",),
    ObjectKind.TREE_PALM: ("n_tree_palm_x1.sld",),
    ObjectKind.TREE_JUNGLE: ("n_tree_jungle_x1.sld",),
    ObjectKind.TREE_BAMBOO: ("n_tree_bamboo_x1.sld",),
    ObjectKind.TREE_SNOW: ("n_tree_snow_pine_x1.sld", "n_tree_snow_autumn_oak_x1.sld"),
    ObjectKind.STRAGGLER_TREE: ("n_tree_oak_x1.sld",),
    ObjectKind.SHEEP: ("a_herd_sheep_idleA_x1.sld",),
    ObjectKind.BOAR: ("a_hunt_boar_idleA_x1.sld",),
    ObjectKind.DEER: ("a_hunt_deer_idleA_x1.sld",),
    ObjectKind.WOLF: ("a_pred_wolf_idleA_x1.sld",),
}

DEFAULT_OBJECT_FRAME: dict[ObjectKind, int] = {
    ObjectKind.TREE_PINE: 3,
    ObjectKind.TREE_SNOW: 3,
    ObjectKind.TREE_JUNGLE: 3,
}

TERRAIN_TEXTURE_CANDIDATES: dict[TerrainKind, tuple[str, ...]] = {
    TerrainKind.GRASS: ("g_gr8.dds", "g_gr9.dds", "g_gr1.dds", "g_gr2.dds"),
    TerrainKind.GRASS_2: ("g_gr9.dds", "g_gr8.dds"),
    TerrainKind.GRASS_3: ("g_gr8.dds", "g_gr9.dds"),
    TerrainKind.GRASS_SNOW: ("g_sno.dds", "g_gr8.dds"),
    TerrainKind.DESERT: ("g_qs.dds", "g_qs2.dds"),
    TerrainKind.SAND: ("g_qs2.dds", "g_qs.dds"),
    TerrainKind.SNOW: ("g_sno.dds",),
    TerrainKind.BEACH: ("g_bc2.dds", "g_bc3.dds", "g_bc4.dds"),
    TerrainKind.WATER: ("g_wtr.dds", "g_wt2.dds", "g_wt3.dds"),
    TerrainKind.MED_WATER: ("g_wt3.dds", "g_wt4.dds", "g_wtr.dds"),
    TerrainKind.DEEP_WATER: ("g_wt5.dds", "g_wt6.dds", "g_wtr.dds"),
    TerrainKind.SHALLOW: ("g_wt2.dds", "g_wtr.dds"),
    TerrainKind.ROAD: ("g_r01.dds", "g_gravel_default.dds"),
    TerrainKind.ROAD_GRAVEL: ("g_gravel_default.dds", "g_r01.dds"),
    TerrainKind.ROCK: ("g_rck.dds",),
    TerrainKind.FOREST: ("g_for.dds", "g_fo2.dds"),
    TerrainKind.PINE_FOREST: ("g_fo2.dds", "g_for.dds"),
}


def _find_asset_subdir(steam_dir: Path | None, subdirs: tuple[Path, ...], marker_suffixes: tuple[str, ...]) -> Path | None:
    """Resolve a local AoE2:DE asset directory from steam_dir or known Steam/CrossOver roots."""
    roots: list[Path] = []
    if steam_dir is not None:
        expanded = steam_dir.expanduser()
        roots.append(expanded)
    for cand_root, _ in _candidate_aoe2de_roots(steam_dir):
        if cand_root not in roots:
            roots.append(cand_root)

    for root in roots:
        if not root.is_dir():
            continue
        for rel in subdirs:
            candidate = root / rel
            if candidate.is_dir():
                return candidate
        # Allow passing the exact asset directory itself (contains .sld/.smx or .dds files)
        try:
            for child in root.iterdir():
                if child.is_file() and child.suffix.lower() in marker_suffixes:
                    return root
                break
        except OSError:
            continue
    return None


def find_graphics_dir(steam_dir: Path | None = None) -> Path | None:
    """Return the local AoE2:DE graphics directory containing `.sld`/`.smx` sprites, or `None`."""
    return _find_asset_subdir(steam_dir, _GRAPHICS_SUBDIRS, (".sld", ".smx"))


def find_terrain_dir(steam_dir: Path | None = None) -> Path | None:
    """Return the local AoE2:DE terrain texture directory containing `.dds` files, or `None`."""
    return _find_asset_subdir(steam_dir, _TERRAIN_SUBDIRS, (".dds",))


def _resolve_candidate_file(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        direct = directory / name
        if direct.is_file():
            return direct
    # Case-insensitive fallback if filesystem is case-sensitive
    try:
        by_lower = {p.name.lower(): p for p in directory.iterdir() if p.is_file()}
    except OSError:
        return None
    for name in names:
        found = by_lower.get(name.lower())
        if found is not None:
            return found
    return None


def locate_object_sprite(kind: ObjectKind, *, steam_dir: Path | None = None) -> Path | None:
    """Locate the local `.sld` sprite path for an `ObjectKind`, or `None` if unavailable."""
    candidates = OBJECT_SPRITE_CANDIDATES.get(kind)
    if not candidates:
        return None
    gfx_dir = find_graphics_dir(steam_dir)
    if gfx_dir is None:
        return None
    return _resolve_candidate_file(gfx_dir, candidates)


def locate_terrain_texture(kind: TerrainKind, *, steam_dir: Path | None = None) -> Path | None:
    """Locate the local `.dds` terrain texture path for a `TerrainKind`, or `None` if unavailable."""
    candidates = TERRAIN_TEXTURE_CANDIDATES.get(kind)
    if not candidates:
        return None
    terrain_dir = find_terrain_dir(steam_dir)
    if terrain_dir is None:
        return None
    return _resolve_candidate_file(terrain_dir, candidates)
