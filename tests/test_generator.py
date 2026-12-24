"""Tests for deterministic preview map generation."""

from pathlib import Path

import numpy as np

from aoe2previewz.models import MapSize, ObjectKind, TerrainKind
from aoe2previewz.rms.constants import resolve_object, resolve_terrain
from aoe2previewz.rms.generator import generate_map_from_rms
from aoe2previewz.rms.parser import parse_rms_file, parse_rms_text

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def test_generate_arabia_deterministic() -> None:
    path = FIXTURES_DIR / "Arabia.rms"
    s1 = parse_rms_file(path, seed=123, map_size=MapSize.TINY, players=4)
    s2 = parse_rms_file(path, seed=123, map_size=MapSize.TINY, players=4)

    g1 = generate_map_from_rms(s1, map_size=MapSize.TINY, players=4, seed=123)
    g2 = generate_map_from_rms(s2, map_size=MapSize.TINY, players=4, seed=123)

    assert np.array_equal(g1.terrain, g2.terrain)
    assert np.array_equal(g1.elevation, g2.elevation)
    assert len(g1.player_starts) == 4
    assert g1.elevation.max() > 0.5


def test_generate_arena_has_walls() -> None:
    path = FIXTURES_DIR / "Arena.rms"
    script = parse_rms_file(path, seed=7, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=7)

    walls = [o for o in grid.objects if o.kind == ObjectKind.STONE_WALL]
    assert len(walls) > 20


def test_generate_islands_has_water_and_fish() -> None:
    path = FIXTURES_DIR / "Islands.rms"
    script = parse_rms_file(path, seed=11, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=11)

    stats = grid.summary_stats()
    assert float(stats["water_pct"]) > 25.0
    fish = [o for o in grid.objects if o.kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH)]
    assert len(fish) > 5


def test_generate_gold_rush_has_center_desert_and_gold() -> None:
    path = FIXTURES_DIR / "Gold Rush.rms"
    script = parse_rms_file(path, seed=21, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=21)

    desert_count = int((grid.terrain == int(TerrainKind.DESERT)).sum())
    assert desert_count > 100
    gold_objs = [o for o in grid.objects if o.kind == ObjectKind.GOLD]
    assert len(gold_objs) > 20


def test_resolve_generic_de_object_names() -> None:
    cases = {
        "HERDABLE_A": ObjectKind.SHEEP,
        "HERDABLE_B": ObjectKind.SHEEP,
        "HERDABLE_SMALL_A": ObjectKind.SHEEP,
        "HERDABLE_SMALL_B": ObjectKind.SHEEP,
        "HUNTABLE": ObjectKind.DEER,
        "HUNTABLE_A": ObjectKind.DEER,
        "HUNTABLE_SMALL_A": ObjectKind.DEER,
        "LUREABLE_A": ObjectKind.BOAR,
        "LURABLE_A": ObjectKind.BOAR,
        "LURABLE_B": ObjectKind.BOAR,
        "PREDATOR_A": ObjectKind.WOLF,
        "STRAGGLER": ObjectKind.STRAGGLER_TREE,
        "STRAGGLER_SPAWN": ObjectKind.STRAGGLER_TREE,
        "NERITIC_A": ObjectKind.FISH,
    }
    for name, expected in cases.items():
        assert resolve_object(name) == expected
        # Fallback to symbol name even when a #const points at an unmapped numeric DLC ID
        assert resolve_object(name, {name: "99999"}) == expected


def test_generate_generic_de_wildlife_objects() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_player_lands
{
  terrain_type GRASS
  land_percent 70
  base_size 14
}
create_land
{
  terrain_type WATER
  land_percent 18
  land_position 50 50
}

<OBJECTS_GENERATION>
create_object TOWN_CENTER
{
  set_place_for_every_player
  max_distance_to_players 0
}
create_object HERDABLE_A
{
  number_of_objects 4
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 6
  max_distance_to_players 10
}
create_object HUNTABLE_A
{
  number_of_objects 3
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 12
  max_distance_to_players 18
}
create_object LUREABLE_A
{
  number_of_objects 1
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 12
  max_distance_to_players 18
}
create_object LURABLE_A
{
  number_of_objects 1
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 12
  max_distance_to_players 18
}
create_object PREDATOR_A
{
  number_of_objects 2
  number_of_groups 2
  set_gaia_object_only
  min_distance_to_players 20
}
create_object STRAGGLER
{
  number_of_objects 5
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 4
  max_distance_to_players 8
}
create_object NERITIC_A
{
  number_of_objects 6
  set_gaia_object_only
}
"""
    script = parse_rms_text(rms_text, name="GenericDE", seed=42, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=42)
    kinds = {o.kind for o in grid.objects}

    assert ObjectKind.SHEEP in kinds
    assert ObjectKind.DEER in kinds
    assert ObjectKind.BOAR in kinds
    assert ObjectKind.WOLF in kinds
    assert ObjectKind.STRAGGLER_TREE in kinds
    assert ObjectKind.FISH in kinds


def test_resolve_de_terrain_ids_and_object_aliases() -> None:
    terrain_cases = {
        "110": TerrainKind.FOREST,
        "113": TerrainKind.BAMBOO,
        "128": TerrainKind.JUNGLE,
        "131": TerrainKind.PINE_FOREST,
        "132": TerrainKind.SNOW_FOREST,
        "55": TerrainKind.MANGROVE_SHALLOW,
        "106": TerrainKind.FOREST,
        "44": TerrainKind.GRASS_3,
        "50": TerrainKind.ACACIA_FOREST,
    }
    for tok, expected in terrain_cases.items():
        assert resolve_terrain(tok) == expected

    assert resolve_object("KERICEK") == ObjectKind.FORAGE
    assert resolve_object("MELKARYBA") == ObjectKind.SHORE_FISH
    assert resolve_object("HERDCHICKEN_A") == ObjectKind.SHEEP


def test_direct_placement_forest_wall_and_team_separation() -> None:
    rms_text = """
<PLAYER_SETUP>
direct_placement

<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type GRASS
  land_percent 1
  base_size 10
  land_position 20 25
  assign_to AT_TEAM 1 0 0
}
create_land {
  terrain_type GRASS
  land_percent 1
  base_size 10
  land_position 20 75
  assign_to AT_TEAM 1 0 0
}
create_land {
  terrain_type GRASS
  land_percent 1
  base_size 10
  land_position 80 25
  assign_to AT_TEAM -10 0 0
}
create_land {
  terrain_type GRASS
  land_percent 1
  base_size 10
  land_position 80 75
  assign_to AT_TEAM -10 0 0
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 0
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 15
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 30
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 45
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 60
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 75
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 90
}
create_land {
  terrain_type FOREST
  land_percent 0
  base_size 8
  border_fuzziness 50
  land_position 50 100
}
"""
    script = parse_rms_text(rms_text, name="DirectWall", seed=42, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=42)

    stats = grid.summary_stats()
    assert float(stats["forest_pct"]) >= 9.0

    # Forest wall reaches both y=0 and y=size-1 borders
    assert (grid.terrain[0, :] == int(TerrainKind.FOREST)).any()
    assert (grid.terrain[grid.size - 1, :] == int(TerrainKind.FOREST)).any()

    # Teams are placed on opposite sides of the x=60 forest divide
    t1 = [ps for ps in grid.player_starts if ps.team_id == 1]
    t2 = [ps for ps in grid.player_starts if ps.team_id == 2]
    assert len(t1) == 2 and len(t2) == 2
    assert all(ps.x < grid.size * 0.4 for ps in t1)
    assert all(ps.x > grid.size * 0.6 for ps in t2)


def test_zone_by_team_avoidance_preserves_dividing_corridor() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain DIRT
create_player_lands {
  terrain_type GRASS
  land_percent 100
  base_size 10
  circle_radius 35 0
  other_zone_avoidance_distance 24
  set_zone_by_team
}

<TERRAIN_GENERATION>
create_terrain FOREST {
  base_terrain DIRT
  land_percent 100
  number_of_clumps 100
}
"""
    script = parse_rms_text(rms_text, name="TeamCorridor", seed=17, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=17)

    forest_tiles = int((grid.terrain == int(TerrainKind.FOREST)).sum())
    assert forest_tiles > 500


def test_terrain_mask_1_is_non_destructive() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_player_lands {
  terrain_type GRASS
  land_percent 100
  base_size 10
}
create_land {
  terrain_type WATER
  land_percent 15
  land_position 50 50
}

<TERRAIN_GENERATION>
create_terrain FOREST {
  base_terrain GRASS
  land_percent 12
  number_of_clumps 8
}
create_terrain LEAVES {
  base_terrain GRASS
  land_percent 20
  number_of_clumps 6
}
create_terrain GRASS {
  base_terrain FOREST
  land_percent 100
  number_of_clumps 100
  terrain_mask 1
}
create_terrain BEACH {
  base_terrain WATER
  land_percent 100
  number_of_clumps 100
  terrain_mask 1
}
create_terrain GRASS {
  base_terrain LEAVES
  land_percent 100
  number_of_clumps 100
  terrain_mask 1
}
"""
    script = parse_rms_text(rms_text, name="MaskNonDestructive", seed=5, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=5)

    assert (grid.terrain == int(TerrainKind.FOREST)).sum() > 200
    assert (grid.terrain == int(TerrainKind.WATER)).sum() > 200
    assert (grid.terrain == int(TerrainKind.LEAVES)).sum() > 100


def test_placeholder_terrain_tokens_stay_distinct_across_stages() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type 83
  land_percent 100
  land_position 50 50
}
create_land {
  terrain_type PLACEHOLDER_TERRAIN
  number_of_tiles 600
  land_position 25 25
}
create_land {
  terrain_type SPAWN_FOREST
  number_of_tiles 600
  land_position 75 75
}

<TERRAIN_GENERATION>
create_terrain DESERT {
  base_terrain PLACEHOLDER_TERRAIN
  land_percent 100
}
create_terrain PINE_FOREST {
  base_terrain SPAWN_FOREST
  land_percent 100
}
create_terrain WATER {
  base_terrain 97
  land_percent 100
}
"""
    script = parse_rms_text(rms_text, name="Placeholders", seed=9, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=9)

    assert (grid.terrain == int(TerrainKind.DESERT)).sum() > 250
    assert (grid.terrain == int(TerrainKind.PINE_FOREST)).sum() > 250
    # Placeholder 97 was never painted, so it must NOT match GRASS or 83 and turn into water.
    assert (grid.terrain == int(TerrainKind.WATER)).sum() == 0
    # Background slot 83 resolves to GRASS without being overwritten by DESERT or PINE_FOREST.
    assert (grid.terrain == int(TerrainKind.GRASS)).sum() > 5000


def test_base_elevation_height_limits_and_flat_terrain_only() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_player_lands {
  terrain_type DIRT
  number_of_tiles 700
  base_size 8
  base_elevation 7
  circle_radius 30
}

<TERRAIN_GENERATION>
create_terrain SNOW {
  base_terrain DIRT
  land_percent 100
  height_limits 6 7
  set_flat_terrain_only
}
create_terrain ROAD {
  base_terrain GRASS
  land_percent 100
  height_limits 5 7
}
create_terrain DESERT {
  base_terrain GRASS
  land_percent 100
  height_limits 0 0
}
"""
    script = parse_rms_text(rms_text, name="MesaTest", seed=17, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=17)

    # Elevated player plateaus (including right under TCs) must stay near elevation 7.
    for ps in grid.player_starts:
        assert grid.elevation[int(round(ps.y)), int(round(ps.x))] >= 6.0

    # Flat plateau tops turned SNOW; low-ground GRASS turned DESERT; ROAD only allowed where elev >= 5.
    assert (grid.terrain == int(TerrainKind.SNOW)).sum() > 150
    assert (grid.terrain == int(TerrainKind.DESERT)).sum() > 5000
    road_mask = grid.terrain == int(TerrainKind.ROAD)
    assert int(road_mask.sum()) < 20
    if road_mask.any():
        assert bool((np.rint(grid.elevation[road_mask]) >= 5).all())


def test_high_border_corner_lands_stay_confined() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type WATER
  land_percent 100
  left_border 80
  top_border 80
}
create_land {
  terrain_type WATER
  land_percent 100
  right_border 80
  bottom_border 80
}
create_player_lands {
  terrain_type GRASS
  land_percent 10
  base_size 6
  circle_radius 28
}
"""
    script = parse_rms_text(rms_text, name="CornerLakes", seed=3, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=3)

    water_pct = float(grid.summary_stats()["water_pct"])
    # Two 20% x 20% corners = ~8% total water (previously clamped to 45%, flooding >55%).
    assert 4.0 <= water_pct <= 12.0


def test_competitive_growth_preserves_inner_ring_and_land_ids() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain DESERT
create_land {
  terrain_type WATER
  land_percent 100
  base_size 4
  left_border 40
  right_border 40
  top_border 40
  bottom_border 40
  land_position 50 50
  land_id 10
}
create_land {
  terrain_type PALM_DESERT
  land_percent 100
  base_size 2
  left_border 25
  right_border 25
  top_border 25
  bottom_border 25
  land_position 32 32
  land_id 20
}
create_land {
  terrain_type PALM_DESERT
  land_percent 100
  base_size 2
  left_border 25
  right_border 25
  top_border 25
  bottom_border 25
  land_position 68 68
  land_id 20
}
create_player_lands {
  terrain_type DESERT
  number_of_tiles 600
  base_size 6
  set_circular_base
  other_zone_avoidance_distance 2
  circle_radius 36
}
"""
    script = parse_rms_text(rms_text, name="OasisRing", seed=13, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=13)

    assert grid.land_ids is not None
    assert grid.land_ids.shape == (grid.size, grid.size)
    inner_mask = grid.land_ids == 10
    ring_mask = grid.land_ids == 20
    assert int(inner_mask.sum()) > 150
    assert int(ring_mask.sum()) > 500
    # Inner land remains water (not overwritten by ring lands), and ring remains palm forest.
    assert (grid.terrain[inner_mask] == int(TerrainKind.WATER)).mean() > 0.90
    assert (grid.terrain[ring_mask] == int(TerrainKind.PALM_FOREST)).mean() > 0.90


def test_circular_base_and_clumping_factor_are_deterministic() -> None:
    def _run(extra: str) -> np.ndarray:
        rms = f"""
<LAND_GENERATION>
base_terrain WATER
create_land {{
  terrain_type GRASS
  number_of_tiles 900
  base_size 8
  land_position 50 50
  {extra}
}}
"""
        script = parse_rms_text(rms, name="ShapeTest", seed=21, map_size=MapSize.TINY, players=2)
        return generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=21).terrain

    circ_a = _run("set_circular_base\nclumping_factor 30")
    circ_b = _run("set_circular_base\nclumping_factor 30")
    loose = _run("clumping_factor 4")

    assert np.array_equal(circ_a, circ_b)
    assert (circ_a == int(TerrainKind.GRASS)).sum() > 700
    assert (loose == int(TerrainKind.GRASS)).sum() > 700
    assert not np.array_equal(circ_a, loose)


def test_zone_avoidance_keeps_channel_between_player_lands() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain WATER
create_player_lands {
  terrain_type GRASS
  land_percent 90
  base_size 8
  border_fuzziness 10
  other_zone_avoidance_distance 6
  circle_radius 32
}
"""
    script = parse_rms_text(rms_text, name="ChannelTest", seed=7, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=7)

    water_pct = float(grid.summary_stats()["water_pct"])
    assert water_pct >= 10.0
    # Center should stay water due to other_zone_avoidance_distance separating all 4 zones.
    mid = grid.size // 2
    assert int(grid.terrain[mid, mid]) == int(TerrainKind.WATER)


def test_zero_size_marker_land_stays_single_tile_and_sets_land_id() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type DESERT
  land_percent 0
  number_of_tiles 0
  base_size 0
  land_position 50 50
  land_id 420
}
"""
    script = parse_rms_text(rms_text, name="MarkerTest", seed=5, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=5)

    assert grid.land_ids is not None
    assert int((grid.land_ids == 420).sum()) == 1
    assert int((grid.terrain == int(TerrainKind.DESERT)).sum()) == 1


def test_single_line_terrain_mask_1_and_2_preserve_forest() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain PALM_DESERT

<TERRAIN_GENERATION>
create_terrain DESERT { base_terrain PALM_DESERT land_percent 100 number_of_clumps 512 set_scale_by_groups terrain_mask 1 }
create_terrain GRASS { base_terrain PALM_DESERT land_percent 100 number_of_clumps 128 terrain_mask 2 }
"""
    script = parse_rms_text(rms_text, name="SingleLineMask", seed=12, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=12)

    assert (grid.terrain == int(TerrainKind.PALM_FOREST)).sum() > 10000
    assert (grid.terrain == int(TerrainKind.DESERT)).sum() == 0


def test_set_scale_by_size_and_spacing_to_specific_terrain() -> None:
    rms_scale = """
<LAND_GENERATION>
base_terrain GRASS

<TERRAIN_GENERATION>
create_terrain FOREST {
  base_terrain GRASS
  number_of_tiles 180
  number_of_clumps 4
  set_scale_by_size
}
"""
    s_small = parse_rms_text(rms_scale, name="ScaleSmall", seed=14, map_size=MapSize.TINY, players=2)
    g_small = generate_map_from_rms(s_small, map_size=MapSize.TINY, players=2, seed=14)
    s_large = parse_rms_text(rms_scale, name="ScaleLarge", seed=14, map_size=MapSize.NORMAL, players=2)
    g_large = generate_map_from_rms(s_large, map_size=MapSize.NORMAL, players=2, seed=14)

    f_small = int((g_small.terrain == int(TerrainKind.FOREST)).sum())
    f_large = int((g_large.terrain == int(TerrainKind.FOREST)).sum())
    assert f_large > f_small * 1.8

    rms_spacing = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type WATER
  land_percent 100
  base_size 10
  left_border 40
  right_border 40
  top_border 40
  bottom_border 40
  land_position 50 50
}

<TERRAIN_GENERATION>
create_terrain DESERT {
  base_terrain GRASS
  land_percent 80
  number_of_clumps 40
  spacing_to_specific_terrain WATER 6
}
"""
    s_sp = parse_rms_text(rms_spacing, name="SpecSpacing", seed=7, map_size=MapSize.TINY, players=2)
    g_sp = generate_map_from_rms(s_sp, map_size=MapSize.TINY, players=2, seed=7)
    desert_mask = g_sp.terrain == int(TerrainKind.DESERT)
    water_mask = g_sp.terrain == int(TerrainKind.WATER)
    assert desert_mask.sum() > 200
    assert water_mask.sum() > 200
    # Verify minimum Chebyshev distance between desert and water is strictly > 6.
    wy, wx = np.where(water_mask)
    dy, dx = np.where(desert_mask)
    min_cheb = min(
        int(np.min(np.maximum(np.abs(wx - x), np.abs(wy - y))))
        for x, y in zip(dx[:: max(1, len(dx) // 200)], dy[:: max(1, len(dy) // 200)])
    )
    assert min_cheb > 6


def test_custom_beach_terrain_and_connection_cost_routing() -> None:
    rms_beach = """
<LAND_GENERATION>
base_terrain GRASS

<TERRAIN_GENERATION>
create_terrain WATER {
  base_terrain GRASS
  land_percent 18
  number_of_clumps 3
  beach_terrain ICE
}
"""
    s_b = parse_rms_text(rms_beach, name="IceBeach", seed=3, map_size=MapSize.TINY, players=2)
    g_b = generate_map_from_rms(s_b, map_size=MapSize.TINY, players=2, seed=3)
    assert (g_b.terrain == int(TerrainKind.ICE)).sum() > 30
    assert (g_b.terrain == int(TerrainKind.BEACH)).sum() == 0

    # Two players separated vertically by a central water band (leaving land gap at top/bottom).
    rms_conn = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type GRASS
  number_of_tiles 120
  base_size 5
  land_position 20 50
  assign_to_player 1
}
create_land {
  terrain_type GRASS
  number_of_tiles 120
  base_size 5
  land_position 80 50
  assign_to_player 2
}
create_land {
  terrain_type WATER
  land_percent 100
  left_border 44
  right_border 44
  top_border 20
  bottom_border 20
  border_fuzziness 100
  land_position 50 50
}

<CONNECTION_GENERATION>
create_connect_all_players_land {
  replace_terrain GRASS ROAD
  replace_terrain WATER SHALLOW
  terrain_cost WATER 0
  terrain_cost GRASS 1
  terrain_size GRASS 1 0
  terrain_size WATER 1 0
}
"""
    s_c = parse_rms_text(rms_conn, name="CostRoute", seed=11, map_size=MapSize.TINY, players=2)
    g_c = generate_map_from_rms(s_c, map_size=MapSize.TINY, players=2, seed=11)
    # Path should route around the impassable (cost 0) water band via GRASS -> ROAD.
    assert (g_c.terrain == int(TerrainKind.ROAD)).sum() > 50
    assert (g_c.terrain == int(TerrainKind.SHALLOW)).sum() == 0


def test_connect_to_nonplayer_land_carves_to_anchor() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain FOREST
create_land {
  terrain_type GRASS
  number_of_tiles 200
  base_size 6
  land_position 20 50
  assign_to_player 1
}
create_land {
  terrain_type GRASS
  number_of_tiles 200
  base_size 6
  land_position 80 50
  assign_to_player 2
}
create_land {
  terrain_type DESERT
  number_of_tiles 200
  base_size 6
  land_position 50 50
}

<CONNECTION_GENERATION>
create_connect_to_nonplayer_land {
  replace_terrain FOREST ROAD
  terrain_size FOREST 2 0
}
"""
    script = parse_rms_text(rms_text, name="NonPlayerConn", seed=5, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=5)
    assert (grid.terrain == int(TerrainKind.ROAD)).sum() > 40


def test_actor_area_exclusion_and_inclusion_with_placeholders() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type WATER
  land_percent 100
  left_border 40
  right_border 40
  top_border 40
  bottom_border 40
  border_fuzziness 100
  land_position 50 50
}
create_land {
  terrain_type DESERT
  number_of_tiles 16
  base_size 1
  land_position 20 20
  land_id 77
}

<OBJECTS_GENERATION>
create_object 649 {
  number_of_objects 65536
  terrain_to_place_on WATER
  actor_area 10
  actor_area_radius 6
}
create_object 649 {
  min_distance_to_players 0
  max_distance_to_players 0
  place_on_specific_land_id 77
  actor_area 20
  actor_area_radius 12
}
create_object GOLD {
  number_of_objects 3
  number_of_groups 4
  temp_min_distance_group_placement 5
  avoid_actor_area 10
}
create_object RELIC {
  number_of_objects 4
  temp_min_distance_group_placement 2
  actor_area_to_place_in 20
}
"""
    script = parse_rms_text(rms_text, name="ActorAreas", seed=17, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=17)

    # Zero-render placeholders must never appear as objects.
    assert all(o.raw_name != "649" for o in grid.objects)

    water_y, water_x = np.where(grid.terrain == int(TerrainKind.WATER))
    golds = [o for o in grid.objects if o.kind == ObjectKind.GOLD]
    assert len(golds) >= 4
    for g in golds:
        min_d = float(np.min(np.maximum(np.abs(water_x - g.x), np.abs(water_y - g.y))))
        assert min_d > 5.0

    # Relics restricted to actor_area 20 (radius 12 around land 77 at (24, 24)).
    relics = [o for o in grid.objects if o.kind == ObjectKind.RELIC]
    assert len(relics) >= 2
    cx, cy = 0.20 * grid.size, 0.20 * grid.size
    for r in relics:
        assert ((r.x - cx) ** 2 + (r.y - cy) ** 2) ** 0.5 <= 13.0


def test_place_on_specific_land_id_and_avoid_zones() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_land {
  terrain_type DESERT
  number_of_tiles 500
  base_size 8
  land_position 75 75
  land_id 42
}
create_land {
  terrain_type FOREST
  number_of_tiles 600
  base_size 8
  land_position 25 75
}

<OBJECTS_GENERATION>
create_object GOLD {
  number_of_objects 3
  number_of_groups 2
  place_on_specific_land_id 42
  temp_min_distance_group_placement 4
}
create_object STONE {
  number_of_objects 2
  number_of_groups 4
  avoid_forest_zone 4
  temp_min_distance_group_placement 5
}
"""
    script = parse_rms_text(rms_text, name="LandIdAvoid", seed=9, map_size=MapSize.TINY, players=2)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=9)
    assert grid.land_ids is not None

    golds = [o for o in grid.objects if o.kind == ObjectKind.GOLD]
    assert len(golds) >= 2
    for g in golds:
        ix, iy = int(round(g.x)), int(round(g.y))
        assert int(grid.land_ids[iy, ix]) == 42

    fy, fx = np.where(grid.terrain == int(TerrainKind.FOREST))
    stones = [o for o in grid.objects if o.kind == ObjectKind.STONE]
    assert len(stones) >= 2
    for s in stones:
        min_cheb = int(np.min(np.maximum(np.abs(fx - s.x), np.abs(fy - s.y))))
        assert min_cheb >= 4


def test_create_object_group_and_second_object_on_placeholder() -> None:
    rms_text = """
<LAND_GENERATION>
base_terrain GRASS
create_player_lands {
  terrain_type GRASS
  land_percent 80
  base_size 12
}

<OBJECTS_GENERATION>
create_object_group HERDABLE_MIX {
  add_object SHEEP 50
  add_object 1963 50
}
create_object HERDABLE_MIX {
  number_of_objects 4
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 5
  max_distance_to_players 9
}
create_object 278 {
  second_object GOLD
  number_of_objects 3
  number_of_groups 2
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 10
  max_distance_to_players 16
}
"""
    s1 = parse_rms_text(rms_text, name="GroupsSecond", seed=31, map_size=MapSize.TINY, players=2)
    s2 = parse_rms_text(rms_text, name="GroupsSecond", seed=31, map_size=MapSize.TINY, players=2)
    g1 = generate_map_from_rms(s1, map_size=MapSize.TINY, players=2, seed=31)
    g2 = generate_map_from_rms(s2, map_size=MapSize.TINY, players=2, seed=31)

    assert [(o.kind, o.x, o.y) for o in g1.objects] == [(o.kind, o.x, o.y) for o in g2.objects]
    assert any(o.kind == ObjectKind.SHEEP for o in g1.objects)
    assert any(o.kind == ObjectKind.GOLD for o in g1.objects)
    assert all(o.raw_name != "278" for o in g1.objects)


def test_grouped_by_team_clusters_teams_and_carves_single_central_tunnel() -> None:
    import math
    from collections import deque

    rms_text = """
<PLAYER_SETUP>
grouped_by_team

<LAND_GENERATION>
base_terrain DESERT
create_land {
  terrain_type GRASS
  land_percent 1
  base_size 3
  land_position 50 50
}
create_player_lands {
  terrain_type GRASS
  land_percent 6
  base_size 12
  circle_radius 48 0
  other_zone_avoidance_distance 8
}

<TERRAIN_GENERATION>
create_terrain FOREST {
  base_terrain DESERT
  land_percent 100
  number_of_clumps 100
  spacing_to_other_terrain_types 8
  set_avoid_player_start_areas 30
}

<CONNECTION_GENERATION>
create_connect_all_players_land {
  replace_terrain FOREST GRASS
  terrain_cost FOREST 9
  terrain_cost GRASS 1
  terrain_size FOREST 6 0
}
"""
    script = parse_rms_text(rms_text, name="GroupedTunnel", seed=42, map_size=MapSize.LARGE, players=8)
    grid = generate_map_from_rms(script, map_size=MapSize.LARGE, players=8, seed=42)

    mid = grid.size * 0.5
    t1 = [ps for ps in grid.player_starts if ps.team_id == 1]
    t2 = [ps for ps in grid.player_starts if ps.team_id == 2]
    assert len(t1) == 4 and len(t2) == 4

    def _ang(ps_x: float, ps_y: float) -> float:
        return math.atan2(ps_y - mid, ps_x - mid)

    def _ang_diff(a: float, b: float) -> float:
        d = abs(a - b) % (2.0 * math.pi)
        return min(d, 2.0 * math.pi - d)

    c1 = math.atan2(sum(p.y - mid for p in t1), sum(p.x - mid for p in t1))
    c2 = math.atan2(sum(p.y - mid for p in t2), sum(p.x - mid for p in t2))
    assert math.degrees(_ang_diff(c1, c2)) > 140.0

    for group in (t1, t2):
        angles = [_ang(p.x, p.y) for p in group]
        max_intra = max(_ang_diff(a, b) for a in angles for b in angles)
        assert math.degrees(max_intra) < 105.0

    # Two intact forest flanks should preserve substantial forest coverage.
    assert float(grid.summary_stats()["forest_pct"]) >= 20.0

    # Verify a non-forest corridor connects Team 1's first player to the center clearing.
    passable = grid.terrain != int(TerrainKind.FOREST)
    sy, sx = int(round(t1[0].y)), int(round(t1[0].x))
    cy, cx = grid.size // 2, grid.size // 2
    seen = np.zeros_like(passable, dtype=bool)
    q: deque[tuple[int, int]] = deque([(sy, sx)])
    seen[sy, sx] = True
    reached_center = False
    while q:
        y, x = q.popleft()
        if abs(y - cy) <= 4 and abs(x - cx) <= 4:
            reached_center = True
            break
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < grid.size and 0 <= nx < grid.size and not seen[ny, nx] and passable[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    assert reached_center
