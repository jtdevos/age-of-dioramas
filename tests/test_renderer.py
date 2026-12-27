"""Tests for diorama, parchment, and tactical map renderers."""

import time
from pathlib import Path

import numpy as np
import pytest

from aoe2previewz.models import MapGrid, MapObject, MapSize, ObjectKind, RenderConfig, TerrainKind
from aoe2previewz.render import render_map
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


@pytest.mark.parametrize("style", ["diorama", "parchment", "tactical"])
def test_render_styles(style: str) -> None:
    script = parse_rms_file(FIXTURES_DIR / "Arabia.rms", seed=42, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=42)
    img = render_map(grid, RenderConfig(style=style, width=800, height=520))  # type: ignore[arg-type]

    assert img.size == (800, 520)
    assert img.mode == "RGB"
    arr = np.asarray(img)
    # Ensure rendered output has meaningful visual variance (not blank/uniform)
    assert float(arr.std()) > 15.0


def test_render_islands_water_plinth() -> None:
    script = parse_rms_file(FIXTURES_DIR / "Islands.rms", seed=17, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=17)
    img = render_map(grid, RenderConfig(style="diorama", width=800, height=520))
    assert img.size == (800, 520)


def test_diorama_renders_new_buildings_and_wildlife() -> None:
    size = 80
    base_terrain = np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8)
    base_elev = np.zeros((size, size), dtype=np.float32)
    cfg = RenderConfig(style="diorama", width=800, height=520, show_title_card=False)

    empty_grid = MapGrid(name="Empty", size=size, seed=7, players=2, terrain=base_terrain.copy(), elevation=base_elev.copy())
    empty_arr = np.asarray(render_map(empty_grid, cfg))

    buildings = [
        MapObject(ObjectKind.CASTLE, 24.0, 24.0, player_id=1),
        MapObject(ObjectKind.WATCH_TOWER, 32.0, 24.0, player_id=1),
        MapObject(ObjectKind.HOUSE, 24.0, 32.0, player_id=2),
        MapObject(ObjectKind.MILL, 32.0, 32.0, player_id=2),
    ]
    wildlife = [
        MapObject(ObjectKind.SHEEP, 46.0, 42.0),
        MapObject(ObjectKind.BOAR, 50.0, 46.0),
        MapObject(ObjectKind.DEER, 42.0, 50.0),
        MapObject(ObjectKind.WOLF, 54.0, 52.0),
    ]

    # Each prop category must visibly paint pixels onto the diorama
    for obj in buildings + wildlife:
        single_grid = MapGrid(
            name="Prop",
            size=size,
            seed=7,
            players=2,
            terrain=base_terrain.copy(),
            elevation=base_elev.copy(),
            objects=[obj],
        )
        prop_arr = np.asarray(render_map(single_grid, cfg))
        diff_pixels = int(np.any(prop_arr != empty_arr, axis=-1).sum())
        assert diff_pixels > 10, f"Expected {obj.kind} to render visible pixels"

    # show_resources=False hides wildlife while still drawing buildings
    combined = MapGrid(
        name="Combined",
        size=size,
        seed=7,
        players=2,
        terrain=base_terrain.copy(),
        elevation=base_elev.copy(),
        objects=buildings + wildlife,
    )
    with_res = np.asarray(render_map(combined, cfg))
    no_res = np.asarray(render_map(combined, RenderConfig(style="diorama", width=800, height=520, show_title_card=False, show_resources=False)))
    assert np.any(with_res != no_res)
    assert np.any(no_res != empty_arr)


def test_diorama_renders_stylized_roads_deterministically() -> None:
    size = 80
    terrain = np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8)
    terrain[36:42, 10:70] = int(TerrainKind.ROAD)
    terrain[10:70, 36:41] = int(TerrainKind.ROAD_GRAVEL)
    elev = np.zeros((size, size), dtype=np.float32)

    grid = MapGrid(name="Crossroads", size=size, seed=99, players=2, terrain=terrain, elevation=elev)
    cfg = RenderConfig(style="diorama", width=800, height=520, show_title_card=False)
    arr1 = np.asarray(render_map(grid, cfg))
    arr2 = np.asarray(render_map(grid, cfg))
    assert np.array_equal(arr1, arr2)

    plain = MapGrid(
        name="Plain",
        size=size,
        seed=99,
        players=2,
        terrain=np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8),
        elevation=elev,
    )
    plain_arr = np.asarray(render_map(plain, cfg))
    diff_pixels = int(np.any(arr1 != plain_arr, axis=-1).sum())
    assert diff_pixels > 500


def test_diorama_water_depth_gradient_caustics_and_se_cast_shadows() -> None:
    # 1. Verify coastal-to-deep water gradient & caustics on Islands
    script = parse_rms_file(FIXTURES_DIR / "Islands.rms", seed=42, map_size=MapSize.MEDIUM, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.MEDIUM, players=4, seed=42)
    t0 = time.perf_counter()
    islands_img = render_map(grid, RenderConfig(style="diorama", width=1600, height=1040))
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"1600x1040 render took {elapsed:.3f}s (budget < 1.0s)"

    arr = np.asarray(islands_img, dtype=np.float32)
    # Blue-dominant ocean pixels should have wide brightness/cyan variation from caustics + depth gradient
    water_pixels = arr[(arr[:, :, 2] > arr[:, :, 0] + 35) & (arr[:, :, 2] > 60)]
    assert len(water_pixels) > 5000
    assert float(water_pixels[:, 1].max() - water_pixels[:, 1].min()) > 45.0

    # 2. Verify NW-to-SE cast shadows darken the SE side of a tall Castle more than the NW side
    size = 80
    grass = np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8)
    elev = np.zeros((size, size), dtype=np.float32)
    cfg = RenderConfig(style="diorama", width=800, height=520, show_title_card=False)

    base_arr = np.asarray(
        render_map(MapGrid(name="Base", size=size, seed=3, players=2, terrain=grass, elevation=elev), cfg),
        dtype=np.int16,
    )
    castle_arr = np.asarray(
        render_map(
            MapGrid(
                name="Castle",
                size=size,
                seed=3,
                players=2,
                terrain=grass,
                elevation=elev,
                objects=[MapObject(ObjectKind.CASTLE, 40.0, 40.0, player_id=1)],
            ),
            cfg,
        ),
        dtype=np.int16,
    )
    # In screen space, castle sits near center (400, ~250); SE cast shadow extends right/down (+x, +y)
    # Check luminance delta in a ring to the NW vs SE of the castle base
    cy, cx = 250, 400
    se_patch = (base_arr[cy + 4 : cy + 26, cx + 18 : cx + 48].mean(axis=-1) - castle_arr[cy + 4 : cy + 26, cx + 18 : cx + 48].mean(axis=-1))
    nw_patch = (base_arr[cy - 32 : cy - 10, cx - 48 : cx - 18].mean(axis=-1) - castle_arr[cy - 32 : cy - 10, cx - 48 : cx - 18].mean(axis=-1))
    assert float(se_patch.mean()) > float(nw_patch.mean()) + 2.0


def test_diorama_supersample_and_highres_scaling() -> None:
    default_cfg = RenderConfig()
    assert default_cfg.width == 3840
    assert default_cfg.height == 2496

    script = parse_rms_file(FIXTURES_DIR / "Islands.rms", seed=42, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=42)

    img_1x = render_map(grid, RenderConfig(style="diorama", width=800, height=520, supersample=1.0))
    img_15x = render_map(grid, RenderConfig(style="diorama", width=800, height=520, supersample=1.5))
    img_2x_a = render_map(grid, RenderConfig(style="diorama", width=800, height=520, supersample=2.0))
    img_2x_b = render_map(grid, RenderConfig(style="diorama", width=800, height=520, supersample=2.0))
    img_auto = render_map(grid, RenderConfig(style="diorama", width=800, height=520, supersample=0.0))

    assert img_1x.size == (800, 520)
    assert img_15x.size == (800, 520)
    assert img_2x_a.size == (800, 520)
    assert img_auto.size == (800, 520)
    arr_1x = np.asarray(img_1x)
    arr_15x = np.asarray(img_15x)
    arr_2x = np.asarray(img_2x_a)
    assert np.array_equal(arr_2x, np.asarray(img_2x_b))
    assert np.array_equal(arr_15x, np.asarray(img_auto))
    assert np.any(arr_1x != arr_15x)
    assert np.any(arr_1x != arr_2x)

    # High-res 1.5x SSAA (2400x1560 rendered internally at 3600x2340) should have no black splat pinholes
    img_hi = render_map(
        grid,
        RenderConfig(style="diorama", width=2400, height=1560, supersample=1.5, show_title_card=False),
    )
    assert img_hi.size == (2400, 1560)
    hi_arr = np.asarray(img_hi)
    center = hi_arr[700:860, 1100:1300]
    black_pinholes = int((center.sum(axis=-1) < 12).sum())
    assert black_pinholes == 0, f"Found {black_pinholes} dark splat pinholes in terrain interior"
