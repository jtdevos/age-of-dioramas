"""Tests for the --style infographic poster renderer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapGrid, MapObject, MapSize, ObjectKind, RenderConfig, TerrainKind
from aoe2previewz.render import render_map
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def test_render_infographic_curated_maps_and_budget() -> None:
    for fname in ("Arabia.rms", "Islands.rms"):
        script = parse_rms_file(FIXTURES_DIR / fname, seed=42, map_size=MapSize.MEDIUM, players=4)
        grid = generate_map_from_rms(script, map_size=MapSize.MEDIUM, players=4, seed=42)
        t0 = time.perf_counter()
        img_a = render_map(grid, RenderConfig(style="infographic", width=1920, height=1080))
        elapsed = time.perf_counter() - t0
        img_b = render_map(grid, RenderConfig(style="infographic", width=1920, height=1080))

        assert img_a.size == (1920, 1080)
        assert img_a.mode == "RGB"
        assert np.array_equal(np.asarray(img_a), np.asarray(img_b))
        assert float(np.asarray(img_a).std()) > 20.0
        assert elapsed < 1.0, f"Infographic render for {fname} took {elapsed:.3f}s (budget < 1.0s)"


def test_render_infographic_unknown_custom_map_fallback() -> None:
    size = 120
    terrain = np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8)
    terrain[:35, :] = int(TerrainKind.WATER)
    terrain[75:, 10:110] = int(TerrainKind.FOREST)
    elev = np.zeros((size, size), dtype=np.float32)
    grid = MapGrid(
        name="Emerald Bay Custom",
        size=size,
        seed=13,
        players=2,
        terrain=terrain,
        elevation=elev,
        objects=[
            MapObject(ObjectKind.TOWN_CENTER, 45.0, 50.0, player_id=1),
            MapObject(ObjectKind.TOWN_CENTER, 75.0, 50.0, player_id=2),
            MapObject(ObjectKind.GOLD, 50.0, 55.0),
            MapObject(ObjectKind.RELIC, 60.0, 60.0),
        ],
    )
    img = render_map(grid, RenderConfig(style="infographic", width=1280, height=720))
    assert img.size == (1280, 720)
    assert float(np.asarray(img).std()) > 15.0


def test_cli_render_infographic_defaults_1920x1080(tmp_path: Path) -> None:
    runner = CliRunner()
    out_png = tmp_path / "arabia_infographic.png"
    res = runner.invoke(
        app,
        [
            "render",
            str(FIXTURES_DIR / "Arabia.rms"),
            "--style",
            "infographic",
            "--output",
            str(out_png),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["style"] == "infographic"
    assert payload["width"] == 1920
    assert payload["height"] == 1080
    assert Path(payload["output"]).is_file()
