"""Tests for Steam auto-discovery and CLI commands."""

import json
from pathlib import Path

from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapSize, ObjectKind
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file
from aoe2previewz.steam import (
    discover_maps,
    include_dirs_for_map,
    is_sample_map,
    resolve_map_query,
    sample_maps_dir,
)

runner = CliRunner()


def test_discover_sample_maps() -> None:
    maps = discover_maps(include_samples=True)
    ids = {m.id for m in maps}
    assert {"arabia", "arena", "black-forest", "islands", "gold-rush"}.issubset(ids)


def test_discover_custom_steam_tree(tmp_path: Path) -> None:
    rms_dir = tmp_path / "resources" / "_common" / "random-map-scripts"
    rms_dir.mkdir(parents=True)
    (rms_dir / "rm_socotra.rms").write_text("<LAND_GENERATION>\nbase_terrain DESERT\n", encoding="utf-8")

    maps = discover_maps(steam_dir=tmp_path, include_samples=False)
    assert len(maps) == 1
    assert maps[0].id == "socotra"
    assert maps[0].name == "Socotra"
    assert maps[0].category == "official"


def test_cli_list_and_render(tmp_path: Path) -> None:
    res = runner.invoke(app, ["list", "--json"])
    assert res.exit_code == 0
    assert "arabia" in res.stdout

    out_png = tmp_path / "arabia_preview.png"
    res2 = runner.invoke(
        app,
        [
            "render",
            "arabia",
            "--style",
            "diorama",
            "--size",
            "tiny",
            "--width",
            "640",
            "--height",
            "420",
            "--output",
            str(out_png),
            "--json",
        ],
    )
    assert res2.exit_code == 0
    assert out_png.is_file()
    assert out_png.stat().st_size > 5_000


def test_resolve_map_query_fuzzy() -> None:
    m = resolve_map_query("gold rush")
    assert m.id == "gold-rush"


# A clean-room stand-in for Steam's real GeneratingObjects.inc. Like the real file,
# it places nothing for maps that don't set the official GNR_* defines. Never copy
# real game files into tests.
_STUB_GENERATING_OBJECTS = "#const STUB_STEAM_INCLUDE_LOADED 1\n"


def _fake_steam_install(root: Path) -> Path:
    """Build a minimal fake AoE2:DE install tree and return its gamedata include dir."""
    rms_dir = root / "resources" / "_common" / "random-map-scripts"
    rms_dir.mkdir(parents=True)
    (rms_dir / "rm_stub.rms").write_text(
        "<LAND_GENERATION>\nbase_terrain GRASS\n<OBJECTS_GENERATION>\n#include_drs GeneratingObjects.inc\n",
        encoding="utf-8",
    )
    gamedata = root / "resources" / "_common" / "drs" / "gamedata_x2"
    gamedata.mkdir(parents=True)
    (gamedata / "GeneratingObjects.inc").write_text(_STUB_GENERATING_OBJECTS, encoding="utf-8")
    return gamedata


def test_sample_maps_ignore_steam_include_dirs(tmp_path: Path) -> None:
    """Regression for #24: Steam's real include must not shadow the samples' stand-in."""
    _fake_steam_install(tmp_path)
    sample = sample_maps_dir() / "Arabia.rms"
    assert is_sample_map(sample)

    dirs = include_dirs_for_map(sample, steam_dir=tmp_path)
    assert dirs == []

    script = parse_rms_file(sample, seed=42, map_size=MapSize.MEDIUM, players=4, include_dirs=dirs)
    assert "STUB_STEAM_INCLUDE_LOADED" not in script.consts
    grid = generate_map_from_rms(script, map_size=MapSize.MEDIUM, players=4, seed=42)
    kinds = {obj.kind for obj in grid.objects}
    assert {ObjectKind.GOLD, ObjectKind.STONE, ObjectKind.SHEEP}.issubset(kinds)


def test_non_sample_maps_keep_steam_include_dirs(tmp_path: Path) -> None:
    gamedata = _fake_steam_install(tmp_path)
    official = tmp_path / "resources" / "_common" / "random-map-scripts" / "rm_stub.rms"
    assert not is_sample_map(official)

    dirs = include_dirs_for_map(official, steam_dir=tmp_path)
    assert gamedata in dirs

    script = parse_rms_file(official, include_dirs=dirs)
    assert script.consts.get("STUB_STEAM_INCLUDE_LOADED") == "1"


def test_cli_render_sample_path_keeps_resources_with_steam(tmp_path: Path) -> None:
    """End to end: rendering a sample by path with a Steam install still places its resources."""
    _fake_steam_install(tmp_path / "steam")
    res = runner.invoke(
        app,
        [
            "render",
            str(sample_maps_dir() / "Arabia.rms"),
            "--steam-dir",
            str(tmp_path / "steam"),
            "--size",
            "tiny",
            "--width",
            "640",
            "--height",
            "420",
            "--output",
            str(tmp_path / "arabia.png"),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    stats = json.loads(res.stdout)["stats"]
    assert stats["objects"] >= 100
