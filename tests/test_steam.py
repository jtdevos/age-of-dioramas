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


def test_discover_subscribed_and_local_mod_maps(tmp_path: Path) -> None:
    profile = tmp_path / "76561197973238263" / "mods"

    # Subscribed mod with info.json Title
    sub1 = profile / "subscribed" / "19791_Red Bull Wololo - Map Pack"
    sub1_rms = sub1 / "resources" / "_common" / "random-map-scripts"
    sub1_rms.mkdir(parents=True)
    (sub1 / "info.json").write_text(
        json.dumps({"Title": "Red Bull Wololo Map Pack"}), encoding="utf-8"
    )
    (sub1_rms / "RBW_Haboob.rms").write_text("<LAND_GENERATION>\nbase_terrain DESERT\n", encoding="utf-8")
    (sub1_rms / "helper_inc.rms").write_text("// ignored\n", encoding="utf-8")
    (sub1_rms / "include_common.rms").write_text("// ignored\n", encoding="utf-8")

    # Subscribed mod without info.json (numeric prefix stripped)
    sub2_rms = (
        profile
        / "subscribed"
        / "1228_Forest Nothing"
        / "resources"
        / "_common"
        / "random-map-scripts"
    )
    sub2_rms.mkdir(parents=True)
    (sub2_rms / "Forest_Nothing.rms2").write_text("<LAND_GENERATION>\nbase_terrain FOREST\n", encoding="utf-8")

    # Local mod package directory
    local_pkg_rms = (
        profile
        / "local"
        / "My Custom Pack"
        / "resources"
        / "_common"
        / "random-map-scripts"
    )
    local_pkg_rms.mkdir(parents=True)
    (local_pkg_rms / "Arena_Remix.rms").write_text("<LAND_GENERATION>\nbase_terrain GRASS\n", encoding="utf-8")

    # Direct .rms script in mods/local/
    (profile / "local" / "QuickTest.rms").write_text("<LAND_GENERATION>\nbase_terrain GRASS\n", encoding="utf-8")

    maps = discover_maps(steam_dir=tmp_path, include_samples=False)
    by_name = {m.name: m for m in maps}
    assert set(by_name.keys()) == {"RBW Haboob", "Forest Nothing", "Arena Remix", "Quick Test"}
    assert all(m.category == "custom" for m in maps)
    assert by_name["RBW Haboob"].source == "Red Bull Wololo Map Pack"
    assert by_name["Forest Nothing"].source == "Forest Nothing"
    assert by_name["Forest Nothing"].extension == ".rms2"
    assert by_name["Arena Remix"].source == "My Custom Pack"
    assert by_name["Quick Test"].source == "local"


def test_mod_map_slug_collision_disambiguates_against_official(tmp_path: Path) -> None:
    official_rms = tmp_path / "resources" / "_common" / "random-map-scripts"
    official_rms.mkdir(parents=True)
    (official_rms / "rm_arabia.rms").write_text("<LAND_GENERATION>\nbase_terrain GRASS\n", encoding="utf-8")

    mod_rms = tmp_path / "mods" / "subscribed" / "999_Pro Pack" / "resources" / "_common" / "random-map-scripts"
    mod_rms.mkdir(parents=True)
    (mod_rms / "Arabia.rms").write_text("<LAND_GENERATION>\nbase_terrain DESERT\n", encoding="utf-8")

    maps = discover_maps(steam_dir=tmp_path, include_samples=False)
    assert len(maps) == 2
    by_id = {m.id: m for m in maps}
    assert by_id["arabia"].category == "official"
    assert by_id["arabia-pro-pack"].category == "custom"
    assert by_id["arabia-pro-pack"].source == "Pro Pack"


def test_discover_mods_dir_via_env_and_cli_category_filter(tmp_path: Path, monkeypatch) -> None:
    mods_root = tmp_path / "mods"
    mod_rms = mods_root / "subscribed" / "42_Env Test Pack" / "resources" / "_common" / "random-map-scripts"
    mod_rms.mkdir(parents=True)
    (mod_rms / "Env_Arena.rms").write_text("<LAND_GENERATION>\nbase_terrain GRASS\n", encoding="utf-8")

    monkeypatch.setenv("AOE2DE_MODS_DIR", str(mods_root))

    direct = discover_maps(mods_dir=mods_root, include_samples=False)
    assert any(m.id == "env-arena" and m.category == "custom" and m.source == "Env Test Pack" for m in direct)

    res = runner.invoke(app, ["list", "--category", "custom", "--json"])
    assert res.exit_code == 0, res.stdout
    items = json.loads(res.stdout)
    matches = [item for item in items if item["id"] == "env-arena"]
    assert len(matches) == 1
    assert matches[0]["category"] == "custom"
    assert matches[0]["source"] == "Env Test Pack"


def test_mod_local_include_dir_is_included(tmp_path: Path) -> None:
    steam_dir = tmp_path / "steam"
    gamedata = _fake_steam_install(steam_dir)

    mod_rms_dir = tmp_path / "mods" / "subscribed" / "77_Include Pack" / "resources" / "_common" / "random-map-scripts"
    mod_rms_dir.mkdir(parents=True)
    mod_map = mod_rms_dir / "Custom_Map.rms"
    mod_map.write_text("<LAND_GENERATION>\nbase_terrain GRASS\n", encoding="utf-8")

    dirs = include_dirs_for_map(mod_map, steam_dir=steam_dir)
    assert dirs[0] == mod_rms_dir
    assert gamedata in dirs
