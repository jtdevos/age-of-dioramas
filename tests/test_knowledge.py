"""Tests for the curated map knowledge base and MapGrid fallback analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from aoe2previewz.cli import app

from aoe2previewz.knowledge import (
    VALID_ARCHETYPES,
    get_map_intel,
    list_curated_maps,
    normalize_map_key,
)
from aoe2previewz.models import MapGrid, MapObject, MapSize, ObjectKind, TerrainKind
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def test_knowledge_base_schema_integrity() -> None:
    entries = list_curated_maps()
    assert len(entries) >= 20

    seen_ids: set[str] = set()
    for entry in entries:
        map_id = entry["id"]
        assert map_id and map_id not in seen_ids
        seen_ids.add(map_id)
        assert entry["name"]
        assert entry["archetype"] in VALID_ARCHETYPES
        assert len(entry["tags"]) >= 1
        assert len(entry["summary"]) >= 25

        rp = entry["resource_profile"]
        for key in ("wood", "food", "gold", "stone", "water"):
            assert rp[key]

        civs = entry["suggested_civs"]
        assert len(civs["1v1"]) >= 3
        assert len(civs["team"]) >= 3
        for bucket in ("1v1", "team"):
            for item in civs[bucket]:
                assert item["civ"] and item["reason"]

        tips = entry["strategy_tips"]
        assert len(tips["1v1_small"]) >= 2
        assert len(tips["team_large"]) >= 2


def test_lookup_normalizes_filenames_prefixes_and_aliases() -> None:
    for query, expected_id in [
        ("arabia", "arabia"),
        ("rm_arabia.rms", "arabia"),
        ("Black Forest", "black_forest"),
        ("fixtures/sample_maps/Black Forest.rms", "black_forest"),
        ("bf", "black_forest"),
        ("gold_rush", "gold_rush"),
        ("Gold Rush", "gold_rush"),
    ]:
        intel = get_map_intel(query, players=2, map_size=MapSize.TINY)
        assert intel.id == expected_id
        assert intel.is_fallback is False
        assert len(intel.suggested_civs) >= 3
        assert len(intel.strategy_tips) >= 2

    assert normalize_map_key("rm_team_islands.rms2") == "team_islands"


def test_intel_tailors_1v1_tiny_vs_team_giant() -> None:
    duel = get_map_intel("arabia", players=2, map_size=MapSize.TINY)
    team = get_map_intel("arabia", players=8, map_size=MapSize.GIANT)
    assert duel.mode_label != team.mode_label
    assert [c.civ for c in duel.suggested_civs] != [c.civ for c in team.suggested_civs]
    assert duel.strategy_tips != team.strategy_tips


def test_fallback_intel_synthesizes_from_mapgrid_stats() -> None:
    # Synthetic water-heavy custom map -> Water archetype
    water_grid = MapGrid(
        name="Custom Archipelago Basin",
        size=80,
        seed=9,
        players=4,
        terrain=np.full((80, 80), int(TerrainKind.WATER), dtype=np.uint8),
        elevation=np.zeros((80, 80), dtype=np.float32),
        objects=[
            MapObject(ObjectKind.GOLD, 12.0, 12.0),
            MapObject(ObjectKind.RELIC, 40.0, 40.0),
            MapObject(ObjectKind.FISH, 20.0, 20.0),
        ],
    )
    water_grid.terrain[25:55, 25:55] = int(TerrainKind.GRASS)
    water_intel = get_map_intel("Custom Archipelago Basin", grid=water_grid, players=4, map_size=MapSize.LARGE)
    assert water_intel.is_fallback is True
    assert water_intel.archetype == "Water"
    assert "water" in water_intel.resource_profile.water.lower()
    assert any("Relics" in tip or "water" in tip.lower() for tip in water_intel.strategy_tips)

    # Synthetic forest-heavy custom map -> Closed archetype
    forest_grid = MapGrid(
        name="Weird Woods",
        size=80,
        seed=5,
        players=2,
        terrain=np.full((80, 80), int(TerrainKind.FOREST), dtype=np.uint8),
        elevation=np.full((80, 80), 4.0, dtype=np.float32),
    )
    forest_grid.terrain[30:50, 30:50] = int(TerrainKind.GRASS)
    forest_intel = get_map_intel("Weird Woods", grid=forest_grid, players=2, map_size=MapSize.TINY)
    assert forest_intel.is_fallback is True
    assert forest_intel.archetype == "Closed"
    assert forest_intel.resource_profile.wood == "Abundant"


def test_curated_lookup_against_sample_fixture_grid() -> None:
    script = parse_rms_file(FIXTURES_DIR / "Islands.rms", seed=42, map_size=MapSize.MEDIUM, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.MEDIUM, players=4, seed=42)
    intel = get_map_intel(grid.name, grid=grid, players=4, map_size=MapSize.MEDIUM)
    assert intel.id == "islands"
    assert intel.is_fallback is False
    assert intel.archetype == "Water"


def test_cli_info_json_contract_known_and_custom(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "info",
            str(FIXTURES_DIR / "Arabia.rms"),
            "--players",
            "4",
            "--size",
            "medium",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    for key in (
        "map_id",
        "name",
        "archetype",
        "tags",
        "summary",
        "is_fallback",
        "mode_label",
        "resource_profile",
        "suggested_civs",
        "strategy_tips",
        "stats",
        "resources",
    ):
        assert key in payload
    assert payload["archetype"] == "Open"
    assert payload["is_fallback"] is False
    assert len(payload["suggested_civs"]) >= 3
    assert payload["resources"]["gold"] > 0

    custom_rms = tmp_path / "Sky Basin.rms"
    custom_rms.write_text("create_player_lands { terrain_type GRASS }\n", encoding="utf-8")
    res_custom = runner.invoke(app, ["info", str(custom_rms), "--players", "2", "--size", "tiny", "--json"])
    assert res_custom.exit_code == 0, res_custom.output
    custom_payload = json.loads(res_custom.stdout)
    assert custom_payload["is_fallback"] is True
    assert custom_payload["name"] == "Sky Basin"
    assert len(custom_payload["strategy_tips"]) >= 1
