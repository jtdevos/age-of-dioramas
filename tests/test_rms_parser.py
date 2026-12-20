"""Tests for the AoE2:DE RMS preprocessor and parser."""

from pathlib import Path

from aoe2previewz.models import MapSize
from aoe2previewz.rms.parser import parse_rms_file, parse_rms_text

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def test_parse_conditionals_and_consts() -> None:
    src = """
    /* multi-line
       comment */
    #define WINTER_THEME
    if WINTER_THEME
      #const BASE_T SNOW
    else
      #const BASE_T DESERT
    endif

    <LAND_GENERATION>
    base_terrain BASE_T
    create_player_lands {
      terrain_type BASE_T
      land_percent 100
      base_size 10
    }
    """
    script = parse_rms_text(src, name="WinterTest", seed=1)
    assert script.base_terrain == "SNOW"
    assert len(script.land_blocks) == 1
    assert script.land_blocks[0].get_str("terrain_type") == "SNOW"
    assert script.land_blocks[0].get_int("land_percent") == 100


def test_parse_start_random_is_deterministic() -> None:
    src = """
    start_random
      percent_chance 50
        #const CHOICE GRASS
      percent_chance 50
        #const CHOICE DESERT
    end_random
    <LAND_GENERATION>
    base_terrain CHOICE
    """
    s1 = parse_rms_text(src, seed=99)
    s2 = parse_rms_text(src, seed=99)
    assert s1.base_terrain == s2.base_terrain
    assert s1.base_terrain in {"GRASS", "DESERT"}


def test_parse_all_sample_fixtures() -> None:
    rms_files = sorted(FIXTURES_DIR.glob("*.rms"))
    assert len(rms_files) >= 5
    for path in rms_files:
        script = parse_rms_file(path, seed=42, map_size=MapSize.TINY, players=4)
        assert len(script.land_blocks) >= 1
        assert len(script.object_blocks) >= 1


def test_parse_inline_percent_chance_and_single_line_conditionals() -> None:
    src = """
    start_random
      percent_chance 50 #define THEME_A
      percent_chance 50 #define THEME_B
    end_random

    if THEME_A
      #const PICKED_TERRAIN SNOW
    else
      #const PICKED_TERRAIN DESERT
    endif

    start_random
      percent_chance 100 #const ALWAYS_WOOD PINE_FOREST
    end_random

    <LAND_GENERATION>
    base_terrain PICKED_TERRAIN
    create_land {
      if THEME_A terrain_type 19 else terrain_type 13 endif
      land_percent 10
    }
    """
    script = parse_rms_text(src, name="InlineTest", seed=42)
    assert script.base_terrain in {"SNOW", "DESERT"}
    assert script.consts.get("ALWAYS_WOOD") == "PINE_FOREST"
    assert len(script.land_blocks) == 1
    assert script.land_blocks[0].get_str("terrain_type") in {"19", "13"}


def test_parse_default_two_team_defines() -> None:
    for players, t1, t2 in [(2, 1, 1), (4, 2, 2), (8, 4, 4)]:
        script = parse_rms_text("<LAND_GENERATION>\nbase_terrain GRASS\n", players=players)
        assert "2_TEAM_GAME" in script.defines
        assert f"TEAM1_SIZE{t1}" in script.defines
        assert f"TEAM2_SIZE{t2}" in script.defines
        assert "TEAM_POSITIONS" in script.defines


def test_include_subdirectory_and_case_insensitive_resolution(tmp_path: Path) -> None:
    sub = tmp_path / "includes"
    sub.mkdir()
    (sub / "sub_biome.inc").write_text("#const PICKED_BASE DESERT\n", encoding="utf-8")

    src = """
    #include_drs includes/sub_biome.inc
    #include_drs Includes/SUB_BIOME.inc
    #include_drs includes/defend_wonder.inc
    <LAND_GENERATION>
    base_terrain PICKED_BASE
    """
    script = parse_rms_text(src, name="SubIncTest", seed=7, include_dirs=[tmp_path])
    assert script.base_terrain == "DESERT"
    assert not any("Include not found" in w for w in script.warnings)
