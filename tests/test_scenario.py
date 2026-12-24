"""Clean-room tests for AoE2:DE `.aoe2scenario` and `.scx` parsing."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.formats import find_companion_scenario, is_scenario_file, load_scenario_file
from aoe2previewz.models import MapSize, ObjectKind, TerrainKind
from aoe2previewz.rms.generator import generate_map_from_rms
from aoe2previewz.rms.parser import parse_rms_file

runner = CliRunner()


def _compress_raw_deflate(payload: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(payload) + comp.flush()


def _pack_unit(x: float, y: float, z: float, ref_id: int, unit_const: int, status: int, unit_size: int) -> bytes:
    rec = struct.pack("<fffIHBfHi", x, y, z, ref_id, unit_const, status, 0.0, 0, -1)
    assert len(rec) == 29
    if unit_size == 29:
        return rec
    return rec + b"\x00" * (unit_size - 29)


def _pack_player_data4() -> bytes:
    name = b"Scenario Editor Phantom"
    out = bytearray(struct.pack("<I", 9))
    for _ in range(8):
        entry = (
            struct.pack("<H", len(name))
            + name
            + b"\x00" * 13
            + struct.pack("<H", 9)
            + b"\x03" * 9
            + b"\x00" * (9 * 4)
            + b"\x00" * 30
        )
        assert len(entry) == 115
        out.extend(entry)
    return bytes(out)


def _build_synthetic_scenario(
    *,
    version: str,
    fver: float,
    size: int = 32,
    stride: int = 7,
    with_deadfood: bool = True,
    with_pd4: bool = True,
    unit_size: int = 29,
) -> bytes:
    # Decompressed payload
    body = bytearray()
    body.extend(struct.pack("<If", 100, fver))
    body.extend(b"\x00" * 600)  # placeholder metadata
    body.extend(b"\x9d\xff\xff\xff")  # -99 separator
    if with_deadfood:
        body.extend(b"\x00" * 24)
        body.extend(b"\x0d\xf0\xad\xde")
        body.extend(b"\x02\x00\x00\x00\x00")
    else:
        body.extend(b"\x00" * 28)

    # Map size (W, H)
    body.extend(struct.pack("<II", size, size))

    # Build a distinctive island (water border, elevated grass center, desert patch)
    for y in range(size):
        for x in range(size):
            if x < 6 or x >= size - 6 or y < 6 or y >= size - 6:
                tid, elev = 1, 0  # WATER
            elif x >= size // 2 and y >= size // 2:
                tid, elev = 14, 2  # DESERT
            else:
                tid, elev = 0, 3  # GRASS
            if stride == 3:
                body.extend(struct.pack("<BBB", tid, elev, 0))
            else:
                body.extend(struct.pack("<BBBhh", tid, elev, 0, -1, -1))

    # Unit section count (9: Gaia + P1..P8) + PlayerData3 (8 * 28B)
    body.extend(struct.pack("<I", 9))
    body.extend(b"\x00" * (8 * 28))
    if with_pd4:
        body.extend(_pack_player_data4())

    # Gaia units: 2 gold mines (66) + 1 relic (285)
    body.extend(struct.pack("<I", 3))
    body.extend(_pack_unit(18.0, 18.0, 2.0, 1, 66, 2, unit_size))
    body.extend(_pack_unit(19.0, 18.0, 2.0, 2, 66, 2, unit_size))
    body.extend(_pack_unit(14.0, 14.0, 3.0, 3, 285, 2, unit_size))

    # P1 & P2 Town Centers (109)
    body.extend(struct.pack("<I", 1))
    body.extend(_pack_unit(11.0, 11.0, 3.0, 4, 109, 2, unit_size))
    body.extend(struct.pack("<I", 1))
    body.extend(_pack_unit(21.0, 21.0, 2.0, 5, 109, 2, unit_size))
    for _ in range(6):
        body.extend(struct.pack("<I", 0))

    # Outer header + raw deflate
    compressed = _compress_raw_deflate(bytes(body))
    header = version.encode("ascii") + struct.pack("<I", 0) + struct.pack("<I", 3) + b"\x00" * 16
    return header + compressed


def test_load_classic_121_scx(tmp_path: Path) -> None:
    p = tmp_path / "classic_island.scx"
    p.write_bytes(
        _build_synthetic_scenario(
            version="1.21",
            fver=1.26,
            size=32,
            stride=3,
            with_deadfood=False,
            with_pd4=False,
            unit_size=29,
        )
    )
    assert is_scenario_file(p)
    grid = load_scenario_file(p, name="Classic Island", players=2)

    assert grid.size == 32
    assert len(grid.player_starts) == 2
    assert (grid.terrain == int(TerrainKind.WATER)).sum() > 400
    assert (grid.terrain == int(TerrainKind.DESERT)).sum() > 80
    assert float(grid.elevation.max()) == 3.0
    assert any(o.kind == ObjectKind.GOLD for o in grid.objects)
    assert any(o.kind == ObjectKind.RELIC for o in grid.objects)
    assert sum(1 for o in grid.objects if o.kind == ObjectKind.TOWN_CENTER) == 2


def test_load_de_136_and_154_aoe2scenario(tmp_path: Path) -> None:
    for ver, fver, usz in (("1.36", 1.36, 29), ("1.54", 1.54, 33)):
        p = tmp_path / f"de_{ver}.aoe2scenario"
        p.write_bytes(
            _build_synthetic_scenario(
                version=ver,
                fver=fver,
                size=32,
                stride=7,
                with_deadfood=True,
                with_pd4=True,
                unit_size=usz,
            )
        )
        grid = load_scenario_file(p, name=f"DE {ver}", players=2)
        assert grid.size == 32
        assert len(grid.player_starts) == 2
        assert (grid.terrain == int(TerrainKind.WATER)).sum() > 400
        assert (grid.terrain == int(TerrainKind.GRASS)).sum() > 200
        assert sum(1 for o in grid.objects if o.kind == ObjectKind.GOLD) == 2
        assert sum(1 for o in grid.objects if o.kind == ObjectKind.TOWN_CENTER) == 2


def test_sibling_scx_autoloads_for_landless_rms(tmp_path: Path) -> None:
    scx_path = tmp_path / "real_world_demo.scx"
    scx_path.write_bytes(
        _build_synthetic_scenario(
            version="1.36",
            fver=1.36,
            size=32,
            stride=7,
            with_deadfood=True,
            with_pd4=True,
            unit_size=29,
        )
    )
    rms_path = tmp_path / "real_world_demo.rms"
    rms_path.write_text(
        """
<TERRAIN_GENERATION>
create_terrain FOREST {
  base_terrain DESERT
  land_percent 100
  number_of_clumps 10
}
""",
        encoding="utf-8",
    )

    assert find_companion_scenario(rms_path) == scx_path
    script = parse_rms_file(rms_path, seed=42, map_size=MapSize.TINY, players=2)
    assert not script.land_blocks

    grid = generate_map_from_rms(
        script,
        map_size=MapSize.TINY,
        players=2,
        seed=42,
        source_path=str(rms_path),
    )
    stats = grid.summary_stats()
    assert float(stats["water_pct"]) > 40.0
    assert float(stats["forest_pct"]) > 5.0
    assert sum(1 for o in grid.objects if o.kind == ObjectKind.TOWN_CENTER) == 2


def test_cli_render_aoe2scenario_json_contract(tmp_path: Path) -> None:
    scen = tmp_path / "custom_duel.aoe2scenario"
    scen.write_bytes(
        _build_synthetic_scenario(
            version="1.54",
            fver=1.54,
            size=32,
            stride=7,
            with_deadfood=True,
            with_pd4=True,
            unit_size=33,
        )
    )
    out_png = tmp_path / "out.png"
    res = runner.invoke(
        app,
        ["render", str(scen), "--style", "diorama", "--width", "640", "--height", "416", "--output", str(out_png), "--json"],
    )
    assert res.exit_code == 0, res.output
    assert out_png.is_file() and out_png.stat().st_size > 1000
    payload = json.loads(res.stdout)
    assert payload["style"] == "diorama"
    assert payload["width"] == 640
    assert payload["height"] == 416
    assert float(payload["stats"]["water_pct"]) > 40.0
