"""Clean-room unit tests for the `.aoe2record` replay reader."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.formats import is_replay_file, load_replay_file, load_replay_raw
from aoe2previewz.models import ObjectKind, TerrainKind


def _de_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return b"\x60\x0a" + struct.pack("<H", len(raw)) + raw


def _pack_replay_object(
    *,
    otype: int,
    pid: int,
    oid: int,
    inst_id: int,
    x: float,
    y: float,
    z: float = 0.0,
    hp: float = 100.0,
    status: int = 2,
) -> bytes:
    buf = bytearray(40)
    struct.pack_into("<BBHHi", buf, 0, otype, pid, oid, 0x0102, -1)
    struct.pack_into("<fB", buf, 10, hp, status)
    struct.pack_into("<I", buf, 18, inst_id)
    struct.pack_into("<fff", buf, 23, x, y, z)
    return bytes(buf)


def _build_synthetic_de_replay(size: int = 48) -> bytes:
    hdr = bytearray()
    hdr += b"VER 9.4\x00"
    hdr += struct.pack("<fI", -1.0, 4515430)
    hdr += b"\x00" * 120

    # Player names (two humans duplicated + one AI script + leader) + map path
    hdr += _de_str("Alice") + _de_str("Alice") + b"\x00" * 24
    hdr += _de_str("Bob") + _de_str("Bob") + b"\x00" * 24
    hdr += _de_str("PromiDE") + _de_str("King Arthur") + b"\x00" * 24
    hdr += _de_str("NONE:NONE:::false") + b"\x00" * 16
    hdr += _de_str("BASE:RANDOM_MAPS:rm_arabia.rms::false") + b"\x00" * 32

    if len(hdr) < 600:
        hdr += b"\x00" * (600 - len(hdr))

    # MapInfo: size_x, size_y, num_zones
    n_tiles = size * size
    nz = 2
    hdr += struct.pack("<III", size, size, nz)
    n_floats = 30
    for _ in range(nz):
        hdr += struct.pack("<I", n_tiles)
        hdr += b"\x00" * (2 * n_tiles + 2044)
        hdr += struct.pack("<I", n_floats)
        hdr += b"\x00" * (4 * n_floats)
        hdr += struct.pack("<I", 1)

    # all_visible, fog_of_war
    hdr += bytes([0, 1])

    # 10-byte DE tile array: grass base, water strip along top, forest block, elevated hill
    tiles = np.zeros((size, size, 10), dtype=np.uint8)
    tiles[:, :, 0] = 0  # grass
    tiles[:, :, 1] = 255
    tiles[:, :, 2] = 0
    tiles[:, :, 3] = 0  # elevation
    tiles[:8, :, 0] = 1  # water
    tiles[18:24, 18:24, 0] = 10  # forest
    tiles[30:38, 30:38, 3] = 4  # hill elevation 4
    hdr += tiles.tobytes()

    # Initial objects (TCs, gold, stone, relic, sheep)
    hdr += b"\x00" * 64
    hdr += _pack_replay_object(otype=80, pid=1, oid=109, inst_id=101, x=14.0, y=14.0, hp=2400.0)
    hdr += _pack_replay_object(otype=80, pid=2, oid=109, inst_id=102, x=34.0, y=34.0, hp=2400.0)
    hdr += _pack_replay_object(otype=80, pid=3, oid=109, inst_id=103, x=14.0, y=34.0, hp=2400.0)
    hdr += _pack_replay_object(otype=10, pid=0, oid=66, inst_id=201, x=20.5, y=12.5, hp=0.0)
    hdr += _pack_replay_object(otype=10, pid=0, oid=102, inst_id=202, x=28.5, y=32.5, hp=0.0)
    hdr += _pack_replay_object(otype=30, pid=0, oid=285, inst_id=203, x=24.5, y=24.5, hp=0.0)
    hdr += _pack_replay_object(otype=70, pid=0, oid=594, inst_id=204, x=16.5, y=15.5, hp=7.0)
    # Duplicate instance ID should be deduplicated
    hdr += _pack_replay_object(otype=10, pid=0, oid=66, inst_id=201, x=20.5, y=12.5, hp=0.0)

    comp = zlib.compressobj(level=6, wbits=-15)
    payload = comp.compress(bytes(hdr)) + comp.flush()
    hdr_len = 8 + len(payload)
    return struct.pack("<II", hdr_len, 0) + payload


def test_load_synthetic_de_replay_extracts_terrain_elevation_objects_and_names(tmp_path: Path) -> None:
    replay_path = tmp_path / "match.aoe2record"
    replay_path.write_bytes(_build_synthetic_de_replay(size=48))
    assert is_replay_file(replay_path)

    raw = load_replay_raw(replay_path)
    assert raw.name == "Arabia"
    assert "DE 4515430" in raw.version
    assert raw.size == 48
    assert raw.terrain_ids.shape == (48, 48)
    assert raw.elevation[34, 34] == 4.0
    assert raw.player_names == {1: "Alice", 2: "Bob", 3: "King Arthur"}
    assert [ps.name for ps in raw.player_starts] == ["Alice", "Bob", "King Arthur"]
    assert len(raw.objects) == 7  # duplicate inst_id 201 ignored

    grid = load_replay_file(replay_path)
    assert grid.name == "Arabia"
    assert grid.players == 3
    kinds = {o.kind for o in grid.objects}
    assert {ObjectKind.TOWN_CENTER, ObjectKind.GOLD, ObjectKind.STONE, ObjectKind.RELIC, ObjectKind.SHEEP}.issubset(kinds)
    assert int((grid.terrain == int(TerrainKind.WATER)).sum()) > 0 or int((grid.terrain == int(TerrainKind.DEEP_WATER)).sum()) > 0


def test_corrupt_or_truncated_replay_raises_clean_error_and_cli_handles_gracefully(tmp_path: Path) -> None:
    bad = tmp_path / "broken.aoe2record"
    bad.write_bytes(b"not a replay")

    with pytest.raises(ValueError, match="truncated|corrupt|unsupported"):
        load_replay_raw(bad)

    runner = CliRunner()
    res = runner.invoke(app, ["render", str(bad), "--output", str(tmp_path / "out.png")])
    assert res.exit_code == 1
    assert "Error:" in res.stdout


def test_cli_render_aoe2record_json_contract(tmp_path: Path) -> None:
    replay_path = tmp_path / "my_match.aoe2record"
    replay_path.write_bytes(_build_synthetic_de_replay(size=48))
    out_png = tmp_path / "replay_diorama.png"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "render",
            str(replay_path),
            "--style",
            "diorama",
            "--width",
            "800",
            "--height",
            "520",
            "--supersample",
            "1.0",
            "--output",
            str(out_png),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["style"] == "diorama"
    assert payload["width"] == 800
    assert payload["height"] == 520
    assert payload["stats"]["objects"] == 7
    assert out_png.is_file() and out_png.stat().st_size > 5_000
