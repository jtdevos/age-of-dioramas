"""Clean-room unit tests for `.aoe2record` timeline extraction and match playback."""

from __future__ import annotations

import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.formats import load_replay_timeline
from aoe2previewz.render.playback import PlaybackConfig, export_replay_playback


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
    hp: float = 100.0,
) -> bytes:
    buf = bytearray(40)
    struct.pack_into("<BBHHi", buf, 0, otype, pid, oid, 0x0102, -1)
    struct.pack_into("<fB", buf, 10, hp, 2)
    struct.pack_into("<I", buf, 18, inst_id)
    struct.pack_into("<fff", buf, 23, x, y, 0.0)
    return bytes(buf)


def _action_op(payload: bytes, seq: int = 1) -> bytes:
    return struct.pack("<II", 1, len(payload)) + payload + struct.pack("<I", seq)


def _spatial_action(
    aid: int,
    pid: int,
    x: float,
    y: float,
    *,
    building_id: int | None = None,
    seq: int = 1,
) -> bytes:
    payload = bytearray(struct.pack("<BBHIff", aid, pid, 0, 1, x, y))
    if building_id is not None:
        payload += struct.pack("<I", building_id)
    return _action_op(bytes(payload), seq=seq)


def _sync_op(dt_ms: int) -> bytes:
    return struct.pack("<II", 2, dt_ms)


def _viewlock_op(x: float, y: float, pid: int) -> bytes:
    return struct.pack("<IffI", 3, x, y, pid)


def _chat_op_neg1(msg: bytes) -> bytes:
    return struct.pack("<IiI", 4, -1, len(msg)) + msg


def _chat_op_inline(msg: bytes) -> bytes:
    return struct.pack("<Ii", 4, len(msg)) + msg


def _build_synthetic_replay_with_body(size: int = 64, *, empty_body: bool = False) -> bytes:
    hdr = bytearray()
    hdr += b"VER 9.4\x00"
    hdr += struct.pack("<fI", -1.0, 4515430)
    hdr += b"\x00" * 120

    hdr += _de_str("Alice") + _de_str("Alice") + b"\x00" * 24
    hdr += _de_str("Bob") + _de_str("Bob") + b"\x00" * 24
    hdr += _de_str("NONE:NONE:::false") + b"\x00" * 16
    hdr += _de_str("BASE:RANDOM_MAPS:rm_arabia.rms::false") + b"\x00" * 32
    if len(hdr) < 600:
        hdr += b"\x00" * (600 - len(hdr))

    n_tiles = size * size
    hdr += struct.pack("<III", size, size, 1)
    hdr += struct.pack("<I", n_tiles)
    hdr += b"\x00" * (2 * n_tiles + 2044)
    hdr += struct.pack("<I", 30)
    hdr += b"\x00" * (4 * 30)
    hdr += struct.pack("<I", 1)
    hdr += bytes([0, 1])

    tiles = np.zeros((size, size, 10), dtype=np.uint8)
    tiles[:, :, 0] = 0
    tiles[:, :, 1] = 255
    tiles[:8, :, 0] = 1
    tiles[28:36, 28:36, 3] = 3
    hdr += tiles.tobytes()

    hdr += b"\x00" * 64
    hdr += _pack_replay_object(otype=80, pid=1, oid=109, inst_id=101, x=14.0, y=14.0, hp=2400.0)
    hdr += _pack_replay_object(otype=80, pid=2, oid=109, inst_id=102, x=48.0, y=48.0, hp=2400.0)

    comp = zlib.compressobj(level=6, wbits=-15)
    compressed_hdr = comp.compress(bytes(hdr)) + comp.flush()
    hdr_len = 8 + len(compressed_hdr)

    body = bytearray()
    # Initial DE meta block (op=5, 32 bytes, checksum interval = 500)
    body += struct.pack("<II", 5, 500) + b"\x00" * 24

    if not empty_body:
        body += _sync_op(5000)
        body += _viewlock_op(14.0, 14.0, 1)
        body += _spatial_action(0x66, 1, 18.5, 16.0, building_id=70, seq=1)  # build house
        body += _spatial_action(0x69, 1, 22.0, 20.0, seq=2)  # wall
        body += _chat_op_neg1(b"glhf")
        body += _sync_op(15000)
        # Synthetic 360-byte DE sync checksum block followed by VIEWLOCK
        body += b"\x00" * 360
        body += _viewlock_op(30.0, 30.0, 2)
        body += _spatial_action(0x03, 1, 30.0, 28.0, seq=3)  # move
        body += _spatial_action(0x00, 2, 32.0, 30.0, seq=4)  # order
        body += _chat_op_inline(b"hi")
        body += _sync_op(20000)
        body += _spatial_action(0x02, 1, 20.0, 14.0, seq=5)  # work
        body += _spatial_action(0x1F, 2, 40.0, 38.0, seq=6)  # patrol
        # Out-of-bounds action should be ignored cleanly
        body += _spatial_action(0x03, 1, 999.0, 12.0, seq=7)
        body += _sync_op(25000)
        # Resign player 2 (0x0B)
        body += _action_op(bytes([0x0B, 2, 0, 0]), seq=8)

    # POSTGAME terminator
    body += struct.pack("<I", 6)

    return struct.pack("<II", hdr_len, 0) + compressed_hdr + bytes(body)


def test_load_replay_timeline_parses_events_and_resignations(tmp_path: Path) -> None:
    replay_path = tmp_path / "match.aoe2record"
    replay_path.write_bytes(_build_synthetic_replay_with_body())

    tl = load_replay_timeline(replay_path)
    assert tl.duration_ms == 65_000
    assert tl.parsed_pct == 100.0
    assert tl.resignations == {2: 65_000}
    assert len(tl.events) == 6
    assert [e.kind for e in tl.events] == ["build", "wall", "move", "order", "work", "patrol"]
    assert tl.events[0].building_id == 70
    assert (tl.events[0].x, tl.events[0].y) == (18.5, 16.0)
    assert tl.events[2].player_id == 1 and tl.events[2].time_ms == 20_000
    assert tl.events[3].player_id == 2 and tl.events[3].time_ms == 20_000
    assert tl.warnings == []


def test_export_replay_playback_overlays_and_formats(tmp_path: Path) -> None:
    replay_path = tmp_path / "match.aoe2record"
    replay_path.write_bytes(_build_synthetic_replay_with_body())

    # 1. Heatmap WebP
    webp_out = tmp_path / "heat.webp"
    res_h = export_replay_playback(
        replay_path,
        webp_out,
        config=PlaybackConfig(width=480, height=312, frames=6, fps=4, overlay="heatmap", supersample=1.0),
    )
    assert res_h.format == "webp"
    assert res_h.overlay == "heatmap"
    assert res_h.frames == 6
    assert webp_out.is_file() and webp_out.stat().st_size > 2_000
    with Image.open(webp_out) as im:
        assert im.size == (480, 312)
        assert getattr(im, "n_frames", 1) == 6
        im.seek(0)
        f0 = np.asarray(im.convert("RGB"), dtype=np.int16)
        im.seek(5)
        f_last = np.asarray(im.convert("RGB"), dtype=np.int16)
        assert np.abs(f_last - f0).mean() > 1.0

    # 2. Dots GIF
    gif_out = tmp_path / "dots.gif"
    res_d = export_replay_playback(
        replay_path,
        gif_out,
        config=PlaybackConfig(width=480, height=312, frames=6, fps=4, overlay="dots", supersample=1.0),
    )
    assert res_d.format == "gif"
    assert gif_out.is_file() and gif_out.stat().st_size > 2_000
    with Image.open(gif_out) as im:
        assert im.size == (480, 312)
        assert getattr(im, "n_frames", 1) == 6

    # 3. Both WebP
    both_out = tmp_path / "both.webp"
    res_b = export_replay_playback(
        replay_path,
        both_out,
        config=PlaybackConfig(width=480, height=312, frames=6, fps=4, overlay="both", supersample=1.0),
    )
    assert res_b.overlay == "both"
    assert both_out.is_file() and both_out.stat().st_size > 2_000

    # 4. MP4 when ffmpeg is available
    if shutil.which("ffmpeg"):
        mp4_out = tmp_path / "both.mp4"
        res_m = export_replay_playback(
            replay_path,
            mp4_out,
            config=PlaybackConfig(width=480, height=312, frames=6, fps=4, overlay="both", supersample=1.0),
        )
        assert res_m.format == "mp4"
        assert mp4_out.is_file() and mp4_out.stat().st_size > 1_000


def test_playback_empty_body_fallback(tmp_path: Path) -> None:
    replay_path = tmp_path / "empty.aoe2record"
    replay_path.write_bytes(_build_synthetic_replay_with_body(empty_body=True))

    tl = load_replay_timeline(replay_path)
    assert tl.events == []
    assert any("no spatial gameplay actions" in w.lower() for w in tl.warnings)

    out_webp = tmp_path / "empty.webp"
    res = export_replay_playback(
        replay_path,
        out_webp,
        config=PlaybackConfig(width=480, height=312, frames=4, fps=4, overlay="heatmap", supersample=1.0),
    )
    assert res.events == 0
    assert res.frames == 4
    assert out_webp.is_file() and out_webp.stat().st_size > 1_000


def test_cli_render_motion_playback_json_and_rms_error(tmp_path: Path) -> None:
    replay_path = tmp_path / "match.aoe2record"
    replay_path.write_bytes(_build_synthetic_replay_with_body())
    out_webp = tmp_path / "cli_dots.webp"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "render",
            str(replay_path),
            "--motion",
            "playback",
            "--overlay",
            "dots",
            "--frames",
            "6",
            "--fps",
            "4",
            "--width",
            "480",
            "--height",
            "312",
            "--supersample",
            "1.0",
            "--output",
            str(out_webp),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["motion"] == "playback"
    assert payload["overlay"] == "dots"
    assert payload["format"] == "webp"
    assert payload["frames"] == 6
    assert payload["fps"] == 4
    assert payload["duration_seconds"] == 65.0
    assert payload["events"] == 6
    assert payload["resignations"] == {"2": 65000}
    assert out_webp.is_file()

    # Non-replay .rms file should fail cleanly
    rms_path = Path("fixtures/sample_maps/Arabia.rms")
    bad = runner.invoke(
        app,
        ["render", str(rms_path), "--motion", "playback", "--output", str(tmp_path / "bad.webp")],
    )
    assert bad.exit_code == 1
    assert "recorded game" in bad.stdout.lower()
