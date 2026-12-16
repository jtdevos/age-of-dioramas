"""Clean-room unit tests for sprite-overlay diorama & animation mode (--use-game-assets)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapGrid, MapObject, MapSize, ObjectKind, RenderConfig, TerrainKind
from aoe2previewz.render import render_map
from aoe2previewz.render.animate import AnimationConfig, render_animated_frames

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def _make_fake_sldx_tree(root: Path) -> Path:
    """Create a synthetic SLDX v4 sprite directory inside `root` for Town Centers."""
    gfx = root / "resources" / "_common" / "drs" / "graphics"
    gfx.mkdir(parents=True)

    # 8x8 opaque white+grey 4-block sprite with player-color mask on all 4 blocks
    c0 = ((230 >> 3) << 11) | ((230 >> 2) << 5) | (230 >> 3)
    c1 = 0x0000
    main_block = struct.pack("<HHI", c0, c1, 0x00000000)
    main_b = main_block * 4
    pc_b = struct.pack("<BB6s", 255, 254, b"\x00" * 6) * 4

    out = bytearray(struct.pack("<4sHHHHI", b"SLDX", 4, 1, 0, 16, 255))
    out.extend(struct.pack("<HHHHBBH", 8, 8, 4, 6, 0x11, 0, 0))
    main_llen = 16 + 2 + len(main_b)
    main_layer = struct.pack("<IHHHHBBHBB", main_llen, 0, 0, 8, 8, 0x00, 1, 1, 0, 4) + main_b
    out.extend(main_layer + b"\x00" * ((4 - len(main_layer) % 4) % 4))
    pc_llen = 8 + 2 + len(pc_b)
    pc_layer = struct.pack("<IBBHBB", pc_llen, 0x01, 1, 1, 0, 4) + pc_b
    out.extend(pc_layer + b"\x00" * ((4 - len(pc_layer) % 4) % 4))

    (gfx / "b_west_town_center_age2_x1.sld").write_bytes(bytes(out))
    return root


def test_diorama_sprite_overlay_and_player_colors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    fake_steam = _make_fake_sldx_tree(tmp_path / "fake_steam")
    empty_steam = tmp_path / "empty_steam"
    empty_steam.mkdir()

    size = 64
    terrain = np.full((size, size), int(TerrainKind.GRASS), dtype=np.uint8)
    elev = np.zeros((size, size), dtype=np.float32)

    grid_p1 = MapGrid(
        name="OverlayP1",
        size=size,
        seed=42,
        players=2,
        terrain=terrain.copy(),
        elevation=elev.copy(),
        objects=[MapObject(ObjectKind.TOWN_CENTER, 32.0, 32.0, player_id=1)],
    )
    grid_p2 = MapGrid(
        name="OverlayP2",
        size=size,
        seed=42,
        players=2,
        terrain=terrain.copy(),
        elevation=elev.copy(),
        objects=[MapObject(ObjectKind.TOWN_CENTER, 32.0, 32.0, player_id=2)],
    )

    proc_cfg = RenderConfig(style="diorama", width=800, height=520, show_title_card=False, use_game_assets=False)
    fallback_cfg = RenderConfig(
        style="diorama",
        width=800,
        height=520,
        show_title_card=False,
        use_game_assets=True,
        steam_dir=empty_steam,
    )
    sprite_cfg = RenderConfig(
        style="diorama",
        width=800,
        height=520,
        show_title_card=False,
        use_game_assets=True,
        steam_dir=fake_steam,
    )

    proc_arr = np.asarray(render_map(grid_p1, proc_cfg))
    fallback_arr = np.asarray(render_map(grid_p1, fallback_cfg))
    sprite_p1_arr = np.asarray(render_map(grid_p1, sprite_cfg))
    sprite_p2_arr = np.asarray(render_map(grid_p2, sprite_cfg))

    # Missing graphics directory falls back identically to procedural rendering
    assert np.array_equal(proc_arr, fallback_arr)
    # Synthetic sprite overlay visibly differs from procedural Town Center and reflects player color
    assert np.any(sprite_p1_arr != proc_arr)
    assert np.any(sprite_p1_arr != sprite_p2_arr)


def test_animate_and_cli_use_game_assets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    fake_steam = _make_fake_sldx_tree(tmp_path / "fake_steam")
    empty_steam = tmp_path / "empty_steam"
    empty_steam.mkdir()

    grid = MapGrid(
        name="AnimOverlay",
        size=48,
        seed=7,
        players=2,
        terrain=np.full((48, 48), int(TerrainKind.GRASS), dtype=np.uint8),
        elevation=np.zeros((48, 48), dtype=np.float32),
        objects=[MapObject(ObjectKind.TOWN_CENTER, 24.0, 24.0, player_id=1)],
    )

    frames_ok, used_ok, warns_ok = render_animated_frames(
        grid,
        AnimationConfig(width=400, height=260, frames=4, fps=8, use_game_assets=True, steam_dir=fake_steam),
    )
    assert len(frames_ok) == 4
    assert used_ok is True
    assert warns_ok == []

    frames_fb, used_fb, warns_fb = render_animated_frames(
        grid,
        AnimationConfig(width=400, height=260, frames=4, fps=8, use_game_assets=True, steam_dir=empty_steam),
    )
    assert len(frames_fb) == 4
    assert used_fb is False
    assert warns_fb

    out_png = tmp_path / "arabia_sprites.png"
    res = CliRunner().invoke(
        app,
        [
            "render",
            str(FIXTURES_DIR / "Arabia.rms"),
            "--style",
            "diorama",
            "--size",
            "tiny",
            "--width",
            "800",
            "--height",
            "520",
            "--use-game-assets",
            "--steam-dir",
            str(empty_steam),
            "--output",
            str(out_png),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert Path(payload["output"]).is_file()
