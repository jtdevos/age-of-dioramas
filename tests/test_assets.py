"""Clean-room unit tests for the local AoE2:DE asset reader (locator, SLDX v4 decoder, cache)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aoe2previewz.assets import (
    SpriteCache,
    UnsupportedSpriteFormatError,
    decode_bc1_blocks,
    decode_bc4_blocks,
    decode_sld_bytes,
    find_graphics_dir,
    find_terrain_dir,
    load_terrain_texture,
    locate_object_sprite,
    locate_terrain_texture,
    render_sld_frame,
)
from aoe2previewz.models import ObjectKind, TerrainKind


def _pack_rgb565(r: int, g: int, b: int) -> int:
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def _bc1_solid_block(r: int, g: int, b: int, *, transparent: bool = False) -> bytes:
    """Build a synthetic 8-byte BC1 block (solid color, or 1-bit transparent when transparent=True)."""
    if transparent:
        # c0 <= c1 -> index 3 is transparent black
        return struct.pack("<HHI", 0, 0, 0xFFFFFFFF)
    c0 = _pack_rgb565(r, g, b)
    c1 = max(0, c0 - 1) if c0 > 0 else 0
    if c0 == c1:
        c0 = 0xFFFF
        c1 = 0x0000
    # All 16 pixels select index 0 (c0)
    return struct.pack("<HHI", c0, c1, 0x00000000)


def _bc4_solid_block(val: int) -> bytes:
    """Build a synthetic 8-byte BC4 block with uniform value `val`."""
    return struct.pack("<BB6s", val, max(0, val - 1), b"\x00" * 6)


def _pad4(chunk: bytes) -> bytes:
    rem = len(chunk) % 4
    return chunk + (b"\x00" * (4 - rem) if rem else b"")


def build_synthetic_sldx(
    *,
    width: int = 16,
    height: int = 16,
    hotspot: tuple[int, int] = (8, 12),
    main_blocks: bytes | None = None,
    shadow_blocks: bytes | None = None,
    player_blocks: bytes | None = None,
    extra_delta_frame: bool = False,
) -> bytes:
    """Build a clean-room synthetic SLDX v4 sprite binary for testing."""
    num_frames = 2 if extra_delta_frame else 1
    out = bytearray(struct.pack("<4sHHHHI", b"SLDX", 4, num_frames, 0, 16, 255))

    def _emit_frame(fidx: int, ftype: int, main_b: bytes | None, sh_b: bytes | None, pc_b: bytes | None, flag_main: int = 0) -> None:
        out.extend(struct.pack("<HHHHBBH", width, height, hotspot[0], hotspot[1], ftype, 0, fidx))
        if ftype & 0x01 and main_b is not None:
            n_blk = len(main_b) // 8
            llen = 16 + 2 + len(main_b)
            layer = struct.pack("<IHHHHBBHBB", llen, 0, 0, width, height, flag_main, 1, 1, 0, n_blk) + main_b
            out.extend(_pad4(layer))
        if ftype & 0x02 and sh_b is not None:
            n_blk = len(sh_b) // 8
            llen = 16 + 2 + len(sh_b)
            layer = struct.pack("<IHHHHBBHBB", llen, 0, 0, width, height, 0x01, 1, 1, 0, n_blk) + sh_b
            out.extend(_pad4(layer))
        if ftype & 0x10 and pc_b is not None:
            n_blk = len(pc_b) // 8
            llen = 8 + 2 + len(pc_b)
            layer = struct.pack("<IBBHBB", llen, 0x01, 1, 1, 0, n_blk) + pc_b
            out.extend(_pad4(layer))

    ftype0 = 0
    if main_blocks is not None:
        ftype0 |= 0x01
    if shadow_blocks is not None:
        ftype0 |= 0x02
    if player_blocks is not None:
        ftype0 |= 0x10
    _emit_frame(0, ftype0, main_blocks, shadow_blocks, player_blocks, flag_main=0x00)

    if extra_delta_frame and main_blocks is not None:
        # Frame 1 sets delta bit (0x80) and updates only block index 1 (skip=1, draw=1)
        patch = _bc1_solid_block(240, 200, 40)
        out.extend(struct.pack("<HHHHBBH", width, height, hotspot[0], hotspot[1], 0x01, 0, 1))
        llen = 16 + 2 + len(patch)
        layer = struct.pack("<IHHHHBBHBB", llen, 0, 0, width, height, 0x80, 1, 1, 1, 1) + patch
        out.extend(_pad4(layer))

    return bytes(out)


def test_decode_bc1_and_bc4_blocks() -> None:
    opaque = _bc1_solid_block(200, 80, 40)
    trans = _bc1_solid_block(0, 0, 0, transparent=True)
    rgba = decode_bc1_blocks(opaque + trans)
    assert rgba.shape == (2, 4, 4, 4)
    assert int(rgba[0, 0, 0, 3]) == 255
    assert int(rgba[0, 0, 0, 0]) >= 190
    assert int(rgba[1, 0, 0, 3]) == 0

    bc4 = decode_bc4_blocks(_bc4_solid_block(200) + _bc4_solid_block(0))
    assert bc4.shape == (2, 4, 4)
    assert int(bc4[0, 2, 2]) == 200
    assert int(bc4[1, 2, 2]) == 0


def test_decode_sldx_player_color_shadow_trim_and_delta() -> None:
    # 8x8 canvas = 4 blocks (2x2)
    # Block 0 (top-left): opaque grey + player mask 255
    # Block 1 (top-right): opaque green + player mask 0
    # Block 2 (bot-left): transparent + shadow 200
    # Block 3 (bot-right): transparent + shadow 0
    main_b = (
        _bc1_solid_block(180, 180, 180)
        + _bc1_solid_block(40, 180, 40)
        + _bc1_solid_block(0, 0, 0, transparent=True)
        + _bc1_solid_block(0, 0, 0, transparent=True)
    )
    sh_b = (
        _bc4_solid_block(0)
        + _bc4_solid_block(0)
        + _bc4_solid_block(200)
        + _bc4_solid_block(0)
    )
    pc_b = (
        _bc4_solid_block(255)
        + _bc4_solid_block(0)
        + _bc4_solid_block(0)
        + _bc4_solid_block(0)
    )

    raw = build_synthetic_sldx(
        width=8,
        height=8,
        hotspot=(4, 6),
        main_blocks=main_b,
        shadow_blocks=sh_b,
        player_blocks=pc_b,
        extra_delta_frame=True,
    )
    sprite = decode_sld_bytes(raw)
    assert sprite.version == 4
    assert sprite.num_frames == 2
    assert len(sprite.frames) == 2

    blue_img, (bx, by) = render_sld_frame(sprite.frames[0], player_rgb=(40, 110, 240), include_shadow=True, trim=True)
    red_img, _ = render_sld_frame(sprite.frames[0], player_rgb=(235, 50, 50), include_shadow=True, trim=True)
    assert blue_img.size == (8, 8)
    assert (bx, by) == (4, 6)

    b_arr = np.asarray(blue_img)
    r_arr = np.asarray(red_img)
    # Masked top-left block changes strongly between blue and red; unmasked top-right block stays green
    assert int(b_arr[1, 1, 2]) > int(b_arr[1, 1, 0]) + 60
    assert int(r_arr[1, 1, 0]) > int(r_arr[1, 1, 2]) + 60
    assert np.array_equal(b_arr[1, 6], r_arr[1, 6])
    # Bot-left shadow block has translucent alpha, bot-right is transparent
    assert 40 < int(b_arr[6, 1, 3]) < 150
    assert int(b_arr[6, 6, 3]) == 0

    # Delta frame 1 inherits block 0 from frame 0 and updates block 1
    f1_arr = sprite.frames[1].main_rgba
    assert f1_arr is not None
    assert int(f1_arr[1, 1, 3]) == 255
    assert int(f1_arr[1, 6, 0]) > 200


def test_unsupported_smx_raises_clean_error() -> None:
    with pytest.raises(UnsupportedSpriteFormatError):
        decode_sld_bytes(b"SMPX" + b"\x00" * 32)


def test_locator_and_sprite_cache_with_synthetic_tree(tmp_path: Path) -> None:
    # Graceful None when AoE2:DE is absent
    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_graphics_dir(empty) is None
    assert find_terrain_dir(empty) is None
    empty_cache = SpriteCache(steam_dir=empty, cache_dir=tmp_path / "cache_empty")
    assert empty_cache.is_available() is False
    assert empty_cache.get_object_sprite(ObjectKind.CASTLE) is None
    assert empty_cache.get_terrain_thumbnail(TerrainKind.GRASS) is None

    # Populate a fake AoE2:DE directory layout with synthetic SLDX + PNG-as-DDS/TGA check
    gfx_dir = empty / "resources" / "_common" / "drs" / "graphics"
    ter_dir = empty / "resources" / "_common" / "terrain" / "textures" / "2x"
    gfx_dir.mkdir(parents=True)
    ter_dir.mkdir(parents=True)

    main_b = _bc1_solid_block(200, 180, 140) * 4
    pc_b = _bc4_solid_block(255) + _bc4_solid_block(0) * 3
    (gfx_dir / "b_west_castle_age3_x1.sld").write_bytes(
        build_synthetic_sldx(width=8, height=8, hotspot=(4, 7), main_blocks=main_b, player_blocks=pc_b)
    )
    Image.new("RGBA", (32, 32), (90, 150, 70, 255)).save(ter_dir / "g_gr8.dds", format="PNG")

    assert find_graphics_dir(empty) == gfx_dir
    assert find_terrain_dir(empty) == ter_dir
    assert locate_object_sprite(ObjectKind.CASTLE, steam_dir=empty) == gfx_dir / "b_west_castle_age3_x1.sld"
    assert locate_terrain_texture(TerrainKind.GRASS, steam_dir=empty) == ter_dir / "g_gr8.dds"
    assert load_terrain_texture(ter_dir / "g_gr8.dds", size=16) is not None

    cache_dir = tmp_path / "cache"
    cache = SpriteCache(steam_dir=empty, cache_dir=cache_dir)
    assert cache.is_available() is True

    first = cache.get_object_sprite(ObjectKind.CASTLE, player_rgb=(50, 120, 240), max_dim=64)
    assert first is not None
    assert first[0].size == (8, 8)
    assert first[1] == (4, 7)
    assert list(cache_dir.glob("*.png"))
    assert list(cache_dir.glob("*.json"))

    # Clearing memory cache still hits disk cache cleanly even if source SLD bytes were replaced? (mtime unchanged -> disk hit)
    cache.clear_memory_cache()
    second = cache.get_object_sprite(ObjectKind.CASTLE, player_rgb=(50, 120, 240), max_dim=64)
    assert second is not None
    assert np.array_equal(np.asarray(first[0]), np.asarray(second[0]))

    t_thumb = cache.get_terrain_thumbnail(TerrainKind.GRASS, size=16)
    assert t_thumb is not None
    assert t_thumb.size == (16, 16)
