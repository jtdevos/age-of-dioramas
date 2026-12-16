"""Decoder for AoE2:DE SLD (SLDX v4) sprites and DDS terrain textures."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


class UnsupportedSpriteFormatError(ValueError):
    """Raised when a sprite file uses an unsupported header or format (e.g., legacy SMX)."""


@dataclass(slots=True)
class SLDFrame:
    """Decoded layers for a single frame of an AoE2:DE SLD sprite."""

    index: int
    canvas_width: int
    canvas_height: int
    hotspot_x: int
    hotspot_y: int
    main_rgba: np.ndarray | None  # (H, W, 4) uint8
    shadow_alpha: np.ndarray | None  # (H, W) uint8
    player_mask: np.ndarray | None  # (H, W) uint8


@dataclass(slots=True)
class SLDSprite:
    """Decoded AoE2:DE SLD sprite containing one or more frames."""

    version: int
    num_frames: int
    frames: list[SLDFrame]


def decode_bc1_blocks(raw: bytes) -> np.ndarray:
    """Decode `N` 8-byte BC1/DXT1 blocks into an `(N, 4, 4, 4)` uint8 RGBA array."""
    if not raw:
        return np.zeros((0, 4, 4, 4), dtype=np.uint8)
    n_blocks = len(raw) // 8
    arr = np.frombuffer(raw[: n_blocks * 8], dtype=np.uint8).reshape(n_blocks, 8)

    c0_u16 = arr[:, 0].astype(np.uint16) | (arr[:, 1].astype(np.uint16) << 8)
    c1_u16 = arr[:, 2].astype(np.uint16) | (arr[:, 3].astype(np.uint16) << 8)

    def _rgb565(c: np.ndarray) -> np.ndarray:
        r = ((c >> 11) & 0x1F).astype(np.uint16)
        g = ((c >> 5) & 0x3F).astype(np.uint16)
        b = (c & 0x1F).astype(np.uint16)
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1)

    rgb0 = _rgb565(c0_u16)  # (N, 3)
    rgb1 = _rgb565(c1_u16)  # (N, 3)

    opaque = c0_u16 > c1_u16  # (N,)
    palette = np.zeros((n_blocks, 4, 4), dtype=np.uint8)
    palette[:, 0, :3] = rgb0
    palette[:, 0, 3] = 255
    palette[:, 1, :3] = rgb1
    palette[:, 1, 3] = 255

    # Color 2
    c2_opaque = ((2 * rgb0 + rgb1 + 1) // 3).astype(np.uint8)
    c2_alpha = ((rgb0 + rgb1) // 2).astype(np.uint8)
    palette[:, 2, :3] = np.where(opaque[:, None], c2_opaque, c2_alpha)
    palette[:, 2, 3] = 255

    # Color 3 (black transparent when c0 <= c1)
    c3_opaque = ((rgb0 + 2 * rgb1 + 1) // 3).astype(np.uint8)
    palette[:, 3, :3] = np.where(opaque[:, None], c3_opaque, 0)
    palette[:, 3, 3] = np.where(opaque, 255, 0)

    bits = (
        arr[:, 4].astype(np.uint32)
        | (arr[:, 5].astype(np.uint32) << 8)
        | (arr[:, 6].astype(np.uint32) << 16)
        | (arr[:, 7].astype(np.uint32) << 24)
    )
    shifts = np.arange(16, dtype=np.uint32) * 2
    idx = ((bits[:, None] >> shifts[None, :]) & 0x3).astype(np.intp)  # (N, 16)

    block_rows = np.arange(n_blocks, dtype=np.intp)[:, None]
    pixels = palette[block_rows, idx]  # (N, 16, 4)
    return pixels.reshape(n_blocks, 4, 4, 4)


def decode_bc4_blocks(raw: bytes) -> np.ndarray:
    """Decode `N` 8-byte BC4 single-channel blocks into an `(N, 4, 4)` uint8 array."""
    if not raw:
        return np.zeros((0, 4, 4), dtype=np.uint8)
    n_blocks = len(raw) // 8
    arr = np.frombuffer(raw[: n_blocks * 8], dtype=np.uint8).reshape(n_blocks, 8)

    a0 = arr[:, 0].astype(np.uint16)
    a1 = arr[:, 1].astype(np.uint16)

    palette = np.zeros((n_blocks, 8), dtype=np.uint8)
    palette[:, 0] = a0
    palette[:, 1] = a1

    gt = a0 > a1
    for i in range(1, 7):
        v_gt = (((7 - i) * a0 + i * a1 + 3) // 7).astype(np.uint8)
        if i <= 4:
            v_le = (((5 - i) * a0 + i * a1 + 2) // 5).astype(np.uint8)
            palette[:, i + 1] = np.where(gt, v_gt, v_le)
        elif i == 5:
            palette[:, 6] = np.where(gt, v_gt, 0)
        else:
            palette[:, 7] = np.where(gt, v_gt, 255)

    bits = np.zeros(n_blocks, dtype=np.uint64)
    for b_idx in range(6):
        bits |= arr[:, 2 + b_idx].astype(np.uint64) << (8 * b_idx)

    shifts = np.arange(16, dtype=np.uint64) * 3
    idx = ((bits[:, None] >> shifts[None, :]) & 0x7).astype(np.intp)
    block_rows = np.arange(n_blocks, dtype=np.intp)[:, None]
    return palette[block_rows, idx].reshape(n_blocks, 4, 4)


def _decode_command_layer(
    data: bytes,
    cmd_offset: int,
    cmd_count: int,
    canvas_w: int,
    canvas_h: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    is_bc1: bool,
    delta_base: np.ndarray | None,
) -> np.ndarray:
    """Decode a skip/draw BC1 or BC4 SLD layer into a full-canvas array."""
    channels = 4 if is_bc1 else 1
    out = (
        delta_base.copy()
        if delta_base is not None
        else np.zeros((canvas_h, canvas_w, channels) if is_bc1 else (canvas_h, canvas_w), dtype=np.uint8)
    )
    if cmd_count <= 0 or x2 <= x1 or y2 <= y1:
        return out

    cmds = struct.unpack_from(f"<{cmd_count * 2}B", data, cmd_offset)
    skips = cmds[0::2]
    draws = cmds[1::2]
    total_draw = sum(draws)
    block_data_start = cmd_offset + cmd_count * 2
    block_bytes = data[block_data_start : block_data_start + total_draw * 8]
    if len(block_bytes) < total_draw * 8:
        return out

    decoded = decode_bc1_blocks(block_bytes) if is_bc1 else decode_bc4_blocks(block_bytes)
    blocks_w = max(1, (x2 - x1 + 3) // 4)

    # Map each drawn block index to (bx, by) inside [x1, x2) x [y1, y2)
    dst_indices: list[int] = []
    cur = 0
    for skip, draw in zip(skips, draws):
        cur += skip
        if draw:
            dst_indices.extend(range(cur, cur + draw))
            cur += draw

    for src_i, blk_idx in enumerate(dst_indices):
        by, bx = divmod(blk_idx, blocks_w)
        px = x1 + bx * 4
        py = y1 + by * 4
        if px >= canvas_w or py >= canvas_h:
            continue
        copy_w = min(4, canvas_w - px)
        copy_h = min(4, canvas_h - py)
        out[py : py + copy_h, px : px + copy_w] = decoded[src_i, :copy_h, :copy_w]

    return out


def decode_sld_bytes(data: bytes, *, max_frames: int | None = None) -> SLDSprite:
    """Decode an AoE2:DE `.sld` (`SLDX` v4) binary buffer into `SLDSprite`."""
    if len(data) < 16:
        raise UnsupportedSpriteFormatError("Sprite buffer too short (< 16 bytes).")

    magic, version, num_frames, _u1, _u2, _u3 = struct.unpack_from("<4sHHHHI", data, 0)
    if magic in (b"SMPX", b"SMX\x00"):
        raise UnsupportedSpriteFormatError("Legacy .smx/.smp sprite format is not supported by the SLDX decoder.")
    if magic != b"SLDX":
        raise UnsupportedSpriteFormatError(f"Unsupported sprite header magic: {magic!r}")

    limit = num_frames if max_frames is None else min(num_frames, max(0, max_frames))
    frames: list[SLDFrame] = []
    pos = 16
    prev_frame: SLDFrame | None = None

    for fi in range(limit):
        if pos + 12 > len(data):
            break
        cw, ch, hx, hy, ftype, _uf, fidx = struct.unpack_from("<HHHHBBH", data, pos)
        pos += 12

        main_rgba: np.ndarray | None = None
        shadow_alpha: np.ndarray | None = None
        player_mask: np.ndarray | None = None
        main_rect = (0, 0, cw, ch)

        if ftype & 0x01:
            llen, x1, y1, x2, y2, flag, _ul, cmds = struct.unpack_from("<IHHHHBBH", data, pos)
            main_rect = (x1, y1, x2, y2)
            base = prev_frame.main_rgba if ((flag & 0x80) and prev_frame is not None) else None
            main_rgba = _decode_command_layer(
                data,
                pos + 16,
                cmds,
                cw,
                ch,
                x1,
                y1,
                x2,
                y2,
                is_bc1=True,
                delta_base=base,
            )
            pos += (llen + 3) & ~3

        if ftype & 0x02:
            llen, sx1, sy1, sx2, sy2, flag, _ul, cmds = struct.unpack_from("<IHHHHBBH", data, pos)
            base = prev_frame.shadow_alpha if ((flag & 0x80) and prev_frame is not None) else None
            shadow_alpha = _decode_command_layer(
                data,
                pos + 16,
                cmds,
                cw,
                ch,
                sx1,
                sy1,
                sx2,
                sy2,
                is_bc1=False,
                delta_base=base,
            )
            pos += (llen + 3) & ~3

        if ftype & 0x04:
            llen = struct.unpack_from("<I", data, pos)[0]
            pos += (llen + 3) & ~3

        if ftype & 0x08:
            llen = struct.unpack_from("<I", data, pos)[0]
            pos += (llen + 3) & ~3

        if ftype & 0x10:
            llen, flag, _ul, cmds = struct.unpack_from("<IBBH", data, pos)
            mx1, my1, mx2, my2 = main_rect
            base = prev_frame.player_mask if ((flag & 0x80) and prev_frame is not None) else None
            player_mask = _decode_command_layer(
                data,
                pos + 8,
                cmds,
                cw,
                ch,
                mx1,
                my1,
                mx2,
                my2,
                is_bc1=False,
                delta_base=base,
            )
            pos += (llen + 3) & ~3

        frame = SLDFrame(
            index=fidx if fidx else fi,
            canvas_width=cw,
            canvas_height=ch,
            hotspot_x=hx,
            hotspot_y=hy,
            main_rgba=main_rgba,
            shadow_alpha=shadow_alpha,
            player_mask=player_mask,
        )
        frames.append(frame)
        prev_frame = frame

    return SLDSprite(version=version, num_frames=num_frames, frames=frames)


def decode_sld_file(path: Path, *, max_frames: int | None = 1) -> SLDSprite:
    """Read and decode a `.sld` file from disk."""
    return decode_sld_bytes(path.read_bytes(), max_frames=max_frames)


def render_sld_frame(
    frame: SLDFrame,
    *,
    player_rgb: tuple[int, int, int] | None = None,
    include_shadow: bool = True,
    trim: bool = True,
) -> tuple[Image.Image, tuple[int, int]]:
    """Composite an `SLDFrame` into an RGBA Pillow Image and `(anchor_x, anchor_y)` hotspot."""
    h, w = frame.canvas_height, frame.canvas_width
    if frame.main_rgba is not None:
        rgba = frame.main_rgba.astype(np.float32)
    else:
        rgba = np.zeros((h, w, 4), dtype=np.float32)

    # Apply luminance-preserving player color remapping where player_mask > 0
    if player_rgb is not None and frame.player_mask is not None:
        mask = (frame.player_mask.astype(np.float32) / 255.0) * (rgba[..., 3] > 0)
        if mask.any():
            # Preserve shading details from the underlying grayscale/blue-tinted sprite pixels
            lum = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]) / 185.0
            shade = np.clip(0.35 + lum * 0.85, 0.25, 1.35)
            tinted = np.stack(
                [
                    np.clip(player_rgb[0] * shade, 0.0, 255.0),
                    np.clip(player_rgb[1] * shade, 0.0, 255.0),
                    np.clip(player_rgb[2] * shade, 0.0, 255.0),
                ],
                axis=-1,
            )
            rgba[..., :3] = rgba[..., :3] * (1.0 - mask[..., None]) + tinted * mask[..., None]

    # Composite soft shadow underneath the main sprite
    if include_shadow and frame.shadow_alpha is not None:
        sh_a = (frame.shadow_alpha.astype(np.float32) / 255.0) * 0.45
        fg_a = rgba[..., 3] / 255.0
        # Porter-Duff `over` with black shadow underneath foreground
        out_a = fg_a + sh_a * (1.0 - fg_a)
        safe_a = np.maximum(out_a, 1e-5)
        # Shadow RGB is (0, 0, 0), so foreground RGB scales by fg_a / out_a
        rgba[..., :3] = (rgba[..., :3] * fg_a[..., None]) / safe_a[..., None]
        rgba[..., 3] = out_a * 255.0

    out_u8 = np.clip(rgba, 0, 255).astype(np.uint8)
    hx, hy = frame.hotspot_x, frame.hotspot_y

    if trim:
        nz_y, nz_x = np.where(out_u8[..., 3] > 0)
        if len(nz_x) > 0:
            x0, x1 = int(nz_x.min()), int(nz_x.max()) + 1
            y0, y1 = int(nz_y.min()), int(nz_y.max()) + 1
            out_u8 = out_u8[y0:y1, x0:x1]
            hx -= x0
            hy -= y0

    return Image.fromarray(out_u8, mode="RGBA"), (hx, hy)


def load_terrain_texture(path: Path, size: int = 128) -> Image.Image | None:
    """Load a local AoE2:DE `.dds` terrain texture and resize it cleanly, or return `None`."""
    try:
        with Image.open(path) as img:
            rgba = img.convert("RGBA")
            if size > 0 and rgba.size != (size, size):
                rgba = rgba.resize((size, size), resample=Image.Resampling.BILINEAR)
            return rgba
    except OSError:
        return None
