"""Seamless looping animated diorama renderer and GIF / APNG / MP4 exporter."""

from __future__ import annotations

import math
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from aoe2previewz.assets import SpriteCache
from aoe2previewz.models import MapGrid, ObjectKind, RenderConfig, TerrainKind
from aoe2previewz.render.diorama import (
    _FOREST_STYLE_OBJECT_KIND,
    _composite_game_sprite,
    _compute_iso_transform,
    _draw_boar,
    _draw_castle,
    _draw_cliffs,
    _draw_deer,
    _draw_forage,
    _draw_gold,
    _draw_house,
    _draw_mill,
    _draw_plinth_and_shadow,
    _draw_sheep,
    _draw_stone,
    _draw_title_and_legend,
    _draw_town_center,
    _draw_tree,
    _draw_wall,
    _draw_watch_tower,
    _draw_wolf,
    _make_studio_backdrop,
    _project,
    _splat_heightfield,
    _sprite_target_height,
    _upsample_terrain_and_elevation,
)
from aoe2previewz.render.palettes import load_font, player_color

AnimationFormat = Literal["webp", "gif", "apng", "mp4"]

_WATER_IDS = (
    int(TerrainKind.WATER),
    int(TerrainKind.MED_WATER),
    int(TerrainKind.DEEP_WATER),
    int(TerrainKind.SHALLOW),
    int(TerrainKind.MANGROVE_SHALLOW),
)

_FOREST_STYLES = {
    int(TerrainKind.FOREST): "oak",
    int(TerrainKind.PINE_FOREST): "pine",
    int(TerrainKind.PALM_FOREST): "palm",
    int(TerrainKind.JUNGLE): "jungle",
    int(TerrainKind.BAMBOO): "bamboo",
    int(TerrainKind.SNOW_FOREST): "snow",
    int(TerrainKind.ACACIA_FOREST): "palm",
    int(TerrainKind.MANGROVE_SHALLOW): "jungle",
}


@dataclass(slots=True)
class AnimationConfig:
    """Configuration for animated diorama export."""

    width: int = 960
    height: int = 624
    frames: int = 24
    fps: int = 12
    show_title_card: bool = True
    show_resources: bool = True
    show_player_badges: bool = True
    use_game_assets: bool = False
    steam_dir: Path | None = None


@dataclass(slots=True)
class AnimationResult:
    """Metadata returned by export_animated_diorama."""

    output_path: Path
    format: AnimationFormat
    width: int
    height: int
    frames: int
    fps: int
    used_game_assets: bool
    warnings: list[str]


def _splat_masks(
    t_hi: np.ndarray,
    elev_hi: np.ndarray,
    size: int,
    width: int,
    height: int,
    origin_x: float,
    origin_y: float,
    half_w: float,
    half_h: float,
    elev_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project terrain into screen-space (diamond_mask, water_mask) booleans."""
    res = t_hi.shape[0]
    scale = size / float(res)
    tx_vals = np.arange(res, dtype=np.float32) * scale
    water_hi = np.isin(t_hi, _WATER_IDS)

    diamond_mask = np.zeros((height, width), dtype=bool)
    water_mask = np.zeros((height, width), dtype=bool)

    for iy in range(res):
        ty = iy * scale
        e_row = elev_hi[iy]
        w_row = water_hi[iy]
        sx = np.rint(origin_x + (tx_vals - ty) * half_w).astype(np.int32)
        sy = np.rint(origin_y + (tx_vals + ty) * half_h - e_row * elev_scale).astype(np.int32)
        valid = (sx >= 1) & (sx < width - 2) & (sy >= 1) & (sy < height - 4)
        if not valid.any():
            continue
        sx_v = sx[valid]
        sy_v = sy[valid]
        w_v = w_row[valid]
        for dy in (0, 1, 2):
            diamond_mask[sy_v + dy, sx_v] = True
            diamond_mask[sy_v + dy, sx_v + 1] = True
            water_mask[sy_v + dy, sx_v] = w_v
            water_mask[sy_v + dy, sx_v + 1] = w_v

    return diamond_mask, water_mask


def _draw_animated_relic(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    pulse: float,
) -> None:
    r = max(3.5, s * 1.25)
    aura_scale = 1.25 + 0.45 * pulse
    aura_alpha = int(65 + 75 * pulse)
    draw.ellipse(
        [sx - r * aura_scale, sy - r * (aura_scale + 0.35), sx + r * aura_scale, sy + r * (aura_scale * 0.5)],
        fill=(255, 224, 96, aura_alpha),
    )
    draw.rectangle([sx - r * 0.35, sy - r * 1.35, sx + r * 0.35, sy], fill=(246, 202, 54), outline=(142, 98, 18))
    draw.ellipse([sx - r * 0.45, sy - r * 1.6, sx + r * 0.45, sy - r * 0.9], fill=(255, 246, 178))


def _draw_animated_tc_flag(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
    wave: float,
) -> None:
    r = max(8.5, s * 2.55)
    wall_h = r * 0.85
    roof_top_y = sy - wall_h - r * 0.85
    pole_top_y = roof_top_y - r * 0.65
    tip_x = sx + r * (0.48 + 0.10 * wave)
    tip_y = roof_top_y - r * 0.45 + wave * 1.8
    draw.line([(sx, roof_top_y), (sx, pole_top_y)], fill=(242, 236, 220), width=2)
    draw.polygon(
        [(sx, pole_top_y), (tip_x, tip_y), (sx, roof_top_y - r * 0.28)],
        fill=p_color,
    )


def render_animated_frames(
    grid: MapGrid,
    config: AnimationConfig,
) -> tuple[list[Image.Image], bool, list[str]]:
    """Render a seamless looping list of RGB PIL.Image frames for a MapGrid."""
    width = max(320, config.width - (config.width % 2))
    height = max(240, config.height - (config.height % 2))
    n_frames = max(4, min(96, config.frames))

    warnings: list[str] = []
    used_game_assets = False
    sprite_cache: SpriteCache | None = None
    scaled_sprites: dict[tuple, tuple[Image.Image, int, int]] = {}
    if config.use_game_assets:
        candidate_cache = SpriteCache(steam_dir=config.steam_dir)
        if candidate_cache.is_available():
            sprite_cache = candidate_cache
            used_game_assets = True
        else:
            warnings.append("No local AoE2:DE graphics directory detected; using procedural animation mode.")

    origin_x, origin_y, half_w, half_h, elev_scale = _compute_iso_transform(grid.size, width, height)

    # 1. Pre-render static studio backdrop + cutaway plinth + heightfield once
    bg_arr = _make_studio_backdrop(width, height)
    base_canvas = Image.fromarray(bg_arr, mode="RGB")
    _draw_plinth_and_shadow(base_canvas, grid, origin_x, origin_y, half_w, half_h, elev_scale)

    target_res = min(520, max(320, grid.size * 3))
    rgb_hi, elev_hi, t_hi = _upsample_terrain_and_elevation(grid, target_res)
    base_arr = np.asarray(base_canvas).copy()
    _splat_heightfield(
        base_arr,
        rgb_hi,
        elev_hi,
        grid.size,
        origin_x,
        origin_y,
        half_w,
        half_h,
        elev_scale,
    )
    diamond_mask, water_mask = _splat_masks(
        t_hi, elev_hi, grid.size, width, height, origin_x, origin_y, half_w, half_h, elev_scale
    )

    # Pre-render static title/legend overlay once
    title_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if config.show_title_card:
        tmp_title_base = Image.new("RGB", (width, height), (0, 0, 0))
        _draw_title_and_legend(
            tmp_title_base,
            grid,
            RenderConfig(style="diorama", width=width, height=height, show_title_card=True),
        )
        # Render directly onto title_overlay via helper by drawing on RGBA
        title_rgba = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        _draw_title_and_legend(
            title_rgba,  # type: ignore[arg-type]
            grid,
            RenderConfig(style="diorama", width=width, height=height, show_title_card=True),
        )
        title_overlay = title_rgba

    # Collect sorted renderables (trees + objects) with deterministic per-item phase offsets
    rng = random.Random(grid.seed + 1337)
    renderables: list[tuple[float, str, tuple]] = []
    stride = 2 if grid.size <= 180 else 3
    for ty in range(1, grid.size - 1, stride):
        for tx in range(1, grid.size - 1, stride):
            t_val = int(grid.terrain[ty, tx])
            if t_val in _FOREST_STYLES:
                jx = tx + rng.uniform(-0.45, 0.45)
                jy = ty + rng.uniform(-0.45, 0.45)
                h = float(grid.elevation[ty, tx])
                phase = rng.uniform(0.0, 2.0 * math.pi)
                t_seed = rng.randint(0, 1_000_000)
                renderables.append((jx + jy, "tree", (jx, jy, h, _FOREST_STYLES[t_val], phase, t_seed)))

    for idx, obj in enumerate(grid.objects):
        if not config.show_resources and obj.kind in (
            ObjectKind.GOLD,
            ObjectKind.STONE,
            ObjectKind.FORAGE,
            ObjectKind.RELIC,
            ObjectKind.FISH,
            ObjectKind.SHORE_FISH,
        ):
            continue
        ix = max(0, min(grid.size - 1, int(round(obj.x))))
        iy = max(0, min(grid.size - 1, int(round(obj.y))))
        h = float(grid.elevation[iy, ix])
        renderables.append((obj.x + obj.y + 0.15, "obj", (obj, h, idx)))

    renderables.sort(key=lambda item: item[0])
    prop_scale = max(2.8, half_w * 1.15)

    # Pre-compute screen coordinate grids for vectorized water shimmer & drifting cloud shadows
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    has_water = bool(water_mask.any())
    land_mask = diamond_mask & (~water_mask)
    w_wave_a = (xx * 0.085 + yy * 0.048) if has_water else None
    w_wave_b = (xx * 0.042 - yy * 0.072) if has_water else None
    cloud_coord = (xx * 0.011 + yy * 0.017)

    badge_font = load_font(13, serif=False, bold=True)
    base_float = base_arr.astype(np.float32)

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        theta = (2.0 * math.pi * f_idx) / float(n_frames)
        frame_arr = base_float.copy()

        # Vectorized water shimmer & specular glints
        if has_water and w_wave_a is not None and w_wave_b is not None:
            ripple = np.sin(w_wave_a + theta) * np.cos(w_wave_b - theta)
            glint = np.clip(ripple - 0.62, 0.0, 1.0) * 42.0
            delta = ripple * 9.5 + glint
            frame_arr[water_mask, 0] += delta[water_mask] * 0.72
            frame_arr[water_mask, 1] += delta[water_mask] * 0.96
            frame_arr[water_mask, 2] += delta[water_mask] * 1.10

        # Subtle periodic drifting cloud shadows across land
        cloud_band = np.sin(cloud_coord - theta) * np.sin(cloud_coord * 0.55 + theta)
        cloud_shade = np.clip(cloud_band - 0.25, 0.0, 1.0) * 14.0
        frame_arr[land_mask] -= cloud_shade[land_mask, None]

        frame_img = Image.fromarray(np.clip(frame_arr, 0, 255).astype(np.uint8), mode="RGB")

        # Animated props overlay
        props_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(props_layer)
        _draw_cliffs(pdraw, grid, origin_x, origin_y, half_w, half_h, elev_scale)

        for _depth, tag, payload in renderables:
            if tag == "tree":
                jx, jy, h, style, phase, t_seed = payload
                sx, sy = _project(jx, jy, h, origin_x, origin_y, half_w, half_h, elev_scale)
                sway = math.sin(theta + phase) * 1.15
                tree_kind = _FOREST_STYLE_OBJECT_KIND.get(style, ObjectKind.TREE_OAK)
                if sprite_cache is not None and _composite_game_sprite(
                    props_layer,
                    sprite_cache,
                    tree_kind,
                    sx + sway,
                    sy,
                    _sprite_target_height(tree_kind, prop_scale),
                    scaled_cache=scaled_sprites,
                ):
                    continue
                _draw_tree(pdraw, sx + sway, sy, style, prop_scale, random.Random(t_seed))
            else:
                obj, h, obj_idx = payload
                sx, sy = _project(obj.x, obj.y, h, origin_x, origin_y, half_w, half_h, elev_scale)
                if sprite_cache is not None:
                    p_rgb = (
                        player_color(obj.player_id)
                        if obj.kind
                        in (
                            ObjectKind.TOWN_CENTER,
                            ObjectKind.CASTLE,
                            ObjectKind.WATCH_TOWER,
                            ObjectKind.HOUSE,
                            ObjectKind.MILL,
                            ObjectKind.BARRACKS,
                            ObjectKind.STONE_WALL,
                            ObjectKind.PALISADE_WALL,
                        )
                        else None
                    )
                    if _composite_game_sprite(
                        props_layer,
                        sprite_cache,
                        obj.kind,
                        sx,
                        sy,
                        _sprite_target_height(obj.kind, prop_scale),
                        player_rgb=p_rgb,
                        scaled_cache=scaled_sprites,
                    ):
                        continue
                if obj.kind == ObjectKind.TOWN_CENTER:
                    pcol = player_color(obj.player_id)
                    _draw_town_center(pdraw, sx, sy, prop_scale, pcol)
                    wave = math.sin(theta + (obj.player_id or 0) * 0.9)
                    _draw_animated_tc_flag(pdraw, sx, sy, prop_scale, pcol, wave)
                elif obj.kind == ObjectKind.CASTLE:
                    _draw_castle(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
                elif obj.kind == ObjectKind.WATCH_TOWER:
                    _draw_watch_tower(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
                elif obj.kind == ObjectKind.HOUSE:
                    _draw_house(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
                elif obj.kind == ObjectKind.MILL:
                    _draw_mill(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
                elif obj.kind == ObjectKind.GOLD:
                    _draw_gold(pdraw, sx, sy, prop_scale)
                    sparkle = math.sin(theta + obj_idx * 0.7)
                    if sparkle > 0.78:
                        pdraw.ellipse([sx - 2.0, sy - prop_scale * 0.9 - 2.0, sx + 2.0, sy - prop_scale * 0.9 + 2.0], fill=(255, 250, 210, 210))
                elif obj.kind == ObjectKind.STONE:
                    _draw_stone(pdraw, sx, sy, prop_scale)
                elif obj.kind == ObjectKind.FORAGE:
                    _draw_forage(pdraw, sx, sy, prop_scale)
                elif obj.kind == ObjectKind.RELIC:
                    pulse = 0.5 + 0.5 * math.sin(theta + obj_idx * 1.1)
                    _draw_animated_relic(pdraw, sx, sy, prop_scale, pulse)
                elif obj.kind == ObjectKind.SHEEP:
                    _draw_sheep(pdraw, sx, sy, prop_scale)
                elif obj.kind == ObjectKind.BOAR:
                    _draw_boar(pdraw, sx, sy, prop_scale)
                elif obj.kind == ObjectKind.DEER:
                    _draw_deer(pdraw, sx, sy, prop_scale)
                elif obj.kind == ObjectKind.WOLF:
                    _draw_wolf(pdraw, sx, sy, prop_scale)
                elif obj.kind in (ObjectKind.STONE_WALL, ObjectKind.PALISADE_WALL):
                    _draw_wall(pdraw, sx, sy, prop_scale, palisade=(obj.kind == ObjectKind.PALISADE_WALL))
                elif obj.kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
                    phase_f = 0.5 + 0.5 * math.sin(theta + obj_idx * 0.8)
                    r = max(2.8, prop_scale * (0.75 + 0.35 * phase_f))
                    alpha = int(120 + 90 * (1.0 - phase_f))
                    pdraw.arc([sx - r, sy - r * 0.45, sx + r, sy + r * 0.45], 190, 350, fill=(216, 246, 252, alpha), width=2)
                elif obj.kind in (
                    ObjectKind.TREE_OAK,
                    ObjectKind.TREE_PINE,
                    ObjectKind.TREE_PALM,
                    ObjectKind.TREE_JUNGLE,
                    ObjectKind.TREE_SNOW,
                    ObjectKind.TREE_BAMBOO,
                    ObjectKind.STRAGGLER_TREE,
                ):
                    sway = math.sin(theta + obj_idx * 0.5) * 0.9
                    _draw_tree(pdraw, sx + sway, sy, "oak", prop_scale * 0.9, random.Random(grid.seed + obj_idx))

        # Player badges
        if config.show_player_badges:
            for ps in grid.player_starts:
                ix = max(0, min(grid.size - 1, int(round(ps.x))))
                iy = max(0, min(grid.size - 1, int(round(ps.y))))
                h = float(grid.elevation[iy, ix])
                sx, sy = _project(ps.x, ps.y, h, origin_x, origin_y, half_w, half_h, elev_scale)
                by = sy - max(22.0, prop_scale * 5.2)
                pcol = player_color(ps.player_id)
                pdraw.rounded_rectangle(
                    [sx - 16, by - 10, sx + 16, by + 10],
                    radius=8,
                    fill=(18, 22, 28, 225),
                    outline=(*pcol, 255),
                    width=2,
                )
                pdraw.text((sx - 8, by - 7), f"P{ps.player_id}", fill=(246, 246, 248, 255), font=badge_font)

        frame_img.paste(props_layer, (0, 0), props_layer)
        if config.show_title_card:
            frame_img.paste(title_overlay, (0, 0), title_overlay)
        frames.append(frame_img)

    return frames, used_game_assets, warnings


def _save_mp4(frames: list[Image.Image], output_path: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "MP4 export requires `ffmpeg` on PATH. Install it (e.g. `brew install ffmpeg`) or use --format webp|gif|apng."
        )
    raw_w, raw_h = frames[0].size
    w, h = raw_w & ~1, raw_h & ~1
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames:
        rgb = frame.convert("RGB")
        if (raw_w, raw_h) != (w, h):
            rgb = rgb.crop((0, 0, w, h))
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {err.decode('utf-8', errors='replace')[-400:]}")


def export_animated_diorama(
    grid: MapGrid,
    output_path: Path,
    *,
    fmt: AnimationFormat | None = None,
    config: AnimationConfig | None = None,
) -> AnimationResult:
    """Render and save a seamless looping animated diorama as WebP, GIF, APNG, or MP4."""
    cfg = config or AnimationConfig()
    resolved_fmt: AnimationFormat
    if fmt is not None:
        resolved_fmt = fmt
    else:
        ext = output_path.suffix.lower().lstrip(".")
        if ext == "webp":
            resolved_fmt = "webp"
        elif ext == "mp4":
            resolved_fmt = "mp4"
        elif ext in ("apng", "png"):
            resolved_fmt = "apng"
        else:
            resolved_fmt = "gif"

    frames, used_assets, warnings = render_animated_frames(grid, cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / max(1, cfg.fps))))

    if resolved_fmt == "webp":
        frames[0].save(
            output_path,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            quality=88,
            method=4,
        )
    elif resolved_fmt == "gif":
        # Quantize frames with a shared adaptive palette for clean, compact GIFs
        palette_img = frames[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        q_frames = [f.quantize(palette=palette_img, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
        q_frames[0].save(
            output_path,
            format="GIF",
            save_all=True,
            append_images=q_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
            disposal=2,
        )
    elif resolved_fmt == "apng":
        frames[0].save(
            output_path,
            format="PNG",
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    else:
        _save_mp4(frames, output_path, cfg.fps)

    w, h = frames[0].size
    return AnimationResult(
        output_path=output_path.resolve(),
        format=resolved_fmt,
        width=w,
        height=h,
        frames=len(frames),
        fps=cfg.fps,
        used_game_assets=used_assets,
        warnings=warnings,
    )
