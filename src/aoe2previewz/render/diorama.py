"""Stylized 3D isometric tabletop diorama renderer for AoE2:DE map previews."""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from aoe2previewz.assets import SpriteCache
from aoe2previewz.models import MapGrid, MapObject, ObjectKind, RenderConfig, TerrainKind
from aoe2previewz.render.palettes import (
    DIORAMA_TERRAIN_RGB,
    build_palette_lut,
    load_font,
    player_color,
    resize_float_bilinear,
)


def _compute_iso_transform(
    size: int,
    width: int,
    height: int,
) -> tuple[float, float, float, float, float]:
    """Compute (origin_x, origin_y, half_w, half_h, elev_scale) for the isometric diamond."""
    # Leave generous room for the 3D cutaway plinth, top hills, and title plaque
    usable_w = width * 0.86
    usable_h = height * 0.72
    half_w = min(usable_w / (2.0 * size), (usable_h / (2.0 * size)) * 1.92)
    half_h = half_w * 0.52
    elev_scale = half_h * 2.15

    origin_x = width * 0.5
    diamond_h = 2.0 * size * half_h
    origin_y = (height - diamond_h) * 0.44 + elev_scale * 1.6
    return origin_x, origin_y, half_w, half_h, elev_scale


def _project(
    tx: float,
    ty: float,
    h: float,
    origin_x: float,
    origin_y: float,
    half_w: float,
    half_h: float,
    elev_scale: float,
) -> tuple[float, float]:
    sx = origin_x + (tx - ty) * half_w
    sy = origin_y + (tx + ty) * half_h - h * elev_scale
    return sx, sy


def _effective_supersample(width: int, height: int, requested: float) -> float:
    """Resolve internal SSAA multiplier (0.0 = auto: 1.5x SSAA + Lanczos, e.g. 6K->4K at 4K)."""
    if requested > 0.0:
        return max(1.0, min(2.5, float(requested)))
    return 1.5


def _make_studio_backdrop(width: int, height: int) -> np.ndarray:
    """Create a warm charcoal-slate radial studio gradient backdrop."""
    gw = max(1, min(width, 480))
    gh = max(1, min(height, 312))
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = (xx / gw - 0.5) * 1.85
    ny = (yy / gh - 0.46) * 1.85
    dist = np.clip(np.sqrt(nx * nx + ny * ny), 0.0, 1.45)
    t = np.clip(dist / 1.35, 0.0, 1.0) ** 1.45

    center_rgb = np.array([44.0, 48.0, 56.0], dtype=np.float32)
    edge_rgb = np.array([18.0, 21.0, 27.0], dtype=np.float32)
    bg = center_rgb * (1.0 - t[..., None]) + edge_rgb * t[..., None]
    small = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
    if (gw, gh) == (width, height):
        return np.asarray(small, dtype=np.uint8)
    return np.asarray(small.resize((width, height), resample=Image.Resampling.BILINEAR), dtype=np.uint8)


def _upsample_terrain_and_elevation(
    grid: MapGrid,
    target_res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample terrain colors (with hillshading, grain, smooth coastlines & foam) and elevation."""
    size = grid.size
    tile_px = target_res / float(max(1, size))
    ref_ratio = tile_px / 3.7
    lut = build_palette_lut(DIORAMA_TERRAIN_RGB)

    # Upsample terrain IDs with nearest-neighbor and elevation with smooth bilinear
    t_img = Image.fromarray(grid.terrain, mode="L").resize(
        (target_res, target_res), resample=Image.Resampling.NEAREST
    )
    t_hi = np.asarray(t_img, dtype=np.uint8)

    e_hi = resize_float_bilinear(grid.elevation, target_res)

    rgb = lut[t_hi].copy()

    # Smooth organic anti-aliased shoreline mask from raw water tiles
    water_ids = [
        int(TerrainKind.WATER),
        int(TerrainKind.MED_WATER),
        int(TerrainKind.DEEP_WATER),
        int(TerrainKind.SHALLOW),
        int(TerrainKind.MANGROVE_SHALLOW),
    ]
    raw_water = np.isin(grid.terrain, water_ids).astype(np.float32)
    has_water = bool(raw_water.any())
    if has_water:
        water_lin = resize_float_bilinear(raw_water, target_res)
        water_smooth = (
            np.asarray(
                Image.fromarray(np.clip(water_lin * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
                    ImageFilter.GaussianBlur(radius=max(0.8, 0.30 * tile_px))
                ),
                dtype=np.float32,
            )
            / 255.0
        )
        water_mask = water_smooth >= 0.5
        shore_alpha = np.clip((water_smooth - 0.40) / 0.20, 0.0, 1.0)
    else:
        water_mask = np.zeros((target_res, target_res), dtype=bool)
        shore_alpha = np.zeros((target_res, target_res), dtype=np.float32)

    # Smooth anti-aliased land-only blending (normalized convolution prevents water bleed onto land)
    land_mask = ~water_mask
    land_f = land_mask.astype(np.float32)
    land_blur_r = max(1.2, 0.48 * tile_px)
    land_sum = np.asarray(
        Image.fromarray(
            np.clip(rgb * land_f[..., None], 0, 255).astype(np.uint8),
            mode="RGB",
        ).filter(ImageFilter.GaussianBlur(radius=land_blur_r)),
        dtype=np.float32,
    )
    land_w = (
        np.asarray(
            Image.fromarray((land_f * 255.0).astype(np.uint8), mode="L").filter(
                ImageFilter.GaussianBlur(radius=land_blur_r)
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    land_soft = land_sum / np.maximum(land_w[..., None], 1e-4)

    road_cobble = t_hi == int(TerrainKind.ROAD)
    road_gravel = t_hi == int(TerrainKind.ROAD_GRAVEL)
    road_mask = road_cobble | road_gravel

    land_blend_rgb = np.where(
        road_mask[..., None],
        rgb * 0.78 + land_soft * 0.22,
        rgb * 0.42 + land_soft * 0.58,
    )
    rgb = np.where(land_mask[..., None], land_blend_rgb, rgb)

    # Subtle deterministic tactile surface grain
    rng = np.random.default_rng(grid.seed + 7919)
    grain = (rng.random((target_res, target_res), dtype=np.float32) - 0.5) * 10.5
    rgb += grain[..., None]

    # Stylized cobblestone & packed-dirt verge texture on road tiles
    if road_mask.any():
        yy_r, xx_r = np.mgrid[0:target_res, 0:target_res]
        # Staggered miniature cobblestone courses for ROAD
        cell_h = max(3, int(round(1.08 * tile_px)))
        cell_w = max(4, int(round(1.35 * tile_px)))
        row_idx = yy_r // cell_h
        stagger_x = xx_r + (row_idx % 2) * (cell_w // 2)
        mortar = ((yy_r % cell_h) == 0) | ((stagger_x % cell_w) == 0)
        stone_hash = (((stagger_x // cell_w) * 37 + row_idx * 17 + grid.seed) % 7).astype(np.float32)
        stone_var = (stone_hash - 3.0) * 3.8
        cobble_delta = np.where(mortar, -18.0, stone_var + 4.5).astype(np.float32)
        rgb = np.where(road_cobble[..., None], rgb + cobble_delta[..., None], rgb)

        # Finer packed-gravel speckle for ROAD_GRAVEL
        gravel_hash = (((xx_r * 19 + yy_r * 31 + grid.seed) % 9).astype(np.float32) - 4.0) * 3.2
        rgb = np.where(road_gravel[..., None], rgb + gravel_hash[..., None], rgb)

        # Soft packed-dirt shoulder & recessed edge along road borders
        road_blur_r = max(1.2, 0.48 * tile_px)
        road_blur = np.asarray(
            Image.fromarray((road_mask.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.GaussianBlur(radius=road_blur_r)
            ),
            dtype=np.float32,
        ) / 255.0
        # Slight darkened curb on the outer rim of the road
        inner_edge = road_mask & (road_blur < 0.80)
        curb_strength = np.clip((0.80 - road_blur) / 0.45, 0.0, 1.0)
        dirt_curb = np.array([112.0, 92.0, 68.0], dtype=np.float32)
        rgb = np.where(
            inner_edge[..., None],
            rgb * (1.0 - 0.38 * curb_strength[..., None]) + dirt_curb * (0.38 * curb_strength[..., None]),
            rgb,
        )
        # Warm dusty verge just outside the road onto adjacent land
        outer_verge = (~road_mask) & (~water_mask) & (road_blur > 0.14)
        verge_strength = np.clip((road_blur - 0.14) / 0.42, 0.0, 1.0) * 0.42
        dirt_verge = np.array([154.0, 132.0, 96.0], dtype=np.float32)
        rgb = np.where(
            outer_verge[..., None],
            rgb * (1.0 - verge_strength[..., None]) + dirt_verge * verge_strength[..., None],
            rgb,
        )

    # Coastal-to-deep water depth gradient, caustic highlights, and surf foam
    if has_water:
        land_u8 = Image.fromarray((land_mask.astype(np.uint8) * 255), mode="L")
        coast_near = (
            np.asarray(land_u8.filter(ImageFilter.GaussianBlur(radius=max(1.8, 0.65 * tile_px))), dtype=np.float32)
            / 255.0
        )
        half_res = max(64, target_res // 2)
        land_half = land_u8.resize((half_res, half_res), resample=Image.Resampling.BILINEAR)
        coast_mid = (
            np.asarray(
                land_half.filter(ImageFilter.GaussianBlur(radius=max(2.8, 1.15 * tile_px))).resize(
                    (target_res, target_res), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )
        coast_far = (
            np.asarray(
                land_half.filter(ImageFilter.GaussianBlur(radius=max(7.0, 2.9 * tile_px))).resize(
                    (target_res, target_res), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )

        # Subtle wet-sand / darkened bank on land right next to water
        wet_shore = land_mask & (coast_near < 0.88) & (~road_mask)
        wet_t = np.clip((0.88 - coast_near) / 0.42, 0.0, 1.0)
        rgb = np.where(wet_shore[..., None], rgb * (1.0 - 0.14 * wet_t[..., None]), rgb)

        # Depth factor: 1.0 = shallow turquoise coast, 0.0 = deep ocean trench
        is_shallow = np.isin(t_hi, [int(TerrainKind.SHALLOW), int(TerrainKind.MANGROVE_SHALLOW)])
        is_med = t_hi == int(TerrainKind.MED_WATER)
        is_deep = t_hi == int(TerrainKind.DEEP_WATER)
        terrain_shallowness = np.where(
            is_shallow,
            0.90,
            np.where(is_med, 0.25, np.where(is_deep, 0.04, 0.52)),
        ).astype(np.float32)
        coastal_lift = np.clip(coast_mid * 0.65 + coast_far * 0.55, 0.0, 1.0)
        shallowness = np.clip(terrain_shallowness * 0.45 + coastal_lift * 0.72, 0.0, 1.0)

        deep_rgb = np.array([15.0, 74, 124.0], dtype=np.float32)
        mid_rgb = np.array([34.0, 128.0, 174.0], dtype=np.float32)
        shallow_rgb = np.array([80.0, 188.0, 196.0], dtype=np.float32)

        lo_t = np.clip(shallowness / 0.55, 0.0, 1.0)[..., None]
        hi_t = np.clip((shallowness - 0.55) / 0.45, 0.0, 1.0)[..., None]
        water_col = np.where(
            shallowness[..., None] < 0.55,
            deep_rgb * (1.0 - lo_t) + mid_rgb * lo_t,
            mid_rgb * (1.0 - hi_t) + shallow_rgb * hi_t,
        )
        # Preserve mangrove/shallow green tint where appropriate
        is_mangrove = t_hi == int(TerrainKind.MANGROVE_SHALLOW)
        water_col = np.where(is_mangrove[..., None], water_col * 0.65 + rgb * 0.35, water_col)

        # Dual-wave caustic web concentrated in sunlit coastal shallows (resolution-invariant)
        freq_scale = 3.7 / max(1.0, tile_px)
        yy, xx = np.mgrid[0:target_res, 0:target_res].astype(np.float32)
        xs = xx * freq_scale
        ys = yy * freq_scale
        w1 = np.sin(xs * 0.22 + ys * 0.14 + np.cos(ys * 0.11) * 1.35)
        w2 = np.cos(xs * 0.16 - ys * 0.23 + np.sin(xs * 0.09) * 1.25)
        caustic_net = np.maximum(0.0, 1.0 - np.abs(w1 + w2) * 0.85) ** 3.2
        caustic_mask_weight = 0.22 + 0.78 * coastal_lift
        caustic_rgb = np.array([148.0, 228.0, 236.0], dtype=np.float32)
        caustic_alpha = np.clip(caustic_net * caustic_mask_weight * 0.26, 0.0, 0.35)[..., None]
        water_col = water_col * (1.0 - caustic_alpha) + caustic_rgb * caustic_alpha

        # Primary surf foam + faint outer ripple ring along coastlines
        foam = (coast_near > 0.18) & (coast_near < 0.72)
        foam_strength = np.clip((coast_near - 0.18) / 0.44, 0.0, 1.0)
        outer_ripple = (coast_mid > 0.32) & (coast_mid < 0.50)
        foam_color = np.array([224.0, 244.0, 248.0], dtype=np.float32)
        water_col = np.where(
            foam[..., None],
            water_col * (1.0 - 0.44 * foam_strength[..., None]) + foam_color * (0.44 * foam_strength[..., None]),
            water_col,
        )
        water_col = np.where(
            outer_ripple[..., None],
            water_col * 0.90 + foam_color * 0.10,
            water_col,
        )
        # Subtle open-water directional shimmer
        ripples = np.sin((xs + ys * 0.65) * 0.26) * np.sin((xs * 0.4 - ys) * 0.19)
        water_col = water_col + ripples[..., None] * 3.8

        # Smooth anti-aliased blend across the coastline boundary
        rgb = rgb * (1.0 - shore_alpha[..., None]) + water_col * shore_alpha[..., None]

    # Directional NW sun hillshading from elevation gradients (resolution-invariant)
    gy, gx = np.gradient(e_hi)
    gx *= ref_ratio
    gy *= ref_ratio
    shade = (gx * 0.95 + gy * 0.55) * 1.9
    shade = np.clip(shade, -0.30, 0.26)

    # Slight warm highlight on sunlit slopes, cool violet-blue shadow on dark slopes
    lit_mult = 1.0 + shade
    warm_tint = np.where(shade > 0, shade * 16.0, 0.0)
    cool_tint = np.where(shade < 0, -shade * 18.0, 0.0)

    rgb[..., 0] = rgb[..., 0] * lit_mult + warm_tint - cool_tint * 0.35
    rgb[..., 1] = rgb[..., 1] * lit_mult + warm_tint * 0.55 - cool_tint * 0.1
    rgb[..., 2] = rgb[..., 2] * lit_mult - warm_tint * 0.25 + cool_tint * 0.65

    # Slight elevation brightness boost so plateaus pop
    rgb += (e_hi[..., None] * 2.6)

    # Gentle ambient darkening on forest floors
    forest_mask = np.isin(
        t_hi,
        [
            int(TerrainKind.FOREST),
            int(TerrainKind.PINE_FOREST),
            int(TerrainKind.JUNGLE),
            int(TerrainKind.BAMBOO),
        ],
    )
    rgb = np.where(forest_mask[..., None], rgb * 0.86, rgb)

    return np.clip(rgb, 0, 255).astype(np.uint8), e_hi, t_hi


def _draw_plinth_and_shadow(
    canvas: Image.Image,
    grid: MapGrid,
    origin_x: float,
    origin_y: float,
    half_w: float,
    half_h: float,
    elev_scale: float,
) -> None:
    """Draw the floating diorama's grounded drop shadow and 3D cutaway plinth."""
    size = grid.size
    ui_scale = max(0.55, min(canvas.width / 1600.0, canvas.height / 1040.0))
    plinth_depth = max(24.0 * ui_scale, half_h * size * 0.11)

    # 1. Soft drop shadow underneath the slab (rendered on 1/4-res mask for speed)
    sw = max(64, canvas.width // 4)
    sh = max(64, canvas.height // 4)
    sx_f = sw / float(canvas.width)
    sy_f = sh / float(canvas.height)
    shadow_mask = Image.new("L", (sw, sh), 0)
    sdraw = ImageDraw.Draw(shadow_mask)
    offset_y = plinth_depth + 16.0 * ui_scale
    p_top = _project(0, 0, 0, origin_x, origin_y + offset_y, half_w * 1.01, half_h * 1.01, 0)
    p_right = _project(size, 0, 0, origin_x, origin_y + offset_y, half_w * 1.01, half_h * 1.01, 0)
    p_bot = _project(size, size, 0, origin_x, origin_y + offset_y, half_w * 1.01, half_h * 1.01, 0)
    p_left = _project(0, size, 0, origin_x, origin_y + offset_y, half_w * 1.01, half_h * 1.01, 0)
    sdraw.polygon(
        [(x * sx_f, y * sy_f) for (x, y) in (p_top, p_right, p_bot, p_left)],
        fill=255,
    )
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=max(2.0, 5.5 * ui_scale)))
    shadow_mask = shadow_mask.resize(canvas.size, resample=Image.Resampling.BILINEAR)
    shadow_alpha = shadow_mask.point(lambda p: int(p * (165.0 / 255.0)))
    shadow_layer = Image.new("RGBA", canvas.size, (6, 8, 12, 0))
    shadow_layer.putalpha(shadow_alpha)
    canvas.paste(shadow_layer, (0, 0), shadow_layer)

    # 2. Cutaway strata along the two front faces:
    #    Left-front face: ty = size - 1, tx = 0..size-1
    #    Right-front face: tx = size - 1, ty = 0..size-1
    draw = ImageDraw.Draw(canvas)
    meniscus = 3.5 * ui_scale
    water_ids = {
        int(TerrainKind.WATER),
        int(TerrainKind.MED_WATER),
        int(TerrainKind.DEEP_WATER),
        int(TerrainKind.SHALLOW),
        int(TerrainKind.MANGROVE_SHALLOW),
    }

    # Left-front face (sunlit warm earth / teal water cross-section)
    for tx in range(size):
        t_val = int(grid.terrain[size - 1, tx])
        h0 = float(grid.elevation[size - 1, tx])
        h1 = float(grid.elevation[size - 1, min(size - 1, tx + 1)])
        x0, y0 = _project(tx, size, h0, origin_x, origin_y, half_w, half_h, elev_scale)
        x1, y1 = _project(tx + 1, size, h1, origin_x, origin_y, half_w, half_h, elev_scale)
        b0 = (x0, origin_y + (tx + size) * half_h + plinth_depth)
        b1 = (x1, origin_y + (tx + 1 + size) * half_h + plinth_depth)

        if t_val in water_ids:
            # Water cross-section
            draw.polygon([(x0, y0), (x1, y1), b1, b0], fill=(32, 96, 134))
            # Thin bright meniscus
            m0 = (x0, y0 + meniscus)
            m1 = (x1, y1 + meniscus)
            draw.polygon([(x0, y0), (x1, y1), m1, m0], fill=(78, 164, 194))
        else:
            # Layered earth + stone plinth
            mid0 = (x0, y0 + plinth_depth * 0.34 + h0 * elev_scale * 0.4)
            mid1 = (x1, y1 + plinth_depth * 0.34 + h1 * elev_scale * 0.4)
            draw.polygon([(x0, y0), (x1, y1), mid1, mid0], fill=(124, 96, 68))
            draw.polygon([mid0, mid1, b1, b0], fill=(88, 78, 70))

    # Right-front face (shadowed cool earth / deep water cross-section)
    for ty in range(size):
        t_val = int(grid.terrain[ty, size - 1])
        h0 = float(grid.elevation[ty, size - 1])
        h1 = float(grid.elevation[min(size - 1, ty + 1), size - 1])
        x0, y0 = _project(size, ty, h0, origin_x, origin_y, half_w, half_h, elev_scale)
        x1, y1 = _project(size, ty + 1, h1, origin_x, origin_y, half_w, half_h, elev_scale)
        b0 = (x0, origin_y + (size + ty) * half_h + plinth_depth)
        b1 = (x1, origin_y + (size + ty + 1) * half_h + plinth_depth)

        if t_val in water_ids:
            draw.polygon([(x0, y0), (x1, y1), b1, b0], fill=(20, 68, 102))
            m0 = (x0, y0 + meniscus)
            m1 = (x1, y1 + meniscus)
            draw.polygon([(x0, y0), (x1, y1), m1, m0], fill=(56, 132, 164))
        else:
            mid0 = (x0, y0 + plinth_depth * 0.34 + h0 * elev_scale * 0.4)
            mid1 = (x1, y1 + plinth_depth * 0.34 + h1 * elev_scale * 0.4)
            draw.polygon([(x0, y0), (x1, y1), mid1, mid0], fill=(90, 68, 48))
            draw.polygon([mid0, mid1, b1, b0], fill=(60, 54, 52))

    # Subtle bottom bevel highlight along the very front edge
    front_bot = (origin_x, origin_y + (2 * size) * half_h + plinth_depth)
    left_bot = (origin_x - size * half_w, origin_y + size * half_h + plinth_depth)
    right_bot = (origin_x + size * half_w, origin_y + size * half_h + plinth_depth)
    draw.line([left_bot, front_bot, right_bot], fill=(42, 38, 36), width=max(1, int(round(2 * ui_scale))))


def _splat_heightfield(
    canvas_arr: np.ndarray,
    rgb_hi: np.ndarray,
    elev_hi: np.ndarray,
    size: int,
    origin_x: float,
    origin_y: float,
    half_w: float,
    half_h: float,
    elev_scale: float,
) -> None:
    """Vectorized back-to-front isometric heightfield splatting onto canvas_arr."""
    res = rgb_hi.shape[0]
    h_img, w_img = canvas_arr.shape[:2]
    scale = size / float(res)

    step_x = scale * half_w
    step_y = scale * half_h
    splat_w = max(2, int(math.ceil(step_x * 1.20)) + 1)
    splat_h = max(3, int(math.ceil(step_y * 2.10)) + 2)

    tx_vals = np.arange(res, dtype=np.float32) * scale
    # Back-to-front: ty increases from 0 to res-1
    for iy in range(res):
        ty = iy * scale
        e_row = elev_hi[iy]
        c_row = rgb_hi[iy]

        sx = np.rint(origin_x + (tx_vals - ty) * half_w).astype(np.int32)
        sy = np.rint(origin_y + (tx_vals + ty) * half_h - e_row * elev_scale).astype(np.int32)

        valid = (sx >= 0) & (sx <= w_img - splat_w) & (sy >= 0) & (sy <= h_img - splat_h)
        if not valid.any():
            continue
        sx_v = sx[valid]
        sy_v = sy[valid]
        c_v = c_row[valid]

        # Dynamic micro-splat fills steep hill faces cleanly with zero pinholes at any resolution
        for dy in range(splat_h):
            for dx in range(splat_w):
                canvas_arr[sy_v + dy, sx_v + dx] = c_v


def _draw_cast_shadow(
    sdraw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    base_rx: float,
    base_ry: float,
    cast_len: float,
    intensity: int = 235,
) -> None:
    """Draw a directional NW-to-SE cast shadow polygon + tip ellipse onto the shadow mask."""
    tip_x = sx + cast_len
    tip_y = sy + cast_len * 0.52
    # Ground contact footprint
    sdraw.ellipse([sx - base_rx, sy - base_ry, sx + base_rx, sy + base_ry], fill=intensity)
    # Tapered SE cast body
    perp_x = -0.46 * base_ry
    perp_y = 0.88 * base_ry
    tip_rx = base_rx * 0.62
    tip_ry = base_ry * 0.62
    sdraw.polygon(
        [
            (sx - perp_x * 1.15, sy - perp_y * 1.15),
            (sx + perp_x * 1.15, sy + perp_y * 1.15),
            (tip_x + perp_x * 0.72, tip_y + perp_y * 0.72),
            (tip_x - perp_x * 0.72, tip_y - perp_y * 0.72),
        ],
        fill=intensity,
    )
    sdraw.ellipse([tip_x - tip_rx, tip_y - tip_ry, tip_x + tip_rx, tip_y + tip_ry], fill=intensity)


def _draw_tree(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    style: str,
    scale: float,
    rng: random.Random,
    *,
    shadow_draw: ImageDraw.ImageDraw | None = None,
) -> None:
    r = max(2.2, scale * rng.uniform(0.85, 1.22))
    if shadow_draw is not None:
        _draw_cast_shadow(shadow_draw, sx, sy, r * 0.85, r * 0.42, cast_len=r * 1.55, intensity=225)
    else:
        draw.ellipse([sx - r * 0.9, sy - r * 0.25, sx + r * 1.15, sy + r * 0.55], fill=(22, 34, 20, 105))

    if style == "pine" or style == "snow":
        # Trunk
        draw.line([(sx, sy), (sx, sy - r * 0.7)], fill=(78, 54, 36), width=max(1, int(r * 0.35)))
        base_col = (196, 218, 224) if style == "snow" else (34, 86, 48)
        top_col = (242, 248, 252) if style == "snow" else (62, 128, 68)
        # Two stacked pine cones
        draw.polygon(
            [(sx, sy - r * 2.5), (sx - r * 0.95, sy - r * 0.55), (sx + r * 0.95, sy - r * 0.55)],
            fill=base_col,
        )
        draw.polygon(
            [(sx, sy - r * 2.5), (sx - r * 0.65, sy - r * 1.25), (sx + r * 0.55, sy - r * 1.25)],
            fill=top_col,
        )
    elif style == "palm":
        lean = rng.uniform(-r * 0.45, r * 0.45)
        top_x, top_y = sx + lean, sy - r * 2.1
        draw.line([(sx, sy), (top_x, top_y)], fill=(124, 92, 54), width=max(1, int(r * 0.3)))
        for ang in (-2.5, -1.7, -0.8, 0.2, 1.0):
            fx = top_x + math.cos(ang) * r * 1.2
            fy = top_y + math.sin(ang) * r * 0.75 + r * 0.25
            draw.line([(top_x, top_y), (fx, fy)], fill=(78, 144, 58), width=max(1, int(r * 0.32)))
    elif style == "bamboo":
        for dx in (-r * 0.4, 0.0, r * 0.4):
            draw.line([(sx + dx, sy), (sx + dx, sy - r * 2.1)], fill=(96, 158, 62), width=max(1, int(r * 0.28)))
        draw.ellipse([sx - r * 0.75, sy - r * 2.4, sx + r * 0.75, sy - r * 1.2], fill=(122, 184, 74))
    else:
        # Rounded sunlit oak/jungle canopy puff
        draw.line([(sx, sy), (sx, sy - r * 0.75)], fill=(86, 60, 38), width=max(1, int(r * 0.35)))
        dark = (34, 82, 36) if style == "jungle" else (44, 96, 40)
        mid = (54, 126, 52) if style == "jungle" else (72, 134, 54)
        hi = (98, 168, 72) if style == "jungle" else (114, 174, 76)
        draw.ellipse([sx - r, sy - r * 2.15, sx + r, sy - r * 0.35], fill=dark)
        draw.ellipse([sx - r * 0.9, sy - r * 2.25, sx + r * 0.8, sy - r * 0.65], fill=mid)
        draw.ellipse([sx - r * 0.72, sy - r * 2.15, sx + r * 0.25, sy - r * 1.25], fill=hi)


def _draw_gold(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    r = max(2.8, s * 1.15)
    draw.ellipse([sx - r, sy - r * 0.3, sx + r * 1.1, sy + r * 0.5], fill=(24, 20, 12, 110))
    draw.polygon(
        [(sx - r, sy), (sx - r * 0.35, sy - r * 1.15), (sx + r * 0.45, sy - r * 0.9), (sx + r, sy + r * 0.1), (sx, sy + r * 0.35)],
        fill=(228, 172, 32),
    )
    draw.polygon(
        [(sx - r * 0.55, sy - r * 0.2), (sx - r * 0.25, sy - r * 1.1), (sx + r * 0.25, sy - r * 0.55)],
        fill=(255, 226, 98),
    )


def _draw_stone(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    r = max(2.6, s * 1.1)
    draw.ellipse([sx - r, sy - r * 0.3, sx + r * 1.05, sy + r * 0.45], fill=(22, 24, 28, 105))
    draw.polygon(
        [(sx - r, sy), (sx - r * 0.4, sy - r * 0.95), (sx + r * 0.55, sy - r * 0.8), (sx + r, sy + r * 0.1), (sx, sy + r * 0.3)],
        fill=(166, 174, 182),
    )
    draw.polygon(
        [(sx - r * 0.5, sy - r * 0.15), (sx - r * 0.3, sy - r * 0.92), (sx + r * 0.25, sy - r * 0.45)],
        fill=(218, 224, 232),
    )


def _draw_forage(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    r = max(2.2, s * 0.85)
    draw.ellipse([sx - r, sy - r * 1.1, sx + r, sy + r * 0.35], fill=(42, 108, 48))
    for dx, dy in [(-r * 0.4, -r * 0.55), (r * 0.3, -r * 0.65), (0.0, -r * 0.2)]:
        draw.ellipse([sx + dx - 1.5, sy + dy - 1.5, sx + dx + 1.5, sy + dy + 1.5], fill=(224, 48, 68))


def _draw_relic(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    r = max(3.5, s * 1.25)
    # Soft golden aura
    draw.ellipse([sx - r * 1.4, sy - r * 1.7, sx + r * 1.4, sy + r * 0.6], fill=(255, 224, 96, 85))
    draw.rectangle([sx - r * 0.35, sy - r * 1.35, sx + r * 0.35, sy], fill=(246, 202, 54), outline=(142, 98, 18))
    draw.ellipse([sx - r * 0.45, sy - r * 1.6, sx + r * 0.45, sy - r * 0.9], fill=(255, 246, 178))


def _draw_wall(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float, palisade: bool) -> None:
    w = max(2.2, s * 0.72)
    h = max(3.5, s * 1.25)
    if palisade:
        draw.rectangle([sx - w, sy - h, sx + w, sy + 1], fill=(138, 98, 56), outline=(82, 56, 30))
    else:
        draw.rectangle([sx - w, sy - h, sx + w, sy + 1], fill=(182, 180, 174), outline=(112, 110, 106))
        draw.rectangle([sx - w, sy - h, sx + w, sy - h + 2], fill=(222, 220, 214))


def _draw_town_center(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
) -> None:
    r = max(8.5, s * 2.55)
    # Soft shadow
    draw.ellipse([sx - r * 1.25, sy - r * 0.4, sx + r * 1.35, sy + r * 0.75], fill=(14, 18, 22, 130))
    # Stone courtyard base
    draw.polygon(
        [(sx, sy - r * 0.65), (sx + r * 1.15, sy), (sx, sy + r * 0.65), (sx - r * 1.15, sy)],
        fill=(192, 184, 166),
        outline=(118, 112, 98),
    )
    # Miniature timber/stone walls
    wall_h = r * 0.85
    draw.polygon(
        [(sx - r * 0.78, sy - r * 0.1), (sx, sy + r * 0.35), (sx, sy + r * 0.35 - wall_h), (sx - r * 0.78, sy - r * 0.1 - wall_h)],
        fill=(226, 214, 192),
    )
    draw.polygon(
        [(sx + r * 0.78, sy - r * 0.1), (sx, sy + r * 0.35), (sx, sy + r * 0.35 - wall_h), (sx + r * 0.78, sy - r * 0.1 - wall_h)],
        fill=(186, 174, 152),
    )
    # Bright player-colored pitched roof
    roof_dark = tuple(max(0, int(c * 0.76)) for c in p_color)
    roof_top = (sx, sy - wall_h - r * 0.85)
    draw.polygon(
        [roof_top, (sx - r * 0.92, sy - wall_h - r * 0.05), (sx, sy - wall_h + r * 0.42)],
        fill=p_color,
    )
    draw.polygon(
        [roof_top, (sx + r * 0.92, sy - wall_h - r * 0.05), (sx, sy - wall_h + r * 0.42)],
        fill=roof_dark,
    )
    # Tiny flagpole
    draw.line([(sx, roof_top[1]), (sx, roof_top[1] - r * 0.65)], fill=(242, 236, 220), width=2)
    draw.polygon(
        [(sx, roof_top[1] - r * 0.65), (sx + r * 0.5, roof_top[1] - r * 0.45), (sx, roof_top[1] - r * 0.28)],
        fill=p_color,
    )


def _draw_castle(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
) -> None:
    """Miniature isometric stone castle with corner turrets, gate, and player banners."""
    r = max(9.5, s * 2.85)
    dark_p = tuple(max(0, int(c * 0.72)) for c in p_color)
    # Ground shadow
    draw.ellipse([sx - r * 1.35, sy - r * 0.42, sx + r * 1.45, sy + r * 0.8], fill=(12, 16, 20, 140))
    # Stone courtyard plinth
    draw.polygon(
        [(sx, sy - r * 0.72), (sx + r * 1.25, sy), (sx, sy + r * 0.72), (sx - r * 1.25, sy)],
        fill=(172, 166, 154),
        outline=(98, 94, 86),
    )
    # Main keep walls (sunlit left-front, shadowed right-front)
    keep_h = r * 1.05
    draw.polygon(
        [
            (sx - r * 0.92, sy - r * 0.08),
            (sx, sy + r * 0.44),
            (sx, sy + r * 0.44 - keep_h),
            (sx - r * 0.92, sy - r * 0.08 - keep_h),
        ],
        fill=(214, 208, 196),
        outline=(122, 118, 110),
    )
    draw.polygon(
        [
            (sx + r * 0.92, sy - r * 0.08),
            (sx, sy + r * 0.44),
            (sx, sy + r * 0.44 - keep_h),
            (sx + r * 0.92, sy - r * 0.08 - keep_h),
        ],
        fill=(158, 152, 142),
        outline=(104, 100, 92),
    )
    # Battlement terrace top
    draw.polygon(
        [
            (sx, sy - r * 0.56 - keep_h),
            (sx + r * 0.92, sy - r * 0.08 - keep_h),
            (sx, sy + r * 0.44 - keep_h),
            (sx - r * 0.92, sy - r * 0.08 - keep_h),
        ],
        fill=(188, 182, 170),
        outline=(118, 114, 106),
    )
    # Dark arched portcullis on sunlit face
    gx, gy = sx - r * 0.44, sy + r * 0.16
    draw.rectangle([gx - r * 0.16, gy - r * 0.36, gx + r * 0.16, gy + r * 0.04], fill=(42, 36, 32))
    draw.ellipse([gx - r * 0.16, gy - r * 0.48, gx + r * 0.16, gy - r * 0.22], fill=(42, 36, 32))

    # Corner turrets (back, left, right, front)
    turret_w = r * 0.24
    turret_h = keep_h + r * 0.38
    for tx_off, ty_off in [
        (0.0, -r * 0.48),
        (-r * 0.78, -r * 0.08),
        (r * 0.78, -r * 0.08),
        (0.0, r * 0.36),
    ]:
        tx, ty = sx + tx_off, sy + ty_off
        draw.rectangle(
            [tx - turret_w, ty - turret_h, tx, ty - keep_h * 0.15],
            fill=(220, 214, 202),
        )
        draw.rectangle(
            [tx, ty - turret_h, tx + turret_w, ty - keep_h * 0.15],
            fill=(154, 148, 138),
        )
        # Turret cap
        draw.rectangle(
            [tx - turret_w * 1.15, ty - turret_h - r * 0.12, tx + turret_w * 1.15, ty - turret_h + r * 0.06],
            fill=(196, 190, 178),
            outline=(108, 104, 96),
        )

    # Central citadel roof & player banner
    cit_top = (sx, sy - keep_h - r * 0.92)
    draw.polygon(
        [cit_top, (sx - r * 0.42, sy - keep_h - r * 0.28), (sx, sy - keep_h - r * 0.05)],
        fill=p_color,
    )
    draw.polygon(
        [cit_top, (sx + r * 0.42, sy - keep_h - r * 0.28), (sx, sy - keep_h - r * 0.05)],
        fill=dark_p,
    )
    draw.line([(sx, cit_top[1]), (sx, cit_top[1] - r * 0.62)], fill=(244, 238, 224), width=2)
    draw.polygon(
        [(sx, cit_top[1] - r * 0.62), (sx + r * 0.48, cit_top[1] - r * 0.44), (sx, cit_top[1] - r * 0.28)],
        fill=p_color,
    )


def _draw_watch_tower(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
) -> None:
    """Tall slender isometric stone watch tower with battlement crown and spire."""
    r = max(4.2, s * 1.25)
    dark_p = tuple(max(0, int(c * 0.74)) for c in p_color)
    tower_h = r * 2.35
    # Ground shadow
    draw.ellipse([sx - r * 0.95, sy - r * 0.3, sx + r * 1.1, sy + r * 0.5], fill=(14, 18, 22, 120))
    # Two-tone stone shaft
    draw.polygon(
        [(sx - r * 0.58, sy - r * 0.05), (sx, sy + r * 0.28), (sx, sy + r * 0.28 - tower_h), (sx - r * 0.58, sy - r * 0.05 - tower_h)],
        fill=(212, 206, 194),
    )
    draw.polygon(
        [(sx + r * 0.58, sy - r * 0.05), (sx, sy + r * 0.28), (sx, sy + r * 0.28 - tower_h), (sx + r * 0.58, sy - r * 0.05 - tower_h)],
        fill=(152, 146, 138),
    )
    # Overhanging timber/stone parapet
    top_y = sy - tower_h
    draw.polygon(
        [(sx - r * 0.76, top_y - r * 0.06), (sx, top_y + r * 0.36), (sx, top_y + r * 0.02), (sx - r * 0.76, top_y - r * 0.36)],
        fill=(190, 182, 166),
    )
    draw.polygon(
        [(sx + r * 0.76, top_y - r * 0.06), (sx, top_y + r * 0.36), (sx, top_y + r * 0.02), (sx + r * 0.76, top_y - r * 0.36)],
        fill=(138, 132, 122),
    )
    # Player-colored pitched roof cap
    peak = (sx, top_y - r * 0.95)
    draw.polygon([peak, (sx - r * 0.78, top_y - r * 0.32), (sx, top_y + r * 0.06)], fill=p_color)
    draw.polygon([peak, (sx + r * 0.78, top_y - r * 0.32), (sx, top_y + r * 0.06)], fill=dark_p)


def _draw_house(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
) -> None:
    """Compact isometric cottage with plaster walls and pitched roof."""
    r = max(4.4, s * 1.35)
    wall_h = r * 0.78
    # Blend warm terracotta roof with player accent for readability
    roof_lit = (
        int(184 * 0.55 + p_color[0] * 0.45),
        int(98 * 0.55 + p_color[1] * 0.45),
        int(74 * 0.55 + p_color[2] * 0.45),
    )
    roof_dark = tuple(max(0, int(c * 0.74)) for c in roof_lit)
    # Ground shadow
    draw.ellipse([sx - r * 1.0, sy - r * 0.3, sx + r * 1.1, sy + r * 0.52], fill=(16, 20, 22, 115))
    # Plaster/timber walls
    draw.polygon(
        [(sx - r * 0.78, sy - r * 0.05), (sx, sy + r * 0.36), (sx, sy + r * 0.36 - wall_h), (sx - r * 0.78, sy - r * 0.05 - wall_h)],
        fill=(232, 220, 198),
        outline=(138, 124, 102),
    )
    draw.polygon(
        [(sx + r * 0.78, sy - r * 0.05), (sx, sy + r * 0.36), (sx, sy + r * 0.36 - wall_h), (sx + r * 0.78, sy - r * 0.05 - wall_h)],
        fill=(186, 172, 150),
        outline=(118, 106, 88),
    )
    # Pitched roof
    peak = (sx, sy - wall_h - r * 0.76)
    draw.polygon([peak, (sx - r * 0.9, sy - wall_h - r * 0.02), (sx, sy - wall_h + r * 0.4)], fill=roof_lit)
    draw.polygon([peak, (sx + r * 0.9, sy - wall_h - r * 0.02), (sx, sy - wall_h + r * 0.4)], fill=roof_dark)


def _draw_mill(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    s: float,
    p_color: tuple[int, int, int],
) -> None:
    """Miniature isometric windmill with tapered body, conical cap, and 4 cloth sails."""
    r = max(5.0, s * 1.5)
    body_h = r * 1.35
    dark_p = tuple(max(0, int(c * 0.74)) for c in p_color)
    # Ground shadow
    draw.ellipse([sx - r * 1.05, sy - r * 0.32, sx + r * 1.15, sy + r * 0.55], fill=(16, 20, 22, 120))
    # Tapered stone/timber windmill body
    draw.polygon(
        [(sx - r * 0.7, sy - r * 0.02), (sx, sy + r * 0.34), (sx, sy + r * 0.22 - body_h), (sx - r * 0.48, sy - r * 0.04 - body_h)],
        fill=(224, 212, 190),
    )
    draw.polygon(
        [(sx + r * 0.7, sy - r * 0.02), (sx, sy + r * 0.34), (sx, sy + r * 0.22 - body_h), (sx + r * 0.48, sy - r * 0.04 - body_h)],
        fill=(176, 164, 144),
    )
    # Conical cap
    cap_top = (sx, sy - body_h - r * 0.72)
    draw.polygon([cap_top, (sx - r * 0.62, sy - body_h - r * 0.02), (sx, sy - body_h + r * 0.26)], fill=p_color)
    draw.polygon([cap_top, (sx + r * 0.62, sy - body_h - r * 0.02), (sx, sy - body_h + r * 0.26)], fill=dark_p)
    # 4-blade windmill sails on the sunlit front-left face
    hub_x, hub_y = sx - r * 0.32, sy - body_h * 0.76
    blade_len = r * 1.05
    for ang in (0.55, 2.12, 3.69, 5.26):
        bx = hub_x + math.cos(ang) * blade_len
        by = hub_y + math.sin(ang) * blade_len * 0.85
        # Cloth vane slightly offset from timber spar
        px = -math.sin(ang) * r * 0.22
        py = math.cos(ang) * r * 0.18
        draw.polygon(
            [
                (hub_x + math.cos(ang) * r * 0.22, hub_y + math.sin(ang) * r * 0.18),
                (bx, by),
                (bx + px, by + py),
                (hub_x + math.cos(ang) * r * 0.22 + px, hub_y + math.sin(ang) * r * 0.18 + py),
            ],
            fill=(244, 236, 214, 235),
        )
        draw.line([(hub_x, hub_y), (bx, by)], fill=(116, 78, 44), width=max(1, int(r * 0.22)))
    draw.ellipse([hub_x - 1.5, hub_y - 1.5, hub_x + 1.5, hub_y + 1.5], fill=(92, 62, 34))


def _draw_sheep(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    """Subtle miniature sheep marker (soft off-white wool puff + dark head)."""
    r = max(1.8, s * 0.56)
    draw.ellipse([sx - r * 1.15, sy - r * 0.35, sx + r * 1.2, sy + r * 0.55], fill=(18, 26, 16, 85))
    draw.ellipse([sx - r * 1.05, sy - r * 0.95, sx + r * 0.95, sy + r * 0.35], fill=(238, 234, 222))
    draw.ellipse([sx - r * 0.75, sy - r * 0.95, sx + r * 0.45, sy - r * 0.1], fill=(252, 250, 244))
    draw.ellipse([sx + r * 0.55, sy - r * 0.65, sx + r * 1.25, sy + r * 0.05], fill=(56, 52, 48))


def _draw_boar(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    """Subtle miniature boar marker (russet-brown body + ivory tusk glint)."""
    r = max(2.2, s * 0.68)
    draw.ellipse([sx - r * 1.15, sy - r * 0.3, sx + r * 1.2, sy + r * 0.55], fill=(18, 22, 16, 95))
    draw.ellipse([sx - r * 1.1, sy - r * 0.95, sx + r * 1.0, sy + r * 0.35], fill=(104, 66, 44))
    draw.ellipse([sx - r * 0.8, sy - r * 0.95, sx + r * 0.4, sy - r * 0.15], fill=(138, 92, 62))
    # Tiny snout & ivory tusk
    draw.ellipse([sx + r * 0.55, sy - r * 0.55, sx + r * 1.2, sy + r * 0.15], fill=(78, 48, 32))
    draw.line([(sx + r * 1.0, sy - r * 0.1), (sx + r * 1.45, sy - r * 0.35)], fill=(242, 236, 214), width=1)


def _draw_deer(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    """Subtle miniature deer marker (slender warm fawn body + raised neck)."""
    r = max(2.0, s * 0.62)
    draw.ellipse([sx - r * 1.05, sy - r * 0.25, sx + r * 1.1, sy + r * 0.48], fill=(18, 24, 16, 85))
    draw.ellipse([sx - r * 1.0, sy - r * 0.85, sx + r * 0.85, sy + r * 0.25], fill=(182, 132, 78))
    draw.ellipse([sx - r * 0.6, sy - r * 0.85, sx + r * 0.35, sy - r * 0.2], fill=(218, 178, 124))
    # Raised neck & head
    draw.line([(sx + r * 0.55, sy - r * 0.45), (sx + r * 0.9, sy - r * 1.25)], fill=(168, 118, 68), width=max(1, int(r * 0.5)))
    draw.ellipse([sx + r * 0.72, sy - r * 1.48, sx + r * 1.32, sy - r * 0.95], fill=(186, 136, 82))


def _draw_wolf(draw: ImageDraw.ImageDraw, sx: float, sy: float, s: float) -> None:
    """Subtle miniature wolf marker (compact slate-grey predator silhouette)."""
    r = max(1.9, s * 0.58)
    draw.ellipse([sx - r * 1.0, sy - r * 0.25, sx + r * 1.05, sy + r * 0.45], fill=(16, 20, 18, 90))
    draw.ellipse([sx - r * 1.0, sy - r * 0.82, sx + r * 0.85, sy + r * 0.25], fill=(84, 88, 96))
    draw.ellipse([sx - r * 0.6, sy - r * 0.82, sx + r * 0.35, sy - r * 0.2], fill=(128, 132, 140))
    draw.ellipse([sx + r * 0.55, sy - r * 0.75, sx + r * 1.18, sy - r * 0.15], fill=(64, 68, 76))


def _draw_cliffs(
    draw: ImageDraw.ImageDraw,
    grid: MapGrid,
    origin_x: float,
    origin_y: float,
    half_w: float,
    half_h: float,
    elev_scale: float,
    *,
    shadow_draw: ImageDraw.ImageDraw | None = None,
    ui_scale: float = 1.0,
) -> None:
    sh_w = max(3, int(round(11 * ui_scale)))
    face_w = max(2, int(round(9 * ui_scale)))
    top_w = max(1, int(round(4 * ui_scale)))
    for cliff in grid.cliffs:
        pts: list[tuple[float, float]] = []
        for tx, ty in cliff.points:
            ix = max(0, min(grid.size - 1, int(round(tx))))
            iy = max(0, min(grid.size - 1, int(round(ty))))
            h = float(grid.elevation[iy, ix])
            pts.append(_project(tx, ty, h, origin_x, origin_y, half_w, half_h, elev_scale))
        if len(pts) < 2:
            continue
        # Directional SE shadow under cliff
        shadow_pts = [(x + 5 * ui_scale, y + 6 * ui_scale) for x, y in pts]
        if shadow_draw is not None:
            shadow_draw.line(shadow_pts, fill=235, width=sh_w, joint="curve")
        else:
            draw.line(shadow_pts, fill=(28, 24, 20, 130), width=sh_w, joint="curve")
        # Rock face
        face_pts = [(x, y + 2 * ui_scale) for x, y in pts]
        draw.line(face_pts, fill=(116, 102, 86), width=face_w, joint="curve")
        # Sunlit top rim
        top_pts = [(x, y - 3 * ui_scale) for x, y in pts]
        draw.line(top_pts, fill=(176, 162, 140), width=top_w, joint="curve")


def _draw_title_and_legend(
    canvas: Image.Image,
    grid: MapGrid,
    config: RenderConfig,
    *,
    style_label: str = "Diorama",
    ui_scale: float | None = None,
) -> None:
    if not config.show_title_card:
        return
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = canvas.size
    us = ui_scale if ui_scale is not None else max(0.55, min(w / 1600.0, h / 1040.0))

    title_font = load_font(max(14, int(round(34 * us))), serif=True, bold=True)
    sub_font = load_font(max(9, int(round(15 * us))), serif=False, bold=False)
    small_font = load_font(max(8, int(round(13 * us))), serif=False, bold=False)

    # Bottom-left glassmorphic title plaque (sized dynamically to text width)
    pad = int(round(28 * us))
    subtitle = f"{grid.players} Players  •  {grid.size}×{grid.size}  •  Seed {grid.seed}  •  {style_label}"
    title_w = draw.textlength(grid.name, font=title_font)
    sub_w = draw.textlength(subtitle, font=sub_font)
    card_w = int(max(290.0 * us, max(title_w, sub_w) + 44.0 * us))
    card_h = int(round(88 * us))
    x0, y0 = pad, h - pad - card_h
    draw.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=max(6, int(round(14 * us))),
        fill=(18, 22, 28, 198),
        outline=(212, 182, 114, 150),
        width=max(1, int(round(2 * us))),
    )
    draw.text((x0 + int(round(20 * us)), y0 + int(round(14 * us))), grid.name, fill=(246, 240, 224, 255), font=title_font)
    draw.text((x0 + int(round(20 * us)), y0 + int(round(56 * us))), subtitle, fill=(184, 192, 204, 235), font=sub_font)

    # Bottom-right compact resource legend
    leg_w, leg_h = int(round(264 * us)), int(round(52 * us))
    lx0, ly0 = w - pad - leg_w, h - pad - leg_h
    draw.rounded_rectangle(
        [lx0, ly0, lx0 + leg_w, ly0 + leg_h],
        radius=max(6, int(round(12 * us))),
        fill=(18, 22, 28, 185),
        outline=(255, 255, 255, 42),
        width=max(1, int(round(1 * us))),
    )
    items = [
        ((246, 202, 54), "Gold"),
        ((186, 194, 204), "Stone"),
        ((224, 54, 72), "Berries"),
        ((255, 236, 132), "Relic"),
    ]
    cx = lx0 + int(round(18 * us))
    cy = ly0 + leg_h // 2
    dot_r = max(3, int(round(5 * us)))
    step_x = int(round(62 * us))
    text_gap = int(round(10 * us))
    for col, label in items:
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(*col, 255))
        draw.text((cx + text_gap, cy), label, fill=(224, 228, 234, 235), font=small_font, anchor="lm")
        cx += step_x

    canvas.paste(overlay, (0, 0), overlay)


_FOREST_STYLE_OBJECT_KIND: dict[str, ObjectKind] = {
    "oak": ObjectKind.TREE_OAK,
    "pine": ObjectKind.TREE_PINE,
    "palm": ObjectKind.TREE_PALM,
    "jungle": ObjectKind.TREE_JUNGLE,
    "bamboo": ObjectKind.TREE_BAMBOO,
    "snow": ObjectKind.TREE_SNOW,
}


def _sprite_target_height(kind: ObjectKind, prop_scale: float) -> float:
    """Return miniature tabletop pixel height for an overlaid AoE2:DE sprite."""
    multipliers = {
        ObjectKind.CASTLE: 8.2,
        ObjectKind.TOWN_CENTER: 6.8,
        ObjectKind.WATCH_TOWER: 5.8,
        ObjectKind.MILL: 5.4,
        ObjectKind.HOUSE: 4.6,
        ObjectKind.BARRACKS: 5.2,
        ObjectKind.STONE_WALL: 2.8,
        ObjectKind.PALISADE_WALL: 2.8,
        ObjectKind.GOLD: 3.2,
        ObjectKind.STONE: 3.2,
        ObjectKind.FORAGE: 3.2,
        ObjectKind.RELIC: 3.4,
        ObjectKind.SHEEP: 2.2,
        ObjectKind.BOAR: 2.4,
        ObjectKind.DEER: 2.4,
        ObjectKind.WOLF: 2.3,
    }
    mult = multipliers.get(kind, 4.6)
    return max(10.0, prop_scale * mult)


def _composite_game_sprite(
    layer: Image.Image,
    cache: SpriteCache,
    kind: ObjectKind,
    sx: float,
    sy: float,
    target_h: float,
    *,
    player_rgb: tuple[int, int, int] | None = None,
    scaled_cache: dict[tuple, tuple[Image.Image, int, int]] | None = None,
) -> bool:
    """Composite a cached local AoE2:DE sprite onto `layer` anchored at `(sx, sy)`."""
    target_px_h = max(8, int(round(target_h)))
    skey = (kind, player_rgb, target_px_h)
    scaled_entry = scaled_cache.get(skey) if scaled_cache is not None else None

    if scaled_entry is None:
        sprite_res = cache.get_object_sprite(
            kind,
            player_rgb=player_rgb,
            max_dim=max(32, int(round(target_px_h * 1.8))),
        )
        if sprite_res is None:
            return False
        raw_img, (ax, ay) = sprite_res
        if raw_img.height <= 0:
            return False
        scale = float(target_px_h) / float(raw_img.height)
        new_w = max(1, int(round(raw_img.width * scale)))
        new_h = max(1, int(round(raw_img.height * scale)))
        resized = raw_img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        scaled_ax = int(round(ax * scale))
        scaled_ay = int(round(ay * scale))
        scaled_entry = (resized, scaled_ax, scaled_ay)
        if scaled_cache is not None:
            scaled_cache[skey] = scaled_entry

    sprite_img, scaled_ax, scaled_ay = scaled_entry
    px = int(round(sx)) - scaled_ax
    py = int(round(sy)) - scaled_ay

    # Clip cleanly if sprite extends outside canvas bounds
    lw, lh = layer.size
    if px >= lw or py >= lh or px + sprite_img.width <= 0 or py + sprite_img.height <= 0:
        return True
    src_x0 = max(0, -px)
    src_y0 = max(0, -py)
    src_x1 = min(sprite_img.width, lw - px)
    src_y1 = min(sprite_img.height, lh - py)
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return True
    dest = (max(0, px), max(0, py))
    src_box = (src_x0, src_y0, src_x1, src_y1)
    layer.alpha_composite(sprite_img, dest=dest, source=src_box)
    return True


def render_diorama(grid: MapGrid, config: RenderConfig) -> Image.Image:
    """Render a high-DPI stylized 3D isometric diorama of the MapGrid with SSAA."""
    out_w, out_h = config.width, config.height
    ss = _effective_supersample(out_w, out_h, config.supersample)
    width = int(round(out_w * ss))
    height = int(round(out_h * ss))
    ui_scale = max(0.55, min(width / 1600.0, height / 1040.0))
    origin_x, origin_y, half_w, half_h, elev_scale = _compute_iso_transform(grid.size, width, height)

    # 1. Studio backdrop
    bg_arr = _make_studio_backdrop(width, height)
    canvas = Image.fromarray(bg_arr, mode="RGB")

    # 2. Drop shadow & 3D cutaway plinth
    _draw_plinth_and_shadow(canvas, grid, origin_x, origin_y, half_w, half_h, elev_scale)

    # 3. Shaded upsampled heightfield splatted onto canvas
    diamond_w_px = 2.0 * grid.size * half_w
    res_cap = 720 if max(out_w, out_h) <= 2200 else 1080
    target_res = max(380, min(res_cap, int(round(diamond_w_px * 0.36))))
    rgb_hi, elev_hi, _ = _upsample_terrain_and_elevation(grid, target_res)
    canvas_arr = np.asarray(canvas).copy()
    _splat_heightfield(
        canvas_arr,
        rgb_hi,
        elev_hi,
        grid.size,
        origin_x,
        origin_y,
        half_w,
        half_h,
        elev_scale,
    )
    canvas = Image.fromarray(canvas_arr, mode="RGB")

    # 4. Draw directional SE cast shadows on an L-mask, then cliffs/props on RGBA overlay
    shadow_mask = Image.new("L", (width, height), 0)
    sdraw = ImageDraw.Draw(shadow_mask)
    props_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(props_layer)

    _draw_cliffs(
        pdraw,
        grid,
        origin_x,
        origin_y,
        half_w,
        half_h,
        elev_scale,
        shadow_draw=sdraw,
        ui_scale=ui_scale,
    )

    # Collect renderables (depth, kind_tag, payload) sorted back-to-front by tx + ty
    rng = random.Random(grid.seed + 1337)
    renderables: list[tuple[float, str, tuple]] = []

    forest_styles = {
        int(TerrainKind.FOREST): "oak",
        int(TerrainKind.PINE_FOREST): "pine",
        int(TerrainKind.PALM_FOREST): "palm",
        int(TerrainKind.JUNGLE): "jungle",
        int(TerrainKind.BAMBOO): "bamboo",
        int(TerrainKind.SNOW_FOREST): "snow",
        int(TerrainKind.ACACIA_FOREST): "palm",
        int(TerrainKind.MANGROVE_SHALLOW): "jungle",
    }

    # Sample stylized trees across forest tiles (stride 2 keeps canopy lush and crisp!)
    stride = 2 if grid.size <= 180 else 3
    for ty in range(1, grid.size - 1, stride):
        for tx in range(1, grid.size - 1, stride):
            t_val = int(grid.terrain[ty, tx])
            if t_val in forest_styles:
                jx = tx + rng.uniform(-0.45, 0.45)
                jy = ty + rng.uniform(-0.45, 0.45)
                h = float(grid.elevation[ty, tx])
                renderables.append((jx + jy, "tree", (jx, jy, h, forest_styles[t_val])))

    # Add map objects
    for obj in grid.objects:
        if not config.show_resources and obj.kind in (
            ObjectKind.GOLD,
            ObjectKind.STONE,
            ObjectKind.FORAGE,
            ObjectKind.RELIC,
            ObjectKind.FISH,
            ObjectKind.SHORE_FISH,
            ObjectKind.SHEEP,
            ObjectKind.BOAR,
            ObjectKind.DEER,
            ObjectKind.WOLF,
        ):
            continue
        ix = max(0, min(grid.size - 1, int(round(obj.x))))
        iy = max(0, min(grid.size - 1, int(round(obj.y))))
        h = float(grid.elevation[iy, ix])
        renderables.append((obj.x + obj.y + 0.15, "obj", (obj, h)))

    renderables.sort(key=lambda item: item[0])
    prop_scale = max(2.8, half_w * 1.15)

    sprite_cache: SpriteCache | None = None
    scaled_sprites: dict[tuple, tuple[Image.Image, int, int]] = {}
    if config.use_game_assets:
        candidate_cache = SpriteCache(steam_dir=config.steam_dir)
        if candidate_cache.is_available():
            sprite_cache = candidate_cache

    _player_tinted_kinds = {
        ObjectKind.TOWN_CENTER,
        ObjectKind.CASTLE,
        ObjectKind.WATCH_TOWER,
        ObjectKind.HOUSE,
        ObjectKind.MILL,
        ObjectKind.BARRACKS,
        ObjectKind.STONE_WALL,
        ObjectKind.PALISADE_WALL,
    }

    for _depth, tag, payload in renderables:
        if tag == "tree":
            jx, jy, h, style = payload
            sx, sy = _project(jx, jy, h, origin_x, origin_y, half_w, half_h, elev_scale)
            tree_kind = _FOREST_STYLE_OBJECT_KIND.get(style, ObjectKind.TREE_OAK)
            if sprite_cache is not None and _composite_game_sprite(
                props_layer,
                sprite_cache,
                tree_kind,
                sx,
                sy,
                _sprite_target_height(tree_kind, prop_scale),
                scaled_cache=scaled_sprites,
            ):
                continue
            _draw_tree(pdraw, sx, sy, style, prop_scale, rng, shadow_draw=sdraw)
        else:
            obj, h = payload
            sx, sy = _project(obj.x, obj.y, h, origin_x, origin_y, half_w, half_h, elev_scale)
            if sprite_cache is not None:
                p_rgb = player_color(obj.player_id) if obj.kind in _player_tinted_kinds else None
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
                r_tc = max(8.5, prop_scale * 2.55)
                _draw_cast_shadow(sdraw, sx, sy, r_tc * 1.15, r_tc * 0.56, cast_len=r_tc * 1.35, intensity=250)
                _draw_town_center(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
            elif obj.kind == ObjectKind.CASTLE:
                r_c = max(9.5, prop_scale * 2.85)
                _draw_cast_shadow(sdraw, sx, sy, r_c * 1.25, r_c * 0.62, cast_len=r_c * 1.65, intensity=255)
                _draw_castle(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
            elif obj.kind == ObjectKind.WATCH_TOWER:
                r_wt = max(4.2, prop_scale * 1.25)
                _draw_cast_shadow(sdraw, sx, sy, r_wt * 0.82, r_wt * 0.42, cast_len=r_wt * 2.35, intensity=245)
                _draw_watch_tower(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
            elif obj.kind == ObjectKind.HOUSE:
                r_h = max(4.4, prop_scale * 1.35)
                _draw_cast_shadow(sdraw, sx, sy, r_h * 0.9, r_h * 0.45, cast_len=r_h * 1.2, intensity=220)
                _draw_house(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
            elif obj.kind == ObjectKind.MILL:
                r_m = max(5.0, prop_scale * 1.5)
                _draw_cast_shadow(sdraw, sx, sy, r_m * 0.9, r_m * 0.46, cast_len=r_m * 1.65, intensity=235)
                _draw_mill(pdraw, sx, sy, prop_scale, player_color(obj.player_id))
            elif obj.kind == ObjectKind.GOLD:
                r_g = max(2.8, prop_scale * 1.15)
                _draw_cast_shadow(sdraw, sx, sy, r_g * 0.85, r_g * 0.42, cast_len=r_g * 0.85, intensity=190)
                _draw_gold(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.STONE:
                r_s = max(2.6, prop_scale * 1.1)
                _draw_cast_shadow(sdraw, sx, sy, r_s * 0.85, r_s * 0.42, cast_len=r_s * 0.8, intensity=190)
                _draw_stone(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.FORAGE:
                _draw_forage(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.RELIC:
                r_rel = max(3.5, prop_scale * 1.25)
                _draw_cast_shadow(sdraw, sx, sy, r_rel * 0.55, r_rel * 0.28, cast_len=r_rel * 1.0, intensity=185)
                _draw_relic(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.SHEEP:
                _draw_sheep(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.BOAR:
                _draw_boar(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.DEER:
                _draw_deer(pdraw, sx, sy, prop_scale)
            elif obj.kind == ObjectKind.WOLF:
                _draw_wolf(pdraw, sx, sy, prop_scale)
            elif obj.kind in (ObjectKind.STONE_WALL, ObjectKind.PALISADE_WALL):
                w_wall = max(2.2, prop_scale * 0.72)
                _draw_cast_shadow(sdraw, sx, sy, w_wall * 0.9, w_wall * 0.45, cast_len=w_wall * 1.35, intensity=180)
                _draw_wall(pdraw, sx, sy, prop_scale, palisade=(obj.kind == ObjectKind.PALISADE_WALL))
            elif obj.kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
                r = max(3.0, prop_scale * 0.9)
                pdraw.arc([sx - r, sy - r * 0.45, sx + r, sy + r * 0.45], 190, 350, fill=(210, 244, 250, 175), width=2)
            elif obj.kind in (
                ObjectKind.TREE_OAK,
                ObjectKind.TREE_PINE,
                ObjectKind.TREE_PALM,
                ObjectKind.TREE_JUNGLE,
                ObjectKind.TREE_SNOW,
                ObjectKind.TREE_BAMBOO,
                ObjectKind.STRAGGLER_TREE,
            ):
                _draw_tree(pdraw, sx, sy, "oak", prop_scale * 0.9, rng, shadow_draw=sdraw)

    # Composite softened SE cast shadows underneath props
    soft_shadow = shadow_mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, 1.7 * ui_scale)))
    shadow_alpha = soft_shadow.point(lambda p: int(p * 0.38))
    shadow_rgba = Image.new("RGBA", (width, height), (12, 16, 22, 0))
    shadow_rgba.putalpha(shadow_alpha)
    canvas.paste(shadow_rgba, (0, 0), shadow_rgba)

    # Player badges floating cleanly above TCs
    if config.show_player_badges:
        badge_font = load_font(max(9, int(round(13 * ui_scale))), serif=False, bold=True)
        default_bw = 16.0 * ui_scale
        bh = 10.0 * ui_scale
        br = max(4, int(round(8 * ui_scale)))
        bstroke = max(1, int(round(2 * ui_scale)))
        for ps in grid.player_starts:
            ix = max(0, min(grid.size - 1, int(round(ps.x))))
            iy = max(0, min(grid.size - 1, int(round(ps.y))))
            h = float(grid.elevation[iy, ix])
            sx, sy = _project(ps.x, ps.y, h, origin_x, origin_y, half_w, half_h, elev_scale)
            by = sy - max(22.0 * ui_scale, prop_scale * 5.2)
            pcol = player_color(ps.player_id)
            if ps.name:
                label = f"P{ps.player_id} · {ps.name[:14]}"
                text_w = pdraw.textlength(label, font=badge_font)
                bw = max(default_bw, text_w * 0.5 + 8.0 * ui_scale)
            else:
                label = f"P{ps.player_id}"
                bw = default_bw
            pdraw.rounded_rectangle(
                [sx - bw, by - bh, sx + bw, by + bh],
                radius=br,
                fill=(18, 22, 28, 225),
                outline=(*pcol, 255),
                width=bstroke,
            )
            pdraw.text((sx, by), label, fill=(246, 246, 248, 255), font=badge_font, anchor="mm")

    canvas.paste(props_layer, (0, 0), props_layer)

    # 5. Title plaque & legend
    _draw_title_and_legend(canvas, grid, config, ui_scale=ui_scale)

    # 6. High-quality Lanczos downsample back to requested output size
    if (width, height) != (out_w, out_h):
        canvas = canvas.resize((out_w, out_h), resample=Image.Resampling.LANCZOS)
    return canvas
