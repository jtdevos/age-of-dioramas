"""High-resolution cartographic infographic poster renderer (``--style infographic``)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from aoe2previewz import __version__
from aoe2previewz.knowledge import count_grid_resources, get_map_intel, infer_map_size
from aoe2previewz.models import MapGrid, RenderConfig, TerrainKind
from aoe2previewz.render.diorama import render_diorama
from aoe2previewz.render.palettes import load_font

_ARCHETYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "Open": (76, 178, 108),
    "Closed": (214, 152, 68),
    "Hybrid": (58, 178, 174),
    "Water": (68, 146, 226),
    "Nomad": (168, 114, 224),
    "Wildcard": (222, 102, 168),
}

_GOLD_ACCENT = (216, 178, 92)
_TEXT_PRIMARY = (244, 240, 228)
_TEXT_SECONDARY = (176, 184, 198)
_CARD_BG = (22, 28, 38, 232)
_CARD_BORDER = (68, 80, 98, 190)


def _make_infographic_backdrop(width: int, height: int) -> Image.Image:
    """Create a deep cartographic charcoal-slate gradient backdrop."""
    gw = max(1, min(width, 480))
    gh = max(1, min(height, 270))
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = (xx / max(1, gw - 1) - 0.5) * 2.0
    ny = (yy / max(1, gh - 1) - 0.5) * 2.0
    dist = np.sqrt(nx * nx * 0.72 + ny * ny * 1.1)
    vignette = np.clip(1.0 - 0.35 * (dist ** 1.35), 0.55, 1.0)[..., None]

    base_top = np.array([28.0, 35.0, 48.0], dtype=np.float32)
    base_bot = np.array([15.0, 19.0, 26.0], dtype=np.float32)
    t_v = (yy / max(1, gh - 1))[..., None]
    rgb = (base_top * (1.0 - t_v) + base_bot * t_v) * vignette
    small = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if (gw, gh) == (width, height):
        return small
    return small.resize((width, height), resample=Image.Resampling.BILINEAR)


def _wrap_text_clean(
    draw: ImageDraw.ImageDraw,
    text: str,
    font,
    max_width: float,
    *,
    max_lines: int | None = None,
) -> list[str]:
    """Clean greedy word-wrap with optional ellipsis on the final line."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    idx = 0
    while idx < len(words):
        line = words[idx]
        idx += 1
        while idx < len(words):
            cand = f"{line} {words[idx]}"
            if draw.textlength(cand, font=font) <= max_width:
                line = cand
                idx += 1
            else:
                break
        if max_lines is not None and len(lines) == max_lines - 1 and idx < len(words):
            while len(line) > 3 and draw.textlength(line + "…", font=font) > max_width:
                if " " in line:
                    line = line.rsplit(" ", 1)[0]
                else:
                    line = line[:-1]
            lines.append(line.rstrip(".,; ") + "…")
            break
        lines.append(line)
    return lines


def _terrain_breakdown(grid: MapGrid) -> list[tuple[str, float, tuple[int, int, int]]]:
    """Return 4 legible terrain composition slices summing to ~100%."""
    t = grid.terrain
    total = float(max(1, int(t.size)))

    water_ids = [
        int(TerrainKind.WATER),
        int(TerrainKind.MED_WATER),
        int(TerrainKind.DEEP_WATER),
        int(TerrainKind.SHALLOW),
        int(TerrainKind.MANGROVE_SHALLOW),
    ]
    forest_ids = [
        int(TerrainKind.FOREST),
        int(TerrainKind.PINE_FOREST),
        int(TerrainKind.PALM_FOREST),
        int(TerrainKind.JUNGLE),
        int(TerrainKind.BAMBOO),
        int(TerrainKind.SNOW_FOREST),
        int(TerrainKind.ACACIA_FOREST),
    ]
    arid_snow_ids = [
        int(TerrainKind.DESERT),
        int(TerrainKind.SAND),
        int(TerrainKind.BEACH),
        int(TerrainKind.SAVANNAH),
        int(TerrainKind.SNOW),
        int(TerrainKind.ICE),
        int(TerrainKind.GRASS_SNOW),
        int(TerrainKind.ROCK),
    ]

    water_n = int(np.isin(t, water_ids).sum())
    forest_n = int(np.isin(t, forest_ids).sum())
    arid_n = int(np.isin(t, arid_snow_ids).sum())
    land_n = max(0, int(t.size) - water_n - forest_n - arid_n)

    return [
        ("Open Grass", land_n * 100.0 / total, (108, 166, 78)),
        ("Forests", forest_n * 100.0 / total, (48, 108, 56)),
        ("Water", water_n * 100.0 / total, (46, 134, 188)),
        ("Sand / Snow", arid_n * 100.0 / total, (214, 184, 112)),
    ]


def _paste_rounded(
    dest: Image.Image,
    src: Image.Image,
    box: tuple[int, int],
    radius: int,
) -> None:
    """Paste an RGB image onto an RGBA canvas using a smooth supersampled rounded mask."""
    aa = 4 if max(src.width, src.height) <= 2200 else 2
    mw, mh = src.width * aa, src.height * aa
    mask = Image.new("L", (mw, mh), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, mw - 1, mh - 1], radius=radius * aa, fill=255)
    mask = mask.resize(src.size, resample=Image.Resampling.LANCZOS)
    dest.paste(src.convert("RGBA"), box, mask)


def render_infographic(grid: MapGrid, config: RenderConfig | None = None) -> Image.Image:
    """Render a high-resolution cartographic infographic poster (default 1920x1080)."""
    cfg = config or RenderConfig(style="infographic", width=3840, height=2160)
    w, h = int(cfg.width), int(cfg.height)
    sx = w / 1920.0
    sy = h / 1080.0
    s = min(sx, sy)

    map_size = infer_map_size(grid.size)
    intel = get_map_intel(grid.name, grid=grid, players=grid.players, map_size=map_size)
    stats = grid.summary_stats()
    res_counts = count_grid_resources(grid)
    terrain_slices = _terrain_breakdown(grid)

    canvas = _make_infographic_backdrop(w, h).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin = max(14, int(round(34 * s)))
    gap = max(12, int(round(26 * s)))
    footer_h = max(18, int(round(28 * sy)))

    # Outer antique-gold cartographic trim
    draw.rounded_rectangle(
        [margin // 2, margin // 2, w - margin // 2 - 1, h - margin // 2 - 1],
        radius=max(8, int(round(16 * s))),
        outline=(*_GOLD_ACCENT, 88),
        width=max(1, int(round(1.5 * s))),
    )

    content_w = w - 2 * margin
    content_h = h - 2 * margin - footer_h
    left_w = int(round((content_w - gap) * 0.585))
    right_w = content_w - gap - left_w
    left_x = margin
    right_x = left_x + left_w + gap
    top_y = margin

    # ---------------- Fonts ----------------
    f_title = load_font(max(22, int(round(48 * s))), serif=True, bold=True)
    if draw.textlength(grid.name, font=f_title) > right_w - 48 * s:
        f_title = load_font(max(18, int(round(38 * s))), serif=True, bold=True)
    f_section = load_font(max(12, int(round(18 * s))), serif=False, bold=True)
    f_sub = load_font(max(13, int(round(19 * s))), serif=False, bold=False)
    f_body = load_font(max(13, int(round(19 * s))), serif=False, bold=False)
    f_body_bold = load_font(max(13, int(round(21 * s))), serif=False, bold=True)
    f_body_bold_sm = load_font(max(11, int(round(18 * s))), serif=False, bold=True)
    f_small = load_font(max(12, int(round(18 * s))), serif=False, bold=False)
    f_pill = load_font(max(11, int(round(15 * s))), serif=False, bold=True)
    f_metric_label = load_font(max(10, int(round(14 * s))), serif=False, bold=True)
    f_stat_val = load_font(max(18, int(round(34 * s))), serif=False, bold=True)
    f_footer = load_font(max(10, int(round(14 * s))), serif=False, bold=True)

    card_rad = max(8, int(round(14 * s)))
    pad_card = max(12, int(round(22 * s)))
    inner_gap = max(10, int(round(16 * sy)))

    # ---------------- LEFT COLUMN ----------------
    preview_h = int(round((content_h - 2 * inner_gap) * 0.725))
    comp_h = int(round((content_h - 2 * inner_gap) * 0.145))
    metrics_h = content_h - preview_h - comp_h - 2 * inner_gap

    # 1. Diorama Preview Card
    diorama_cfg = RenderConfig(
        style="diorama",
        width=max(400, left_w - 4),
        height=max(300, preview_h - 4),
        show_labels=cfg.show_labels,
        show_title_card=False,
        show_resources=cfg.show_resources,
        show_player_badges=cfg.show_player_badges,
        use_game_assets=cfg.use_game_assets,
        steam_dir=cfg.steam_dir,
        supersample=cfg.supersample,
    )
    diorama_img = render_diorama(grid, diorama_cfg)
    _paste_rounded(canvas, diorama_img, (left_x + 2, top_y + 2), max(6, card_rad - 2))
    draw.rounded_rectangle(
        [left_x, top_y, left_x + left_w, top_y + preview_h],
        radius=card_rad,
        outline=(*_GOLD_ACCENT, 130),
        width=max(1, int(round(2 * s))),
    )
    badge_txt = "DIORAMA + GAME SPRITES" if cfg.use_game_assets else "ISOMETRIC DIORAMA"
    bw = int(draw.textlength(badge_txt, font=f_pill) + 24 * s)
    bh = max(20, int(round(30 * s)))
    bx, by = left_x + int(round(16 * s)), top_y + int(round(14 * s))
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=(14, 18, 24, 210), outline=(*_GOLD_ACCENT, 160), width=1)
    draw.text((bx + int(round(12 * s)), by + bh / 2.0), badge_txt, fill=(*_GOLD_ACCENT, 255), font=f_pill, anchor="lm")

    # 2. Terrain Composition Card
    comp_y = top_y + preview_h + inner_gap
    draw.rounded_rectangle(
        [left_x, comp_y, left_x + left_w, comp_y + comp_h],
        radius=card_rad,
        fill=_CARD_BG,
        outline=_CARD_BORDER,
        width=1,
    )
    draw.text((left_x + pad_card, comp_y + int(round(14 * sy))), "TERRAIN COMPOSITION", fill=(*_GOLD_ACCENT, 240), font=f_section)

    bar_x0 = left_x + pad_card
    bar_x1 = left_x + left_w - pad_card
    bar_w = bar_x1 - bar_x0
    bar_y0 = comp_y + int(round(46 * sy))
    bar_h = max(14, int(round(24 * sy)))
    bar_img = Image.new("RGBA", (bar_w, bar_h), (12, 16, 22, 255))
    bdraw = ImageDraw.Draw(bar_img)
    cur_x = 0
    for idx_slice, (_, pct, color) in enumerate(terrain_slices):
        if pct <= 0.0:
            continue
        seg_w = bar_w - cur_x if idx_slice == len(terrain_slices) - 1 else int(round(bar_w * (pct / 100.0)))
        if seg_w > 0:
            bdraw.rectangle([cur_x, 0, min(bar_w, cur_x + seg_w), bar_h], fill=(*color, 255))
            cur_x += seg_w
    _paste_rounded(overlay, bar_img, (bar_x0, bar_y0), max(4, bar_h // 2))
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y0 + bar_h], radius=max(4, bar_h // 2), outline=(255, 255, 255, 45), width=1)

    swatch_cy = bar_y0 + bar_h + int(round(26 * sy))
    col_step = bar_w / 4.0
    sw_sz = max(10, int(round(14 * s)))
    for i, (label, pct, color) in enumerate(terrain_slices):
        sx_i = int(round(bar_x0 + i * col_step))
        sw_y0 = int(round(swatch_cy - sw_sz / 2.0))
        draw.rounded_rectangle([sx_i, sw_y0, sx_i + sw_sz, sw_y0 + sw_sz], radius=3, fill=(*color, 255))
        draw.text((sx_i + sw_sz + int(round(8 * s)), swatch_cy), f"{label}  {pct:.1f}%", fill=(*_TEXT_PRIMARY, 240), font=f_small, anchor="lm")

    # 3. Resource & Elevation Metrics Strip
    met_y = comp_y + comp_h + inner_gap
    metrics = [
        ("GOLD NODES", str(res_counts["gold"]), (240, 194, 62)),
        ("STONE NODES", str(res_counts["stone"]), (164, 174, 186)),
        ("BERRIES", str(res_counts["forage"]), (224, 82, 92)),
        ("RELICS", str(res_counts["relics"]), (248, 224, 114)),
        ("HUNT / HERD", str(res_counts["hunt_herd"]), (206, 152, 98)),
        ("PEAK ELEV", f"{stats['max_elevation']:.1f}", (136, 196, 128)),
    ]
    pill_gap = max(8, int(round(12 * sx)))
    pill_w = (left_w - (len(metrics) - 1) * pill_gap) / len(metrics)
    for i, (label, val, dot_rgb) in enumerate(metrics):
        px0 = int(round(left_x + i * (pill_w + pill_gap)))
        px1 = int(round(px0 + pill_w))
        draw.rounded_rectangle([px0, met_y, px1, met_y + metrics_h], radius=card_rad, fill=_CARD_BG, outline=_CARD_BORDER, width=1)
        cy_dot = met_y + int(round(24 * sy))
        r_dot = max(4, int(round(5 * s)))
        cx_dot = px0 + int(round(16 * s))
        draw.ellipse([cx_dot - r_dot, cy_dot - r_dot, cx_dot + r_dot, cy_dot + r_dot], fill=(*dot_rgb, 255))
        draw.text((cx_dot + r_dot + int(round(7 * s)), cy_dot), label, fill=(*_TEXT_SECONDARY, 230), font=f_metric_label, anchor="lm")
        draw.text((px0 + int(round(14 * s)), met_y + int(round(metrics_h * 0.65))), val, fill=(*_TEXT_PRIMARY, 255), font=f_stat_val, anchor="lm")

    # ---------------- RIGHT COLUMN ----------------
    right_inner_w = right_w - 2 * pad_card

    # 1. Map Title, Archetype & Overview Card
    header_h = int(round(content_h * 0.285))
    draw.rounded_rectangle(
        [right_x, top_y, right_x + right_w, top_y + header_h],
        radius=card_rad,
        fill=_CARD_BG,
        outline=(*_GOLD_ACCENT, 120),
        width=max(1, int(round(1.5 * s))),
    )
    arch_rgb = _ARCHETYPE_COLORS.get(intel.archetype, (120, 160, 210))
    hy = top_y + int(round(16 * sy))
    arch_txt = intel.archetype.upper()
    arch_w = int(draw.textlength(arch_txt, font=f_pill) + 24 * s)
    pill_h = max(20, int(round(28 * sy)))
    draw.rounded_rectangle([right_x + pad_card, hy, right_x + pad_card + arch_w, hy + pill_h], radius=pill_h // 2, fill=(*arch_rgb, 48), outline=(*arch_rgb, 230), width=1)
    draw.text((right_x + pad_card + int(round(12 * s)), hy + pill_h / 2.0), arch_txt, fill=(*arch_rgb, 255), font=f_pill, anchor="lm")

    src_txt = "AUTO-ANALYZED" if intel.is_fallback else "CURATED INTEL"
    src_col = (128, 206, 234) if intel.is_fallback else _GOLD_ACCENT
    src_w = int(draw.textlength(src_txt, font=f_pill) + 22 * s)
    sx0 = right_x + pad_card + arch_w + int(round(10 * s))
    draw.rounded_rectangle([sx0, hy, sx0 + src_w, hy + pill_h], radius=pill_h // 2, fill=(*src_col, 32), outline=(*src_col, 190), width=1)
    draw.text((sx0 + int(round(11 * s)), hy + pill_h / 2.0), src_txt, fill=(*src_col, 255), font=f_pill, anchor="lm")

    mode_w = draw.textlength(intel.mode_label, font=f_pill)
    draw.text((right_x + right_w - pad_card - mode_w, hy + pill_h / 2.0), intel.mode_label, fill=(*_TEXT_SECONDARY, 235), font=f_pill, anchor="lm")

    title_y = hy + pill_h + int(round(10 * sy))
    draw.text((right_x + pad_card, title_y), grid.name, fill=(*_TEXT_PRIMARY, 255), font=f_title)

    sub_y = title_y + int(round(54 * sy))
    sub_text = f"{grid.players} Players  •  {map_size.value.capitalize()} ({grid.size}×{grid.size})  •  Seed {grid.seed}"
    draw.text((right_x + pad_card, sub_y), sub_text, fill=(*_TEXT_SECONDARY, 235), font=f_sub)

    tag_y = sub_y + int(round(28 * sy))
    tx_cur = right_x + pad_card
    for tag in intel.tags[:3]:
        tw = int(draw.textlength(tag, font=f_pill) + 20 * s)
        if tx_cur + tw > right_x + right_w - pad_card:
            break
        draw.rounded_rectangle([tx_cur, tag_y, tx_cur + tw, tag_y + pill_h], radius=6, fill=(255, 255, 255, 18), outline=(255, 255, 255, 45), width=1)
        draw.text((tx_cur + int(round(10 * s)), tag_y + pill_h / 2.0), tag, fill=(*_TEXT_PRIMARY, 230), font=f_pill, anchor="lm")
        tx_cur += tw + int(round(8 * s))

    sum_y = tag_y + pill_h + int(round(14 * sy))
    line_h = max(16, int(round(26 * sy)))
    for i, line in enumerate(_wrap_text_clean(draw, intel.summary, f_body, right_inner_w, max_lines=3)):
        draw.text((right_x + pad_card, sum_y + i * line_h), line, fill=(*_TEXT_PRIMARY, 235), font=f_body)

    # 2. Suggested Civilizations Card
    civ_y = top_y + header_h + inner_gap
    civ_h = int(round(content_h * 0.375))
    draw.rounded_rectangle(
        [right_x, civ_y, right_x + right_w, civ_y + civ_h],
        radius=card_rad,
        fill=_CARD_BG,
        outline=_CARD_BORDER,
        width=1,
    )
    draw.text((right_x + pad_card, civ_y + int(round(16 * sy))), "SUGGESTED CIVILIZATIONS", fill=(*_GOLD_ACCENT, 240), font=f_section)
    civ_mode_hint = "1v1 Picks" if grid.players <= 2 else f"{grid.players}P Team Picks"
    draw.text((right_x + right_w - pad_card, civ_y + int(round(25 * sy))), civ_mode_hint, fill=(*_TEXT_SECONDARY, 210), font=f_pill, anchor="rm")

    civ_top = civ_y + int(round(52 * sy))
    civ_badge_w = int(round(156 * sx))
    reason_w = right_inner_w - civ_badge_w - int(round(14 * sx))
    civ_list = intel.suggested_civs[:4]
    row_h = int(round((civ_h - int(round(62 * sy))) / max(1, len(civ_list))))
    reason_lh = max(16, int(round(25 * sy)))
    for idx_c, pick in enumerate(civ_list):
        ry = civ_top + idx_c * row_h
        bh_c = max(26, int(round(42 * sy)))
        draw.rounded_rectangle(
            [right_x + pad_card, ry, right_x + pad_card + civ_badge_w, ry + bh_c],
            radius=8,
            fill=(*_GOLD_ACCENT, 34),
            outline=(*_GOLD_ACCENT, 175),
            width=1,
        )
        cname = pick.civ
        civ_font = f_body_bold if draw.textlength(cname, font=f_body_bold) <= civ_badge_w - 16 * sx else f_body_bold_sm
        draw.text(
            (right_x + pad_card + civ_badge_w / 2.0, ry + bh_c / 2.0),
            cname,
            fill=(*_GOLD_ACCENT, 255),
            font=civ_font,
            anchor="mm",
        )
        reason_lines = _wrap_text_clean(draw, pick.reason, f_body, reason_w, max_lines=2)
        rx_text = right_x + pad_card + civ_badge_w + int(round(14 * sx))
        if len(reason_lines) == 1:
            draw.text(
                (rx_text, ry + bh_c / 2.0),
                reason_lines[0],
                fill=(*_TEXT_PRIMARY, 230),
                font=f_body,
                anchor="lm",
            )
        else:
            for li, rline in enumerate(reason_lines):
                draw.text(
                    (rx_text, ry + li * reason_lh),
                    rline,
                    fill=(*_TEXT_PRIMARY, 230),
                    font=f_body,
                )

    # 3. Strategy Notes Card
    tips_y = civ_y + civ_h + inner_gap
    tips_h = content_h - header_h - civ_h - 2 * inner_gap
    draw.rounded_rectangle(
        [right_x, tips_y, right_x + right_w, tips_y + tips_h],
        radius=card_rad,
        fill=_CARD_BG,
        outline=_CARD_BORDER,
        width=1,
    )
    draw.text((right_x + pad_card, tips_y + int(round(16 * sy))), "STRATEGY NOTES", fill=(*_GOLD_ACCENT, 240), font=f_section)
    res_note = f"Gold: {intel.resource_profile.gold} • Wood: {intel.resource_profile.wood}"
    rnw = draw.textlength(res_note, font=f_pill)
    if rnw < right_inner_w * 0.62:
        draw.text((right_x + right_w - pad_card, tips_y + int(round(25 * sy))), res_note, fill=(*_TEXT_SECONDARY, 210), font=f_pill, anchor="rm")

    tip_y_cur = tips_y + int(round(52 * sy))
    tip_max_y = tips_y + tips_h - int(round(14 * sy))
    tip_w = right_inner_w - int(round(22 * sx))
    tip_lh = max(16, int(round(25 * sy)))
    for tip in intel.strategy_tips[:4]:
        tlines = _wrap_text_clean(draw, tip, f_body, tip_w, max_lines=2)
        needed_h = len(tlines) * tip_lh + int(round(9 * sy))
        if tip_y_cur + len(tlines) * tip_lh > tip_max_y:
            break
        br = max(3, int(round(4.5 * s)))
        bx_t = right_x + pad_card + br + 2
        by_t = tip_y_cur + int(round(12 * sy))
        draw.ellipse([bx_t - br, by_t - br, bx_t + br, by_t + br], fill=(*_GOLD_ACCENT, 240))
        for li, tline in enumerate(tlines):
            draw.text((right_x + pad_card + int(round(20 * sx)), tip_y_cur + li * tip_lh), tline, fill=(*_TEXT_PRIMARY, 235), font=f_body)
        tip_y_cur += needed_h

    # Subtle Footer
    footer_cy = h - margin // 2 - footer_h / 2.0
    footer_left = f"AoE2Previewz v{__version__}  •  Map Intelligence Poster"
    draw.text((left_x, footer_cy), footer_left, fill=(*_TEXT_SECONDARY, 165), font=f_footer, anchor="lm")
    footer_right = intel.resource_profile.notes
    frw = draw.textlength(footer_right, font=f_footer)
    if frw <= right_w:
        draw.text((right_x + right_w, footer_cy), footer_right, fill=(*_TEXT_SECONDARY, 165), font=f_footer, anchor="rm")

    return Image.alpha_composite(canvas, overlay).convert("RGB")
