"""Animated match playback renderer (heatmap / dots / both) for `.aoe2record` replays."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from aoe2previewz.formats.replay import ReplayTimeline, load_replay_file, load_replay_timeline
from aoe2previewz.models import MapGrid, RenderConfig
from aoe2previewz.render.diorama import _compute_iso_transform, render_diorama
from aoe2previewz.render.palettes import load_font, player_color

PlaybackOverlay = Literal["heatmap", "dots", "both"]
PLAYBACK_OVERLAYS: tuple[PlaybackOverlay, ...] = ("heatmap", "dots", "both")
PlaybackFormat = Literal["webp", "gif", "apng", "mp4"]

DEFAULT_PLAYBACK_FRAMES = 48
DEFAULT_PLAYBACK_FPS = 8

_OVERLAY_LABELS: dict[PlaybackOverlay, str] = {
    "heatmap": "HEATMAP",
    "dots": "DOTS",
    "both": "HEATMAP + DOTS",
}

_BUILD_KINDS = frozenset({"build", "wall"})
_COMBAT_KINDS = frozenset({"order", "attack", "patrol"})


@dataclass(slots=True)
class PlaybackConfig:
    """Configuration for animated replay playback exports."""

    width: int = 1280
    height: int = 832
    frames: int = DEFAULT_PLAYBACK_FRAMES
    fps: int = DEFAULT_PLAYBACK_FPS
    overlay: PlaybackOverlay = "heatmap"
    show_title_card: bool = True
    show_resources: bool = True
    show_player_badges: bool = True
    use_game_assets: bool = False
    steam_dir: Path | None = None
    supersample: float = 0.0


@dataclass(slots=True)
class PlaybackResult:
    """Metadata returned by export_replay_playback."""

    output_path: Path
    name: str
    format: PlaybackFormat
    overlay: PlaybackOverlay
    width: int
    height: int
    frames: int
    fps: int
    duration_ms: int
    events: int
    resignations: dict[int, int]
    warnings: list[str]


def infer_playback_format(
    output_path: Path | None,
    fmt: PlaybackFormat | None = None,
) -> PlaybackFormat:
    """Infer animated export format from explicit choice or output file extension."""
    if fmt is not None:
        return fmt
    if output_path is not None:
        ext = output_path.suffix.lower().lstrip(".")
        if ext == "gif":
            return "gif"
        if ext == "mp4":
            return "mp4"
        if ext in ("apng", "png"):
            return "apng"
        if ext == "webp":
            return "webp"
    return "webp"


def _format_clock(ms: int) -> str:
    total_sec = max(0, int(round(ms / 1000.0)))
    hours, rem = divmod(total_sec, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _gaussian_kernel_1d(sigma: float, radius: int) -> np.ndarray:
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / max(sigma, 1e-4)) ** 2)
    k /= k.sum()
    return k.astype(np.float32)


def _separable_gaussian_blur(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Blur a (C, H, W) float32 array with a 1D separable Gaussian kernel."""
    r = len(kernel) // 2
    # Horizontal pass
    padded_x = np.pad(arr, ((0, 0), (0, 0), (r, r)), mode="edge")
    out_x = np.zeros_like(arr)
    for k_idx, w in enumerate(kernel):
        out_x += w * padded_x[:, :, k_idx : k_idx + arr.shape[2]]
    # Vertical pass
    padded_y = np.pad(out_x, ((0, 0), (r, r), (0, 0)), mode="edge")
    out_y = np.zeros_like(arr)
    for k_idx, w in enumerate(kernel):
        out_y += w * padded_y[:, k_idx : k_idx + arr.shape[1], :]
    return out_y


def _render_hud_layer(
    width: int,
    height: int,
    *,
    map_name: str,
    map_size: int,
    overlay: PlaybackOverlay,
    active_pids: list[int],
    player_names: dict[int, str],
    resignations: dict[int, int],
    t_ms: int,
    duration_ms: int,
    show_title_card: bool,
) -> Image.Image:
    """Render the frosted-glass title plaque, live clock/legend, and bottom progress bar."""
    hud = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)
    us = max(0.55, min(width / 1280.0, height / 832.0))
    margin = int(round(20 * us))

    title_right_x = margin

    # 1. Bottom-left Title Plaque
    if show_title_card:
        title_font = load_font(max(13, int(round(24 * us))), serif=True, bold=True)
        sub_font = load_font(max(10, int(round(13 * us))), serif=False, bold=False)

        display_name = map_name if len(map_name) <= 28 else map_name[:26].rstrip() + "…"
        subtitle = f"{len(active_pids)} Players  •  {map_size}×{map_size}  •  {_OVERLAY_LABELS[overlay]}"

        tb = draw.textbbox((0, 0), display_name, font=title_font)
        sb = draw.textbbox((0, 0), subtitle, font=sub_font)
        pad_x = int(round(18 * us))
        pad_y = int(round(11 * us))
        gap_y = int(round(4 * us))
        box_w = max(tb[2] - tb[0], sb[2] - sb[0]) + pad_x * 2
        box_h = (tb[3] - tb[1]) + (sb[3] - sb[1]) + pad_y * 2 + gap_y

        x0 = margin
        y1 = height - margin
        y0 = y1 - box_h
        x1 = x0 + box_w
        title_right_x = x1 + int(round(18 * us))

        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=max(6, int(round(10 * us))),
            fill=(16, 19, 25, 215),
            outline=(212, 175, 95, 170),
            width=max(1, int(round(1.5 * us))),
        )
        draw.text(
            (x0 + pad_x, y0 + pad_y - tb[1]),
            display_name,
            font=title_font,
            fill=(246, 238, 218, 255),
        )
        draw.text(
            (x0 + pad_x, y0 + pad_y + (tb[3] - tb[1]) + gap_y - sb[1]),
            subtitle,
            font=sub_font,
            fill=(196, 190, 174, 235),
        )

    # 2. Top-right Live Clock & Player Legend Panel
    clock_font = load_font(max(12, int(round(20 * us))), serif=False, bold=True)
    pill_font = load_font(max(8, int(round(10 * us))), serif=False, bold=True)
    name_font = load_font(max(10, int(round(13 * us))), serif=False, bold=False)

    clock_text = f"{_format_clock(t_ms)} / {_format_clock(duration_ms)}"
    mode_text = _OVERLAY_LABELS[overlay]

    cb = draw.textbbox((0, 0), clock_text, font=clock_font)
    mb = draw.textbbox((0, 0), mode_text, font=pill_font)
    clock_h = cb[3] - cb[1]
    pill_pad_x = int(round(8 * us))
    pill_pad_y = int(round(4 * us))
    pill_w = (mb[2] - mb[0]) + pill_pad_x * 2
    pill_h = (mb[3] - mb[1]) + pill_pad_y * 2

    n_players = len(active_pids)
    cols = 2 if n_players > 4 else 1
    rows = math.ceil(n_players / cols) if n_players > 0 else 0
    swatch_d = max(7, int(round(11 * us)))
    col_gap = int(round(16 * us))
    row_h = max(14, int(round(20 * us)))

    short_names = {
        pid: (
            player_names.get(pid, f"P{pid}")
            if len(player_names.get(pid, f"P{pid}")) <= 14
            else player_names.get(pid, f"P{pid}")[:13].rstrip() + "…"
        )
        for pid in active_pids
    }
    max_name_w = max(
        (draw.textbbox((0, 0), short_names[pid], font=name_font)[2] for pid in active_pids),
        default=int(round(60 * us)),
    )
    col_w = swatch_d + int(round(7 * us)) + max_name_w
    legend_w = cols * col_w + (cols - 1) * col_gap

    header_w = (cb[2] - cb[0]) + int(round(14 * us)) + pill_w
    inner_pad_x = int(round(14 * us))
    inner_pad_y = int(round(11 * us))
    divider_gap = int(round(8 * us)) if rows > 0 else 0

    panel_w = max(header_w, legend_w) + inner_pad_x * 2
    panel_h = (
        inner_pad_y * 2
        + max(clock_h, pill_h)
        + (divider_gap + int(round(7 * us)) + rows * row_h if rows > 0 else 0)
    )

    px1 = width - margin
    px0 = px1 - panel_w
    py0 = margin
    py1 = py0 + panel_h

    draw.rounded_rectangle(
        (px0, py0, px1, py1),
        radius=max(6, int(round(10 * us))),
        fill=(16, 19, 25, 212),
        outline=(212, 175, 95, 165),
        width=max(1, int(round(1.5 * us))),
    )

    # Clock text
    hdr_mid_y = py0 + inner_pad_y + max(clock_h, pill_h) / 2.0
    draw.text(
        (px0 + inner_pad_x, int(round(hdr_mid_y - clock_h / 2.0 - cb[1]))),
        clock_text,
        font=clock_font,
        fill=(248, 242, 224, 255),
    )

    # Mode pill
    mx1 = px1 - inner_pad_x
    mx0 = mx1 - pill_w
    my0 = int(round(hdr_mid_y - pill_h / 2.0))
    my1 = my0 + pill_h
    draw.rounded_rectangle(
        (mx0, my0, mx1, my1),
        radius=max(3, pill_h // 2),
        fill=(212, 175, 95, 42),
        outline=(212, 175, 95, 180),
        width=1,
    )
    draw.text(
        (mx0 + pill_pad_x, my0 + pill_pad_y - mb[1]),
        mode_text,
        font=pill_font,
        fill=(236, 206, 132, 245),
    )

    if rows > 0:
        div_y = py0 + inner_pad_y + max(clock_h, pill_h) + int(round(6 * us))
        draw.line(
            ((px0 + inner_pad_x, div_y), (px1 - inner_pad_x, div_y)),
            fill=(212, 175, 95, 70),
            width=1,
        )
        grid_top = div_y + int(round(7 * us))
        for idx, pid in enumerate(active_pids):
            c = idx // rows
            r = idx % rows
            gx = px0 + inner_pad_x + c * (col_w + col_gap)
            gy = grid_top + r * row_h
            resigned = pid in resignations and t_ms >= resignations[pid]
            cr, cg, cb_col = player_color(pid)

            if resigned:
                swatch_fill = (cr // 2, cg // 2, cb_col // 2, 145)
                swatch_outline = (110, 114, 124, 170)
                text_fill = (145, 150, 162, 180)
            else:
                swatch_fill = (cr, cg, cb_col, 245)
                swatch_outline = (245, 242, 232, 200)
                text_fill = (232, 234, 240, 245)

            sy0 = gy + (row_h - swatch_d) // 2
            draw.ellipse(
                (gx, sy0, gx + swatch_d, sy0 + swatch_d),
                fill=swatch_fill,
                outline=swatch_outline,
                width=1,
            )

            label = short_names[pid]
            nb = draw.textbbox((0, 0), label, font=name_font)
            tx = gx + swatch_d + int(round(7 * us))
            ty = int(round(gy + (row_h - (nb[3] - nb[1])) / 2.0 - nb[1]))
            draw.text((tx, ty), label, font=name_font, fill=text_fill)
            if resigned:
                strike_y = int(round(gy + row_h / 2.0))
                draw.line(
                    ((tx, strike_y), (tx + (nb[2] - nb[0]), strike_y)),
                    fill=(195, 110, 110, 200),
                    width=max(1, int(round(1.2 * us))),
                )

    # 3. Bottom Progress Bar
    bar_x0 = title_right_x if show_title_card else margin
    bar_x1 = width - margin
    if bar_x1 - bar_x0 >= int(round(120 * us)):
        bar_h = max(6, int(round(9 * us)))
        bar_y1 = height - margin - int(round(8 * us))
        bar_y0 = bar_y1 - bar_h
        bar_cy = (bar_y0 + bar_y1) / 2.0

        # Subtle backdrop tray for readability over bright terrain or water
        tray_pad_x = int(round(10 * us))
        tray_pad_y = int(round(8 * us))
        draw.rounded_rectangle(
            (bar_x0 - tray_pad_x, bar_y0 - tray_pad_y, bar_x1 + tray_pad_x, bar_y1 + tray_pad_y),
            radius=max(6, int(round(10 * us))),
            fill=(16, 19, 25, 195),
            outline=(212, 175, 95, 120),
            width=1,
        )

        # Track
        draw.rounded_rectangle(
            (bar_x0, bar_y0, bar_x1, bar_y1),
            radius=max(3, bar_h // 2),
            fill=(38, 43, 54, 235),
            outline=(140, 132, 110, 130),
            width=1,
        )

        frac = (t_ms / duration_ms) if duration_ms > 0 else 1.0
        frac = max(0.0, min(1.0, frac))
        fill_x = bar_x0 + (bar_x1 - bar_x0) * frac
        if fill_x > bar_x0 + 2:
            draw.rounded_rectangle(
                (bar_x0, bar_y0, int(round(fill_x)), bar_y1),
                radius=max(3, bar_h // 2),
                fill=(224, 185, 98, 240),
            )

        # Resignation tick marks
        if duration_ms > 0:
            tick_h = max(3, int(round(5 * us)))
            for pid, r_ms in resignations.items():
                rf = max(0.0, min(1.0, r_ms / duration_ms))
                rx = int(round(bar_x0 + (bar_x1 - bar_x0) * rf))
                cr, cg, cb_col = player_color(pid)
                draw.line(
                    ((rx, bar_y0 - tick_h), (rx, bar_y1 + tick_h)),
                    fill=(cr, cg, cb_col, 240),
                    width=max(2, int(round(2 * us))),
                )

        # Playhead dot
        head_r = max(4, int(round(6.5 * us)))
        draw.ellipse(
            (fill_x - head_r, bar_cy - head_r, fill_x + head_r, bar_cy + head_r),
            fill=(252, 244, 222, 255),
            outline=(168, 128, 48, 245),
            width=max(1, int(round(1.5 * us))),
        )

    return hud


def render_playback_frames(
    grid: MapGrid,
    timeline: ReplayTimeline,
    config: PlaybackConfig | None = None,
) -> list[Image.Image]:
    """Render time-lapse playback frames composited over a single t=0 diorama render."""
    cfg = config or PlaybackConfig()
    w = max(320, int(cfg.width))
    h = max(200, int(cfg.height))
    n_frames = max(2, int(cfg.frames))
    overlay = cfg.overlay

    # 1. Render base diorama ONCE (no static title card or P1..P8 pins cluttering live overlay)
    base_rcfg = RenderConfig(
        style="diorama",
        width=w,
        height=h,
        show_title_card=False,
        show_resources=cfg.show_resources,
        show_player_badges=False,
        use_game_assets=cfg.use_game_assets,
        steam_dir=cfg.steam_dir,
        supersample=cfg.supersample,
    )
    base_rgba = render_diorama(grid, base_rcfg).convert("RGBA")

    origin_x, origin_y, half_w, half_h, elev_scale = _compute_iso_transform(grid.size, w, h)

    # 2. Gather players and names
    pid_set: set[int] = set()
    player_names: dict[int, str] = {}
    start_positions: dict[int, list[tuple[float, float]]] = {}
    for ps in grid.player_starts:
        pid_set.add(ps.player_id)
        if ps.name:
            player_names[ps.player_id] = ps.name
        ix = max(0, min(grid.size - 1, int(ps.x)))
        iy = max(0, min(grid.size - 1, int(ps.y)))
        elev = float(grid.elevation[iy, ix])
        sx0 = origin_x + (ps.x - ps.y) * half_w
        sy0 = origin_y + (ps.x + ps.y) * half_h - elev * elev_scale
        start_positions.setdefault(ps.player_id, []).append((sx0, sy0))

    events = sorted(timeline.events, key=lambda e: e.time_ms)
    for ev in events:
        pid_set.add(ev.player_id)
    for pid in timeline.resignations:
        pid_set.add(pid)

    active_pids = sorted(p for p in pid_set if 1 <= p <= 8)
    pid_to_idx = {pid: i for i, pid in enumerate(active_pids)}
    n_players = max(1, len(active_pids))

    player_rgb = np.zeros((n_players, 3), dtype=np.float32)
    for pid, idx in pid_to_idx.items():
        player_rgb[idx] = player_color(pid)

    # 3. Pre-project all spatial events once with NumPy
    n_events = len(events)
    if n_events > 0:
        ev_times = np.array([e.time_ms for e in events], dtype=np.int64)
        ev_pidx = np.array([pid_to_idx.get(e.player_id, -1) for e in events], dtype=np.int32)
        ev_xs = np.array([e.x for e in events], dtype=np.float32)
        ev_ys = np.array([e.y for e in events], dtype=np.float32)
        ix = np.clip(ev_xs.astype(np.int32), 0, grid.size - 1)
        iy = np.clip(ev_ys.astype(np.int32), 0, grid.size - 1)
        elev = grid.elevation[iy, ix]
        ev_sx = origin_x + (ev_xs - ev_ys) * half_w
        ev_sy = origin_y + (ev_xs + ev_ys) * half_h - elev * elev_scale
        ev_is_build = np.array([e.kind == "build" for e in events], dtype=bool)
        ev_is_wall = np.array([e.kind == "wall" for e in events], dtype=bool)
        ev_is_combat = np.array([e.kind in _COMBAT_KINDS for e in events], dtype=bool)
        ev_cell_x = (ev_xs // 1.5).astype(np.int32)
        ev_cell_y = (ev_ys // 1.5).astype(np.int32)
    else:
        ev_times = np.zeros(0, dtype=np.int64)
        ev_pidx = np.zeros(0, dtype=np.int32)
        ev_sx = np.zeros(0, dtype=np.float32)
        ev_sy = np.zeros(0, dtype=np.float32)
        ev_is_build = np.zeros(0, dtype=bool)
        ev_is_wall = np.zeros(0, dtype=bool)
        ev_is_combat = np.zeros(0, dtype=bool)
        ev_cell_x = np.zeros(0, dtype=np.int32)
        ev_cell_y = np.zeros(0, dtype=np.int32)

    # Frame timestamps
    duration_ms = max(0, int(timeline.duration_ms))
    if duration_ms > 0:
        frame_times = np.linspace(0, duration_ms, n_frames, dtype=np.int64)
    else:
        frame_times = np.zeros(n_frames, dtype=np.int64)

    # Heatmap buffers (half resolution float32)
    use_heatmap = overlay in ("heatmap", "both")
    use_dots = overlay in ("dots", "both")

    hw = max(1, w // 2)
    hh = max(1, h // 2)
    territory = np.zeros((n_players, hh, hw), dtype=np.float32)
    activity = np.zeros((n_players, hh, hw), dtype=np.float32)
    # Use ~2.8 sigma kernel radius so Gaussian tails fall off seamlessly without boxy edges
    blur_r = max(10, int(round(hw * 0.028)))
    blur_sigma = max(3.6, blur_r * 0.36)
    kernel = _gaussian_kernel_1d(blur_sigma, blur_r)

    # Wider soft kernel for broad territory footprint
    terr_r = max(14, int(round(hw * 0.036)))
    terr_sigma = max(5.0, terr_r * 0.36)
    terr_kernel = _gaussian_kernel_1d(terr_sigma, terr_r)

    if use_heatmap:
        for pid, positions in start_positions.items():
            idx = pid_to_idx.get(pid)
            if idx is None:
                continue
            for sx0, sy0 in positions:
                hx = max(0, min(hw - 1, int(round(sx0 * 0.5))))
                hy = max(0, min(hh - 1, int(round(sy0 * 0.5))))
                territory[idx, hy, hx] += 18.0

    ev_per_frame = max(1.0, n_events / max(1, n_frames))
    # Compensate for Gaussian spread across the 2D kernel so sparse & dense matches glow vividly
    kernel_gain = 1.0 / max(1e-4, float(kernel.max() ** 2))
    norm_scale = min(3.5, 45.0 / max(12.0, math.sqrt(ev_per_frame * 25.0)))
    max_heat_alpha = 0.52 if overlay == "both" else 0.74

    # Dots buffers
    dot_scale = max(0.6, min(w / 1280.0, h / 832.0))
    struct_r = max(2.5, w / 360.0)
    persistent_structs: dict[tuple[int, int, int], tuple[int, float, float]] = {}
    if use_dots:
        for pid, positions in start_positions.items():
            for ps_i, (sx0, sy0) in enumerate(positions):
                persistent_structs[(pid, -1000 - ps_i, -1000)] = (pid, sx0, sy0)
    active_window_ms = max(25_000, int(duration_ms * 0.085)) if duration_ms > 0 else 25_000

    out_frames: list[Image.Image] = []
    cursor = 0

    for t_val in frame_times:
        t_ms = int(t_val)
        next_cursor = int(np.searchsorted(ev_times, t_ms, side="right")) if n_events > 0 else 0

        # Update heatmap state
        if use_heatmap:
            for pid, idx in pid_to_idx.items():
                resigned = pid in timeline.resignations and t_ms >= timeline.resignations[pid]
                territory[idx] *= 0.90 if resigned else 0.985
                activity[idx] *= 0.50 if resigned else 0.68

            if next_cursor > cursor:
                sl = slice(cursor, next_cursor)
                p_sl = ev_pidx[sl]
                valid = p_sl >= 0
                if valid.any():
                    pv = p_sl[valid]
                    hx = np.clip((ev_sx[sl][valid] * 0.5).astype(np.int32), 0, hw - 1)
                    hy = np.clip((ev_sy[sl][valid] * 0.5).astype(np.int32), 0, hh - 1)
                    is_b = ev_is_build[sl][valid]
                    is_w = ev_is_wall[sl][valid]
                    is_c = ev_is_combat[sl][valid]
                    is_other = ~(is_b | is_w)

                    if is_b.any():
                        np.add.at(territory, (pv[is_b], hy[is_b], hx[is_b]), 2.2 * norm_scale)
                    if is_w.any():
                        np.add.at(territory, (pv[is_w], hy[is_w], hx[is_w]), 1.2 * norm_scale)
                    if is_other.any():
                        act_w = np.where(is_c[is_other], 1.6, 1.0).astype(np.float32) * norm_scale
                        np.add.at(activity, (pv[is_other], hy[is_other], hx[is_other]), act_w)

            # Keep active players' starting bases softly anchored
            for pid, positions in start_positions.items():
                idx = pid_to_idx.get(pid)
                if idx is None or (pid in timeline.resignations and t_ms >= timeline.resignations[pid]):
                    continue
                for sx0, sy0 in positions:
                    hx = max(0, min(hw - 1, int(round(sx0 * 0.5))))
                    hy = max(0, min(hh - 1, int(round(sy0 * 0.5))))
                    territory[idx, hy, hx] += 0.9

        # Update persistent building dots
        if use_dots and next_cursor > cursor:
            for j in range(cursor, next_cursor):
                if ev_is_build[j] or ev_is_wall[j]:
                    ev = events[j]
                    persistent_structs[(ev.player_id, int(ev_cell_x[j]), int(ev_cell_y[j]))] = (
                        ev.player_id,
                        float(ev_sx[j]),
                        float(ev_sy[j]),
                    )

        cursor = next_cursor
        frame = base_rgba.copy()

        # Composite Heatmap
        if use_heatmap and active_pids:
            terr_blur = _separable_gaussian_blur(territory, terr_kernel)
            act_blur = _separable_gaussian_blur(activity, kernel)
            # Soft log-like tone curve so broad territory reads clearly without clipping active cores
            terr_scaled = terr_blur * (kernel_gain * 0.085)
            act_scaled = act_blur * (kernel_gain * 0.145)
            combined_scaled = terr_scaled + act_scaled
            intensity = np.clip(1.0 - np.exp(-combined_scaled), 0.0, 1.0)
            intensity = np.power(intensity, 0.78)
            act_glow = np.clip(1.0 - np.exp(-act_scaled), 0.0, 1.0)

            # Weighted blend of player RGB (vivid saturation for readability over sand & forest)
            w_sum = intensity.sum(axis=0, keepdims=True)  # (1, hh, hw)
            rgb_num = np.tensordot(intensity, player_rgb, axes=([0], [0]))  # (hh, hw, 3)
            rgb = rgb_num / np.maximum(w_sum[0, ..., None], 1e-5)

            # Hot-core shimmer toward warm white where combat/unit activity peaks
            peak_act = act_glow.max(axis=0)[..., None]
            warm_white = np.array([255.0, 248.0, 226.0], dtype=np.float32)
            lift = np.clip((peak_act - 0.35) * 0.55, 0.0, 0.34)
            rgb = rgb * (1.0 - lift) + warm_white * lift

            alpha = np.clip(
                1.0 - np.prod(1.0 - intensity * max_heat_alpha, axis=0),
                0.0,
                max_heat_alpha,
            )
            heat_rgba = np.zeros((hh, hw, 4), dtype=np.uint8)
            heat_rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
            heat_rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
            heat_img = Image.fromarray(heat_rgba, mode="RGBA").resize(
                (w, h), resample=Image.Resampling.BILINEAR
            )
            frame = Image.alpha_composite(frame, heat_img)

        # Composite Dots
        if use_dots and active_pids:
            dots_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ddraw = ImageDraw.Draw(dots_layer)

            # Persistent structure squares/diamonds
            sr = struct_r
            for pid, sx, sy in persistent_structs.values():
                cr, cg, cb_col = player_color(pid)
                resigned = pid in timeline.resignations and t_ms >= timeline.resignations[pid]
                sa = 95 if resigned else 230
                boa = 90 if resigned else 220
                ddraw.rectangle(
                    (sx - sr, sy - sr, sx + sr, sy + sr),
                    fill=(cr, cg, cb_col, sa),
                    outline=(18, 20, 26, boa),
                    width=1,
                )

            # Active sliding-window unit order dots (newest per cell, capped to 220/player)
            if cursor > 0:
                win_start_ms = t_ms - active_window_ms
                start_idx = int(np.searchsorted(ev_times[:cursor], win_start_ms, side="left"))
                per_player_count: dict[int, int] = {}
                seen_cells: set[tuple[int, int, int]] = set()
                selected: list[tuple[int, float, float, float]] = []

                for j in range(cursor - 1, start_idx - 1, -1):
                    if ev_is_build[j] or ev_is_wall[j]:
                        continue
                    ev = events[j]
                    pid = ev.player_id
                    if per_player_count.get(pid, 0) >= 220:
                        continue
                    cell = (pid, int(ev_cell_x[j]), int(ev_cell_y[j]))
                    if cell in seen_cells:
                        continue
                    seen_cells.add(cell)
                    per_player_count[pid] = per_player_count.get(pid, 0) + 1
                    freshness = max(0.0, min(1.0, 1.0 - (t_ms - ev.time_ms) / max(1, active_window_ms)))
                    selected.append((pid, float(ev_sx[j]), float(ev_sy[j]), freshness))

                # Draw oldest first so freshest pulses pop on top
                for pid, sx, sy, freshness in reversed(selected):
                    cr, cg, cb_col = player_color(pid)
                    halo_r = (3.5 + 4.0 * freshness) * dot_scale
                    halo_a = int(round(90 * freshness))
                    if halo_a > 6:
                        ddraw.ellipse(
                            (sx - halo_r, sy - halo_r, sx + halo_r, sy + halo_r),
                            fill=(cr, cg, cb_col, halo_a),
                        )
                    inner_r = (2.0 + 2.5 * freshness) * dot_scale
                    inner_a = int(round(235 * (0.35 + 0.65 * freshness)))
                    ddraw.ellipse(
                        (sx - inner_r, sy - inner_r, sx + inner_r, sy + inner_r),
                        fill=(cr, cg, cb_col, inner_a),
                        outline=(18, 20, 26, int(round(190 * (0.35 + 0.65 * freshness)))),
                        width=1,
                    )
                    if freshness > 0.75:
                        spec_r = max(1.0, inner_r * 0.42)
                        ddraw.ellipse(
                            (sx - spec_r, sy - spec_r, sx + spec_r, sy + spec_r),
                            fill=(255, 252, 240, int(round(230 * (freshness - 0.5) * 2.0))),
                        )

            frame = Image.alpha_composite(frame, dots_layer)

        # Composite HUD
        hud_layer = _render_hud_layer(
            w,
            h,
            map_name=grid.name,
            map_size=grid.size,
            overlay=overlay,
            active_pids=active_pids,
            player_names=player_names,
            resignations=timeline.resignations,
            t_ms=t_ms,
            duration_ms=duration_ms,
            show_title_card=cfg.show_title_card,
        )
        frame = Image.alpha_composite(frame, hud_layer)
        out_frames.append(frame.convert("RGB"))

    return out_frames


def _save_playback_mp4(frames: list[Image.Image], output_path: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "MP4 export requires `ffmpeg` on PATH. Install it (e.g. `brew install ffmpeg`) or use .webp, .gif, or .png."
        )
    raw_w, raw_h = frames[0].size
    w, h = raw_w & ~1, raw_h & ~1
    fps_clamped = max(1, int(fps))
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
        str(fps_clamped),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    last_raw = b""
    for frame in frames:
        rgb = frame.convert("RGB")
        if (raw_w, raw_h) != (w, h):
            rgb = rgb.crop((0, 0, w, h))
        last_raw = rgb.tobytes()
        proc.stdin.write(last_raw)
    # Brief hold on the final frame before looping
    for _ in range(fps_clamped):
        proc.stdin.write(last_raw)
    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {proc.returncode}): {err.decode('utf-8', errors='replace')[-400:]}"
        )


def export_replay_playback(
    path: Path,
    output_path: Path,
    *,
    fmt: PlaybackFormat | None = None,
    config: PlaybackConfig | None = None,
    grid: MapGrid | None = None,
    timeline: ReplayTimeline | None = None,
) -> PlaybackResult:
    """Load an `.aoe2record` replay and export an animated playback time-lapse."""
    cfg = config or PlaybackConfig()
    if cfg.overlay not in PLAYBACK_OVERLAYS:
        raise ValueError(f"Overlay must be one of: {', '.join(PLAYBACK_OVERLAYS)}.")

    resolved_fmt = infer_playback_format(output_path, fmt)
    eff_grid = grid if grid is not None else load_replay_file(path)
    eff_timeline = timeline if timeline is not None else load_replay_timeline(path, map_size=eff_grid.size)

    frames = render_playback_frames(eff_grid, eff_timeline, cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fps = max(1, int(cfg.fps))
    frame_ms = max(40, int(round(1000.0 / fps)))
    final_hold_ms = max(frame_ms * 6, 1200)
    durations = [frame_ms] * (len(frames) - 1) + [final_hold_ms]

    if resolved_fmt == "webp":
        frames[0].save(
            output_path,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            lossless=False,
            quality=88,
            method=4,
        )
    elif resolved_fmt == "gif":
        q_frames = [
            f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
            for f in frames
        ]
        q_frames[0].save(
            output_path,
            format="GIF",
            save_all=True,
            append_images=q_frames[1:],
            duration=durations,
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
            duration=durations,
            loop=0,
            optimize=True,
        )
    else:
        _save_playback_mp4(frames, output_path, fps)

    warnings: list[str] = []
    seen: set[str] = set()
    for w_msg in (*eff_grid.warnings, *eff_timeline.warnings):
        if w_msg not in seen:
            seen.add(w_msg)
            warnings.append(w_msg)

    rw, rh = frames[0].size
    return PlaybackResult(
        output_path=output_path.resolve(),
        name=eff_grid.name,
        format=resolved_fmt,
        overlay=cfg.overlay,
        width=rw,
        height=rh,
        frames=len(frames),
        fps=fps,
        duration_ms=int(eff_timeline.duration_ms),
        events=len(eff_timeline.events),
        resignations={int(k): int(v) for k, v in eff_timeline.resignations.items()},
        warnings=warnings,
    )
