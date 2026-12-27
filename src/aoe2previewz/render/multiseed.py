"""Multi-seed cycling animation renderer and WebP / GIF / APNG / MP4 exporter."""

from __future__ import annotations

import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

from aoe2previewz.formats import load_map_grid
from aoe2previewz.models import MapSize, RenderConfig, RenderStyle
from aoe2previewz.render.palettes import load_font

MultiseedFormat = Literal["webp", "gif", "apng", "mp4"]

DEFAULT_MULTISEED_COUNT = 6
DEFAULT_MULTISEED_DELAY = 1.5
_MP4_FPS = 10


@dataclass(slots=True)
class MultiseedConfig:
    """Configuration for multi-seed cycling preview exports."""

    style: RenderStyle = "diorama"
    width: int = 1280
    height: int = 832
    delay: float = DEFAULT_MULTISEED_DELAY
    show_title_card: bool = True
    show_resources: bool = True
    show_player_badges: bool = True
    camera_yaw: float = 45.0
    camera_pitch: float = 32.0
    use_game_assets: bool = False
    steam_dir: Path | None = None
    supersample: float = 0.0


@dataclass(slots=True)
class MultiseedResult:
    """Metadata returned by export_multiseed."""

    output_path: Path
    format: MultiseedFormat
    style: RenderStyle
    width: int
    height: int
    seeds: list[int]
    delay: float
    frames: int
    warnings: list[str]


def resolve_seed_list(
    base_seed: int,
    count: int = DEFAULT_MULTISEED_COUNT,
    explicit_seeds: list[int] | None = None,
) -> list[int]:
    """Return a deterministic list of distinct seeds for multi-seed cycling."""
    if explicit_seeds is not None:
        cleaned = [int(s) for s in explicit_seeds]
        if len(cleaned) < 2:
            raise ValueError("Explicit seed list must contain at least 2 seeds.")
        return cleaned

    n = int(count)
    if not (2 <= n <= 12):
        raise ValueError("Seed count must be between 2 and 12.")

    seeds: list[int] = [int(base_seed)]
    seen = {seeds[0]}
    rng = random.Random(int(base_seed) + 4242)
    while len(seeds) < n:
        cand = rng.randint(1, 999999)
        if cand not in seen:
            seen.add(cand)
            seeds.append(cand)
    return seeds


def infer_multiseed_format(
    output_path: Path | None,
    fmt: MultiseedFormat | None = None,
) -> MultiseedFormat:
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


def _stamp_seed_badge(
    img: Image.Image,
    seed: int,
    index: int,
    total: int,
    style: RenderStyle,
) -> Image.Image:
    """Overlay a crisp glassmorphic `Seed <N> • i/total` badge onto a frame."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    us = max(0.55, min(w / 1280.0, h / 832.0))

    label = f"Seed {seed}  •  {index}/{total}"
    font = load_font(max(11, int(round(16 * us))), serif=False, bold=True)
    text_w = draw.textlength(label, font=font)
    pad_x = int(round(14 * us))
    bh = max(24, int(round(32 * us)))
    bw = int(round(text_w + 2 * pad_x))

    if style == "infographic":
        # Top-right corner inside the left diorama preview card (opposite ISOMETRIC DIORAMA badge)
        x1 = int(round(w * 0.562))
        y0 = int(round(h * 0.044))
        x0 = x1 - bw
    else:
        margin = max(12, int(round(20 * us)))
        x1 = w - margin
        y0 = margin
        x0 = x1 - bw

    stroke = max(1, int(round(1.5 * us)))
    draw.rounded_rectangle(
        [x0, y0, x1, y0 + bh],
        radius=bh // 2,
        fill=(14, 18, 24, 218),
        outline=(216, 178, 92, 185),
        width=stroke,
    )
    draw.text(
        ((x0 + x1) / 2.0, y0 + bh / 2.0),
        label,
        fill=(246, 242, 232, 255),
        font=font,
        anchor="mm",
    )
    out = Image.alpha_composite(base, overlay)
    return out.convert("RGB")


def render_multiseed_frames(
    map_path: Path,
    *,
    name: str,
    map_size: MapSize,
    players: int,
    seeds: list[int],
    config: MultiseedConfig | None = None,
) -> tuple[list[Image.Image], list[str]]:
    """Render one labeled preview frame per seed with all other parameters fixed."""
    from aoe2previewz.render import render_map

    cfg = config or MultiseedConfig()
    if len(seeds) < 2:
        raise ValueError("Multi-seed rendering requires at least 2 seeds.")

    frames: list[Image.Image] = []
    warnings: list[str] = []
    seen_warnings: set[str] = set()
    total = len(seeds)

    for idx, seed in enumerate(seeds, start=1):
        grid = load_map_grid(
            map_path,
            name=name,
            map_size=map_size,
            players=players,
            seed=int(seed),
            steam_dir=cfg.steam_dir,
        )
        rcfg = RenderConfig(
            style=cfg.style,
            width=cfg.width,
            height=cfg.height,
            show_title_card=cfg.show_title_card,
            show_resources=cfg.show_resources,
            show_player_badges=cfg.show_player_badges,
            camera_yaw=cfg.camera_yaw,
            camera_pitch=cfg.camera_pitch,
            use_game_assets=cfg.use_game_assets,
            steam_dir=cfg.steam_dir,
            supersample=cfg.supersample,
        )
        img = render_map(grid, rcfg)
        for warning in grid.warnings:
            if warning not in seen_warnings:
                seen_warnings.add(warning)
                warnings.append(warning)
        frames.append(_stamp_seed_badge(img, int(seed), idx, total, cfg.style))

    return frames, warnings


def _save_multiseed_mp4(frames: list[Image.Image], output_path: Path, delay: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "MP4 export requires `ffmpeg` on PATH. Install it (e.g. `brew install ffmpeg`) or use .webp, .gif, or .png."
        )
    raw_w, raw_h = frames[0].size
    w, h = raw_w & ~1, raw_h & ~1
    repeats = max(2, int(round(max(0.2, float(delay)) * _MP4_FPS)))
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
        str(_MP4_FPS),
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
        raw = rgb.tobytes()
        for _ in range(repeats):
            proc.stdin.write(raw)
    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {err.decode('utf-8', errors='replace')[-400:]}")


def export_multiseed(
    map_path: Path,
    *,
    name: str,
    map_size: MapSize,
    players: int,
    seeds: list[int],
    output_path: Path,
    fmt: MultiseedFormat | None = None,
    config: MultiseedConfig | None = None,
) -> MultiseedResult:
    """Render and export a looping multi-seed preview as WebP, GIF, APNG, or MP4."""
    cfg = config or MultiseedConfig()
    resolved_fmt = infer_multiseed_format(output_path, fmt)
    frames, warnings = render_multiseed_frames(
        map_path,
        name=name,
        map_size=map_size,
        players=players,
        seeds=seeds,
        config=cfg,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    delay_ms = max(200, int(round(max(0.2, float(cfg.delay)) * 1000.0)))

    if resolved_fmt == "webp":
        frames[0].save(
            output_path,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=delay_ms,
            loop=0,
            quality=88,
            method=4,
        )
    elif resolved_fmt == "gif":
        # Per-frame adaptive palette preserves rich colors across differing seed biomes
        q_frames = [
            f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
            for f in frames
        ]
        q_frames[0].save(
            output_path,
            format="GIF",
            save_all=True,
            append_images=q_frames[1:],
            duration=delay_ms,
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
            duration=delay_ms,
            loop=0,
            optimize=True,
        )
    else:
        _save_multiseed_mp4(frames, output_path, cfg.delay)

    w, h = frames[0].size
    return MultiseedResult(
        output_path=output_path.resolve(),
        format=resolved_fmt,
        style=cfg.style,
        width=w,
        height=h,
        seeds=[int(s) for s in seeds],
        delay=float(cfg.delay),
        frames=len(frames),
        warnings=warnings,
    )
