"""Fancy Rich + Typer CLI for AoE2Previewz."""

from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from aoe2previewz import __version__
from aoe2previewz.export3d import Export3DFormat, export_map_3d
from aoe2previewz.formats import is_replay_file, load_map_grid
from aoe2previewz.knowledge import count_grid_resources, get_map_intel
from aoe2previewz.models import MapSize, RenderConfig, RenderStyle
from aoe2previewz.render import render_map
from aoe2previewz.render.animate import AnimationConfig, AnimationFormat, export_animated_diorama
from aoe2previewz.render.multiseed import (
    DEFAULT_MULTISEED_COUNT,
    DEFAULT_MULTISEED_DELAY,
    MultiseedConfig,
    export_multiseed,
    infer_multiseed_format,
    resolve_seed_list,
)
from aoe2previewz.render.playback import (
    DEFAULT_PLAYBACK_FPS,
    DEFAULT_PLAYBACK_FRAMES,
    PLAYBACK_OVERLAYS,
    PlaybackConfig,
    export_replay_playback,
    infer_playback_format,
)
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file
from aoe2previewz.steam import (
    discover_maps,
    find_aoe2de_installs,
    get_include_dirs,
    include_dirs_for_map,
    is_sample_map,
    resolve_map_query,
)

RENDER_STYLES = ("diorama", "diorama3d", "parchment", "tactical", "infographic")
MOTION_MODES = ("still", "living", "multiseed", "playback")

app = typer.Typer(
    name="aoe2previewz",
    help="Whimsical high-resolution diorama & cartographic preview renderer for AoE2:DE maps.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


@app.command()
def version() -> None:
    """Show AoE2Previewz version."""
    console.print(f"[bold gold1]AoE2Previewz[/bold gold1] v{__version__}")


@app.command()
def detect(
    steam_dir: Optional[Path] = typer.Option(
        None, "--steam-dir", "-d", help="Optional custom AoE2:DE install or RMS folder."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Auto-detect local Age of Empires II: Definitive Edition Steam installations."""
    installs = find_aoe2de_installs(steam_dir)
    maps = discover_maps(steam_dir=steam_dir, include_samples=True)
    official_count = sum(
        1 for m in maps if m.category in ("official", "real_world", "special", "battle_royale")
    )
    sample_count = sum(1 for m in maps if m.category == "sample")

    payload = {
        "installs": [{"path": str(p), "source": src} for p, src in installs],
        "official_maps": official_count,
        "sample_maps": sample_count,
        "total_maps": len(maps),
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    if installs:
        lines = [f"[green]✓[/green] [bold]{src}[/bold]: {p}" for p, src in installs]
        body = "\n".join(lines) + f"\n\nDiscovered [bold cyan]{official_count}[/bold cyan] Steam maps (+ {sample_count} built-in samples)."
    else:
        body = (
            "[yellow]No AoE2:DE Steam installation detected yet.[/yellow]\n"
            "When Steam finishes installing, re-run [bold]aoe2previewz detect[/bold] or pass "
            "[bold]--steam-dir <path>[/bold].\n\n"
            f"Built-in sample maps ready right now: [bold cyan]{sample_count}[/bold cyan]"
        )

    console.print(Panel(body, title="AoE2:DE Install Detection", border_style="gold1"))


@app.command(name="list")
def list_maps(
    steam_dir: Optional[Path] = typer.Option(
        None, "--steam-dir", "-d", help="Optional custom AoE2:DE install or RMS folder."
    ),
    category: Optional[str] = typer.Option(
        None, "--category", "-c", help="Filter by category: official, real_world, custom, sample."
    ),
    search: Optional[str] = typer.Option(
        None, "--search", "-q", help="Filter maps by name substring."
    ),
    include_samples: bool = typer.Option(
        True, "--samples/--no-samples", help="Include built-in sample maps."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON catalog for app integrations."),
) -> None:
    """List discovered AoE2:DE maps."""
    maps = discover_maps(steam_dir=steam_dir, include_samples=include_samples)
    if category:
        maps = [m for m in maps if m.category == category.lower()]
    if search:
        q = search.lower()
        maps = [m for m in maps if q in m.name.lower() or q in m.id]

    if as_json:
        payload = [
            {
                "id": m.id,
                "name": m.name,
                "path": str(m.path),
                "category": m.category,
                "source": m.source,
                "extension": m.extension,
            }
            for m in maps
        ]
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"Discovered AoE2:DE Maps ({len(maps)})", border_style="bright_black")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold white")
    table.add_column("Category", style="gold1")
    table.add_column("Source", style="green")
    table.add_column("File", style="dim")

    for m in maps:
        table.add_row(m.id, m.name, m.category, m.source, m.path.name)

    console.print(table)


@app.command()
def render(
    map_query: str = typer.Argument(..., help="Map ID, name (e.g. arabia), or path to a .rms / .aoe2scenario / .scx / .aoe2record file."),
    style: str = typer.Option("diorama", "--style", "-s", help="Visual style: diorama, diorama3d (GPU), parchment, tactical, or infographic."),
    motion: str = typer.Option("still", "--motion", "-m", help="Output motion mode: still (4K PNG), living (animated water/trees), multiseed (cycles multiple seeds), or playback (animated replay time-lapse)."),
    overlay: str = typer.Option("heatmap", "--overlay", help="Playback overlay mode when --motion playback: heatmap, dots, or both."),
    frames: Optional[int] = typer.Option(None, "--frames", min=4, max=240, help="Number of frames when --motion playback (default 48)."),
    fps: Optional[int] = typer.Option(None, "--fps", min=1, max=30, help="Frames per second when --motion playback (default 8)."),
    seed_count: int = typer.Option(DEFAULT_MULTISEED_COUNT, "--seed-count", min=2, max=12, help="Number of seeds to cycle when --motion multiseed."),
    seeds: Optional[str] = typer.Option(None, "--seeds", help="Optional comma-separated explicit seed list for --motion multiseed (e.g. 10,20,30,40,50)."),
    delay: float = typer.Option(DEFAULT_MULTISEED_DELAY, "--delay", min=0.2, max=10.0, help="Seconds per seed when --motion multiseed."),
    players: int = typer.Option(4, "--players", "-p", min=2, max=8, help="Number of players (2-8)."),
    size: MapSize = typer.Option(MapSize.MEDIUM, "--size", "-z", help="Map size preset."),
    seed: Optional[int] = typer.Option(42, "--seed", help="Deterministic generation seed."),
    random_seed: bool = typer.Option(False, "--random-seed", "-r", help="Pick a fresh random seed."),
    width: Optional[int] = typer.Option(None, "--width", "-W", min=400, max=7680, help="Output image width in px (defaults to 3840)."),
    height: Optional[int] = typer.Option(None, "--height", "-H", min=300, max=7680, help="Output image height in px (defaults to 2160 for infographic, 2496 otherwise)."),
    supersample: float = typer.Option(
        0.0,
        "--supersample",
        min=0.0,
        max=2.5,
        help="Internal supersample multiplier before Lanczos downsampling (0 = auto: 1.5x SSAA + Lanczos, e.g. 6K->4K at 4K; 1.0 = off).",
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output PNG path."),
    steam_dir: Optional[Path] = typer.Option(None, "--steam-dir", "-d", help="Optional AoE2:DE install path."),
    title_card: bool = typer.Option(True, "--title/--no-title", help="Show title plaque & legend."),
    resources: bool = typer.Option(True, "--resources/--no-resources", help="Show gold/stone/berry/relic markers."),
    badges: bool = typer.Option(True, "--badges/--no-badges", help="Show player P1..P8 badges."),
    camera_yaw: float = typer.Option(45.0, "--camera-yaw", help="diorama3d: camera azimuth in degrees (45 = isometric)."),
    camera_pitch: float = typer.Option(32.0, "--camera-pitch", min=5.0, max=89.0, help="diorama3d: camera elevation in degrees."),
    use_game_assets: bool = typer.Option(
        False,
        "--use-game-assets",
        help="Composite local AoE2:DE sprites onto diorama terrain when available (falls back to procedural).",
    ),
    open_after: bool = typer.Option(False, "--open", help="Open rendered preview in macOS Preview."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON render result."),
) -> None:
    """Render a high-resolution stylized preview PNG of an AoE2:DE map."""
    style_norm = style.lower().strip()
    if style_norm not in RENDER_STYLES:
        raise typer.BadParameter(f"Style must be one of: {', '.join(RENDER_STYLES)}.")
    motion_norm = motion.lower().strip()
    if motion_norm not in MOTION_MODES:
        raise typer.BadParameter(f"Motion must be one of: {', '.join(MOTION_MODES)}.")

    effective_seed = random.randint(1, 999999) if (random_seed or seed is None) else seed
    t0 = time.perf_counter()

    try:
        discovered = resolve_map_query(map_query, steam_dir=steam_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if motion_norm == "living":
        effective_width = width if width is not None else 960
        effective_height = height if height is not None else 624
        out_path = output or Path("out") / f"{discovered.id}_living_s{effective_seed}.webp"
        ext = out_path.suffix.lower().lstrip(".")
        resolved_fmt: AnimationFormat = (
            "mp4" if ext == "mp4" else ("apng" if ext in ("apng", "png") else "webp")
        )
        try:
            grid = load_map_grid(
                discovered.path,
                name=discovered.name,
                map_size=size,
                players=players,
                seed=effective_seed,
                steam_dir=steam_dir,
            )
        except ValueError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)
        anim_cfg = AnimationConfig(
            width=effective_width,
            height=effective_height,
            show_title_card=title_card,
            show_resources=resources,
            show_player_badges=badges,
            use_game_assets=use_game_assets,
            steam_dir=steam_dir,
        )
        try:
            anim = export_animated_diorama(grid, out_path, fmt=resolved_fmt, config=anim_cfg)
        except RuntimeError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)
        warnings = list(grid.warnings) + list(anim.warnings)
        if style_norm != "diorama":
            warnings.append(f"Living motion renders the diorama style (ignoring --style {style_norm}).")
        elapsed = round(time.perf_counter() - t0, 2)
        stats = grid.summary_stats()
        result = {
            "map_id": discovered.id,
            "name": discovered.name,
            "style": "diorama",
            "motion": "living",
            "format": anim.format,
            "frames": anim.frames,
            "fps": anim.fps,
            "output": str(anim.output_path),
            "width": anim.width,
            "height": anim.height,
            "elapsed_seconds": elapsed,
            "stats": stats,
            "warnings": warnings,
        }
        if as_json:
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print(
                Panel(
                    f"[bold green]Rendered[/bold green] [bold]{discovered.name}[/bold] "
                    f"([cyan]living[/cyan] {anim.format.upper()}, {anim.frames} frames @ {anim.fps}fps) in [bold]{elapsed}s[/bold]\n"
                    f"Output: [underline]{out_path}[/underline]\n"
                    f"Resolution: {anim.width}×{anim.height}  •  "
                    f"Water: {stats['water_pct']}%  •  Forest: {stats['forest_pct']}%",
                    title="AoE2Previewz",
                    border_style="gold1",
                )
            )
        if open_after:
            subprocess.run(["open", str(out_path)], check=False)
        return

    if motion_norm == "multiseed":
        explicit_seed_list: list[int] | None = None
        if seeds is not None:
            try:
                explicit_seed_list = [int(tok.strip()) for tok in seeds.split(",") if tok.strip()]
            except ValueError as exc:
                raise typer.BadParameter(f"--seeds must be a comma-separated list of integers: {exc}")
            if len(explicit_seed_list) < 2:
                raise typer.BadParameter("--seeds must contain at least 2 seeds.")
        try:
            seed_list = resolve_seed_list(effective_seed, count=seed_count, explicit_seeds=explicit_seed_list)
        except ValueError as exc:
            raise typer.BadParameter(str(exc))

        effective_width = width if width is not None else 1280
        effective_height = height if height is not None else (720 if style_norm == "infographic" else 832)
        out_path = output or Path("out") / f"{discovered.id}_{style_norm}_multiseed_s{effective_seed}.webp"
        ms_fmt = infer_multiseed_format(out_path)
        ms_cfg = MultiseedConfig(
            style=style_norm,  # type: ignore[arg-type]
            width=effective_width,
            height=effective_height,
            delay=delay,
            show_title_card=title_card,
            show_resources=resources,
            show_player_badges=badges,
            camera_yaw=camera_yaw,
            camera_pitch=camera_pitch,
            use_game_assets=use_game_assets,
            steam_dir=steam_dir,
            supersample=supersample,
        )
        try:
            ms_res = export_multiseed(
                discovered.path,
                name=discovered.name,
                map_size=size,
                players=players,
                seeds=seed_list,
                output_path=out_path,
                fmt=ms_fmt,
                config=ms_cfg,
            )
        except RuntimeError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)
        elapsed = round(time.perf_counter() - t0, 2)
        result = {
            "map_id": discovered.id,
            "name": discovered.name,
            "style": ms_res.style,
            "motion": "multiseed",
            "format": ms_res.format,
            "seeds": ms_res.seeds,
            "delay": ms_res.delay,
            "frames": ms_res.frames,
            "output": str(ms_res.output_path),
            "width": ms_res.width,
            "height": ms_res.height,
            "elapsed_seconds": elapsed,
            "warnings": ms_res.warnings,
        }
        if as_json:
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print(
                Panel(
                    f"[bold green]Rendered[/bold green] [bold]{discovered.name}[/bold] "
                    f"([cyan]{style_norm}[/cyan] · multiseed {ms_res.format.upper()}, {ms_res.frames} seeds @ {ms_res.delay}s) in [bold]{elapsed}s[/bold]\n"
                    f"Output: [underline]{out_path}[/underline]\n"
                    f"Seeds: {', '.join(str(s) for s in ms_res.seeds)}",
                    title="AoE2Previewz",
                    border_style="gold1",
                )
            )
        if open_after:
            subprocess.run(["open", str(out_path)], check=False)
        return

    if motion_norm == "playback":
        overlay_norm = overlay.lower().strip()
        if overlay_norm not in PLAYBACK_OVERLAYS:
            raise typer.BadParameter(f"Overlay must be one of: {', '.join(PLAYBACK_OVERLAYS)}.")
        if not is_replay_file(discovered.path):
            console.print(
                "[bold red]Error:[/bold red] --motion playback requires a recorded game file (.aoe2record, .mgz, .mgx)."
            )
            raise typer.Exit(code=1)

        effective_width = width if width is not None else 1280
        effective_height = height if height is not None else 832
        effective_frames = frames if frames is not None else DEFAULT_PLAYBACK_FRAMES
        effective_fps = fps if fps is not None else DEFAULT_PLAYBACK_FPS
        out_path = output or Path("out") / f"{discovered.id}_playback_{overlay_norm}.webp"
        pb_fmt = infer_playback_format(out_path)
        pb_cfg = PlaybackConfig(
            width=effective_width,
            height=effective_height,
            frames=effective_frames,
            fps=effective_fps,
            overlay=overlay_norm,  # type: ignore[arg-type]
            show_title_card=title_card,
            show_resources=resources,
            show_player_badges=badges,
            use_game_assets=use_game_assets,
            steam_dir=steam_dir,
            supersample=supersample,
        )
        try:
            pb_res = export_replay_playback(
                discovered.path,
                out_path,
                fmt=pb_fmt,
                config=pb_cfg,
            )
        except (ValueError, RuntimeError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)

        if style_norm != "diorama":
            pb_res.warnings.append(
                f"Playback motion renders the diorama style (ignoring --style {style_norm})."
            )
        elapsed = round(time.perf_counter() - t0, 2)
        result = {
            "map_id": discovered.id,
            "name": pb_res.name,
            "style": "diorama",
            "motion": "playback",
            "overlay": pb_res.overlay,
            "format": pb_res.format,
            "frames": pb_res.frames,
            "fps": pb_res.fps,
            "duration_seconds": round(pb_res.duration_ms / 1000.0, 2),
            "events": pb_res.events,
            "resignations": {str(k): v for k, v in pb_res.resignations.items()},
            "output": str(pb_res.output_path),
            "width": pb_res.width,
            "height": pb_res.height,
            "elapsed_seconds": elapsed,
            "warnings": pb_res.warnings,
        }
        if as_json:
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print(
                Panel(
                    f"[bold green]Rendered[/bold green] [bold]{pb_res.name}[/bold] "
                    f"([cyan]playback · {pb_res.overlay}[/cyan] {pb_res.format.upper()}, "
                    f"{pb_res.frames} frames @ {pb_res.fps}fps) in [bold]{elapsed}s[/bold]\n"
                    f"Output: [underline]{out_path}[/underline]\n"
                    f"Resolution: {pb_res.width}×{pb_res.height}  •  "
                    f"Duration: {round(pb_res.duration_ms / 1000.0, 1)}s  •  "
                    f"Events: {pb_res.events:,}",
                    title="AoE2Previewz",
                    border_style="gold1",
                )
            )
        if open_after:
            subprocess.run(["open", str(out_path)], check=False)
        return

    effective_width = width if width is not None else 3840
    effective_height = height if height is not None else (2160 if style_norm == "infographic" else 2496)

    try:
        grid = load_map_grid(
            discovered.path,
            name=discovered.name,
            map_size=size,
            players=players,
            seed=effective_seed,
            steam_dir=steam_dir,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    cfg = RenderConfig(
        style=style_norm,  # type: ignore[arg-type]
        width=effective_width,
        height=effective_height,
        show_title_card=title_card,
        show_resources=resources,
        show_player_badges=badges,
        camera_yaw=camera_yaw,
        camera_pitch=camera_pitch,
        use_game_assets=use_game_assets,
        steam_dir=steam_dir,
        supersample=supersample,
    )
    img = render_map(grid, cfg)

    out_path = output or Path("out") / f"{discovered.id}_{style_norm}_s{effective_seed}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # PNG `optimize` costs ~0.5s on diorama3d's smooth depth-of-field gradients for ~10% smaller files.
    img.save(out_path, format="PNG", optimize=(style_norm != "diorama3d"))
    elapsed = round(time.perf_counter() - t0, 2)

    stats = grid.summary_stats()
    result = {
        "map_id": discovered.id,
        "name": discovered.name,
        "style": style_norm,
        "output": str(out_path.resolve()),
        "width": effective_width,
        "height": effective_height,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "warnings": grid.warnings,
    }

    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        console.print(
            Panel(
                f"[bold green]Rendered[/bold green] [bold]{discovered.name}[/bold] "
                f"([cyan]{style_norm}[/cyan]) in [bold]{elapsed}s[/bold]\n"
                f"Output: [underline]{out_path}[/underline]\n"
                f"Water: {stats['water_pct']}%  •  Forest: {stats['forest_pct']}%  •  "
                f"Max Elev: {stats['max_elevation']}  •  Objects: {stats['objects']}",
                title="AoE2Previewz",
                border_style="gold1",
            )
        )

    if open_after:
        subprocess.run(["open", str(out_path)], check=False)


@app.command()
def batch(
    output_dir: Path = typer.Option(Path("out"), "--output-dir", "-o", help="Directory for rendered PNGs."),
    style: str = typer.Option("diorama", "--style", "-s", help="Visual style: diorama, diorama3d (GPU), parchment, tactical, or infographic."),
    motion: str = typer.Option("still", "--motion", "-m", help="Output motion mode: still (4K PNG), living (animated water/trees), or multiseed (cycles multiple seeds)."),
    seed_count: int = typer.Option(DEFAULT_MULTISEED_COUNT, "--seed-count", min=2, max=12, help="Number of seeds to cycle when --motion multiseed."),
    seeds: Optional[str] = typer.Option(None, "--seeds", help="Optional comma-separated explicit seed list for --motion multiseed (e.g. 10,20,30,40,50)."),
    delay: float = typer.Option(DEFAULT_MULTISEED_DELAY, "--delay", min=0.2, max=10.0, help="Seconds per seed when --motion multiseed."),
    players: int = typer.Option(4, "--players", "-p", min=2, max=8),
    size: MapSize = typer.Option(MapSize.MEDIUM, "--size", "-z"),
    seed: int = typer.Option(42, "--seed"),
    width: int = typer.Option(3840, "--width", "-W"),
    height: int = typer.Option(2496, "--height", "-H"),
    steam_dir: Optional[Path] = typer.Option(None, "--steam-dir", "-d"),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Render at most N maps."),
) -> None:
    """Batch-render previews for all discovered AoE2:DE maps."""
    style_norm: RenderStyle = style.lower().strip()  # type: ignore[assignment]
    if style_norm not in RENDER_STYLES:
        raise typer.BadParameter(f"Style must be one of: {', '.join(RENDER_STYLES)}.")

    maps = discover_maps(steam_dir=steam_dir, include_samples=True)
    if limit is not None:
        maps = maps[:limit]

    steam_include_dirs = get_include_dirs(steam_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Rendering map previews...", total=len(maps))
        for m in maps:
            progress.update(task, description=f"Rendering [gold1]{m.name}[/gold1]")
            # Built-in samples use the clean-room virtual includes, never Steam's (see include_dirs_for_map).
            include_dirs = [] if is_sample_map(m.path) else steam_include_dirs
            script = parse_rms_file(m.path, seed=seed, map_size=size, players=players, include_dirs=include_dirs)
            script.name = m.name
            grid = generate_map_from_rms(script, map_size=size, players=players, seed=seed, source_path=str(m.path))
            img = render_map(grid, RenderConfig(style=style_norm, width=width, height=height))
            img.save(output_dir / f"{m.id}_{style_norm}.png", format="PNG", optimize=True)
            progress.advance(task)

    console.print(f"[bold green]✓ Rendered {len(maps)} previews into {output_dir}[/bold green]")


@app.command(name="export3d")
def export3d(
    map_query: str = typer.Argument(..., help="Map ID, name (e.g. arabia), or path to a .rms / .aoe2scenario / .scx / .aoe2record file."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .glb or .usdz path."),
    fmt: Optional[str] = typer.Option(None, "--format", "-f", help="3D format: glb or usdz (defaults to output extension or glb)."),
    players: int = typer.Option(4, "--players", "-p", min=2, max=8, help="Number of players (2-8)."),
    size: MapSize = typer.Option(MapSize.MEDIUM, "--size", "-z", help="Map size preset."),
    seed: Optional[int] = typer.Option(42, "--seed", help="Deterministic generation seed."),
    random_seed: bool = typer.Option(False, "--random-seed", "-r", help="Pick a fresh random seed."),
    resolution: int = typer.Option(84, "--resolution", min=24, max=200, help="Heightfield grid resolution."),
    resources: bool = typer.Option(True, "--resources/--no-resources", help="Include 3D resource and wildlife props."),
    steam_dir: Optional[Path] = typer.Option(None, "--steam-dir", "-d", help="Optional AoE2:DE install path."),
    open_after: bool = typer.Option(False, "--open", help="Open exported 3D mesh in macOS Quick Look / default viewer."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON export result."),
) -> None:
    """Export a 3D heightfield diorama mesh (.glb or .usdz) with cutaway plinth and props."""
    resolved_fmt: Export3DFormat
    if fmt is not None:
        fmt_norm = fmt.lower().strip().lstrip(".")
        if fmt_norm not in ("glb", "usdz"):
            raise typer.BadParameter("Format must be one of: glb, usdz.")
        resolved_fmt = fmt_norm  # type: ignore[assignment]
    elif output is not None and output.suffix.lower() == ".usdz":
        resolved_fmt = "usdz"
    else:
        resolved_fmt = "glb"

    effective_seed = random.randint(1, 999999) if (random_seed or seed is None) else seed
    t0 = time.perf_counter()

    try:
        discovered = resolve_map_query(map_query, steam_dir=steam_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    grid = load_map_grid(
        discovered.path,
        name=discovered.name,
        map_size=size,
        players=players,
        seed=effective_seed,
        steam_dir=steam_dir,
    )

    out_path = output or Path("out") / f"{discovered.id}_s{effective_seed}.{resolved_fmt}"
    scene = export_map_3d(
        grid,
        out_path,
        fmt=resolved_fmt,
        resolution=resolution,
        include_resources=resources,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    stats = grid.summary_stats()
    result = {
        "map_id": discovered.id,
        "name": discovered.name,
        "format": resolved_fmt,
        "output": str(out_path.resolve()),
        "vertices": scene.vertex_count,
        "triangles": scene.triangle_count,
        "props": scene.prop_count,
        "parts": [p.name for p in scene.parts],
        "elapsed_seconds": elapsed,
        "stats": stats,
        "warnings": grid.warnings,
    }

    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        console.print(
            Panel(
                f"[bold green]Exported 3D[/bold green] [bold]{discovered.name}[/bold] "
                f"([cyan]{resolved_fmt.upper()}[/cyan]) in [bold]{elapsed}s[/bold]\n"
                f"Output: [underline]{out_path}[/underline]\n"
                f"Vertices: {scene.vertex_count:,}  •  Triangles: {scene.triangle_count:,}  •  "
                f"3D Props: {scene.prop_count:,}",
                title="AoE2Previewz 3D",
                border_style="gold1",
            )
        )

    if open_after:
        subprocess.run(["open", str(out_path)], check=False)


@app.command(name="animate")
def animate(
    map_query: str = typer.Argument(..., help="Map ID, name (e.g. islands), or path to a .rms file."),
    fmt: Optional[str] = typer.Option(None, "--format", "-f", help="Animation format: gif, apng, or mp4."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .gif, .apng, or .mp4 path."),
    frames: int = typer.Option(24, "--frames", min=4, max=96, help="Number of frames in the seamless loop."),
    fps: int = typer.Option(12, "--fps", min=4, max=30, help="Playback frames per second."),
    players: int = typer.Option(4, "--players", "-p", min=2, max=8, help="Number of players (2-8)."),
    size: MapSize = typer.Option(MapSize.MEDIUM, "--size", "-z", help="Map size preset."),
    seed: Optional[int] = typer.Option(42, "--seed", help="Deterministic generation seed."),
    random_seed: bool = typer.Option(False, "--random-seed", "-r", help="Pick a fresh random seed."),
    width: int = typer.Option(960, "--width", "-W", min=320, max=2560, help="Output video/GIF width in px."),
    height: int = typer.Option(624, "--height", "-H", min=240, max=2560, help="Output video/GIF height in px."),
    title_card: bool = typer.Option(True, "--title/--no-title", help="Show title plaque & legend."),
    resources: bool = typer.Option(True, "--resources/--no-resources", help="Show gold/stone/berry/relic markers."),
    badges: bool = typer.Option(True, "--badges/--no-badges", help="Show player P1..P8 badges."),
    use_game_assets: bool = typer.Option(
        False,
        "--use-game-assets",
        help="Enhance animation with local AoE2:DE sprites when available (falls back cleanly to procedural).",
    ),
    steam_dir: Optional[Path] = typer.Option(None, "--steam-dir", "-d", help="Optional AoE2:DE install path."),
    open_after: bool = typer.Option(False, "--open", help="Open exported animation after rendering."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON animation export result."),
) -> None:
    """Export a seamless looping animated diorama (WebP, GIF, APNG, or MP4)."""
    resolved_fmt: AnimationFormat
    if fmt is not None:
        fmt_norm = fmt.lower().strip().lstrip(".")
        if fmt_norm not in ("webp", "gif", "apng", "mp4"):
            raise typer.BadParameter("Format must be one of: webp, gif, apng, mp4.")
        resolved_fmt = fmt_norm  # type: ignore[assignment]
    elif output is not None:
        ext = output.suffix.lower().lstrip(".")
        if ext == "webp":
            resolved_fmt = "webp"
        elif ext == "mp4":
            resolved_fmt = "mp4"
        elif ext in ("apng", "png"):
            resolved_fmt = "apng"
        else:
            resolved_fmt = "gif"
    else:
        resolved_fmt = "gif"

    effective_seed = random.randint(1, 999999) if (random_seed or seed is None) else seed
    t0 = time.perf_counter()

    try:
        discovered = resolve_map_query(map_query, steam_dir=steam_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    grid = load_map_grid(
        discovered.path,
        name=discovered.name,
        map_size=size,
        players=players,
        seed=effective_seed,
        steam_dir=steam_dir,
    )

    out_path = output or Path("out") / f"{discovered.id}_s{effective_seed}.{resolved_fmt}"
    cfg = AnimationConfig(
        width=width,
        height=height,
        frames=frames,
        fps=fps,
        show_title_card=title_card,
        show_resources=resources,
        show_player_badges=badges,
        use_game_assets=use_game_assets,
        steam_dir=steam_dir,
    )
    try:
        anim = export_animated_diorama(grid, out_path, fmt=resolved_fmt, config=cfg)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    elapsed = round(time.perf_counter() - t0, 2)
    stats = grid.summary_stats()
    result = {
        "map_id": discovered.id,
        "name": discovered.name,
        "format": anim.format,
        "output": str(anim.output_path),
        "width": anim.width,
        "height": anim.height,
        "frames": anim.frames,
        "fps": anim.fps,
        "used_game_assets": anim.used_game_assets,
        "elapsed_seconds": elapsed,
        "stats": stats,
        "warnings": grid.warnings + anim.warnings,
    }

    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        console.print(
            Panel(
                f"[bold green]Animated[/bold green] [bold]{discovered.name}[/bold] "
                f"([cyan]{anim.format.upper()}[/cyan], {anim.frames} frames @ {anim.fps}fps) in [bold]{elapsed}s[/bold]\n"
                f"Output: [underline]{out_path}[/underline]\n"
                f"Resolution: {anim.width}×{anim.height}  •  "
                f"Water: {stats['water_pct']}%  •  Forest: {stats['forest_pct']}%",
                title="AoE2Previewz Animate",
                border_style="gold1",
            )
        )

    if open_after:
        subprocess.run(["open", str(out_path)], check=False)


@app.command(name="info")
def map_info(
    map_query: str = typer.Argument(..., help="Map ID, name (e.g. arabia), or path to a .rms / .aoe2scenario / .scx / .aoe2record file."),
    players: int = typer.Option(4, "--players", "-p", min=2, max=8, help="Number of players (2-8)."),
    size: MapSize = typer.Option(MapSize.MEDIUM, "--size", "-z", help="Map size preset."),
    seed: int = typer.Option(42, "--seed", help="Deterministic generation seed."),
    steam_dir: Optional[Path] = typer.Option(None, "--steam-dir", "-d", help="Optional AoE2:DE install path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON map intelligence payload."),
) -> None:
    """Inspect curated & computed intelligence (archetype, resources, civs, tips) for a map."""
    try:
        discovered = resolve_map_query(map_query, steam_dir=steam_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    try:
        grid = load_map_grid(
            discovered.path,
            name=discovered.name,
            map_size=size,
            players=players,
            seed=seed,
            steam_dir=steam_dir,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)
    intel = get_map_intel(discovered.name, grid=grid, players=players, map_size=size)
    stats = grid.summary_stats()
    resources = count_grid_resources(grid)

    payload = {
        "map_id": discovered.id,
        "name": discovered.name,
        "archetype": intel.archetype,
        "tags": list(intel.tags),
        "summary": intel.summary,
        "is_fallback": intel.is_fallback,
        "mode_label": intel.mode_label,
        "resource_profile": {
            "wood": intel.resource_profile.wood,
            "food": intel.resource_profile.food,
            "gold": intel.resource_profile.gold,
            "stone": intel.resource_profile.stone,
            "water": intel.resource_profile.water,
            "notes": intel.resource_profile.notes,
        },
        "suggested_civs": [{"civ": c.civ, "reason": c.reason} for c in intel.suggested_civs],
        "strategy_tips": list(intel.strategy_tips),
        "stats": stats,
        "resources": resources,
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    civ_lines = "\n".join(f"• [bold]{c.civ}[/bold]: {c.reason}" for c in intel.suggested_civs)
    tip_lines = "\n".join(f"• {t}" for t in intel.strategy_tips)
    body = (
        f"[bold gold1]{discovered.name}[/bold gold1]  ([cyan]{intel.archetype}[/cyan] • {intel.mode_label})\n"
        f"{intel.summary}\n\n"
        f"[bold]Stats:[/bold] Water {stats['water_pct']}% • Forest {stats['forest_pct']}% • "
        f"Gold {resources['gold']} • Stone {resources['stone']} • Relics {resources['relics']}\n\n"
        f"[bold]Suggested Civs:[/bold]\n{civ_lines}\n\n"
        f"[bold]Strategy Notes:[/bold]\n{tip_lines}"
    )
    console.print(Panel(body, title="AoE2Previewz Map Intel", border_style="gold1"))


@app.command(name="serve")
def serve(
    max_grid_cache: int = typer.Option(
        16, "--max-grid-cache", min=0, max=256, help="Maximum cached MapGrid instances in memory."
    ),
    max_scene_cache: int = typer.Option(
        8, "--max-scene-cache", min=0, max=128, help="Maximum cached DioramaScene instances in memory."
    ),
) -> None:
    """Run a persistent JSON-RPC 2.0 stdio server for app integrations."""
    from aoe2previewz.server import serve_stdio

    code = serve_stdio(max_grid_cache=max_grid_cache, max_scene_cache=max_scene_cache)
    if code != 0:
        raise typer.Exit(code=code)
