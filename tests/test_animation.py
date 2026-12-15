"""Tests for seamless looping animated diorama rendering and GIF / APNG / MP4 export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapSize
from aoe2previewz.render.animate import AnimationConfig, export_animated_diorama, render_animated_frames
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def _sample_grid(name: str, seed: int = 42, size: MapSize = MapSize.TINY):
    script = parse_rms_file(FIXTURES_DIR / name, seed=seed, map_size=size, players=4, include_dirs=[])
    return generate_map_from_rms(script, map_size=size, players=4, seed=seed)


def test_render_animated_frames_motion_and_determinism() -> None:
    grid = _sample_grid("Islands.rms", seed=17)
    cfg = AnimationConfig(width=480, height=312, frames=8, fps=12)

    frames_a, _, _ = render_animated_frames(grid, cfg)
    frames_b, _, _ = render_animated_frames(grid, cfg)

    assert len(frames_a) == 8
    assert frames_a[0].size == (480, 312)
    # Deterministic frame-for-frame
    assert np.array_equal(np.asarray(frames_a[0]), np.asarray(frames_b[0]))
    assert np.array_equal(np.asarray(frames_a[4]), np.asarray(frames_b[4]))
    # Genuine motion between frames (water shimmer, tree sway, relic pulse)
    assert np.any(np.asarray(frames_a[0]) != np.asarray(frames_a[4]))


def test_export_animated_gif_and_apng(tmp_path: Path) -> None:
    grid = _sample_grid("Islands.rms", seed=42)
    cfg = AnimationConfig(width=480, height=312, frames=6, fps=10)

    gif_path = tmp_path / "islands.gif"
    gif_res = export_animated_diorama(grid, gif_path, fmt="gif", config=cfg)
    assert gif_res.format == "gif"
    assert gif_res.frames == 6
    assert gif_path.is_file()
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert getattr(im, "is_animated", False)
        assert getattr(im, "n_frames", 1) == 6

    apng_path = tmp_path / "islands.apng"
    apng_res = export_animated_diorama(grid, apng_path, fmt="apng", config=cfg)
    assert apng_res.format == "apng"
    assert apng_path.is_file()
    with Image.open(apng_path) as im:
        assert im.format == "PNG"
        assert getattr(im, "is_animated", False)
        assert getattr(im, "n_frames", 1) == 6


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_animated_mp4(tmp_path: Path) -> None:
    grid = _sample_grid("Arabia.rms", seed=42)
    cfg = AnimationConfig(width=480, height=312, frames=6, fps=12)
    mp4_path = tmp_path / "arabia.mp4"

    res = export_animated_diorama(grid, mp4_path, fmt="mp4", config=cfg)
    assert res.format == "mp4"
    assert mp4_path.is_file()
    assert mp4_path.stat().st_size > 2000


def test_cli_animate_json_contract_and_use_game_assets_fallback(tmp_path: Path) -> None:
    runner = CliRunner()
    out_gif = tmp_path / "arabia.gif"
    res = runner.invoke(
        app,
        [
            "animate",
            str(FIXTURES_DIR / "Arabia.rms"),
            "--format",
            "gif",
            "--frames",
            "6",
            "--fps",
            "10",
            "--width",
            "480",
            "--height",
            "312",
            "--size",
            "tiny",
            "--use-game-assets",
            "--output",
            str(out_gif),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["format"] == "gif"
    assert payload["frames"] == 6
    assert payload["fps"] == 10
    assert Path(payload["output"]).is_file()
