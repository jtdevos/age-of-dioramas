"""Tests for the GPU-lit diorama3d renderer and its no-GPU fallback."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapSize, RenderConfig
from aoe2previewz.render import gpu_available, render_map
from aoe2previewz.render.diorama3d import NO_GPU_ENV
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file
from aoe2previewz.steam import sample_maps_dir

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="no OpenGL 3.3 context on this machine")


def _islands_tiny():
    script = parse_rms_file(sample_maps_dir() / "Islands.rms", seed=7, map_size=MapSize.TINY, players=2)
    return generate_map_from_rms(script, map_size=MapSize.TINY, players=2, seed=7)


def _cfg(**kw) -> RenderConfig:
    return RenderConfig(style="diorama3d", width=640, height=420, **kw)


def test_falls_back_to_2_5d_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NO_GPU_ENV, "1")
    grid = _islands_tiny()
    img = render_map(grid, _cfg())
    assert img.size == (640, 420)
    assert any("diorama3d unavailable" in w for w in grid.warnings)


@needs_gpu
def test_renders_lit_board_at_requested_size() -> None:
    grid = _islands_tiny()
    img = render_map(grid, _cfg())
    assert img.size == (640, 420)
    assert not any("diorama3d unavailable" in w for w in grid.warnings)
    arr = np.asarray(img, dtype=np.float32)
    center = arr[120:300, 200:440]
    # The board (land, water, shadows) has real tonal range, unlike the flat studio backdrop.
    assert center.std() > 20.0
    # Islands has plenty of water: the blue channel should dominate somewhere in the middle.
    assert ((center[..., 2] - center[..., 0]) > 40).mean() > 0.05


@needs_gpu
def test_is_deterministic_and_camera_yaw_changes_the_view() -> None:
    grid = _islands_tiny()
    a = np.asarray(render_map(grid, _cfg()), dtype=np.int16)
    b = np.asarray(render_map(grid, _cfg()), dtype=np.int16)
    c = np.asarray(render_map(grid, _cfg(camera_yaw=135.0)), dtype=np.int16)
    assert np.abs(a - b).mean() < 0.5
    assert np.abs(a - c).mean() > 3.0


def test_cli_render_diorama3d_with_camera_options(tmp_path: Path) -> None:
    """Works on any machine: GPU path where available, 2.5D fallback (with a warning) elsewhere."""
    out_png = tmp_path / "islands_3d.png"
    res = CliRunner().invoke(
        app,
        [
            "render",
            str(sample_maps_dir() / "Islands.rms"),
            "--style",
            "diorama3d",
            "--camera-yaw",
            "30",
            "--camera-pitch",
            "40",
            "--size",
            "tiny",
            "--width",
            "640",
            "--height",
            "420",
            "--output",
            str(out_png),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert out_png.is_file() and out_png.stat().st_size > 5_000
