"""Tests for animated WebP support, multi-seed cycling renders, and --motion CLI integration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.models import MapSize
from aoe2previewz.render.animate import AnimationConfig, export_animated_diorama
from aoe2previewz.render.multiseed import (
    MultiseedConfig,
    export_multiseed,
    infer_multiseed_format,
    resolve_seed_list,
)
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def test_resolve_seed_list_deterministic_and_explicit() -> None:
    a = resolve_seed_list(42, count=6)
    b = resolve_seed_list(42, count=6)
    assert a == b
    assert len(a) == 6
    assert a[0] == 42
    assert len(set(a)) == 6

    explicit = resolve_seed_list(42, explicit_seeds=[10, 20, 30])
    assert explicit == [10, 20, 30]

    assert infer_multiseed_format(Path("out.webp")) == "webp"
    assert infer_multiseed_format(Path("out.gif")) == "gif"
    assert infer_multiseed_format(Path("out.mp4")) == "mp4"
    assert infer_multiseed_format(Path("out.png")) == "apng"
    assert infer_multiseed_format(None) == "webp"


def test_export_animated_diorama_webp(tmp_path: Path) -> None:
    arabia_path = FIXTURES_DIR / "Arabia.rms"
    script = parse_rms_file(arabia_path, seed=42, map_size=MapSize.TINY, players=4)
    grid = generate_map_from_rms(script, map_size=MapSize.TINY, players=4, seed=42)

    out_webp = tmp_path / "living.webp"
    res = export_animated_diorama(
        grid,
        out_webp,
        config=AnimationConfig(width=480, height=312, frames=4, fps=8),
    )
    assert res.format == "webp"
    assert out_webp.is_file()
    with Image.open(out_webp) as im:
        assert im.format == "WEBP"
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 4


def test_export_multiseed_webp_gif_apng_and_mp4(tmp_path: Path) -> None:
    arabia_path = FIXTURES_DIR / "Arabia.rms"
    seeds = [11, 22, 33]
    cfg = MultiseedConfig(style="diorama", width=480, height=312, delay=0.5, supersample=1.0)

    for fname, expected_fmt, expected_pil in [
        ("cycle.webp", "webp", "WEBP"),
        ("cycle.gif", "gif", "GIF"),
        ("cycle.png", "apng", "PNG"),
    ]:
        out_path = tmp_path / fname
        res = export_multiseed(
            arabia_path,
            name="Arabia",
            map_size=MapSize.TINY,
            players=4,
            seeds=seeds,
            output_path=out_path,
            config=cfg,
        )
        assert res.format == expected_fmt
        assert res.frames == 3
        assert res.seeds == seeds
        assert out_path.is_file() and out_path.stat().st_size > 1_000
        with Image.open(out_path) as im:
            assert im.format == expected_pil
            assert getattr(im, "is_animated", False) is True
            assert getattr(im, "n_frames", 1) == 3

    if shutil.which("ffmpeg"):
        out_mp4 = tmp_path / "cycle.mp4"
        res_mp4 = export_multiseed(
            arabia_path,
            name="Arabia",
            map_size=MapSize.TINY,
            players=4,
            seeds=seeds,
            output_path=out_mp4,
            config=cfg,
        )
        assert res_mp4.format == "mp4"
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1_000


def test_export_multiseed_infographic_style(tmp_path: Path) -> None:
    out_webp = tmp_path / "info_cycle.webp"
    res = export_multiseed(
        FIXTURES_DIR / "Islands.rms",
        name="Islands",
        map_size=MapSize.TINY,
        players=4,
        seeds=[101, 202],
        output_path=out_webp,
        config=MultiseedConfig(style="infographic", width=640, height=360, delay=0.8, supersample=1.0),
    )
    assert res.style == "infographic"
    assert res.frames == 2
    assert out_webp.is_file()
    with Image.open(out_webp) as im:
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 2


def test_cli_render_motion_living_and_multiseed(tmp_path: Path) -> None:
    runner = CliRunner()
    arabia = str(FIXTURES_DIR / "Arabia.rms")

    out_living = tmp_path / "arabia_living.webp"
    r1 = runner.invoke(
        app,
        [
            "render", arabia, "--motion", "living",
            "--size", "tiny", "--width", "480", "--height", "312",
            "--output", str(out_living), "--json",
        ],
    )
    assert r1.exit_code == 0, r1.output
    p1 = json.loads(r1.stdout)
    assert p1["motion"] == "living"
    assert p1["format"] == "webp"
    assert out_living.is_file()

    out_ms = tmp_path / "arabia_ms.webp"
    r2 = runner.invoke(
        app,
        [
            "render", arabia, "--motion", "multiseed", "--seed-count", "3",
            "--size", "tiny", "--width", "480", "--height", "312",
            "--output", str(out_ms), "--json",
        ],
    )
    assert r2.exit_code == 0, r2.output
    p2 = json.loads(r2.stdout)
    assert p2["motion"] == "multiseed"
    assert p2["format"] == "webp"
    assert p2["frames"] == 3
    assert len(p2["seeds"]) == 3
    assert out_ms.is_file()

    out_gif = tmp_path / "arabia_ms.gif"
    r3 = runner.invoke(
        app,
        [
            "render", arabia, "--motion", "multiseed", "--seeds", "11,22,33",
            "--size", "tiny", "--width", "480", "--height", "312",
            "--output", str(out_gif), "--json",
        ],
    )
    assert r3.exit_code == 0, r3.output
    p3 = json.loads(r3.stdout)
    assert p3["motion"] == "multiseed"
    assert p3["format"] == "gif"
    assert p3["seeds"] == [11, 22, 33]
    assert out_gif.is_file()
