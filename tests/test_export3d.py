"""Tests for 3D diorama mesh generation and glTF (.glb) / USDZ (.usdz) export."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from aoe2previewz.cli import app
from aoe2previewz.export3d import build_diorama_scene, export_map_3d
from aoe2previewz.models import MapSize
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sample_maps"


def _sample_grid(name: str, seed: int = 42, size: MapSize = MapSize.TINY):
    script = parse_rms_file(FIXTURES_DIR / name, seed=seed, map_size=size, players=4, include_dirs=[])
    return generate_map_from_rms(script, map_size=size, players=4, seed=seed)


def test_build_diorama_scene_geometry_and_determinism() -> None:
    grid = _sample_grid("Islands.rms", seed=17)
    scene_a = build_diorama_scene(grid, resolution=40)
    scene_b = build_diorama_scene(grid, resolution=40)

    part_names = {p.name for p in scene_a.parts}
    assert "Terrain" in part_names
    assert "Water" in part_names
    assert "Props" in part_names
    assert scene_a.vertex_count == scene_b.vertex_count
    assert scene_a.triangle_count == scene_b.triangle_count
    assert scene_a.vertex_count > 1000
    assert scene_a.triangle_count > 1000
    assert scene_a.prop_count > 20
    # Cutaway plinth drops below sea level
    assert scene_a.bounds_min[1] < -0.5


def test_export_glb_valid_binary_gltf_header_and_chunks(tmp_path: Path) -> None:
    grid = _sample_grid("Arabia.rms", seed=42)
    out_glb = tmp_path / "arabia.glb"
    scene = export_map_3d(grid, out_glb, fmt="glb", resolution=36)

    data = out_glb.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(data)

    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A
    gltf_json = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    assert gltf_json["asset"]["version"] == "2.0"
    assert len(gltf_json["meshes"]) == len(scene.parts)
    assert len(gltf_json["materials"]) == len(scene.parts)

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_offset)
    assert bin_type == 0x004E4942
    assert bin_len % 4 == 0
    assert bin_offset + 8 + bin_len == len(data)


def test_export_usdz_64_byte_aligned_package(tmp_path: Path) -> None:
    grid = _sample_grid("Islands.rms", seed=42)
    out_usdz = tmp_path / "islands.usdz"
    export_map_3d(grid, out_usdz, fmt="usdz", resolution=32)

    raw = out_usdz.read_bytes()
    assert raw[:4] == b"PK\x03\x04"

    # Verify 64-byte alignment of embedded diorama.usda payload per USDZ spec
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    data_offset = 30 + name_len + extra_len
    assert data_offset % 64 == 0

    with zipfile.ZipFile(out_usdz, "r") as zf:
        infos = zf.infolist()
        assert len(infos) == 1
        assert infos[0].filename == "diorama.usda"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        usda = zf.read("diorama.usda").decode("utf-8")
        assert usda.startswith("#usda 1.0")
        assert 'def Mesh "Terrain"' in usda
        assert 'def Mesh "Water"' in usda
        assert 'uniform token subdivisionScheme = "none"' in usda
        assert 'UsdPreviewSurface' in usda
        assert 'primvars:displayColor' in usda


def test_cli_export3d_json_contract(tmp_path: Path) -> None:
    runner = CliRunner()
    out_glb = tmp_path / "arabia.glb"
    res = runner.invoke(
        app,
        [
            "export3d",
            str(FIXTURES_DIR / "Arabia.rms"),
            "--size",
            "tiny",
            "--resolution",
            "32",
            "--output",
            str(out_glb),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["format"] == "glb"
    assert Path(payload["output"]).is_file()
    assert payload["vertices"] > 500
    assert payload["triangles"] > 500
    assert "Terrain" in payload["parts"]


def test_arabia_hills_have_broad_gentle_profiles() -> None:
    grid = _sample_grid("Arabia.rms", seed=42, size=MapSize.MEDIUM)
    scene = build_diorama_scene(grid, resolution=84)
    assert scene.height_grid is not None
    assert float(scene.height_grid.max()) < 0.90
    dy = np.abs(np.diff(scene.height_grid, axis=0))
    dx = np.abs(np.diff(scene.height_grid, axis=1))
    assert float(max(dy.max(), dx.max())) < 0.14


def test_islands_shorelines_slope_smoothly_into_seabed() -> None:
    grid = _sample_grid("Islands.rms", seed=42, size=MapSize.MEDIUM)
    scene = build_diorama_scene(grid, resolution=84)
    assert scene.height_grid is not None
    h = scene.height_grid
    # Continuous sloped transition must produce intermediate underwater depths rather than binary cliffs
    intermediate = h[(h > -0.25) & (h < -0.02)]
    assert len(intermediate) > 50
    dy = np.abs(np.diff(h, axis=0))
    dx = np.abs(np.diff(h, axis=1))
    assert float(max(dy.max(), dx.max())) < 0.24
    assert float(np.percentile(dy, 99)) < 0.16
    assert float(np.percentile(dx, 99)) < 0.16
