"""3D heightfield diorama mesh builder and glTF (.glb) / USDZ (.usdz) exporters."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from aoe2previewz.export3d.gltf import write_glb
from aoe2previewz.export3d.mesh import DioramaScene, MeshPart, build_diorama_scene
from aoe2previewz.export3d.usdz import write_usdz
from aoe2previewz.models import MapGrid

Export3DFormat = Literal["glb", "usdz"]


def export_map_3d(
    grid: MapGrid,
    output_path: Path,
    *,
    fmt: Export3DFormat | None = None,
    resolution: int = 84,
    include_resources: bool = True,
) -> DioramaScene:
    """Build a 3D diorama scene from a MapGrid and write it as .glb or .usdz."""
    resolved_fmt: Export3DFormat
    if fmt is not None:
        resolved_fmt = fmt
    else:
        suffix = output_path.suffix.lower().lstrip(".")
        resolved_fmt = "usdz" if suffix == "usdz" else "glb"

    scene = build_diorama_scene(
        grid,
        resolution=resolution,
        include_resources=include_resources,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if resolved_fmt == "usdz":
        write_usdz(scene, output_path)
    else:
        write_glb(scene, output_path)
    return scene


__all__ = [
    "DioramaScene",
    "Export3DFormat",
    "MeshPart",
    "build_diorama_scene",
    "export_map_3d",
    "write_glb",
    "write_usdz",
]
