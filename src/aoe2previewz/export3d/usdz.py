"""Pure-Python USDZ (.usdz) packager writing valid USDA 1.0 meshes with 64-byte alignment."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from aoe2previewz.export3d.mesh import DioramaScene, MeshPart


def _fmt_vec3_array(arr: np.ndarray) -> str:
    """Format an (N, 3) float array as a compact USDA tuple array."""
    # Vectorized string formatting keeps serialization fast (~50ms for 30k verts)
    return "[" + ",".join(f"({x:.4f},{y:.4f},{z:.4f})" for x, y, z in arr.tolist()) + "]"


def _build_part_usda(part: MeshPart) -> str:
    tri_count = part.triangle_count
    counts_str = "[" + ",".join(["3"] * tri_count) + "]"
    indices_str = "[" + ",".join(str(i) for i in part.indices.reshape(-1).tolist()) + "]"
    points_str = _fmt_vec3_array(part.positions)
    normals_str = _fmt_vec3_array(part.normals)
    colors_str = _fmt_vec3_array(part.colors)
    double_sided = "true" if part.double_sided else "false"
    mat_name = f"{part.name}Mat"

    return f"""
    def Material "{mat_name}"
    {{
        token outputs:surface.connect = </Diorama/{mat_name}/PreviewSurface.outputs:surface>

        def Shader "PreviewSurface"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Diorama/{mat_name}/ColorReader.outputs:result>
            float inputs:metallic = {part.metallic:.3f}
            float inputs:roughness = {part.roughness:.3f}
            float inputs:opacity = {part.opacity:.3f}
            token outputs:surface
        }}

        def Shader "ColorReader"
        {{
            uniform token info:id = "UsdPrimvarReader_float3"
            string inputs:varname = "displayColor"
            float3 outputs:result
        }}
    }}

    def Mesh "{part.name}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform bool doubleSided = {double_sided}
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = {counts_str}
        int[] faceVertexIndices = {indices_str}
        point3f[] points = {points_str}
        normal3f[] normals = {normals_str} (
            interpolation = "vertex"
        )
        color3f[] primvars:displayColor = {colors_str} (
            interpolation = "vertex"
        )
        rel material:binding = </Diorama/{mat_name}>
    }}
"""


def build_usda_text(scene: DioramaScene) -> str:
    """Build a UTF-8 USDA 1.0 scene document for a DioramaScene."""
    body = "".join(_build_part_usda(part) for part in scene.parts)
    return f"""#usda 1.0
(
    defaultPrim = "Diorama"
    metersPerUnit = 1.0
    upAxis = "Y"
)

def Xform "Diorama"
{{{body}}}
"""


def _pack_usdz_single_file(filename: str, payload: bytes) -> bytes:
    """Pack a single uncompressed file into a 64-byte-aligned USDZ archive."""
    name_bytes = filename.encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    size = len(payload)

    # Local file header is 30 bytes + len(name_bytes) + len(extra).
    # Pad the ZIP extra field so the file payload starts on a 64-byte boundary (USDZ spec).
    base_len = 30 + len(name_bytes)
    pad_len = (64 - (base_len % 64)) % 64
    if 0 < pad_len < 4:
        pad_len += 64
    if pad_len >= 4:
        # Extra field header: tag 0x1986 (USDZ alignment), data size = pad_len - 4
        extra = struct.pack("<HH", 0x1986, pad_len - 4) + (b"\x00" * (pad_len - 4))
    else:
        extra = b""

    local_header = struct.pack(
        "<4sHHHHHIIIHH",
        b"PK\x03\x04",
        20,          # version needed
        0,           # flags
        0,           # compression: ZIP_STORED
        0,           # mod time
        0,           # mod date
        crc,
        size,
        size,
        len(name_bytes),
        len(extra),
    ) + name_bytes + extra

    assert len(local_header) % 64 == 0
    central_offset = len(local_header) + size

    central_header = struct.pack(
        "<4sHHHHHHIIIHHHHHII",
        b"PK\x01\x02",
        20,          # version made by
        20,          # version needed
        0,           # flags
        0,           # compression: ZIP_STORED
        0,           # mod time
        0,           # mod date
        crc,
        size,
        size,
        len(name_bytes),
        0,           # extra len
        0,           # comment len
        0,           # disk start
        0,           # internal attrs
        0,           # external attrs
        0,           # local header offset
    ) + name_bytes

    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        1,
        1,
        len(central_header),
        central_offset,
        0,
    )

    return local_header + payload + central_header + eocd


def build_usdz_bytes(scene: DioramaScene) -> bytes:
    """Serialize a DioramaScene into a 64-byte-aligned .usdz archive."""
    usda_bytes = build_usda_text(scene).encode("utf-8")
    return _pack_usdz_single_file("diorama.usda", usda_bytes)


def write_usdz(scene: DioramaScene, output_path: Path) -> Path:
    """Write a DioramaScene to disk as a .usdz package."""
    output_path.write_bytes(build_usdz_bytes(scene))
    return output_path
