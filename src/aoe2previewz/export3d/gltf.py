"""Pure-Python binary glTF 2.0 (.glb) writer for DioramaScene."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from aoe2previewz.export3d.mesh import DioramaScene

_GLB_MAGIC = b"glTF"
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_COMPONENT_FLOAT = 5126
_COMPONENT_UNSIGNED_INT = 5125


def _srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] colors to linear RGB as required by glTF 2.0 COLOR_0."""
    c = np.clip(colors.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def _pad4(data: bytearray, pad_byte: int = 0) -> None:
    rem = len(data) % 4
    if rem:
        data.extend(bytes([pad_byte]) * (4 - rem))


def build_glb_bytes(scene: DioramaScene) -> bytes:
    """Serialize a DioramaScene into a spec-compliant binary glTF 2.0 (.glb) payload."""
    bin_buf = bytearray()
    buffer_views: list[dict[str, int]] = []
    accessors: list[dict[str, object]] = []
    materials: list[dict[str, object]] = []
    meshes: list[dict[str, object]] = []
    nodes: list[dict[str, object]] = []

    def append_view(raw: bytes, target: int) -> int:
        _pad4(bin_buf, 0)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        view_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        return view_idx

    for part in scene.parts:
        pos = np.ascontiguousarray(part.positions, dtype="<f4")
        nrm = np.ascontiguousarray(part.normals, dtype="<f4")
        col = np.ascontiguousarray(_srgb_to_linear(part.colors), dtype="<f4")
        idx = np.ascontiguousarray(part.indices.reshape(-1), dtype="<u4")

        pos_bv = append_view(pos.tobytes(), _ARRAY_BUFFER)
        nrm_bv = append_view(nrm.tobytes(), _ARRAY_BUFFER)
        col_bv = append_view(col.tobytes(), _ARRAY_BUFFER)
        idx_bv = append_view(idx.tobytes(), _ELEMENT_ARRAY_BUFFER)

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": _COMPONENT_FLOAT,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [float(v) for v in pos.min(axis=0)],
                "max": [float(v) for v in pos.max(axis=0)],
            }
        )
        nrm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "componentType": _COMPONENT_FLOAT,
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            }
        )
        col_acc = len(accessors)
        accessors.append(
            {
                "bufferView": col_bv,
                "componentType": _COMPONENT_FLOAT,
                "count": int(col.shape[0]),
                "type": "VEC3",
            }
        )
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": _COMPONENT_UNSIGNED_INT,
                "count": int(idx.shape[0]),
                "type": "SCALAR",
            }
        )

        mat_idx = len(materials)
        mat: dict[str, object] = {
            "name": f"{part.name}Material",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, float(part.opacity)],
                "metallicFactor": float(part.metallic),
                "roughnessFactor": float(part.roughness),
            },
            "doubleSided": bool(part.double_sided),
        }
        if part.opacity < 0.999:
            mat["alphaMode"] = "BLEND"
        materials.append(mat)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": part.name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "COLOR_0": col_acc,
                        },
                        "indices": idx_acc,
                        "material": mat_idx,
                    }
                ],
            }
        )
        nodes.append({"name": part.name, "mesh": mesh_idx})

    _pad4(bin_buf, 0)

    gltf_doc = {
        "asset": {
            "version": "2.0",
            "generator": "AoE2Previewz",
        },
        "scene": 0,
        "scenes": [{"name": scene.name, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
    _pad4(json_bytes, 0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", _GLB_MAGIC, _GLB_VERSION, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), _CHUNK_JSON) + bytes(json_bytes)
    bin_chunk = struct.pack("<II", len(bin_buf), _CHUNK_BIN) + bytes(bin_buf)
    return header + json_chunk + bin_chunk


def write_glb(scene: DioramaScene, output_path: Path) -> Path:
    """Write a DioramaScene to disk as a binary glTF 2.0 (.glb) file."""
    output_path.write_bytes(build_glb_bytes(scene))
    return output_path
