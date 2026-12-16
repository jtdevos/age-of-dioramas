"""Pure NumPy 3D diorama mesh generator (heightfield, cutaway plinth, water, props)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

from aoe2previewz.models import MapGrid, ObjectKind, TerrainKind
from aoe2previewz.render.palettes import (
    DIORAMA_TERRAIN_RGB,
    build_palette_lut,
    player_color,
    resize_float_bilinear,
)

SPAN = 10.0
ELEV_SCALE = 0.14

_WATER_IDS = (
    int(TerrainKind.WATER),
    int(TerrainKind.MED_WATER),
    int(TerrainKind.DEEP_WATER),
    int(TerrainKind.SHALLOW),
    int(TerrainKind.MANGROVE_SHALLOW),
)

_FOREST_STYLE_MAP: dict[int, str] = {
    int(TerrainKind.FOREST): "oak",
    int(TerrainKind.PINE_FOREST): "pine",
    int(TerrainKind.PALM_FOREST): "palm",
    int(TerrainKind.JUNGLE): "jungle",
    int(TerrainKind.BAMBOO): "bamboo",
    int(TerrainKind.SNOW_FOREST): "snow",
    int(TerrainKind.ACACIA_FOREST): "palm",
    int(TerrainKind.MANGROVE_SHALLOW): "jungle",
}


@dataclass(slots=True)
class MeshPart:
    """A single material-grouped triangle mesh in right-handed Y-up world space."""

    name: str
    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    colors: np.ndarray  # (N, 3) float32 sRGB in [0, 1]
    indices: np.ndarray  # (M, 3) uint32
    roughness: float = 0.85
    metallic: float = 0.0
    opacity: float = 1.0
    double_sided: bool = False

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])


@dataclass(slots=True)
class DioramaScene:
    """Complete 3D diorama scene ready for glTF or USDZ serialization."""

    name: str
    parts: list[MeshPart]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    prop_count: int = 0
    height_grid: np.ndarray | None = None  # (res, res) float32 terrain Y heights

    @property
    def vertex_count(self) -> int:
        return sum(p.vertex_count for p in self.parts)

    @property
    def triangle_count(self) -> int:
        return sum(p.triangle_count for p in self.parts)


class _MeshBuilder:
    """Accumulates low-poly triangle geometry with flat face normals."""

    def __init__(
        self,
        name: str,
        *,
        roughness: float = 0.85,
        metallic: float = 0.0,
        opacity: float = 1.0,
        double_sided: bool = False,
    ) -> None:
        self.name = name
        self.roughness = roughness
        self.metallic = metallic
        self.opacity = opacity
        self.double_sided = double_sided
        self._positions: list[np.ndarray] = []
        self._normals: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._indices: list[np.ndarray] = []
        self._v_offset = 0

    def add_mesh(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        colors: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        if positions.shape[0] == 0 or indices.shape[0] == 0:
            return
        self._positions.append(positions.astype(np.float32, copy=False))
        self._normals.append(normals.astype(np.float32, copy=False))
        self._colors.append(np.clip(colors, 0.0, 1.0).astype(np.float32, copy=False))
        self._indices.append(indices.astype(np.uint32, copy=False) + np.uint32(self._v_offset))
        self._v_offset += int(positions.shape[0])

    def add_flat_triangles(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        rgb: tuple[float, float, float],
    ) -> None:
        """Add unshared flat-shaded triangles from local vertices and index triplets."""
        tri_verts = verts[tris]  # (T, 3, 3)
        e1 = tri_verts[:, 1] - tri_verts[:, 0]
        e2 = tri_verts[:, 2] - tri_verts[:, 0]
        fn = np.cross(e1, e2)
        lens = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(lens > 1e-8, fn / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        t_count = tri_verts.shape[0]
        pos = tri_verts.reshape(-1, 3).astype(np.float32)
        nrm = np.repeat(fn, 3, axis=0).astype(np.float32)
        col = np.tile(np.array(rgb, dtype=np.float32), (t_count * 3, 1))
        idx = np.arange(t_count * 3, dtype=np.uint32).reshape(-1, 3)
        self.add_mesh(pos, nrm, col, idx)

    def add_box(
        self,
        cx: float,
        y0: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        rgb: tuple[float, float, float],
        *,
        yaw: float = 0.0,
    ) -> None:
        hx, hz = sx * 0.5, sz * 0.5
        local = np.array(
            [
                [-hx, 0.0, -hz],
                [hx, 0.0, -hz],
                [hx, 0.0, hz],
                [-hx, 0.0, hz],
                [-hx, sy, -hz],
                [hx, sy, -hz],
                [hx, sy, hz],
                [-hx, sy, hz],
            ],
            dtype=np.float32,
        )
        if abs(yaw) > 1e-4:
            c, s = math.cos(yaw), math.sin(yaw)
            rx = local[:, 0] * c - local[:, 2] * s
            rz = local[:, 0] * s + local[:, 2] * c
            local[:, 0], local[:, 2] = rx, rz
        local[:, 0] += cx
        local[:, 1] += y0
        local[:, 2] += cz
        tris = np.array(
            [
                [0, 1, 2], [0, 2, 3],  # bottom
                [4, 6, 5], [4, 7, 6],  # top
                [0, 4, 5], [0, 5, 1],  # -z
                [1, 5, 6], [1, 6, 2],  # +x
                [2, 6, 7], [2, 7, 3],  # +z
                [3, 7, 4], [3, 4, 0],  # -x
            ],
            dtype=np.uint32,
        )
        self.add_flat_triangles(local, tris, rgb)

    def add_pyramid(
        self,
        cx: float,
        y0: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        rgb: tuple[float, float, float],
        *,
        yaw: float = 0.0,
    ) -> None:
        hx, hz = sx * 0.5, sz * 0.5
        local = np.array(
            [
                [-hx, 0.0, -hz],
                [hx, 0.0, -hz],
                [hx, 0.0, hz],
                [-hx, 0.0, hz],
                [0.0, sy, 0.0],
            ],
            dtype=np.float32,
        )
        if abs(yaw) > 1e-4:
            c, s = math.cos(yaw), math.sin(yaw)
            rx = local[:, 0] * c - local[:, 2] * s
            rz = local[:, 0] * s + local[:, 2] * c
            local[:, 0], local[:, 2] = rx, rz
        local[:, 0] += cx
        local[:, 1] += y0
        local[:, 2] += cz
        tris = np.array(
            [
                [0, 1, 2], [0, 2, 3],
                [0, 4, 1],
                [1, 4, 2],
                [2, 4, 3],
                [3, 4, 0],
            ],
            dtype=np.uint32,
        )
        self.add_flat_triangles(local, tris, rgb)

    def add_cone(
        self,
        cx: float,
        y0: float,
        cz: float,
        radius: float,
        height: float,
        rgb: tuple[float, float, float],
        *,
        sides: int = 6,
    ) -> None:
        angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
        verts = np.zeros((sides + 2, 3), dtype=np.float32)
        verts[:sides, 0] = cx + np.cos(angles) * radius
        verts[:sides, 1] = y0
        verts[:sides, 2] = cz + np.sin(angles) * radius
        verts[sides] = [cx, y0 + height, cz]  # apex
        verts[sides + 1] = [cx, y0, cz]  # base center
        tris: list[list[int]] = []
        for i in range(sides):
            nxt = (i + 1) % sides
            tris.append([i, sides, nxt])
            tris.append([i, nxt, sides + 1])
        self.add_flat_triangles(verts, np.array(tris, dtype=np.uint32), rgb)

    def add_octahedron(
        self,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        rgb: tuple[float, float, float],
    ) -> None:
        verts = np.array(
            [
                [cx, cy + ry, cz],
                [cx + rx, cy, cz],
                [cx, cy, cz + rz],
                [cx - rx, cy, cz],
                [cx, cy, cz - rz],
                [cx, cy - ry, cz],
            ],
            dtype=np.float32,
        )
        tris = np.array(
            [
                [0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4],
                [5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1],
            ],
            dtype=np.uint32,
        )
        self.add_flat_triangles(verts, tris, rgb)

    def build(self) -> MeshPart | None:
        if not self._positions:
            return None
        return MeshPart(
            name=self.name,
            positions=np.concatenate(self._positions, axis=0),
            normals=np.concatenate(self._normals, axis=0),
            colors=np.concatenate(self._colors, axis=0),
            indices=np.concatenate(self._indices, axis=0),
            roughness=self.roughness,
            metallic=self.metallic,
            opacity=self.opacity,
            double_sided=self.double_sided,
        )


def _rgb255(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur with edge clamping (supports 2D and HxWxC arrays)."""
    if sigma <= 0.05:
        return arr.astype(np.float32, copy=False)
    radius = max(1, int(math.ceil(sigma * 2.5)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    kernel /= kernel.sum()

    src = arr.astype(np.float32, copy=False)
    pad_cfg = ((radius, radius), (radius, radius)) + (() if src.ndim == 2 else ((0, 0),))
    padded = np.pad(src, pad_cfg, mode="edge")

    h, w = src.shape[:2]
    horiz = np.zeros((h + 2 * radius, w) + src.shape[2:], dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        horiz += float(weight) * padded[:, k_idx : k_idx + w]

    out = np.zeros_like(src, dtype=np.float32)
    for k_idx, weight in enumerate(kernel):
        out += float(weight) * horiz[k_idx : k_idx + h, :]
    return out


def sample_height_grid(height_grid: np.ndarray, tx: float, ty: float, grid_size: int) -> float:
    """Bilinearly sample a (res, res) heightfield at floating tile coordinates (tx, ty)."""
    res_y, res_x = height_grid.shape
    fx = float(np.clip(tx / float(grid_size), 0.0, 1.0)) * float(res_x - 1)
    fy = float(np.clip(ty / float(grid_size), 0.0, 1.0)) * float(res_y - 1)
    ix0 = int(math.floor(fx))
    iy0 = int(math.floor(fy))
    ix1 = min(ix0 + 1, res_x - 1)
    iy1 = min(iy0 + 1, res_y - 1)
    dx = fx - ix0
    dy = fy - iy0
    top = float(height_grid[iy0, ix0]) * (1.0 - dx) + float(height_grid[iy0, ix1]) * dx
    bot = float(height_grid[iy1, ix0]) * (1.0 - dx) + float(height_grid[iy1, ix1]) * dx
    return top * (1.0 - dy) + bot * dy


def _compute_grid_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted per-vertex normals in pure NumPy."""
    normals = np.zeros_like(positions, dtype=np.float32)
    v0 = positions[indices[:, 0]]
    v1 = positions[indices[:, 1]]
    v2 = positions[indices[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, indices[:, 0], fn)
    np.add.at(normals, indices[:, 1], fn)
    np.add.at(normals, indices[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(lens > 1e-8, normals / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))


def _build_terrain_and_plinth(
    grid: MapGrid,
    res: int,
    span: float,
    elev_scale: float,
    plinth_bottom: float,
    terrain_builder: _MeshBuilder,
    water_builder: _MeshBuilder,
) -> tuple[np.ndarray, np.ndarray]:
    """Build heightfield terrain, translucent water surface, and 4-sided cutaway plinth."""
    lut = build_palette_lut(DIORAMA_TERRAIN_RGB) / 255.0
    t_img = Image.fromarray(grid.terrain, mode="L").resize((res, res), resample=Image.Resampling.NEAREST)
    t_res = np.asarray(t_img, dtype=np.uint8)
    e_res = resize_float_bilinear(grid.elevation, res)

    water_mask = np.isin(t_res, _WATER_IDS)
    deep_mask = np.isin(t_res, [int(TerrainKind.MED_WATER), int(TerrainKind.DEEP_WATER)])
    shallow_mask = np.isin(t_res, [int(TerrainKind.SHALLOW), int(TerrainKind.MANGROVE_SHALLOW)])

    # Continuous shoreline & seabed fields at source resolution so coasts slope cleanly into the seabed
    src_water = np.isin(grid.terrain, _WATER_IDS)
    src_deep = np.isin(grid.terrain, [int(TerrainKind.MED_WATER), int(TerrainKind.DEEP_WATER)])
    src_shallow = np.isin(grid.terrain, [int(TerrainKind.SHALLOW), int(TerrainKind.MANGROVE_SHALLOW)])
    src_land_f = (~src_water).astype(np.float32)
    src_seabed = np.where(src_deep, -0.44, np.where(src_shallow, -0.16, np.where(src_water, -0.30, 0.0))).astype(np.float32)

    coast_sigma = max(1.15, res * 0.019)
    hill_sigma = max(1.2, res * 0.020)
    land_smooth = _gaussian_blur_2d(resize_float_bilinear(src_land_f, res), coast_sigma)
    seabed_smooth = _gaussian_blur_2d(resize_float_bilinear(src_seabed, res), coast_sigma)
    e_smooth = _gaussian_blur_2d(e_res, hill_sigma)

    # Broad, natural hills tapering gently down toward beaches; smoothstep transition across y=0 into seabed
    coast_taper = np.clip((land_smooth - 0.35) / 0.45, 0.0, 1.0)
    shore_shelf = np.clip((land_smooth - 0.46) / 0.26, 0.0, 1.0) * 0.025
    y_land = np.maximum(e_smooth * elev_scale * coast_taper, shore_shelf)
    water_t = np.clip((0.72 - land_smooth) / 0.56, 0.0, 1.0)
    sea_blend = water_t * water_t * (3.0 - 2.0 * water_t)
    y_terrain = (y_land * (1.0 - sea_blend) + seabed_smooth * sea_blend).astype(np.float32)

    # Land-only normalized color blur prevents water pixels from bleeding onto beaches,
    # while wet sandy edges transition smoothly into the sandy-teal seabed below water.
    raw_colors = lut[t_res].astype(np.float32)
    land_f = (~water_mask).astype(np.float32)
    color_sigma = max(0.95, res * 0.014)
    land_weight = _gaussian_blur_2d(land_f, color_sigma)
    land_col_blur = _gaussian_blur_2d(raw_colors * land_f[..., None], color_sigma)
    beach_rgb = np.array([0.86, 0.78, 0.58], dtype=np.float32)
    smooth_land_col = np.where(
        land_weight[..., None] > 0.02,
        land_col_blur / np.maximum(land_weight[..., None], 0.02),
        beach_rgb,
    )
    shore_tint_t = np.clip((0.68 - land_smooth) / 0.35, 0.0, 1.0) * 0.45
    colors = smooth_land_col * (1.0 - shore_tint_t[..., None]) + beach_rgb * shore_tint_t[..., None]
    seabed_rgb = np.array([0.24, 0.42, 0.48], dtype=np.float32)
    depth_t = np.clip(-y_terrain / 0.34, 0.0, 1.0)
    colors = colors * (1.0 - depth_t[..., None]) + seabed_rgb * depth_t[..., None]

    # Subtle deterministic tactile grain
    np_rng = np.random.default_rng(grid.seed + 31337)
    grain = (np_rng.random((res, res), dtype=np.float32) - 0.5) * 0.04
    colors = np.clip(colors + grain[..., None], 0.0, 1.0)

    half_span = span * 0.5
    coords = np.linspace(-half_span, half_span, res, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)

    pos = np.stack([xx, y_terrain, zz], axis=-1).reshape(-1, 3)
    col = colors.reshape(-1, 3)

    # Vectorized grid triangulation (res-1) x (res-1) x 2 triangles
    iy, ix = np.meshgrid(np.arange(res - 1, dtype=np.uint32), np.arange(res - 1, dtype=np.uint32), indexing="ij")
    v00 = iy * res + ix
    v10 = v00 + 1
    v01 = v00 + res
    v11 = v01 + 1
    tris_a = np.stack([v00, v01, v10], axis=-1).reshape(-1, 3)
    tris_b = np.stack([v10, v01, v11], axis=-1).reshape(-1, 3)
    tris = np.concatenate([tris_a, tris_b], axis=0)

    normals = _compute_grid_normals(pos, tris)
    terrain_builder.add_mesh(pos, normals, col, tris)

    # Translucent water surface mesh over submerged/coastal quads
    submerged = water_mask | (y_terrain < 0.025)
    if submerged.any():
        water_quad = (
            submerged[:-1, :-1]
            | submerged[:-1, 1:]
            | submerged[1:, :-1]
            | submerged[1:, 1:]
        )
        wy = (np.sin(xx * 2.8 + zz * 1.9) * 0.012 + np.cos(xx * 1.7 - zz * 2.5) * 0.008).astype(np.float32)
        w_pos = np.stack([xx, wy, zz], axis=-1).reshape(-1, 3)
        w_col = np.where(
            deep_mask[..., None],
            np.array([0.08, 0.34, 0.56], dtype=np.float32),
            np.where(
                shallow_mask[..., None],
                np.array([0.24, 0.62, 0.72], dtype=np.float32),
                np.array([0.13, 0.47, 0.68], dtype=np.float32),
            ),
        ).reshape(-1, 3)

        wq_flat = water_quad.reshape(-1)
        w_tris = np.concatenate([tris_a[wq_flat], tris_b[wq_flat]], axis=0)
        if w_tris.shape[0] > 0:
            w_normals = _compute_grid_normals(w_pos, w_tris)
            water_builder.add_mesh(w_pos, w_normals, w_col, w_tris)

    # 4-sided solid layered cutaway plinth (topsoil + bedrock + water cutaway wall)
    topsoil_col = (0.48, 0.37, 0.26)
    bedrock_col = (0.31, 0.28, 0.26)
    water_cut_col = (0.12, 0.42, 0.60)

    edges: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        # (xs, zs, y_tops, is_water) ordered so outward normal faces away from center
        (coords, np.full(res, half_span, dtype=np.float32), y_terrain[-1, :], water_mask[-1, :]),       # +Z front
        (np.full(res, half_span, dtype=np.float32), coords[::-1], y_terrain[::-1, -1], water_mask[::-1, -1]),  # +X right
        (coords[::-1], np.full(res, -half_span, dtype=np.float32), y_terrain[0, ::-1], water_mask[0, ::-1]),   # -Z back
        (np.full(res, -half_span, dtype=np.float32), coords, y_terrain[:, 0], water_mask[:, 0]),        # -X left
    ]

    for xs, zs, y_tops, is_w in edges:
        for i in range(res - 1):
            x0, z0, yt0 = float(xs[i]), float(zs[i]), float(y_tops[i])
            x1, z1, yt1 = float(xs[i + 1]), float(zs[i + 1]), float(y_tops[i + 1])
            ym0 = plinth_bottom + (yt0 - plinth_bottom) * 0.62
            ym1 = plinth_bottom + (yt1 - plinth_bottom) * 0.62

            # Topsoil / upper earth stratum
            v_top = np.array(
                [[x0, yt0, z0], [x0, ym0, z0], [x1, ym1, z1], [x1, yt1, z1]],
                dtype=np.float32,
            )
            terrain_builder.add_flat_triangles(v_top, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32), topsoil_col)

            # Lower stone bedrock stratum
            v_bot = np.array(
                [[x0, ym0, z0], [x0, plinth_bottom, z0], [x1, plinth_bottom, z1], [x1, ym1, z1]],
                dtype=np.float32,
            )
            terrain_builder.add_flat_triangles(v_bot, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32), bedrock_col)

            # Translucent water cross-section above seabed
            if bool(is_w[i]) or bool(is_w[i + 1]) or yt0 < -0.01 or yt1 < -0.01:
                v_wat = np.array(
                    [[x0, 0.0, z0], [x0, min(0.0, yt0), z0], [x1, min(0.0, yt1), z1], [x1, 0.0, z1]],
                    dtype=np.float32,
                )
                water_builder.add_flat_triangles(v_wat, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32), water_cut_col)

    # Solid bottom cap so the diorama slab is watertight when orbited from underneath
    bottom_verts = np.array(
        [
            [-half_span, plinth_bottom, -half_span],
            [half_span, plinth_bottom, -half_span],
            [half_span, plinth_bottom, half_span],
            [-half_span, plinth_bottom, half_span],
        ],
        dtype=np.float32,
    )
    terrain_builder.add_flat_triangles(
        bottom_verts,
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
        (0.18, 0.17, 0.16),
    )

    return t_res, y_terrain


def _add_3d_tree(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    style: str,
    unit: float,
    rng: random.Random,
) -> None:
    scale = unit * rng.uniform(0.88, 1.18)
    trunk_h = scale * 0.95
    if style in ("pine", "snow"):
        builder.add_box(wx, wy, wz, scale * 0.22, trunk_h * 0.7, scale * 0.22, (0.32, 0.22, 0.14))
        col_lo = (0.76, 0.85, 0.88) if style == "snow" else (0.14, 0.36, 0.20)
        col_hi = (0.94, 0.97, 0.99) if style == "snow" else (0.24, 0.50, 0.27)
        builder.add_cone(wx, wy + trunk_h * 0.45, wz, scale * 0.72, scale * 1.45, col_lo, sides=6)
        builder.add_cone(wx, wy + trunk_h * 1.1, wz, scale * 0.52, scale * 1.15, col_hi, sides=6)
    elif style == "palm":
        builder.add_box(wx, wy, wz, scale * 0.20, scale * 1.65, scale * 0.20, (0.48, 0.35, 0.21))
        builder.add_cone(wx, wy + scale * 1.45, wz, scale * 0.85, scale * 0.52, (0.30, 0.56, 0.23), sides=5)
    elif style == "bamboo":
        builder.add_box(wx, wy, wz, scale * 0.24, scale * 1.75, scale * 0.24, (0.38, 0.62, 0.25))
        builder.add_octahedron(wx, wy + scale * 1.8, wz, scale * 0.52, scale * 0.45, scale * 0.52, (0.48, 0.72, 0.29))
    else:
        builder.add_box(wx, wy, wz, scale * 0.24, trunk_h, scale * 0.24, (0.34, 0.24, 0.15))
        canopy = (0.21, 0.48, 0.20) if style == "jungle" else (0.28, 0.53, 0.21)
        builder.add_octahedron(wx, wy + trunk_h + scale * 0.52, wz, scale * 0.72, scale * 0.72, scale * 0.72, canopy)


def _add_3d_town_center(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    unit: float,
    p_rgb: tuple[float, float, float],
) -> None:
    s = unit * 2.1
    # Stone courtyard base
    builder.add_box(wx, wy, wz, s * 1.15, s * 0.14, s * 1.15, (0.74, 0.71, 0.64))
    # Main plaster walls
    builder.add_box(wx, wy + s * 0.14, wz, s * 0.82, s * 0.62, s * 0.82, (0.89, 0.84, 0.75))
    # Player-colored pitched roof
    builder.add_pyramid(wx, wy + s * 0.76, wz, s * 0.96, s * 0.58, s * 0.96, p_rgb)
    # Flagpole + pennant
    builder.add_box(wx, wy + s * 1.25, wz, s * 0.06, s * 0.55, s * 0.06, (0.94, 0.92, 0.86))
    builder.add_box(wx + s * 0.18, wy + s * 1.62, wz, s * 0.34, s * 0.16, s * 0.05, p_rgb)


def _add_3d_castle(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    unit: float,
    p_rgb: tuple[float, float, float],
) -> None:
    s = unit * 2.45
    stone = (0.76, 0.74, 0.69)
    stone_hi = (0.84, 0.82, 0.77)
    builder.add_box(wx, wy, wz, s * 1.2, s * 0.14, s * 1.2, (0.65, 0.63, 0.58))
    builder.add_box(wx, wy + s * 0.14, wz, s * 0.92, s * 0.78, s * 0.92, stone)
    # 4 corner turrets
    off = s * 0.42
    for dx in (-off, off):
        for dz in (-off, off):
            builder.add_box(wx + dx, wy + s * 0.14, wz + dz, s * 0.26, s * 1.08, s * 0.26, stone_hi)
            builder.add_box(wx + dx, wy + s * 1.22, wz + dz, s * 0.32, s * 0.10, s * 0.32, stone)
    # Central citadel roof + banner
    builder.add_pyramid(wx, wy + s * 0.92, wz, s * 0.54, s * 0.62, s * 0.54, p_rgb)
    builder.add_box(wx, wy + s * 1.48, wz, s * 0.06, s * 0.52, s * 0.06, (0.94, 0.92, 0.86))
    builder.add_box(wx + s * 0.18, wy + s * 1.82, wz, s * 0.34, s * 0.16, s * 0.05, p_rgb)


def _add_3d_watch_tower(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    unit: float,
    p_rgb: tuple[float, float, float],
) -> None:
    s = unit * 1.2
    builder.add_box(wx, wy, wz, s * 0.62, s * 1.65, s * 0.62, (0.78, 0.76, 0.71))
    builder.add_box(wx, wy + s * 1.65, wz, s * 0.82, s * 0.26, s * 0.82, (0.68, 0.66, 0.60))
    builder.add_pyramid(wx, wy + s * 1.91, wz, s * 0.86, s * 0.62, s * 0.86, p_rgb)


def _add_3d_house(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    unit: float,
    p_rgb: tuple[float, float, float],
) -> None:
    s = unit * 1.25
    roof = (
        0.55 * 0.72 + 0.45 * p_rgb[0],
        0.55 * 0.38 + 0.45 * p_rgb[1],
        0.55 * 0.29 + 0.45 * p_rgb[2],
    )
    builder.add_box(wx, wy, wz, s * 0.82, s * 0.56, s * 0.82, (0.90, 0.85, 0.76))
    builder.add_pyramid(wx, wy + s * 0.56, wz, s * 0.96, s * 0.52, s * 0.96, roof)


def _add_3d_mill(
    builder: _MeshBuilder,
    wx: float,
    wy: float,
    wz: float,
    unit: float,
    p_rgb: tuple[float, float, float],
) -> None:
    s = unit * 1.4
    builder.add_box(wx, wy, wz, s * 0.72, s * 0.95, s * 0.72, (0.86, 0.82, 0.74))
    builder.add_cone(wx, wy + s * 0.95, wz, s * 0.48, s * 0.55, p_rgb, sides=6)
    # 4-blade windmill cross on +Z face
    builder.add_box(wx, wy + s * 0.68, wz + s * 0.42, s * 1.25, s * 0.14, s * 0.06, (0.94, 0.90, 0.80))
    builder.add_box(wx, wy + s * 0.20, wz + s * 0.42, s * 0.14, s * 1.15, s * 0.06, (0.94, 0.90, 0.80))


def build_diorama_scene(
    grid: MapGrid,
    *,
    resolution: int = 84,
    include_resources: bool = True,
) -> DioramaScene:
    """Convert a MapGrid into a complete right-handed Y-up 3D diorama scene."""
    res = max(24, min(grid.size, resolution))
    span = SPAN
    elev_scale = ELEV_SCALE
    plinth_bottom = -1.05
    tile_unit = span / float(grid.size)

    terrain_builder = _MeshBuilder("Terrain", roughness=0.88, metallic=0.0)
    water_builder = _MeshBuilder("Water", roughness=0.14, metallic=0.08, opacity=0.72, double_sided=True)
    props_builder = _MeshBuilder("Props", roughness=0.78, metallic=0.0)
    metallic_builder = _MeshBuilder("MetallicProps", roughness=0.28, metallic=0.76)

    _, y_terrain = _build_terrain_and_plinth(
        grid,
        res,
        span,
        elev_scale,
        plinth_bottom,
        terrain_builder,
        water_builder,
    )

    def tile_to_world(tx: float, ty: float) -> tuple[float, float, float]:
        ix = max(0, min(grid.size - 1, int(round(tx))))
        iy = max(0, min(grid.size - 1, int(round(ty))))
        wx = (tx / float(grid.size) - 0.5) * span
        wz = (ty / float(grid.size) - 0.5) * span
        t_val = int(grid.terrain[iy, ix])
        if t_val in _WATER_IDS:
            wy = 0.0
        else:
            wy = sample_height_grid(y_terrain, tx, ty, grid.size)
        return wx, wy, wz

    rng = random.Random(grid.seed + 4242)
    prop_count = 0

    # 1. Sampled 3D forest canopies across forest tiles
    stride = 3 if grid.size <= 160 else 4
    tree_unit = max(0.11, tile_unit * 2.15)
    for ty in range(2, grid.size - 2, stride):
        for tx in range(2, grid.size - 2, stride):
            t_val = int(grid.terrain[ty, tx])
            style = _FOREST_STYLE_MAP.get(t_val)
            if style is not None:
                jx = tx + rng.uniform(-0.4, 0.4)
                jy = ty + rng.uniform(-0.4, 0.4)
                wx, wy, wz = tile_to_world(jx, jy)
                _add_3d_tree(props_builder, wx, wy, wz, style, tree_unit, rng)
                prop_count += 1

    # 2. Stylized 3D cliffs along grid.cliffs polylines
    for cliff in grid.cliffs:
        for i in range(len(cliff.points) - 1):
            x0, y0 = cliff.points[i]
            x1, y1 = cliff.points[i + 1]
            mx, my, mz = tile_to_world((x0 + x1) * 0.5, (y0 + y1) * 0.5)
            dx = (x1 - x0) * tile_unit
            dz = (y1 - y0) * tile_unit
            seg_len = max(tile_unit, math.hypot(dx, dz))
            yaw = math.atan2(dz, dx)
            props_builder.add_box(
                mx,
                my - 0.04,
                mz,
                seg_len,
                0.24,
                tile_unit * 1.4,
                (0.56, 0.50, 0.43),
                yaw=-yaw,
            )
            prop_count += 1

    # 3. Placed map objects
    prop_unit = max(0.12, tile_unit * 2.3)
    for obj in grid.objects:
        if not include_resources and obj.kind in (
            ObjectKind.GOLD,
            ObjectKind.STONE,
            ObjectKind.FORAGE,
            ObjectKind.RELIC,
            ObjectKind.FISH,
            ObjectKind.SHORE_FISH,
            ObjectKind.SHEEP,
            ObjectKind.BOAR,
            ObjectKind.DEER,
            ObjectKind.WOLF,
        ):
            continue

        wx, wy, wz = tile_to_world(obj.x, obj.y)
        p_rgb = _rgb255(player_color(obj.player_id))

        if obj.kind == ObjectKind.TOWN_CENTER:
            _add_3d_town_center(props_builder, wx, wy, wz, prop_unit, p_rgb)
            prop_count += 1
        elif obj.kind == ObjectKind.CASTLE:
            _add_3d_castle(props_builder, wx, wy, wz, prop_unit, p_rgb)
            prop_count += 1
        elif obj.kind == ObjectKind.WATCH_TOWER:
            _add_3d_watch_tower(props_builder, wx, wy, wz, prop_unit, p_rgb)
            prop_count += 1
        elif obj.kind == ObjectKind.HOUSE:
            _add_3d_house(props_builder, wx, wy, wz, prop_unit, p_rgb)
            prop_count += 1
        elif obj.kind == ObjectKind.MILL:
            _add_3d_mill(props_builder, wx, wy, wz, prop_unit, p_rgb)
            prop_count += 1
        elif obj.kind in (ObjectKind.STONE_WALL, ObjectKind.PALISADE_WALL):
            w_col = (0.54, 0.38, 0.22) if obj.kind == ObjectKind.PALISADE_WALL else (0.72, 0.71, 0.68)
            props_builder.add_box(wx, wy, wz, tile_unit * 1.25, prop_unit * 0.9, tile_unit * 1.25, w_col)
            prop_count += 1
        elif obj.kind == ObjectKind.GOLD:
            metallic_builder.add_octahedron(wx, wy + prop_unit * 0.35, wz, prop_unit * 0.55, prop_unit * 0.45, prop_unit * 0.55, (0.94, 0.73, 0.16))
            prop_count += 1
        elif obj.kind == ObjectKind.RELIC:
            metallic_builder.add_box(wx, wy, wz, prop_unit * 0.42, prop_unit * 0.75, prop_unit * 0.42, (0.98, 0.84, 0.24))
            metallic_builder.add_octahedron(wx, wy + prop_unit * 0.95, wz, prop_unit * 0.32, prop_unit * 0.32, prop_unit * 0.32, (1.0, 0.95, 0.62))
            prop_count += 1
        elif obj.kind == ObjectKind.STONE:
            props_builder.add_octahedron(wx, wy + prop_unit * 0.32, wz, prop_unit * 0.52, prop_unit * 0.40, prop_unit * 0.52, (0.68, 0.71, 0.74))
            prop_count += 1
        elif obj.kind == ObjectKind.FORAGE:
            props_builder.add_octahedron(wx, wy + prop_unit * 0.26, wz, prop_unit * 0.42, prop_unit * 0.32, prop_unit * 0.42, (0.20, 0.46, 0.22))
            props_builder.add_box(wx, wy + prop_unit * 0.46, wz, prop_unit * 0.16, prop_unit * 0.16, prop_unit * 0.16, (0.88, 0.20, 0.28))
            prop_count += 1
        elif obj.kind == ObjectKind.SHEEP:
            props_builder.add_box(wx, wy, wz, prop_unit * 0.34, prop_unit * 0.26, prop_unit * 0.24, (0.94, 0.93, 0.88))
            prop_count += 1
        elif obj.kind == ObjectKind.BOAR:
            props_builder.add_box(wx, wy, wz, prop_unit * 0.42, prop_unit * 0.28, prop_unit * 0.28, (0.42, 0.27, 0.18))
            prop_count += 1
        elif obj.kind == ObjectKind.DEER:
            props_builder.add_box(wx, wy, wz, prop_unit * 0.36, prop_unit * 0.30, prop_unit * 0.22, (0.72, 0.52, 0.31))
            prop_count += 1
        elif obj.kind == ObjectKind.WOLF:
            props_builder.add_box(wx, wy, wz, prop_unit * 0.34, prop_unit * 0.24, prop_unit * 0.22, (0.36, 0.38, 0.42))
            prop_count += 1
        elif obj.kind in (
            ObjectKind.TREE_OAK,
            ObjectKind.TREE_PINE,
            ObjectKind.TREE_PALM,
            ObjectKind.TREE_JUNGLE,
            ObjectKind.TREE_SNOW,
            ObjectKind.TREE_BAMBOO,
            ObjectKind.STRAGGLER_TREE,
        ):
            _add_3d_tree(props_builder, wx, wy, wz, "oak", tree_unit * 0.9, rng)
            prop_count += 1

    parts = [p for p in (terrain_builder.build(), props_builder.build(), metallic_builder.build(), water_builder.build()) if p is not None]

    all_min = np.min([p.positions.min(axis=0) for p in parts], axis=0)
    all_max = np.max([p.positions.max(axis=0) for p in parts], axis=0)

    return DioramaScene(
        name=grid.name,
        parts=parts,
        bounds_min=(float(all_min[0]), float(all_min[1]), float(all_min[2])),
        bounds_max=(float(all_max[0]), float(all_max[1]), float(all_max[2])),
        prop_count=prop_count,
        height_grid=y_terrain,
    )
