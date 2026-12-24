"""Deterministic preview map generator from parsed RMSScript ASTs."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from aoe2previewz.models import (
    CliffSegment,
    MapGrid,
    MapObject,
    MapSize,
    ObjectKind,
    PlayerStart,
    TerrainKind,
)
from aoe2previewz.rms.constants import canonical_terrain_key, resolve_object, resolve_terrain
from aoe2previewz.rms.parser import CommandBlock, RMSScript


class _TerrainRegistry:
    """Tracks distinct raw/placeholder terrain tokens as uint16 slot IDs during generation."""

    def __init__(self, consts: dict[str, str]) -> None:
        self.consts = consts
        self.key_to_slot: dict[str, int] = {}
        self.slot_to_kind: list[TerrainKind] = []
        self.slot_is_water: list[bool] = []
        self.slot_is_deep_water: list[bool] = []
        self.slot_is_forest: list[bool] = []

    def intern(self, token: str) -> int:
        key = canonical_terrain_key(token, self.consts)
        existing = self.key_to_slot.get(key)
        if existing is not None:
            return existing
        kind = resolve_terrain(token, self.consts)
        slot = len(self.slot_to_kind)
        self.key_to_slot[key] = slot
        self.slot_to_kind.append(kind)
        self.slot_is_water.append(
            kind
            in (
                TerrainKind.WATER,
                TerrainKind.MED_WATER,
                TerrainKind.DEEP_WATER,
                TerrainKind.SHALLOW,
                TerrainKind.MANGROVE_SHALLOW,
            )
        )
        self.slot_is_deep_water.append(
            kind in (TerrainKind.WATER, TerrainKind.MED_WATER, TerrainKind.DEEP_WATER)
        )
        self.slot_is_forest.append(
            kind
            in (
                TerrainKind.FOREST,
                TerrainKind.PINE_FOREST,
                TerrainKind.PALM_FOREST,
                TerrainKind.JUNGLE,
                TerrainKind.BAMBOO,
                TerrainKind.SNOW_FOREST,
                TerrainKind.ACACIA_FOREST,
                TerrainKind.MANGROVE_SHALLOW,
            )
        )
        return slot

    def lookup(self, token: str) -> int | None:
        key = canonical_terrain_key(token, self.consts)
        return self.key_to_slot.get(key)

    def kind_of(self, slot: int) -> TerrainKind:
        return self.slot_to_kind[slot]

    def is_water_mask(self, raw: np.ndarray) -> np.ndarray:
        lut = np.asarray(self.slot_is_water, dtype=bool)
        return lut[raw]

    def is_deep_water_mask(self, raw: np.ndarray) -> np.ndarray:
        lut = np.asarray(self.slot_is_deep_water, dtype=bool)
        return lut[raw]

    def is_forest_mask(self, raw: np.ndarray) -> np.ndarray:
        lut = np.asarray(self.slot_is_forest, dtype=bool)
        return lut[raw]

    def kind_mask(self, raw: np.ndarray, kind: TerrainKind) -> np.ndarray:
        lut = np.asarray([k == kind for k in self.slot_to_kind], dtype=bool)
        return lut[raw]

    def finalize(self, raw: np.ndarray) -> np.ndarray:
        lut = np.asarray([int(k) for k in self.slot_to_kind], dtype=np.uint8)
        return lut[raw]


def _value_noise_2d(size: int, grid_res: int, rng: np.random.Generator) -> np.ndarray:
    """Fast smooth 2D value noise in [0, 1] via bilinear interpolation."""
    coarse = rng.random((grid_res + 1, grid_res + 1), dtype=np.float32)
    coords = np.linspace(0.0, float(grid_res), size, endpoint=False, dtype=np.float32)
    ix = np.floor(coords).astype(np.int32)
    fx = coords - ix
    # Smoothstep for organic curves
    sx = fx * fx * (3.0 - 2.0 * fx)

    c00 = coarse[ix[:, None], ix[None, :]]
    c10 = coarse[ix[:, None] + 1, ix[None, :]]
    c01 = coarse[ix[:, None], ix[None, :] + 1]
    c11 = coarse[ix[:, None] + 1, ix[None, :] + 1]

    top = c00 * (1.0 - sx[None, :]) + c01 * sx[None, :]
    bot = c10 * (1.0 - sx[None, :]) + c11 * sx[None, :]
    return top * (1.0 - sx[:, None]) + bot * sx[:, None]


def _fbm_noise(size: int, rng: np.random.Generator, base_res: int = 8) -> np.ndarray:
    """3-octave fractal value noise normalized to [0, 1]."""
    n1 = _value_noise_2d(size, max(4, base_res), rng)
    n2 = _value_noise_2d(size, max(8, base_res * 2), rng)
    n3 = _value_noise_2d(size, max(16, base_res * 4), rng)
    combined = 0.55 * n1 + 0.30 * n2 + 0.15 * n3
    lo, hi = float(combined.min()), float(combined.max())
    if hi - lo < 1e-6:
        return np.zeros((size, size), dtype=np.float32)
    return (combined - lo) / (hi - lo)


def _fast_dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """O(H*W) 2D box dilation using a summed-area table."""
    if radius <= 0 or not mask.any():
        return mask
    h, w = mask.shape
    r = int(radius)
    pad = np.pad(mask.astype(np.int32), ((r + 1, r), (r + 1, r)), mode="constant", constant_values=0)
    ps = pad.cumsum(axis=0).cumsum(axis=1)
    d = 2 * r + 1
    total = ps[d : d + h, d : d + w] - ps[:h, d : d + w] - ps[d : d + h, :w] + ps[:h, :w]
    return total > 0


def _dilate_neighbors(mask: np.ndarray, *, eight_way: bool = True) -> np.ndarray:
    """Single-step 4-neighbor or 8-neighbor binary dilation."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[1:-1, 1:-1]
    )
    if eight_way:
        out |= (
            padded[:-2, :-2]
            | padded[:-2, 2:]
            | padded[2:, :-2]
            | padded[2:, 2:]
        )
    return out


def _border_mask(
    size: int,
    block: CommandBlock,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Compute boolean mask of tiles allowed by left/right/top/bottom border percentages."""
    lb = max(0, min(95, block.get_int("left_border", 0)))
    rb = max(0, min(95, block.get_int("right_border", 0)))
    tb = max(0, min(95, block.get_int("top_border", 0)))
    bb = max(0, min(95, block.get_int("bottom_border", 0)))

    x0 = int(round(size * lb / 100.0))
    x1 = int(round(size * (100 - rb) / 100.0))
    y0 = int(round(size * tb / 100.0))
    y1 = int(round(size * (100 - bb) / 100.0))

    if x0 >= x1:
        mid = min(size - 2, max(2, (x0 + x1) // 2))
        x0, x1 = max(0, mid - 2), min(size, mid + 2)
    if y0 >= y1:
        mid = min(size - 2, max(2, (y0 + y1) // 2))
        y0, y1 = max(0, mid - 2), min(size, mid + 2)

    if noise is None or (lb == 0 and rb == 0 and tb == 0 and bb == 0):
        mask = np.zeros((size, size), dtype=bool)
        mask[y0:y1, x0:x1] = True
        return mask

    bf = max(0, min(100, block.get_int("border_fuzziness", 20)))
    warp_amp = (1.0 - bf / 100.0) * size * 0.065
    if warp_amp < 0.75:
        mask = np.zeros((size, size), dtype=bool)
        mask[y0:y1, x0:x1] = True
        return mask

    yy, xx = np.ogrid[:size, :size]
    w_field = (noise - 0.5) * 2.0 * warp_amp
    x0_map = np.clip(x0 + w_field, 0.0, size - 2.0) if lb > 0 else np.zeros((size, size), dtype=np.float32)
    x1_map = np.clip(x1 + w_field, 2.0, float(size)) if rb > 0 else np.full((size, size), float(size), dtype=np.float32)
    y0_map = np.clip(y0 + w_field, 0.0, size - 2.0) if tb > 0 else np.zeros((size, size), dtype=np.float32)
    y1_map = np.clip(y1 + w_field, 2.0, float(size)) if bb > 0 else np.full((size, size), float(size), dtype=np.float32)

    mask = (xx >= x0_map) & (xx < x1_map) & (yy >= y0_map) & (yy < y1_map)
    if not mask.any():
        mask[y0:y1, x0:x1] = True
    return mask


def _paint_organic_blob(
    raw_terrain: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    target_value: int,
    noise: np.ndarray,
    allowed_mask: np.ndarray,
    fuzziness: float = 0.32,
) -> np.ndarray:
    """Paint an organic noise-warped blob centered at (cx, cy) and return its mask."""
    size = raw_terrain.shape[0]
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    eff_radius = max(1.5, radius) * (1.0 + (noise - 0.5) * 2.0 * fuzziness)
    blob = (dist <= eff_radius) & allowed_mask
    raw_terrain[blob] = target_value
    return blob


def _is_water_array(terrain: np.ndarray) -> np.ndarray:
    return np.isin(
        terrain,
        [
            int(TerrainKind.WATER),
            int(TerrainKind.MED_WATER),
            int(TerrainKind.DEEP_WATER),
            int(TerrainKind.SHALLOW),
            int(TerrainKind.MANGROVE_SHALLOW),
        ],
    )


def _is_deep_water_array(terrain: np.ndarray) -> np.ndarray:
    return np.isin(
        terrain,
        [
            int(TerrainKind.WATER),
            int(TerrainKind.MED_WATER),
            int(TerrainKind.DEEP_WATER),
        ],
    )


def _is_forest_array(terrain: np.ndarray) -> np.ndarray:
    return np.isin(
        terrain,
        [
            int(TerrainKind.FOREST),
            int(TerrainKind.PINE_FOREST),
            int(TerrainKind.PALM_FOREST),
            int(TerrainKind.JUNGLE),
            int(TerrainKind.BAMBOO),
            int(TerrainKind.SNOW_FOREST),
            int(TerrainKind.ACACIA_FOREST),
            int(TerrainKind.MANGROVE_SHALLOW),
        ],
    )


def _dilate_mask(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """Simple 8-neighbor binary dilation in pure NumPy."""
    out = mask.copy()
    for _ in range(steps):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return out


def _add_coastline_beaches(
    terrain: np.ndarray,
    beach_kind: TerrainKind | None = None,
) -> None:
    """Add a subtle 1-tile beach fringe where land meets open water."""
    water = _is_deep_water_array(terrain)
    if not water.any():
        return
    water_neighbor = _dilate_mask(water, 1)
    land = ~_is_water_array(terrain) & ~_is_forest_array(terrain)
    coast = land & water_neighbor & (terrain != int(TerrainKind.ROAD)) & (terrain != int(TerrainKind.ICE))
    terrain[coast] = int(beach_kind if beach_kind is not None else TerrainKind.BEACH)


def _smooth_elevation(elev: np.ndarray, passes: int = 2) -> np.ndarray:
    out = elev.copy()
    for _ in range(passes):
        padded = np.pad(out, 1, mode="edge")
        out = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + 2.0 * padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 10.0
    return out


def _assign_player_from_land_block(
    block: CommandBlock,
    cx: float,
    cy: float,
    size: int,
    players: int,
    player_starts: list[PlayerStart],
    *,
    has_explicit_team1: bool,
) -> None:
    """Assign a PlayerStart if a `create_land` block specifies `assign_to` or `assign_to_player`."""
    if len(player_starts) >= players:
        return

    px = max(size * 0.06, min(size * 0.94, cx))
    py = max(size * 0.06, min(size * 0.94, cy))
    used_ids = {ps.player_id for ps in player_starts}

    if "assign_to_player" in block.attrs:
        pid = block.get_int("assign_to_player", 0)
        if 1 <= pid <= players and pid not in used_ids:
            team_id = 1 if pid <= (players + 1) // 2 else 2
            player_starts.append(PlayerStart(player_id=pid, x=px, y=py, team_id=team_id))
        return

    assign_vals = block.attrs.get("assign_to")
    if not assign_vals:
        return

    mode = assign_vals[0].upper()
    if mode == "AT_PLAYER" and len(assign_vals) >= 2:
        pid = _safe_int(assign_vals[1], 0)
        if 1 <= pid <= players and pid not in used_ids:
            team_id = 1 if pid <= (players + 1) // 2 else 2
            player_starts.append(PlayerStart(player_id=pid, x=px, y=py, team_id=team_id))
    elif mode == "AT_TEAM" and len(assign_vals) >= 2:
        raw_team = _safe_int(assign_vals[1], -10)
        t1_cap = (players + 1) // 2
        t2_cap = players - t1_cap
        t1_cur = sum(1 for ps in player_starts if ps.team_id == 1)
        t2_cur = sum(1 for ps in player_starts if ps.team_id == 2)
        if raw_team > 0:
            team_id = raw_team
        elif has_explicit_team1 and t2_cur < t2_cap:
            team_id = 2
        elif t1_cur <= t2_cur and t1_cur < t1_cap:
            team_id = 1
        else:
            team_id = 2
        next_pid = next((pid for pid in range(1, players + 1) if pid not in used_ids), None)
        if next_pid is not None:
            player_starts.append(PlayerStart(player_id=next_pid, x=px, y=py, team_id=team_id))


@dataclass
class _LandSpec:
    index: int
    cx: float
    cy: float
    terrain_slot: int
    target_tiles: int
    base_size: int
    circular_base: bool
    clumping_factor: int
    zone_id: int
    avoid_dist: int
    land_id: int | None
    base_elevation: float
    allowed_mask: np.ndarray
    noise_idx: int
    shift_x: int
    shift_y: int


def _nearest_unclaimed_tile(
    allowed_mask: np.ndarray,
    owner: np.ndarray,
    cx: float,
    cy: float,
) -> tuple[int, int] | None:
    """Return (y, x) of the unclaimed tile inside `allowed_mask` closest to `(cx, cy)`."""
    avail = allowed_mask & (owner == -1)
    ys, xs = np.where(avail)
    if len(xs) == 0:
        return None
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    idx = int(np.argmin(d2))
    return int(ys[idx]), int(xs[idx])


def _generate_lands(
    script: RMSScript,
    registry: _TerrainRegistry,
    size: int,
    players: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[PlayerStart],
    list[tuple[float, float]],
    dict[int, list[tuple[float, float]]],
]:
    base_slot = registry.intern(script.base_terrain)
    raw_terrain = np.full((size, size), base_slot, dtype=np.uint16)
    land_elevation = np.zeros((size, size), dtype=np.float32)
    land_id_grid = np.full((size, size), -1, dtype=np.int32)
    owner = np.full((size, size), -1, dtype=np.int16)
    zone_grid = np.zeros((size, size), dtype=np.int32)
    player_starts: list[PlayerStart] = []
    land_anchors: list[tuple[float, float]] = []
    land_id_origins: dict[int, list[tuple[float, float]]] = {}

    base_noises = [
        _fbm_noise(size, np_rng, base_res=6),
        _fbm_noise(size, np_rng, base_res=9),
        _fbm_noise(size, np_rng, base_res=13),
    ]
    yy, xx = np.ogrid[:size, :size]

    has_player_lands = any(b.command == "create_player_lands" for b in script.land_blocks)
    is_grouped = any(k == "grouped_by_team" for k, _ in script.player_setup)
    has_explicit_team1 = any(
        b.command == "create_land"
        and len(b.attrs.get("assign_to", [])) >= 2
        and b.attrs["assign_to"][0].upper() == "AT_TEAM"
        and _safe_int(b.attrs["assign_to"][1], -1) == 1
        for b in script.land_blocks
    )

    # Phase A: Collect all land seed specifications.
    specs: list[_LandSpec] = []
    for block_idx, block in enumerate(script.land_blocks):
        t_str = block.get_str("terrain_type") or script.base_terrain
        land_slot = registry.intern(t_str)
        border_noise = base_noises[block_idx % len(base_noises)]
        allowed = _border_mask(size, block, noise=border_noise)
        base_elev = float(max(0, min(7, block.get_int("base_elevation", 0))))
        clumping = max(1, min(100, block.get_int("clumping_factor", 10)))
        circular = block.has_flag("set_circular_base")
        avoid_dist = max(0, min(24, block.get_int("other_zone_avoidance_distance", 0)))
        land_id = block.get_int("land_id") if "land_id" in block.attrs else None
        has_zone = "zone" in block.attrs
        explicit_zone = block.get_int("zone", 1) if has_zone else None
        rand_zone = block.has_flag("set_zone_randomly")
        by_team = block.has_flag("set_zone_by_team")

        if block.command == "create_player_lands":
            circle_vals = block.get_ints("circle_radius")
            radius_pct = circle_vals[0] if circle_vals else 35
            orbit_r = size * (max(16, min(48, radius_pct)) / 100.0)
            edge_frac = 0.07 if radius_pct > 42 else 0.10
            angle_offset = rng.uniform(0.0, 2.0 * math.pi)
            land_pct = block.get_int("land_percent", 0)
            num_tiles = block.get_int("number_of_tiles", 0)
            base_size = max(0, block.get_int("base_size", 10)) if "base_size" in block.attrs else 10

            if land_pct > 0:
                target_tiles = int(size * size * (land_pct / 100.0) / max(1, players))
            elif num_tiles > 0:
                target_tiles = int(num_tiles)
            else:
                target_tiles = 0

            allowed_ys, allowed_xs = np.where(allowed)
            if len(allowed_xs) > 0:
                ax_min, ax_max = float(allowed_xs.min()), float(allowed_xs.max())
                ay_min, ay_max = float(allowed_ys.min()), float(allowed_ys.max())
            else:
                ax_min, ax_max = size * 0.14, size * 0.86
                ay_min, ay_max = size * 0.14, size * 0.86

            pad_x = min((ax_max - ax_min) * 0.10, float(size) * 0.08)
            pad_y = min((ay_max - ay_min) * 0.10, float(size) * 0.08)
            min_x = max(size * edge_frac, ax_min + pad_x)
            max_x = min(size * (1.0 - edge_frac), ax_max - pad_x)
            min_y = max(size * edge_frac, ay_min + pad_y)
            max_y = min(size * (1.0 - edge_frac), ay_max - pad_y)
            if min_x > max_x:
                min_x = max_x = 0.5 * (ax_min + ax_max)
            if min_y > max_y:
                min_y = max_y = 0.5 * (ay_min + ay_max)

            n1 = (players + 1) // 2
            n2 = players - n1
            for p in range(players):
                team_id = 1 if p < n1 else 2
                if is_grouped and players >= 3:
                    tn = n1 if team_id == 1 else n2
                    local_i = p if team_id == 1 else p - n1
                    team_center = angle_offset if team_id == 1 else (angle_offset + math.pi)
                    if tn == 1:
                        angle = team_center
                    else:
                        half_span = min(0.72, 0.24 * (tn - 1) + 0.12)
                        frac = local_i / float(tn - 1)
                        angle = team_center - half_span + frac * (2.0 * half_span)
                    angle += rng.uniform(-0.05, 0.05)
                else:
                    angle = angle_offset + (2.0 * math.pi * p) / players + rng.uniform(-0.12, 0.12)
                px = max(min_x, min(max_x, size * 0.5 + math.cos(angle) * orbit_r))
                py = max(min_y, min(max_y, size * 0.5 + math.sin(angle) * orbit_r))
                ps = PlayerStart(player_id=p + 1, x=px, y=py, team_id=team_id)
                player_starts.append(ps)

                spec_idx = len(specs)
                if by_team:
                    zid = ps.team_id
                elif explicit_zone is not None:
                    zid = explicit_zone
                elif rand_zone:
                    zid = rng.randint(1, 3)
                else:
                    zid = -(spec_idx + 1)

                specs.append(
                    _LandSpec(
                        index=spec_idx,
                        cx=px,
                        cy=py,
                        terrain_slot=land_slot,
                        target_tiles=target_tiles,
                        base_size=base_size,
                        circular_base=circular,
                        clumping_factor=clumping,
                        zone_id=zid,
                        avoid_dist=avoid_dist,
                        land_id=land_id,
                        base_elevation=base_elev,
                        allowed_mask=allowed,
                        noise_idx=spec_idx % len(base_noises),
                        shift_x=rng.randrange(size),
                        shift_y=rng.randrange(size),
                    )
                )

        elif block.command == "create_land":
            pos = block.get_ints("land_position")
            if len(pos) >= 2:
                cx = size * max(0, min(100, pos[0])) / 100.0
                cy = size * max(0, min(100, pos[1])) / 100.0
            else:
                a_ys, a_xs = np.where(allowed)
                if len(a_xs) > 0:
                    # Pick an interior seed inside allowed_mask (keeps corner lands inside their corner).
                    x_lo, x_hi = np.percentile(a_xs, [25, 75])
                    y_lo, y_hi = np.percentile(a_ys, [25, 75])
                    cx = rng.uniform(float(x_lo), float(x_hi))
                    cy = rng.uniform(float(y_lo), float(y_hi))
                else:
                    cx = rng.uniform(size * 0.22, size * 0.78)
                    cy = rng.uniform(size * 0.22, size * 0.78)

            prev_ps_count = len(player_starts)
            _assign_player_from_land_block(
                block,
                cx,
                cy,
                size,
                players,
                player_starts,
                has_explicit_team1=has_explicit_team1,
            )
            if len(player_starts) == prev_ps_count:
                land_anchors.append((cx, cy))

            land_pct = block.get_int("land_percent", 0)
            num_tiles = block.get_int("number_of_tiles", 0)
            if "base_size" in block.attrs:
                base_size = max(0, block.get_int("base_size", 0))
            else:
                base_size = 3 if (land_pct > 0 or num_tiles > 0) else 1

            if land_pct > 0:
                target_tiles = int(size * size * (land_pct / 100.0))
            elif num_tiles > 0:
                target_tiles = int(num_tiles)
            else:
                target_tiles = 0

            spec_idx = len(specs)
            if explicit_zone is not None:
                zid = explicit_zone
            elif rand_zone:
                zid = rng.randint(1, 3)
            else:
                zid = -(spec_idx + 1)

            specs.append(
                _LandSpec(
                    index=spec_idx,
                    cx=cx,
                    cy=cy,
                    terrain_slot=land_slot,
                    target_tiles=target_tiles,
                    base_size=base_size,
                    circular_base=circular,
                    clumping_factor=clumping,
                    zone_id=zid,
                    avoid_dist=avoid_dist,
                    land_id=land_id,
                    base_elevation=base_elev,
                    allowed_mask=allowed,
                    noise_idx=spec_idx % len(base_noises),
                    shift_x=rng.randrange(size),
                    shift_y=rng.randrange(size),
                )
            )

    # Phase B: Paint initial seed bases in spec order (non-overlapping).
    claimed = [0] * len(specs)
    for spec in specs:
        if spec.base_size <= 0:
            iy = max(0, min(size - 1, int(round(spec.cy))))
            ix = max(0, min(size - 1, int(round(spec.cx))))
            if spec.allowed_mask[iy, ix] and owner[iy, ix] == -1:
                seed_mask = np.zeros((size, size), dtype=bool)
                seed_mask[iy, ix] = True
            else:
                pt = _nearest_unclaimed_tile(spec.allowed_mask, owner, spec.cx, spec.cy)
                seed_mask = np.zeros((size, size), dtype=bool)
                if pt is not None:
                    seed_mask[pt[0], pt[1]] = True
        else:
            r = float(spec.base_size)
            if spec.circular_base:
                seed_mask = ((xx - spec.cx) ** 2 + (yy - spec.cy) ** 2) <= r * r
            else:
                noise_s = np.roll(base_noises[spec.noise_idx], shift=(spec.shift_y, spec.shift_x), axis=(0, 1))
                dx = np.abs(xx - spec.cx)
                dy = np.abs(yy - spec.cy)
                blend = 0.65 * np.maximum(dx, dy) + 0.35 * np.sqrt(dx * dx + dy * dy)
                seed_mask = blend <= r * (1.0 + (noise_s - 0.5) * 0.22)
            seed_mask &= spec.allowed_mask & (owner == -1)
            if not seed_mask.any() and spec.target_tiles > 0:
                pt = _nearest_unclaimed_tile(spec.allowed_mask, owner, spec.cx, spec.cy)
                if pt is not None:
                    seed_mask[pt[0], pt[1]] = True

        count = int(seed_mask.sum())
        if count > 0:
            owner[seed_mask] = spec.index
            zone_grid[seed_mask] = spec.zone_id
            raw_terrain[seed_mask] = spec.terrain_slot
            if spec.base_elevation > 0:
                land_elevation[seed_mask] = spec.base_elevation
            if spec.land_id is not None:
                land_id_grid[seed_mask] = spec.land_id
                land_id_origins.setdefault(spec.land_id, []).append((spec.cx, spec.cy))
            claimed[spec.index] = count

    # Phase C: Simultaneous competitive frontier growth.
    remaining = [max(0, spec.target_tiles - claimed[spec.index]) for spec in specs]
    stalled = [rem == 0 or claimed[i] == 0 for i, rem in enumerate(remaining)]

    score_fields: dict[int, np.ndarray] = {}
    for spec in specs:
        if stalled[spec.index]:
            continue
        clump_w = float(np.clip(spec.clumping_factor / 22.0, 0.22, 2.6))
        dist_norm = np.sqrt((xx - spec.cx) ** 2 + (yy - spec.cy) ** 2) / float(size)
        land_noise = np.roll(base_noises[spec.noise_idx], shift=(spec.shift_y, spec.shift_x), axis=(0, 1))
        score_fields[spec.index] = (dist_norm * clump_w + land_noise * 0.48).astype(np.float32)

    max_rounds = int(size * 1.15)
    for round_idx in range(max_rounds):
        active = [i for i in range(len(specs)) if not stalled[i] and remaining[i] > 0]
        if not active:
            break
        rot = round_idx % len(active)
        order = active[rot:] + active[:rot]
        eight_way = (round_idx % 2) == 0
        avoid_cache: dict[tuple[int, int], np.ndarray] = {}

        for idx in order:
            spec = specs[idx]
            owned_s = owner == idx
            frontier = _dilate_neighbors(owned_s, eight_way=eight_way) & (owner == -1) & spec.allowed_mask
            if spec.avoid_dist > 0:
                ck = (spec.zone_id, spec.avoid_dist)
                blocked = avoid_cache.get(ck)
                if blocked is None:
                    other_zones = (zone_grid != 0) & (zone_grid != spec.zone_id)
                    blocked = _fast_dilate_box(other_zones, spec.avoid_dist)
                    avoid_cache[ck] = blocked
                frontier &= ~blocked

            f_ys, f_xs = np.where(frontier)
            n_cand = len(f_xs)
            if n_cand == 0:
                stalled[idx] = True
                continue

            take = min(remaining[idx], max(6, int(n_cand * 0.65)))
            if take < n_cand:
                f_scores = score_fields[idx][f_ys, f_xs]
                pick = np.argpartition(f_scores, take - 1)[:take]
                pick_ys = f_ys[pick]
                pick_xs = f_xs[pick]
            else:
                pick_ys = f_ys
                pick_xs = f_xs

            owner[pick_ys, pick_xs] = idx
            zone_grid[pick_ys, pick_xs] = spec.zone_id
            raw_terrain[pick_ys, pick_xs] = spec.terrain_slot
            if spec.base_elevation > 0:
                land_elevation[pick_ys, pick_xs] = spec.base_elevation
            if spec.land_id is not None:
                land_id_grid[pick_ys, pick_xs] = spec.land_id
            remaining[idx] -= len(pick_xs)
            if remaining[idx] <= 0:
                stalled[idx] = True

    if not has_player_lands and not player_starts:
        # Fallback player starts (e.g., Nomad or minimal scripts)
        orbit_r = size * 0.33
        angle_offset = rng.uniform(0.0, 2.0 * math.pi)
        for p in range(players):
            angle = angle_offset + (2.0 * math.pi * p) / players
            px = size * 0.5 + math.cos(angle) * orbit_r
            py = size * 0.5 + math.sin(angle) * orbit_r
            player_starts.append(PlayerStart(player_id=p + 1, x=px, y=py, team_id=1 if p % 2 == 0 else 2))

    return raw_terrain, land_elevation, land_id_grid, player_starts, land_anchors, land_id_origins


def _safe_int(val: str | None, default: int = 0) -> int:
    if val is None:
        return default
    cleaned = val.strip().lstrip("(").rstrip(")")
    try:
        return int(float(cleaned))
    except ValueError:
        return default


def _generate_elevation(
    script: RMSScript,
    raw_terrain: np.ndarray,
    registry: _TerrainRegistry,
    base_elevation: np.ndarray,
    player_starts: list[PlayerStart],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    size = raw_terrain.shape[0]
    elevation = base_elevation.copy()
    noise = _fbm_noise(size, np_rng, base_res=9)
    yy, xx = np.ogrid[:size, :size]
    water_mask = registry.is_water_mask(raw_terrain)

    # Gentle keep-flat zone right on player Town Centers
    tc_flat = np.zeros((size, size), dtype=bool)
    for ps in player_starts:
        tc_flat |= ((xx - ps.x) ** 2 + (yy - ps.y) ** 2) <= 7.5**2

    for block in script.elevation_blocks:
        try:
            max_h = max(1, min(7, int(block.arg or 4)))
        except ValueError:
            max_h = 4
        base_t_str = block.get_str("base_terrain")
        num_clumps = max(1, min(28, block.get_int("number_of_clumps", 8)))
        num_tiles = max(80, block.get_int("number_of_tiles", int(size * size * 0.08)))
        clump_r = max(5.0, min(size * 0.22, math.sqrt((num_tiles / num_clumps) / math.pi) * 1.25))

        eligible = ~water_mask & ~tc_flat
        if base_t_str:
            base_slot = registry.lookup(base_t_str)
            if base_slot is not None:
                exact = eligible & (raw_terrain == base_slot)
                if exact.sum() > 40:
                    eligible = exact
                else:
                    by_kind = eligible & registry.kind_mask(raw_terrain, resolve_terrain(base_t_str, script.consts))
                    if by_kind.sum() > 40:
                        eligible = by_kind
            else:
                by_kind = eligible & registry.kind_mask(raw_terrain, resolve_terrain(base_t_str, script.consts))
                if by_kind.sum() > 40:
                    eligible = by_kind

        ys, xs = np.where(eligible)
        if len(xs) == 0:
            continue

        for _ in range(num_clumps):
            pick = rng.randrange(len(xs))
            cx, cy = float(xs[pick]), float(ys[pick])
            r = clump_r * rng.uniform(0.75, 1.3)
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            warped = dist / (r * (0.75 + 0.5 * noise))
            dome = np.clip(1.0 - warped**2, 0.0, 1.0)
            hill = (dome**1.15) * float(max_h) * rng.uniform(0.75, 1.05)
            elevation = np.maximum(elevation, np.where(eligible, hill, 0.0))

    if elevation.max() > 0:
        elevation = _smooth_elevation(elevation, passes=2)
        if base_elevation.max() > 0:
            # Keep plateau interiors crisp while leaving smooth ramps around edges.
            elevation = np.maximum(elevation, base_elevation * 0.92)
    # Keep water flat at elevation 0
    elevation[water_mask] = 0.0
    # Damp only the added hill delta around Town Centers so elevated plateaus stay intact.
    elevation[tc_flat] = base_elevation[tc_flat] + (elevation[tc_flat] - base_elevation[tc_flat]) * 0.25
    return np.clip(elevation, 0.0, 7.0)


def _generate_cliffs(
    script: RMSScript,
    water_mask: np.ndarray,
    player_starts: list[PlayerStart],
    rng: random.Random,
) -> list[CliffSegment]:
    if not script.cliff_attrs:
        return []
    size = water_mask.shape[0]
    min_c = _safe_int((script.cliff_attrs.get("min_number_of_cliffs") or ["2"])[0], 2)
    max_c = _safe_int((script.cliff_attrs.get("max_number_of_cliffs") or [str(max(min_c, 4))])[0], max(min_c, 4))
    min_len = _safe_int((script.cliff_attrs.get("min_length_of_cliff") or ["4"])[0], 4)
    max_len = _safe_int((script.cliff_attrs.get("max_length_of_cliff") or [str(max(min_len, 7))])[0], max(min_len, 7))

    count = rng.randint(max(0, min_c), max(min_c, max_c))
    count = min(count, 10)
    cliffs: list[CliffSegment] = []

    water = water_mask
    for _ in range(count):
        for _attempt in range(30):
            x = rng.uniform(size * 0.12, size * 0.88)
            y = rng.uniform(size * 0.12, size * 0.88)
            if water[int(y), int(x)]:
                continue
            if any(math.hypot(x - ps.x, y - ps.y) < 16.0 for ps in player_starts):
                continue
            angle = rng.uniform(0.0, 2.0 * math.pi)
            seg_len = rng.randint(max(3, min_len), max(4, max_len))
            pts: list[tuple[float, float]] = [(x, y)]
            ok = True
            for _step in range(seg_len):
                angle += rng.uniform(-0.45, 0.45)
                x += math.cos(angle) * 2.1
                y += math.sin(angle) * 2.1
                if not (6 <= x < size - 6 and 6 <= y < size - 6):
                    ok = False
                    break
                if water[int(y), int(x)]:
                    ok = False
                    break
                if any(math.hypot(x - ps.x, y - ps.y) < 13.0 for ps in player_starts):
                    ok = False
                    break
                pts.append((x, y))
            if ok and len(pts) >= 4:
                cliffs.append(CliffSegment(points=pts))
                break

    return cliffs


def _flat_terrain_mask(elevation: np.ndarray, tol: float = 0.35) -> np.ndarray:
    """Return True on tiles whose 8-neighborhood elevation variation is within `tol`."""
    padded = np.pad(elevation, 1, mode="edge")
    max_diff = np.zeros_like(elevation, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nbr = padded[1 + dy : 1 + dy + elevation.shape[0], 1 + dx : 1 + dx + elevation.shape[1]]
            max_diff = np.maximum(max_diff, np.abs(elevation - nbr))
    return max_diff <= tol


def _clumping_fuzziness(clumping_factor: int) -> float:
    """Map AoE2:DE clumping_factor (default 15) to organic blob noise fuzziness."""
    if clumping_factor >= 25:
        return 0.26
    if clumping_factor >= 10:
        return 0.38
    if clumping_factor >= 0:
        return 0.54
    return 0.68


def _generate_terrains(
    script: RMSScript,
    raw_terrain: np.ndarray,
    elevation: np.ndarray,
    registry: _TerrainRegistry,
    player_starts: list[PlayerStart],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> TerrainKind | None:
    size = raw_terrain.shape[0]
    yy, xx = np.ogrid[:size, :size]
    noise = _fbm_noise(size, np_rng, base_res=10)
    rounded_elev = np.rint(elevation)
    flat_mask: np.ndarray | None = None
    custom_beach: TerrainKind | None = None

    for block in script.terrain_blocks:
        if not block.arg:
            continue
        base_str = block.get_str("base_terrain")
        base_slot: int | None = None
        base_t: TerrainKind | None = None
        if base_str is not None:
            base_slot = registry.lookup(base_str)
            if base_slot is None:
                # That base/placeholder terrain was never painted on the map.
                continue
            base_t = registry.kind_of(base_slot)

        target_t = resolve_terrain(block.arg, script.consts)
        land_pct = block.get_int("land_percent", 0)

        # `terrain_mask 1` and `terrain_mask 2` are cosmetic ground-blend overlays in
        # AoE2:DE; never let them replace forest/water or overwrite an entire ground layer.
        if block.get_int("terrain_mask", 0) in (1, 2):
            if base_t is not None and (
                base_t.is_forest != target_t.is_forest or base_t.is_water != target_t.is_water
            ):
                continue
            if land_pct >= 95:
                continue

        if target_t.is_water and "beach_terrain" in block.attrs:
            beach_str = block.get_str("beach_terrain")
            if beach_str:
                custom_beach = resolve_terrain(beach_str, script.consts)

        target_slot = registry.intern(block.arg)
        num_tiles = block.get_int("number_of_tiles", 0)
        if land_pct > 0:
            total_target = int(size * size * (land_pct / 100.0))
        elif num_tiles > 0:
            if block.has_flag("set_scale_by_size"):
                total_target = int(round(num_tiles * (size * size) / (120.0 * 120.0)))
            else:
                total_target = num_tiles
        else:
            total_target = int(size * size * 0.04)

        num_clumps = max(1, block.get_int("number_of_clumps", 12))
        if block.has_flag("set_scale_by_groups"):
            num_clumps = max(num_clumps, int(num_clumps * (size / 144.0)))
        # Official DE RMS scripts often use 999/9999 clumps to scatter terrain widely; cap for fast previewing
        num_clumps = min(num_clumps, 55)

        fuzziness = _clumping_fuzziness(block.get_int("clumping_factor", 15))

        eligible = np.ones((size, size), dtype=bool)
        if base_slot is not None:
            eligible &= raw_terrain == base_slot
        elif not target_t.is_water:
            eligible &= ~registry.is_water_mask(raw_terrain)

        hlim = block.get_ints("height_limits")
        if len(hlim) >= 2:
            lo_h, hi_h = min(hlim[0], hlim[1]), max(hlim[0], hlim[1])
            eligible &= (rounded_elev >= lo_h) & (rounded_elev <= hi_h)

        if block.has_flag("set_flat_terrain_only"):
            if flat_mask is None:
                flat_mask = _flat_terrain_mask(elevation)
            eligible &= flat_mask

        if block.has_flag("set_avoid_player_start_areas"):
            avoid_r = float(block.get_int("set_avoid_player_start_areas", 0) or 13)
            for ps in player_starts:
                eligible &= ((xx - ps.x) ** 2 + (yy - ps.y) ** 2) > avoid_r**2

        spacing = block.get_int("spacing_to_other_terrain_types", 0)
        if spacing > 0 and base_slot is not None:
            other = raw_terrain != base_slot
            if other.any():
                eligible &= ~_fast_dilate_box(other, min(spacing, 12))

        for key, vals in block.multi_attrs:
            if key == "spacing_to_specific_terrain" and len(vals) >= 2:
                spec_slot = registry.lookup(vals[0])
                spec_dist = max(0, min(12, _safe_int(vals[1], 0)))
                if spec_slot is not None and spec_dist > 0:
                    spec_mask = raw_terrain == spec_slot
                    if spec_mask.any():
                        eligible &= ~_fast_dilate_box(spec_mask, spec_dist)

        if land_pct >= 95:
            raw_terrain[eligible] = target_slot
            continue

        ys, xs = np.where(eligible)
        if len(xs) == 0:
            continue

        clump_tiles = max(12.0, total_target / max(1, num_clumps))
        clump_r = max(2.2, min(size * 0.24, math.sqrt(clump_tiles / math.pi)))

        # Place clumps with mild spread
        centers: list[tuple[float, float]] = []
        min_center_dist = max(3.0, clump_r * 0.9)
        for _ in range(num_clumps):
            chosen = None
            for _try in range(15):
                idx = rng.randrange(len(xs))
                cx, cy = float(xs[idx]), float(ys[idx])
                if all(math.hypot(cx - ox, cy - oy) >= min_center_dist for ox, oy in centers):
                    chosen = (cx, cy)
                    break
            if chosen is None:
                idx = rng.randrange(len(xs))
                chosen = (float(xs[idx]), float(ys[idx]))
            centers.append(chosen)

            r_i = clump_r * rng.uniform(0.75, 1.3)
            _paint_organic_blob(
                raw_terrain,
                chosen[0],
                chosen[1],
                r_i,
                target_slot,
                noise,
                eligible,
                fuzziness=fuzziness,
            )

    return custom_beach


def _route_connection_path(
    p1: tuple[float, float],
    p2: tuple[float, float],
    cost_grid: np.ndarray,
    size: int,
    step: int,
) -> list[tuple[float, float]]:
    """Compute a low-cost 8-connected path on a coarse grid using Dijkstra."""
    gh, gw = cost_grid.shape
    sx = max(0, min(gw - 1, int(round(p1[0] / step))))
    sy = max(0, min(gh - 1, int(round(p1[1] / step))))
    gx = max(0, min(gw - 1, int(round(p2[0] / step))))
    gy = max(0, min(gh - 1, int(round(p2[1] / step))))

    if sx == gx and sy == gy:
        return [p1, p2]

    start = sy * gw + sx
    goal = gy * gw + gx
    total = gh * gw
    flat_cost = cost_grid.ravel().tolist()

    dist = [float("inf")] * total
    prev = [-1] * total
    dist[start] = 0.0
    heap: list[tuple[float, int]] = [(0.0, start)]

    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142135),
        (1, -1, 1.4142135),
        (-1, 1, 1.4142135),
        (1, 1, 1.4142135),
    )

    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        if node == goal:
            break
        ny_base, nx_base = divmod(node, gw)
        for dx, dy, mult in neighbors:
            nx = nx_base + dx
            ny = ny_base + dy
            if 0 <= nx < gw and 0 <= ny < gh:
                if dx != 0 and dy != 0:
                    if flat_cost[ny_base * gw + nx] >= 500.0 or flat_cost[ny * gw + nx_base] >= 500.0:
                        continue
                nxt = ny * gw + nx
                nd = d + flat_cost[nxt] * mult
                if nd < dist[nxt]:
                    dist[nxt] = nd
                    prev[nxt] = node
                    heapq.heappush(heap, (nd, nxt))

    if prev[goal] == -1:
        return [p1, p2]

    half_off = (step - 1) * 0.5
    chain: list[tuple[float, float]] = []
    cur = goal
    while cur != -1:
        cy, cx = divmod(cur, gw)
        chain.append((float(min(size - 1, cx * step + half_off)), float(min(size - 1, cy * step + half_off))))
        if cur == start:
            break
        cur = prev[cur]
    chain.reverse()
    chain[0] = p1
    chain[-1] = p2
    return chain


def _stamp_path_mask(
    waypoints: list[tuple[float, float]],
    size: int,
    radius: float,
) -> np.ndarray:
    """Rasterize circular brush strokes along waypoints using local bounding boxes."""
    mask = np.zeros((size, size), dtype=bool)
    r = max(0.75, min(8.0, radius))
    r2 = r * r
    ri = int(math.ceil(r))

    def _stamp_pt(px: float, py: float) -> None:
        x0 = max(0, int(math.floor(px)) - ri)
        x1 = min(size, int(math.ceil(px)) + ri + 1)
        y0 = max(0, int(math.floor(py)) - ri)
        y1 = min(size, int(math.ceil(py)) + ri + 1)
        if x0 >= x1 or y0 >= y1:
            return
        ly, lx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] |= ((lx - px) ** 2 + (ly - py) ** 2) <= r2

    for i in range(len(waypoints)):
        x_a, y_a = waypoints[i]
        if i == 0:
            _stamp_pt(x_a, y_a)
            continue
        x_prev, y_prev = waypoints[i - 1]
        seg_len = math.hypot(x_a - x_prev, y_a - y_prev)
        sub_steps = max(1, int(math.ceil(seg_len / max(0.75, r * 0.6))))
        for s in range(1, sub_steps + 1):
            t = s / sub_steps
            _stamp_pt(x_prev + (x_a - x_prev) * t, y_prev + (y_a - y_prev) * t)
    return mask


def _generate_connections(
    script: RMSScript,
    raw_terrain: np.ndarray,
    registry: _TerrainRegistry,
    player_starts: list[PlayerStart],
    land_anchors: list[tuple[float, float]],
    rng: random.Random,
) -> None:
    if not script.connection_blocks or (len(player_starts) < 2 and not land_anchors):
        return
    size = raw_terrain.shape[0]
    step = 2 if size <= 160 else 3
    is_grouped = any(k == "grouped_by_team" for k, _ in script.player_setup)

    for block in script.connection_blocks:
        default_dst_str = block.get_str("default_terrain_replacement")
        default_dst_slot = registry.intern(default_dst_str) if default_dst_str else None

        replacements: list[tuple[int, int]] = []
        size_by_slot: dict[int, float] = {}
        cost_by_slot: dict[int, int] = {}
        has_explicit = False

        for key, vals in block.multi_attrs:
            if key == "replace_terrain" and len(vals) >= 2:
                has_explicit = True
                src_slot = registry.lookup(vals[0])
                if src_slot is None:
                    continue
                dst_slot = registry.intern(vals[1])
                replacements.append((src_slot, dst_slot))
            elif key == "terrain_size" and len(vals) >= 2:
                t_slot = registry.lookup(vals[0])
                if t_slot is not None:
                    raw_r = _safe_int(vals[1], 2)
                    size_by_slot[t_slot] = 0.85 if raw_r == 0 else float(max(0.8, min(8.0, raw_r)))
            elif key == "terrain_cost" and len(vals) >= 2:
                t_slot = registry.lookup(vals[0])
                if t_slot is not None:
                    cost_by_slot[t_slot] = _safe_int(vals[1], 1)

        # Build pairs of (x, y) endpoints to connect
        pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        cmd = block.command
        if cmd == "create_connect_teams_lands":
            for i in range(len(player_starts)):
                for j in range(i + 1, len(player_starts)):
                    if player_starts[i].team_id == player_starts[j].team_id:
                        pairs.append(
                            (
                                (player_starts[i].x, player_starts[i].y),
                                (player_starts[j].x, player_starts[j].y),
                            )
                        )
        elif cmd == "create_connect_to_nonplayer_land":
            if land_anchors and player_starts:
                for ps in player_starts:
                    nearest = min(land_anchors, key=lambda a: (a[0] - ps.x) ** 2 + (a[1] - ps.y) ** 2)
                    pairs.append(((ps.x, ps.y), nearest))
            else:
                for i in range(len(player_starts)):
                    p_a = player_starts[i]
                    p_b = player_starts[(i + 1) % len(player_starts)]
                    pairs.append(((p_a.x, p_a.y), (p_b.x, p_b.y)))
        elif cmd in ("create_connect_all_lands", "create_connect_land_zones", "create_connect_same_land_zones"):
            if len(player_starts) >= 2:
                for i in range(len(player_starts)):
                    p_a = player_starts[i]
                    p_b = player_starts[(i + 1) % len(player_starts)]
                    pairs.append(((p_a.x, p_a.y), (p_b.x, p_b.y)))
                if len(player_starts) >= 4:
                    pairs.append(
                        (
                            (player_starts[0].x, player_starts[0].y),
                            (player_starts[len(player_starts) // 2].x, player_starts[len(player_starts) // 2].y),
                        )
                    )
            if land_anchors and player_starts:
                extra = 0
                for ps in player_starts:
                    if extra >= 6:
                        break
                    nearest = min(land_anchors, key=lambda a: (a[0] - ps.x) ** 2 + (a[1] - ps.y) ** 2)
                    pairs.append(((ps.x, ps.y), nearest))
                    extra += 1
        else:
            if is_grouped and len(player_starts) >= 2:
                t1 = [ps for ps in player_starts if ps.team_id == 1]
                t2 = [ps for ps in player_starts if ps.team_id != 1]
                for group in (t1, t2):
                    for i in range(len(group) - 1):
                        pairs.append(((group[i].x, group[i].y), (group[i + 1].x, group[i + 1].y)))
                if t1 and t2:
                    if land_anchors:
                        cx_mid = size * 0.5
                        cy_mid = size * 0.5
                        mid_a = min(land_anchors, key=lambda a: (a[0] - cx_mid) ** 2 + (a[1] - cy_mid) ** 2)
                        p1_mid = min(t1, key=lambda p: (p.x - mid_a[0]) ** 2 + (p.y - mid_a[1]) ** 2)
                        p2_mid = min(t2, key=lambda p: (p.x - mid_a[0]) ** 2 + (p.y - mid_a[1]) ** 2)
                        pairs.append(((p1_mid.x, p1_mid.y), mid_a))
                        pairs.append((mid_a, (p2_mid.x, p2_mid.y)))
                    else:
                        best_pair = min(
                            ((a, b) for a in t1 for b in t2),
                            key=lambda ab: (ab[0].x - ab[1].x) ** 2 + (ab[0].y - ab[1].y) ** 2,
                        )
                        pairs.append(((best_pair[0].x, best_pair[0].y), (best_pair[1].x, best_pair[1].y)))
            else:
                for i in range(len(player_starts)):
                    p_a = player_starts[i]
                    p_b = player_starts[(i + 1) % len(player_starts)]
                    pairs.append(((p_a.x, p_a.y), (p_b.x, p_b.y)))
                if len(player_starts) >= 4:
                    pairs.append(
                        (
                            (player_starts[0].x, player_starts[0].y),
                            (player_starts[len(player_starts) // 2].x, player_starts[len(player_starts) // 2].y),
                        )
                    )

        if not pairs:
            continue

        # Prepare coarse cost grid if weighted pathing is requested
        cost_grid: np.ndarray | None = None
        jitter: np.ndarray | None = None
        pad_h = (step - (size % step)) % step
        pad_w = (step - (size % step)) % step
        gh = (size + pad_h) // step
        gw = (size + pad_w) // step
        if cost_by_slot:
            n_slots = len(registry.slot_to_kind)
            lut = np.ones(n_slots, dtype=np.float32)
            for s_idx in range(n_slots):
                if registry.slot_is_water[s_idx]:
                    lut[s_idx] = 8.0
                elif registry.slot_is_forest[s_idx]:
                    lut[s_idx] = 4.0
                else:
                    lut[s_idx] = 1.0
            for s_idx, raw_cost in cost_by_slot.items():
                if raw_cost == 0:
                    lut[s_idx] = 500.0
                else:
                    lut[s_idx] = max(0.5, float(raw_cost))
            full_cost = lut[raw_terrain]
            if pad_h or pad_w:
                full_cost = np.pad(full_cost, ((0, pad_h), (0, pad_w)), mode="edge")
            cost_grid = full_cost.reshape(gh, step, gw, step).max(axis=(1, 3))
            jitter = np.fromiter(
                (rng.uniform(0.0, 0.35) for _ in range(gh * gw)),
                dtype=np.float32,
                count=gh * gw,
            ).reshape((gh, gw))
            cost_grid = cost_grid + jitter

        if not has_explicit and default_dst_slot is None:
            road_slot = registry.intern("ROAD")
            shallow_slot = registry.intern("SHALLOW")
            forest_mask = registry.is_forest_mask(raw_terrain)
            water_mask = registry.is_water_mask(raw_terrain)
        else:
            road_slot = shallow_slot = -1
            forest_mask = None
            water_mask = None

        orig_terrain = raw_terrain.copy() if has_explicit else None

        for p1, p2 in pairs:
            if cost_grid is not None:
                waypoints = _route_connection_path(p1, p2, cost_grid, size, step)
            else:
                mx = (p1[0] + p2[0]) * 0.5 + rng.uniform(-size * 0.08, size * 0.08)
                my = (p1[1] + p2[1]) * 0.5 + rng.uniform(-size * 0.08, size * 0.08)
                n_steps = max(10, int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * 0.5))
                waypoints = [
                    (
                        (1 - t) ** 2 * p1[0] + 2 * (1 - t) * t * mx + t**2 * p2[0],
                        (1 - t) ** 2 * p1[1] + 2 * (1 - t) * t * my + t**2 * p2[1],
                    )
                    for t in (s / n_steps for s in range(n_steps + 1))
                ]

            carved_mask: np.ndarray | None = np.zeros((size, size), dtype=bool) if cost_grid is not None else None
            if not has_explicit:
                default_r = 2.3
                if default_dst_slot is not None:
                    default_r = size_by_slot.get(default_dst_slot, 2.3)
                    pm = _stamp_path_mask(waypoints, size, default_r)
                    raw_terrain[pm] = default_dst_slot
                    if carved_mask is not None:
                        carved_mask |= pm
                else:
                    assert forest_mask is not None and water_mask is not None
                    pm = _stamp_path_mask(waypoints, size, default_r)
                    raw_terrain[pm & forest_mask] = road_slot
                    raw_terrain[pm & water_mask] = shallow_slot
                    if carved_mask is not None:
                        carved_mask |= pm & (forest_mask | water_mask)
            else:
                assert orig_terrain is not None
                masks_by_r: dict[float, np.ndarray] = {}
                for src_slot, dst_slot in replacements:
                    r = size_by_slot.get(src_slot, size_by_slot.get(dst_slot, 2.3))
                    pm = masks_by_r.get(r)
                    if pm is None:
                        pm = _stamp_path_mask(waypoints, size, r)
                        masks_by_r[r] = pm
                    hit = pm & (orig_terrain == src_slot)
                    raw_terrain[hit] = dst_slot
                    if carved_mask is not None:
                        carved_mask |= hit

            if cost_grid is not None and jitter is not None and carved_mask is not None and carved_mask.any():
                cm_pad = (
                    np.pad(carved_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
                    if (pad_h or pad_w)
                    else carved_mask
                )
                carved_coarse = cm_pad.reshape(gh, step, gw, step).any(axis=(1, 3))
                cost_grid[carved_coarse] = np.minimum(
                    cost_grid[carved_coarse],
                    1.0 + jitter[carved_coarse],
                )


def _place_wall_ring(
    kind: ObjectKind,
    ps: PlayerStart,
    radius: float,
    size: int,
    terrain: np.ndarray,
    objects: list[MapObject],
) -> None:
    """Place a stylized octagonal/square wall ring around a player's starting base."""
    r = max(10.0, min(22.0, radius))
    water = _is_water_array(terrain)
    n_pts = int(2 * math.pi * r / 1.4)
    for i in range(n_pts):
        ang = (2.0 * math.pi * i) / n_pts
        # Octagonal chamfered square feel (iconic Arena look!)
        ca, sa = math.cos(ang), math.sin(ang)
        denom = max(abs(ca), abs(sa), (abs(ca) + abs(sa)) * 0.72)
        wx = ps.x + (ca / denom) * r
        wy = ps.y + (sa / denom) * r
        ix, iy = int(round(wx)), int(round(wy))
        if 2 <= ix < size - 2 and 2 <= iy < size - 2 and not water[iy, ix]:
            objects.append(MapObject(kind=kind, x=wx, y=wy, player_id=ps.player_id, raw_name=kind.value))


def _rasterize_cliff_mask(cliffs: list[CliffSegment], size: int, radius: float = 1.5) -> np.ndarray:
    """Rasterize cliff polylines onto a boolean mask for avoid_cliff_zone checks."""
    mask = np.zeros((size, size), dtype=bool)
    if not cliffs:
        return mask
    r2 = radius * radius
    ri = int(math.ceil(radius))
    for seg in cliffs:
        pts = seg.points
        for i in range(len(pts)):
            x_a, y_a = pts[i]
            if i == 0:
                x0, x1 = max(0, int(x_a) - ri), min(size, int(x_a) + ri + 1)
                y0, y1 = max(0, int(y_a) - ri), min(size, int(y_a) + ri + 1)
                if x0 < x1 and y0 < y1:
                    ly, lx = np.ogrid[y0:y1, x0:x1]
                    mask[y0:y1, x0:x1] |= ((lx - x_a) ** 2 + (ly - y_a) ** 2) <= r2
                continue
            x_p, y_p = pts[i - 1]
            steps = max(1, int(math.ceil(math.hypot(x_a - x_p, y_a - y_p))))
            for s in range(1, steps + 1):
                t = s / steps
                px = x_p + (x_a - x_p) * t
                py = y_p + (y_a - y_p) * t
                x0, x1 = max(0, int(px) - ri), min(size, int(px) + ri + 1)
                y0, y1 = max(0, int(py) - ri), min(size, int(py) + ri + 1)
                if x0 < x1 and y0 < y1:
                    ly, lx = np.ogrid[y0:y1, x0:x1]
                    mask[y0:y1, x0:x1] |= ((lx - px) ** 2 + (ly - py) ** 2) <= r2
    return mask


_TREE_OBJECT_KINDS = frozenset(
    {
        ObjectKind.TREE_OAK,
        ObjectKind.TREE_PINE,
        ObjectKind.TREE_PALM,
        ObjectKind.TREE_JUNGLE,
        ObjectKind.TREE_SNOW,
        ObjectKind.TREE_BAMBOO,
        ObjectKind.STRAGGLER_TREE,
    }
)


def _resolve_object_with_groups(
    token: str | None,
    object_groups: dict[str, list[tuple[str, int]]],
    consts: dict[str, str],
    rng: random.Random,
) -> ObjectKind | None:
    if not token:
        return None
    members = object_groups.get(token.upper())
    if members:
        resolvable: list[tuple[ObjectKind, int]] = []
        for member_tok, weight in members:
            mk = resolve_object(member_tok, consts)
            if mk is not None and weight > 0:
                resolvable.append((mk, weight))
        if resolvable:
            total_w = sum(w for _, w in resolvable)
            pick = rng.randrange(total_w)
            acc = 0
            for mk, w in resolvable:
                acc += w
                if pick < acc:
                    return mk
            return resolvable[-1][0]
    return resolve_object(token, consts)


def _generate_objects(
    script: RMSScript,
    terrain: np.ndarray,
    raw_terrain: np.ndarray,
    registry: _TerrainRegistry,
    land_id_grid: np.ndarray,
    land_id_origins: dict[int, list[tuple[float, float]]],
    cliffs: list[CliffSegment],
    player_starts: list[PlayerStart],
    rng: random.Random,
) -> list[MapObject]:
    size = terrain.shape[0]
    objects: list[MapObject] = []
    water = _is_water_array(terrain)
    forest = _is_forest_array(terrain)
    cliff_mask = _rasterize_cliff_mask(cliffs, size)
    forest_dilated: dict[int, np.ndarray] = {}
    cliff_dilated: dict[int, np.ndarray] = {}
    actor_areas: dict[int, np.ndarray] = {}
    object_groups: dict[str, list[tuple[str, int]]] = {}
    yy, xx = np.ogrid[:size, :size]

    def _stamp_actor_area(aa_id: int, cx: float, cy: float, radius: int) -> None:
        if aa_id < 0:
            return
        area = actor_areas.get(aa_id)
        if area is None:
            area = np.zeros((size, size), dtype=bool)
            actor_areas[aa_id] = area
        r = max(0.5, float(radius))
        r2 = r * r
        ri = int(math.ceil(r))
        x0 = max(0, int(math.floor(cx)) - ri)
        x1 = min(size, int(math.ceil(cx)) + ri + 1)
        y0 = max(0, int(math.floor(cy)) - ri)
        y1 = min(size, int(math.ceil(cy)) + ri + 1)
        if x0 < x1 and y0 < y1:
            ly, lx = np.ogrid[y0:y1, x0:x1]
            area[y0:y1, x0:x1] |= ((lx - cx) ** 2 + (ly - cy) ** 2) <= r2

    def _get_forest_zone(dist: int) -> np.ndarray:
        d = max(0, min(12, dist))
        cached = forest_dilated.get(d)
        if cached is None:
            cached = _fast_dilate_box(forest, d) if d > 0 else forest
            forest_dilated[d] = cached
        return cached

    def _get_cliff_zone(dist: int) -> np.ndarray:
        d = max(0, min(12, dist))
        cached = cliff_dilated.get(d)
        if cached is None:
            cached = _fast_dilate_box(cliff_mask, d) if d > 0 else cliff_mask
            cliff_dilated[d] = cached
        return cached

    def _base_terrain_mask(
        emit_kind: ObjectKind | None,
        req_t_str: str | None,
    ) -> np.ndarray:
        if req_t_str is not None:
            req_slot = registry.lookup(req_t_str)
            if req_slot is not None:
                return raw_terrain == req_slot
            return terrain == int(resolve_terrain(req_t_str, script.consts))
        if emit_kind is None:
            return np.ones((size, size), dtype=bool)
        if emit_kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
            return water
        if emit_kind in _TREE_OBJECT_KINDS:
            return ~water
        return ~water & ~forest

    def _build_cand_mask(
        emit_kind: ObjectKind | None,
        req_t_str: str | None,
        edge_margin: int,
        land_id_req: int | None,
        avoid_forest: int,
        avoid_cliff: int,
        avoid_aa_ids: list[int],
        in_aa_ids: list[int],
    ) -> np.ndarray:
        cand = _base_terrain_mask(emit_kind, req_t_str).copy()
        if edge_margin > 0:
            cand[:edge_margin, :] = False
            cand[size - edge_margin :, :] = False
            cand[:, :edge_margin] = False
            cand[:, size - edge_margin :] = False
        if land_id_req is not None:
            cand &= land_id_grid == land_id_req
        if avoid_forest > 0 and forest.any():
            cand &= ~_get_forest_zone(avoid_forest)
        if avoid_cliff > 0 and cliff_mask.any():
            cand &= ~_get_cliff_zone(avoid_cliff)
        for aid in avoid_aa_ids:
            aa = actor_areas.get(aid)
            if aa is not None:
                cand &= ~aa
        for aid in in_aa_ids:
            aa = actor_areas.get(aid)
            if aa is None or not aa.any():
                cand.fill(False)
                return cand
            cand &= aa
        return cand

    for block in script.object_blocks:
        if block.command == "create_object_group":
            if block.arg:
                members: list[tuple[str, int]] = []
                for key, vals in block.multi_attrs:
                    if key == "add_object" and vals:
                        weight = max(1, _safe_int(vals[1], 1)) if len(vals) >= 2 else 1
                        members.append((vals[0], weight))
                if members:
                    object_groups[block.arg.upper()] = members
            continue

        if not block.arg:
            continue

        primary_kind = _resolve_object_with_groups(block.arg, object_groups, script.consts, rng)
        second_str = block.get_str("second_object")
        second_kind = _resolve_object_with_groups(second_str, object_groups, script.consts, rng) if second_str else None
        if primary_kind is None and second_kind is not None:
            emit_kind: ObjectKind | None = second_kind
            extra_kind: ObjectKind | None = None
            raw_label = second_str or block.arg
        else:
            emit_kind = primary_kind
            extra_kind = (
                second_kind
                if (primary_kind is not None and second_kind is not None and second_kind != primary_kind)
                else None
            )
            raw_label = block.arg

        has_actor_area = "actor_area" in block.attrs
        aa_id = block.get_int("actor_area", -1) if has_actor_area else -1
        aa_radius = max(0, min(size, block.get_int("actor_area_radius", 0))) if has_actor_area else 0

        if emit_kind is None and not has_actor_area:
            continue

        raw_num_objs = max(1, block.get_int("number_of_objects", 1))
        num_groups = max(1, block.get_int("number_of_groups", 1))
        min_d = float(block.get_int("min_distance_to_players", 0))
        max_d = float(block.get_int("max_distance_to_players", 0))
        grp_r = max(1.5, float(block.get_int("group_placement_radius", 3)))
        for_every_player = block.has_flag("set_place_for_every_player")
        req_t_str = block.get_str("terrain_to_place_on")
        land_id_req = block.get_int("place_on_specific_land_id") if "place_on_specific_land_id" in block.attrs else None
        avoid_forest = max(0, min(12, block.get_int("avoid_forest_zone", 0)))
        avoid_cliff = max(0, min(12, block.get_int("avoid_cliff_zone", 0)))
        edge_margin = max(2, min(size // 4, block.get_int("min_distance_to_map_edge", 2)))
        find_closest = block.has_flag("find_closest")
        avoid_aa_ids = [
            _safe_int(vals[0], -1)
            for key, vals in block.multi_attrs
            if key == "avoid_actor_area" and vals
        ]
        in_aa_ids = [
            _safe_int(vals[0], -1)
            for key, vals in block.multi_attrs
            if key == "actor_area_to_place_in" and vals
        ]

        # Fast paths for zero-render placeholder actor-area markers (e.g. 649 / 647).
        if emit_kind is None and has_actor_area:
            if for_every_player and min_d == 0 and max_d == 0:
                for ps in player_starts:
                    _stamp_actor_area(aa_id, ps.x, ps.y, aa_radius)
                continue
            if (
                not for_every_player
                and land_id_req is not None
                and min_d == 0
                and max_d == 0
                and land_id_req in land_id_origins
            ):
                for ox, oy in land_id_origins[land_id_req]:
                    _stamp_actor_area(aa_id, ox, oy, aa_radius)
                continue
            if not for_every_player and raw_num_objs >= 200:
                cand_mask = _build_cand_mask(
                    None,
                    req_t_str,
                    0,
                    land_id_req,
                    avoid_forest,
                    avoid_cliff,
                    avoid_aa_ids,
                    in_aa_ids,
                )
                if cand_mask.any():
                    dil = _fast_dilate_box(cand_mask, min(aa_radius, 24)) if aa_radius > 0 else cand_mask
                    existing = actor_areas.get(aa_id)
                    if existing is None:
                        actor_areas[aa_id] = dil.copy()
                    else:
                        existing |= dil
                continue

        # Cap extreme counts for crisp preview legibility
        num_objs = min(raw_num_objs, 14)
        num_groups = min(num_groups, 24)

        if emit_kind in (ObjectKind.STONE_WALL, ObjectKind.PALISADE_WALL) and for_every_player:
            wall_r = min_d if min_d > 5 else 15.0
            for ps in player_starts:
                _place_wall_ring(emit_kind, ps, wall_r, size, terrain, objects)
                if has_actor_area:
                    _stamp_actor_area(aa_id, ps.x, ps.y, max(aa_radius, int(round(wall_r))))
            continue

        cand_mask = _build_cand_mask(
            emit_kind,
            req_t_str,
            edge_margin,
            land_id_req,
            avoid_forest,
            avoid_cliff,
            avoid_aa_ids,
            in_aa_ids,
        )

        def _valid_pt(x: float, y: float) -> bool:
            ix, iy = int(round(x)), int(round(y))
            if not (0 <= ix < size and 0 <= iy < size):
                return False
            return bool(cand_mask[iy, ix])

        def _emit_at(ox: float, oy: float, owner_id: int | None) -> None:
            if emit_kind is not None:
                objects.append(MapObject(kind=emit_kind, x=ox, y=oy, player_id=owner_id, raw_name=raw_label))
                if extra_kind is not None:
                    objects.append(
                        MapObject(
                            kind=extra_kind,
                            x=ox,
                            y=oy,
                            player_id=owner_id,
                            raw_name=second_str or raw_label,
                        )
                    )
            if has_actor_area:
                _stamp_actor_area(aa_id, ox, oy, aa_radius)

        if for_every_player:
            use_constrained = bool(avoid_aa_ids or in_aa_ids or land_id_req is not None or find_closest)
            for ps in player_starts:
                owner_id = None if block.has_flag("set_gaia_object_only") else ps.player_id
                if emit_kind == ObjectKind.TOWN_CENTER:
                    _emit_at(ps.x, ps.y, ps.player_id)
                    continue

                if min_d == 0 and max_d == 0 and not use_constrained:
                    _emit_at(ps.x, ps.y, owner_id)
                    continue

                lo = max(0.0 if (min_d == 0 and max_d == 0) else 2.0, min_d)
                hi = max(lo + (0.0 if max_d == 0 and min_d == 0 else 2.0), max_d if max_d > 0 else lo + 8.0)

                if use_constrained:
                    dist2 = (xx - ps.x) ** 2 + (yy - ps.y) ** 2
                    ring_mask = cand_mask & (dist2 >= lo * lo) & (dist2 <= (hi * hi if max_d > 0 else (size * size * 2)))
                    rys, rxs = np.where(ring_mask)
                    if len(rxs) == 0:
                        continue
                    placed_centers: list[tuple[float, float]] = []
                    min_sep = float(
                        max(
                            block.get_int("temp_min_distance_group_placement", 0),
                            block.get_int("min_distance_group_placement", 0),
                        )
                    )
                    for _g in range(num_groups):
                        if find_closest:
                            d2_sub = (rxs - ps.x) ** 2 + (rys - ps.y) ** 2
                            if placed_centers and min_sep > 0:
                                ok = np.ones(len(rxs), dtype=bool)
                                for ox, oy in placed_centers:
                                    ok &= ((rxs - ox) ** 2 + (rys - oy) ** 2) >= min_sep * min_sep
                                if not ok.any():
                                    break
                                d2_sub = np.where(ok, d2_sub, np.inf)
                            best = int(np.argmin(d2_sub))
                            cx, cy = float(rxs[best]), float(rys[best])
                        else:
                            chosen = None
                            for _attempt in range(25):
                                pick = rng.randrange(len(rxs))
                                tx, ty = float(rxs[pick]), float(rys[pick])
                                if min_sep <= 0 or all(math.hypot(tx - ox, ty - oy) >= min_sep for ox, oy in placed_centers):
                                    chosen = (tx, ty)
                                    break
                            if chosen is None:
                                pick = rng.randrange(len(rxs))
                                chosen = (float(rxs[pick]), float(rys[pick]))
                            cx, cy = chosen
                        placed_centers.append((cx, cy))
                        for i in range(num_objs):
                            if i == 0:
                                ox, oy = cx, cy
                            else:
                                a2 = rng.uniform(0.0, 2.0 * math.pi)
                                r2 = rng.uniform(0.8, grp_r)
                                ox, oy = cx + math.cos(a2) * r2, cy + math.sin(a2) * r2
                            if _valid_pt(ox, oy):
                                _emit_at(ox, oy, owner_id)
                else:
                    for _g in range(num_groups):
                        placed_center = None
                        for _attempt in range(25):
                            ang = rng.uniform(0.0, 2.0 * math.pi)
                            dist = rng.uniform(lo, hi)
                            cx = ps.x + math.cos(ang) * dist
                            cy = ps.y + math.sin(ang) * dist
                            if _valid_pt(cx, cy):
                                placed_center = (cx, cy)
                                break
                        if placed_center is None:
                            continue
                        cx, cy = placed_center
                        for i in range(num_objs):
                            if i == 0:
                                ox, oy = cx, cy
                            else:
                                a2 = rng.uniform(0.0, 2.0 * math.pi)
                                r2 = rng.uniform(0.8, grp_r)
                                ox, oy = cx + math.cos(a2) * r2, cy + math.sin(a2) * r2
                            if _valid_pt(ox, oy):
                                _emit_at(ox, oy, owner_id)
        else:
            # Neutral / global objects (Relics, Gold Rush center gold, Fish, Wolves, etc.)
            total_groups = num_groups if num_groups > 1 else (num_objs if emit_kind == ObjectKind.RELIC else 1)
            per_group = 1 if (emit_kind == ObjectKind.RELIC and num_groups == 1) else num_objs

            if min_d > 0 and player_starts:
                for ps in player_starts:
                    cand_mask &= ((xx - ps.x) ** 2 + (yy - ps.y) ** 2) >= min_d**2

            ys, xs = np.where(cand_mask)
            if len(xs) == 0:
                continue

            min_group_sep = float(
                max(
                    block.get_int("temp_min_distance_group_placement", 0),
                    block.get_int("min_distance_group_placement", 0),
                    8 if ("temp_min_distance_group_placement" not in block.attrs and "min_distance_group_placement" not in block.attrs) else 0,
                )
            )
            placed_centers_g: list[tuple[float, float]] = []

            for _g in range(total_groups):
                chosen = None
                for _attempt in range(30):
                    idx = rng.randrange(len(xs))
                    cx, cy = float(xs[idx]), float(ys[idx])
                    if all(math.hypot(cx - ox, cy - oy) >= min_group_sep for ox, oy in placed_centers_g):
                        chosen = (cx, cy)
                        break
                if chosen is None:
                    idx = rng.randrange(len(xs))
                    chosen = (float(xs[idx]), float(ys[idx]))
                placed_centers_g.append(chosen)
                cx, cy = chosen
                for i in range(per_group):
                    if i == 0:
                        ox, oy = cx, cy
                    else:
                        a2 = rng.uniform(0.0, 2.0 * math.pi)
                        r2 = rng.uniform(0.8, grp_r)
                        ox, oy = cx + math.cos(a2) * r2, cy + math.sin(a2) * r2
                    if _valid_pt(ox, oy):
                        _emit_at(ox, oy, None)

    # Ensure every player has a TC marker if none was emitted
    has_tc = any(obj.kind == ObjectKind.TOWN_CENTER for obj in objects)
    if not has_tc:
        for ps in player_starts:
            objects.append(MapObject(kind=ObjectKind.TOWN_CENTER, x=ps.x, y=ps.y, player_id=ps.player_id))

    return objects


def _resample_nearest(arr: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbor resize of a square 2D integer array using pure NumPy."""
    src_n = arr.shape[0]
    if src_n == size:
        return arr.copy()
    idx = np.clip(np.round(np.linspace(0, src_n - 1, size)).astype(np.int32), 0, src_n - 1)
    return arr[idx[:, None], idx[None, :]].copy()


def _resample_bilinear(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize of a square 2D float32 array using pure NumPy."""
    src_n = arr.shape[0]
    if src_n == size:
        return arr.copy()
    coords = np.linspace(0.0, float(src_n - 1), size, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32)
    i1 = np.minimum(i0 + 1, src_n - 1)
    f = coords - i0
    c00 = arr[i0[:, None], i0[None, :]]
    c10 = arr[i1[:, None], i0[None, :]]
    c01 = arr[i0[:, None], i1[None, :]]
    c11 = arr[i1[:, None], i1[None, :]]
    top = c00 * (1.0 - f[None, :]) + c01 * f[None, :]
    bot = c10 * (1.0 - f[None, :]) + c11 * f[None, :]
    return (top * (1.0 - f[:, None]) + bot * f[:, None]).astype(np.float32)


def generate_map_from_rms(
    script: RMSScript,
    *,
    map_size: MapSize = MapSize.MEDIUM,
    players: int = 4,
    seed: int = 42,
    source_path: str | None = None,
) -> MapGrid:
    """Generate a complete deterministic preview MapGrid from a parsed RMSScript."""
    size = map_size.tiles
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    registry = _TerrainRegistry(script.consts)
    scenario_objects: list[MapObject] = []
    companion_used = False
    land_id_origins: dict[int, list[tuple[float, float]]] = {}

    if not script.land_blocks and source_path:
        from aoe2previewz.formats.scenario import find_companion_scenario, load_scenario_raw

        comp_path = find_companion_scenario(Path(source_path))
        if comp_path is not None:
            scx = load_scenario_raw(comp_path)
            resampled_ids = _resample_nearest(scx.terrain_ids, size)
            raw_terrain = np.empty((size, size), dtype=np.uint16)
            for tid in np.unique(resampled_ids):
                slot = registry.intern(str(int(tid)))
                raw_terrain[resampled_ids == tid] = slot
            base_elevation = np.clip(_resample_bilinear(scx.elevation, size), 0.0, 7.0)
            land_id_grid = np.full((size, size), -1, dtype=np.int32)
            scale = float(size) / float(max(1, scx.size))
            player_starts = [
                PlayerStart(
                    player_id=ps.player_id,
                    x=max(2.0, min(size - 2.0, ps.x * scale)),
                    y=max(2.0, min(size - 2.0, ps.y * scale)),
                    team_id=ps.team_id,
                )
                for ps in scx.player_starts[:players]
            ]
            scenario_objects = [
                MapObject(
                    kind=o.kind,
                    x=max(1.0, min(size - 1.0, o.x * scale)),
                    y=max(1.0, min(size - 1.0, o.y * scale)),
                    player_id=o.player_id,
                    raw_name=o.raw_name,
                )
                for o in scx.objects
                if o.player_id is None or o.player_id <= players
            ]
            land_anchors: list[tuple[float, float]] = []
            companion_used = True

    if not companion_used:
        raw_terrain, base_elevation, land_id_grid, player_starts, land_anchors, land_id_origins = _generate_lands(
            script, registry, size, players, rng, np_rng
        )
    elevation = _generate_elevation(
        script, raw_terrain, registry, base_elevation, player_starts, rng, np_rng
    )
    cliffs = _generate_cliffs(script, registry.is_water_mask(raw_terrain), player_starts, rng)
    custom_beach = _generate_terrains(
        script, raw_terrain, elevation, registry, player_starts, rng, np_rng
    )
    _generate_connections(script, raw_terrain, registry, player_starts, land_anchors, rng)
    terrain = registry.finalize(raw_terrain)
    # Apply coastline beaches after terrain & connection passes finish
    _add_coastline_beaches(terrain, beach_kind=custom_beach)
    elevation[_is_water_array(terrain)] = 0.0
    objects = _generate_objects(
        script,
        terrain,
        raw_terrain,
        registry,
        land_id_grid,
        land_id_origins,
        cliffs,
        player_starts,
        rng,
    )
    if scenario_objects:
        scx_has_tc = any(o.kind == ObjectKind.TOWN_CENTER for o in scenario_objects)
        if scx_has_tc:
            objects = [o for o in objects if o.kind != ObjectKind.TOWN_CENTER]
        objects = scenario_objects + objects

    return MapGrid(
        name=script.name,
        size=size,
        seed=seed,
        players=players,
        terrain=terrain,
        elevation=elevation,
        player_starts=player_starts,
        objects=objects,
        cliffs=cliffs,
        land_ids=land_id_grid,
        source_path=source_path,
        warnings=list(script.warnings),
    )
