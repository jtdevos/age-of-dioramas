"""Deterministic preview map generator from parsed RMSScript ASTs."""

from __future__ import annotations

import math
import random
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


def _border_mask(size: int, block: CommandBlock) -> np.ndarray:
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

    mask = np.zeros((size, size), dtype=bool)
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


def _add_coastline_beaches(terrain: np.ndarray) -> None:
    """Add a subtle 1-tile beach fringe where land meets open water."""
    water = _is_deep_water_array(terrain)
    if not water.any():
        return
    water_neighbor = _dilate_mask(water, 1)
    land = ~_is_water_array(terrain) & ~_is_forest_array(terrain)
    coast = land & water_neighbor & (terrain != int(TerrainKind.ROAD)) & (terrain != int(TerrainKind.ICE))
    terrain[coast] = int(TerrainKind.BEACH)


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


def _generate_lands(
    script: RMSScript,
    registry: _TerrainRegistry,
    size: int,
    players: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[PlayerStart]]:
    base_slot = registry.intern(script.base_terrain)
    raw_terrain = np.full((size, size), base_slot, dtype=np.uint16)
    land_elevation = np.zeros((size, size), dtype=np.float32)
    player_starts: list[PlayerStart] = []

    noise_a = _fbm_noise(size, np_rng, base_res=7)
    noise_b = _fbm_noise(size, np_rng, base_res=10)
    yy, xx = np.ogrid[:size, :size]

    has_player_lands = any(b.command == "create_player_lands" for b in script.land_blocks)
    has_explicit_team1 = any(
        b.command == "create_land"
        and len(b.attrs.get("assign_to", [])) >= 2
        and b.attrs["assign_to"][0].upper() == "AT_TEAM"
        and _safe_int(b.attrs["assign_to"][1], -1) == 1
        for b in script.land_blocks
    )

    for block in script.land_blocks:
        t_str = block.get_str("terrain_type") or script.base_terrain
        land_slot = registry.intern(t_str)
        allowed = _border_mask(size, block)
        fuzz = min(0.55, max(0.15, block.get_int("border_fuzziness", 20) / 60.0))
        base_elev = float(max(0, min(7, block.get_int("base_elevation", 0))))

        if block.command == "create_player_lands":
            circle_vals = block.get_ints("circle_radius")
            if circle_vals:
                radius_pct = circle_vals[0]
            else:
                radius_pct = 35
            orbit_r = size * (max(18, min(42, radius_pct)) / 100.0)
            angle_offset = rng.uniform(0.0, 2.0 * math.pi)
            land_pct = block.get_int("land_percent", 0)
            num_tiles = block.get_int("number_of_tiles", 0)
            base_size = block.get_int("base_size", 10)
            avoid_dist = block.get_int("other_zone_avoidance_distance", 0)

            if land_pct > 0:
                per_player_tiles = (size * size * (land_pct / 100.0)) / max(1, players)
            elif num_tiles > 0:
                per_player_tiles = float(num_tiles)
            else:
                per_player_tiles = math.pi * (max(base_size, 10) ** 2)
            blob_radius = max(float(base_size), math.sqrt(per_player_tiles / math.pi))
            blob_radius = min(blob_radius, size * 0.30)

            block_starts: list[PlayerStart] = []
            for p in range(players):
                angle = angle_offset + (2.0 * math.pi * p) / players + rng.uniform(-0.12, 0.12)
                px = size * 0.5 + math.cos(angle) * orbit_r
                py = size * 0.5 + math.sin(angle) * orbit_r
                px = max(size * 0.14, min(size * 0.86, px))
                py = max(size * 0.14, min(size * 0.86, py))
                team_id = 1 if p < (players + 1) // 2 else 2
                ps = PlayerStart(player_id=p + 1, x=px, y=py, team_id=team_id)
                block_starts.append(ps)
                player_starts.append(ps)

            land_mask = allowed.copy()
            if avoid_dist > 0:
                if block.has_flag("set_zone_by_team"):
                    zone_ids = [ps.team_id for ps in block_starts]
                elif block.get_str("zone") is not None:
                    z_val = block.get_int("zone", 1)
                    zone_ids = [z_val for _ in block_starts]
                else:
                    zone_ids = [ps.player_id for ps in block_starts]

                unique_zones = sorted(set(zone_ids))
                if len(unique_zones) >= 2:
                    zone_dists = []
                    for zid in unique_zones:
                        z_players = [ps for ps, z in zip(block_starts, zone_ids) if z == zid]
                        d_z = np.minimum.reduce(
                            [np.sqrt((xx - ps.x) ** 2 + (yy - ps.y) ** 2) for ps in z_players]
                        )
                        zone_dists.append(d_z)
                    stacked = np.stack(zone_dists, axis=0)
                    sorted_d = np.sort(stacked, axis=0)
                    margin = sorted_d[1] - sorted_d[0]
                    warp = (noise_a - 0.5) * min(float(avoid_dist) * 0.55, 8.0 + fuzz * 14.0)
                    land_mask &= margin >= np.maximum(2.0, float(avoid_dist) + warp)

            if land_pct >= 95:
                raw_terrain[land_mask] = land_slot
                if base_elev > 0:
                    land_elevation[land_mask] = base_elev
            else:
                for p, ps in enumerate(block_starts):
                    painted = _paint_organic_blob(
                        raw_terrain,
                        ps.x,
                        ps.y,
                        blob_radius,
                        land_slot,
                        noise_a if p % 2 == 0 else noise_b,
                        land_mask,
                        fuzziness=fuzz,
                    )
                    if base_elev > 0:
                        land_elevation[painted] = base_elev

        elif block.command == "create_land":
            pos = block.get_ints("land_position")
            if len(pos) >= 2:
                cx = size * max(0, min(100, pos[0])) / 100.0
                cy = size * max(0, min(100, pos[1])) / 100.0
            else:
                cx = rng.uniform(size * 0.22, size * 0.78)
                cy = rng.uniform(size * 0.22, size * 0.78)

            _assign_player_from_land_block(
                block,
                cx,
                cy,
                size,
                players,
                player_starts,
                has_explicit_team1=has_explicit_team1,
            )

            land_pct = block.get_int("land_percent", 0)
            num_tiles = block.get_int("number_of_tiles", 0)
            base_size = block.get_int("base_size", 8)
            land_fuzz = min(0.35, max(0.12, block.get_int("border_fuzziness", 20) / 220.0))

            if land_pct >= 95:
                raw_terrain[allowed] = land_slot
                if base_elev > 0:
                    land_elevation[allowed] = base_elev
            else:
                if land_pct > 0:
                    target_tiles = size * size * (land_pct / 100.0)
                    blob_r = max(float(base_size), math.sqrt(target_tiles / math.pi))
                elif num_tiles > 0:
                    blob_r = max(float(base_size), math.sqrt(float(num_tiles) / math.pi))
                else:
                    blob_r = max(2.0, float(base_size))
                blob_r = min(blob_r, size * 0.44)
                painted = _paint_organic_blob(
                    raw_terrain,
                    cx,
                    cy,
                    blob_r,
                    land_slot,
                    noise_b,
                    allowed,
                    fuzziness=land_fuzz,
                )
                if base_elev > 0:
                    land_elevation[painted] = base_elev

    if not has_player_lands and not player_starts:
        # Fallback player starts (e.g., Nomad or minimal scripts)
        orbit_r = size * 0.33
        angle_offset = rng.uniform(0.0, 2.0 * math.pi)
        for p in range(players):
            angle = angle_offset + (2.0 * math.pi * p) / players
            px = size * 0.5 + math.cos(angle) * orbit_r
            py = size * 0.5 + math.sin(angle) * orbit_r
            player_starts.append(PlayerStart(player_id=p + 1, x=px, y=py, team_id=1 if p % 2 == 0 else 2))

    return raw_terrain, land_elevation, player_starts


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


def _generate_terrains(
    script: RMSScript,
    raw_terrain: np.ndarray,
    elevation: np.ndarray,
    registry: _TerrainRegistry,
    player_starts: list[PlayerStart],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> None:
    size = raw_terrain.shape[0]
    yy, xx = np.ogrid[:size, :size]
    noise = _fbm_noise(size, np_rng, base_res=10)
    rounded_elev = np.rint(elevation)
    flat_mask: np.ndarray | None = None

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

        # `terrain_mask 1` is a cosmetic ground-blend overlay in AoE2:DE; never let it
        # replace forest/water or overwrite an entire ground layer with land_percent 100.
        if block.get_int("terrain_mask", 0) == 1:
            if base_t is not None and (
                base_t.is_forest != target_t.is_forest or base_t.is_water != target_t.is_water
            ):
                continue
            if land_pct >= 95:
                continue

        target_slot = registry.intern(block.arg)
        num_tiles = block.get_int("number_of_tiles", 0)
        if land_pct > 0:
            total_target = int(size * size * (land_pct / 100.0))
        elif num_tiles > 0:
            total_target = num_tiles
        else:
            total_target = int(size * size * 0.04)

        num_clumps = max(1, block.get_int("number_of_clumps", 12))
        if block.has_flag("set_scale_by_groups"):
            num_clumps = max(num_clumps, int(num_clumps * (size / 144.0)))
        # Official DE RMS scripts often use 999/9999 clumps to scatter terrain widely; cap for fast previewing
        num_clumps = min(num_clumps, 55)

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
                eligible &= ~_dilate_mask(other, min(spacing, 4))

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
                fuzziness=0.38,
            )


def _generate_connections(
    script: RMSScript,
    raw_terrain: np.ndarray,
    registry: _TerrainRegistry,
    player_starts: list[PlayerStart],
    rng: random.Random,
) -> None:
    if not script.connection_blocks or len(player_starts) < 2:
        return
    size = raw_terrain.shape[0]
    yy, xx = np.ogrid[:size, :size]

    for block in script.connection_blocks:
        replacements: list[tuple[int, int]] = []
        has_explicit = False
        for key, vals in block.multi_attrs:
            if key == "replace_terrain" and len(vals) >= 2:
                has_explicit = True
                src_slot = registry.lookup(vals[0])
                if src_slot is None:
                    continue
                dst_slot = registry.intern(vals[1])
                replacements.append((src_slot, dst_slot))

        if not has_explicit:
            road_slot = registry.intern("ROAD")
            shallow_slot = registry.intern("SHALLOW")
            forest_mask = registry.is_forest_mask(raw_terrain)
            water_mask = registry.is_water_mask(raw_terrain)
        else:
            forest_mask = None
            water_mask = None

        # Build pairs to connect
        pairs: list[tuple[PlayerStart, PlayerStart]] = []
        if block.command == "create_connect_teams_lands":
            for i in range(len(player_starts)):
                for j in range(i + 1, len(player_starts)):
                    if player_starts[i].team_id == player_starts[j].team_id:
                        pairs.append((player_starts[i], player_starts[j]))
        else:
            for i in range(len(player_starts)):
                pairs.append((player_starts[i], player_starts[(i + 1) % len(player_starts)]))
            if len(player_starts) >= 4:
                pairs.append((player_starts[0], player_starts[len(player_starts) // 2]))

        for p1, p2 in pairs:
            # Quadratic Bezier with slight random midpoint bow for organic paths
            mx = (p1.x + p2.x) * 0.5 + rng.uniform(-size * 0.08, size * 0.08)
            my = (p1.y + p2.y) * 0.5 + rng.uniform(-size * 0.08, size * 0.08)
            steps = int(math.hypot(p2.x - p1.x, p2.y - p1.y) * 1.4) + 10
            path_mask = np.zeros((size, size), dtype=bool)
            for s in range(steps + 1):
                t = s / steps
                bx = (1 - t) ** 2 * p1.x + 2 * (1 - t) * t * mx + t**2 * p2.x
                by = (1 - t) ** 2 * p1.y + 2 * (1 - t) * t * my + t**2 * p2.y
                path_mask |= ((xx - bx) ** 2 + (yy - by) ** 2) <= 2.3**2

            if not has_explicit:
                assert forest_mask is not None and water_mask is not None
                raw_terrain[path_mask & forest_mask] = road_slot
                raw_terrain[path_mask & water_mask] = shallow_slot
            else:
                for src_slot, dst_slot in replacements:
                    raw_terrain[path_mask & (raw_terrain == src_slot)] = dst_slot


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


def _generate_objects(
    script: RMSScript,
    terrain: np.ndarray,
    player_starts: list[PlayerStart],
    rng: random.Random,
) -> list[MapObject]:
    size = terrain.shape[0]
    objects: list[MapObject] = []
    water = _is_water_array(terrain)
    forest = _is_forest_array(terrain)

    def _valid_tile(x: float, y: float, kind: ObjectKind, req_terrain: TerrainKind | None) -> bool:
        ix, iy = int(round(x)), int(round(y))
        if not (2 <= ix < size - 2 and 2 <= iy < size - 2):
            return False
        t_val = int(terrain[iy, ix])
        if req_terrain is not None:
            return t_val == int(req_terrain)
        if kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
            return bool(water[iy, ix])
        if kind in (
            ObjectKind.TREE_OAK,
            ObjectKind.TREE_PINE,
            ObjectKind.TREE_PALM,
            ObjectKind.TREE_JUNGLE,
            ObjectKind.TREE_SNOW,
            ObjectKind.TREE_BAMBOO,
            ObjectKind.STRAGGLER_TREE,
        ):
            return not bool(water[iy, ix])
        return not bool(water[iy, ix]) and not bool(forest[iy, ix])

    for block in script.object_blocks:
        if not block.arg:
            continue
        kind = resolve_object(block.arg, script.consts)
        if kind is None:
            continue

        num_objs = max(1, block.get_int("number_of_objects", 1))
        num_groups = max(1, block.get_int("number_of_groups", 1))
        min_d = float(block.get_int("min_distance_to_players", 0))
        max_d = float(block.get_int("max_distance_to_players", 0))
        grp_r = max(1.5, float(block.get_int("group_placement_radius", 3)))
        for_every_player = block.has_flag("set_place_for_every_player")
        req_t_str = block.get_str("terrain_to_place_on")
        req_t = resolve_terrain(req_t_str, script.consts) if req_t_str else None

        # Cap extreme counts for crisp preview legibility
        num_objs = min(num_objs, 14)
        num_groups = min(num_groups, 24)

        if kind in (ObjectKind.STONE_WALL, ObjectKind.PALISADE_WALL) and for_every_player:
            wall_r = min_d if min_d > 5 else 15.0
            for ps in player_starts:
                _place_wall_ring(kind, ps, wall_r, size, terrain, objects)
            continue

        if for_every_player:
            for ps in player_starts:
                owner = None if block.has_flag("set_gaia_object_only") else ps.player_id
                if kind == ObjectKind.TOWN_CENTER:
                    objects.append(
                        MapObject(kind=kind, x=ps.x, y=ps.y, player_id=ps.player_id, raw_name=block.arg)
                    )
                    continue

                lo = max(2.0, min_d)
                hi = max(lo + 2.0, max_d if max_d > 0 else lo + 8.0)

                for _g in range(num_groups):
                    placed_center = None
                    for _attempt in range(25):
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        dist = rng.uniform(lo, hi)
                        cx = ps.x + math.cos(ang) * dist
                        cy = ps.y + math.sin(ang) * dist
                        if _valid_tile(cx, cy, kind, req_t):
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
                        if _valid_tile(ox, oy, kind, req_t):
                            objects.append(
                                MapObject(kind=kind, x=ox, y=oy, player_id=owner, raw_name=block.arg)
                            )
        else:
            # Neutral / global objects (Relics, Gold Rush center gold, Fish, Wolves, etc.)
            total_groups = num_groups if num_groups > 1 else (num_objs if kind == ObjectKind.RELIC else 1)
            per_group = 1 if (kind == ObjectKind.RELIC and num_groups == 1) else num_objs

            # Precompute valid candidate coordinates
            if req_t is not None:
                cand_mask = terrain == int(req_t)
            elif kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
                cand_mask = water
            else:
                cand_mask = ~water & ~forest

            if min_d > 0 and player_starts:
                yy, xx = np.ogrid[:size, :size]
                for ps in player_starts:
                    cand_mask = cand_mask & (((xx - ps.x) ** 2 + (yy - ps.y) ** 2) >= min_d**2)

            ys, xs = np.where(cand_mask)
            if len(xs) == 0:
                continue

            min_group_sep = float(block.get_int("temp_min_distance_group_placement", 8))
            placed_centers: list[tuple[float, float]] = []

            for _g in range(total_groups):
                chosen = None
                for _attempt in range(30):
                    idx = rng.randrange(len(xs))
                    cx, cy = float(xs[idx]), float(ys[idx])
                    if all(math.hypot(cx - ox, cy - oy) >= min_group_sep for ox, oy in placed_centers):
                        chosen = (cx, cy)
                        break
                if chosen is None:
                    idx = rng.randrange(len(xs))
                    chosen = (float(xs[idx]), float(ys[idx]))
                placed_centers.append(chosen)
                cx, cy = chosen
                for i in range(per_group):
                    if i == 0:
                        ox, oy = cx, cy
                    else:
                        a2 = rng.uniform(0.0, 2.0 * math.pi)
                        r2 = rng.uniform(0.8, grp_r)
                        ox, oy = cx + math.cos(a2) * r2, cy + math.sin(a2) * r2
                    if _valid_tile(ox, oy, kind, req_t):
                        objects.append(
                            MapObject(kind=kind, x=ox, y=oy, player_id=None, raw_name=block.arg)
                        )

    # Ensure every player has a TC marker if none was emitted
    has_tc = any(obj.kind == ObjectKind.TOWN_CENTER for obj in objects)
    if not has_tc:
        for ps in player_starts:
            objects.append(MapObject(kind=ObjectKind.TOWN_CENTER, x=ps.x, y=ps.y, player_id=ps.player_id))

    return objects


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
    raw_terrain, base_elevation, player_starts = _generate_lands(
        script, registry, size, players, rng, np_rng
    )
    elevation = _generate_elevation(
        script, raw_terrain, registry, base_elevation, player_starts, rng, np_rng
    )
    cliffs = _generate_cliffs(script, registry.is_water_mask(raw_terrain), player_starts, rng)
    _generate_terrains(script, raw_terrain, elevation, registry, player_starts, rng, np_rng)
    _generate_connections(script, raw_terrain, registry, player_starts, rng)
    terrain = registry.finalize(raw_terrain)
    # Apply coastline beaches after terrain & connection passes finish
    _add_coastline_beaches(terrain)
    elevation[_is_water_array(terrain)] = 0.0
    objects = _generate_objects(script, terrain, player_starts, rng)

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
        source_path=source_path,
        warnings=list(script.warnings),
    )
