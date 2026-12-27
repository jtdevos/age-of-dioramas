"""Pure-Python reader for AoE2:DE `.aoe2record` (and `.mgz`/`.mgx`) replay files."""

from __future__ import annotations

import re
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Literal

import numpy as np

from aoe2previewz.models import MapGrid, MapObject, ObjectKind, PlayerStart
from aoe2previewz.rms.constants import resolve_terrain
from aoe2previewz.steam import pretty_map_name

REPLAY_EXTENSIONS: frozenset[str] = frozenset({".aoe2record", ".mgz", ".mgx"})

# Common AoE2:DE Genie unit_const IDs extracted from recorded-game initial object state.
_REPLAY_UNIT_ID_MAP: dict[int, ObjectKind] = {
    12: ObjectKind.BARRACKS,
    48: ObjectKind.BOAR,
    59: ObjectKind.FORAGE,
    65: ObjectKind.DEER,
    66: ObjectKind.GOLD,
    68: ObjectKind.MILL,
    69: ObjectKind.SHORE_FISH,
    70: ObjectKind.HOUSE,
    71: ObjectKind.TOWN_CENTER,
    72: ObjectKind.PALISADE_WALL,
    79: ObjectKind.WATCH_TOWER,
    82: ObjectKind.CASTLE,
    102: ObjectKind.STONE,
    109: ObjectKind.TOWN_CENTER,
    117: ObjectKind.STONE_WALL,
    126: ObjectKind.WOLF,
    141: ObjectKind.TOWN_CENTER,
    142: ObjectKind.TOWN_CENTER,
    285: ObjectKind.RELIC,
    305: ObjectKind.SHEEP,
    401: ObjectKind.BOAR,
    450: ObjectKind.FISH,
    451: ObjectKind.FISH,
    455: ObjectKind.FISH,
    456: ObjectKind.FISH,
    457: ObjectKind.FISH,
    458: ObjectKind.FISH,
    486: ObjectKind.WOLF,
    594: ObjectKind.SHEEP,
    621: ObjectKind.TOWN_CENTER,
    705: ObjectKind.SHEEP,
    709: ObjectKind.GOLD,
    812: ObjectKind.WOLF,
    822: ObjectKind.BOAR,
    833: ObjectKind.SHEEP,
    841: ObjectKind.RELIC,
    1019: ObjectKind.DEER,
    1026: ObjectKind.DEER,
    1029: ObjectKind.WOLF,
    1031: ObjectKind.WOLF,
    1059: ObjectKind.FORAGE,
    1060: ObjectKind.SHEEP,
    1139: ObjectKind.BOAR,
    1239: ObjectKind.DEER,
    1241: ObjectKind.WOLF,
    1243: ObjectKind.SHEEP,
    1245: ObjectKind.SHEEP,
    1301: ObjectKind.BOAR,
    1347: ObjectKind.FORAGE,
}

_GAIA_KINDS: frozenset[ObjectKind] = frozenset({
    ObjectKind.GOLD,
    ObjectKind.STONE,
    ObjectKind.FORAGE,
    ObjectKind.RELIC,
    ObjectKind.BOAR,
    ObjectKind.DEER,
    ObjectKind.WOLF,
    ObjectKind.FISH,
    ObjectKind.SHORE_FISH,
})

_HERDABLE_KINDS: frozenset[ObjectKind] = frozenset({
    ObjectKind.SHEEP,
})

_BUILDING_KINDS: frozenset[ObjectKind] = frozenset({
    ObjectKind.TOWN_CENTER,
    ObjectKind.CASTLE,
    ObjectKind.WATCH_TOWER,
    ObjectKind.HOUSE,
    ObjectKind.MILL,
    ObjectKind.BARRACKS,
    ObjectKind.STONE_WALL,
    ObjectKind.PALISADE_WALL,
})

_AI_SCRIPT_NAMES: frozenset[str] = frozenset({"promide", "cd", "hd", "de", "barbarian", "immortal"})

# Matches two consecutive identical little-endian uint32 values in 48..480 (MapInfo size_x == size_y).
_MAP_DIM_PAIR_RE = re.compile(rb"([\x30-\xff][\x00-\x01]\x00\x00)\1", re.DOTALL)

# Matches Genie object headers: type (10..80 step 10), player_id (0..8), u16 oid, u16 sprite, i32 garrisoned (-1).
_OBJ_HEADER_RE = re.compile(rb"[\x0a\x14\x1e\x28\x32\x3c\x46\x50][\x00-\x08]....\xff\xff\xff\xff", re.DOTALL)

ReplayEventKind = Literal["build", "wall", "order", "move", "work", "patrol", "attack", "rally"]

_SPATIAL_ACTION_KINDS: dict[int, ReplayEventKind] = {
    0x00: "order",
    0x02: "work",
    0x03: "move",
    0x1F: "patrol",
    0x66: "build",
    0x69: "wall",
    0x6B: "attack",
    0x78: "rally",
}
_RESIGN_ACTION_ID = 0x0B


@dataclass(slots=True)
class ReplayEvent:
    """A timestamped spatial player action extracted from a replay body stream."""

    time_ms: int
    player_id: int
    x: float
    y: float
    kind: ReplayEventKind
    building_id: int = 0


@dataclass
class ReplayTimeline:
    """Extracted timeline of spatial actions and resignations from a recorded game."""

    duration_ms: int
    events: list[ReplayEvent] = field(default_factory=list)
    resignations: dict[int, int] = field(default_factory=dict)
    total_actions: int = 0
    parsed_pct: float = 100.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ReplayMapData:
    """Raw extracted map data from an `.aoe2record` / `.mgz` / `.mgx` replay file."""

    name: str
    version: str
    size: int
    terrain_ids: np.ndarray  # shape (size, size), dtype=uint8
    elevation: np.ndarray  # shape (size, size), dtype=float32 (0.0..7.0)
    objects: list[MapObject] = field(default_factory=list)
    player_starts: list[PlayerStart] = field(default_factory=list)
    player_names: dict[int, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def is_replay_file(path: Path) -> bool:
    """Return True if `path` has a recorded-game replay extension."""
    return path.suffix.lower() in REPLAY_EXTENSIONS


def _decompress_replay_header(data: bytes) -> tuple[str, bytes]:
    if len(data) < 16:
        raise ValueError("Replay file is truncated or too small to contain a valid header.")

    hdr_len = struct.unpack_from("<I", data, 0)[0]
    hdr: bytes | None = None

    attempts: list[tuple[int, int | None]] = []
    if 16 <= hdr_len <= len(data):
        attempts.append((8, hdr_len))
        attempts.append((4, hdr_len))
    attempts.append((8, None))
    attempts.append((4, None))

    for start, end in attempts:
        chunk = data[start:end] if end is not None else data[start:]
        if not chunk:
            continue
        try:
            dec = zlib.decompress(chunk, -15)
            if len(dec) >= 256:
                hdr = dec
                break
        except zlib.error:
            continue

    if hdr is None:
        raise ValueError(
            "Replay file is truncated, corrupt, or uses an unsupported compression format."
        )

    ver_str = hdr[:8].rstrip(b"\x00").decode("ascii", errors="replace").strip() or "unknown"
    if len(hdr) >= 16:
        save_ver = struct.unpack_from("<f", hdr, 8)[0]
        if save_ver == -1.0:
            de_ver = struct.unpack_from("<I", hdr, 12)[0]
            if de_ver > 0:
                ver_str = f"{ver_str} (DE {de_ver})"
    return ver_str, hdr


def _extract_de_strings(hdr: bytes, limit: int = 24000) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    end = min(len(hdr), limit)
    pos = 0
    while pos < end:
        idx = hdr.find(b"\x60\x0a", pos, end)
        if idx < 0:
            break
        if idx + 4 > end:
            break
        slen = struct.unpack_from("<H", hdr, idx + 2)[0]
        if 0 < slen <= 240 and idx + 4 + slen <= len(hdr):
            raw = hdr[idx + 4 : idx + 4 + slen]
            try:
                out.append((idx, raw.decode("utf-8")))
            except UnicodeDecodeError:
                pass
        pos = idx + 2
    return out


def _extract_de_header_metadata(hdr: bytes, fallback_name: str) -> tuple[str, dict[int, str]]:
    strings = _extract_de_strings(hdr)
    map_name = fallback_name

    # 1. Extract map name from `*:RANDOM_MAPS:<file>.rms*` or `*:SCENARIOS:<file>.aoe2scenario*`
    for _idx, txt in strings:
        low = txt.lower()
        if "random_maps:" in low or "scenarios:" in low or ".rms" in low or ".aoe2scenario" in low:
            # Typical DE format: SUBSCRIBEDMODS:RANDOM_MAPS:Map Name.rms:1234_Mod:false
            parts = txt.split(":")
            chosen: str | None = None
            for part in parts:
                pl = part.lower().strip()
                if pl.endswith((".rms", ".rms2", ".aoe2scenario", ".scx")):
                    chosen = part.strip()
                    break
            if chosen:
                map_name = pretty_map_name(Path(chosen).stem)
                break

    # 2. Extract player display names appearing before the first settings/map string
    raw_names: list[str] = []
    for _idx, txt in strings:
        clean = txt.strip()
        if not clean:
            continue
        low = clean.lower()
        if (
            "none:none" in low
            or "random_maps:" in low
            or "scenarios:" in low
            or "scenario_editor" in low
            or ".rms" in low
            or ".aoe2scenario" in low
        ):
            break
        raw_names.append(clean)

    deduped_players: list[str] = []
    i = 0
    while i < len(raw_names):
        cur = raw_names[i]
        nxt = raw_names[i + 1] if i + 1 < len(raw_names) else None
        # Human players appear twice in a row (name, name); AI players appear as (ai_script, leader_name).
        if nxt is not None and cur == nxt:
            deduped_players.append(cur)
            i += 2
        elif nxt is not None and cur.lower() in _AI_SCRIPT_NAMES:
            deduped_players.append(nxt)
            i += 2
        else:
            deduped_players.append(cur)
            i += 1
        if len(deduped_players) >= 8:
            break

    player_names = {idx: pname for idx, pname in enumerate(deduped_players, start=1)}
    return map_name, player_names


def _extract_map_tiles(hdr: bytes) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Locate DE `MapInfo`, skip zones, and extract `(size, terrain_ids, elevation, obj_search_start)`."""
    hdr_len = len(hdr)
    for match in _MAP_DIM_PAIR_RE.finditer(hdr, 500):
        off = match.start()
        sx = struct.unpack_from("<I", hdr, off)[0]
        if not (48 <= sx <= 480):
            continue
        if off + 16 > hdr_len:
            continue
        nz, z0 = struct.unpack_from("<II", hdr, off + 8)
        n_tiles = sx * sx
        if not (1 <= nz <= 150) or z0 > n_tiles:
            continue
        if off + 12 + n_tiles * 10 > hdr_len:
            continue

        p = off + 12
        ok = True
        for _ in range(nz):
            p_nf = p + 4 + 2 * n_tiles + 2044
            if p_nf + 8 > hdr_len:
                ok = False
                break
            nf = struct.unpack_from("<I", hdr, p_nf)[0]
            if not (20 <= nf <= 512):
                ok = False
                break
            p = p_nf + 4 + 4 * nf + 4
        if not ok or p + 2 + n_tiles * 10 > hdr_len:
            continue

        av, fow = hdr[p], hdr[p + 1]
        if av > 1 or fow > 1:
            continue

        tstart = p + 2
        tend = tstart + n_tiles * 10
        tiles = np.frombuffer(hdr[tstart:tend], dtype=np.uint8).reshape(sx, sx, 10)
        if (tiles[:, :, 1] == 255).mean() > 0.95 and int(tiles[:, :, 3].max()) <= 20:
            terrain_ids = tiles[:, :, 0].copy()
            elevation = np.clip(tiles[:, :, 3].astype(np.float32), 0.0, 7.0)
            return sx, terrain_ids, elevation, tend

    raise ValueError(
        "Could not locate map terrain data in replay header (unsupported AoE2 version or corrupt replay)."
    )


def _extract_initial_objects(
    hdr: bytes,
    start_offset: int,
    size: int,
    player_names: dict[int, str],
) -> tuple[list[MapObject], list[PlayerStart]]:
    objects: list[MapObject] = []
    seen_ids: set[int] = set()
    tc_coords: dict[int, tuple[float, float]] = {}
    bld_coords: dict[int, list[tuple[float, float]]] = defaultdict(list)

    hdr_len = len(hdr)
    limit_xy = float(size) - 0.5
    for m in _OBJ_HEADER_RE.finditer(hdr, start_offset):
        idx = m.start()
        if idx + 35 > hdr_len:
            continue
        pid = hdr[idx + 1]
        oid = struct.unpack_from("<H", hdr, idx + 2)[0]
        kind = _REPLAY_UNIT_ID_MAP.get(oid)
        if kind is None:
            continue

        if kind in _GAIA_KINDS and pid != 0:
            continue
        if kind in _BUILDING_KINDS and not (1 <= pid <= 8):
            continue
        if kind in _HERDABLE_KINDS and not (0 <= pid <= 8):
            continue

        hp, status = struct.unpack_from("<fB", hdr, idx + 10)
        if status != 2 or not (0.0 <= hp <= 50000.0):
            continue
        x, y, z = struct.unpack_from("<fff", hdr, idx + 23)
        if not (0.5 <= x <= limit_xy and 0.5 <= y <= limit_xy and -1.0 <= z <= 14.0):
            continue

        inst_id = struct.unpack_from("<I", hdr, idx + 18)[0]
        if inst_id in seen_ids:
            continue
        seen_ids.add(inst_id)

        objects.append(
            MapObject(
                kind=kind,
                x=float(x),
                y=float(y),
                player_id=pid if pid > 0 else None,
            )
        )
        if kind == ObjectKind.TOWN_CENTER and 1 <= pid <= 8 and pid not in tc_coords:
            tc_coords[pid] = (float(x), float(y))
        elif kind in _BUILDING_KINDS and 1 <= pid <= 8:
            bld_coords[pid].append((float(x), float(y)))

    player_starts: list[PlayerStart] = []
    all_pids = sorted(set(tc_coords.keys()) | set(bld_coords.keys()))
    for pid in all_pids:
        if pid in tc_coords:
            sx, sy = tc_coords[pid]
        else:
            pts = bld_coords[pid]
            sx = sum(p[0] for p in pts) / len(pts)
            sy = sum(p[1] for p in pts) / len(pts)
        player_starts.append(
            PlayerStart(
                player_id=pid,
                x=float(sx),
                y=float(sy),
                name=player_names.get(pid, ""),
            )
        )

    return objects, player_starts


def load_replay_raw(path: Path) -> ReplayMapData:
    """Parse an `.aoe2record` (DE) replay file into raw `ReplayMapData`."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read replay file '{path}': {exc}") from exc

    version, hdr = _decompress_replay_header(data)
    fallback_name = pretty_map_name(path.stem)
    map_name, player_names = _extract_de_header_metadata(hdr, fallback_name)
    size, terrain_ids, elevation, obj_start = _extract_map_tiles(hdr)
    objects, player_starts = _extract_initial_objects(hdr, obj_start, size, player_names)

    warnings: list[str] = []
    if not player_starts:
        warnings.append("No starting Town Centers or buildings detected in replay header.")
    return ReplayMapData(
        name=map_name,
        version=version,
        size=size,
        terrain_ids=terrain_ids,
        elevation=elevation,
        objects=objects,
        player_starts=player_starts,
        player_names=player_names,
        warnings=warnings,
    )


def load_replay_file(
    path: Path,
    *,
    name: str | None = None,
    players: int | None = None,
) -> MapGrid:
    """Load an `.aoe2record` replay file directly into a renderable `MapGrid`."""
    from aoe2previewz.rms.generator import _add_coastline_beaches, _is_water_array

    rec = load_replay_raw(path)
    lut = np.array([int(resolve_terrain(str(tid))) for tid in range(256)], dtype=np.uint8)
    terrain = lut[rec.terrain_ids]
    elevation = rec.elevation.copy()

    _add_coastline_beaches(terrain)
    elevation[_is_water_array(terrain)] = 0.0

    starts = list(rec.player_starts)
    if players is not None and len(starts) > players:
        starts = starts[:players]
    eff_players = max(2, len(rec.player_starts)) if players is None else players

    return MapGrid(
        name=name or rec.name,
        size=rec.size,
        seed=0,
        players=eff_players,
        terrain=terrain,
        elevation=elevation,
        player_starts=starts,
        objects=list(rec.objects),
        cliffs=[],
        land_ids=None,
        source_path=str(path),
        warnings=list(rec.warnings),
    )


def _is_valid_viewlock(data: bytes, offset: int, map_size: int) -> bool:
    if offset + 16 > len(data):
        return False
    op, vx, vy, vpid = struct.unpack_from("<IffI", data, offset)
    if op != 3 or not (1 <= vpid <= 8):
        return False
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return False
    limit = float(map_size) + 32.0
    return -32.0 <= vx <= limit and -32.0 <= vy <= limit


def load_replay_timeline(path: Path, *, map_size: int | None = None) -> ReplayTimeline:
    """Parse the `.aoe2record` body operation stream into spatial player events and resignations."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read replay file '{path}': {exc}") from exc

    if len(data) < 16:
        raise ValueError("Replay file is truncated or too small to contain a valid header.")

    hdr_len = struct.unpack_from("<I", data, 0)[0]
    if not (16 <= hdr_len <= len(data)):
        raise ValueError(f"Replay header length ({hdr_len}) is outside file bounds ({len(data)}).")

    eff_size = int(map_size) if map_size is not None else load_replay_raw(path).size

    events: list[ReplayEvent] = []
    resignations: dict[int, int] = {}
    warnings: list[str] = []
    total_actions = 0
    t_ms = 0
    pos = hdr_len
    n = len(data)

    # Optional initial DE meta block (op=5, 32 bytes; checksum interval at +4)
    if pos + 32 <= n and struct.unpack_from("<I", data, pos)[0] == 5:
        pos += 32

    while pos + 4 <= n:
        op = struct.unpack_from("<I", data, pos)[0]

        if op == 1:  # ACTION
            if pos + 8 > n:
                warnings.append(f"Truncated replay action header at byte {pos}/{n}.")
                break
            alen = struct.unpack_from("<I", data, pos + 4)[0]
            if not (0 < alen <= 65536) or pos + 8 + alen + 4 > n:
                warnings.append(f"Invalid replay action length {alen} at byte {pos}/{n}.")
                break
            payload = data[pos + 8 : pos + 8 + alen]
            total_actions += 1
            pos += 8 + alen + 4

            if len(payload) >= 2:
                aid = payload[0]
                pid = payload[1]
                if aid == _RESIGN_ACTION_ID and 1 <= pid <= 8:
                    resignations.setdefault(pid, t_ms)
                elif aid in _SPATIAL_ACTION_KINDS and 1 <= pid <= 8 and len(payload) >= 16:
                    x, y = struct.unpack_from("<ff", payload, 8)
                    if (
                        math.isfinite(x)
                        and math.isfinite(y)
                        and 0.0 <= x < eff_size
                        and 0.0 <= y < eff_size
                        and not (x < 1.0 and y < 1.0)
                    ):
                        building_id = (
                            struct.unpack_from("<I", payload, 16)[0]
                            if (aid == 0x66 and len(payload) >= 20)
                            else 0
                        )
                        events.append(
                            ReplayEvent(
                                time_ms=t_ms,
                                player_id=pid,
                                x=x,
                                y=y,
                                kind=_SPATIAL_ACTION_KINDS[aid],
                                building_id=building_id,
                            )
                        )

        elif op == 2:  # SYNC
            if pos + 8 > n:
                warnings.append(f"Truncated replay sync block at byte {pos}/{n}.")
                break
            dt = struct.unpack_from("<I", data, pos + 4)[0]
            if dt < 60_000:
                t_ms += dt
            pos += 8

            # DE emits a sync checksum block (typically 360 bytes) before the next VIEWLOCK.
            if pos + 4 <= n and struct.unpack_from("<I", data, pos)[0] == 0:
                if _is_valid_viewlock(data, pos + 360, eff_size):
                    pos += 360
                else:
                    found_off: int | None = None
                    for off in range(28, 800, 4):
                        if pos + off + 16 > n:
                            break
                        if _is_valid_viewlock(data, pos + off, eff_size):
                            found_off = off
                            break
                    if found_off is not None:
                        pos += found_off
                    elif pos + 28 <= n:
                        pos += 28

        elif op == 3:  # VIEWLOCK
            if pos + 16 > n:
                warnings.append(f"Truncated replay viewlock at byte {pos}/{n}.")
                break
            pos += 16

        elif op == 4:  # CHAT
            if pos + 8 > n:
                warnings.append(f"Truncated replay chat block at byte {pos}/{n}.")
                break
            v = struct.unpack_from("<i", data, pos + 4)[0]
            if v == -1 and pos + 12 <= n:
                clen = struct.unpack_from("<I", data, pos + 8)[0]
                if clen <= 65536 and pos + 12 + clen <= n:
                    pos += 12 + clen
                else:
                    warnings.append(f"Invalid replay chat payload length {clen} at byte {pos}/{n}.")
                    break
            elif 0 <= v <= 65536 and pos + 8 + v <= n:
                pos += 8 + v
            else:
                warnings.append(f"Invalid replay chat header value {v} at byte {pos}/{n}.")
                break

        elif op == 6:  # POSTGAME
            pos = n
            break

        else:
            warnings.append(f"Stopped replay body walk at byte {pos}/{n} (unknown op={op}).")
            break

    body_len = max(1, n - hdr_len)
    parsed_pct = round(100.0 * min(n - hdr_len, max(0, pos - hdr_len)) / body_len, 1)
    if not events:
        warnings.append("Replay contains no spatial gameplay actions; showing starting positions only.")

    return ReplayTimeline(
        duration_ms=t_ms,
        events=events,
        resignations=resignations,
        total_actions=total_actions,
        parsed_pct=parsed_pct,
        warnings=warnings,
    )
