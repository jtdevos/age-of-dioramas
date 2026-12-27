"""Pure-Python reader for AoE2:DE `.aoe2scenario` and `.scx` files (v1.21–1.54+)."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aoe2previewz.models import MapGrid, MapObject, MapSize, ObjectKind, PlayerStart, TerrainKind
from aoe2previewz.rms.constants import resolve_object, resolve_terrain

SCENARIO_EXTENSIONS: frozenset[str] = frozenset({".aoe2scenario", ".scx"})

# Common AoE2:DE Genie unit_const IDs found in scenarios (fallback beyond constants.py)
_SCENARIO_UNIT_ID_MAP: dict[int, ObjectKind] = {
    12: ObjectKind.BARRACKS,
    48: ObjectKind.BOAR,
    59: ObjectKind.FORAGE,
    65: ObjectKind.DEER,
    66: ObjectKind.GOLD,
    68: ObjectKind.MILL,
    69: ObjectKind.SHORE_FISH,
    70: ObjectKind.HOUSE,
    72: ObjectKind.PALISADE_WALL,
    79: ObjectKind.WATCH_TOWER,
    82: ObjectKind.CASTLE,
    102: ObjectKind.STONE,
    109: ObjectKind.TOWN_CENTER,
    117: ObjectKind.STONE_WALL,
    126: ObjectKind.WOLF,
    142: ObjectKind.TOWN_CENTER,
    285: ObjectKind.RELIC,
    348: ObjectKind.TREE_BAMBOO,
    349: ObjectKind.TREE_OAK,
    350: ObjectKind.TREE_PINE,
    351: ObjectKind.TREE_PALM,
    411: ObjectKind.TREE_OAK,
    413: ObjectKind.TREE_SNOW,
    450: ObjectKind.FISH,
    451: ObjectKind.FISH,
    455: ObjectKind.FISH,
    456: ObjectKind.FISH,
    457: ObjectKind.FISH,
    458: ObjectKind.FISH,
    594: ObjectKind.SHEEP,
    709: ObjectKind.GOLD,
    841: ObjectKind.RELIC,
    1053: ObjectKind.TREE_JUNGLE,
    1063: ObjectKind.TREE_OAK,
    1146: ObjectKind.TREE_JUNGLE,
    1250: ObjectKind.TREE_OAK,
    1347: ObjectKind.FORAGE,
}

_DEADF00D = b"\x0d\xf0\xad\xde"
_SEP_NEG99 = b"\x9d\xff\xff\xff"


@dataclass
class ScenarioMapData:
    """Raw extracted map data from an `.aoe2scenario` or `.scx` file."""

    name: str
    version: str
    size: int
    terrain_ids: np.ndarray  # shape (size, size), dtype=uint8
    elevation: np.ndarray  # shape (size, size), dtype=float32 (0.0..7.0)
    objects: list[MapObject] = field(default_factory=list)
    player_starts: list[PlayerStart] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def is_scenario_file(path: Path) -> bool:
    """Return True if `path` has a scenario extension (`.aoe2scenario` or `.scx`)."""
    return path.suffix.lower() in SCENARIO_EXTENSIONS


def find_companion_scenario(rms_path: Path) -> Path | None:
    """Locate a sibling `.scx` or `.aoe2scenario` matching an RMS script's stem."""
    parent = rms_path.parent
    if not parent.is_dir():
        return None
    stem_low = rms_path.stem.lower()
    for ext in (".scx", ".aoe2scenario"):
        direct = parent / f"{rms_path.stem}{ext}"
        if direct.is_file():
            return direct
    try:
        for child in parent.iterdir():
            if child.is_file() and child.stem.lower() == stem_low and child.suffix.lower() in SCENARIO_EXTENSIONS:
                return child
    except OSError:
        return None
    return None


def _decompress_scenario(data: bytes) -> tuple[str, bytes]:
    if len(data) < 16:
        raise ValueError("Scenario file is too small to contain a valid header.")
    ver = data[:4].decode("ascii", errors="replace")
    hdr_len = struct.unpack_from("<I", data, 4)[0]
    if 0 < hdr_len < len(data) - 8:
        try:
            dec = zlib.decompress(data[8 + hdr_len :], -15)
            if len(dec) >= 500:
                return ver, dec
        except zlib.error:
            pass

    for off in range(8, min(len(data), 512)):
        try:
            dec = zlib.decompress(data[off:], -15)
            if len(dec) >= 500:
                return ver, dec
        except zlib.error:
            continue
    raise ValueError(f"Could not decompress scenario payload (version '{ver}').")


def _locate_map_section(dec: bytes) -> tuple[int, int, int, int]:
    """Return `(size, stride, tiles_offset, tiles_end_offset)` inside decompressed scenario data."""
    last_sep = dec.rfind(_SEP_NEG99)
    deadfood = dec.find(_DEADF00D, max(0, last_sep))

    search_ranges: list[tuple[int, int, tuple[int, ...]]] = []
    if deadfood != -1:
        search_ranges.append((deadfood + 4, min(len(dec) - 8, deadfood + 140), (7, 8, 9, 3)))
    if last_sep != -1:
        search_ranges.append((last_sep + 12, min(len(dec) - 8, last_sep + 160), (3, 7, 8, 9)))

    for start, stop, strides in search_ranges:
        for pos in range(start, stop):
            w, h = struct.unpack_from("<II", dec, pos)
            if 32 <= w <= 480 and w == h:
                tpos = pos + 8
                for stride in strides:
                    end = tpos + w * h * stride
                    if end + 4 <= len(dec) and struct.unpack_from("<I", dec, end)[0] == 9:
                        return w, stride, tpos, end

    raise ValueError("Could not locate valid map tile section in scenario file.")


def _map_scenario_unit_kind(unit_const: int) -> ObjectKind | None:
    if unit_const in _SCENARIO_UNIT_ID_MAP:
        return _SCENARIO_UNIT_ID_MAP[unit_const]
    return resolve_object(str(unit_const))


def _try_parse_unit_table(
    dec: bytes,
    start: int,
    size: int,
    unit_size: int,
) -> tuple[list[tuple[int, float, float, int]], int] | None:
    """Validate and parse 9 player unit lists (Gaia + P1..P8) starting at `start`."""
    cur = start
    parsed: list[tuple[int, float, float, int]] = []
    max_x = float(size) + 1.0
    for pid in range(9):
        if cur + 4 > len(dec):
            return None
        cnt = struct.unpack_from("<I", dec, cur)[0]
        cur += 4
        if cnt > 25000:
            return None
        end = cur + cnt * unit_size
        if end > len(dec):
            return None
        for i in range(cnt):
            off = cur + i * unit_size
            ux, uy, _uz, _ref_id, uconst, status = struct.unpack_from("<fffIHB", dec, off)
            if not (-1.0 <= ux <= max_x and -1.0 <= uy <= max_x and status <= 5):
                return None
            parsed.append((pid, ux, uy, int(uconst)))
        cur = end
    return parsed, cur


def _skip_player_data4(dec: bytes, start: int) -> int | None:
    """Skip DE's 8-player PlayerData4 block (prefixed by uint32 count 9) when present."""
    if start + 4 > len(dec):
        return None
    count = struct.unpack_from("<I", dec, start)[0]
    if count != 9:
        return None
    cur = start + 4
    for _ in range(8):
        if cur + 2 > len(dec):
            return None
        name_len = struct.unpack_from("<H", dec, cur)[0]
        cur += 2
        if name_len > 256 or cur + name_len + 15 > len(dec):
            return None
        cur += name_len
        # initial_camera (f32, f32), unknown (i16, i16), allied_victory (u8), diplo_count (u16)
        cur += 13
        diplo_cnt = struct.unpack_from("<H", dec, cur)[0]
        cur += 2
        if diplo_cnt > 16:
            return None
        # diplomacy bytes + 4-byte stance per player + fixed player tail (52 bytes in DE 1.35+)
        # Wait: exact DE tail varies slightly (115 total when name_len=23 & diplo_cnt=9 -> 2+23+13+2+9+36+30=115)
        tail = diplo_cnt + diplo_cnt * 4 + 30
        if cur + tail > len(dec):
            return None
        cur += tail
    return cur


def _parse_units_and_starts(
    dec: bytes,
    tiles_end: int,
    size: int,
    fver: float,
) -> tuple[list[MapObject], list[PlayerStart]]:
    pd3_end = tiles_end + 4 + 8 * 28
    if pd3_end >= len(dec):
        return [], []

    unit_sizes = (33, 29) if fver >= 1.535 else (29, 33)
    candidates: list[int] = []
    # 1. Classic 1.21 / 1.33: unit table immediately after PlayerData3
    candidates.append(pd3_end)
    # 2. Modern DE 1.35–1.54+: variable-length PlayerData4 before unit table
    after_pd4 = _skip_player_data4(dec, pd3_end)
    if after_pd4 is not None and after_pd4 != pd3_end:
        candidates.insert(0, after_pd4)

    parsed_units: list[tuple[int, float, float, int]] | None = None
    for cand in candidates:
        for usz in unit_sizes:
            res = _try_parse_unit_table(dec, cand, size, usz)
            if res is not None:
                parsed_units = res[0]
                break
        if parsed_units is not None:
            break

    # 3. Last-resort bounded scan right after pd3_end for non-standard PlayerData4 tails
    if parsed_units is None:
        scan_hi = min(len(dec) - 36, pd3_end + 1600)
        for off in range(pd3_end, scan_hi):
            for usz in unit_sizes:
                res = _try_parse_unit_table(dec, off, size, usz)
                if res is not None and len(res[0]) >= 1:
                    parsed_units = res[0]
                    break
            if parsed_units is not None:
                break

    if parsed_units is None:
        return [], []

    objects: list[MapObject] = []
    player_tcs: dict[int, tuple[float, float]] = {}
    player_pts: dict[int, list[tuple[float, float]]] = {}

    for pid, ux, uy, uconst in parsed_units:
        if 1 <= pid <= 8:
            player_pts.setdefault(pid, []).append((ux, uy))
            if uconst in (109, 142) and pid not in player_tcs:
                player_tcs[pid] = (ux, uy)
        kind = _map_scenario_unit_kind(uconst)
        if kind is not None:
            owner = pid if 1 <= pid <= 8 else None
            objects.append(MapObject(kind=kind, x=ux, y=uy, player_id=owner, raw_name=str(uconst)))

    active_pids = sorted(set(player_tcs.keys()) | set(player_pts.keys()))
    player_starts: list[PlayerStart] = []
    half = max(1, (len(active_pids) + 1) // 2)
    for idx, pid in enumerate(active_pids):
        if pid in player_tcs:
            px, py = player_tcs[pid]
        else:
            pts = player_pts[pid]
            px = sum(p[0] for p in pts) / len(pts)
            py = sum(p[1] for p in pts) / len(pts)
        team_id = 1 if idx < half else 2
        player_starts.append(PlayerStart(player_id=pid, x=px, y=py, team_id=team_id))

    return objects, player_starts


def load_scenario_raw(path: Path) -> ScenarioMapData:
    """Parse an `.aoe2scenario` or `.scx` file into raw numeric terrain, elevation, and objects."""
    data = path.read_bytes()
    ver, dec = _decompress_scenario(data)
    fver = struct.unpack_from("<f", dec, 4)[0] if len(dec) >= 8 else 1.21
    size, stride, tpos, tend = _locate_map_section(dec)

    raw_bytes = np.frombuffer(dec, dtype=np.uint8, count=size * size * stride, offset=tpos)
    tiles = raw_bytes.reshape((size, size, stride))
    terrain_ids = tiles[:, :, 0].copy()
    elevation = np.clip(tiles[:, :, 1].astype(np.float32), 0.0, 7.0)

    objects, player_starts = _parse_units_and_starts(dec, tend, size, fver)
    name = path.stem.replace("_", " ").strip() or "Scenario"

    return ScenarioMapData(
        name=name,
        version=ver,
        size=size,
        terrain_ids=terrain_ids,
        elevation=elevation,
        objects=objects,
        player_starts=player_starts,
    )


def load_scenario_file(
    path: Path,
    *,
    name: str | None = None,
    players: int | None = None,
) -> MapGrid:
    """Load an `.aoe2scenario` or `.scx` file directly into a renderable `MapGrid`."""
    from aoe2previewz.rms.generator import _add_coastline_beaches, _is_water_array

    scx = load_scenario_raw(path)
    lut = np.array([int(resolve_terrain(str(tid))) for tid in range(256)], dtype=np.uint8)
    terrain = lut[scx.terrain_ids]
    elevation = scx.elevation.copy()

    _add_coastline_beaches(terrain)
    elevation[_is_water_array(terrain)] = 0.0

    starts = list(scx.player_starts)
    if players is not None and len(starts) > players:
        starts = starts[:players]
    eff_players = players if players is not None else max(2, len(starts))

    return MapGrid(
        name=name or scx.name,
        size=scx.size,
        seed=0,
        players=eff_players,
        terrain=terrain,
        elevation=elevation,
        player_starts=starts,
        objects=list(scx.objects),
        cliffs=[],
        land_ids=None,
        source_path=str(path),
        warnings=list(scx.warnings),
    )


def load_map_grid(
    discovered_path: Path,
    *,
    name: str,
    map_size: MapSize,
    players: int,
    seed: int,
    steam_dir: Path | None = None,
) -> MapGrid:
    """Load a replay (`.aoe2record`), scenario (`.aoe2scenario`/`.scx`), or `.rms`/`.rms2` script."""
    from aoe2previewz.formats.replay import is_replay_file, load_replay_file
    from aoe2previewz.rms.generator import generate_map_from_rms
    from aoe2previewz.rms.parser import parse_rms_file
    from aoe2previewz.steam import include_dirs_for_map, pretty_map_name

    if is_replay_file(discovered_path):
        explicit_name = None if name == pretty_map_name(discovered_path.stem) else name
        return load_replay_file(discovered_path, name=explicit_name)

    if is_scenario_file(discovered_path):
        return load_scenario_file(discovered_path, name=name, players=players)

    include_dirs = include_dirs_for_map(discovered_path, steam_dir)
    script = parse_rms_file(
        discovered_path,
        seed=seed,
        map_size=map_size,
        players=players,
        include_dirs=include_dirs,
    )
    script.name = name
    return generate_map_from_rms(
        script,
        map_size=map_size,
        players=players,
        seed=seed,
        source_path=str(discovered_path),
    )
