"""Persistent local JSON-RPC 2.0 stdio server for AoE2Previewz (``aoe2previewz serve``).

Speaks newline-delimited JSON (JSONL) over ``stdin``/``stdout`` with zero extra
dependencies, keeping ``MapGrid`` and ``DioramaScene`` caches (and the GPU
context) warm across requests from thin clients such as the macOS SwiftUI app.
"""

from __future__ import annotations

import contextlib
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Generic, TextIO, TypeVar

from aoe2previewz import __version__
from aoe2previewz.export3d import (
    DioramaScene,
    Export3DFormat,
    build_diorama_scene,
    write_glb,
    write_usdz,
)
from aoe2previewz.knowledge import count_grid_resources, get_map_intel
from aoe2previewz.models import DiscoveredMap, MapGrid, MapSize, RenderConfig
from aoe2previewz.render import (
    Diorama3DUnavailable,
    gpu_available,
    render_diorama,
    render_diorama3d,
    render_map,
)
from aoe2previewz.render import diorama3d as _diorama3d
from aoe2previewz.render.animate import (
    AnimationConfig,
    AnimationFormat,
    export_animated_diorama,
)
from aoe2previewz.rms import generate_map_from_rms, parse_rms_file
from aoe2previewz.steam import (
    discover_maps,
    find_aoe2de_installs,
    include_dirs_for_map,
    resolve_map_query,
)

PROTOCOL_VERSION = "1.0"
RENDER_STYLES = ("diorama", "diorama3d", "parchment", "tactical", "infographic")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
ENGINE_ERROR = -32000

_T = TypeVar("_T")


class _InvalidParamsError(ValueError):
    """Raised when JSON-RPC method parameters fail validation."""


class _LRUCache(Generic[_T]):
    """Simple bounded LRU cache tracking hit/miss statistics."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max(0, int(max_size))
        self._items: OrderedDict[tuple[Any, ...], _T] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> _T | None:
        if self.max_size == 0:
            self.misses += 1
            return None
        if key in self._items:
            self._items.move_to_end(key)
            self.hits += 1
            return self._items[key]
        self.misses += 1
        return None

    def put(self, key: tuple[Any, ...], value: _T) -> None:
        if self.max_size == 0:
            return
        if key in self._items:
            self._items.move_to_end(key)
            self._items[key] = value
            return
        self._items[key] = value
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


def _require_str(params: dict[str, Any], key: str) -> str:
    val = params.get(key)
    if not isinstance(val, str) or not val.strip():
        raise _InvalidParamsError(f"Parameter '{key}' must be a non-empty string.")
    return val


def _opt_str(params: dict[str, Any], key: str, default: str | None = None) -> str | None:
    if key not in params or params[key] is None:
        return default
    val = params[key]
    if not isinstance(val, str):
        raise _InvalidParamsError(f"Parameter '{key}' must be a string or null.")
    return val


def _opt_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    if key not in params or params[key] is None:
        return default
    val = params[key]
    if not isinstance(val, bool):
        raise _InvalidParamsError(f"Parameter '{key}' must be a boolean.")
    return val


def _opt_int(
    params: dict[str, Any],
    key: str,
    default: int | None,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if key not in params or params[key] is None:
        return default
    val = params[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise _InvalidParamsError(f"Parameter '{key}' must be an integer.")
    if min_val is not None and val < min_val:
        raise _InvalidParamsError(f"Parameter '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise _InvalidParamsError(f"Parameter '{key}' must be <= {max_val}.")
    return val


def _opt_float(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if key not in params or params[key] is None:
        return default
    val = params[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _InvalidParamsError(f"Parameter '{key}' must be a number.")
    fval = float(val)
    if min_val is not None and fval < min_val:
        raise _InvalidParamsError(f"Parameter '{key}' must be >= {min_val}.")
    if max_val is not None and fval > max_val:
        raise _InvalidParamsError(f"Parameter '{key}' must be <= {max_val}.")
    return fval


def _opt_path(params: dict[str, Any], key: str) -> Path | None:
    raw = _opt_str(params, key, None)
    if raw is None:
        return None
    if not raw.strip():
        raise _InvalidParamsError(f"Parameter '{key}' must not be blank.")
    return Path(raw).expanduser()


def _parse_map_size(params: dict[str, Any]) -> MapSize:
    raw = _opt_str(params, "size", MapSize.MEDIUM.value)
    assert raw is not None
    norm = raw.lower().strip()
    try:
        return MapSize(norm)
    except ValueError as exc:
        allowed = ", ".join(s.value for s in MapSize)
        raise _InvalidParamsError(f"Parameter 'size' must be one of: {allowed}.") from exc


def _resolve_seed(params: dict[str, Any]) -> int:
    random_seed = _opt_bool(params, "random_seed", False)
    if random_seed:
        return random.randint(1, 999999)
    if "seed" in params and params["seed"] is None:
        return random.randint(1, 999999)
    val = _opt_int(params, "seed", 42)
    assert val is not None
    return val


def _error_response(req_id: Any, code: int, message: str) -> str:
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }
    return json.dumps(payload, separators=(",", ":"))


def _ok_response(req_id: Any, result: Any) -> str:
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }
    return json.dumps(payload, separators=(",", ":"))


class EngineServer:
    """Stateful JSON-RPC 2.0 request dispatcher with bounded LRU caches."""

    def __init__(self, *, max_grid_cache: int = 16, max_scene_cache: int = 8) -> None:
        self._grid_cache: _LRUCache[MapGrid] = _LRUCache(max_grid_cache)
        self._scene_cache: _LRUCache[DioramaScene] = _LRUCache(max_scene_cache)
        self.should_exit = False
        self._methods: dict[str, Callable[[dict[str, Any]], Any]] = {
            "ping": self._handle_ping,
            "detect": self._handle_detect,
            "list": self._handle_list,
            "render": self._handle_render,
            "info": self._handle_info,
            "export3d": self._handle_export3d,
            "animate": self._handle_animate,
            "cache_stats": self._handle_cache_stats,
            "clear_cache": self._handle_clear_cache,
            "shutdown": self._handle_shutdown,
        }

    def _get_or_build_grid(
        self,
        map_query: str,
        *,
        size: MapSize,
        players: int,
        seed: int,
        steam_dir: Path | None,
    ) -> tuple[DiscoveredMap, MapGrid, tuple[Any, ...], bool]:
        discovered = resolve_map_query(map_query, steam_dir=steam_dir)
        include_dirs = include_dirs_for_map(discovered.path, steam_dir)
        mtime_ns = discovered.path.stat().st_mtime_ns
        key = (
            str(discovered.path.resolve()),
            mtime_ns,
            size.value,
            players,
            seed,
            tuple(str(p) for p in include_dirs),
        )
        cached = self._grid_cache.get(key)
        if cached is not None:
            return discovered, cached, key, True

        script = parse_rms_file(
            discovered.path,
            seed=seed,
            map_size=size,
            players=players,
            include_dirs=include_dirs,
        )
        script.name = discovered.name
        grid = generate_map_from_rms(
            script,
            map_size=size,
            players=players,
            seed=seed,
            source_path=str(discovered.path),
        )
        self._grid_cache.put(key, grid)
        return discovered, grid, key, False

    def _get_or_build_scene(
        self,
        grid: MapGrid,
        grid_key: tuple[Any, ...],
        *,
        resolution: int,
        include_resources: bool,
    ) -> tuple[DioramaScene, bool]:
        key = (grid_key, resolution, include_resources)
        cached = self._scene_cache.get(key)
        if cached is not None:
            return cached, True

        scene = build_diorama_scene(
            grid,
            resolution=resolution,
            include_resources=include_resources,
        )
        self._scene_cache.put(key, scene)
        return scene, False

    def _handle_ping(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
            "gpu_available": gpu_available(),
        }

    def _handle_detect(self, params: dict[str, Any]) -> dict[str, Any]:
        steam_dir = _opt_path(params, "steam_dir")
        installs = find_aoe2de_installs(steam_dir)
        maps = discover_maps(steam_dir=steam_dir, include_samples=True)
        official_count = sum(
            1 for m in maps if m.category in ("official", "real_world", "special", "battle_royale")
        )
        sample_count = sum(1 for m in maps if m.category == "sample")
        return {
            "installs": [{"path": str(p), "source": src} for p, src in installs],
            "official_maps": official_count,
            "sample_maps": sample_count,
            "total_maps": len(maps),
        }

    def _handle_list(self, params: dict[str, Any]) -> list[dict[str, str]]:
        steam_dir = _opt_path(params, "steam_dir")
        category = _opt_str(params, "category")
        search = _opt_str(params, "search")
        include_samples = _opt_bool(params, "include_samples", True)

        maps = discover_maps(steam_dir=steam_dir, include_samples=include_samples)
        if category:
            cat_norm = category.lower()
            maps = [m for m in maps if m.category == cat_norm]
        if search:
            q = search.lower()
            maps = [m for m in maps if q in m.name.lower() or q in m.id]

        return [
            {
                "id": m.id,
                "name": m.name,
                "path": str(m.path),
                "category": m.category,
                "source": m.source,
                "extension": m.extension,
            }
            for m in maps
        ]

    def _handle_render(self, params: dict[str, Any]) -> dict[str, Any]:
        map_query = _require_str(params, "map")
        style_raw = _opt_str(params, "style", "diorama")
        assert style_raw is not None
        style_norm = style_raw.lower().strip()
        if style_norm not in RENDER_STYLES:
            raise _InvalidParamsError(f"Parameter 'style' must be one of: {', '.join(RENDER_STYLES)}.")

        players = _opt_int(params, "players", 4, min_val=2, max_val=8)
        assert players is not None
        size = _parse_map_size(params)
        effective_seed = _resolve_seed(params)
        default_w = 1920 if style_norm == "infographic" else 1600
        default_h = 1080 if style_norm == "infographic" else 1040
        effective_width = _opt_int(params, "width", default_w, min_val=400, max_val=4096)
        effective_height = _opt_int(params, "height", default_h, min_val=300, max_val=4096)
        assert effective_width is not None and effective_height is not None
        output = _opt_path(params, "output")
        steam_dir = _opt_path(params, "steam_dir")
        show_title = _opt_bool(params, "show_title", True)
        show_resources = _opt_bool(params, "show_resources", True)
        show_badges = _opt_bool(params, "show_badges", True)
        camera_yaw = _opt_float(params, "camera_yaw", 45.0)
        camera_pitch = _opt_float(params, "camera_pitch", 32.0, min_val=5.0, max_val=89.0)
        use_game_assets = _opt_bool(params, "use_game_assets", False)

        t0 = time.perf_counter()
        discovered, grid, grid_key, cache_hit = self._get_or_build_grid(
            map_query,
            size=size,
            players=players,
            seed=effective_seed,
            steam_dir=steam_dir,
        )
        cfg = RenderConfig(
            style=style_norm,  # type: ignore[arg-type]
            width=effective_width,
            height=effective_height,
            show_title_card=show_title,
            show_resources=show_resources,
            show_player_badges=show_badges,
            camera_yaw=camera_yaw,
            camera_pitch=camera_pitch,
            use_game_assets=use_game_assets,
            steam_dir=steam_dir,
        )

        # Keep cached MapGrid.warnings immutable across requests.
        base_warnings = list(grid.warnings)
        extra_warnings: list[str] = []
        scene_cache_hit = False
        try:
            if style_norm == "diorama3d":
                try:
                    _diorama3d._get_context()
                    scene, scene_cache_hit = self._get_or_build_scene(
                        grid,
                        grid_key,
                        resolution=grid.size,
                        include_resources=show_resources,
                    )
                    img = render_diorama3d(grid, cfg, scene=scene)
                except Diorama3DUnavailable as exc:
                    extra_warnings.append(
                        f"diorama3d unavailable ({exc}); rendered the 2.5D diorama instead"
                    )
                    img = render_diorama(grid, cfg)
            else:
                img = render_map(grid, cfg)
            if len(grid.warnings) > len(base_warnings):
                extra_warnings.extend(grid.warnings[len(base_warnings):])
        finally:
            grid.warnings[:] = base_warnings

        out_path = output or Path("out") / f"{discovered.id}_{style_norm}_s{effective_seed}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG", optimize=(style_norm != "diorama3d"))
        elapsed = round(time.perf_counter() - t0, 2)

        return {
            "map_id": discovered.id,
            "name": discovered.name,
            "style": style_norm,
            "output": str(out_path.resolve()),
            "width": effective_width,
            "height": effective_height,
            "seed": effective_seed,
            "elapsed_seconds": elapsed,
            "cache_hit": cache_hit,
            "scene_cache_hit": scene_cache_hit,
            "stats": grid.summary_stats(),
            "warnings": base_warnings + extra_warnings,
        }

    def _handle_info(self, params: dict[str, Any]) -> dict[str, Any]:
        map_query = _require_str(params, "map")
        players = _opt_int(params, "players", 4, min_val=2, max_val=8)
        assert players is not None
        size = _parse_map_size(params)
        effective_seed = _resolve_seed(params)
        steam_dir = _opt_path(params, "steam_dir")

        discovered, grid, _, cache_hit = self._get_or_build_grid(
            map_query,
            size=size,
            players=players,
            seed=effective_seed,
            steam_dir=steam_dir,
        )
        intel = get_map_intel(discovered.name, grid=grid, players=players, map_size=size)
        stats = grid.summary_stats()
        resources = count_grid_resources(grid)
        return {
            "map_id": discovered.id,
            "name": discovered.name,
            "archetype": intel.archetype,
            "tags": list(intel.tags),
            "summary": intel.summary,
            "is_fallback": intel.is_fallback,
            "mode_label": intel.mode_label,
            "resource_profile": {
                "wood": intel.resource_profile.wood,
                "food": intel.resource_profile.food,
                "gold": intel.resource_profile.gold,
                "stone": intel.resource_profile.stone,
                "water": intel.resource_profile.water,
                "notes": intel.resource_profile.notes,
            },
            "suggested_civs": [{"civ": c.civ, "reason": c.reason} for c in intel.suggested_civs],
            "strategy_tips": list(intel.strategy_tips),
            "stats": stats,
            "resources": resources,
            "seed": effective_seed,
            "cache_hit": cache_hit,
        }

    def _handle_export3d(self, params: dict[str, Any]) -> dict[str, Any]:
        map_query = _require_str(params, "map")
        output = _opt_path(params, "output")
        fmt_raw = _opt_str(params, "format")
        resolved_fmt: Export3DFormat
        if fmt_raw is not None:
            fmt_norm = fmt_raw.lower().strip().lstrip(".")
            if fmt_norm not in ("glb", "usdz"):
                raise _InvalidParamsError("Parameter 'format' must be one of: glb, usdz.")
            resolved_fmt = fmt_norm  # type: ignore[assignment]
        elif output is not None and output.suffix.lower() == ".usdz":
            resolved_fmt = "usdz"
        else:
            resolved_fmt = "glb"

        players = _opt_int(params, "players", 4, min_val=2, max_val=8)
        assert players is not None
        size = _parse_map_size(params)
        effective_seed = _resolve_seed(params)
        resolution = _opt_int(params, "resolution", 84, min_val=24, max_val=200)
        assert resolution is not None
        show_resources = _opt_bool(params, "show_resources", True)
        steam_dir = _opt_path(params, "steam_dir")

        t0 = time.perf_counter()
        discovered, grid, grid_key, cache_hit = self._get_or_build_grid(
            map_query,
            size=size,
            players=players,
            seed=effective_seed,
            steam_dir=steam_dir,
        )
        scene, scene_cache_hit = self._get_or_build_scene(
            grid,
            grid_key,
            resolution=resolution,
            include_resources=show_resources,
        )
        out_path = output or Path("out") / f"{discovered.id}_s{effective_seed}.{resolved_fmt}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resolved_fmt == "usdz":
            write_usdz(scene, out_path)
        else:
            write_glb(scene, out_path)
        elapsed = round(time.perf_counter() - t0, 2)

        return {
            "map_id": discovered.id,
            "name": discovered.name,
            "format": resolved_fmt,
            "output": str(out_path.resolve()),
            "vertices": scene.vertex_count,
            "triangles": scene.triangle_count,
            "props": scene.prop_count,
            "parts": [p.name for p in scene.parts],
            "seed": effective_seed,
            "elapsed_seconds": elapsed,
            "cache_hit": cache_hit,
            "scene_cache_hit": scene_cache_hit,
            "stats": grid.summary_stats(),
            "warnings": list(grid.warnings),
        }

    def _handle_animate(self, params: dict[str, Any]) -> dict[str, Any]:
        map_query = _require_str(params, "map")
        output = _opt_path(params, "output")
        fmt_raw = _opt_str(params, "format")
        resolved_fmt: AnimationFormat
        if fmt_raw is not None:
            fmt_norm = fmt_raw.lower().strip().lstrip(".")
            if fmt_norm not in ("gif", "apng", "mp4"):
                raise _InvalidParamsError("Parameter 'format' must be one of: gif, apng, mp4.")
            resolved_fmt = fmt_norm  # type: ignore[assignment]
        elif output is not None:
            ext = output.suffix.lower().lstrip(".")
            if ext == "mp4":
                resolved_fmt = "mp4"
            elif ext in ("apng", "png"):
                resolved_fmt = "apng"
            else:
                resolved_fmt = "gif"
        else:
            resolved_fmt = "gif"

        frames = _opt_int(params, "frames", 24, min_val=4, max_val=96)
        fps = _opt_int(params, "fps", 12, min_val=4, max_val=30)
        players = _opt_int(params, "players", 4, min_val=2, max_val=8)
        width = _opt_int(params, "width", 960, min_val=320, max_val=2560)
        height = _opt_int(params, "height", 624, min_val=240, max_val=2560)
        assert frames is not None and fps is not None and players is not None
        assert width is not None and height is not None
        size = _parse_map_size(params)
        effective_seed = _resolve_seed(params)
        show_title = _opt_bool(params, "show_title", True)
        show_resources = _opt_bool(params, "show_resources", True)
        show_badges = _opt_bool(params, "show_badges", True)
        use_game_assets = _opt_bool(params, "use_game_assets", False)
        steam_dir = _opt_path(params, "steam_dir")

        t0 = time.perf_counter()
        discovered, grid, _, cache_hit = self._get_or_build_grid(
            map_query,
            size=size,
            players=players,
            seed=effective_seed,
            steam_dir=steam_dir,
        )
        out_path = output or Path("out") / f"{discovered.id}_s{effective_seed}.{resolved_fmt}"
        cfg = AnimationConfig(
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            show_title_card=show_title,
            show_resources=show_resources,
            show_player_badges=show_badges,
            use_game_assets=use_game_assets,
            steam_dir=steam_dir,
        )

        base_warnings = list(grid.warnings)
        extra_warnings: list[str] = []
        try:
            anim = export_animated_diorama(grid, out_path, fmt=resolved_fmt, config=cfg)
            if len(grid.warnings) > len(base_warnings):
                extra_warnings.extend(grid.warnings[len(base_warnings):])
        finally:
            grid.warnings[:] = base_warnings

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "map_id": discovered.id,
            "name": discovered.name,
            "format": anim.format,
            "output": str(anim.output_path),
            "width": anim.width,
            "height": anim.height,
            "frames": anim.frames,
            "fps": anim.fps,
            "used_game_assets": anim.used_game_assets,
            "seed": effective_seed,
            "elapsed_seconds": elapsed,
            "cache_hit": cache_hit,
            "stats": grid.summary_stats(),
            "warnings": base_warnings + extra_warnings + anim.warnings,
        }

    def _handle_cache_stats(self, params: dict[str, Any]) -> dict[str, int]:
        return {
            "grid_entries": len(self._grid_cache),
            "grid_hits": self._grid_cache.hits,
            "grid_misses": self._grid_cache.misses,
            "scene_entries": len(self._scene_cache),
            "scene_hits": self._scene_cache.hits,
            "scene_misses": self._scene_cache.misses,
        }

    def _handle_clear_cache(self, params: dict[str, Any]) -> dict[str, bool]:
        self._grid_cache.clear()
        self._scene_cache.clear()
        return {"cleared": True}

    def _handle_shutdown(self, params: dict[str, Any]) -> dict[str, bool]:
        self.should_exit = True
        return {"ok": True}

    def handle_line(self, raw_line: str) -> str | None:
        """Process one JSON-RPC 2.0 JSONL line. Returns ``None`` for notifications."""
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return _error_response(None, PARSE_ERROR, f"Parse error: {exc.msg}")

        if not isinstance(req, dict):
            return _error_response(None, INVALID_REQUEST, "Request must be a JSON object.")

        is_notification = "id" not in req
        req_id = req.get("id")
        if not is_notification and (isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None)))):
            return _error_response(None, INVALID_REQUEST, "Request 'id' must be a string, integer, or null.")

        if req.get("jsonrpc") != "2.0":
            return None if is_notification else _error_response(
                req_id, INVALID_REQUEST, "Missing or invalid 'jsonrpc' field (expected '2.0')."
            )

        method = req.get("method")
        if not isinstance(method, str) or not method:
            return None if is_notification else _error_response(
                req_id, INVALID_REQUEST, "Field 'method' must be a non-empty string."
            )

        raw_params = req.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return None if is_notification else _error_response(
                req_id, INVALID_PARAMS, "Field 'params' must be a JSON object when provided."
            )

        handler = self._methods.get(method)
        if handler is None:
            return None if is_notification else _error_response(
                req_id, METHOD_NOT_FOUND, f"Unknown method: {method}"
            )

        try:
            result = handler(params)
        except _InvalidParamsError as exc:
            return None if is_notification else _error_response(req_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # noqa: BLE001 - keep the persistent server loop alive
            msg = str(exc) or exc.__class__.__name__
            return None if is_notification else _error_response(req_id, ENGINE_ERROR, f"{exc.__class__.__name__}: {msg}")

        if is_notification:
            return None
        return _ok_response(req_id, result)


def serve_stdio(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    max_grid_cache: int = 16,
    max_scene_cache: int = 8,
) -> int:
    """Run the JSON-RPC 2.0 JSONL server loop until EOF or ``shutdown``."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    server = EngineServer(max_grid_cache=max_grid_cache, max_scene_cache=max_scene_cache)

    for raw_line in in_stream:
        if not raw_line.strip():
            continue
        with contextlib.redirect_stdout(sys.stderr):
            response = server.handle_line(raw_line)
        if response is not None:
            out_stream.write(response + "\n")
            out_stream.flush()
        if server.should_exit:
            break
    return 0
