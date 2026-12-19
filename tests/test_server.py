"""Tests for the persistent JSON-RPC 2.0 stdio server (``aoe2previewz serve``)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aoe2previewz.render import gpu_available
from aoe2previewz.render.diorama3d import NO_GPU_ENV
from aoe2previewz.server import (
    ENGINE_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    EngineServer,
    serve_stdio,
)
from aoe2previewz.steam import sample_maps_dir

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="no OpenGL 3.3 context on this machine")


def _call(server: EngineServer, method: str, params: dict[str, Any] | None = None, req_id: Any = 1) -> dict[str, Any]:
    req: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        req["params"] = params
    raw = server.handle_line(json.dumps(req))
    assert raw is not None
    parsed = json.loads(raw)
    assert parsed["jsonrpc"] == "2.0"
    assert parsed["id"] == req_id
    return parsed


def _arabia() -> str:
    return str(sample_maps_dir() / "Arabia.rms")


def _islands() -> str:
    return str(sample_maps_dir() / "Islands.rms")


def test_ping_detect_and_list() -> None:
    server = EngineServer()

    ping = _call(server, "ping")
    assert ping["result"]["ok"] is True
    assert ping["result"]["protocol"] == PROTOCOL_VERSION
    assert isinstance(ping["result"]["gpu_available"], bool)

    detect = _call(server, "detect", req_id=2)
    assert detect["result"]["total_maps"] >= 5
    assert detect["result"]["total_maps"] >= detect["result"]["official_maps"] + detect["result"]["sample_maps"]

    all_maps = _call(server, "list", {"search": "arab"}, req_id=3)["result"]
    assert any(m["id"] == "arabia" for m in all_maps)
    target_cat = all_maps[0]["category"]

    filtered = _call(server, "list", {"category": target_cat, "search": "arab"}, req_id=4)["result"]
    assert filtered and all(m["category"] == target_cat for m in filtered)
    assert any(m["id"] == "arabia" for m in filtered)


def test_render_info_cache_reuse_and_clear(tmp_path: Path) -> None:
    server = EngineServer()
    out_diorama = tmp_path / "arabia_diorama.png"
    out_parchment = tmp_path / "arabia_parchment.png"
    out_info = tmp_path / "arabia_info.png"

    r1 = _call(
        server,
        "render",
        {
            "map": _arabia(),
            "style": "diorama",
            "size": "tiny",
            "players": 2,
            "seed": 7,
            "width": 640,
            "height": 420,
            "output": str(out_diorama),
        },
        req_id=1,
    )
    assert r1["result"]["cache_hit"] is False
    assert r1["result"]["seed"] == 7
    assert out_diorama.is_file() and out_diorama.stat().st_size > 1_000

    # Style switch hits the cached MapGrid.
    r2 = _call(
        server,
        "render",
        {
            "map": _arabia(),
            "style": "parchment",
            "size": "tiny",
            "players": 2,
            "seed": 7,
            "width": 640,
            "height": 420,
            "output": str(out_parchment),
        },
        req_id=2,
    )
    assert r2["result"]["cache_hit"] is True
    assert out_parchment.is_file() and out_parchment.stat().st_size > 1_000

    r3 = _call(
        server,
        "render",
        {
            "map": _arabia(),
            "style": "infographic",
            "size": "tiny",
            "players": 2,
            "seed": 7,
            "width": 960,
            "height": 540,
            "output": str(out_info),
        },
        req_id=3,
    )
    assert r3["result"]["cache_hit"] is True
    assert out_info.is_file() and out_info.stat().st_size > 1_000

    info = _call(
        server,
        "info",
        {"map": _arabia(), "size": "tiny", "players": 2, "seed": 7},
        req_id=4,
    )
    assert info["result"]["cache_hit"] is True
    assert info["result"]["map_id"] == "arabia"
    assert "resources" in info["result"]

    stats = _call(server, "cache_stats", req_id=5)["result"]
    assert stats["grid_entries"] == 1
    assert stats["grid_misses"] == 1
    assert stats["grid_hits"] == 3

    cleared = _call(server, "clear_cache", req_id=6)["result"]
    assert cleared == {"cleared": True}
    stats_after = _call(server, "cache_stats", req_id=7)["result"]
    assert stats_after["grid_entries"] == 0
    assert stats_after["scene_entries"] == 0


def test_diorama3d_fallback_does_not_leak_warning_into_cached_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NO_GPU_ENV, "1")
    server = EngineServer()

    r_3d = _call(
        server,
        "render",
        {
            "map": _islands(),
            "style": "diorama3d",
            "size": "tiny",
            "players": 2,
            "seed": 11,
            "width": 640,
            "height": 420,
            "output": str(tmp_path / "islands_3d_fallback.png"),
        },
        req_id=1,
    )
    assert r_3d["result"]["cache_hit"] is False
    assert r_3d["result"]["scene_cache_hit"] is False
    assert any("diorama3d unavailable" in w for w in r_3d["result"]["warnings"])

    # Subsequent 2D render using the same cached MapGrid must NOT inherit the fallback warning.
    r_2d = _call(
        server,
        "render",
        {
            "map": _islands(),
            "style": "diorama",
            "size": "tiny",
            "players": 2,
            "seed": 11,
            "width": 640,
            "height": 420,
            "output": str(tmp_path / "islands_2d.png"),
        },
        req_id=2,
    )
    assert r_2d["result"]["cache_hit"] is True
    assert not any("diorama3d unavailable" in w for w in r_2d["result"]["warnings"])


def test_export3d_shares_cached_scene_and_animate_gif(tmp_path: Path) -> None:
    server = EngineServer()
    usdz_path = tmp_path / "islands.usdz"
    glb_path = tmp_path / "islands.glb"
    gif_path = tmp_path / "islands.gif"

    e1 = _call(
        server,
        "export3d",
        {
            "map": _islands(),
            "format": "usdz",
            "size": "tiny",
            "players": 2,
            "seed": 5,
            "resolution": 32,
            "output": str(usdz_path),
        },
        req_id=1,
    )
    assert e1["result"]["cache_hit"] is False
    assert e1["result"]["scene_cache_hit"] is False
    assert usdz_path.is_file() and usdz_path.stat().st_size > 1_000

    e2 = _call(
        server,
        "export3d",
        {
            "map": _islands(),
            "format": "glb",
            "size": "tiny",
            "players": 2,
            "seed": 5,
            "resolution": 32,
            "output": str(glb_path),
        },
        req_id=2,
    )
    assert e2["result"]["cache_hit"] is True
    assert e2["result"]["scene_cache_hit"] is True
    assert glb_path.is_file() and glb_path.stat().st_size > 1_000

    anim = _call(
        server,
        "animate",
        {
            "map": _islands(),
            "format": "gif",
            "frames": 4,
            "fps": 6,
            "size": "tiny",
            "players": 2,
            "seed": 5,
            "width": 320,
            "height": 240,
            "output": str(gif_path),
        },
        req_id=3,
    )
    assert anim["result"]["cache_hit"] is True
    assert anim["result"]["format"] == "gif"
    assert anim["result"]["frames"] == 4
    assert gif_path.is_file() and gif_path.stat().st_size > 1_000


def test_lru_grid_eviction() -> None:
    server = EngineServer(max_grid_cache=1, max_scene_cache=1)

    _call(server, "info", {"map": _arabia(), "size": "tiny", "players": 2, "seed": 1}, req_id=1)
    assert _call(server, "cache_stats", req_id=2)["result"]["grid_entries"] == 1

    # Inserting a second map evicts the first.
    _call(server, "info", {"map": _islands(), "size": "tiny", "players": 2, "seed": 1}, req_id=3)
    assert _call(server, "cache_stats", req_id=4)["result"]["grid_entries"] == 1

    # Asking for Arabia again is a cache miss.
    again = _call(server, "info", {"map": _arabia(), "size": "tiny", "players": 2, "seed": 1}, req_id=5)
    assert again["result"]["cache_hit"] is False


@needs_gpu
def test_diorama3d_reuses_scene_across_camera_angles(tmp_path: Path) -> None:
    server = EngineServer()

    r1 = _call(
        server,
        "render",
        {
            "map": _islands(),
            "style": "diorama3d",
            "size": "tiny",
            "players": 2,
            "seed": 13,
            "width": 640,
            "height": 420,
            "camera_yaw": 45,
            "camera_pitch": 32,
            "output": str(tmp_path / "yaw45.png"),
        },
        req_id=1,
    )
    assert r1["result"]["cache_hit"] is False
    assert r1["result"]["scene_cache_hit"] is False
    assert not any("diorama3d unavailable" in w for w in r1["result"]["warnings"])

    r2 = _call(
        server,
        "render",
        {
            "map": _islands(),
            "style": "diorama3d",
            "size": "tiny",
            "players": 2,
            "seed": 13,
            "width": 640,
            "height": 420,
            "camera_yaw": 135,
            "camera_pitch": 40,
            "output": str(tmp_path / "yaw135.png"),
        },
        req_id=2,
    )
    assert r2["result"]["cache_hit"] is True
    assert r2["result"]["scene_cache_hit"] is True


def test_protocol_errors_notifications_and_recovery() -> None:
    server = EngineServer()

    bad_json = json.loads(server.handle_line("{not valid json") or "")
    assert bad_json["error"]["code"] == PARSE_ERROR
    assert bad_json["id"] is None

    bad_root = json.loads(server.handle_line("[]") or "")
    assert bad_root["error"]["code"] == INVALID_REQUEST

    bad_ver = json.loads(server.handle_line(json.dumps({"jsonrpc": "1.0", "id": 1, "method": "ping"})) or "")
    assert bad_ver["error"]["code"] == INVALID_REQUEST

    unknown = _call(server, "does_not_exist", req_id=2)
    assert unknown["error"]["code"] == METHOD_NOT_FOUND

    missing_map = _call(server, "info", {}, req_id=3)
    assert missing_map["error"]["code"] == INVALID_PARAMS

    bool_as_int = _call(server, "info", {"map": _arabia(), "players": True}, req_id=4)
    assert bool_as_int["error"]["code"] == INVALID_PARAMS

    nonexistent = _call(server, "info", {"map": "/tmp/does_not_exist_aoe2_map.rms"}, req_id=5)
    assert nonexistent["error"]["code"] == ENGINE_ERROR

    # Notifications omit `id` and produce no response.
    notif = server.handle_line(json.dumps({"jsonrpc": "2.0", "method": "clear_cache"}))
    assert notif is None

    # Server stays healthy after all error cases.
    ok = _call(server, "ping", req_id="ok-after-errors")
    assert ok["result"]["ok"] is True


def test_serve_stdio_redirects_stray_stdout_to_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    def noisy_ping(self: EngineServer, params: dict[str, Any]) -> dict[str, Any]:
        print("accidental stray stdout noise")
        return {"ok": True}

    monkeypatch.setattr(EngineServer, "_handle_ping", noisy_ping)
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "shutdown"}) + "\n"
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)

    rc = serve_stdio(stdin=stdin, stdout=stdout)
    assert rc == 0
    lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["result"] == {"ok": True}
    assert json.loads(lines[1])["result"] == {"ok": True}
    assert "accidental stray stdout noise" in stderr.getvalue()


def test_cli_serve_subprocess_jsonl_roundtrip(tmp_path: Path) -> None:
    out_png = tmp_path / "sub_arabia.png"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "render",
            "params": {
                "map": _arabia(),
                "style": "diorama",
                "size": "tiny",
                "players": 2,
                "seed": 42,
                "width": 640,
                "height": 420,
                "output": str(out_png),
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "info",
            "params": {
                "map": _arabia(),
                "size": "tiny",
                "players": 2,
                "seed": 42,
            },
        },
        {"jsonrpc": "2.0", "id": 4, "method": "cache_stats"},
        {"jsonrpc": "2.0", "id": 5, "method": "shutdown"},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"

    cli_bin = Path(sys.executable).with_name("aoe2previewz")
    cmd = [str(cli_bin), "serve"] if cli_bin.is_file() else [
        sys.executable,
        "-c",
        "from aoe2previewz.cli import app; app()",
        "serve",
    ]
    proc = subprocess.run(
        cmd,
        input=payload,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 5, f"Unexpected stdout lines: {proc.stdout!r}\nstderr: {proc.stderr!r}"
    responses = [json.loads(ln) for ln in lines]

    assert responses[0]["id"] == 1 and responses[0]["result"]["ok"] is True
    assert responses[1]["id"] == 2 and responses[1]["result"]["cache_hit"] is False
    assert responses[2]["id"] == 3 and responses[2]["result"]["cache_hit"] is True
    assert responses[3]["id"] == 4 and responses[3]["result"]["grid_hits"] == 1
    assert responses[4]["id"] == 5 and responses[4]["result"]["ok"] is True
    assert out_png.is_file() and out_png.stat().st_size > 1_000
