"""Tests for Discord bot feedback helpers and bot.py syntax."""

from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

BOT_DIR = Path(__file__).resolve().parent.parent / "tools" / "discord-bot"
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import feedback  # noqa: E402


def test_encode_decode_feedback_id_roundtrip_and_clamping() -> None:
    cid = feedback.encode_feedback_id("up", "amazon-tunnel", "diorama", 8, "large", 54974)
    assert len(cid) <= 100
    parsed = feedback.decode_feedback_id(cid)
    assert parsed == {
        "vote": "up",
        "map_id": "amazon-tunnel",
        "style": "diorama",
        "players": 8,
        "size": "large",
        "seed": 54974,
    }

    long_map = "a-very-long-custom-map-name-" * 6
    cid_long = feedback.encode_feedback_id("down", long_map, "infographic", 4, "medium", 42)
    assert len(cid_long) <= 100
    parsed_long = feedback.decode_feedback_id(cid_long)
    assert parsed_long is not None
    assert parsed_long["vote"] == "down"
    assert parsed_long["style"] == "infographic"
    assert parsed_long["seed"] == 42

    assert feedback.decode_feedback_id("not-a-feedback-id") is None
    assert feedback.decode_feedback_id("fb:x:arabia:diorama:4:medium:1") is None
    assert feedback.decode_feedback_id("fb:u:arabia:diorama:99:medium:1") is None
    assert feedback.decode_feedback_id("fb:u:arabia:diorama:4:medium:abc") is None


def test_hash_user_id_is_deterministic_and_private() -> None:
    raw = "123456789012345678"
    h1 = feedback.hash_user_id(raw)
    h2 = feedback.hash_user_id(int(raw))
    assert h1 == h2
    assert len(h1) == 12
    assert raw not in h1


def test_append_and_summarize_feedback_dedup_and_sha_filter(tmp_path: Path) -> None:
    fb_path = tmp_path / "feedback.jsonl"
    assert "No feedback" in feedback.summarize_feedback(fb_path)

    # First click up, then same user changes mind to down with note on same message.
    feedback.append_feedback(
        fb_path,
        vote="up",
        map_id="amazon-tunnel",
        map_name="Amazon Tunnel",
        style="diorama",
        players=8,
        size="large",
        seed=54974,
        user_id=101,
        message_id=9001,
        git_sha="aaa1111",
    )
    rec = feedback.append_feedback(
        fb_path,
        vote="down",
        map_id="amazon-tunnel",
        map_name="Amazon Tunnel",
        style="diorama",
        players=8,
        size="large",
        seed=54974,
        user_id=101,
        message_id=9001,
        git_sha="bbb2222",
        note="center tunnel blocked",
        stats={"water_pct": 0.0, "forest_pct": 45.0},
    )
    feedback.append_feedback(
        fb_path,
        vote="up",
        map_id="arena",
        map_name="Arena",
        style="diorama",
        players=4,
        size="medium",
        seed=42,
        user_id=202,
        message_id=9002,
        git_sha="bbb2222",
    )

    lines = [json.loads(line) for line in fb_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert rec["user_hash"] == feedback.hash_user_id(101)
    assert "101" not in json.dumps(rec)

    summary_all = feedback.summarize_feedback(fb_path)
    assert "👍 1 | 👎 1" in summary_all
    assert "amazon-tunnel (1)" in summary_all
    assert "center tunnel blocked" in summary_all

    summary_sha = feedback.summarize_feedback(fb_path, git_sha="aaa1111")
    assert "👍 1 | 👎 0" in summary_sha


def test_bot_py_compiles_cleanly() -> None:
    bot_path = BOT_DIR / "bot.py"
    py_compile.compile(str(bot_path), doraise=True)
