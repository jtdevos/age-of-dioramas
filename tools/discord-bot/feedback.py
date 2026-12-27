"""Pure-stdlib helpers for stateless Discord feedback buttons and JSONL logging."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_CUSTOM_ID_LEN = 100
_VALID_VOTES = {"u": "up", "d": "down", "up": "up", "down": "down"}


def encode_feedback_id(
    vote: str,
    map_id: str,
    style: str,
    players: int,
    size: str,
    seed: int,
) -> str:
    """Encode feedback metadata into a Discord button `custom_id` (<= 100 chars)."""
    v_code = "u" if vote in ("u", "up") else "d"
    clean_map = str(map_id).replace(":", "-").strip() or "unknown"
    clean_style = str(style).replace(":", "-").strip() or "diorama"
    clean_size = str(size).replace(":", "-").strip() or "medium"
    suffix = f":{clean_style}:{int(players)}:{clean_size}:{int(seed)}"
    prefix = f"fb:{v_code}:"
    budget = MAX_CUSTOM_ID_LEN - len(prefix) - len(suffix)
    if budget < 1:
        raise ValueError("Feedback custom_id suffix exceeds Discord's 100-char limit.")
    clipped_map = clean_map[:budget]
    return f"{prefix}{clipped_map}{suffix}"


def decode_feedback_id(custom_id: str) -> dict[str, str | int] | None:
    """Decode a feedback button `custom_id`, returning `None` if malformed."""
    if not isinstance(custom_id, str) or len(custom_id) > MAX_CUSTOM_ID_LEN:
        return None
    parts = custom_id.split(":")
    if len(parts) != 7 or parts[0] != "fb":
        return None
    vote = _VALID_VOTES.get(parts[1])
    if vote is None or not parts[2] or not parts[3] or not parts[5]:
        return None
    try:
        players = int(parts[4])
        seed = int(parts[6])
    except ValueError:
        return None
    if not (2 <= players <= 8) or seed < 0:
        return None
    return {
        "vote": vote,
        "map_id": parts[2],
        "style": parts[3],
        "players": players,
        "size": parts[5],
        "seed": seed,
    }


def hash_user_id(user_id: int | str) -> str:
    """Return a short deterministic SHA-256 hex digest of a Discord user ID."""
    return hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:12]


def current_git_sha(repo: Path) -> str:
    """Return the short HEAD commit SHA for `repo`, or `'unknown'`."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8", errors="replace").strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def append_feedback(
    path: Path,
    *,
    vote: str,
    map_id: str,
    map_name: str,
    style: str,
    players: int,
    size: str,
    seed: int,
    user_id: int | str,
    message_id: int | str,
    git_sha: str,
    note: str = "",
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a single UTF-8 JSON line feedback entry to `path` and return it."""
    norm_vote = _VALID_VOTES.get(vote)
    if norm_vote is None:
        raise ValueError(f"Unsupported vote value: {vote!r}")
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "git_sha": git_sha or "unknown",
        "vote": norm_vote,
        "map_id": map_id,
        "map_name": map_name or map_id,
        "style": style,
        "players": int(players),
        "size": size,
        "seed": int(seed),
        "note": note.strip()[:300],
        "stats": stats,
        "message_id": str(message_id),
        "user_hash": hash_user_id(user_id),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def summarize_feedback(path: Path, *, git_sha: str | None = None) -> str:
    """Summarize feedback.jsonl (latest vote per `(message_id, user_hash)`)."""
    if not path.is_file():
        return "No feedback logged yet."

    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if git_sha and rec.get("git_sha") != git_sha:
            continue
        key = (str(rec.get("message_id", "")), str(rec.get("user_hash", "")))
        latest[key] = rec

    if not latest:
        return f"No feedback logged for `git_sha={git_sha}`." if git_sha else "No feedback logged yet."

    up_count = sum(1 for r in latest.values() if r.get("vote") == "up")
    downs = [r for r in latest.values() if r.get("vote") == "down"]
    down_by_map = Counter(str(r.get("map_id", "unknown")) for r in downs)

    lines = [
        f"Feedback summary ({len(latest)} unique votes): 👍 {up_count} | 👎 {len(downs)}",
    ]
    if down_by_map:
        top = ", ".join(f"{mid} ({cnt})" for mid, cnt in down_by_map.most_common(10))
        lines.append(f"Top 👎 maps: {top}")
    noted = [r for r in downs if r.get("note")]
    if noted:
        lines.append("Recent 👎 notes:")
        for rec in noted[-10:]:
            lines.append(
                f"- `{rec.get('map_id')}` ({rec.get('style')}, {rec.get('players')}P, "
                f"{rec.get('size')}, seed `{rec.get('seed')}`, `{rec.get('git_sha')}`): {rec.get('note')}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    default_file = Path(__file__).resolve().parent / "feedback.jsonl"
    print(summarize_feedback(default_file))
