# /// script
# requires-python = ">=3.11"
# dependencies = ["discord.py>=2.4"]
# ///
"""Diorama Bot: a Discord bot that runs on this Mac and answers /diorama.

Start:  uv run tools/discord-bot/bot.py
Stop:   Ctrl-C
"""

import asyncio
import getpass
import json
import os
import random
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import discord
from discord import app_commands

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from feedback import (  # noqa: E402
    append_feedback,
    current_git_sha,
    decode_feedback_id,
    encode_feedback_id,
)

TOKEN_FILE = HERE / ".token"
FEEDBACK_FILE = HERE / "feedback.jsonl"
REPO = HERE.parents[1]
RENDER_TIMEOUT = 120  # seconds
MAX_MSG_META = 500

STYLES = ["diorama", "diorama3d", "parchment", "tactical", "infographic"]
MOTIONS = ["still", "living", "multiseed"]
SIZES = ["tiny", "small", "medium", "normal", "large", "giant"]


# --- Basic terminal request logging ------------------------------------------


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, round(num_bytes / 1024))} KB"


def _interaction_origin(interaction: discord.Interaction) -> str:
    """Format `@user in #channel (Guild)` safely for both server channels and DMs."""
    user = getattr(interaction, "user", None)
    user_label = getattr(user, "name", None) or str(user or "unknown")
    guild = getattr(interaction, "guild", None)
    channel = getattr(interaction, "channel", None)
    if guild is not None:
        ch_name = getattr(channel, "name", None) or "channel"
        g_name = getattr(guild, "name", None) or "server"
        return f"@{user_label} in #{ch_name} ({g_name})"
    return f"@{user_label} in DM"


def log_event(message: str, *, err: bool = False) -> None:
    """Print a flushed `[HH:MM:SS]` event line to the bot terminal."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {message}", file=sys.stderr if err else sys.stdout, flush=True)


# --- Talking to the aoe2previewz CLI -----------------------------------------


async def run_cli(*args: str) -> str:
    """Run `aoe2previewz <args>` and return its stdout. Raises RuntimeError on failure."""
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}  # ours, not the repo's
    proc = await asyncio.create_subprocess_exec(
        "uv", "run", "--project", str(REPO), "aoe2previewz", *args,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), RENDER_TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"aoe2previewz took longer than {RENDER_TIMEOUT}s")
    if proc.returncode != 0:
        raise RuntimeError((err or out).decode(errors="replace").strip()[-1500:])
    return out.decode()


async def load_maps() -> dict[str, str]:
    """Return {map id: display name}."""
    return {m["id"]: m["name"] for m in json.loads(await run_cli("list", "--json"))}


def find_map(maps: dict[str, str], query: str) -> str | None:
    """Match what someone typed to a known map id. Never passes raw text to the CLI."""
    q = query.lower().strip()
    if q in maps:
        return q
    exact = [i for i, name in maps.items() if name.lower() == q]
    partial = [i for i, name in maps.items() if q and q in name.lower()]
    return (exact or partial or [None])[0]


async def render(
    map_id: str,
    style: str,
    players: int,
    size: str,
    seed: int,
    out: Path,
    motion: str = "still",
) -> dict:
    args = [
        "render", map_id, "--style", style, "--players", str(players),
        "--size", size, "--seed", str(seed), "--output", str(out), "--json",
    ]
    if motion != "still":
        args.extend(["--motion", motion])
    return json.loads(await run_cli(*args))


# --- Persistent 👍 / 👎 feedback UI -------------------------------------------


class FeedbackModal(discord.ui.Modal, title="What looked off?"):
    """Optional note modal triggered when a user clicks 👎 Looks off."""

    note = discord.ui.TextInput(
        label="Short note (optional)",
        placeholder="e.g. missing forest, wrong layout, weird water",
        required=False,
        max_length=300,
    )

    def __init__(self, meta: dict[str, str | int], message_id: int | str) -> None:
        super().__init__()
        self.meta = meta
        self.message_id = message_id

    async def on_submit(self, interaction: discord.Interaction) -> None:
        cached = bot.msg_meta.get(int(self.message_id), {}) if str(self.message_id).isdigit() else {}
        map_id = str(self.meta["map_id"])
        note_text = str(self.note.value or "")
        append_feedback(
            FEEDBACK_FILE,
            vote="down",
            map_id=map_id,
            map_name=str(cached.get("map_name") or bot.maps.get(map_id, map_id)),
            style=str(self.meta["style"]),
            players=int(self.meta["players"]),
            size=str(self.meta["size"]),
            seed=int(self.meta["seed"]),
            user_id=interaction.user.id,
            message_id=self.message_id,
            git_sha=bot.git_sha,
            note=note_text,
            stats=cached.get("stats"),
        )
        one_line_note = " ".join(note_text.split())
        note_suffix = f" — {one_line_note[:120]!r}" if one_line_note else ""
        log_event(
            f"feedback 👎 {_interaction_origin(interaction)} on {map_id} "
            f"({self.meta['style']}, {self.meta['players']}P, {self.meta['size']}, seed={self.meta['seed']})"
            f"{note_suffix}"
        )
        await interaction.response.send_message(
            "👎 Thanks! Logged this render so we can investigate it.", ephemeral=True
        )


class FeedbackButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"fb:(?P<vote>[ud]):(?P<rest>.+)",
):
    """Stateless persistent button that works even after bot restarts."""

    def __init__(
        self,
        vote: str,
        map_id: str,
        style: str,
        players: int,
        size: str,
        seed: int,
    ) -> None:
        is_up = vote in ("u", "up")
        self.meta: dict[str, str | int] = {
            "vote": "up" if is_up else "down",
            "map_id": map_id,
            "style": style,
            "players": int(players),
            "size": size,
            "seed": int(seed),
        }
        custom_id = encode_feedback_id(vote, map_id, style, players, size, seed)
        super().__init__(
            discord.ui.Button(
                label="Matches in-game" if is_up else "Looks off",
                emoji="👍" if is_up else "👎",
                style=discord.ButtonStyle.success if is_up else discord.ButtonStyle.secondary,
                custom_id=custom_id,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Button,
        match: re.Match[str],
    ) -> "FeedbackButton":
        parsed = decode_feedback_id(match.group(0))
        if parsed is None:
            raise ValueError(f"Malformed feedback button custom_id: {match.group(0)!r}")
        return cls(
            vote=str(parsed["vote"]),
            map_id=str(parsed["map_id"]),
            style=str(parsed["style"]),
            players=int(parsed["players"]),
            size=str(parsed["size"]),
            seed=int(parsed["seed"]),
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        msg_id = interaction.message.id if interaction.message is not None else 0
        if self.meta["vote"] == "up":
            cached = bot.msg_meta.get(msg_id, {})
            map_id = str(self.meta["map_id"])
            append_feedback(
                FEEDBACK_FILE,
                vote="up",
                map_id=map_id,
                map_name=str(cached.get("map_name") or bot.maps.get(map_id, map_id)),
                style=str(self.meta["style"]),
                players=int(self.meta["players"]),
                size=str(self.meta["size"]),
                seed=int(self.meta["seed"]),
                user_id=interaction.user.id,
                message_id=msg_id,
                git_sha=bot.git_sha,
                stats=cached.get("stats"),
            )
            log_event(
                f"feedback 👍 {_interaction_origin(interaction)} on {map_id} "
                f"({self.meta['style']}, {self.meta['players']}P, {self.meta['size']}, seed={self.meta['seed']})"
            )
            await interaction.response.send_message(
                "👍 Thanks! Logged that this render matches in-game.", ephemeral=True
            )
        else:
            await interaction.response.send_modal(FeedbackModal(self.meta, message_id=msg_id))


def build_feedback_view(map_id: str, style: str, players: int, size: str, seed: int) -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    view.add_item(FeedbackButton("up", map_id, style, players, size, seed))
    view.add_item(FeedbackButton("down", map_id, style, players, size, seed))
    return view


# --- The bot -----------------------------------------------------------------


class DioramaBot(discord.Client):
    def __init__(self) -> None:
        super().__init__(intents=discord.Intents(guilds=True))
        self.tree = app_commands.CommandTree(self)
        self.maps: dict[str, str] = {}
        self.git_sha: str = current_git_sha(REPO)
        self.msg_meta: dict[int, dict[str, Any]] = {}
        self.one_at_a_time = asyncio.Semaphore(1)  # be kind to the laptop

    def remember_message(self, message_id: int, map_name: str, stats: dict[str, Any] | None) -> None:
        self.msg_meta[message_id] = {"map_name": map_name, "stats": stats}
        while len(self.msg_meta) > MAX_MSG_META:
            self.msg_meta.pop(next(iter(self.msg_meta)))

    async def setup_hook(self) -> None:
        self.add_dynamic_items(FeedbackButton)
        self.maps = await load_maps()
        print(f"Found {len(self.maps)} maps (git {self.git_sha}).")

    async def add_commands_to(self, guild: discord.Guild) -> None:
        # Per-server commands show up right away; global ones can lag.
        self.tree.copy_global_to(guild=guild)
        await self.tree.sync(guild=guild)
        print(f"✅ Ready in '{guild.name}'. Type /diorama or /diorama-help there!")

    async def on_ready(self) -> None:
        print(f"Logged in as {self.user}. Press Ctrl-C to stop.")
        for guild in self.guilds:
            await self.add_commands_to(guild)
        if not self.guilds:
            perms = discord.Permissions(
                view_channel=True, send_messages=True, attach_files=True, embed_links=True
            )
            url = discord.utils.oauth_url(
                self.application_id, permissions=perms, scopes=("bot", "applications.commands")
            )
            print(f"\n👉 Leave this running and open this link to add the bot to your server:\n\n{url}\n")

    async def on_guild_join(self, guild: discord.Guild) -> None:
        await self.add_commands_to(guild)


bot = DioramaBot()


@bot.tree.command(name="diorama", description="Render an Age of Empires II map as a tiny tabletop world")
@app_commands.describe(
    map="Which map? Leave empty for a surprise",
    style="How it should look",
    motion="still (4K PNG), living (animated loop), or multiseed (cycles 6 seeds)",
    players="Number of players (2-8)",
    size="Map size (default: medium)",
    seed="Same seed = same map. Leave empty for a fresh one",
)
@app_commands.choices(
    style=[app_commands.Choice(name=s, value=s) for s in STYLES],
    motion=[app_commands.Choice(name=m, value=m) for m in MOTIONS],
    size=[app_commands.Choice(name=s, value=s) for s in SIZES],
)
async def diorama(
    interaction: discord.Interaction,
    map: str | None = None,
    style: str = "diorama",
    motion: str = "still",
    players: app_commands.Range[int, 2, 8] = 4,
    size: str = "medium",
    seed: app_commands.Range[int, 1, 999999] | None = None,
) -> None:
    map_id = find_map(bot.maps, map) if map else random.choice(list(bot.maps))
    if map_id is None:
        log_event(f"/diorama {_interaction_origin(interaction)}: unknown map={map!r}")
        await interaction.response.send_message(
            "I don't know that map. Start typing and pick one from the list.", ephemeral=True
        )
        return

    await interaction.response.defer(thinking=True)  # Discord wants an answer within 3s
    seed = seed or random.randint(1, 999999)
    ext = "png" if motion == "still" else "webp"
    random_tag = " (random)" if not map else ""
    log_event(
        f"/diorama {_interaction_origin(interaction)}: map={map_id}{random_tag} "
        f"style={style} motion={motion} players={players} size={size} seed={seed}"
    )
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / f"{map_id}_{style}_{motion}_{seed}.{ext}"
            async with bot.one_at_a_time:
                result = await render(map_id, style, players, size, seed, out, motion=motion)
            size_str = _format_size(out.stat().st_size)
            view = build_feedback_view(map_id, style, players, size, seed)
            if motion == "multiseed":
                seeds_txt = ", ".join(str(s) for s in result.get("seeds", [seed]))
                caption = (
                    f"**{result['name']}** · {style} · multiseed · {players} players · {size} · "
                    f"seeds `{seeds_txt}`"
                )
            elif motion == "living":
                caption = f"**{result['name']}** · {style} · living · {players} players · {size} · seed `{seed}`"
            else:
                caption = f"**{result['name']}** · {style} · {players} players · {size} · seed `{seed}`"
            msg = await interaction.followup.send(
                caption,
                file=discord.File(out),
                view=view,
                wait=True,
            )
            bot.remember_message(msg.id, result["name"], result.get("stats"))
            elapsed = time.perf_counter() - t0
            log_event(f"✓ /diorama {map_id} ({style}/{motion}, {size_str}) in {elapsed:.2f}s")
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log_event(f"✗ /diorama {map_id} ({style}/{motion}, seed={seed}) failed in {elapsed:.2f}s: {exc}", err=True)
        await interaction.followup.send("The diorama fell off the table. Details are in the bot's terminal.")


@bot.tree.command(name="diorama-help", description="Show commands, visual styles, examples, and feedback tips")
@app_commands.describe(public="Post the guide for the whole channel instead of just for you")
async def diorama_help(interaction: discord.Interaction, public: bool = False) -> None:
    log_event(f"/diorama-help {_interaction_origin(interaction)} public={public}")
    embed = discord.Embed(
        title="AoE2 Diorama Bot — Quick Guide",
        description="Render Age of Empires II: DE maps as stylized tabletop dioramas, posters, and tactical charts.",
        color=discord.Color.gold(),
    )
    embed.add_field(
        name="Commands",
        value=(
            "• **`/diorama`** — Render a map preview\n"
            "  Options: `map` (autocomplete, blank = random), `style`, `motion`, `players` (2–8), `size`, `seed` (1–999999)\n"
            "• **`/diorama-help`** — Show this guide (`public:true` to share in channel)"
        ),
        inline=False,
    )
    embed.add_field(
        name="Motion Modes",
        value=(
            "• **`still`** — Single crisp 4K PNG (default)\n"
            "• **`living`** — Seamless animated WebP loop with shimmering water & swaying trees\n"
            "• **`multiseed`** — Animated WebP cycling through 6 seeds so you can see layout variety"
        ),
        inline=False,
    )
    embed.add_field(
        name="Visual Styles",
        value=(
            "• **`diorama`** — Classic isometric tabletop render (default)\n"
            "• **`diorama3d`** — GPU-lit 3D board with shadows & water reflections\n"
            "• **`parchment`** — Hand-inked atlas map\n"
            "• **`tactical`** — High-contrast strategic overview\n"
            "• **`infographic`** — 4K (3840×2160) poster with civ picks & strategy notes"
        ),
        inline=False,
    )
    embed.add_field(
        name="Quick Examples",
        value=(
            "`/diorama` — Surprise random map\n"
            "`/diorama map:Arabia`\n"
            "`/diorama map:Arena players:8 size:large`\n"
            "`/diorama map:Italy style:infographic`\n"
            "`/diorama map:Arabia motion:multiseed`\n"
            "`/diorama map:Islands motion:living`"
        ),
        inline=False,
    )
    embed.add_field(
        name="Feedback Buttons",
        value=(
            "Under every render, click **👍 Matches in-game** or **👎 Looks off**.\n"
            "Clicking 👎 opens an optional short text box (e.g. *\"missing tunnel\"* or *\"too much water\"*).\n"
            "We log the exact `(map, style, players, size, seed)` privately so we can reproduce and fix issues!"
        ),
        inline=False,
    )
    embed.set_footer(text=f"Running commit {bot.git_sha} • Same seed = exact same map")
    await interaction.response.send_message(embed=embed, ephemeral=not public)


@diorama.autocomplete("map")
async def suggest_maps(_: discord.Interaction, typed: str) -> list[app_commands.Choice[str]]:
    t = typed.lower().strip()
    hits = [(i, n) for i, n in bot.maps.items() if t in n.lower() or t in i]
    hits.sort(key=lambda m: (not m[1].lower().startswith(t), m[1]))
    return [app_commands.Choice(name=n[:100], value=i) for i, n in hits[:25]]


# --- Startup -----------------------------------------------------------------


def get_token() -> str:
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text().strip()
    print("First run! Paste your bot token and press Enter.")
    print("(Nothing will appear as you paste. That's normal.)")
    token = getpass.getpass("Token: ").strip()
    TOKEN_FILE.touch(mode=0o600)
    TOKEN_FILE.write_text(token)
    return token


def main() -> None:
    try:
        bot.run(get_token(), log_level=30)  # 30 = warnings and errors only
    except discord.LoginFailure:
        TOKEN_FILE.unlink(missing_ok=True)
        sys.exit("\n❌ Discord didn't accept that token. Click Reset Token, copy the new one, and run me again.")


if __name__ == "__main__":
    main()
