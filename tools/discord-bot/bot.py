# /// script
# requires-python = ">=3.11"
# dependencies = ["discord.py>=2.4"]
# ///
"""Diorama Bot: a Discord bot that runs on this Mac and answers /diorama.

Start:  uv run bot.py
Stop:   Ctrl-C
"""

import asyncio
import getpass
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import discord
from discord import app_commands

HERE = Path(__file__).resolve().parent
TOKEN_FILE = HERE / ".token"
REPO = HERE.parents[1]
RENDER_TIMEOUT = 120  # seconds

STYLES = ["diorama", "diorama3d", "parchment", "tactical", "infographic"]
SIZES = ["tiny", "small", "medium", "normal", "large", "giant"]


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


async def render(map_id: str, style: str, players: int, size: str, seed: int, out: Path) -> dict:
    return json.loads(
        await run_cli(
            "render", map_id, "--style", style, "--players", str(players),
            "--size", size, "--seed", str(seed), "--output", str(out), "--json",
        )
    )


# --- The bot -----------------------------------------------------------------


class DioramaBot(discord.Client):
    def __init__(self) -> None:
        super().__init__(intents=discord.Intents(guilds=True))
        self.tree = app_commands.CommandTree(self)
        self.maps: dict[str, str] = {}
        self.one_at_a_time = asyncio.Semaphore(1)  # be kind to the laptop

    async def setup_hook(self) -> None:
        self.maps = await load_maps()
        print(f"Found {len(self.maps)} maps.")

    async def add_commands_to(self, guild: discord.Guild) -> None:
        # Per-server commands show up right away; global ones can lag.
        self.tree.copy_global_to(guild=guild)
        await self.tree.sync(guild=guild)
        print(f"✅ Ready in '{guild.name}'. Type /diorama there!")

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
    players="Number of players (2-8)",
    size="Map size (default: medium)",
    seed="Same seed = same map. Leave empty for a fresh one",
)
@app_commands.choices(
    style=[app_commands.Choice(name=s, value=s) for s in STYLES],
    size=[app_commands.Choice(name=s, value=s) for s in SIZES],
)
async def diorama(
    interaction: discord.Interaction,
    map: str | None = None,
    style: str = "diorama",
    players: app_commands.Range[int, 2, 8] = 4,
    size: str = "medium",
    seed: app_commands.Range[int, 1, 999999] | None = None,
) -> None:
    map_id = find_map(bot.maps, map) if map else random.choice(list(bot.maps))
    if map_id is None:
        await interaction.response.send_message(
            "I don't know that map. Start typing and pick one from the list.", ephemeral=True
        )
        return

    await interaction.response.defer(thinking=True)  # Discord wants an answer within 3s
    seed = seed or random.randint(1, 999999)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / f"{map_id}_{style}_{seed}.png"
            async with bot.one_at_a_time:
                result = await render(map_id, style, players, size, seed, out)
            await interaction.followup.send(
                f"**{result['name']}** · {style} · {players} players · {size} · seed `{seed}`",
                file=discord.File(out),
            )
    except Exception as exc:
        print(f"❌ {map_id}/{style}/seed {seed}: {exc}", file=sys.stderr)
        await interaction.followup.send("The diorama fell off the table. Details are in the bot's terminal.")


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
