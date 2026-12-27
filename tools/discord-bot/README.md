# AoE2 Diorama Discord Bot

A lightweight self-hosted Discord bot that runs on your Mac alongside `aoe2previewz`, answers `/diorama` and `/diorama-help`, and collects structured `👍` / `👎` feedback to help improve map-generation accuracy.

No database, no extra intents (`Intents(guilds=True)` only), and no cloud hosting required.

## Setup

### Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Repository dependencies synced (`uv sync` at the repo root)
- Optional: local AoE2:DE Steam install (falls back to built-in sample maps otherwise)

### 1. Create a Discord Bot Token
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) and click **New Application**.
2. Open the **Bot** tab, click **Reset Token**, and copy the token.
   *(You do **not** need any privileged intents — leave Presence, Server Members, and Message Content off.)*

### 2. Run the Bot
From the repository root:

```bash
uv run tools/discord-bot/bot.py
```

- On first run, paste your bot token when prompted. It is saved locally with `0600` permissions to `tools/discord-bot/.token` (gitignored).
- If the bot isn't in a server yet, the terminal prints an OAuth2 invite URL with minimal permissions (`View Channels`, `Send Messages`, `Attach Files`, `Embed Links`).
- Press `Ctrl-C` to stop the bot.

## Commands for Discord Users

| Command | Description |
| :--- | :--- |
| `/diorama` | Render an AoE2:DE map preview and attach `👍` / `👎` feedback buttons. |
| `/diorama-help` | Show a quick guide of commands, visual styles, examples, and feedback tips (`public:true` shares it with the whole channel). |

### `/diorama` Options

| Option | Values | Default | Notes |
| :--- | :--- | :--- | :--- |
| `map` | Autocomplete from discovered maps | random map | Leave empty for a surprise map. |
| `style` | `diorama`, `diorama3d`, `parchment`, `tactical`, `infographic` | `diorama` | Matches CLI `--style` presets. |
| `motion` | `still`, `living`, `multiseed` | `still` | `still` = 4K PNG, `living` = animated loop (WebP), `multiseed` = cycles 6 seeds (WebP). |
| `players` | `2`–`8` | `4` | Player count / starting positions. |
| `size` | `tiny`, `small`, `medium`, `normal`, `large`, `giant` | `medium` | Map tile preset. |
| `seed` | `1`–`999999` | random | Same seed reproduces the exact same map. |

### Visual Styles
- **`diorama`** — Isometric 2.5D tabletop render (default)
- **`diorama3d`** — GPU-lit 3D board with shadows & water reflections
- **`parchment`** — Hand-inked atlas map
- **`tactical`** — High-contrast strategic overview
- **`infographic`** — 4K (3840×2160) poster with civ picks & strategy notes

## Feedback Collection (`feedback.jsonl`)

Under every `/diorama` render, users see two persistent buttons:
- **`👍 Matches in-game`** — Immediately logs a positive vote (ephemeral confirmation).
- **`👎 Looks off`** — Opens a small modal with an **optional** short text box (up to 300 chars) so testers can explain what looked wrong (e.g. *"missing center tunnel"*, *"too much water"*).

Buttons are stateless (`discord.ui.DynamicItem`) — metadata is encoded inside each button's `custom_id` (`<= 100` chars), so clicking older renders still works after restarting the bot.

### Storage & Schema
Votes are appended to **`tools/discord-bot/feedback.jsonl`** (gitignored so tester notes and hashes stay private):

```json
{"ts": "2026-12-24T08:12:04Z", "git_sha": "33303ac", "vote": "down", "map_id": "amazon-tunnel", "map_name": "Amazon Tunnel", "style": "diorama", "players": 8, "size": "large", "seed": 54974, "note": "center tunnel is sealed off by forest", "stats": {"water_pct": 0.0, "forest_pct": 45.0, "max_elevation": 6.9, "objects": 284}, "message_id": "1321...", "user_hash": "a9f3c1e2b4d0"}
```

- **Privacy:** Raw Discord user IDs and usernames are **never** stored — only a 12-char SHA-256 `user_hash` used to deduplicate repeat clicks on the same message.
- **Reproducibility:** Because generation is deterministic, `(map_id, style, players, size, seed)` reproduces the exact map without storing PNGs.
- **`git_sha`:** Lets you filter out old `👎` votes recorded before a fix landed.

### Summarizing Feedback
Print a quick summary from the terminal:

```bash
python tools/discord-bot/feedback.py
```

Or ask an agent in a future session:
> *"Check `tools/discord-bot/feedback.jsonl` and investigate the top 👎 maps since the last merge."*

## Limitations
- Because `bot.py` runs locally on your Mac, slash commands and feedback buttons only respond while `bot.py` is running (Discord shows *"This interaction failed"* while it is stopped).
- Renders are serialized one at a time (`asyncio.Semaphore(1)`) to keep laptop CPU/GPU responsive.
