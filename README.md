# AoE2Previewz

A whimsical utility that generates high-resolution stylized **2D/3D diorama**, **infographic poster**, **parchment atlas**, **tactical**, and **animated** previews — plus **`.glb` / `.usdz` 3D meshes** and **curated tactical map intel** — of *Age of Empires II: Definitive Edition* random maps (`.rms` / `.rms2`).

Instead of squinting at tiny low-resolution lobby thumbnails, **AoE2Previewz** parses Random Map Scripts directly and renders crisp, readable map previews in under a second — via both a **fancy Python CLI** and a **native macOS SwiftUI app** featuring an interactive 3D SceneKit viewport and a collapsible **Map Intelligence Inspector drawer**.

![Arena Diorama Preview](docs/arena_diorama.png)

## Visual Styles

Toggle between five built-in preview rendering styles for any map:

| Diorama (Water & Earth Cutaway) | Parchment Atlas | Tactical Overview |
| :---: | :---: | :---: |
| ![Islands Diorama](docs/islands_diorama.png) | ![Arabia Parchment](docs/arabia_parchment.png) | ![Arabia Tactical](docs/arabia_tactical.png) |

### Infographic Mode (`--style infographic`)

Pair a crisp 2.5D diorama preview with a dark cartographic map-intelligence poster (`1920×1080`): terrain composition bar, resource & elevation counters, curated map archetype/tags, suggested civilizations, and mode-aware strategy notes (tailored across 1v1 vs. Team games, with automatic `MapGrid` analysis fallback for custom maps).

| Arabia (4P Medium Team) | Islands (1v1 Tiny) |
| :---: | :---: |
| ![Arabia Infographic](docs/arabia_infographic.png) | ![Islands Infographic](docs/islands_infographic.png) |

## 3D Dioramas, Animations & Rich Props

Explore maps in interactive 3D (`.usdz` / `.glb`), export seamless looping animations, and preview miniature buildings, wildlife, and cobblestone roads:

| Interactive 3D Viewport (`.usdz` / `.glb`) | Looping Animated Diorama (`GIF` / `APNG` / `MP4`) | Miniature Props, Wildlife & Roads |
| :---: | :---: | :---: |
| ![Islands 3D Diorama](docs/islands_3d.png) | ![Islands Animated Diorama](docs/islands_animated.gif) | ![Black Forest Diorama](docs/black_forest_diorama.png) |

### GPU-Lit 3D Diorama (`--style diorama3d`)

A real-time-lit render of the smoothed 3D heightfield board: soft directional sun shadows, screen-space ambient occlusion, glossy gold, translucent water with Fresnel sky reflections, smooth rolling hills, sloped sandy shorelines, and a tilt-shift depth of field that makes the board read like a tabletop miniature. Orbit it with `--camera-yaw` / `--camera-pitch`.

| Islands (`--style diorama3d`) | Arabia Smooth Dunes (`--style diorama3d`) |
| :---: | :---: |
| ![Islands GPU-lit 3D Diorama](docs/islands_diorama3d.png) | ![Arabia GPU-lit 3D Diorama](docs/arabia_diorama3d.png) |

## Native macOS App & Map Intelligence Inspector

Browse local Steam, mod, and clean-room sample maps inside the native SwiftUI app — switch between all 5 visual styles (`Diorama`, `Parchment`, `Tactical`, `Infographic`, and interactive `3D`), toggle authentic local AoE2:DE sprites (`Sprites`), and inspect live terrain/resource stats, suggested civs, and strategy notes in the collapsible right-hand **Inspector drawer**.

![Native macOS App with Map Intelligence Inspector](docs/macos_inspector_preview.png)

## Features

- **Automatic Steam Discovery (macOS):** Automatically detects local *Age of Empires II: Definitive Edition* installations (native Steam, secondary Steam libraries via `libraryfolders.vdf`, CrossOver, Whisky, or custom `--steam-dir` / `AOE2DE_DIR`) and catalogs official, real-world, special, and battle-royale maps.
- **Built-In Clean-Room Sample Maps:** Ships with 5 sample `.rms` scripts (`Arabia`, `Arena`, `Black Forest`, `Gold Rush`, `Islands`) in `fixtures/sample_maps/` isolated from local Steam includes so you can try the tool immediately with reproducible results.
- **Deterministic Preview RMS Engine:** Preprocesses `#define`, `#const`, `#include_drs`, nested `if`/`elseif`/`else` (including single-line conditionals), `start_random` / inline `percent_chance`, `rnd()`, and default 2-team defines; resolves AoE2:DE terrain IDs and generic wildlife/object families; and supports `direct_placement` (`assign_to`), `set_zone_by_team` / `other_zone_avoidance_distance`, non-destructive `terrain_mask 1`, elevation hills, cliffs, connections, walls, and resources.
- **Four Stylized 2D Renderers:**
  - `diorama` — Sunlit isometric tabletop diorama with sculpted earth & translucent water cutaway plinths, anti-aliased terrain blending, coastal-to-deep water caustics, NW-to-SE soft cast shadows, layered tree canopies, cliffs, walls, resources, wildlife (sheep, boar, deer, wolves), stylized cobblestone/gravel roads, and miniature buildings (Town Centers, Castles, Watch Towers, Houses, Mills).
  - `parchment` — Vintage hand-inked cartographer's atlas with aged paper grain, sepia coastlines, topographic elevation contours, and a compass rose.
  - `tactical` — High-contrast dark strategic overview with elevation contour rings, luminous resource nodes, and player spawn rings.
  - `infographic` — 1920×1080 map intelligence poster pairing a diorama preview with terrain breakdown bars, resource metrics, curated civ picks, and mode-aware strategy tips.
- **GPU-Lit 3D Diorama Style (`diorama3d`):** Renders the smoothed 3D board offscreen with ModernGL (OpenGL 3.3): 4096² PCF shadow map, SSAO, 4× MSAA, water Fresnel/specular, and a depth-driven tilt-shift blur, with a configurable orbit camera. Falls back to the 2.5D `diorama` (with a warning in `--json` output) when no GPU context is available.
- **Interactive 3D Viewport & Mesh Export (`.glb` / `.usdz`):** Pure-NumPy smoothed Gaussian heightfield, gently tapered rolling hills, sloped sandy-teal seabed shorelines, translucent water, layered cutaway plinth, and low-poly 3D props exported to binary glTF 2.0 (`.glb`) or 64-byte-aligned `.usdz` — rendered live inside the macOS app with `Isometric`, `Top-Down`, and `Hero Low` camera presets plus snapshot capture.
- **Curated Map Knowledge Base & Intelligence CLI (`info`):** Offline knowledge base covering 24 iconic official AoE2:DE maps (archetypes, tags, resource profiles, 1v1 vs. Team civ picks, and map-size-aware strategy notes), with automatic stats-driven fallback synthesis from `MapGrid` for custom or unknown `.rms` scripts.
- **Seamless Looping Animated Dioramas (`GIF` / `APNG` / `MP4`):** Shimmering water waves, gently swaying forest canopies, drifting cloud shadows, and pulsing resource glints (with optional `ffmpeg` encoding for `.mp4`).
- **Optional Local Asset Reader (`.sld` / `.dds`) & Sprite-Overlay Mode:** Decodes local AoE2:DE sprites (BC1/BC4 `SLDX` v4 with player-color remapping and shadows) and terrain textures directly from your Steam install with local disk caching, never bundling copyrighted game assets. Pass `--use-game-assets` (or toggle **Sprites** in the macOS app) to composite authentic local Town Centers, Castles, trees, mines, and wildlife onto the diorama slab, with automatic procedural fallback when absent.
- **Native macOS SwiftUI App + Rich/Typer CLI:** Browse maps with search & category filters, switch 2D styles (including `Infographic`), toggle sprite overlays or the **Map Intelligence Inspector drawer**, or orbit the interactive 3D viewport live, tweak player count / map size / seed, and export PNGs, 3D meshes, or snapshots.

## Requirements

- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (recommended)
- **macOS 14+ & Swift 6** (optional, for the native SwiftUI macOS app)
- **`ffmpeg`** (optional, for `--format mp4` animated diorama export)
- **An OpenGL 3.3-capable GPU** (optional, for `--style diorama3d`). Any Apple Silicon or Intel Mac works out of the box. On headless Linux, ModernGL needs EGL (e.g. `libegl1` + Mesa). Without a usable context, `diorama3d` renders the 2.5D diorama instead. Set `AOE2PREVIEWZ_NO_GPU=1` to force that fallback.
- **Age of Empires II: Definitive Edition** on Steam (optional; built-in sample maps work out of the box)

## Quick Start

### Installation (v1.0.0)

Install a prebuilt wheel from [GitHub Releases](https://github.com/jtdevos/age-of-dioramas/releases) with `pip install` / `uv tool install`, or clone and run from source:

```bash
# 1. Clone the repository
git clone https://github.com/jtdevos/age-of-dioramas.git
cd age-of-dioramas

# 2. Install Python dependencies (including pytest) into a local virtualenv
uv sync

# 3. Check Steam install detection & list discovered maps
uv run aoe2previewz detect
uv run aoe2previewz list

# 4. Render a high-resolution preview PNG (and open in macOS Preview)
uv run aoe2previewz render arabia --style diorama --open
```

### Launch the Native macOS SwiftUI App

```bash
cd macos/AoE2PreviewzApp
swift run
```

## CLI Reference

```bash
# Detect local AoE2:DE Steam installations
uv run aoe2previewz detect [--steam-dir PATH] [--json]

# List discovered maps (filter by category or search substring)
uv run aoe2previewz list [--category official|real_world|special|sample] [--search TEXT] [--json]

# Render a single 2D map preview (by ID, name, or direct .rms/.rms2 path)
uv run aoe2previewz render <map> \
  --style diorama|diorama3d|parchment|tactical|infographic \
  --players 4 \
  --size tiny|small|medium|normal|large|giant \
  --seed 42 \
  [--width 1600] [--height 1040] \
  --output out/preview.png \
  [--random-seed] [--no-title] [--no-resources] [--no-badges] [--use-game-assets] [--open] [--json]

# GPU-lit 3D diorama with an orbit camera (yaw 45 = isometric; pitch = elevation in degrees)
uv run aoe2previewz render islands --style diorama3d --camera-yaw 45 --camera-pitch 32 --open

# High-resolution 1920×1080 infographic poster (auto-defaults to 1920×1080)
uv run aoe2previewz render arabia --style infographic --players 4 --size medium --open

# Batch-render all discovered maps with a live progress bar
uv run aoe2previewz batch --style diorama --output-dir out/batch [--limit 20]

# Inspect curated/computed map intelligence (archetype, resources, civs, tips)
uv run aoe2previewz info <map> --players 4 --size medium --seed 42 [--json]

# Export a 3D heightfield diorama mesh (.glb or .usdz)
uv run aoe2previewz export3d <map> \
  --format glb|usdz \
  --players 4 \
  --size medium \
  --seed 42 \
  --resolution 84 \
  --output out/diorama.usdz \
  [--random-seed] [--no-resources] [--open] [--json]

# Export a seamless looping animated diorama (GIF, APNG, or MP4)
uv run aoe2previewz animate <map> \
  --format gif|apng|mp4 \
  --frames 24 --fps 12 \
  --players 4 \
  --size medium \
  --seed 42 \
  --width 960 --height 624 \
  --output out/diorama.gif \
  [--random-seed] [--no-title] [--no-resources] [--no-badges] [--use-game-assets] [--open] [--json]
```

## Discord Bot

A self-hosted Discord bot lives in [tools/discord-bot/](tools/discord-bot/README.md) and runs alongside your local `aoe2previewz` install with no database or extra intents:

```bash
uv run tools/discord-bot/bot.py
```

- **`/diorama`** — Render any discovered map with autocomplete, `style`, `players` (2–8), `size`, and `seed`.
- **`/diorama-help`** — Shows Discord users a quick embed guide of commands, visual styles, examples, and feedback tips (`public:true` to post in channel).
- **Persistent feedback buttons** — Every render includes **`👍 Matches in-game`** and **`👎 Looks off`** (opens an optional note modal). Votes append privately to the gitignored `tools/discord-bot/feedback.jsonl` with exact `(map_id, style, players, size, seed, git_sha, stats, note)` for easy reproduction and triage (`python tools/discord-bot/feedback.py`).

See [tools/discord-bot/README.md](tools/discord-bot/README.md) for setup instructions, permissions, and the full JSONL schema.

## Project Structure

```text
aoe2previewz/
├── src/aoe2previewz/
│   ├── models.py          # Core MapGrid, TerrainKind, ObjectKind, RenderConfig models
│   ├── steam.py           # Steam / CrossOver / Whisky auto-discovery & map catalog
│   ├── cli.py             # Rich + Typer CLI (detect, list, render, info, batch, export3d, animate)
│   ├── rms/
│   │   ├── constants.py   # AoE2:DE terrain/object IDs and virtual includes
│   │   ├── parser.py      # RMS preprocessor & AST parser
│   │   └── generator.py   # Deterministic preview map generator
│   ├── render/
│   │   ├── palettes.py    # Palettes, player colors, font & NumPy bilinear helpers
│   │   ├── diorama.py     # Isometric 3D tabletop diorama renderer (buildings, wildlife, roads)
│   │   ├── diorama3d.py   # GPU-lit (ModernGL) 3D diorama: shadows, SSAO, water, tilt-shift
│   │   ├── parchment.py   # Hand-inked parchment atlas renderer
│   │   ├── tactical.py    # High-contrast strategic overview renderer
│   │   ├── infographic.py # 1920×1080 cartographic map-intelligence poster renderer
│   │   └── animate.py     # Seamless looping GIF / APNG / MP4 diorama animator
│   ├── export3d/
│   │   ├── mesh.py        # Pure-NumPy 3D heightfield, cutaway plinth & low-poly prop mesh builder
│   │   ├── gltf.py        # Binary glTF 2.0 (.glb) serializer
│   │   └── usdz.py        # 64-byte-aligned USDA / USDZ (.usdz) packager
│   ├── knowledge/
│   │   ├── maps_kb.json   # Curated metadata for 24 iconic AoE2:DE maps (archetypes, civs, tips)
│   │   └── loader.py      # Knowledge base loader + MapGrid fallback intelligence synthesizer
│   └── assets/
│       ├── locator.py     # Local AoE2:DE graphics & terrain texture discovery
│       ├── sld_reader.py  # Vectorized SLDX v4 (BC1/BC4) sprite & DDS texture decoder
│       └── cache.py       # In-memory & disk PNG/hotspot sprite cache
├── docs/                  # Clean-room README showcase images & animated GIF
├── fixtures/sample_maps/  # Built-in clean-room sample .rms scripts
├── tools/discord-bot/     # Self-hosted Discord bot (/diorama, /diorama-help & feedback.jsonl)
├── macos/AoE2PreviewzApp/ # Native SwiftUI macOS app (5 styles, Inspector drawer & 3D viewport)
└── tests/                 # Pytest unit tests
```

## Development & Testing

```bash
# Run Python unit tests
uv run pytest -v

# Build the native macOS SwiftUI app
cd macos/AoE2PreviewzApp && swift build
```

## Disclaimer

*AoE2Previewz* is an independent, unofficial fan-made utility created for preview and visualization purposes. It does not bundle any copyrighted game assets or official game scripts. *Age of Empires II: Definitive Edition* is a trademark of Microsoft Corporation.

## License

Released under the [MIT License](LICENSE).
