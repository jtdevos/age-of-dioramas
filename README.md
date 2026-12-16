# AoE2Previewz

A whimsical utility that generates high-resolution stylized **3D diorama**, **parchment atlas**, and **tactical** previews of *Age of Empires II: Definitive Edition* random maps (`.rms` / `.rms2`).

Instead of squinting at tiny low-resolution lobby thumbnails, **AoE2Previewz** parses Random Map Scripts directly and renders crisp, readable map previews in under half a second — via both a **fancy Python CLI** and a **native macOS SwiftUI app**.

![Arena Diorama Preview](docs/arena_diorama.png)

## Visual Styles

Toggle between three built-in rendering styles for any map:

| Diorama (Water & Earth Cutaway) | Parchment Atlas | Tactical Overview |
| :---: | :---: | :---: |
| ![Islands Diorama](docs/islands_diorama.png) | ![Arabia Parchment](docs/arabia_parchment.png) | ![Arabia Tactical](docs/arabia_tactical.png) |

## Features

- **Automatic Steam Discovery (macOS):** Automatically detects local *Age of Empires II: Definitive Edition* installations (native Steam, secondary Steam libraries via `libraryfolders.vdf`, CrossOver, Whisky, or custom `--steam-dir` / `AOE2DE_DIR`) and catalogs official, real-world, special, and battle-royale maps.
- **Built-In Clean-Room Sample Maps:** Ships with 5 sample `.rms` scripts (`Arabia`, `Arena`, `Black Forest`, `Gold Rush`, `Islands`) in `fixtures/sample_maps/` so you can try the tool immediately without needing the game installed.
- **Deterministic Preview RMS Engine:** Preprocesses `#define`, `#const`, `#include_drs`, `if`/`elseif`/`else`, `start_random`/`percent_chance`, and `rnd()`, and generates terrain, elevation hills, cliffs, connections, walls, resources, and player starts from a seed.
- **Three Stylized Renderers:**
  - `diorama` — Sunlit isometric tabletop diorama with sculpted earth & translucent water cutaway plinths, NW hillshading, layered tree canopies, cliffs, walls, resources, and miniature player Town Centers.
  - `parchment` — Vintage hand-inked cartographer's atlas with aged paper grain, sepia coastlines, topographic elevation contours, and a compass rose.
  - `tactical` — High-contrast dark strategic overview with elevation contour rings, luminous resource nodes, and player spawn rings.
- **Native macOS SwiftUI App + Rich/Typer CLI:** Browse maps with search & category filters, switch styles live, tweak player count / map size / seed, and export PNGs.

## Requirements

- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (recommended)
- **macOS 14+ & Swift 6** (optional, for the native SwiftUI macOS app)
- **Age of Empires II: Definitive Edition** on Steam (optional; built-in sample maps work out of the box)

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/jtdevos/age-of-dioramas.git
cd age-of-dioramas

# 2. Install Python dependencies into a local virtualenv
uv sync --python 3.12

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

# Render a single map preview (by ID, name, or direct .rms/.rms2 path)
uv run aoe2previewz render <map> \
  --style diorama|parchment|tactical \
  --players 4 \
  --size tiny|small|medium|normal|large|giant \
  --seed 42 \
  --width 1600 --height 1040 \
  --output out/preview.png \
  [--random-seed] [--no-title] [--no-resources] [--no-badges] [--open]

# Batch-render all discovered maps with a live progress bar
uv run aoe2previewz batch --style diorama --output-dir out/batch
```

## Project Structure

```text
aoe2previewz/
├── src/aoe2previewz/
│   ├── models.py          # Core MapGrid, TerrainKind, ObjectKind, RenderConfig models
│   ├── steam.py           # Steam / CrossOver / Whisky auto-discovery & map catalog
│   ├── cli.py             # Rich + Typer CLI
│   ├── rms/
│   │   ├── constants.py   # AoE2:DE terrain/object IDs and virtual includes
│   │   ├── parser.py      # RMS preprocessor & AST parser
│   │   └── generator.py   # Deterministic preview map generator
│   └── render/
│       ├── palettes.py    # Palettes, player colors, font & NumPy bilinear helpers
│       ├── diorama.py     # Isometric 3D tabletop diorama renderer
│       ├── parchment.py   # Hand-inked parchment atlas renderer
│       └── tactical.py    # High-contrast strategic overview renderer
├── fixtures/sample_maps/  # Built-in clean-room sample .rms scripts
├── macos/AoE2PreviewzApp/ # Native SwiftUI macOS app wrapping the Python CLI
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
