"""Core data models for AoE2Previewz."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Literal

import numpy as np


class TerrainKind(IntEnum):
    """Canonical terrain categories used by the generator and renderers."""

    GRASS = 0
    GRASS_2 = 1
    GRASS_3 = 2
    GRASS_SNOW = 3
    DIRT = 4
    DIRT_2 = 5
    DIRT_3 = 6
    DESERT = 7
    SAND = 8
    SNOW = 9
    ICE = 10
    BEACH = 11
    SHALLOW = 12
    WATER = 13
    MED_WATER = 14
    DEEP_WATER = 15
    ROAD = 16
    ROAD_GRAVEL = 17
    LEAVES = 18
    SAVANNAH = 19
    MUD = 20
    ROCK = 21
    FOREST = 22
    PINE_FOREST = 23
    PALM_FOREST = 24
    JUNGLE = 25
    BAMBOO = 26
    SNOW_FOREST = 27
    ACACIA_FOREST = 28
    MANGROVE_SHALLOW = 29

    @property
    def is_water(self) -> bool:
        return self in {
            TerrainKind.WATER,
            TerrainKind.MED_WATER,
            TerrainKind.DEEP_WATER,
            TerrainKind.SHALLOW,
            TerrainKind.MANGROVE_SHALLOW,
        }

    @property
    def is_deep_water(self) -> bool:
        return self in {
            TerrainKind.WATER,
            TerrainKind.MED_WATER,
            TerrainKind.DEEP_WATER,
        }

    @property
    def is_forest(self) -> bool:
        return self in {
            TerrainKind.FOREST,
            TerrainKind.PINE_FOREST,
            TerrainKind.PALM_FOREST,
            TerrainKind.JUNGLE,
            TerrainKind.BAMBOO,
            TerrainKind.SNOW_FOREST,
            TerrainKind.ACACIA_FOREST,
            TerrainKind.MANGROVE_SHALLOW,
        }


class ObjectKind(str, Enum):
    """Canonical placed map object categories."""

    TOWN_CENTER = "town_center"
    VILLAGER = "villager"
    SCOUT = "scout"
    KING = "king"
    CASTLE = "castle"
    WATCH_TOWER = "watch_tower"
    HOUSE = "house"
    MILL = "mill"
    BARRACKS = "barracks"
    STONE_WALL = "stone_wall"
    PALISADE_WALL = "palisade_wall"
    GOLD = "gold"
    STONE = "stone"
    FORAGE = "forage"
    RELIC = "relic"
    SHEEP = "sheep"
    BOAR = "boar"
    DEER = "deer"
    WOLF = "wolf"
    FISH = "fish"
    SHORE_FISH = "shore_fish"
    TREE_OAK = "tree_oak"
    TREE_PINE = "tree_pine"
    TREE_PALM = "tree_palm"
    TREE_JUNGLE = "tree_jungle"
    TREE_SNOW = "tree_snow"
    TREE_BAMBOO = "tree_bamboo"
    STRAGGLER_TREE = "straggler_tree"
    DECORATION = "decoration"


class MapSize(str, Enum):
    """Standard AoE2:DE map sizes."""

    TINY = "tiny"
    SMALL = "small"
    MEDIUM = "medium"
    NORMAL = "normal"
    LARGE = "large"
    GIANT = "giant"

    @property
    def tiles(self) -> int:
        return {
            MapSize.TINY: 120,
            MapSize.SMALL: 144,
            MapSize.MEDIUM: 168,
            MapSize.NORMAL: 200,
            MapSize.LARGE: 220,
            MapSize.GIANT: 240,
        }[self]

    @property
    def rms_define(self) -> str:
        return {
            MapSize.TINY: "TINY_MAP",
            MapSize.SMALL: "SMALL_MAP",
            MapSize.MEDIUM: "MEDIUM_MAP",
            MapSize.NORMAL: "LARGE_MAP",
            MapSize.LARGE: "HUGE_MAP",
            MapSize.GIANT: "GIGANTIC_MAP",
        }[self]


RenderStyle = Literal["diorama", "diorama3d", "parchment", "tactical", "infographic"]
MotionMode = Literal["still", "living", "multiseed", "playback"]


@dataclass(slots=True)
class MapObject:
    """A placed entity on the preview map."""

    kind: ObjectKind
    x: float
    y: float
    player_id: int | None = None
    raw_name: str = ""


@dataclass(slots=True)
class PlayerStart:
    """A player's starting position and team assignment."""

    player_id: int
    x: float
    y: float
    team_id: int = 0
    name: str = ""


@dataclass(slots=True)
class CliffSegment:
    """A stylized cliff ridge defined as a polyline in tile coordinates."""

    points: list[tuple[float, float]]


@dataclass
class MapGrid:
    """Complete generated preview map ready for rendering."""

    name: str
    size: int
    seed: int
    players: int
    terrain: np.ndarray  # shape (size, size), dtype=uint8 (TerrainKind values)
    elevation: np.ndarray  # shape (size, size), dtype=float32 (0.0..7.0)
    player_starts: list[PlayerStart] = field(default_factory=list)
    objects: list[MapObject] = field(default_factory=list)
    cliffs: list[CliffSegment] = field(default_factory=list)
    land_ids: np.ndarray | None = None  # shape (size, size), dtype=int32; -1 where unassigned
    source_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    def summary_stats(self) -> dict[str, int | float | str]:
        """Compute quick summary statistics for CLI/UI display."""
        total = int(self.size * self.size)
        water_mask = np.isin(
            self.terrain,
            [
                int(TerrainKind.WATER),
                int(TerrainKind.MED_WATER),
                int(TerrainKind.DEEP_WATER),
                int(TerrainKind.SHALLOW),
                int(TerrainKind.MANGROVE_SHALLOW),
            ],
        )
        forest_mask = np.isin(
            self.terrain,
            [
                int(TerrainKind.FOREST),
                int(TerrainKind.PINE_FOREST),
                int(TerrainKind.PALM_FOREST),
                int(TerrainKind.JUNGLE),
                int(TerrainKind.BAMBOO),
                int(TerrainKind.SNOW_FOREST),
                int(TerrainKind.ACACIA_FOREST),
                int(TerrainKind.MANGROVE_SHALLOW),
            ],
        )
        return {
            "name": self.name,
            "size": self.size,
            "seed": self.seed,
            "players": self.players,
            "water_pct": round(float(water_mask.sum()) * 100.0 / total, 1),
            "forest_pct": round(float(forest_mask.sum()) * 100.0 / total, 1),
            "max_elevation": round(float(self.elevation.max()), 1),
            "objects": len(self.objects),
            "cliffs": len(self.cliffs),
        }


@dataclass(slots=True)
class RenderConfig:
    """Configuration options controlling preview rendering."""

    style: RenderStyle = "diorama"
    width: int = 3840
    height: int = 2496
    show_labels: bool = True
    show_title_card: bool = True
    show_resources: bool = True
    show_player_badges: bool = True
    # diorama3d only: orbit camera azimuth (45° matches the 2.5D isometric view) and elevation.
    camera_yaw: float = 45.0
    camera_pitch: float = 32.0
    use_game_assets: bool = False
    steam_dir: Path | None = None
    # Internal supersample factor before Lanczos downsampling (0.0 = auto: 1.5x SSAA + Lanczos, e.g. 6K->4K at 4K; 1.0 = off).
    supersample: float = 0.0


@dataclass(slots=True)
class DiscoveredMap:
    """Metadata for a map found in Steam/AoE2:DE or built-in sample fixtures."""

    id: str
    name: str
    path: Path
    category: Literal["official", "real_world", "special", "battle_royale", "custom", "sample"]
    source: str
    extension: str
