"""Parsers for AoE2:DE binary map & replay formats (.aoe2scenario, .scx, .aoe2record)."""

from aoe2previewz.formats.replay import (
    ReplayEvent,
    ReplayEventKind,
    ReplayMapData,
    ReplayTimeline,
    is_replay_file,
    load_replay_file,
    load_replay_raw,
    load_replay_timeline,
)
from aoe2previewz.formats.scenario import (
    ScenarioMapData,
    find_companion_scenario,
    is_scenario_file,
    load_map_grid,
    load_scenario_file,
    load_scenario_raw,
)

__all__ = [
    "ReplayEvent",
    "ReplayEventKind",
    "ReplayMapData",
    "ReplayTimeline",
    "ScenarioMapData",
    "find_companion_scenario",
    "is_replay_file",
    "is_scenario_file",
    "load_map_grid",
    "load_replay_file",
    "load_replay_raw",
    "load_replay_timeline",
    "load_scenario_file",
    "load_scenario_raw",
]
