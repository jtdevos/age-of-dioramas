"""Curated map knowledge base loader and MapGrid fallback analyzer."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from aoe2previewz.models import MapGrid, MapSize, ObjectKind

VALID_ARCHETYPES: tuple[str, ...] = ("Open", "Closed", "Hybrid", "Water", "Nomad", "Wildcard")

_KB_PATH = Path(__file__).resolve().parent / "maps_kb.json"
_SCRIPT_PREFIX_RE = re.compile(r"^(?:rm|rwm|sm|br|es|de)_+")


@dataclass(frozen=True, slots=True)
class CivPick:
    """A recommended civilization and short tactical rationale."""

    civ: str
    reason: str


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    """Qualitative resource distribution profile for a map."""

    wood: str
    food: str
    gold: str
    stone: str
    water: str
    notes: str = ""


@dataclass(slots=True)
class MapIntel:
    """Resolved tactical & cartographic intelligence for a map configuration."""

    id: str
    name: str
    archetype: str
    tags: list[str]
    summary: str
    resource_profile: ResourceProfile
    suggested_civs: list[CivPick]
    strategy_tips: list[str]
    mode_label: str
    is_fallback: bool = False
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "archetype": self.archetype,
            "tags": list(self.tags),
            "summary": self.summary,
            "mode_label": self.mode_label,
            "is_fallback": self.is_fallback,
            "resource_profile": asdict(self.resource_profile),
            "suggested_civs": [asdict(c) for c in self.suggested_civs],
            "strategy_tips": list(self.strategy_tips),
        }


def normalize_map_key(name_or_id: str) -> str:
    """Normalize a map ID, filename, or display title into a canonical lookup slug."""
    raw = str(name_or_id).strip()
    if "/" in raw or "\\" in raw:
        raw = Path(raw).name
    low = raw.lower()
    for ext in (".rms2", ".rms"):
        if low.endswith(ext):
            low = low[: -len(ext)]
            break
    low = _SCRIPT_PREFIX_RE.sub("", low)
    low = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
    return low


def infer_map_size(tiles: int) -> MapSize:
    """Infer the closest MapSize enum from a square tile dimension."""
    best = MapSize.MEDIUM
    best_diff = 10**9
    for candidate in MapSize:
        diff = abs(int(tiles) - candidate.tiles)
        if diff < best_diff:
            best = candidate
            best_diff = diff
    return best


def count_grid_resources(grid: MapGrid) -> dict[str, int]:
    """Count resource and wildlife objects on a generated MapGrid."""
    counts = {
        "gold": 0,
        "stone": 0,
        "forage": 0,
        "relics": 0,
        "hunt_herd": 0,
        "fish": 0,
    }
    for obj in grid.objects:
        if obj.kind == ObjectKind.GOLD:
            counts["gold"] += 1
        elif obj.kind == ObjectKind.STONE:
            counts["stone"] += 1
        elif obj.kind == ObjectKind.FORAGE:
            counts["forage"] += 1
        elif obj.kind == ObjectKind.RELIC:
            counts["relics"] += 1
        elif obj.kind in (ObjectKind.SHEEP, ObjectKind.BOAR, ObjectKind.DEER):
            counts["hunt_herd"] += 1
        elif obj.kind in (ObjectKind.FISH, ObjectKind.SHORE_FISH):
            counts["fish"] += 1
    return counts


@lru_cache(maxsize=1)
def _load_raw_kb() -> dict[str, Any]:
    return json.loads(_KB_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _alias_index() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    data = _load_raw_kb()
    by_id: dict[str, dict[str, Any]] = {}
    by_alias: dict[str, dict[str, Any]] = {}
    for entry in data.get("maps", []):
        entry_id = str(entry["id"])
        by_id[entry_id] = entry
        keys = [entry_id, str(entry.get("name", "")), *entry.get("aliases", [])]
        for key in keys:
            norm = normalize_map_key(key)
            if norm:
                by_alias[norm] = entry
                by_alias[norm.replace("_", "")] = entry
    return by_id, by_alias


def list_curated_maps() -> list[dict[str, Any]]:
    """Return all raw curated map records from maps_kb.json."""
    return list(_load_raw_kb().get("maps", []))


def _mode_label(players: int, map_size: MapSize) -> str:
    team_label = "1v1" if players <= 2 else f"{players}P Team"
    return f"{team_label} • {map_size.value.capitalize()}"


def _pick_mode_content(
    entry: dict[str, Any],
    *,
    players: int,
    map_size: MapSize,
) -> tuple[list[CivPick], list[str]]:
    civ_bucket = "1v1" if players <= 2 else "team"
    raw_civs = entry["suggested_civs"].get(civ_bucket) or entry["suggested_civs"].get("1v1", [])
    civs = [CivPick(civ=str(c["civ"]), reason=str(c["reason"])) for c in raw_civs]

    tips_dict = entry["strategy_tips"]
    is_small_duel = players <= 2 and map_size in (MapSize.TINY, MapSize.SMALL, MapSize.MEDIUM)
    if is_small_duel:
        mode_tips = list(tips_dict.get("1v1_small", []))
    else:
        mode_tips = list(tips_dict.get("team_large", []))
    for extra in tips_dict.get("general", []):
        if len(mode_tips) >= 4:
            break
        if extra not in mode_tips:
            mode_tips.append(extra)
    return civs, mode_tips


def _build_fallback_intel(
    display_name: str,
    *,
    grid: MapGrid | None,
    players: int,
    map_size: MapSize,
) -> MapIntel:
    """Synthesize graceful map intelligence directly from MapGrid stats."""
    mode = _mode_label(players, map_size)
    if grid is None:
        return MapIntel(
            id=normalize_map_key(display_name) or "custom",
            name=display_name,
            archetype="Open",
            tags=["Custom Map", "Unlisted"],
            summary="Custom or unlisted Random Map Script. Scout early to verify resource distribution, choke geometry, and water access.",
            resource_profile=ResourceProfile(
                wood="Unknown",
                food="Unknown",
                gold="Unknown",
                stone="Unknown",
                water="Unknown",
                notes="Generate a preview grid to inspect exact terrain and resource totals.",
            ),
            suggested_civs=[
                CivPick("Malians", "Flexible all-around tech tree handles unpredictable custom spawns."),
                CivPick("Byzantines", "Cheap counter units adapt cleanly to unfamiliar map pressure."),
                CivPick("Persians", "Strong TC boom and versatile cavalry/navy bridge odd layouts."),
                CivPick("Spanish", "Complete late-game options, fast Castles, and strong team trade."),
            ],
            strategy_tips=[
                "Scout all around your Town Center early to verify water, relics, and hill elevation.",
                "Adjust walling and military openings to match exposed woodlines and gold locations.",
            ],
            mode_label=mode,
            is_fallback=True,
        )

    stats = grid.summary_stats()
    res_counts = count_grid_resources(grid)
    water_pct = float(stats["water_pct"])
    forest_pct = float(stats["forest_pct"])
    max_elev = float(stats["max_elevation"])
    stone_walls = sum(1 for obj in grid.objects if obj.kind == ObjectKind.STONE_WALL)

    if water_pct >= 35.0:
        archetype = "Water"
        tags = ["Naval Dominant", "Coastal Fish", "Auto-Analyzed"]
        summary = f"Water-heavy custom terrain ({water_pct:.1f}% water) with {forest_pct:.1f}% forest cover, placing naval supremacy and transport timing at the center."
        civs = [
            CivPick("Italians", "Cheaper Dock and age technologies stabilize naval contests."),
            CivPick("Vikings", "Eco bonuses and sturdy Warships excel across wide sea maps."),
            CivPick("Portuguese", "Gold warship discount and Feitorias support long water matches."),
            CivPick("Malay", "Fast uptimes and infinite Fish Traps thrive on deep seas."),
        ]
    elif water_pct >= 10.0:
        archetype = "Hybrid"
        tags = ["Land & Sea", "Mixed Economy", "Auto-Analyzed"]
        summary = f"Hybrid terrain combining {water_pct:.1f}% navigable water with {forest_pct:.1f}% woodlands, rewarding early Docks alongside mobile land units."
        civs = [
            CivPick("Lithuanians", "Starting food funds early Docks smoothly alongside fast Cavalry."),
            CivPick("Japanese", "Durable Fishing Ships and cheap eco camps shine on hybrid maps."),
            CivPick("Byzantines", "Strong Fire Galleys and cheap land counter units cover dual fronts."),
            CivPick("Persians", "Extra starter resources speed up both Fishing Ships and booming."),
        ]
    elif forest_pct >= 40.0 or stone_walls >= 12:
        archetype = "Closed"
        tags = ["Chokepoints" if forest_pct >= 40.0 else "Fortified", "Boom Friendly", "Auto-Analyzed"]
        summary = f"Closed terrain with {forest_pct:.1f}% dense woods and sheltered corners, favoring multi-TC booming, Relic control, and Siege breakthroughs."
        civs = [
            CivPick("Celts", "Strong lumber eco and Siege Onagers carve open narrow tree chokes."),
            CivPick("Teutons", "Durable Farms and armored power units shine in tight corridors."),
            CivPick("Khmers", "Effortless farming booms and Ballista Elephant tree cuts."),
            CivPick("Bohemians", "Castle-age Chemistry and Houfnice rule closed chokepoint sieges."),
        ]
    else:
        archetype = "Open"
        tags = ["Open Land", "Aggressive" if players <= 2 else "Mobile Frontlines", "Auto-Analyzed"]
        summary = f"Open terrain with {forest_pct:.1f}% tree cover and {max_elev:.1f} peak elevation, inviting early scouting, hill control, and mobile raids."
        civs = [
            CivPick("Franks", "Fast Feudal Scouts and Castle Knights capitalize on open corridors."),
            CivPick("Mayans", "Economical Archers scale powerfully across open skirmishes."),
            CivPick("Huns", "No house downtime enables relentless early aggression."),
            CivPick("Mongols", "High mobility excels across scattered hills and open flanks."),
        ]

    wood_label = "Abundant" if forest_pct >= 35.0 else ("Moderate" if forest_pct >= 14.0 else "Scarce")
    gold_label = f"{res_counts['gold']} nodes" if res_counts["gold"] else "Sparse"
    stone_label = f"{res_counts['stone']} nodes" if res_counts["stone"] else "Sparse"
    water_label = f"{water_pct:.1f}% water" if water_pct > 0 else "Landlocked"
    food_parts: list[str] = []
    if res_counts["forage"]:
        food_parts.append(f"{res_counts['forage']} berries")
    if res_counts["hunt_herd"]:
        food_parts.append(f"{res_counts['hunt_herd']} hunt/herd")
    food_label = ", ".join(food_parts) if food_parts else "Standard"

    tips: list[str] = []
    if water_pct >= 10.0:
        tips.append(f"With {water_pct:.1f}% water cover ({res_counts['fish']} fish spawns), contest shoreline Docks early.")
    if forest_pct >= 35.0:
        tips.append(f"Dense {forest_pct:.1f}% woodlands favor fast walls and late-game Siege Onager tree cuts.")
    elif forest_pct < 12.0:
        tips.append(f"Low tree cover ({forest_pct:.1f}% forest) leaves woodlines vulnerable — secure perimeter lumber early.")
    if res_counts["relics"] > 0:
        tips.append(f"Scout and collect the {res_counts['relics']} detected Relics once Castle Age completes.")
    if max_elev >= 3.0:
        tips.append(f"Hills reach elevation {max_elev:.1f}; fight downhill for +25% elevation damage advantage.")
    if not tips:
        tips.append(f"Balanced {grid.size}×{grid.size} layout ({res_counts['objects'] if 'objects' in res_counts else stats['objects']} objects) supports flexible Feudal pressure or booming.")
    if players > 2 or map_size in (MapSize.LARGE, MapSize.GIANT):
        tips.append("Larger team scale favors securing safe edge Trade routes before initial gold veins exhaust.")
    else:
        tips.append("Compact map scale rewards tight early scouting and proactive Feudal military control.")

    return MapIntel(
        id=normalize_map_key(grid.name or display_name) or "custom",
        name=grid.name or display_name,
        archetype=archetype,
        tags=tags,
        summary=summary,
        resource_profile=ResourceProfile(
            wood=wood_label,
            food=food_label,
            gold=gold_label,
            stone=stone_label,
            water=water_label,
            notes=f"Synthesized from {grid.size}×{grid.size} preview grid (seed {grid.seed}, {stats['objects']} placed objects).",
        ),
        suggested_civs=civs,
        strategy_tips=tips[:4],
        mode_label=mode,
        is_fallback=True,
    )


def get_map_intel(
    name_or_id: str,
    *,
    grid: MapGrid | None = None,
    players: int = 2,
    map_size: MapSize | None = None,
) -> MapIntel:
    """Resolve curated map intel for ``name_or_id``, or fall back to computed MapGrid stats."""
    resolved_size = map_size if map_size is not None else (infer_map_size(grid.size) if grid is not None else MapSize.MEDIUM)
    _, by_alias = _alias_index()

    candidates = [name_or_id]
    if grid is not None and grid.name:
        candidates.append(grid.name)
    if grid is not None and grid.source_path:
        candidates.append(grid.source_path)

    matched: dict[str, Any] | None = None
    for cand in candidates:
        norm = normalize_map_key(cand)
        if not norm:
            continue
        matched = by_alias.get(norm) or by_alias.get(norm.replace("_", ""))
        if matched is not None:
            break

    if matched is None:
        pretty_name = grid.name if (grid is not None and grid.name) else name_or_id
        return _build_fallback_intel(pretty_name, grid=grid, players=players, map_size=resolved_size)

    civs, tips = _pick_mode_content(matched, players=players, map_size=resolved_size)
    rp = matched["resource_profile"]
    return MapIntel(
        id=str(matched["id"]),
        name=str(matched["name"]),
        archetype=str(matched["archetype"]),
        tags=[str(t) for t in matched.get("tags", [])],
        summary=str(matched["summary"]),
        resource_profile=ResourceProfile(
            wood=str(rp["wood"]),
            food=str(rp["food"]),
            gold=str(rp["gold"]),
            stone=str(rp["stone"]),
            water=str(rp["water"]),
            notes=str(rp.get("notes", "")),
        ),
        suggested_civs=civs,
        strategy_tips=tips,
        mode_label=_mode_label(players, resolved_size),
        is_fallback=False,
        aliases=[str(a) for a in matched.get("aliases", [])],
    )
