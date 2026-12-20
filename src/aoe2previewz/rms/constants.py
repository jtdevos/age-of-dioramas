"""AoE2:DE terrain, object, and built-in include constants for RMS scripts."""

from __future__ import annotations

from aoe2previewz.models import ObjectKind, TerrainKind

# Symbolic terrain names (case-insensitive) -> TerrainKind
TERRAIN_NAME_MAP: dict[str, TerrainKind] = {
    "GRASS": TerrainKind.GRASS,
    "GRASS2": TerrainKind.GRASS_2,
    "GRASS3": TerrainKind.GRASS_3,
    "GRASS_SNOW": TerrainKind.GRASS_SNOW,
    "DLC_GRASS": TerrainKind.GRASS,
    "DLC_JUNGLEGRASS": TerrainKind.GRASS_2,
    "DLC_JUNGLELEAVES": TerrainKind.LEAVES,
    "DLC_MOORLAND": TerrainKind.GRASS_3,
    "DLC_DRYGRASS": TerrainKind.SAVANNAH,
    "DIRT": TerrainKind.DIRT,
    "DIRT2": TerrainKind.DIRT_2,
    "DIRT3": TerrainKind.DIRT_3,
    "DLC_DIRT4": TerrainKind.DIRT_3,
    "DIRT_SNOW": TerrainKind.GRASS_SNOW,
    "DESERT": TerrainKind.DESERT,
    "DLC_DESERTGRAVEL": TerrainKind.DESERT,
    "DLC_CRACKED": TerrainKind.DESERT,
    "DLC_QUICKSAND": TerrainKind.SAND,
    "SAND": TerrainKind.SAND,
    "SNOW": TerrainKind.SNOW,
    "SNOW_LIGHT": TerrainKind.SNOW,
    "SNOW_STRONG": TerrainKind.SNOW,
    "ICE": TerrainKind.ICE,
    "ICE2": TerrainKind.ICE,
    "BEACH": TerrainKind.BEACH,
    "DLC_BEACH2": TerrainKind.BEACH,
    "DLC_BEACH3": TerrainKind.BEACH,
    "DLC_BEACH4": TerrainKind.BEACH,
    "DLC_WETBEACH": TerrainKind.BEACH,
    "DLC_GRAVELBEACH": TerrainKind.BEACH,
    "SHALLOW": TerrainKind.SHALLOW,
    "DLC_NEWSHALLOW": TerrainKind.SHALLOW,
    "DLC_WATER4": TerrainKind.SHALLOW,
    "WATER": TerrainKind.WATER,
    "MED_WATER": TerrainKind.MED_WATER,
    "DEEP_WATER": TerrainKind.DEEP_WATER,
    "DLC_WATER5": TerrainKind.DEEP_WATER,
    "ROAD": TerrainKind.ROAD,
    "ROAD2": TerrainKind.ROAD_GRAVEL,
    "DLC_ROADGRAVEL": TerrainKind.ROAD_GRAVEL,
    "ROAD_FUNGUS": TerrainKind.ROAD,
    "ROAD_SNOW": TerrainKind.ROAD,
    "DLC_DRYROAD": TerrainKind.ROAD_GRAVEL,
    "DLC_JUNGLEROAD": TerrainKind.ROAD,
    "LEAVES": TerrainKind.LEAVES,
    "GRASS_FLOWERS_1": TerrainKind.GRASS,
    "GRASS_FLOWERS_2": TerrainKind.GRASS_2,
    "DLC_SAVANNAH": TerrainKind.SAVANNAH,
    "DLC_MUD": TerrainKind.MUD,
    "DLC_BOGLAND": TerrainKind.MUD,
    "DLC_ROCK": TerrainKind.ROCK,
    "DLC_BLACK": TerrainKind.ROCK,
    "ROCK1": TerrainKind.ROCK,
    "BLACK_WALKABLE": TerrainKind.ROCK,
    "ICYSHORE": TerrainKind.ICE,
    "ICE_SOFT": TerrainKind.ICE,
    "SNOW_SOFT": TerrainKind.SNOW,
    "SNOW_SOFT_LIGHT": TerrainKind.SNOW,
    "SNOW_SOFT_STRONG": TerrainKind.SNOW,
    "DLC_REEDSBEACH": TerrainKind.BEACH,
    "DLC_WETROCKBEACH": TerrainKind.BEACH,
    "MUDDY_SHALLOW": TerrainKind.SHALLOW,
    "YELLOW_SHALLOW_WATER": TerrainKind.WATER,
    "YELLOW_SHALLOW": TerrainKind.SHALLOW,
    "YELLOW_DEEP_WATER": TerrainKind.DEEP_WATER,
    "WEEDS_WATER": TerrainKind.WATER,
    "FOREST": TerrainKind.FOREST,
    "OAK_FOREST": TerrainKind.FOREST,
    "GREEN_OAK_FOREST": TerrainKind.FOREST,
    "BIRCH_FOREST": TerrainKind.FOREST,
    "MEDITERRANEAN_FOREST": TerrainKind.FOREST,
    "PINE_FOREST": TerrainKind.PINE_FOREST,
    "SPRUCE_FOREST": TerrainKind.PINE_FOREST,
    "PALM_DESERT": TerrainKind.PALM_FOREST,
    "PALM_GRASS_FOREST": TerrainKind.PALM_FOREST,
    "JUNGLE": TerrainKind.JUNGLE,
    "DLC_RAINFOREST": TerrainKind.JUNGLE,
    "SOUTH_AMERICAN_FOREST": TerrainKind.JUNGLE,
    "BAMBOO": TerrainKind.BAMBOO,
    "LUSH_BAMBOO_FOREST": TerrainKind.BAMBOO,
    "SNOW_FOREST": TerrainKind.SNOW_FOREST,
    "SPRUCE_SNOW_FOREST": TerrainKind.SNOW_FOREST,
    "DLC_SNOWAUTUMNFOREST": TerrainKind.SNOW_FOREST,
    "DLC_FORESTSNOWAUTUMN": TerrainKind.SNOW_FOREST,
    "DLC_ACACIAFOREST": TerrainKind.ACACIA_FOREST,
    "DLC_BAOBABFOREST": TerrainKind.ACACIA_FOREST,
    "DLC_DRAGONFOREST": TerrainKind.PINE_FOREST,
    "DLC_AUTUMNFOREST": TerrainKind.FOREST,
    "DLC_FORESTAUTUMN": TerrainKind.FOREST,
    "DLC_DEADFOREST": TerrainKind.FOREST,
    "DLC_FORESTDEAD": TerrainKind.FOREST,
    "DLC_MANGROVEFOREST": TerrainKind.MANGROVE_SHALLOW,
    "DLC_MANGROVESHALLOW": TerrainKind.MANGROVE_SHALLOW,
}

# Numeric AoE2:DE terrain IDs -> TerrainKind
TERRAIN_ID_MAP: dict[int, TerrainKind] = {
    0: TerrainKind.GRASS,
    1: TerrainKind.WATER,
    2: TerrainKind.BEACH,
    3: TerrainKind.DIRT_3,
    4: TerrainKind.SHALLOW,
    5: TerrainKind.LEAVES,
    6: TerrainKind.DIRT,
    9: TerrainKind.GRASS_3,
    10: TerrainKind.FOREST,
    11: TerrainKind.DIRT_2,
    12: TerrainKind.GRASS_2,
    13: TerrainKind.PALM_FOREST,
    14: TerrainKind.DESERT,
    15: TerrainKind.WATER,
    16: TerrainKind.ROCK,
    17: TerrainKind.JUNGLE,
    18: TerrainKind.BAMBOO,
    19: TerrainKind.PINE_FOREST,
    20: TerrainKind.FOREST,
    21: TerrainKind.SNOW_FOREST,
    22: TerrainKind.DEEP_WATER,
    23: TerrainKind.MED_WATER,
    24: TerrainKind.ROAD,
    25: TerrainKind.ROAD_GRAVEL,
    26: TerrainKind.ICE,
    32: TerrainKind.SNOW,
    33: TerrainKind.GRASS_SNOW,
    34: TerrainKind.GRASS_SNOW,
    35: TerrainKind.ICE,
    37: TerrainKind.ICE,
    40: TerrainKind.ROCK,
    41: TerrainKind.SAVANNAH,
    42: TerrainKind.DIRT_3,
    43: TerrainKind.ROAD_GRAVEL,
    44: TerrainKind.GRASS_3,
    45: TerrainKind.DESERT,
    46: TerrainKind.SAND,
    47: TerrainKind.ROCK,
    48: TerrainKind.ACACIA_FOREST,
    49: TerrainKind.ACACIA_FOREST,
    50: TerrainKind.ACACIA_FOREST,
    51: TerrainKind.BEACH,
    52: TerrainKind.BEACH,
    53: TerrainKind.BEACH,
    54: TerrainKind.MANGROVE_SHALLOW,
    55: TerrainKind.MANGROVE_SHALLOW,
    56: TerrainKind.JUNGLE,
    57: TerrainKind.WATER,
    58: TerrainKind.WATER,
    59: TerrainKind.SHALLOW,
    60: TerrainKind.GRASS_2,
    61: TerrainKind.ROAD,
    62: TerrainKind.LEAVES,
    70: TerrainKind.ROAD_GRAVEL,
    71: TerrainKind.LEAVES,
    76: TerrainKind.MUD,
    77: TerrainKind.GRASS_2,
    88: TerrainKind.FOREST,
    89: TerrainKind.FOREST,
    91: TerrainKind.BEACH,
    100: TerrainKind.GRASS,
    101: TerrainKind.MUD,
    102: TerrainKind.DESERT,
    103: TerrainKind.ROAD_GRAVEL,
    104: TerrainKind.FOREST,
    105: TerrainKind.SNOW_FOREST,
    106: TerrainKind.FOREST,
    107: TerrainKind.BEACH,
    108: TerrainKind.BEACH,
    109: TerrainKind.BEACH,
    110: TerrainKind.FOREST,
    111: TerrainKind.SHALLOW,
    112: TerrainKind.PALM_FOREST,
    113: TerrainKind.BAMBOO,
    114: TerrainKind.WATER,
    115: TerrainKind.SHALLOW,
    116: TerrainKind.DEEP_WATER,
    122: TerrainKind.GRASS,
    123: TerrainKind.GRASS_2,
    124: TerrainKind.SNOW,
    125: TerrainKind.SNOW,
    126: TerrainKind.SNOW,
    127: TerrainKind.ICE,
    128: TerrainKind.JUNGLE,
    129: TerrainKind.ROCK,
    130: TerrainKind.WATER,
    131: TerrainKind.PINE_FOREST,
    132: TerrainKind.SNOW_FOREST,
    133: TerrainKind.FOREST,
}

# Symbolic object names -> ObjectKind
OBJECT_NAME_MAP: dict[str, ObjectKind] = {
    "TOWN_CENTER": ObjectKind.TOWN_CENTER,
    "VILLAGER": ObjectKind.VILLAGER,
    "SCOUT": ObjectKind.SCOUT,
    "KING": ObjectKind.KING,
    "CASTLE": ObjectKind.CASTLE,
    "WATCH_TOWER": ObjectKind.WATCH_TOWER,
    "GUARD_TOWER": ObjectKind.WATCH_TOWER,
    "KEEP": ObjectKind.WATCH_TOWER,
    "FANCYTOWER": ObjectKind.WATCH_TOWER,
    "HOUSE": ObjectKind.HOUSE,
    "MILL": ObjectKind.MILL,
    "BARRACKS": ObjectKind.BARRACKS,
    "WALL": ObjectKind.STONE_WALL,
    "STONE_WALL": ObjectKind.STONE_WALL,
    "FORTIFIED_WALL": ObjectKind.STONE_WALL,
    "PALISADE_WALL": ObjectKind.PALISADE_WALL,
    "GOLD": ObjectKind.GOLD,
    "STONE": ObjectKind.STONE,
    "FORAGE": ObjectKind.FORAGE,
    "KERICEK": ObjectKind.FORAGE,
    "DLC_ORANGEBUSH": ObjectKind.FORAGE,
    "DLC_FRUITBUSH": ObjectKind.FORAGE,
    "RELIC": ObjectKind.RELIC,
    "SHEEP": ObjectKind.SHEEP,
    "TURKEY": ObjectKind.SHEEP,
    "DLC_COW": ObjectKind.SHEEP,
    "DLC_GOAT": ObjectKind.SHEEP,
    "DLC_LLAMA": ObjectKind.SHEEP,
    "DLC_PIG": ObjectKind.SHEEP,
    "DLC_WATERBUFFALO": ObjectKind.SHEEP,
    "BOAR": ObjectKind.BOAR,
    "JAVELINA": ObjectKind.BOAR,
    "DLC_ELEPHANT": ObjectKind.BOAR,
    "DLC_RHINO": ObjectKind.BOAR,
    "DEER": ObjectKind.DEER,
    "DLC_ZEBRA": ObjectKind.DEER,
    "DLC_OSTRICH": ObjectKind.DEER,
    "DLC_IBEX": ObjectKind.DEER,
    "DLC_GAZELLE": ObjectKind.DEER,
    "WOLF": ObjectKind.WOLF,
    "JAGUAR": ObjectKind.WOLF,
    "DLC_LION": ObjectKind.WOLF,
    "DLC_CROCODILE": ObjectKind.WOLF,
    "DLC_BEAR": ObjectKind.WOLF,
    "DLC_SNOWLEOPARD": ObjectKind.WOLF,
    "FISH": ObjectKind.FISH,
    "FISH_A": ObjectKind.FISH,
    "FISH_B": ObjectKind.FISH,
    "DORADO": ObjectKind.FISH,
    "SALMON": ObjectKind.FISH,
    "SNAPPER": ObjectKind.FISH,
    "TUNA": ObjectKind.FISH,
    "MARLIN1": ObjectKind.FISH,
    "MARLIN2": ObjectKind.FISH,
    "DLC_BOXTURTLES": ObjectKind.SHORE_FISH,
    "SHORE_FISH": ObjectKind.SHORE_FISH,
    "MELKARYBA": ObjectKind.SHORE_FISH,
    "OAKTREE": ObjectKind.TREE_OAK,
    "FOREST_TREE": ObjectKind.TREE_OAK,
    "PINETREE": ObjectKind.TREE_PINE,
    "PALMTREE": ObjectKind.TREE_PALM,
    "JUNGLETREE": ObjectKind.TREE_JUNGLE,
    "SNOWPINETREE": ObjectKind.TREE_SNOW,
    "BAMBOO_TREE": ObjectKind.TREE_BAMBOO,
    "DLC_ACACIATREE": ObjectKind.TREE_PALM,
    "DLC_BAOBABTREE": ObjectKind.TREE_PALM,
    "DLC_CYPRESSTREE": ObjectKind.TREE_PINE,
    "DLC_ITALIANPINETREE": ObjectKind.TREE_PINE,
    "DLC_MANGROVE_TREE": ObjectKind.TREE_JUNGLE,
    "DLC_RAINFORESTTREE": ObjectKind.TREE_JUNGLE,
    "DLC_AUTUMNTREE": ObjectKind.TREE_OAK,
}

# Numeric AoE2:DE object IDs -> ObjectKind
OBJECT_ID_MAP: dict[int, ObjectKind] = {
    109: ObjectKind.TOWN_CENTER,
    83: ObjectKind.VILLAGER,
    448: ObjectKind.SCOUT,
    434: ObjectKind.KING,
    82: ObjectKind.CASTLE,
    79: ObjectKind.WATCH_TOWER,
    70: ObjectKind.HOUSE,
    68: ObjectKind.MILL,
    12: ObjectKind.BARRACKS,
    117: ObjectKind.STONE_WALL,
    72: ObjectKind.PALISADE_WALL,
    66: ObjectKind.GOLD,
    102: ObjectKind.STONE,
    59: ObjectKind.FORAGE,
    1059: ObjectKind.FORAGE,
    285: ObjectKind.RELIC,
    594: ObjectKind.SHEEP,
    833: ObjectKind.SHEEP,
    705: ObjectKind.SHEEP,
    48: ObjectKind.BOAR,
    822: ObjectKind.BOAR,
    1301: ObjectKind.BOAR,
    65: ObjectKind.DEER,
    1019: ObjectKind.DEER,
    126: ObjectKind.WOLF,
    455: ObjectKind.FISH,
    456: ObjectKind.FISH,
    457: ObjectKind.FISH,
    458: ObjectKind.FISH,
    69: ObjectKind.SHORE_FISH,
    349: ObjectKind.TREE_OAK,
    350: ObjectKind.TREE_PINE,
    351: ObjectKind.TREE_PALM,
    413: ObjectKind.TREE_SNOW,
    414: ObjectKind.TREE_JUNGLE,
    348: ObjectKind.TREE_BAMBOO,
}


# Canonical AoE2:DE numeric terrain IDs for symbolic terrain names.
# Keeps distinct placeholders (e.g. 83, 97, 98, SPAWN_TERRAIN) separate from GRASS (0)
# while letting aliases like GRASS and 0 or LEAVES and 5 match each other.
TERRAIN_NAME_TO_CANONICAL_ID: dict[str, int] = {
    "GRASS": 0,
    "GRASS_FLOWERS_1": 0,
    "DLC_GRASS": 0,
    "WATER": 1,
    "BEACH": 2,
    "DIRT3": 3,
    "SHALLOW": 4,
    "LEAVES": 5,
    "DIRT": 6,
    "GRASS3": 9,
    "FOREST": 10,
    "OAK_FOREST": 10,
    "GREEN_OAK_FOREST": 10,
    "BIRCH_FOREST": 10,
    "MEDITERRANEAN_FOREST": 10,
    "DIRT2": 11,
    "GRASS2": 12,
    "GRASS_FLOWERS_2": 12,
    "PALM_DESERT": 13,
    "PALM_GRASS_FOREST": 13,
    "DESERT": 14,
    "ROCK1": 16,
    "JUNGLE": 17,
    "SOUTH_AMERICAN_FOREST": 17,
    "BAMBOO": 18,
    "LUSH_BAMBOO_FOREST": 18,
    "PINE_FOREST": 19,
    "SPRUCE_FOREST": 19,
    "SNOW_FOREST": 21,
    "SPRUCE_SNOW_FOREST": 21,
    "DEEP_WATER": 22,
    "DLC_WATER5": 22,
    "MED_WATER": 23,
    "ROAD": 24,
    "ROAD2": 25,
    "ICE": 26,
    "ICE2": 35,
    "ICYSHORE": 37,
    "ICE_SOFT": 26,
    "SNOW": 32,
    "SNOW_LIGHT": 32,
    "SNOW_STRONG": 32,
    "SNOW_SOFT": 32,
    "SNOW_SOFT_LIGHT": 32,
    "SNOW_SOFT_STRONG": 32,
    "GRASS_SNOW": 33,
    "DIRT_SNOW": 33,
    "ROAD_SNOW": 38,
    "ROAD_FUNGUS": 39,
    "DLC_ROCK": 40,
    "DLC_SAVANNAH": 41,
    "DLC_DIRT4": 42,
    "DLC_ROADGRAVEL": 43,
    "DLC_MOORLAND": 44,
    "DLC_DESERTGRAVEL": 45,
    "DLC_QUICKSAND": 46,
    "DLC_BLACK": 47,
    "BLACK_WALKABLE": 47,
    "DLC_ACACIAFOREST": 48,
    "DLC_BAOBABFOREST": 49,
    "DLC_DRAGONFOREST": 19,
    "DLC_BEACH2": 51,
    "DLC_BEACH3": 52,
    "DLC_BEACH4": 53,
    "DLC_MANGROVESHALLOW": 54,
    "DLC_MANGROVEFOREST": 55,
    "DLC_RAINFOREST": 56,
    "DLC_NEWSHALLOW": 59,
    "DLC_WATER4": 59,
    "DLC_JUNGLEGRASS": 60,
    "DLC_JUNGLEROAD": 61,
    "DLC_JUNGLELEAVES": 71,
    "DLC_MUD": 76,
    "DLC_BOGLAND": 76,
    "DLC_DRYGRASS": 100,
    "DLC_DRYROAD": 103,
    "DLC_AUTUMNFOREST": 104,
    "DLC_FORESTAUTUMN": 104,
    "DLC_SNOWAUTUMNFOREST": 105,
    "DLC_FORESTSNOWAUTUMN": 105,
    "DLC_DEADFOREST": 106,
    "DLC_FORESTDEAD": 106,
    "DLC_WETBEACH": 107,
    "DLC_GRAVELBEACH": 108,
    "DLC_REEDSBEACH": 109,
    "DLC_WETROCKBEACH": 107,
    "DLC_CRACKED": 45,
}


def _follow_consts(token: str, consts: dict[str, str] | None, max_hops: int = 4) -> str:
    cleaned = token.strip().upper()
    if not consts:
        return cleaned
    for _ in range(max_hops):
        nxt = consts.get(cleaned)
        if nxt is None:
            break
        nxt_clean = nxt.strip().upper()
        if nxt_clean == cleaned:
            break
        cleaned = nxt_clean
    return cleaned


def canonical_terrain_key(token: str, consts: dict[str, str] | None = None) -> str:
    """Return a canonical identity key for a terrain token before finalization.

    Known numeric IDs and their standard symbolic names share ``ID:<n>``.
    Unmapped numeric IDs keep distinct ``ID:<n>`` keys, and unknown symbolic
    placeholders keep distinct ``SYM:<name>`` keys instead of collapsing to GRASS.
    """
    cleaned = _follow_consts(token, consts)
    try:
        return f"ID:{int(cleaned)}"
    except ValueError:
        pass
    canon = TERRAIN_NAME_TO_CANONICAL_ID.get(cleaned)
    if canon is not None:
        return f"ID:{canon}"
    return f"SYM:{cleaned}"


def resolve_terrain(token: str, consts: dict[str, str] | None = None) -> TerrainKind:
    """Resolve a terrain token (name, const alias, or numeric ID) to TerrainKind."""
    cleaned = _follow_consts(token, consts)
    if cleaned in TERRAIN_NAME_MAP:
        return TERRAIN_NAME_MAP[cleaned]
    try:
        numeric = int(cleaned)
        if numeric in TERRAIN_ID_MAP:
            return TERRAIN_ID_MAP[numeric]
    except ValueError:
        pass
    # Fuzzy keyword fallback for DLC / custom terrain names
    if "WATER" in cleaned or "VODA" in cleaned:
        return TerrainKind.DEEP_WATER if "DEEP" in cleaned else TerrainKind.WATER
    if "SHALLOW" in cleaned or "MELCINA" in cleaned:
        return TerrainKind.SHALLOW
    if "PALM" in cleaned or "BAOBAB" in cleaned or "ACACIA" in cleaned:
        return TerrainKind.PALM_FOREST
    if "SNOW" in cleaned and ("FOREST" in cleaned or "SPRUCE" in cleaned or "PINE" in cleaned):
        return TerrainKind.SNOW_FOREST
    if "PINE" in cleaned or "SPRUCE" in cleaned:
        return TerrainKind.PINE_FOREST
    if "JUNGLE" in cleaned or "RAINFOREST" in cleaned:
        return TerrainKind.JUNGLE
    if "BAMBOO" in cleaned:
        return TerrainKind.BAMBOO
    if "FOREST" in cleaned or "WOODIES" in cleaned or "WOOD" in cleaned or "BIRCH" in cleaned or "OAK" in cleaned:
        return TerrainKind.FOREST
    if "SNOW" in cleaned:
        return TerrainKind.SNOW
    if "DESERT" in cleaned or "SAND" in cleaned:
        return TerrainKind.DESERT
    if "DIRT" in cleaned:
        return TerrainKind.DIRT
    if "ROAD" in cleaned:
        return TerrainKind.ROAD
    if "BEACH" in cleaned:
        return TerrainKind.BEACH
    if "ROCK" in cleaned:
        return TerrainKind.ROCK
    return TerrainKind.GRASS


def _resolve_object_symbol(symbol: str) -> ObjectKind | None:
    """Resolve a single uppercase object symbol or numeric ID to ObjectKind."""
    if symbol in OBJECT_NAME_MAP:
        return OBJECT_NAME_MAP[symbol]
    try:
        numeric = int(symbol)
        if numeric in OBJECT_ID_MAP:
            return OBJECT_ID_MAP[numeric]
    except ValueError:
        pass
    # Generic AoE2:DE RMS object families (e.g. HERDABLE_A, HUNTABLE_SMALL_A, LURABLE_A)
    if symbol.startswith(("HERDABLE", "HERDCHICKEN")):
        return ObjectKind.SHEEP
    if symbol.startswith(("HUNTABLE", "HUNTCHICKEN")):
        return ObjectKind.DEER
    if symbol.startswith(("LUREABLE", "LURABLE")):
        return ObjectKind.BOAR
    if symbol.startswith("PREDATOR"):
        return ObjectKind.WOLF
    if symbol.startswith("STRAGGLER"):
        return ObjectKind.STRAGGLER_TREE
    if symbol.startswith("NERITIC"):
        return ObjectKind.FISH
    if "TREE" in symbol:
        return ObjectKind.STRAGGLER_TREE
    if "FISH" in symbol:
        return ObjectKind.FISH
    if "WALL" in symbol:
        return ObjectKind.PALISADE_WALL if "PALISADE" in symbol else ObjectKind.STONE_WALL
    if "TOWER" in symbol:
        return ObjectKind.WATCH_TOWER
    if "BUSH" in symbol or "FORAGE" in symbol:
        return ObjectKind.FORAGE
    return None


def resolve_object(token: str, consts: dict[str, str] | None = None) -> ObjectKind | None:
    """Resolve an object token (name, const alias, or numeric ID) to ObjectKind."""
    raw = token.strip().upper()
    cleaned = consts[raw].strip().upper() if (consts and raw in consts) else raw
    resolved = _resolve_object_symbol(cleaned)
    if resolved is not None:
        return resolved
    if cleaned != raw:
        return _resolve_object_symbol(raw)
    return None


# Virtual built-in includes for standard AoE2:DE #include_drs files
VIRTUAL_INCLUDES: dict[str, str] = {
    "random_map.def": "",
    "defend_wonder.inc": "",
    "includes/defend_wonder.inc": "",
    "generatingobjects.inc": """
create_object TOWN_CENTER
{
  set_place_for_every_player
  min_distance_to_players 0
  max_distance_to_players 0
}
create_object VILLAGER
{
  set_place_for_every_player
  min_distance_to_players 4
  max_distance_to_players 6
}
create_object SCOUT
{
  number_of_objects 1
  set_place_for_every_player
  min_distance_to_players 6
  max_distance_to_players 9
}
create_object SHEEP
{
  number_of_objects 4
  set_loose_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 7
  max_distance_to_players 10
}
create_object FORAGE
{
  number_of_objects 6
  group_placement_radius 3
  set_tight_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 10
  max_distance_to_players 14
}
create_object GOLD
{
  number_of_objects 7
  group_placement_radius 3
  set_tight_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 12
  max_distance_to_players 16
}
create_object GOLD
{
  number_of_objects 4
  number_of_groups 2
  group_placement_radius 3
  set_tight_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 18
  max_distance_to_players 26
}
create_object STONE
{
  number_of_objects 5
  group_placement_radius 3
  set_tight_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 14
  max_distance_to_players 19
}
create_object BOAR
{
  number_of_objects 2
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 14
  max_distance_to_players 20
}
create_object DEER
{
  number_of_objects 4
  group_placement_radius 3
  set_loose_grouping
  set_gaia_object_only
  set_place_for_every_player
  min_distance_to_players 16
  max_distance_to_players 24
}
create_object RELIC
{
  number_of_objects 5
  min_distance_to_players 25
  temp_min_distance_group_placement 20
}
""",
    "f_seasons.inc": """
#const LAYER_A 0
#const LAYER_B 12
#const LAYER_C 9
#const LAYER_E 6
#const LAYER_F 5
#const WOODIES 10
#const WOODIES_B 19
#const WOODIES_C 10
#const VODA 1
#const KERICEK 59
#const MELKARYBA 69
#const STRAGGLER 349
""",
}
