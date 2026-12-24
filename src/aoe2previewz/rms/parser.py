"""Preprocessor and AST parser for AoE2:DE Random Map Scripts (.rms / .rms2)."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from aoe2previewz.models import MapSize
from aoe2previewz.rms.constants import VIRTUAL_INCLUDES

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_RND_RE = re.compile(r"\brnd\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", re.IGNORECASE)


def _eval_num_tokens(tokens: list[str]) -> float | None:
    """Safely evaluate a numeric arithmetic expression from tokens (no eval)."""
    if not tokens:
        return None
    pos = 0
    n = len(tokens)

    def _parse_expr() -> float | None:
        nonlocal pos
        val = _parse_term()
        if val is None:
            return None
        while pos < n and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = _parse_term()
            if rhs is None:
                return None
            val = val + rhs if op == "+" else val - rhs
        return val

    def _parse_term() -> float | None:
        nonlocal pos
        val = _parse_factor()
        if val is None:
            return None
        while pos < n and tokens[pos] in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = _parse_factor()
            if rhs is None:
                return None
            if op == "*":
                val = val * rhs
            else:
                if abs(rhs) < 1e-12:
                    return None
                val = val / rhs
        return val

    def _parse_factor() -> float | None:
        nonlocal pos
        if pos >= n:
            return None
        tok = tokens[pos]
        if tok == "+":
            pos += 1
            return _parse_factor()
        if tok == "-":
            pos += 1
            sub = _parse_factor()
            return None if sub is None else -sub
        if tok == "(":
            pos += 1
            val = _parse_expr()
            if val is None or pos >= n or tokens[pos] != ")":
                return None
            pos += 1
            return val
        try:
            pos += 1
            return float(tok)
        except ValueError:
            return None

    result = _parse_expr()
    if result is None or pos != n:
        return None
    return result


def _eval_int_tokens(tokens: list[str]) -> int | None:
    """Safely evaluate an integer arithmetic expression from tokens (no eval)."""
    result = _eval_num_tokens(tokens)
    return None if result is None else int(result)


_BLOCK_ATTR_KEYWORDS: frozenset[str] = frozenset(
    {
        # Land generation
        "terrain_type",
        "land_percent",
        "number_of_tiles",
        "base_size",
        "base_elevation",
        "base_layer",
        "left_border",
        "right_border",
        "top_border",
        "bottom_border",
        "border_fuzziness",
        "clumping_factor",
        "circle_radius",
        "circle_placement",
        "land_position",
        "land_id",
        "zone",
        "other_zone_avoidance_distance",
        "min_placement_distance",
        "set_zone_randomly",
        "set_zone_by_team",
        "set_circular_base",
        "set_circular_randomization",
        "assign_to",
        "assign_to_player",
        # Terrain & elevation generation
        "base_terrain",
        "number_of_clumps",
        "set_scale_by_size",
        "set_scale_by_groups",
        "set_avoid_player_start_areas",
        "set_flat_terrain_only",
        "height_limits",
        "spacing",
        "spacing_to_other_terrain_types",
        "spacing_to_specific_terrain",
        "terrain_mask",
        "beach_terrain",
        "enable_balanced_elevation",
        "enable_waves",
        # Connection generation
        "default_terrain_replacement",
        "replace_terrain",
        "terrain_cost",
        "terrain_size",
        # Object generation
        "number_of_objects",
        "number_of_groups",
        "group_variance",
        "group_placement_radius",
        "set_tight_grouping",
        "set_loose_grouping",
        "set_gaia_object_only",
        "set_gaia_unconvertible",
        "set_place_for_every_player",
        "set_place_for_every_neutral",
        "set_place_for_every_enemy",
        "set_scaling_to_map_size",
        "set_scaling_to_player_number",
        "min_distance_to_players",
        "max_distance_to_players",
        "temp_min_distance_group_placement",
        "min_distance_group_placement",
        "min_distance_to_map_edge",
        "max_distance_to_other_zones",
        "min_distance_to_other_zones",
        "avoid_forest_zone",
        "avoid_cliff_zone",
        "avoid_actor_area",
        "avoid_all_actor_areas",
        "actor_area",
        "actor_area_radius",
        "actor_area_to_place_in",
        "place_on_specific_land_id",
        "place_on_forest_zone",
        "terrain_to_place_on",
        "layer_to_place_on",
        "force_placement",
        "find_closest",
        "find_closest_to_map_center",
        "find_closest_to_map_edge",
        "resource_delta",
        "second_object",
        "add_object",
        "set_circular_placement",
        "require_path",
        "set_loose",
        "generate_for_first_land_only",
        "ignore_terrain_restrictions",
        "enable_tile_shuffling",
    }
)


@dataclass
class CommandBlock:
    """A braced RMS block such as `create_terrain FOREST { ... }`."""

    command: str
    arg: str | None = None
    attrs: dict[str, list[str]] = field(default_factory=dict)
    multi_attrs: list[tuple[str, list[str]]] = field(default_factory=list)

    def get_str(self, key: str, default: str | None = None) -> str | None:
        vals = self.attrs.get(key.lower())
        if not vals:
            return default
        return vals[0]

    def get_int(self, key: str, default: int = 0) -> int:
        vals = self.attrs.get(key.lower())
        if not vals:
            return default
        if len(vals) > 1 or vals[0] == "(":
            evaluated = _eval_int_tokens(vals)
            if evaluated is not None:
                return evaluated
        try:
            return int(float(vals[0]))
        except ValueError:
            return default

    def get_ints(self, key: str) -> list[int]:
        vals = self.attrs.get(key.lower(), [])
        result: list[int] = []
        i = 0
        while i < len(vals):
            if vals[i] == "(":
                depth = 0
                j = i
                while j < len(vals):
                    if vals[j] == "(":
                        depth += 1
                    elif vals[j] == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
                evaluated = _eval_int_tokens(vals[i:j])
                if evaluated is not None:
                    result.append(evaluated)
                i = j
                continue
            try:
                result.append(int(float(vals[i])))
            except ValueError:
                pass
            i += 1
        return result

    def has_flag(self, key: str) -> bool:
        return key.lower() in self.attrs


@dataclass
class RMSScript:
    """Parsed representation of a preprocessed RMS file."""

    name: str
    consts: dict[str, str] = field(default_factory=dict)
    defines: set[str] = field(default_factory=set)
    player_setup: list[tuple[str, list[str]]] = field(default_factory=list)
    base_terrain: str = "GRASS"
    land_blocks: list[CommandBlock] = field(default_factory=list)
    elevation_blocks: list[CommandBlock] = field(default_factory=list)
    cliff_attrs: dict[str, list[str]] = field(default_factory=dict)
    terrain_blocks: list[CommandBlock] = field(default_factory=list)
    connection_blocks: list[CommandBlock] = field(default_factory=list)
    object_blocks: list[CommandBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _strip_comments(text: str) -> str:
    text = _BLOCK_COMMENT_RE.sub(" ", text)
    text = _LINE_COMMENT_RE.sub("", text)
    return text


def _resolve_ci_path(base: Path, parts: tuple[str, ...]) -> Path | None:
    """Resolve a relative subpath case-insensitively beneath `base`."""
    cur = base
    for part in parts:
        if not cur.is_dir():
            return None
        direct = cur / part
        if direct.exists():
            cur = direct
            continue
        lower = part.lower()
        match = next((child for child in cur.iterdir() if child.name.lower() == lower), None)
        if match is None:
            return None
        cur = match
    return cur if cur.is_file() else None


def _load_include(
    filename: str,
    include_dirs: list[Path],
    warnings: list[str],
) -> str:
    cleaned = filename.strip().strip('"').strip("'").replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    rel_parts = tuple(p for p in cleaned.split("/") if p)
    basename = Path(cleaned).name

    for directory in include_dirs:
        if not directory.is_dir():
            continue
        candidate = directory / cleaned
        if candidate.is_file():
            try:
                return candidate.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        if rel_parts:
            ci_match = _resolve_ci_path(directory, rel_parts)
            if ci_match is not None:
                try:
                    return ci_match.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
        if basename and len(rel_parts) > 1:
            for alt_parts in ((basename,), ("includes", basename)):
                alt_match = _resolve_ci_path(directory, alt_parts)
                if alt_match is not None:
                    try:
                        return alt_match.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        pass

    virtual = VIRTUAL_INCLUDES.get(cleaned.lower())
    if virtual is None and basename:
        virtual = VIRTUAL_INCLUDES.get(basename.lower())
    if virtual is not None:
        return virtual

    warnings.append(f"Include not found (skipped): {cleaned}")
    return ""


def _preprocess_lines(
    text: str,
    rng: random.Random,
    defines: set[str],
    consts: dict[str, str],
    include_dirs: list[Path],
    warnings: list[str],
    depth: int = 0,
) -> list[str]:
    """Evaluate #include, #define, #const, if/elseif/else/endif, and start_random."""
    if depth > 12:
        warnings.append("Max include recursion depth reached")
        return []

    cleaned = _strip_comments(text)
    raw_lines = cleaned.splitlines()
    out: list[str] = []

    # Stack of active states for `if` blocks: [parent_active, branch_taken, current_active]
    if_stack: list[list[bool]] = []
    # Stack of `start_random` blocks: [roll (0..99), cumulative_pct, branch_taken, current_active]
    rand_stack: list[list[int | bool]] = []

    def is_active() -> bool:
        for state in if_stack:
            if not state[2]:
                return False
        for state in rand_stack:
            if not state[3]:
                return False
        return True

    def _split_inline_conditional(tokens: list[str]) -> list[str]:
        """Split a single-line `if COND ... else ... endif` into separate statements."""
        stmts: list[str] = [f"{tokens[0]} {tokens[1]}"]
        buf: list[str] = []
        i = 2
        while i < len(tokens):
            low = tokens[i].lower()
            if low in ("else", "endif"):
                if buf:
                    stmts.append(" ".join(buf))
                    buf.clear()
                stmts.append(low)
                i += 1
            elif low == "elseif" and i + 1 < len(tokens):
                if buf:
                    stmts.append(" ".join(buf))
                    buf.clear()
                stmts.append(f"elseif {tokens[i + 1]}")
                i += 2
            else:
                buf.append(tokens[i])
                i += 1
        if buf:
            stmts.append(" ".join(buf))
        return stmts

    def _process_line(raw_line: str) -> None:
        line = raw_line.strip()
        if not line:
            return

        parts = line.split()
        head = parts[0].lower()

        # Single-line conditional (`if COND a else b endif`)
        if head in ("if", "elseif") and len(parts) > 2:
            tail_low = {p.lower() for p in parts[2:]}
            if tail_low & {"elseif", "else", "endif"}:
                for sub_line in _split_inline_conditional(parts):
                    _process_line(sub_line)
                return

        # Conditional blocks
        if head == "if" and len(parts) >= 2:
            parent_active = is_active()
            cond = parts[1].upper() in defines
            active = parent_active and cond
            if_stack.append([parent_active, cond, active])
            return
        if head == "elseif" and len(parts) >= 2 and if_stack:
            state = if_stack[-1]
            if state[0] and not state[1]:
                cond = parts[1].upper() in defines
                state[1] = cond
                state[2] = cond
            else:
                state[2] = False
            return
        if head == "else" and if_stack:
            state = if_stack[-1]
            if state[0] and not state[1]:
                state[1] = True
                state[2] = True
            else:
                state[2] = False
            return
        if head == "endif" and if_stack:
            if_stack.pop()
            return

        # Random blocks
        if head == "start_random":
            parent_active = is_active()
            roll = rng.randint(0, 99)
            rand_stack.append([roll, 0, False, False, parent_active])
            return
        if head == "percent_chance" and len(parts) >= 2 and rand_stack:
            state = rand_stack[-1]
            parent_active = bool(state[4])
            try:
                pct = int(parts[1])
            except ValueError:
                pct = 0
            roll = int(state[0])
            cum = int(state[1])
            already_taken = bool(state[2])
            if parent_active and not already_taken and roll < cum + pct:
                state[2] = True
                state[3] = True
            else:
                state[3] = False
            state[1] = cum + pct
            if len(parts) > 2:
                _process_line(" ".join(parts[2:]))
            return
        if head == "end_random" and rand_stack:
            rand_stack.pop()
            return

        if not is_active():
            return

        # Evaluate inline rnd(a, b) only on active lines
        if "rnd(" in line.lower():
            def _eval_rnd(match: re.Match[str]) -> str:
                lo, hi = int(match.group(1)), int(match.group(2))
                if lo > hi:
                    lo, hi = hi, lo
                return str(rng.randint(lo, hi))

            line = _RND_RE.sub(_eval_rnd, line)
            parts = line.split()
            head = parts[0].lower()

        # Preprocessor directives
        if head == "#define" and len(parts) >= 2:
            defines.add(parts[1].upper())
            return
        if head == "#const" and len(parts) >= 3:
            name = parts[1].upper()
            expr_str = " ".join(parts[2:])
            if len(parts) == 3 and not any(ch in parts[2] for ch in ("(", ")", "+", "*", "/")):
                val = parts[2].upper()
                consts[name] = consts.get(val, val)
            else:
                expanded: list[str] = []
                for tok in _tokenize_line(expr_str):
                    expanded.extend(_expand_const_tokens(tok, consts))
                num = _eval_num_tokens(expanded)
                if num is not None:
                    if abs(num - round(num)) < 1e-6:
                        consts[name] = str(int(round(num)))
                    else:
                        consts[name] = f"{num:.6g}"
                else:
                    consts[name] = " ".join(expanded)
            return
        if head in ("#include", "#include_drs") and len(parts) >= 2:
            inc_text = _load_include(parts[1], include_dirs, warnings)
            if inc_text:
                out.extend(
                    _preprocess_lines(
                        inc_text,
                        rng,
                        defines,
                        consts,
                        include_dirs,
                        warnings,
                        depth + 1,
                    )
                )
            return

        out.append(line)

    for raw_line in raw_lines:
        _process_line(raw_line)

    return out


def _tokenize_line(line: str) -> list[str]:
    """Split a line while keeping `{`, `}`, `(`, `)`, `+`, `*`, `/` as separate tokens."""
    spaced = line
    for ch in ("{", "}", "(", ")", "+", "*", "/"):
        spaced = spaced.replace(ch, f" {ch} ")
    return spaced.split()


def _expand_const_tokens(token: str, consts: dict[str, str]) -> list[str]:
    """Substitute `#const` aliases and tokenize any compound/parenthesized result."""
    val = consts.get(token.upper())
    if val is None:
        return [token]
    if any(ch in val for ch in ("(", ")", "+", "*", "/", " ")):
        out: list[str] = []
        for part in _tokenize_line(val):
            sub = consts.get(part.upper(), part)
            out.append(sub)
        return out
    return [val]


def parse_rms_text(
    text: str,
    name: str = "Untitled",
    *,
    seed: int = 42,
    map_size: MapSize = MapSize.MEDIUM,
    players: int = 4,
    include_dirs: list[Path] | None = None,
) -> RMSScript:
    """Preprocess and parse an RMS script string into an RMSScript AST."""
    rng = random.Random(seed)
    mapsize_define = {
        MapSize.TINY: "MAPSIZE_TINY",
        MapSize.SMALL: "MAPSIZE_SMALL",
        MapSize.MEDIUM: "MAPSIZE_MEDIUM",
        MapSize.NORMAL: "MAPSIZE_NORMAL",
        MapSize.LARGE: "MAPSIZE_LARGE",
        MapSize.GIANT: "MAPSIZE_HUGE",
    }[map_size]
    defines: set[str] = {
        map_size.rms_define,
        mapsize_define,
        f"{players}_PLAYER_GAME",
        "DE_AVAILABLE",
        "FIXED_POSITIONS",
    }
    if players >= 2:
        t1 = (players + 1) // 2
        t2 = players - t1
        defines.update(
            {
                "2_TEAM_GAME",
                f"TEAM1_SIZE{t1}",
                f"TEAM2_SIZE{t2}",
                "TEAM_POSITIONS",
            }
        )
    consts: dict[str, str] = {}
    warnings: list[str] = []
    dirs = include_dirs or []

    lines = _preprocess_lines(text, rng, defines, consts, dirs, warnings)

    script = RMSScript(name=name, consts=consts, defines=defines, warnings=warnings)
    section: str | None = None
    current_block: CommandBlock | None = None
    pending_cmd: tuple[str, str | None] | None = None

    block_commands = {
        "create_player_lands",
        "create_land",
        "create_elevation",
        "create_terrain",
        "create_connect_all_players_land",
        "create_connect_teams_lands",
        "create_connect_all_lands",
        "create_connect_to_nonplayer_land",
        "create_connect_land_zones",
        "create_connect_same_land_zones",
        "create_object",
        "create_object_group",
    }

    def _append_block(blk: CommandBlock) -> None:
        if section == "LAND_GENERATION":
            script.land_blocks.append(blk)
        elif section == "ELEVATION_GENERATION":
            script.elevation_blocks.append(blk)
        elif section == "TERRAIN_GENERATION":
            script.terrain_blocks.append(blk)
        elif section == "CONNECTION_GENERATION":
            script.connection_blocks.append(blk)
        elif section == "OBJECTS_GENERATION":
            script.object_blocks.append(blk)

    for line in lines:
        tokens = _tokenize_line(line)
        if not tokens:
            continue

        # Check section header like <LAND_GENERATION>
        if tokens[0].startswith("<") and tokens[0].endswith(">"):
            section = tokens[0][1:-1].upper()
            current_block = None
            pending_cmd = None
            continue

        # Handle inline `{` or `}`
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            low = tok.lower()

            if tok == "{":
                if pending_cmd is not None:
                    current_block = CommandBlock(command=pending_cmd[0], arg=pending_cmd[1])
                    pending_cmd = None
                elif current_block is None:
                    current_block = CommandBlock(command="unknown")
                idx += 1
                continue

            if tok == "}":
                if current_block is not None:
                    _append_block(current_block)
                    current_block = None
                idx += 1
                continue

            # If we are inside a block, consume tokens for this attribute, splitting
            # single-line multi-attribute blocks when another keyword appears at paren_depth 0.
            # Skip splitting on user-defined `#const` names (e.g. `#const BASE_TERRAIN 14`).
            if current_block is not None:
                end = idx + 1
                paren_depth = 0
                raw_vals: list[str] = []
                while end < len(tokens) and tokens[end] not in ("{", "}"):
                    t = tokens[end]
                    if t == "(":
                        paren_depth += 1
                    elif t == ")" and paren_depth > 0:
                        paren_depth -= 1
                    elif paren_depth == 0 and t.lower() in _BLOCK_ATTR_KEYWORDS and t.upper() not in consts:
                        break
                    raw_vals.extend(_expand_const_tokens(t, consts))
                    end += 1
                key = low
                current_block.attrs[key] = raw_vals
                current_block.multi_attrs.append((key, raw_vals))
                idx = end
                continue

            # Outside a block
            if low in block_commands:
                arg: str | None = None
                if idx + 1 < len(tokens) and tokens[idx + 1] not in ("{", "}"):
                    raw_arg = tokens[idx + 1]
                    arg = consts.get(raw_arg.upper(), raw_arg)
                    idx += 2
                else:
                    idx += 1
                pending_cmd = (low, arg)
                continue

            # Top-level section directive
            end = idx + 1
            while end < len(tokens) and tokens[end] not in ("{", "}"):
                end += 1
            vals = [consts.get(v.upper(), v) for v in tokens[idx + 1 : end]]
            if section == "PLAYER_SETUP":
                script.player_setup.append((low, vals))
            elif section == "LAND_GENERATION" and low == "base_terrain" and vals:
                script.base_terrain = vals[0]
            elif section == "CLIFF_GENERATION":
                script.cliff_attrs[low] = vals
            idx = end

    return script


def parse_rms_file(
    path: Path,
    *,
    seed: int = 42,
    map_size: MapSize = MapSize.MEDIUM,
    players: int = 4,
    include_dirs: list[Path] | None = None,
) -> RMSScript:
    """Read and parse an `.rms` or `.rms2` file from disk."""
    text = path.read_text(encoding="utf-8", errors="replace")
    dirs = [path.parent]
    if include_dirs:
        dirs.extend(include_dirs)
    name = path.stem.replace("_", " ").strip()
    return parse_rms_text(
        text,
        name=name,
        seed=seed,
        map_size=map_size,
        players=players,
        include_dirs=dirs,
    )
