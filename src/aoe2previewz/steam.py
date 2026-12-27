"""Auto-discovery of Age of Empires II: Definitive Edition Steam installs and maps."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from aoe2previewz.models import DiscoveredMap

# Official Real World Map stems in AoE2:DE
_REAL_WORLD_KEYWORDS = {
    "iberia",
    "britain",
    "mideast",
    "texas",
    "italy",
    "caribbean",
    "france",
    "jutland",
    "nippon",
    "byzantium",
    "bohemia",
    "earth",
    "amazon",
    "madagascar",
    "west_africa",
    "westafrica",
    "horn_of_africa",
    "india",
    "indochina",
    "indonesia",
    "strait_of_malacca",
    "philippines",
    "antarctica",
    "aral_sea",
    "aralsea",
    "black_sea",
    "caucasus",
    "siberia",
    "spain",
}

# Candidate relative paths inside an AoE2DE install root where official .rms/.rms2 scripts live
_RMS_SUBDIRS = [
    Path("AgeOfEmpires2Data/resources/_common/drs/gamedata_x2"),
    Path("AgeOfEmpires2Data/resources/_common/random-map-scripts"),
    Path("resources/_common/drs/gamedata_x2"),
    Path("resources/_common/random-map-scripts"),
]

# Candidate relative paths inside a mod package where .rms/.rms2 scripts live
_MOD_RMS_SUBDIRS = [
    Path("resources/_common/random-map-scripts"),
    Path("resources/_common/drs/gamedata_x2"),
]

_VDF_PATH_RE = re.compile(r'"path"\s+"([^"]+)"', re.IGNORECASE)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_MOD_ID_PREFIX_RE = re.compile(r"^\d+_")


def slugify_map_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "map"


def pretty_map_name(stem: str) -> str:
    """Convert AoE2:DE RMS filenames into clean display titles."""
    cleaned = re.sub(
        r"^(real_world_|special_map_|rm_|rw_|ew_|dm_|br_)",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    # Split camelCase (e.g. FrigidLake -> Frigid Lake, TeamMoats -> Team Moats)
    cleaned = _CAMEL_BOUNDARY_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("_", " ").replace("-", " ").strip()
    words = cleaned.split()
    out: list[str] = []
    for w in words:
        if w.upper() in {"CTR", "EW", "DM", "BR", "II", "III"}:
            out.append(w.upper() if w.upper() != "CTR" else "CtR")
        elif w.isupper() and len(w) <= 3:
            out.append(w)
        else:
            out.append(w.capitalize())
    return " ".join(out) or stem


def sample_maps_dir() -> Path:
    """Locate the built-in sample maps directory."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidate = repo_root / "fixtures" / "sample_maps"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "fixtures" / "sample_maps"


def _candidate_aoe2de_roots(extra_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return candidate AoE2DE install root directories on macOS (and env overrides)."""
    if extra_dir is not None:
        return [(extra_dir.expanduser(), "custom")]

    candidates: list[tuple[Path, str]] = []
    home = Path.home()

    env_dir = os.environ.get("AOE2DE_DIR")
    if env_dir:
        candidates.append((Path(env_dir).expanduser(), "env"))

    # Standard macOS Steam library
    steam_root = home / "Library" / "Application Support" / "Steam"
    candidates.append((steam_root / "steamapps" / "common" / "AoE2DE", "steam"))

    # Parse libraryfolders.vdf for secondary Steam libraries
    vdf = steam_root / "steamapps" / "libraryfolders.vdf"
    if vdf.is_file():
        try:
            text = vdf.read_text(encoding="utf-8", errors="replace")
            for match in _VDF_PATH_RE.findall(text):
                lib_path = Path(match.replace("\\\\", "/"))
                candidates.append((lib_path / "steamapps" / "common" / "AoE2DE", "steam-library"))
        except OSError:
            pass

    # CrossOver bottles on macOS
    crossover_bottles = home / "Library" / "Application Support" / "CrossOver" / "Bottles"
    if crossover_bottles.is_dir():
        for bottle in sorted(crossover_bottles.iterdir()):
            candidates.append(
                (
                    bottle / "drive_c" / "Program Files (x86)" / "Steam" / "steamapps" / "common" / "AoE2DE",
                    f"crossover:{bottle.name}",
                )
            )

    # Whisky bottles on macOS
    whisky_bottles = home / "Library" / "Containers" / "com.isaacmarovitz.Whisky" / "Bottles"
    if whisky_bottles.is_dir():
        for bottle in sorted(whisky_bottles.iterdir()):
            candidates.append(
                (
                    bottle / "drive_c" / "Program Files (x86)" / "Steam" / "steamapps" / "common" / "AoE2DE",
                    f"whisky:{bottle.name}",
                )
            )

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[tuple[Path, str]] = []
    for path, label in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved not in seen:
            seen.add(resolved)
            unique.append((path, label))
    return unique


def _rms_dirs_for_root(root: Path) -> list[Path]:
    """Find all RMS script directories inside a given AoE2:DE root."""
    found: list[Path] = []
    for rel in _RMS_SUBDIRS:
        cand = root / rel
        if cand.is_dir():
            found.append(cand)
    if not found and (any(root.glob("*.rms")) or any(root.glob("*.rms2"))):
        found.append(root)
    return found


def find_aoe2de_installs(extra_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return all existing AoE2:DE installation directories found on disk."""
    found: list[tuple[Path, str]] = []
    for root, label in _candidate_aoe2de_roots(extra_dir):
        if root.is_dir() and _rms_dirs_for_root(root):
            found.append((root, label))
    return found


def get_include_dirs(extra_dir: Path | None = None) -> list[Path]:
    """Return directories to search for `#include_drs` / `#include` files."""
    dirs: list[Path] = []
    for root, _ in find_aoe2de_installs(extra_dir):
        for rel in [
            Path("AgeOfEmpires2Data/resources/_common/drs/gamedata_x2"),
            Path("AgeOfEmpires2Data/resources/_common/random-map-scripts"),
            Path("resources/_common/drs/gamedata_x2"),
            Path("resources/_common/random-map-scripts"),
            Path("resources/_common/drs/gamedata_x1"),
        ]:
            cand = root / rel
            if cand.is_dir() and cand not in dirs:
                dirs.append(cand)
    return dirs


def is_sample_map(map_path: Path) -> bool:
    """True if `map_path` is one of the built-in clean-room sample scripts."""
    try:
        return map_path.resolve().is_relative_to(sample_maps_dir().resolve())
    except OSError:
        return False


def _mod_display_name(mod_dir: Path) -> str:
    """Resolve a mod's display name from `info.json` Title, falling back to folder name."""
    info_path = mod_dir / "info.json"
    if info_path.is_file():
        try:
            data = json.loads(info_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                title = data.get("Title")
                if isinstance(title, str) and title.strip():
                    return title.strip()
        except (OSError, json.JSONDecodeError):
            pass
    return _MOD_ID_PREFIX_RE.sub("", mod_dir.name).strip() or mod_dir.name


def _candidate_mod_profile_roots(
    steam_dir: Path | None = None,
    mods_dir: Path | None = None,
) -> list[Path]:
    """Return candidate AoE2:DE user profile/mod root directories."""
    if mods_dir is not None:
        return [mods_dir.expanduser()]
    if steam_dir is not None:
        return [steam_dir.expanduser()]

    candidates: list[Path] = []
    home = Path.home()

    env_mods = os.environ.get("AOE2DE_MODS_DIR")
    if env_mods:
        candidates.append(Path(env_mods).expanduser())

    # macOS native (Feral Interactive) user data path
    candidates.append(
        home
        / "Library"
        / "Application Support"
        / "Feral Interactive"
        / "Age Of Empires II"
        / "VFS"
        / "User"
        / "Games"
        / "Age of Empires 2 DE"
    )

    # Generic ~/Games path
    candidates.append(home / "Games" / "Age of Empires 2 DE")

    # CrossOver bottles on macOS
    crossover_bottles = home / "Library" / "Application Support" / "CrossOver" / "Bottles"
    if crossover_bottles.is_dir():
        for bottle in sorted(crossover_bottles.iterdir()):
            users_dir = bottle / "drive_c" / "users"
            if users_dir.is_dir():
                for user in sorted(users_dir.iterdir()):
                    if user.is_dir():
                        candidates.append(user / "Games" / "Age of Empires 2 DE")

    # Whisky bottles on macOS
    whisky_bottles = home / "Library" / "Containers" / "com.isaacmarovitz.Whisky" / "Bottles"
    if whisky_bottles.is_dir():
        for bottle in sorted(whisky_bottles.iterdir()):
            users_dir = bottle / "drive_c" / "users"
            if users_dir.is_dir():
                for user in sorted(users_dir.iterdir()):
                    if user.is_dir():
                        candidates.append(user / "Games" / "Age of Empires 2 DE")

    # Linux / Proton compatdata (AppID 813780)
    linux_steam = home / ".local" / "share" / "Steam"
    candidates.append(
        linux_steam
        / "steamapps"
        / "compatdata"
        / "813780"
        / "pfx"
        / "drive_c"
        / "users"
        / "steamuser"
        / "Games"
        / "Age of Empires 2 DE"
    )
    linux_vdf = linux_steam / "steamapps" / "libraryfolders.vdf"
    if linux_vdf.is_file():
        try:
            text = linux_vdf.read_text(encoding="utf-8", errors="replace")
            for match in _VDF_PATH_RE.findall(text):
                lib_path = Path(match.replace("\\\\", "/"))
                candidates.append(
                    lib_path
                    / "steamapps"
                    / "compatdata"
                    / "813780"
                    / "pfx"
                    / "drive_c"
                    / "users"
                    / "steamuser"
                    / "Games"
                    / "Age of Empires 2 DE"
                )
        except OSError:
            pass

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _mod_rms_dirs_for_package(mod_dir: Path) -> list[Path]:
    """Return RMS directories inside a single subscribed or local mod folder."""
    found: list[Path] = []
    for rel in _MOD_RMS_SUBDIRS:
        cand = mod_dir / rel
        if cand.is_dir():
            found.append(cand)
    if not found and (any(mod_dir.glob("*.rms")) or any(mod_dir.glob("*.rms2"))):
        found.append(mod_dir)
    return found


def _iter_mod_rms_sources(root: Path) -> list[tuple[Path, str, bool]]:
    """Return `(rms_dir, source_name, recursive)` entries found under a profile/mod root."""
    if not root.is_dir():
        return []

    mods_roots: list[Path] = []
    extra_local_dirs: list[tuple[Path, str, bool]] = []

    if root.name.lower() == "mods":
        mods_roots.append(root)
    if (root / "mods").is_dir():
        mods_roots.append(root / "mods")
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if (child / "mods").is_dir():
            mods_roots.append(child / "mods")
        profile_rms = child / "resources" / "_common" / "random-map-scripts"
        if profile_rms.is_dir():
            extra_local_dirs.append((profile_rms, "local", True))

    seen_mods: set[Path] = set()
    sources: list[tuple[Path, str, bool]] = []
    for mods_root in mods_roots:
        try:
            resolved = mods_root.resolve()
        except OSError:
            resolved = mods_root
        if resolved in seen_mods:
            continue
        seen_mods.add(resolved)

        subscribed = mods_root / "subscribed"
        if subscribed.is_dir():
            for mod_dir in sorted(subscribed.iterdir(), key=lambda p: p.name.lower()):
                if not mod_dir.is_dir():
                    continue
                source = _mod_display_name(mod_dir)
                for rms_dir in _mod_rms_dirs_for_package(mod_dir):
                    sources.append((rms_dir, source, True))

        local = mods_root / "local"
        if local.is_dir():
            if any(
                p.is_file() and p.suffix.lower() in {".rms", ".rms2"}
                for p in local.iterdir()
            ):
                sources.append((local, "local", False))
            for mod_dir in sorted(local.iterdir(), key=lambda p: p.name.lower()):
                if not mod_dir.is_dir():
                    continue
                source = _mod_display_name(mod_dir)
                for rms_dir in _mod_rms_dirs_for_package(mod_dir):
                    sources.append((rms_dir, source, True))

    sources.extend(extra_local_dirs)
    return sources


def include_dirs_for_map(map_path: Path, steam_dir: Path | None = None) -> list[Path]:
    """Return the include directories a given map should be parsed with.

    Built-in sample maps are written against the clean-room stand-ins in
    `VIRTUAL_INCLUDES`, so they get no Steam include dirs. Otherwise the real
    `GeneratingObjects.inc` (which relies on `GNR_*` defines that only official
    maps set) would shadow the stand-in and strip the samples of resources.
    Official and custom maps keep using the real Steam include files, with
    mod-local directories checked first.
    """
    if is_sample_map(map_path):
        return []
    dirs: list[Path] = []
    for local_dir in (map_path.parent, map_path.parent.parent / "drs" / "gamedata_x2"):
        if local_dir.is_dir() and local_dir not in dirs:
            dirs.append(local_dir)
    for steam_inc in get_include_dirs(steam_dir):
        if steam_inc not in dirs:
            dirs.append(steam_inc)
    return dirs


def discover_maps(
    *,
    steam_dir: Path | None = None,
    mods_dir: Path | None = None,
    include_samples: bool = True,
) -> list[DiscoveredMap]:
    """Discover all available AoE2:DE `.rms`/`.rms2` maps from Steam installs, mods, and samples."""
    discovered: list[DiscoveredMap] = []
    seen_ids: set[str] = set()

    def _add_dir(
        directory: Path,
        source: str,
        default_category: str,
        *,
        recursive: bool = False,
        disambiguate_collisions: bool = False,
    ) -> None:
        if not directory.is_dir():
            return
        if recursive:
            files = sorted(
                [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".rms", ".rms2"}],
                key=lambda p: str(p.relative_to(directory)).lower(),
            )
        else:
            files = sorted(
                [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".rms", ".rms2"}],
                key=lambda p: p.name.lower(),
            )
        for path in files:
            low_stem = path.stem.lower()
            if low_stem.endswith("_inc") or low_stem.startswith("include"):
                continue
            name = pretty_map_name(path.stem)
            slug = slugify_map_name(name)
            if slug in seen_ids:
                if not disambiguate_collisions:
                    continue
                base_slug = f"{slug}-{slugify_map_name(source)}"
                candidate_slug = base_slug
                suffix_n = 2
                while candidate_slug in seen_ids:
                    candidate_slug = f"{base_slug}-{suffix_n}"
                    suffix_n += 1
                slug = candidate_slug
            seen_ids.add(slug)

            category = default_category
            if default_category == "official":
                norm = low_stem.replace("-", "_")
                if norm.startswith("real_world_") or norm.startswith("rw_") or any(
                    k in norm for k in _REAL_WORLD_KEYWORDS
                ):
                    category = "real_world"
                elif norm.startswith("special_map_") or norm.startswith("ctr "):
                    category = "special"
                elif norm.startswith("br_"):
                    category = "battle_royale"

            discovered.append(
                DiscoveredMap(
                    id=slug,
                    name=name,
                    path=path,
                    category=category,  # type: ignore[arg-type]
                    source=source,
                    extension=path.suffix.lower(),
                )
            )

    # 1. Steam / CrossOver / Whisky / custom AoE2:DE installs (highest priority!)
    for root, label in find_aoe2de_installs(steam_dir):
        rms_dirs = _rms_dirs_for_root(root)
        for rms_dir in rms_dirs:
            cat = "official" if rms_dir != root else "custom"
            _add_dir(rms_dir, source=label, default_category=cat)

    # 2. Subscribed Steam Workshop & local custom mod maps
    for profile_root in _candidate_mod_profile_roots(steam_dir=steam_dir, mods_dir=mods_dir):
        for rms_dir, source, recursive in _iter_mod_rms_sources(profile_root):
            _add_dir(
                rms_dir,
                source=source,
                default_category="custom",
                recursive=recursive,
                disambiguate_collisions=True,
            )

    # 3. Built-in sample maps (fallback for maps not already discovered from Steam)
    if include_samples:
        _add_dir(sample_maps_dir(), source="built-in", default_category="sample")

    discovered.sort(key=lambda m: (m.category != "official", m.name.lower()))
    return discovered


def resolve_map_query(
    query: str,
    *,
    steam_dir: Path | None = None,
) -> DiscoveredMap:
    """Resolve a map name, slug, or direct file path to a DiscoveredMap."""
    direct = Path(query).expanduser()
    if direct.is_file():
        name = pretty_map_name(direct.stem)
        return DiscoveredMap(
            id=slugify_map_name(name),
            name=name,
            path=direct.resolve(),
            category="custom",
            source="file",
            extension=direct.suffix.lower(),
        )

    maps = discover_maps(steam_dir=steam_dir, include_samples=True)
    target_slug = slugify_map_name(query)
    q_low = query.lower().strip()

    for m in maps:
        if m.id == target_slug or m.name.lower() == q_low:
            return m

    for m in maps:
        if q_low in m.name.lower() or target_slug in m.id:
            return m

    available = ", ".join(m.id for m in maps[:10])
    raise FileNotFoundError(f"Map '{query}' not found. Available maps include: {available}")
