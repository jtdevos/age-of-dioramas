"""In-memory and disk cache for decoded AoE2:DE sprites and terrain thumbnails."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from PIL import Image

from aoe2previewz.assets.locator import (
    DEFAULT_OBJECT_FRAME,
    find_graphics_dir,
    find_terrain_dir,
    locate_object_sprite,
    locate_terrain_texture,
)
from aoe2previewz.assets.sld_reader import (
    UnsupportedSpriteFormatError,
    decode_sld_file,
    load_terrain_texture,
    render_sld_frame,
)
from aoe2previewz.models import ObjectKind, TerrainKind


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "aoe2previewz" / "sprites"


class SpriteCache:
    """Caches decoded AoE2:DE sprite PNGs & anchors in memory and on disk."""

    def __init__(
        self,
        steam_dir: Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.steam_dir = steam_dir
        self.cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()
        self._mem_sprites: dict[tuple, tuple[Image.Image, tuple[int, int]]] = {}
        self._mem_terrains: dict[tuple, Image.Image] = {}
        self._graphics_dir: Path | None | bool = False
        self._terrain_dir: Path | None | bool = False

    def is_available(self) -> bool:
        """Return True if a local AoE2:DE graphics directory is available."""
        if self._graphics_dir is False:
            self._graphics_dir = find_graphics_dir(self.steam_dir)
        return self._graphics_dir is not None

    def clear_memory_cache(self) -> None:
        """Clear in-memory decoded images without deleting disk cache files."""
        self._mem_sprites.clear()
        self._mem_terrains.clear()

    def get_object_sprite(
        self,
        kind: ObjectKind,
        *,
        player_rgb: tuple[int, int, int] | None = None,
        max_dim: int = 96,
        frame_index: int | None = None,
        include_shadow: bool = True,
    ) -> tuple[Image.Image, tuple[int, int]] | None:
        """Return `(RGBA Image, (anchor_x, anchor_y))` for `kind`, or `None` if unavailable."""
        eff_frame = DEFAULT_OBJECT_FRAME.get(kind, 0) if frame_index is None else frame_index
        key = (kind, player_rgb, max_dim, eff_frame, include_shadow)
        if key in self._mem_sprites:
            return self._mem_sprites[key]

        sprite_path = locate_object_sprite(kind, steam_dir=self.steam_dir)
        if sprite_path is None:
            return None

        try:
            mtime_ns = sprite_path.stat().st_mtime_ns
        except OSError:
            return None

        cache_stem = self._disk_key(
            f"obj|{sprite_path}|{mtime_ns}|{eff_frame}|{player_rgb}|{max_dim}|{int(include_shadow)}"
        )
        png_path = self.cache_dir / f"{cache_stem}.png"
        meta_path = self.cache_dir / f"{cache_stem}.json"

        if png_path.is_file() and meta_path.is_file():
            try:
                with Image.open(png_path) as cached_im:
                    rgba = cached_im.convert("RGBA")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                result = (rgba, (int(meta["anchor_x"]), int(meta["anchor_y"])))
                self._mem_sprites[key] = result
                return result
            except (OSError, ValueError, KeyError):
                pass

        try:
            sld = decode_sld_file(sprite_path, max_frames=eff_frame + 1)
        except (OSError, UnsupportedSpriteFormatError, ValueError):
            return None

        if not sld.frames:
            return None
        frame = sld.frames[min(eff_frame, len(sld.frames) - 1)]
        img, (ax, ay) = render_sld_frame(
            frame,
            player_rgb=player_rgb,
            include_shadow=include_shadow,
            trim=True,
        )
        if img.width == 0 or img.height == 0:
            return None

        if max_dim > 0 and max(img.width, img.height) > max_dim:
            scale = max_dim / float(max(img.width, img.height))
            new_w = max(1, int(round(img.width * scale)))
            new_h = max(1, int(round(img.height * scale)))
            img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
            ax = int(round(ax * scale))
            ay = int(round(ay * scale))

        result = (img, (ax, ay))
        self._mem_sprites[key] = result

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            img.save(png_path, format="PNG")
            meta_path.write_text(json.dumps({"anchor_x": ax, "anchor_y": ay}), encoding="utf-8")
        except OSError:
            pass

        return result

    def get_terrain_thumbnail(self, kind: TerrainKind, *, size: int = 128) -> Image.Image | None:
        """Return a resized RGBA terrain tile thumbnail for `kind`, or `None` if unavailable."""
        if self._terrain_dir is False:
            self._terrain_dir = find_terrain_dir(self.steam_dir)
        if self._terrain_dir is None:
            return None

        key = (kind, size)
        if key in self._mem_terrains:
            return self._mem_terrains[key]

        tex_path = locate_terrain_texture(kind, steam_dir=self.steam_dir)
        if tex_path is None:
            return None

        try:
            mtime_ns = tex_path.stat().st_mtime_ns
        except OSError:
            return None

        cache_stem = self._disk_key(f"ter|{tex_path}|{mtime_ns}|{size}")
        png_path = self.cache_dir / f"{cache_stem}.png"
        if png_path.is_file():
            try:
                with Image.open(png_path) as cached_im:
                    rgba = cached_im.convert("RGBA")
                self._mem_terrains[key] = rgba
                return rgba
            except OSError:
                pass

        loaded = load_terrain_texture(tex_path, size=size)
        if loaded is None:
            return None

        self._mem_terrains[key] = loaded
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            loaded.save(png_path, format="PNG")
        except OSError:
            pass
        return loaded

    @staticmethod
    def _disk_key(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
