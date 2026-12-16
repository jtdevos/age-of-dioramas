"""Optional local AoE2:DE graphical asset reader (.sld/.smx sprites and .dds terrain textures)."""

from aoe2previewz.assets.cache import SpriteCache
from aoe2previewz.assets.locator import (
    DEFAULT_OBJECT_FRAME,
    OBJECT_SPRITE_CANDIDATES,
    TERRAIN_TEXTURE_CANDIDATES,
    find_graphics_dir,
    find_terrain_dir,
    locate_object_sprite,
    locate_terrain_texture,
)
from aoe2previewz.assets.sld_reader import (
    SLDFrame,
    SLDSprite,
    UnsupportedSpriteFormatError,
    decode_bc1_blocks,
    decode_bc4_blocks,
    decode_sld_bytes,
    decode_sld_file,
    load_terrain_texture,
    render_sld_frame,
)

__all__ = [
    "DEFAULT_OBJECT_FRAME",
    "OBJECT_SPRITE_CANDIDATES",
    "SLDFrame",
    "SLDSprite",
    "SpriteCache",
    "TERRAIN_TEXTURE_CANDIDATES",
    "UnsupportedSpriteFormatError",
    "decode_bc1_blocks",
    "decode_bc4_blocks",
    "decode_sld_bytes",
    "decode_sld_file",
    "find_graphics_dir",
    "find_terrain_dir",
    "load_terrain_texture",
    "locate_object_sprite",
    "locate_terrain_texture",
    "render_sld_frame",
]
