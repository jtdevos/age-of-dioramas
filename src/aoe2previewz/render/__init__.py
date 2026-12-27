"""Stylized map preview renderers (diorama, diorama3d, parchment, tactical, infographic)."""

from __future__ import annotations

from PIL import Image

from aoe2previewz.models import MapGrid, RenderConfig
from aoe2previewz.render.diorama import render_diorama
from aoe2previewz.render.diorama3d import Diorama3DUnavailable, gpu_available, render_diorama3d
from aoe2previewz.render.infographic import render_infographic
from aoe2previewz.render.multiseed import (
    MultiseedConfig,
    MultiseedFormat,
    MultiseedResult,
    export_multiseed,
    resolve_seed_list,
)
from aoe2previewz.render.parchment import render_parchment
from aoe2previewz.render.tactical import render_tactical


def render_map(grid: MapGrid, config: RenderConfig | None = None) -> Image.Image:
    """Render a MapGrid into a high-resolution PIL Image using the selected style."""
    cfg = config or RenderConfig()
    if cfg.style == "parchment":
        return render_parchment(grid, cfg)
    if cfg.style == "tactical":
        return render_tactical(grid, cfg)
    if cfg.style == "infographic":
        return render_infographic(grid, cfg)
    if cfg.style == "diorama3d":
        try:
            return render_diorama3d(grid, cfg)
        except Diorama3DUnavailable as exc:
            grid.warnings.append(f"diorama3d unavailable ({exc}); rendered the 2.5D diorama instead")
    return render_diorama(grid, cfg)


__all__ = [
    "Diorama3DUnavailable",
    "MultiseedConfig",
    "MultiseedFormat",
    "MultiseedResult",
    "export_multiseed",
    "gpu_available",
    "render_diorama",
    "render_diorama3d",
    "render_infographic",
    "render_map",
    "render_parchment",
    "render_tactical",
    "resolve_seed_list",
]
