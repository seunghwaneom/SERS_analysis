"""Shared visual palette and Matplotlib axes theming for active SERS figures.

UI surface tokens mirror ``DESIGN.md`` section 2 / ``sers_panel.theme.COLORS``.
Series colors centralize the colorblind-safe Okabe-Ito cycle and metal palettes
documented under ``DESIGN.md``'s Chart Series Palette section.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any

UI_COLORS: MappingProxyType[str, str] = MappingProxyType({
    "canvas": "#F2F0E9",
    "surface": "#FBFAF6",
    "surface_alt": "#E9EEE9",
    "ink": "#173034",
    "muted": "#647477",
    "border": "#C8D0C8",
    "header": "#123638",
    "header_muted": "#B9CECB",
    "accent": "#087F78",
    "accent_dark": "#075F5B",
    "accent_soft": "#D6EAE6",
    "signal": "#E4A13A",
    "danger": "#A9473F",
    "danger_soft": "#F4DEDA",
    "danger_hover": "#E9C7C1",
    "white": "#FFFFFF",
    "disabled": "#A6AFAC",
    "header_accent": "#7ED7CF",
    "trace_grid": "#2B5556",
    "trace_grid_dark": "#20494A",
    "trace_line": "#65D7CE",
    "trace_muted": "#8BB2AF",
})

CHART_SERIES_COLORS: MappingProxyType[str, str] = MappingProxyType({
    "au": "#B8860B",
    "ag": "#858C94",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "dark_slate": "#2B3A4A",
})

SERIES_CYCLE: tuple[str, ...] = (
    CHART_SERIES_COLORS["blue"],
    CHART_SERIES_COLORS["vermilion"],
    CHART_SERIES_COLORS["bluish_green"],
    CHART_SERIES_COLORS["reddish_purple"],
    CHART_SERIES_COLORS["orange"],
    CHART_SERIES_COLORS["sky_blue"],
    CHART_SERIES_COLORS["dark_slate"],
)

COMPONENT_SERIES_COLORS: tuple[str, ...] = SERIES_CYCLE[:6]

METAL_SERIES_PALETTES: MappingProxyType[str, tuple[str, ...]] = MappingProxyType({
    "Au": (CHART_SERIES_COLORS["au"], "#8C6508", "#AA8A36", "#966F33"),
    "Ag": (CHART_SERIES_COLORS["ag"], "#606870", "#929292", "#707C88"),
})


def apply_axes_theme(ax: Any, *, grid: bool = True) -> None:
    """Apply clean publication axes styling (hairline spines, optional grid)."""
    ax.set_facecolor(UI_COLORS["white"])
    for side in ("top", "right"):
        if side in ax.spines:
            ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        if side in ax.spines:
            ax.spines[side].set_color("#E5E5E0")
    ax.tick_params(colors="#555555")
    if grid:
        ax.grid(True, color="#EBEBE6", alpha=0.7, linewidth=0.8)
