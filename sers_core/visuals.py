from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from html import escape
from typing import Literal, assert_never

import matplotlib as mpl
from cycler import cycler
from matplotlib import font_manager


_CJK_FALLBACK_FONTS = (
    "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR",
    "Apple SD Gothic Neo", "AppleGothic", "WenQuanYi Zen Hei",
)


@cache
def installed_cjk_fallback_fonts() -> tuple[str, ...]:
    """Choose one installed glyph fallback, preferring regular and bold faces.

    Matplotlib resolves every family in a fallback list, even when an earlier
    family supplies the glyph. Appending all installed CJK families therefore
    requests missing weights from regular-only or thin variable-font entries.
    Keep a partial family when it is the only option so Hangul is still drawn;
    genuine missing-weight warnings remain visible in that case.
    """
    weights: dict[str, set[int]] = {}
    for font in font_manager.fontManager.ttflist:
        if font.name not in _CJK_FALLBACK_FONTS or font.style != "normal":
            continue
        weight = font_manager.weight_dict.get(font.weight, font.weight)
        weights.setdefault(font.name, set()).add(int(weight))
    installed = [name for name in _CJK_FALLBACK_FONTS if name in weights]
    for required in ({400, 700}, {400}):
        for name in installed:
            if required <= weights[name]:
                return (name,)
    return tuple(installed[:1])


@dataclass(frozen=True, slots=True)
class PublicationStyle:
    """Fixed-page publication defaults, separate from diagnostic themes."""

    column: Literal["single", "double"] = "single"
    font_family: str = "DejaVu Sans"  # Shipped with Matplotlib, not an OS fallback.
    font_size: float = 8.0
    tick_direction: Literal["in", "out", "inout"] = "out"
    background: str = "#ffffff"
    edge: str = "#222222"
    legend_location: Literal["outside upper center"] = "outside upper center"
    palette: tuple[str, ...] = (
        "#0072B2", "#D55E00", "#009E73", "#CC79A7",
        "#E69F00", "#56B4E9", "#F0E442", "#000000",
    )

    def __post_init__(self) -> None:
        if self.font_size < 7:
            message = "Publication font size must be at least 7 pt."
            raise ValueError(message)

    @property
    def figsize(self) -> tuple[float, float]:
        match self.column:
            case "single":
                return (3.3, 2.5)
            case "double":
                return (7.0, 4.8)
            case unreachable:
                assert_never(unreachable)


@contextmanager
def publication_rc_context(style: PublicationStyle = PublicationStyle()) -> Iterator[None]:
    """Serialize scoped publication settings, restoring them even on failure."""
    # Runtime import avoids a visuals -> plotting -> visuals import cycle.
    from .plotting import MATPLOTLIB_LOCK

    with MATPLOTLIB_LOCK, mpl.rc_context({
        "figure.figsize": style.figsize,
        "figure.facecolor": style.background,
        "axes.facecolor": style.background,
        "savefig.facecolor": style.background,
        "savefig.edgecolor": style.background,
        "savefig.transparent": False,
        "savefig.bbox": None,
        "savefig.dpi": 300,
        "font.family": [style.font_family],
        "font.size": style.font_size,
        "axes.labelsize": style.font_size,
        "axes.titlesize": style.font_size,
        "figure.titlesize": style.font_size,
        "figure.labelsize": style.font_size,
        "xtick.labelsize": style.font_size,
        "ytick.labelsize": style.font_size,
        "legend.fontsize": style.font_size,
        "legend.title_fontsize": style.font_size,
        "axes.edgecolor": style.edge,
        "axes.labelcolor": style.edge,
        "text.color": style.edge,
        "xtick.color": style.edge,
        "ytick.color": style.edge,
        "axes.linewidth": 0.8,
        "xtick.direction": style.tick_direction,
        "ytick.direction": style.tick_direction,
        "axes.prop_cycle": cycler(color=style.palette),
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }):
        yield


VALID_PRESETS = ("paper", "report", "dashboard")
VALID_THEMES = ("light", "dark")
DEFAULT_PRESET = "report"
DEFAULT_THEME = "light"


@dataclass(frozen=True, slots=True)
class VisualStyle:
    preset: str
    theme: str
    background: str
    panel_background: str
    axes_background: str
    edge: str
    text: str
    muted_text: str
    grid: str
    accent: str
    accent_alt: str
    success: str
    warning: str
    error: str
    raw_palette: tuple[str, ...]
    line_width: float
    grid_alpha: float
    fill_alpha: float
    legend_fontsize: int
    title_size: int
    subtitle_size: int
    tick_size: int


def normalize_preset(value: str | None) -> str:
    text = (value or DEFAULT_PRESET).strip().lower()
    return text if text in VALID_PRESETS else DEFAULT_PRESET


def normalize_theme(value: str | None) -> str:
    text = (value or DEFAULT_THEME).strip().lower()
    return text if text in VALID_THEMES else DEFAULT_THEME


def resolve_export_theme(preset: str, theme: str) -> str:
    normalized_preset = normalize_preset(preset)
    normalized_theme = normalize_theme(theme)
    if normalized_preset == "paper":
        return "light"
    return normalized_theme


def get_visual_style(
    preset: str | None = None,
    theme: str | None = None,
    *,
    export: bool = False,
) -> VisualStyle:
    preset_value = normalize_preset(preset)
    theme_value = resolve_export_theme(preset_value, theme or DEFAULT_THEME) if export else normalize_theme(theme)

    if theme_value == "dark":
        background = "#111827"
        panel_background = "#1f2937"
        axes_background = "#111827"
        edge = "#374151"
        text = "#f3f4f6"
        muted_text = "#cbd5e1"
        grid = "#475569"
    else:
        background = "#f8fafc"
        panel_background = "#ffffff"
        axes_background = "#ffffff"
        edge = "#dbe4ee"
        text = "#0f172a"
        muted_text = "#475569"
        grid = "#cbd5e1"

    if preset_value == "paper":
        accent = "#0f4c81"
        accent_alt = "#7f8c8d"
        success = "#1d8348"
        warning = "#b9770e"
        error = "#a93226"
        raw_palette = ("#0f4c81", "#6c7a89", "#95a5a6", "#566573")
        line_width = 1.6
        grid_alpha = 0.12
        fill_alpha = 0.08
        legend_fontsize = 8
        title_size = 12
        subtitle_size = 9
        tick_size = 8
    elif preset_value == "dashboard":
        accent = "#38bdf8"
        accent_alt = "#a78bfa"
        success = "#34d399"
        warning = "#f59e0b"
        error = "#f87171"
        raw_palette = ("#38bdf8", "#a78bfa", "#f472b6", "#f59e0b", "#34d399", "#fb7185")
        line_width = 2.1
        grid_alpha = 0.18
        fill_alpha = 0.14
        legend_fontsize = 9
        title_size = 14
        subtitle_size = 10
        tick_size = 9
    else:
        accent = "#2563eb"
        accent_alt = "#7c3aed"
        success = "#16a34a"
        warning = "#ca8a04"
        error = "#dc2626"
        raw_palette = ("#2563eb", "#0ea5e9", "#8b5cf6", "#14b8a6", "#f97316", "#ef4444")
        line_width = 1.9
        grid_alpha = 0.16
        fill_alpha = 0.12
        legend_fontsize = 9
        title_size = 13
        subtitle_size = 10
        tick_size = 9

    return VisualStyle(
        preset=preset_value,
        theme=theme_value,
        background=background,
        panel_background=panel_background,
        axes_background=axes_background,
        edge=edge,
        text=text,
        muted_text=muted_text,
        grid=grid,
        accent=accent,
        accent_alt=accent_alt,
        success=success,
        warning=warning,
        error=error,
        raw_palette=raw_palette,
        line_width=line_width,
        grid_alpha=grid_alpha,
        fill_alpha=fill_alpha,
        legend_fontsize=legend_fontsize,
        title_size=title_size,
        subtitle_size=subtitle_size,
        tick_size=tick_size,
    )


def build_status_badge_html(state: str, message: str, *, preset: str, theme: str) -> str:
    style = get_visual_style(preset, theme)
    palette = {
        "ready": (style.accent, style.panel_background, style.edge),
        "running": (style.warning, style.panel_background, style.warning),
        "success": (style.success, style.panel_background, style.success),
        "warning": (style.warning, style.panel_background, style.warning),
        "error": (style.error, style.panel_background, style.error),
    }
    fg, bg, border = palette.get(state, palette["ready"])
    safe_message = escape(message)
    return (
        f"<div style='padding:8px 12px; border-radius:10px; border:1px solid {border}; "
        f"background:{bg}; color:{fg}; font-weight:600;'>{safe_message}</div>"
    )
