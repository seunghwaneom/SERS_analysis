"""Contrast of the token pairs this surface actually paints.

DESIGN.md section 8 targets WCAG 2.2 AA: 4.5:1 for body text, 3:1 for large
text and non-text controls. The ratios are computed from the token values, so
this runs anywhere without a browser.
"""
from __future__ import annotations

import pytest

from sers_panel.theme import COLORS

AA_NORMAL = 4.5
AA_LARGE = 3.0


def _channel(value: float) -> float:
    value /= 255
    return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4


def _luminance(hex_colour: str) -> float:
    raw = hex_colour.lstrip("#")
    r, g, b = (_channel(int(raw[i:i + 2], 16)) for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(foreground: str, background: str) -> float:
    a, b = _luminance(foreground), _luminance(background)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def test_contrast_helper_matches_known_extremes() -> None:
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0, abs=0.01)
    assert contrast("#FFFFFF", "#FFFFFF") == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(("foreground", "background", "minimum"), [
    # Body text on the two light surfaces.
    ("ink", "canvas", AA_NORMAL),
    ("ink", "surface", AA_NORMAL),
    ("ink", "surface_alt", AA_NORMAL),
    ("ink", "white", AA_NORMAL),
    # The error banner.
    ("ink", "danger_soft", AA_NORMAL),
    # The dark header band.
    ("white", "header", AA_LARGE),
    ("header_muted", "header", AA_NORMAL),
])
def test_painted_pairs_meet_the_design_target(foreground, background, minimum) -> None:
    ratio = contrast(COLORS[foreground], COLORS[background])
    assert ratio >= minimum, f"{foreground} on {background} is {ratio:.2f}:1"


def test_muted_on_canvas_is_recorded_as_below_the_normal_text_target() -> None:
    """A known shortfall in the shared palette, kept visible rather than hidden.

    muted on canvas is 4.28:1. It is fine for large text and for non-text use,
    but it must not carry normal-size body text on this surface. If the token
    is ever darkened, this test fails and the exemption can be removed.
    """
    ratio = contrast(COLORS["muted"], COLORS["canvas"])
    assert ratio < AA_NORMAL
    assert ratio >= AA_LARGE


def test_the_status_dot_is_decorative_rather_than_an_indicator() -> None:
    """Its fill cannot meet 3:1, so the state must not depend on it.

    signal on canvas is 1.95:1. WCAG 1.4.11 applies to graphics needed to
    understand the content, and the state here is fully carried by the adjacent
    word, so the dot is marked decorative and given a border for shape. This
    test records why the fill is exempt rather than leaving it to be rediscovered.
    """
    from sers_panel import theme

    assert contrast(COLORS["signal"], COLORS["canvas"]) < AA_LARGE
    css = theme.component_css()
    assert ".sers-status-dot" in css
    assert "border: 1px solid var(--sers-ink)" in css


def test_the_state_word_carries_the_state_at_full_contrast() -> None:
    """Whatever the dot does, the word must be readable at normal-text AA."""
    from sers_panel import theme

    assert "--sers-ink" in theme.component_css().split(".sers-state-word")[1][:400]
    assert contrast(COLORS["ink"], COLORS["canvas"]) >= AA_NORMAL
