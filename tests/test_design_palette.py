"""DESIGN.md is the contract; its implementations must not drift from it.

DESIGN.md section 2 says "Add a color to this table before using it in reusable
UI code." That rule is only enforceable if something reads the table, so this
module parses it and compares both surfaces against it.
"""
from __future__ import annotations

import re
from pathlib import Path

from sers_local_gui.frames import COLORS as TK_COLORS
from sers_panel.theme import COLORS as PANEL_COLORS, FONTS, SPACE

ROOT = Path(__file__).resolve().parents[1]
DESIGN_MD = ROOT / "DESIGN.md"

_TOKEN_ROW = re.compile(
    r"^\|[^|]+\|\s*`(?P<token>[a-z_]+)`\s*\|\s*`(?P<value>#[0-9A-Fa-f]{6})`\s*\|",
    re.MULTILINE,
)


def design_md_palette() -> dict[str, str]:
    text = DESIGN_MD.read_text(encoding="utf-8")
    palette = {m.group("token"): m.group("value") for m in _TOKEN_ROW.finditer(text)}
    assert palette, "DESIGN.md colour table could not be parsed"
    return palette


def test_design_md_palette_is_parseable_and_complete() -> None:
    palette = design_md_palette()
    assert len(palette) == 22, sorted(palette)


def test_tk_surface_matches_the_design_contract() -> None:
    assert TK_COLORS == design_md_palette()


def test_panel_surface_matches_the_design_contract() -> None:
    assert PANEL_COLORS == design_md_palette()


def test_both_surfaces_agree_token_for_token() -> None:
    """Neither surface may carry a colour the other does not."""
    assert PANEL_COLORS == TK_COLORS


def test_panel_theme_keeps_the_three_font_roles_distinct() -> None:
    assert set(FONTS) == {"display", "ui", "data"}
    assert len({*FONTS.values()}) == 3
    # DESIGN.md section 3 names the Windows faces; the web stacks must keep them.
    assert FONTS["display"].startswith("Georgia")
    assert FONTS["ui"].startswith("Bahnschrift")
    assert FONTS["data"].startswith('"Cascadia Mono"')


def test_spacing_scale_derives_from_four_pixels() -> None:
    """DESIGN.md section 4: all spacing derives from a 4 px base unit."""
    values = [int(v.removesuffix("px")) for v in SPACE.values()]
    assert values == [4, 8, 12, 16, 20, 24]


def test_the_shared_preview_figure_uses_only_design_tokens() -> None:
    """The preview is reusable UI code, so its colours come from the table."""
    import re

    from sers_core import preview_views

    source = Path(preview_views.__file__).read_text(encoding="utf-8")
    used = {m.upper() for m in re.findall(r"#[0-9A-Fa-f]{6}", source)}
    allowed = {value.upper() for value in design_md_palette().values()}
    assert used <= allowed, sorted(used - allowed)


def test_chart_theme_matches_design_contract() -> None:
    from sers_core import chart_theme

    assert dict(chart_theme.UI_COLORS) == design_md_palette()
    series_row = re.compile(
        r"^\|[^|]+\|\s*`(?P<value>#[0-9A-Fa-f]{6})`\s*\|\s*`(?P<key>[a-z_]+)`\s*\|",
        re.MULTILINE,
    )
    text = DESIGN_MD.read_text(encoding="utf-8")
    parsed = {m.group("key"): m.group("value") for m in series_row.finditer(text)}
    assert parsed == dict(chart_theme.CHART_SERIES_COLORS)
