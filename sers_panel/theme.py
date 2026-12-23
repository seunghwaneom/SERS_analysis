"""The DESIGN.md contract expressed for the browser surface.

``DESIGN.md`` is the versioned source of truth for these values.  This module
and ``sers_local_gui.frames.COLORS`` are its two authorised implementations, and
``tests/test_design_palette.py`` fails when they drift apart.  Add a colour to
the DESIGN.md table before using it here.
"""

from __future__ import annotations

from html import escape
from typing import Any

from sers_core.ui_text import is_korean

#: DESIGN.md section 2. Keys match ``sers_local_gui.frames.COLORS`` exactly.
COLORS: dict[str, str] = {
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
}

#: DESIGN.md section 3. The Tk table names Windows faces; these add the web
#: fallbacks that keep the three roles distinct on a host without them.
FONTS: dict[str, str] = {
    "display": 'Georgia, "Times New Roman", serif',
    "ui": 'Bahnschrift, "Segoe UI", system-ui, sans-serif',
    "data": '"Cascadia Mono", Consolas, "Courier New", monospace',
}

#: DESIGN.md section 4: every spacing value derives from 4 px.
SPACE = {name: f"{4 * step}px" for name, step in (
    ("space-1", 1), ("space-2", 2), ("space-3", 3),
    ("space-4", 4), ("space-5", 5), ("space-6", 6),
)}

#: The browser console reflows down to a 390 px phone width (DESIGN.md
#: section 4 keeps the desktop minimum for the Tk app only).
MIN_VIEWPORT = (360, 640)

#: Lets a row of controls wrap onto the next line instead of overflowing.
ROW_WRAP_CSS = (
    ":host { flex-wrap: wrap; row-gap: var(--sers-space-2); "
    "min-width: 0 !important; max-width: 100%; box-sizing: border-box; }"
)


def responsive_row(*objects: Any, **params: Any) -> Any:
    """A ``pn.Row`` whose controls wrap on a narrow screen."""
    import panel as pn

    params["stylesheets"] = [*params.get("stylesheets", ()), ROW_WRAP_CSS]
    return pn.Row(*objects, **params)


#: Lets flex/column hosts shrink cleanly below Panel's summed child min-widths
#: without clipping focus rings or dropdown popovers.
CONTAINER_SHRINK_CSS = ":host { min-width: 0 !important; max-width: 100%; box-sizing: border-box; }"


#: Lets a wide composite (the server folder browser) shrink to a phone width
#: and scroll inside itself instead of widening the whole page.
SHRINK_CSS = ":host { min-width: 0 !important; max-width: 100%; overflow-x: hidden; }"

#: The folder picker itself scrolls sideways when its two lists do not fit.
SCROLL_X_CSS = ":host { min-width: 0 !important; max-width: 100%; overflow-x: auto; }"


def tabulator_configuration() -> dict[str, Any]:
    """Tabulator options that put its pagination words in the UI language.

    English keeps Tabulator's own defaults, so only Korean adds a locale.
    """
    if not is_korean():
        return {}
    return {"locale": "ko", "langs": {"ko": {"pagination": {
        "first": "처음", "first_title": "첫 페이지", "last": "마지막", "last_title": "마지막 페이지",
        "prev": "이전", "prev_title": "이전 페이지", "next": "다음", "next_title": "다음 페이지",
        "page_size": "페이지 크기", "page_title": "페이지 보기", "all": "전체",
        "counter": {"showing": "표시", "of": "/", "rows": "행", "pages": "페이지"},
    }}}}

#: A titled area of a step (the cohort selector bar, step 2's settings and
#: preview): a bordered box whose padding stays inside the column width.
AREA_CSS = (
    ":host { box-sizing: border-box; min-width: 0 !important; max-width: 100%; "
    "border: 1px solid var(--sers-border); border-radius: 8px; "
    "padding: var(--sers-space-2) var(--sers-space-3); margin: var(--sers-space-2) 0; }"
)

#: A field in a wrapping row that grows into spare width, so a long option label
#: shows in full. Narrow screens zero ``min-width``, so the flex basis is what
#: wraps it onto its own line instead of letting it shrink to a sliver.
GROW_FIELD_CSS = ":host { flex: 1 1 280px !important; max-width: 100%; }"

#: Panel sums fixed child widths into each layout's min-width without knowing
#: that rows wrap; on a narrow screen that sum would widen the whole page.
NARROW_SHRINK_CSS = """
@media (max-width: 899px) {
  :host {
    min-width: 0 !important;
  }
  label {
    white-space: normal !important;
  }
  pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
}
"""

#: Panel's Tabulator sets an inline ``visibility: visible`` on its table, which overrides
#: the hidden inactive tab around it, so an unseen table in another cohort's tab can
#: sit over the visible one and take its clicks. The table follows its ancestors instead.
TABLE_VISIBILITY_CSS = ".tabulator { visibility: inherit !important; }"

#: Tabulator marks a selected row in its own saturated blue, outside the palette and
#: below ink contrast; a selected row uses the accent tint, its checkbox carries the state.
TABLE_SELECTION_CSS = """
.tabulator-row.tabulator-selected,
.tabulator-row.tabulator-selected:hover,
.tabulator-row.tabulator-selected .tabulator-cell {
  background-color: var(--sers-accent-soft) !important;
  color: var(--sers-ink) !important;
}
"""

#: Every button, not only those given ``ACTION_BUTTON_CSS``: an unavailable button
#: drops its colour (a faded primary or danger fill still looks clickable), and an
#: available secondary button keeps an outline so it does not read as plain text.
#: The header band's own rules are more specific and win there.
BUTTON_STATE_CSS = """
:host .bk-btn:disabled {
  background: var(--sers-surface-alt) !important;
  color: var(--sers-muted) !important;
  border: 1px solid var(--sers-border) !important;
  box-shadow: none !important;
  opacity: 1 !important;
  cursor: not-allowed;
}
:host .bk-btn-default:not(:disabled) {
  background: var(--sers-white);
  color: var(--sers-accent-dark);
  border: 1px solid var(--sers-accent);
}
"""

#: Header status pane: it takes the spare width of the band with a small basis, so
#: it narrows (its message wraps inside the pill) before Cancel and Reset wrap.
HEADER_STATUS_STYLES = {"flex": "1 1 240px", "min-width": "0", "max-width": "100%"}

#: Plain-text panes wrap instead of widening the page with one long line.
PRE_WRAP_CSS = (
    f"pre {{ font-family: var(--sers-font-data, {FONTS['data']}); "
    "white-space: pre-wrap; overflow-wrap: anywhere; }"
)


def wrapping_str(*objects: Any, **params: Any) -> Any:
    """A ``pn.pane.Str`` whose text wraps at the container edge."""
    import panel as pn

    params["stylesheets"] = [*params.get("stylesheets", ()), PRE_WRAP_CSS]
    return pn.pane.Str(*objects, **params)


#: Prose keeps the UI face (``.sers-muted-note``) but, like a ``Str`` pane, wraps at
#: the container edge and keeps explicit line breaks.
PROSE_WRAP_CSS = ".sers-prose { white-space: pre-wrap; overflow-wrap: anywhere; }"


def prose_html(text: str) -> str:
    """The escaped, wrapping paragraph a ``wrapping_prose`` pane shows.

    Assign it to ``pane.object`` to update a prose pane; empty text shows nothing.
    """
    return f'<p class="sers-muted-note sers-prose">{escape(text)}</p>' if text else ""


def wrapping_prose(text: str = "", **params: Any) -> Any:
    """A ``pn.pane.HTML`` of plain prose in the UI face that wraps at the container edge.

    The prose counterpart of ``wrapping_str``, which is monospace and stays for paths,
    IDs and evidence. Pass ``stylesheets=[component_css()]`` as for any other pane.
    """
    import panel as pn

    params["stylesheets"] = [*params.get("stylesheets", ()), PROSE_WRAP_CSS]
    return pn.pane.HTML(prose_html(text), **params)


#: Below this width the step list collapses into a menu above the step.
NARROW_BREAKPOINT_PX = 900

#: Lets the step list take the full row once the body wraps.
RESPONSIVE_CSS = f"""
@media (max-width: {NARROW_BREAKPOINT_PX - 1}px) {{
  .sers-rail-host {{
    max-width: none !important;
    flex: 1 1 100% !important;
  }}
}}
"""



#: Semantic classes, so markup never inlines a colour or a font stack.
#:
#: Inlining is not merely untidy here: the data font stack contains double
#: quotes, which silently truncate an HTML ``style="..."`` attribute and drop
#: every declaration after it.  Classes remove that whole failure mode.
_COMPONENT_CLASSES = """
.sers-title {
  font-family: var(--sers-font-display);
  font-size: 23px;
  font-weight: bold;
  color: var(--sers-white);
}
.sers-overline {
  font-family: var(--sers-font-ui);
  font-size: 12px;
  letter-spacing: .14em;
  color: var(--sers-header-muted);
}
.sers-status {
  display: flex;
  align-items: center;
  gap: var(--sers-space-2);
  font-family: var(--sers-font-ui);
  color: var(--sers-ink);
  /* A pill on the dark header band: surface keeps ink at full contrast. */
  background: var(--sers-surface);
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 14px;
  min-height: 32px;
  box-sizing: border-box;
  width: fit-content;
  max-width: 100%;
  margin-left: auto;
}
/* A long message wraps inside the pill rather than being clipped. */
.sers-status__message {
  min-width: 0;
  overflow-wrap: anywhere;
}
/* On a phone a long saved path stacked a narrow pill five lines deep; the pill
   takes the full row there, so the whole text wraps in fewer lines. */
@media (max-width: 599px) {
  .sers-status {
    width: 100%;
    margin-left: 0;
    border-radius: 12px;
  }
}
.sers-session {
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-header-muted);
}
.sers-step-head {
  display: flex;
  flex-direction: column;
  gap: var(--sers-space-1);
  margin: 0 0 var(--sers-space-2) 0;
  /* Korean wraps between words, never inside one. */
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-step-overline {
  margin: 0;
  font-family: var(--sers-font-ui);
  font-size: 13px;
  letter-spacing: .08em;
  color: var(--sers-ink);
}
.sers-step-title {
  margin: 0;
  font-family: var(--sers-font-display);
  font-size: 26px;
  font-weight: bold;
  color: var(--sers-ink);
}
.sers-step-purpose {
  margin: 0;
  max-width: 72ch;
  font-family: var(--sers-font-ui);
  font-size: 15px;
  color: var(--sers-ink);
}
.sers-gate-note {
  margin: 0;
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-preview {
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  padding: var(--sers-space-2) var(--sers-space-3);
  border-radius: 6px;
  background: var(--sers-canvas);
  border: 1px solid var(--sers-border);
}
.sers-preview p, .sers-preview ul {
  margin: var(--sers-space-1) 0;
}
.sers-preview[data-preview="blocked"] {
  background: var(--sers-danger-soft);
  border-color: var(--sers-danger);
}
.sers-preview__check {
  color: var(--sers-accent-dark);
  font-weight: bold;
}
.sers-region-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: var(--sers-space-2);
  font-family: var(--sers-font-ui);
  color: var(--sers-ink);
}
.sers-region-card {
  display: flex;
  gap: var(--sers-space-3);
  align-items: flex-start;
  padding: var(--sers-space-3);
  background: var(--sers-surface);
  border: 1px solid var(--sers-accent);
  border-radius: 8px;
}
.sers-region-card__name {
  flex: 0 0 auto;
  padding: 2px 10px;
  border-radius: 6px;
  background: var(--sers-accent);
  color: var(--sers-white);
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-region-card__body {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  font-size: 14px;
}
.sers-region-card__range {
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-region-card__id {
  font-family: var(--sers-font-data);
  font-size: 12px;
  /* muted is only legible on surface (4.67:1), which this card is. */
  color: var(--sers-muted);
}
.sers-model-card__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--sers-space-2) var(--sers-space-3);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
}
.sers-model-card__name {
  flex: 0 0 auto;
  padding: 2px 10px;
  border-radius: 6px;
  background: var(--sers-accent);
  color: var(--sers-white);
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-model-card__extent {
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-model-card__status {
  margin-left: auto;
  padding: 2px 10px;
  border-radius: 999px;
  border: 1px solid var(--sers-border);
  font-weight: bold;
}
/* The status word carries the state; colour only repeats it. Every fill keeps
   ink (or accent_dark) at or above 4.5:1. */
.sers-model-card__status[data-tone="done"] {
  background: var(--sers-accent-soft);
  border-color: var(--sers-accent);
  color: var(--sers-accent-dark);
}
.sers-model-card__status[data-tone="current"] {
  background: var(--sers-white);
  border: 2px solid var(--sers-signal);
}
.sers-model-card__status[data-tone="blocked"] {
  background: var(--sers-danger-soft);
  border-color: var(--sers-danger);
}
.sers-substeps {
  list-style: none;
  margin: 0 0 var(--sers-space-3) 0;
  padding: 0;
  display: grid;
  /* Four (step 4) or five (step 5) parts share one row on a desktop. */
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: var(--sers-space-2);
  font-family: var(--sers-font-ui);
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-substep {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: var(--sers-space-2) var(--sers-space-3);
  background: var(--sers-surface);
  border: 1px solid var(--sers-border);
  border-top: 4px solid var(--sers-border);
  border-radius: 6px;
  font-size: 14px;
}
.sers-substep[data-status="done"] {
  border-top-color: var(--sers-accent);
}
.sers-substep[data-status="current"] {
  background: var(--sers-white);
  border-color: var(--sers-signal);
  border-top-color: var(--sers-signal);
}
.sers-substep[data-status="waiting"] {
  border-top-style: dashed;
}
.sers-substep__id {
  font-family: var(--sers-font-data);
  font-size: 12px;
  font-weight: bold;
}
.sers-substep__name {
  font-weight: bold;
}
.sers-substep__state {
  font-family: var(--sers-font-ui);
  font-size: 13px;
}
.sers-facts {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-wrap: wrap;
  gap: var(--sers-space-2);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
}
.sers-fact {
  padding: 4px 10px;
  background: var(--sers-surface);
  border: 1px solid var(--sers-border);
  border-radius: 6px;
}
.sers-facts--stack {
  flex-direction: column;
  align-items: flex-start;
}
.sers-restart {
  padding-left: 18px;
}
.sers-restart li { margin: 2px 0; }
.sers-fact__value {
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-part-heading {
  margin: var(--sers-space-5) 0 var(--sers-space-2) 0;
  font-family: var(--sers-font-display);
  font-size: 16px;
  font-weight: bold;
  color: var(--sers-ink);
}
.sers-role-card__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--sers-space-2) var(--sers-space-3);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
}
.sers-role-card__name {
  padding: 2px 10px;
  border-radius: 6px;
  background: var(--sers-accent);
  color: var(--sers-white);
  font-weight: bold;
}
.sers-role-card__origin {
  padding: 2px 10px;
  border-radius: 999px;
  border: 1px solid var(--sers-border);
  background: var(--sers-surface-alt);
  font-weight: bold;
}
.sers-role-card__origin[data-origin="automatic"] {
  background: var(--sers-accent-soft);
  border-color: var(--sers-accent);
  color: var(--sers-accent-dark);
}
.sers-role-card__id {
  font-family: var(--sers-font-data);
  font-size: 12px;
  /* Role cards sit on surface, where muted reaches 4.67:1. */
  color: var(--sers-muted);
}
.sers-checklist {
  margin: 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  border-radius: 6px;
  border: 1px solid var(--sers-border);
  background: var(--sers-white);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-figure-fold {
  margin: 0 0 var(--sers-space-2) 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  background: var(--sers-surface);
  border: 1px solid var(--sers-border);
  border-radius: 6px;
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
}
.sers-figure-fold > summary { cursor: pointer; }
.sers-checklist p { margin: 0; }
.sers-checklist ul { margin: var(--sers-space-1) 0 0 0; padding-left: 20px; }
.sers-checklist ul + p { margin-top: var(--sers-space-2); }
.sers-checklist[data-ready="false"] { border: 2px solid var(--sers-signal); }
.sers-checklist[data-ready="true"] {
  background: var(--sers-accent-soft);
  border-color: var(--sers-accent);
}
.sers-blocked-step {
  margin: 0;
  padding: var(--sers-space-3) var(--sers-space-4);
  background: var(--sers-surface);
  border: 1px dashed var(--sers-border);
  border-radius: 8px;
  font-family: var(--sers-font-ui);
  color: var(--sers-ink);
}
.sers-status-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex: 0 0 auto;
  /* The dot is decorative: the adjacent state word is what carries the state,
     which is why the dot is aria-hidden. Its fill therefore does not have to
     reach 3:1 (signal on canvas is 1.95:1), but a border keeps the shape
     discernible instead of letting the busy state fade into the paper. */
  border: 1px solid var(--sers-ink);
  box-sizing: border-box;
}
.sers-state-word {
  font-family: var(--sers-font-ui);
  font-size: 13px;
  font-weight: bold;
  /* Not --sers-muted: muted on canvas measures 4.28:1, below the 4.5:1 that
     DESIGN.md section 8 sets for normal text, and 11px is not large text.
     This word is the non-colour carrier of the state, so it must be legible. */
  color: var(--sers-ink);
  white-space: nowrap;
}
.sers-heading {
  font-family: var(--sers-font-display);
  font-size: 16px;
  font-weight: bold;
  color: var(--sers-ink);
  margin: var(--sers-space-4) 0 var(--sers-space-2) 0;
}
.sers-muted-note {
  font-family: var(--sers-font-ui);
  font-size: 14px;
  /* muted on canvas is 4.28:1, under the 4.5:1 for normal text, so supporting
     copy stays on ink and relies on size rather than colour to recede. */
  color: var(--sers-ink);
  margin: var(--sers-space-2) 0;
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-evidence {
  font-family: var(--sers-font-data);
  font-size: 13px;
  color: var(--sers-ink);
  background: var(--sers-surface-alt);
  border: 1px solid var(--sers-border);
  padding: var(--sers-space-2);
  overflow-x: auto;
}
/* Prose that explains a state: the UI face, not the monospace evidence box. */
.sers-note {
  margin: var(--sers-space-2) 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  border: 1px solid var(--sers-border);
  border-radius: 6px;
  background: var(--sers-surface);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
/* An expected state that needs a choice: not an error, so no danger fill. */
.sers-attention {
  margin: var(--sers-space-2) 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  border: 2px solid var(--sers-signal);
  border-radius: 6px;
  background: var(--sers-white);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-error {
  background: var(--sers-danger-soft);
  border: 1px solid var(--sers-danger);
  color: var(--sers-ink);
  padding: var(--sers-space-3);
  font-family: var(--sers-font-ui);
  white-space: pre-wrap;
}
.sers-blocked {
  margin: var(--sers-space-2) 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  background: var(--sers-danger-soft);
  border-left: 3px solid var(--sers-danger);
  border-radius: 6px;
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-warning {
  margin: var(--sers-space-2) 0;
  padding: var(--sers-space-2) var(--sers-space-3);
  border: 2px solid var(--sers-signal);
  border-radius: 6px;
  background: var(--sers-white);
  font-family: var(--sers-font-ui);
  font-size: 14px;
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-data-table {
  width: 100%;
  border-collapse: collapse;
  margin: var(--sers-space-2) 0;
  font-family: var(--sers-font-ui);
  font-size: 13px;
  color: var(--sers-ink);
  background: var(--sers-surface);
}
.sers-data-table th,
.sers-data-table td {
  border: 1px solid var(--sers-border);
  padding: var(--sers-space-1) var(--sers-space-2);
  text-align: left;
}
.sers-data-table th {
  background: var(--sers-surface-alt);
  font-weight: bold;
}
"""

#: The step list. Every step is a real ``<button>``; the state is carried by
#: the note text and the check/number marker as well as by colour. Notes use
#: ``muted`` only on ``surface``/``white`` (4.67:1 and 4.88:1), never on the
#: canvas where it measures 4.28:1.
RAIL_CSS = """
.sers-rail {
  display: flex;
  flex-direction: column;
  gap: var(--sers-space-3);
  font-family: var(--sers-font-ui);
  color: var(--sers-ink);
  word-break: keep-all;
  overflow-wrap: break-word;
}
.sers-rail__heading {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: var(--sers-space-2);
  font-size: 13px;
  font-weight: bold;
  letter-spacing: .08em;
}
.sers-rail__count {
  font-family: var(--sers-font-ui);
  font-weight: normal;
  letter-spacing: 0;
}
.sers-rail__list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: var(--sers-space-2);
}
.sers-rail__step {
  width: 100%;
  min-height: 60px;
  display: flex;
  gap: var(--sers-space-3);
  align-items: flex-start;
  text-align: left;
  padding: var(--sers-space-3);
  border: 1px solid var(--sers-border);
  border-radius: 8px;
  background: var(--sers-surface);
  color: var(--sers-ink);
  font: inherit;
  cursor: pointer;
}
.sers-rail__step:hover {
  border-color: var(--sers-accent);
}
.sers-rail__step[data-status="locked"] {
  border-style: dashed;
  color: var(--sers-muted);
}
.sers-rail__step[aria-current="step"] {
  border: 2px solid var(--sers-signal);
  padding: 11px;
  background: var(--sers-white);
  color: var(--sers-ink);
}
.sers-rail__marker {
  flex: 0 0 28px;
  height: 28px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  border: 1.5px solid var(--sers-muted);
  font-family: var(--sers-font-data);
  font-weight: bold;
}
.sers-rail__step[data-status="open"] .sers-rail__marker {
  border-color: var(--sers-accent);
  color: var(--sers-accent-dark);
}
.sers-rail__step[data-status="done"] .sers-rail__marker {
  background: var(--sers-accent);
  border-color: var(--sers-accent);
  color: var(--sers-white);
}
.sers-rail__step[aria-current="step"] .sers-rail__marker {
  background: var(--sers-signal);
  border-color: var(--sers-signal);
  color: var(--sers-ink);
}
.sers-rail__text {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.sers-rail__name {
  font-weight: 600;
}
.sers-rail__step[aria-current="step"] .sers-rail__name {
  font-weight: bold;
}
.sers-rail__note {
  font-size: 13px;
  color: var(--sers-muted);
}
.sers-rail__step[aria-current="step"] .sers-rail__note {
  color: var(--sers-ink);
}
.sers-rail__toggle {
  display: none;
}
@media (max-width: 899px) {
  .sers-rail__heading {
    display: none;
  }
  .sers-rail__toggle {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--sers-space-2);
    width: 100%;
    min-height: 44px;
    padding: var(--sers-space-2) var(--sers-space-3);
    border: 2px solid var(--sers-signal);
    border-radius: 8px;
    background: var(--sers-white);
    color: var(--sers-ink);
    font: inherit;
    font-weight: bold;
    text-align: left;
    cursor: pointer;
  }
  .sers-rail:not([data-open="true"]) .sers-rail__list {
    display: none;
  }
}
"""

#: Step actions and previous/next: an unavailable action must not look
#: clickable, so a disabled button drops its colour instead of fading it.
ACTION_BUTTON_CSS = """
:host .bk-btn {
  min-height: 40px;
  padding: 6px 16px;
  font-family: var(--sers-font-ui);
}
:host .bk-btn:disabled {
  background: var(--sers-surface-alt) !important;
  color: var(--sers-muted) !important;
  border: 1px solid var(--sers-border) !important;
  opacity: 1 !important;
  cursor: not-allowed;
}
"""

#: Cancel and Reset sit on the dark header band. ``!important`` is needed
#: because the bundled design styles the default button after these rules.
HEADER_BUTTON_CSS = """
:host {
  flex: 0 0 auto;
}
:host .bk-btn.bk-btn-default {
  min-height: 40px;
  padding: 6px 16px;
  background: transparent !important;
  color: var(--sers-white) !important;
  border: 1px solid var(--sers-header-muted) !important;
  border-radius: 6px;
  font-family: var(--sers-font-ui);
  box-shadow: none !important;
}
:host .bk-btn.bk-btn-default:hover:not(:disabled) {
  background: var(--sers-trace-grid) !important;
}
:host .bk-btn.bk-btn-default:disabled {
  color: var(--sers-trace-muted) !important;
  border-color: var(--sers-trace-grid) !important;
  opacity: 1 !important;
  cursor: not-allowed;
}
"""


def _token_block() -> str:
    lines = [f"  --sers-{name.replace('_', '-')}: {value};" for name, value in COLORS.items()]
    lines += [f"  --sers-font-{role}: {stack};" for role, stack in FONTS.items()]
    lines += [f"  --sers-{name}: {value};" for name, value in SPACE.items()]
    return "\n".join(lines)


#: DESIGN.md section 6 states the surface uses no decorative animation, and
#: section 8 requires a visible focus state on every interactive control.
#:
#: Panel renders components into shadow roots, so a rule set on the document
#: alone does not reach inside them.  The same declarations are therefore also
#: handed to individual components through ``stylesheets``.  ``prefers-reduced-
#: motion`` is honoured as well, for a viewer whose system asks for it even
#: though this surface never animates by choice.
MOTION_CSS = """
*, *::before, *::after {
  animation: none !important;
  transition: none !important;
  scroll-behavior: auto !important;
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
  }
}
"""

FOCUS_CSS = """
:where(button, [role="button"], a, input, select, textarea, [tabindex]):focus-visible {
  /* :where() has zero specificity; Bokeh's own grey focus style would win. */
  outline: 3px solid var(--sers-accent, #087F78) !important;
  outline-offset: 2px !important;
}
"""


def root_css() -> str:
    """Document-level tokens, typography and the motion and focus rules."""
    return f"""
:root {{
{_token_block()}
}}
body, .bk-root {{
  background: var(--sers-canvas);
  color: var(--sers-ink);
  font-family: var(--sers-font-ui);
}}
{MOTION_CSS}
{FOCUS_CSS}
{_COMPONENT_CLASSES}
"""


def component_css() -> str:
    """The subset that must be repeated inside a component's shadow root."""
    return (
        f":host {{\n{_token_block()}\n}}\n"
        f"{MOTION_CSS}{FOCUS_CSS}{_COMPONENT_CLASSES}{NARROW_SHRINK_CSS}{TABLE_VISIBILITY_CSS}"
        f"{TABLE_SELECTION_CSS}{BUTTON_STATE_CSS}"
    )


def bind_disabled_descriptions(*objects: Any) -> None:
    """Keep Button descriptions on unavailable controls, where they explain a gate.

    Panel 1.9.4 maps ``description`` to a Bokeh Tooltip whose frontend view
    only hides on ``mouseleave``. An async action can rebuild the button while
    its hover timer is live, leaving an enabled button's old description on
    screen. Clearing descriptions whenever a button is enabled removes that
    tooltip model; restoring the original description when it is disabled
    preserves the unavailable-control explanation.

    ``objects`` may be Buttons or owners whose direct attributes are Buttons.
    """
    import panel as pn

    def bind(button: Any) -> None:
        initial_description = button.description

        def sync(_event: Any = None) -> None:
            if button.disabled:
                if button.description is None:
                    button.description = initial_description
            elif button.description is not None:
                button.description = None

        button.param.watch(sync, ["disabled", "description"])
        sync()

    for object_ in objects:
        candidates = (object_,) if isinstance(object_, pn.widgets.Button) else vars(object_).values()
        for candidate in candidates:
            if isinstance(candidate, pn.widgets.Button):
                bind(candidate)
