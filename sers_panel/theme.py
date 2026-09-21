"""The DESIGN.md contract expressed for the browser surface.

``DESIGN.md`` is the versioned source of truth for these values.  This module
and ``sers_local_gui.frames.COLORS`` are its two authorised implementations, and
``tests/test_design_palette.py`` fails when they drift apart.  Add a colour to
the DESIGN.md table before using it here.
"""

from __future__ import annotations

from typing import Any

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

#: DESIGN.md section 4 gives the desktop minimum; the browser keeps the intent.
MIN_VIEWPORT = (1160, 900)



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
  font-family: var(--sers-font-data);
  font-size: 11px;
  letter-spacing: .14em;
  color: var(--sers-header-muted);
}
.sers-status {
  display: flex;
  align-items: center;
  gap: var(--sers-space-2);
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
  font-family: var(--sers-font-data);
  font-size: 11px;
  font-weight: bold;
  /* Not --sers-muted: muted on canvas measures 4.28:1, below the 4.5:1 that
     DESIGN.md section 8 sets for normal text, and 11px is not large text.
     This word is the non-colour carrier of the state, so it must be legible. */
  color: var(--sers-ink);
}
.sers-heading {
  font-family: var(--sers-font-display);
  font-size: 14px;
  font-weight: bold;
  color: var(--sers-ink);
  margin: var(--sers-space-4) 0 var(--sers-space-2) 0;
}
.sers-muted-note {
  font-family: var(--sers-font-ui);
  font-size: 13px;
  /* muted on canvas is 4.28:1, under the 4.5:1 for normal text, so supporting
     copy stays on ink and relies on size rather than colour to recede. */
  color: var(--sers-ink);
  margin: var(--sers-space-2) 0;
}
.sers-evidence {
  font-family: var(--sers-font-data);
  font-size: 12px;
  color: var(--sers-ink);
  background: var(--sers-surface-alt);
  border: 1px solid var(--sers-border);
  padding: var(--sers-space-2);
  overflow-x: auto;
}
.sers-error {
  background: var(--sers-danger-soft);
  border: 1px solid var(--sers-danger);
  color: var(--sers-ink);
  padding: var(--sers-space-3);
  font-family: var(--sers-font-ui);
  white-space: pre-wrap;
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
  outline: 3px solid var(--sers-accent, #087F78);
  outline-offset: 2px;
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
        f"{MOTION_CSS}{FOCUS_CSS}{_COMPONENT_CLASSES}"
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
