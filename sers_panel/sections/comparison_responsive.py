"""Responsive comparison cards, width measurements and figure tab styles."""

from __future__ import annotations

from typing import Any, cast

import panel as pn
import param

from .. import theme


FIGURE_TABS_WRAP_CSS = f"""
@media (max-width: {theme.NARROW_BREAKPOINT_PX - 1}px) {{
  :host(.bk-above) .bk-headers-wrapper {{
    flex-wrap: wrap;
    overflow-x: hidden;
    min-width: 0;
    max-width: 100%;
  }}
  .bk-tab {{
    white-space: normal;
    overflow-wrap: anywhere;
    min-width: 0;
    max-width: 100%;
    box-sizing: border-box;
  }}
}}
"""

OVERVIEW_DPI = 200
OVERVIEW_HEIGHT_IN = 4.5
OVERVIEW_PROFILE_WIDTHS = (300, 342, 388, 442, 502, 572, 652, 742, 844, 962)
OVERVIEW_TICK_PT = 10.8
OVERVIEW_CAPTION = "brief"
OVERVIEW_GRID_CSS = """
.sers-overview-grid {
  display:grid;
  grid-template-columns:repeat(auto-fit, minmax(min(440px, 100%), 1fr));
  gap:16px;
}
.sers-overview-card {
  overflow-wrap:anywhere;
  container: sers-overview-card / inline-size;
}
.sers-overview-images > img { display:block; width:100%; height:auto; max-width:100%; }
.sers-overview-card:first-child { grid-column:1 / -1; }
@media (width > 1060px) {
  .sers-overview-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
}
"""


class ResponsiveOverview(pn.reactive.ReactiveHTML):
    """Report actual card-width bins, so the server draws only displayed profiles."""

    content = param.ClassSelector(class_=pn.pane.HTML)
    widths = param.Dict(default={}, precedence=-1)
    _rename = {"widths": None}
    _template = '<div id="host" style="width:100%">${content}</div>'

    def __init__(self, object: str = "", **params: Any) -> None:
        # Literal ReactiveHTML strings strip image sources and layout attributes.
        # Use the HTML pane for our generated markup, as the other previews do.
        content = pn.pane.HTML(object, margin=0, sizing_mode="stretch_width",
                               stylesheets=params.get("stylesheets", []))
        super().__init__(content=content, **params)
        self.on_event("host", "overview-widths", self._widths_changed)

    def _init_params(self) -> dict[str, Any]:
        params = super()._init_params()
        # Live view imports create a new ReactiveHTML DataModel class each time.
        # PATCH-DOC cannot register that class in an already open browser. This
        # component needs only DOM events, so reuse Panel's empty data schema,
        # which is registered when Panel loads, before any browser connects.
        params["data"] = pn.reactive.ReactiveHTML._data_model(name=self.name)
        return params

    def _widths_changed(self, event: Any) -> None:
        self.widths = event.data["detail"]

    @property
    def object(self) -> str:
        return cast(pn.pane.HTML, self.content).object

    @object.setter
    def object(self, value: str) -> None:
        cast(pn.pane.HTML, self.content).object = value

    _scripts = {
        "render": """
            state.observer?.disconnect();
            clearTimeout(state.timer);
            state.widths = {};
            const profiles = PROFILE_WIDTHS;
            state.measure = () => {
                const widths = {};
                const root = host.firstElementChild?.shadowRoot;
                for (const card of root?.querySelectorAll('[data-overview-panel]') ?? []) {
                    const width = card.getBoundingClientRect().width;
                    if (width <= 0) continue;
                    widths[card.dataset.overviewPanel] = profiles.reduce(
                        (chosen, lower) => width >= lower ? lower : chosen, profiles[0]);
                }
                if (Object.keys(widths).length &&
                    JSON.stringify(widths) !== JSON.stringify(state.widths)) {
                    state.widths = widths;
                    host.dispatchEvent(new CustomEvent('overview-widths', {detail: widths}));
                }
            };
            state.schedule = () => {
                clearTimeout(state.timer);
                state.timer = setTimeout(state.measure, 120);
            };
            state.observer = new ResizeObserver(state.schedule);
            state.observer.observe(host);
            state.schedule();
        """.replace("PROFILE_WIDTHS", str(list(OVERVIEW_PROFILE_WIDTHS))),
        "after_layout": "if (state.schedule) state.schedule();",
        "remove": "state.observer?.disconnect(); clearTimeout(state.timer);",
    }


OVERVIEW_KEY_CSS = """
.sers-key { container: sers-dataset-key / inline-size; }
.sers-key table { width:100%; table-layout:fixed; border-collapse:collapse; }
.sers-key th, .sers-key td {
  text-align:left; vertical-align:top; padding:2px 6px 2px 0;
}
.sers-key__d, .sers-key__marker { width:4.5em; white-space:nowrap; }
.sers-key__metal, .sers-key__date, .sers-key__state { width:6.5em; white-space:nowrap; }
.sers-key__molecule { overflow-wrap:anywhere; }
@container sers-dataset-key (max-width: 559px) {
  .sers-key table, .sers-key tbody { display:block; }
  .sers-key thead {
    position:absolute; width:1px; height:1px; overflow:hidden;
    clip-path:inset(50%); white-space:nowrap;
  }
  .sers-key tbody tr {
    display:grid; grid-template-columns:auto auto minmax(0,1fr) auto;
    column-gap:8px; padding:4px 0; border-bottom:1px solid var(--sers-border);
  }
  .sers-key td { display:block; width:auto; }
  .sers-key__date { grid-column:1 / 3; }
  .sers-key__state { grid-column:3 / 5; }
  .sers-key td::before { content:attr(data-label) ": "; opacity:.75; }
  .sers-key .sers-key__d::before, .sers-key .sers-key__marker::before { content:none; }
}
"""
