"""Render and cache the additional comparison plot for the current display choices."""

from __future__ import annotations

import base64
import io
from html import escape
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from .comparison_response_notes import response_notes
from .comparison_response_table import response_table

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def response_series_label(self: ComparisonSection, row: dict[str, Any]) -> str:
    from .comparison import comparison_peak_options

    cohort_id = str(row["cohort"])
    label = self._overview_labels.get(cohort_id, cohort_id)
    if self.state.stored is not None and row.get("selected_peak") is not None:
        options = comparison_peak_options(self.state.stored, self.state.folder_results)
        peak_map = dict(options.get(cohort_id, ()))
        selected_key = row["selected_peak"]
        peak = (
            peak_map[selected_key]
            if selected_key in peak_map
            else tr("Unavailable peak", "사용할 수 없는 피크")
        )
        label += " · " + peak
    return label


def render_response(
    self: ComparisonSection, ready: tuple[tuple[Any, ...], tuple[list[bytes], list[dict[str, Any]], int]] | None = None,
) -> None:
    from . import comparison

    stored = self.state.stored
    self.response_card.visible = stored is not None
    if stored is None:
        self._finish_plot("response")
        self._finish_plot("overview")
        self.response_plot.objects = []
        self._response_key = None
        self._response_cache.clear()
        self._overview_cache.clear()
        self._plot_source = None
        return
    results = self.state.folder_results
    previous = self._plot_source
    if (previous is None or previous[0] is not stored or previous[1].keys() != results.keys()
            or any(previous[1][key] is not result for key, result in results.items())):
        self._response_cache.clear()
        self._overview_cache.clear()
        self._plot_source = (stored, dict(results))
    selected = self._selected_overview_peaks()
    visible = tuple(entry.cohort_id for entry in stored.request.cohorts
                    if entry.cohort_id in self.dataset_checks.value)
    baseline = self.baseline_select.value or (None, None)
    panel = self.response_choice.value
    order = self._dataset_order()
    key = (id(stored), tuple((k, id(v)) for k, v in sorted(results.items())), panel,
           tuple(comparison.comparison_peak_options(stored, results).items()),
           tuple(sorted(selected.items())), visible, baseline, self.show_spots.value,
           self.folder_gallery.voltage_domain, tuple(sorted(self._overview_labels.items())),
           tr("en", "ko"), comparison.OVERVIEW_DPI, order)
    if key == self._response_key:
        return
    kwargs: dict[str, Any] = {
        "selected_peaks": selected, "visible_cohort_ids": visible,
        "baseline_cohort_id": baseline[0], "baseline_peak": baseline[1],
        "show_spots": self.show_spots.value, "voltage_domain": self.folder_gallery.voltage_domain,
    }
    if order != tuple(entry.cohort_id for entry in stored.request.cohorts):
        kwargs["cohort_order"] = order
    cached = self._response_cache.get(key)
    if ready is not None and ready[0] == key:
        cached = ready[1]
    if cached is None:
        def render_width(width: float):
            figure, ledger = comparison.build_comparison_response_panel(
                stored, results, panel, width_in=width, **kwargs)
            try:
                image = io.BytesIO()
                figure.savefig(image, format="png", dpi=comparison.OVERVIEW_DPI)
                return image.getvalue(), ledger, round(figure.get_figwidth() * 120)
            finally:
                figure.clear()

        def build():
            with comparison.MATPLOTLIB_LOCK:
                narrow = render_width(3.75)[0]
                wide, ledger, display_width_px = render_width(11.0)
            return [narrow, wide], ledger, display_width_px

        if self._defer_plot("response", key, build,
                            lambda value: self._render_response((key, value)), self.response_plot):
            self._response_key = None
            return
        cached = build()
    self._finish_plot("response")
    self._response_cache.put(key, cached, sum(map(len, cached[0])))
    images, ledger, display_width_px = cached
    encoded = [base64.b64encode(data).decode("ascii") for data in images]
    plot_title = next(label for label, value in self.response_choice.options.items() if value == panel)
    image_style = "width:100%;height:auto"
    if panel in ("shape_stacking", "relative_force_constant"):
        image_style += f";max-width:{display_width_px}px;display:block;margin:0 auto"
    picture = pn.pane.HTML(
        f'<picture data-response-panel="{escape(panel, quote=True)}">'
        f'<source media="(max-width: 650px)" srcset="data:image/png;base64,{encoded[0]}">'
        f'<img style="{image_style}" src="data:image/png;base64,{encoded[1]}" '
        f'alt="{escape(plot_title, quote=True)}"></picture>',
        sizing_mode="stretch_width", stylesheets=self._css,
    )
    download = pn.widgets.FileDownload(
        callback=lambda: io.BytesIO(images[1]), filename=f"comparison-{panel}.png", embed=True,
        label=tr("Download this plot", "이 플롯 내려받기"), stylesheets=self._css,
    )
    notes = response_notes(panel, ledger)
    summary = response_table(self, panel, ledger)
    self.response_plot.objects = [theme.wrapping_prose(notes, stylesheets=self._css), picture,
                                  download, pn.pane.HTML(summary, sizing_mode="stretch_width")]
    self._response_key = key
