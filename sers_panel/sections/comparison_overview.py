"""Cache width-specific overview panels and export the current selection snapshot."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.comparison_plotting import overview_styles
from sers_core.ui_text import tr

from .. import theme
from .comparison_overview_markup import (
    overview_caption,
    overview_cards,
    overview_reasons,
    update_dataset_key,
)

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def render_overview(
    self: ComparisonSection, ready: tuple[tuple[Any, ...], dict[str, Any]] | None = None,
) -> None:
    from . import comparison

    self._render_response()
    stored = self.state.stored
    self.cn_local.update(
        self.state.folder_results if stored is not None else {},
        labels=self._overview_labels,
        styles=overview_styles(stored) if stored is not None else {},
        visible=tuple(self.dataset_checks.value),
        unavailable={status.item_id: "; ".join(status.reasons) or status.state
                     for status in (stored.statuses if stored is not None else ())
                     if status.state != "resolved"},
        busy=self.state.busy,
    )
    if stored is None:
        if self._overview_key != "pending":
            self.overview.objects = [theme.wrapping_prose(tr(
                "The dataset comparison overview appears after a completed run or load.",
                "자료 비교 개요는 실행 완료 또는 불러오기 뒤에 표시됩니다.",
            ), stylesheets=self._css)]
            self._overview_key = "pending"
        return
    results = self.state.folder_results
    names = self._overview_labels
    chosen = set(self.dataset_checks.value)
    order = self._dataset_order()
    order_options: dict[str, Any] = ({"cohort_order": order}
                     if order != tuple(entry.cohort_id for entry in stored.request.cohorts) else {})
    visible = tuple(e.cohort_id for e in stored.request.cohorts if e.cohort_id in chosen)
    chosen_references = set(self.reference_checks.value)
    references = tuple(e.reference_id for e in stored.request.references
                       if e.reference_id in chosen_references)
    peaks = self._selected_overview_peaks()
    show_spots = self.show_spots.value
    baseline = self.baseline_select.value
    baseline_cohort_id, baseline_peak = baseline if baseline is not None else (None, None)
    domain = self.folder_gallery.voltage_domain
    update_dataset_key(self, stored, chosen, order, show_spots)

    # Stored object, published results, canonical visible ids, full local keys,
    # labels and language: anything else is a redraw of the same evidence.
    setattr(self.overview_picture, "profiles", list(comparison.OVERVIEW_PROFILE_WIDTHS))
    widths: dict[str, int | float] = {
        panel: (
            measured
            if isinstance((measured := self.overview_picture.widths.get(panel)), (int, float))
            and not isinstance(measured, bool)
            and measured in comparison.OVERVIEW_PROFILE_WIDTHS
            else comparison.OVERVIEW_PROFILE_WIDTHS[0]
        )
        for panel in ("position", "shift", "spectrum")
    }
    key = (
        id(stored), tuple((cohort_id, id(results[cohort_id])) for cohort_id in sorted(results)),
        tuple(comparison.comparison_peak_options(stored, results).items()),
        visible, references, tuple(sorted(peaks.items())), tuple(sorted(names.items())),
        tr("en", "ko"), show_spots, order,
        (comparison.OVERVIEW_PROFILE_WIDTHS, comparison.OVERVIEW_HEIGHT_IN, comparison.OVERVIEW_DPI,
         comparison.OVERVIEW_TICK_PT, comparison.OVERVIEW_CAPTION),
        baseline_cohort_id, baseline_peak, domain,
        tuple(widths.items()),
    )
    if key == self._overview_key:
        return
    prepared = {
        panel: self._overview_cache.get((key[:-1], panel, width))
        for panel, width in widths.items()
    }
    if ready is not None and ready[0] == key:
        prepared.update(ready[1])
    missing = {panel: widths[panel] for panel, value in prepared.items() if value is None}
    if missing:
        def build():
            rendered = {}
            with comparison.MATPLOTLIB_LOCK:
                for panel, width in missing.items():
                    figure, panel_rows = comparison.build_dataset_comparison_panel(
                        stored, results, panel, width_in=width / 80, height_in=comparison.OVERVIEW_HEIGHT_IN,
                        visible_cohort_ids=visible, selected_peaks=peaks,
                        visible_reference_ids=references, show_spots=show_spots,
                        baseline_cohort_id=baseline_cohort_id, baseline_peak=baseline_peak,
                        voltage_domain=domain,
                        caption=comparison.OVERVIEW_CAPTION, tick_pt=comparison.OVERVIEW_TICK_PT, **order_options)
                    image = io.BytesIO()
                    try:
                        figure.savefig(image, format="png", dpi=comparison.OVERVIEW_DPI)
                    finally:
                        figure.clear()
                    rendered[panel] = (image.getvalue(), panel_rows)
            return rendered

        def publish(rendered):
            # Keep cached panels in this snapshot even if the LRU evicts them.
            self._render_overview((key, {**prepared, **rendered}))

        if self._defer_plot("overview", key, build, publish, self.overview):
            self._overview_key = None
            return
        prepared.update(build())
    self._finish_plot("overview")
    for panel, cached in prepared.items():
        self._overview_cache.put((key[:-1], panel, widths[panel]), cached, len(cached[0]))
    cards, rows = overview_cards(prepared, widths, visible)

    def composed_download() -> io.BytesIO:
        image = io.BytesIO()
        with comparison.MATPLOTLIB_LOCK:
            figure, _rows = comparison.build_dataset_comparison_figure(
                stored, results, visible_cohort_ids=visible, selected_peaks=peaks,
                visible_reference_ids=references, show_spots=show_spots,
                baseline_cohort_id=baseline_cohort_id, baseline_peak=baseline_peak,
                voltage_domain=domain, **order_options)
            try:
                figure.savefig(image, format="png", dpi=comparison.OVERVIEW_DPI)
            finally:
                figure.clear()
        image.seek(0)
        return image

    export_task = None

    async def async_composed_download() -> io.BytesIO:
        # FileDownload awaits this callback before transferring its bytes.
        # Only the immutable selection snapshot reaches the worker.
        nonlocal export_task
        if export_task is None:
            export_task = asyncio.create_task(asyncio.to_thread(composed_download))
        download.loading = download.disabled = True
        try:
            result = await asyncio.shield(export_task)
            return io.BytesIO(result.getvalue())
        except Exception:
            export_task = None
            raise
        finally:
            download.loading = download.disabled = False

    document = pn.state.curdoc
    download = pn.widgets.FileDownload(
        callback=(async_composed_download if document is not None and document.session_context is not None
                  else composed_download), filename="dataset-comparison.png",
        label=tr("Download composed figure", "통합 그림 내려받기"), stylesheets=self._css)
    caption = overview_caption(self, stored, visible, references)
    picture = self.overview_picture
    picture.object = (
        '<div class="sers-overview-grid" data-overview-figure="1">'
        + "".join(cards) + "</div>"
    )
    reasons = overview_reasons(rows, names)
    self.overview.objects = [caption, picture, download, pn.pane.HTML(
        reasons, stylesheets=self._css, sizing_mode="stretch_width")]
    self._overview_key = key
