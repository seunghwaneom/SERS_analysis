"""Comparison run and results presentation over published, independent cohort evidence."""

from __future__ import annotations

import weakref
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Callable

import panel as pn

from sers_core import multicohort
from sers_core.comparison_plotting import (
    build_dataset_comparison_figure,
    build_dataset_comparison_panel,
    build_shape_figure,
    build_side_by_side_figure,
    build_slope_figure,
    canonical_comparison_peak,
    comparison_peak_aliases,
    comparison_peak_options,
    overview_styles,
)
from sers_core.comparison_response_plotting import RESPONSE_OVERLAYS, build_comparison_response_panel
from sers_core.display_formatting import format_measurement, format_millivolt, format_wavenumber
from sers_core.multicohort_types import ComparisonRequest, metal_group
from sers_core.plotting import MATPLOTLIB_LOCK
from sers_core.ui_text import tr

from .. import theme
from ..cn_local_view import CNLocalCorrectionView
from ..comparison_state import ComparisonState
from ..display import comparison_progress_lines
from ..folder_preferences import default_folder
from ..plot_cache import LatestPlot, PlotCache
from ..state import SubmitForm
from ..widgets import AccessibleCheckbox
from . import comparison_details, comparison_overview, comparison_response, comparison_selection
from .comparison_intake import IntakeItem, display_label
from .comparison_responsive import (
    FIGURE_TABS_WRAP_CSS,
    OVERVIEW_CAPTION,
    OVERVIEW_DPI,
    OVERVIEW_GRID_CSS,
    OVERVIEW_HEIGHT_IN,
    OVERVIEW_KEY_CSS,
    OVERVIEW_PROFILE_WIDTHS,
    OVERVIEW_TICK_PT,
    ResponsiveOverview,
)
from .comparison_run import ComparisonRun, summary_counts
from .comparison_tables import _display_names, _named_cell as _named_cell, _window_reason as _window_reason
from .comparison_tables import render_cohorts, render_windows
from .comparison_widgets import ComparisonWidgets
from .folder_gallery import FolderPlotGallery

# Existing views import these names directly. Renderers also resolve plot
# builders here so each live window uses its own presentation code.
__all__ = (
    "ComparisonSection", "ResponsiveOverview", "default_output_folder", "default_folder",
    "ComparisonState", "ComparisonRequest", "IntakeItem", "display_label", "metal_group",
    "CNLocalCorrectionView", "FolderPlotGallery", "LatestPlot", "PlotCache", "SubmitForm",
    "AccessibleCheckbox", "theme", "multicohort", "tr", "comparison_progress_lines",
    "format_measurement", "format_millivolt", "format_wavenumber", "MATPLOTLIB_LOCK",
    "build_dataset_comparison_figure", "build_dataset_comparison_panel", "build_shape_figure",
    "build_side_by_side_figure", "build_slope_figure", "build_comparison_response_panel",
    "canonical_comparison_peak", "comparison_peak_aliases", "comparison_peak_options", "overview_styles",
    "RESPONSE_OVERLAYS", "FIGURE_TABS_WRAP_CSS", "OVERVIEW_CAPTION", "OVERVIEW_DPI",
    "OVERVIEW_GRID_CSS", "OVERVIEW_HEIGHT_IN", "OVERVIEW_KEY_CSS", "OVERVIEW_PROFILE_WIDTHS",
    "OVERVIEW_TICK_PT",
)


def default_output_folder(now: datetime | None = None) -> str:
    """A comparison folder under the default data folder that does not exist yet."""
    base = Path(default_folder()) / "output" / "comparisons"
    stem = "comparison-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    folder, suffix = base / stem, 1
    while folder.exists():
        suffix += 1
        folder = base / f"{stem}-{suffix}"
    return str(folder)


class ComparisonSection(ComparisonRun, ComparisonWidgets):
    """No fitting, selection policy, or numerical validation lives in the view."""

    def __init__(
        self, state: ComparisonState, *,
        request_builder: Callable[[], ComparisonRequest] | None = None,
        blocked_reason: Callable[[], str | None] | None = None,
        model_reviews: Any = None,
        current_plan_digests: Callable[[], dict[str, str | None]] | None = None,
        current_membership: Callable[[], dict[str, IntakeItem]] | None = None,
    ) -> None:
        super().__init__(
            state, request_builder=request_builder, blocked_reason=blocked_reason,
            current_plan_digests=current_plan_digests, current_membership=current_membership,
        )
        css = self._css
        self._build_result_widgets(css)
        self._build_overview_widgets(css)
        self._build_response_widgets(css)
        self.cn_local = CNLocalCorrectionView(is_active=lambda owner=weakref.ref(self):
            (section := owner()) is not None and section.render in section.state._subscribers)
        self.response_card = pn.Card(
            self.response_choice, self.response_plot,
            title=tr("Shape, stacking and potential response", "Shape · stacking · 전압 응답 비교"),
            collapsed=False, visible=False, sizing_mode="stretch_width", stylesheets=css,
        )
        self._response_key: tuple[Any, ...] | None = None
        self._plot_jobs: dict[str, LatestPlot] = {}
        self._pending_plots: dict[str, Any] = {}
        self._plot_targets: dict[str, Any] = {}
        self._response_cache = PlotCache()
        self._overview_cache = PlotCache()
        self._plot_source: tuple[Any, dict[str, Any]] | None = None
        self.overview_picture = ResponsiveOverview(
            sizing_mode="stretch_width", stylesheets=[*css, OVERVIEW_GRID_CSS])
        self.overview_picture.param.watch(self._overview_selection_changed, "widths")
        self.response_choice.param.watch(self._response_selection_changed, "value")
        self._overview_key: tuple[Any, ...] | str | None = None
        #: The comparison whose display choices the controls currently hold.
        self._overview_identity: tuple[Any, ...] | None = None
        self._overview_labels: dict[str, str] = {}
        self._peak_signature: tuple[Any, ...] | None = None
        #: The per-metal figures and their controls, folded after the overview.
        self.detail_card = pn.Card(
            self.view_controls, self.figure_tabs,
            title=tr("Detailed comparison · one metal folder group at a time",
                     "상세 비교 · 한 번에 금속 폴더 그룹 하나"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self._figure_key: tuple[Any, ...] | None = None
        self._rendering = False
        self.folder_plots.param.watch(self._folder_fold_changed, "collapsed")
        self.detail_card.param.watch(self._folder_fold_changed, "collapsed")
        self.named_peak_card.param.watch(self._folder_fold_changed, "collapsed")
        self.metal.param.watch(self._selection_changed, "value")
        self.molecule.param.watch(self._selection_changed, "value")
        self.figure_tabs.param.watch(self._selection_changed, "active")
        self.dataset_checks.param.watch(self._overview_selection_changed, "value")
        self.reference_checks.param.watch(self._overview_selection_changed, "value")
        self.show_spots.param.watch(self._overview_selection_changed, "value")
        self.baseline_select.param.watch(self._overview_selection_changed, "value")
        self._build_run_layout(model_reviews)
        # Comparison first: summary, the overview's display choices and figure,
        # then the folded per-metal views, tables, common windows, the folded
        # full record and, last, the folded single-folder plots.
        self._results_layout = pn.Column(
            self.saved_banner, self.stale_banner, self.notice, self.summary,
            self.overview_controls, self.overview, self.response_card,
            self.cn_local.card,
            self.detail_card, self.named_peak_card,
            self.cohort_table, self.references,
            self.window_summary, self.window_details, self.record_card,
            self.folder_plots,
            sizing_mode="stretch_width", stylesheets=css,
        )
        # Single-dataset mode and replay show every part in one tab; the
        # multi-dataset console moves them into steps 1, 4 and 5 instead.
        self._layout = pn.Column(
            self.load_path, self.load_button, self._run_layout, self._results_layout,
            sizing_mode="stretch_width", stylesheets=css,
        )
        state.subscribe(self.render)
        self.render()

    def _selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_figure()

    def render(self) -> None:
        if self._run_output is not None and not self.state.busy:
            # A run that published a result owns its folder; the next run needs a
            # new one. A refused or failed run keeps the analyst's path and notice.
            current = self.output.value.strip()
            if self.state.stored is not None and (
                    current == self._run_output or (current and Path(current).exists())):
                self.output.value = default_output_folder()
            self._run_output = None
        self._rendering = True
        try:
            self._render_run_status()
            request, stored = self.state.request, self.state.stored
            counts = summary_counts(stored)
            self.summary.object = (
                '<h3 class="sers-heading">' + escape(tr("Comparison summary", "비교 요약")) + "</h3><p><b>"
                + escape(tr("Independent analysis per cohort · no pooled estimate across cohorts",
                            "코호트별 독립 분석 · 코호트 간 통합 추정 없음"))
                + "</b></p>" + counts + '<p class="sers-muted-note">' + escape(tr(
                    "Descriptive comparison only. No pooling across SPOTs, cohorts, metals or molecules. "
                    "Metal from folder name, unconfirmed. References have no applied potential. "
                    "Current-cohort review and publication approvals remain separate.",
                    "기술적 비교 전용입니다. SPOT·코호트·금속·분자 간 통합 추정은 하지 않습니다. "
                    "금속은 폴더명이며 미확인입니다. 참조에는 인가 전위가 없습니다. "
                    "현재 코호트 검토·출판 승인은 별개입니다.",
                )) + "</p>"
            )
            entries = () if request is None else request.cohorts
            names = _display_names(request, stored.request if stored else None)
            render_cohorts(self, entries, stored, names)
            render_windows(self, stored, names)
            metals = list(dict.fromkeys(
                [e.metal_group for e in entries]
                + ([metal_group(r.metal_folder_label) for r in request.references] if request else [])
            ))
            self.metal.options = metals
            if self.metal.value not in metals:
                self.metal.value = metals[0] if metals else None
            molecules = list(dict.fromkeys(e.molecule for e in entries))
            self.molecule.options = molecules
            if self.molecule.value not in molecules:
                self.molecule.value = molecules[0] if molecules else None
            plot_labels = comparison_selection.dataset_labels(self)
            self.folder_gallery.update(
                self.state.folder_results, plot_labels, saved=self.state.saved, busy=self.state.busy,
                finished=self.state.stored is not None, defer_preview=self.folder_plots.collapsed)
            self._render_named_peak_shifts(self.state.folder_results, plot_labels)
            self._sync_overview_controls(plot_labels)
        finally:
            self._rendering = False
        self._render_overview()
        self._render_figure()

    def _folder_fold_changed(self, event: Any) -> None:
        if not event.new and not self._rendering:
            self.render()

    def _overview_selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._rendering = True
            try:
                self._sync_extra_peak_choices()
            finally:
                self._rendering = False
            self._render_overview()

    def _dataset_order(self) -> tuple[str, ...]:
        return comparison_selection.dataset_order(self)

    def _dataset_position_changed(self, cohort_id: str, event: Any) -> None:
        comparison_selection.dataset_position_changed(self, cohort_id, event)

    def _sync_extra_peak_choices(self) -> None:
        comparison_selection.sync_extra_peak_choices(self)

    def _selected_overview_peaks(self) -> dict[str, Any]:
        return comparison_selection.selected_overview_peaks(self)

    def _sync_overview_controls(self, labels: dict[str, str]) -> None:
        comparison_selection.sync_overview_controls(self, labels)

    def _response_series_label(self, row: dict[str, Any]) -> str:
        return comparison_response.response_series_label(self, row)

    def _response_selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_response()

    def _render_response(self, ready=None) -> None:
        comparison_response.render_response(self, ready)

    def _render_overview(self, ready=None) -> None:
        comparison_overview.render_overview(self, ready)

    def _defer_plot(self, lane, key, build, publish, target) -> bool:
        return comparison_details.defer_plot(self, lane, key, build, publish, target)

    def _finish_plot(self, lane):
        comparison_details.finish_plot(self, lane)

    def _render_named_peak_shifts(self, results: dict[str, Any], labels: dict[str, str], ready=None) -> None:
        comparison_details.render_named_peak_shifts(self, results, labels, ready)

    def _render_figure(self, ready=None) -> None:
        comparison_details.render_figure(self, ready)

    def _figure_caption(self, stored: Any, metal: str, index: int) -> pn.pane.HTML:
        return comparison_details.figure_caption(self, stored, metal, index)

    def results_layout(self) -> pn.Column:
        """The published or loaded comparison: states, windows, figures, references."""
        return self._results_layout

    def layout(self) -> pn.Column:
        """Loader, run and results together, for the single-dataset compare tab."""
        return self._layout
