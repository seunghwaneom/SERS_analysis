"""Deferred plot lifecycle, named peak shifts and per-metal figure tabs."""

from __future__ import annotations

import base64
import io
import weakref
from html import escape
from typing import TYPE_CHECKING, Any, Callable

import panel as pn

from sers_core.multicohort_types import metal_group
from sers_core.ui_text import tr

from .. import theme
from ..plot_cache import LatestPlot

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def defer_plot(
    self: ComparisonSection, lane: str, key: tuple[Any, ...],
    build: Callable[[], Any], publish: Callable[[Any], None], target: pn.Column,
) -> bool:
    """Keep live click handlers free of Matplotlib work and lock waits."""
    document = pn.state.curdoc
    if document is None or document.session_context is None:
        return False
    if lane not in self._plot_jobs:
        owner = weakref.ref(self)

        def is_active():
            section = owner()
            return section is not None and section.render in section.state._subscribers

        self._plot_jobs[lane] = LatestPlot(document, is_active)
    if lane not in self._pending_plots:
        target.objects = [pn.pane.HTML(
            '<p role="status" aria-live="polite" data-plot-pending="1">'
            + escape(tr("Updating plot… The previous plot stays visible until ready. "
                        "You can keep changing selections.",
                        "그림 갱신 중에는 이전 그림이 표시됩니다. 다른 항목을 계속 선택할 수 있습니다.")) + "</p>",
            stylesheets=self._css,
        ), *target.objects]
    target.loading = True
    self._pending_plots[lane] = key
    self._plot_targets[lane] = target

    def failed(exc):
        self._pending_plots.pop(lane, None)
        self._plot_targets.pop(lane, None)
        target.loading = False
        target.objects = [pn.pane.HTML(
            '<p role="alert">' + escape(tr("Plot could not be updated: ", "그림 갱신 실패: ")
                                        + str(exc)) + "</p>", stylesheets=self._css,
        )]

    self._plot_jobs[lane].request(key, build, publish, failed)
    return True


def finish_plot(self: ComparisonSection, lane: str) -> None:
    self._pending_plots.pop(lane, None)
    target = self._plot_targets.pop(lane, None)
    if target is not None:
        target.loading = False
    if lane in self._plot_jobs:
        self._plot_jobs[lane].invalidate()


def render_named_peak_shifts(
    self: ComparisonSection, results: dict[str, Any], labels: dict[str, str],
    ready: tuple[tuple[Any, ...], bytes] | None = None,
) -> None:
    from . import comparison

    key = tuple((cohort, id(result), labels.get(cohort),
                 tuple((region.region.region_id, region.final_decision.peak_names)
                       for region in result.region_results))
                for cohort, result in results.items())
    if key == self._named_peak_key:
        return
    document = pn.state.curdoc
    if document is not None and document.session_context is not None and self.named_peak_card.collapsed:
        self._finish_plot("named")
        self._named_peak_key = None
        return
    if ready is None and self._pending_plots.get("named") == key:
        return
    payload: bytes = b""
    if results:
        from sers_core.named_peak_shift_plotting import build_named_peak_comparison_figure

        results, labels = dict(results), dict(labels)

        def build():
            with comparison.MATPLOTLIB_LOCK:
                figure = build_named_peak_comparison_figure(results, labels)
                try:
                    image = io.BytesIO()
                    figure.savefig(image, format="png", dpi=120)
                    return image.getvalue()
                finally:
                    figure.clear()

        if ready is not None and ready[0] == key:
            payload = ready[1]
        elif self._defer_plot("named", key, build,
                             lambda image: self._render_named_peak_shifts(results, labels, (key, image)),
                             self.named_peak_shifts):
            self._named_peak_key = None
            return
        else:
            payload = build()
    self._finish_plot("named")
    self.named_peak_shifts.clear()
    if not results:
        self.named_peak_shifts.append(theme.wrapping_prose(tr(
            "Stored fitted peak centres are unavailable. Loading does not refit the source.",
            "저장된 피크 중심값이 없습니다. 불러오기 과정에서 다시 피팅하지 않습니다.",
        ), stylesheets=self._css))
    else:
        encoded = base64.b64encode(payload).decode("ascii")
        self.named_peak_shifts.append(pn.pane.HTML(
            '<div class="sers-figure-scroll" style="overflow-x:auto;max-width:100%;">'
            f'<img src="data:image/png;base64,{encoded}" data-named-peak-shifts="1" '
            f'alt="{escape(tr("Named peak relative shifts across regions and folders", "영역·폴더별 지정 피크 상대 이동"), quote=True)}" '
            'style="display:block;width:100%;min-width:680px;height:auto;"></div>',
            stylesheets=self._css, sizing_mode="stretch_width",
        ))
    self._named_peak_key = key


def render_figure(
    self: ComparisonSection, ready: tuple[tuple[Any, ...], tuple[bytes, int]] | None = None,
) -> None:
    from . import comparison

    stored = self.state.stored
    # The molecule choice, inside the side-by-side tab, selects only that
    # figure; the other tabs always show every molecule of the chosen metal
    # group, and each figure's caption says which.
    key = (id(stored), self.metal.value, self.molecule.value, self.figure_tabs.active)
    if key == self._figure_key:
        return
    document = pn.state.curdoc
    if document is not None and document.session_context is not None and self.detail_card.collapsed:
        self._finish_plot("detail")
        self._figure_key = None
        return
    if ready is None and self._pending_plots.get("detail") == key:
        return
    self._finish_plot("detail")
    for column in self.figure_columns:
        column.clear()
    column = self.figure_columns[self.figure_tabs.active]
    if stored is None or self.metal.value is None:
        column.append(theme.wrapping_prose(tr("Figures appear after a completed run or load.",
                                     "실행 완료 또는 불러오기 뒤에 그림을 표시합니다."),
                                           stylesheets=self._css))
    else:
        metal = self.metal.value
        index = self.figure_tabs.active
        molecule = self.molecule.value
        if index >= 3 and molecule is None:
            column.append(theme.wrapping_prose(tr("No applied cohorts for a side-by-side view.",
                                                "나란히 볼 인가 전위 코호트가 없습니다."),
                                               stylesheets=self._css))
            self._figure_key = key
            return
        def build():
            with comparison.MATPLOTLIB_LOCK:
                if index < 2:
                    figure, _rows = comparison.build_slope_figure(stored, metal, "Q1" if index == 0 else "Q2")
                elif index == 2:
                    figure, _rows = comparison.build_shape_figure(stored, metal)
                else:
                    figure, _rows = comparison.build_side_by_side_figure(stored, molecule, metal)
                try:
                    image = io.BytesIO()
                    width_px = round(figure.get_figwidth() * 120)
                    figure.savefig(image, format="png", dpi=120)
                    return image.getvalue(), width_px
                finally:
                    figure.clear()

        if ready is not None and ready[0] == key:
            payload, width_px = ready[1]
        elif self._defer_plot("detail", key, build, lambda image: self._render_figure((key, image)), column):
            self._figure_key = None
            return
        else:
            payload, width_px = build()
        column.append(self._figure_caption(stored, metal, index))
        # An <img> sized by its width leaves no empty band under the figure; on a
        # phone it keeps a readable width and scrolls inside its own box.
        encoded = base64.b64encode(payload).decode("ascii")
        alt = escape(tr("Comparison figure", "비교 그림"))
        column.append(pn.pane.HTML(
            '<div class="sers-figure-scroll" style="overflow-x:auto;max-width:100%;">'
            f'<img src="data:image/png;base64,{encoded}" alt="{alt}" data-comparison-figure="1" '
            f'style="display:block;width:100%;max-width:{width_px}px;'
            f'min-width:{min(720, width_px)}px;height:auto;"></div>',
            sizing_mode="stretch_width", stylesheets=self._css,
        ))
    self._figure_key = key


def figure_caption(self: ComparisonSection, stored: Any, metal: str, index: int) -> pn.pane.HTML:
    """Which molecules and which quantity the shown figure covers."""
    reference_rows = sum(
        len(stored.references.get(entry.reference_id, ())) for entry in stored.request.references
        if metal_group(entry.metal_folder_label) == metal
    )
    if index < 3:
        molecules = ", ".join(dict.fromkeys(
            [entry.molecule for entry in stored.request.cohorts if entry.metal_group == metal]
            + [entry.molecule for entry in stored.request.references
               if metal_group(entry.metal_folder_label) == metal]
        ))
        scope = tr(f"{metal} · all molecules ({molecules})", f"{metal} · 전체 분자 ({molecules})")
        attributes = 'data-figure-scope="all-molecules"'
    else:
        molecule = str(self.molecule.value)
        scope = tr(f"{metal} · {molecule} only", f"{metal} · {molecule}만")
        attributes = 'data-figure-scope="selected-molecule" data-molecule="' + escape(molecule, quote=True) + '"'
    meaning = (
        tr("Region-window C: the centroid in the region window, OLS slope per SPOT ±1 SE. "
           "A different quantity from the model centre.",
           "영역 창 C: 영역 창 안의 무게중심, SPOT별 OLS 기울기 ±1 SE. 모델 중심과 다른 양입니다."),
        tr("Model centre: the stored fitted component centres, GLS slope ±1 SE, one row per "
           "component. A different quantity from region-window C.",
           "모델 중심: 저장된 피팅 성분 중심, GLS 기울기 ±1 SE, 성분마다 한 줄. 영역 창 C와 다른 양입니다."),
        tr("Within-SPOT mean shape on native grids; shading is SPOT spread, not SE.",
           "원래 격자의 SPOT 내 평균 모양; 음영은 SE가 아니라 SPOT 간 퍼짐입니다."),
        tr("Experiments are columns; rows are C slope, model-centre slope, relative A and shape.",
           "실험이 열이고, 행은 C 기울기·모델 중심 기울기·상대 A·모양입니다."),
    )[index]
    if index == 0 and not reference_rows:
        meaning += " " + tr("No reference data for this metal group.", "이 금속 그룹의 참조 자료 없음.")
    return pn.pane.HTML(
        f'<p class="sers-muted-note" {attributes} data-quantity="'
        + ("Q1", "Q2", "Q4", "side-by-side")[index]
        + '" data-metal="' + escape(metal, quote=True) + f'" data-reference-rows="{reference_rows}"><b>'
        + escape(scope) + "</b> · " + escape(meaning) + "</p>",
        stylesheets=self._css, sizing_mode="stretch_width",
    )
