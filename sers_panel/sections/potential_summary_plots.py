"""Potential trajectories and SPOT means for the selected confirmed region."""
from __future__ import annotations

import base64
import io
from html import escape
from typing import TYPE_CHECKING

from sers_core.publication_export import FixedPageSpec
from sers_core.ui_text import tr

from ..display import model_label

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def render_summary_plot(self: PotentialResponseSection) -> None:
    """Plot confirmed A rows without invoking either fitter."""
    self._render_summary_spot_mean()
    workflow = self.state.workflow
    region_id = self.summary_region.value
    family = self.summary_family.value
    result = workflow.result
    key = (id(result), region_id, family)
    if key == self._summary_plot_key or workflow.busy:
        return
    self._summary_plot_key = key
    self.summary_plot.object = ""
    if result is None or result.plan is None or result.draft is not None or region_id is None:
        return
    from sers_core.plotting import MATPLOTLIB_LOCK, _result_intensity_units
    from sers_core.reviewed_a_publication import (
        AFigureSelection,
        _render_figure,
        _resolved_rows,
        _selected_center_quantification,
    )
    from sers_core.visuals import PublicationStyle, publication_rc_context

    rows = [row for row in workflow.potential_summary_rows if row.region_id == region_id]
    if not rows:
        return
    selection = AFigureSelection(
        family, region_id, f"{rows[0].model_family}/{rows[0].component_count}",
        tuple(dict.fromkeys(row.filepath for row in rows)),
        tuple(range(rows[0].component_count)),
    )
    try:
        quantification = _selected_center_quantification(result, selection)
        with MATPLOTLIB_LOCK, publication_rc_context(PublicationStyle(font_size=8.0)):
            figure = _render_figure(
                selection, _resolved_rows(result, selection), FixedPageSpec(180, 180),
                intensity_units=_result_intensity_units(result),
                center_quantification=quantification,
            )
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=120)
            figure.clear()
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        # The figure now opens with the first region, so a result that
        # cannot be drawn says why instead of breaking the whole step.
        self.summary_plot.object = (
            '<div class="sers-error" role="alert">'
            + escape(tr("This figure could not be drawn: ", "이 그림을 그릴 수 없습니다: "))
            + escape(str(error)) + "</div>"
        )
        return
    # The figure is the publication renderer step 6 saves, so its title keeps the
    # stored IDs; this line names the same region and model as the rest of the page.
    region_label = {
        value: label for label, value in self.summary_region.options.items()
    }.get(region_id, region_id)
    caption = tr(
        f"{region_label} · {model_label(rows[0].model_family, rows[0].component_count)}"
        " · the figure title shows the stored IDs",
        f"{region_label} · {model_label(rows[0].model_family, rows[0].component_count)}"
        " · 그림 제목은 저장된 ID를 표시합니다",
    )
    quantification_note = ""
    if (family == "potential_position_intensity" and quantification is not None
            and quantification.center_quantification == "withheld"):
        reasons = ", ".join(dict.fromkeys(quantification.reasons))
        quantification_note = (
            '<div class="sers-warning" role="status" '
            'data-center-quantification="withheld">'
            + escape(tr(
                "Center quantification withheld. Diagnostic points and local errors "
                "remain visible; center trajectories are not connected. Reasons: ",
                "중심 정량 보류. 진단용 점과 local SE를 표시하며 중심 궤적은 연결하지 "
                "않습니다. 사유: ",
            )) + escape(reasons) + '</div>'
        )
    self.summary_plot.object = (
        quantification_note
        + f'<p class="sers-muted-note">{escape(caption)}</p>'
        f'<img alt="{escape(tr("Confirmed A result by potential", "A 확정 결과 전위별 그림"))}" '
        # A 180 mm square page: capped so the table below stays in reach.
        'style="width:100%;max-width:720px;height:auto;" '
        f'src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode("ascii")}">'
    )


def _render_summary_spot_mean(self: PotentialResponseSection) -> None:
    """The confirmed A fits of the chosen region averaged over SPOTs at each potential.

    Display only: the A result's own per-record curves, no refit.
    """
    workflow = self.state.workflow
    region_id = self.summary_region.value
    result = workflow.result
    key = (id(result), region_id)
    if key == self._summary_spot_mean_key or workflow.busy:
        return
    self._summary_spot_mean_key = key
    self.summary_spot_mean.object = ""
    if result is None or not self._resolved_a() or region_id is None:
        return
    from sers_core.plotting import (
        MATPLOTLIB_LOCK,
        build_spot_mean_voltage_fit_figure,
        headless_figures,
        spot_mean_voltage_view,
    )

    title = escape(tr("Mean over SPOTs by potential · observed and fit",
                      "전위별 SPOT 평균 · 관측과 피팅"))
    try:
        with MATPLOTLIB_LOCK:
            view = spot_mean_voltage_view(result, region_id)
            if not any(row["reason"] is None for row in view["rows"]):
                reasons = sorted({str(row["reason"]) for row in view["rows"]})
                self.summary_spot_mean.object = (
                    f'<p class="sers-muted-note">{title}: '
                    + escape(tr("not drawn for this region · ", "이 영역에서는 그리지 않음 · "))
                    + escape("; ".join(reasons) or tr(
                        "no fit of a SPOT's whole potential set",
                        "SPOT의 전위 묶음 피팅이 없습니다"))
                    + "</p>")
                return
            with headless_figures():
                figure = build_spot_mean_voltage_fit_figure(result, region_id)
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=120)
            figure.clear()
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        self.summary_spot_mean.object = (
            '<div class="sers-error" role="alert">'
            + escape(tr("This figure could not be drawn: ", "이 그림을 그릴 수 없습니다: "))
            + escape(str(error)) + "</div>"
        )
        return
    self.summary_spot_mean.object = (
        f'<details class="sers-figure-fold" open><summary><b>{title}</b> · '
        f'<span class="sers-role-card__id">{escape(tr("display only", "표시 전용"))}</span>'
        f'</summary><img alt="{title}" style="width:100%;max-width:720px;height:auto;" '
        f'src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode("ascii")}">'
        '</details>'
    )
