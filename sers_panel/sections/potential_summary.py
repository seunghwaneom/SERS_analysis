"""Read-only summary and convergence of the confirmed A result."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict
from html import escape
from typing import TYPE_CHECKING, Any

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from ..display import region_names, short_record_names
from .potential_labels import _frame, _region_placeholder

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _component_label(component_id: str) -> str:
    """Readable component name; the raw identifier stays in the Details fold."""
    match = re.match(r"component-(\d+)", component_id)
    if match:
        number = int(match.group(1)) + 1
        return tr(f"Component {number}", f"성분 {number}")
    return tr("Component (see Details)", "성분 (상세 참조)")


def _region_names(self: PotentialResponseSection, rows: Any) -> dict[str, str]:
    result = self.state.workflow.result
    ordered = [
        item.region.region_id
        for item in (getattr(result, "region_results", ()) if self._resolved_a() else ())
    ]
    return region_names([*ordered, *(row.region_id for row in rows)])


def _resolved_a(self: PotentialResponseSection) -> bool:
    result = self.state.workflow.result
    return result is not None and result.plan is not None and result.draft is None


def _render_summary(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    result = workflow.result
    resolved = result if (result is not None and result.plan is not None and result.draft is None) else None
    rows = workflow.potential_summary_rows if resolved is not None else ()
    records = resolved.raw_records if resolved is not None else ()
    intensity_unit = ux.display_intensity_unit(
        ux.result_intensity_unit(records, (row.filepath for row in rows)))
    source_record_count = len({row.filepath for row in rows})
    units = {"center_cm1": "cm⁻¹", "height": intensity_unit,
             "area": f"{intensity_unit}·cm⁻¹", "fwhm_cm1": "cm⁻¹"}

    def measurement(row: Any, quantity: str) -> str:
        error = next((value for key, value in (row.standard_errors or ())
                      if key.rsplit(".", 1)[-1] == quantity), None)
        return ux.format_measurement_ko(getattr(row, quantity), error, units[quantity])[0]

    def uncertainty(key: str, value: float) -> str:
        quantity = key.rsplit(".", 1)[-1]
        formatted = ux.format_measurement_ko(None, value, units.get(quantity, ""))[1]
        return f"{key}: {formatted}"

    columns = list(self.summary_table.value.columns)
    names = short_record_names(row.filepath for row in rows)
    # Number regions in the A result's order, as steps 3 and 4 do.
    region_label = self._region_names(rows)
    self.summary_table.value = _frame(({
        "Region": region_label[row.region_id],
        "Component": _component_label(row.component_id),
        "File": names[row.filepath], "SPOT": row.spot,
        "Potential (V)": ux.format_number_ko(row.potential_v, "voltage"),
        "Center (cm⁻¹)": measurement(row, "center_cm1"),
        "Height": measurement(row, "height"),
        "Area": measurement(row, "area"),
        "FWHM (cm⁻¹)": measurement(row, "fwhm_cm1"),
        "Reduced χ²": ux.format_number_ko(row.reduced_chi2, "chi2"),
        "Warnings": " ".join(ux.format_warning_ko(warning).detail_ko
                             for warning in row.warnings),
        "Uncertainty": (tr("no uncertainty", "불확도 없음") if row.standard_errors is None
                        else ", ".join(uncertainty(key, value)
                                       for key, value in row.standard_errors)),
    } for row in rows), columns)
    self.summary_details.object = (
        '<details><summary>'
        + tr("Details · source file paths and warnings", "상세 · 원본 파일 경로와 경고")
        + '</summary><pre>'
        + escape(repr([asdict(row) for row in rows])) + '</pre></details>' if rows else "")
    potentials = len({row.potential_v for row in rows if row.potential_v is not None})
    regions_count = len({row.region_id for row in rows})

    def fact(value: int, en: str, ko: str) -> str:
        return (f'<li class="sers-fact"><span class="sers-fact__value">{value}</span> '
                f'{escape(tr(en, ko))}</li>')

    self.summary_note.object = (
        f'<ul class="sers-facts" aria-label="{escape(tr("Summary", "요약"))}" '
        f'data-source-record-count="{source_record_count}" '
        f'data-component-row-count="{len(rows)}">'
        + fact(source_record_count,
               "raw record" if source_record_count == 1 else "raw records", "원자료 기록")
        + fact(potentials, "potential" if potentials == 1 else "potentials", "전위")
        + fact(regions_count, "region" if regions_count == 1 else "regions", "영역")
        + fact(len(rows), "component row" if len(rows) == 1 else "component rows",
               "성분 행")
        + '</ul><p class="sers-muted-note">'
        + escape(tr("Read-only: the confirmed fit is not recomputed. Records at the "
                    "same potential stay separate, and OCV is left out of the "
                    "trajectories.",
                    "읽기 전용: 확정한 피팅을 다시 계산하지 않습니다. 같은 전위의 "
                    "기록은 따로 유지하고, OCV는 궤적에서 제외합니다."))
        + '</p>'
        if self._resolved_a() else
        '<p class="sers-muted-note">'
        + tr("The table by potential appears once the final A result is confirmed.",
             "A 최종 결과가 확정되면 전위별 표가 나타납니다.")
        + '</p>'
    )
    regions: dict[str, str | None] = {_region_placeholder(): None}
    regions.update({
        name: region_id for region_id, name in self._region_names(rows).items()
    })
    if regions != self.summary_region.options:
        self.summary_region.options = regions
        if self.summary_region.value is None or (
            self.summary_region.value not in regions.values()
        ):
            # Show the first region's figure at once; choosing another
            # region is presentation only.
            self.summary_region.value = next(
                (value for value in regions.values() if value is not None), None)
    self.joint_button.disabled = workflow.busy or not self._resolved_a() or bool(
        workflow.joint_role_proposals)
    self.joint_reason.object = (
        f'<p class="sers-gate-note" role="status">{escape(self.joint_gate_text())}</p>'
    )
    if not workflow.busy:
        self.render_summary_plot()
    self._render_convergence(region_label)


def _render_convergence(self: PotentialResponseSection, region_label: Mapping[str, str]) -> None:
    """Show the completed result's recorded optimizer traces beside its rows."""
    result = self.state.workflow.result
    traces = getattr(result, "optimizer_traces", None)
    if (
        result is self._convergence_result
        and traces is self._convergence_traces
        and self.convergence_pane.object
    ):
        return
    self._convergence_result = result
    self._convergence_traces = traces
    if not self._resolved_a():
        self.convergence_pane.object = ""
        return
    from ..convergence_view import convergence_html

    self.convergence_pane.object = convergence_html(traces, region_label)
