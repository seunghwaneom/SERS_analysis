"""Background-first per-record and descriptive selected-SPOT views."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from io import BytesIO
from typing import Any

import pandas as pd
import panel as pn

from sers_core import workspace_ux as ux
from sers_core.spot_combination import spot_record_id
from sers_core.ui_text import tr

from .. import theme
from ..display import baseline_label, spot_column_titles
from ..state import SelectionTracker, SessionState

#: Korean words for the baseline solver's stop codes; English shows the code.
_TERMINATION_KO = {
    "iteration_limit": "반복 한도 도달",
    "fixed_iteration_limit": "고정 반복 횟수 도달",
    "insufficient_negative_residuals": "음의 잔차 부족",
}

def display_modes() -> dict[str, str]:
    return {
        tr("Background-removed mean (same as candidate search)",
           "배경 제거 후 평균 (후보 탐색과 동일)"): "baseline",
        tr("Raw intensity (display only)", "원 강도 (표시 전용)"): "raw",
        tr("Endpoint-proportional scaling (display only)",
           "끝점 강도 비례 맞춤 (표시 전용)"): "endpoint",
    }
SPOT_COLUMNS = ["spot_id", "SPOT", "원 스펙트럼 수", "전위 수"]


class SummarySection:
    """SPOT checklist, display processing, the built figure and its archive."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.tracker = SelectionTracker("spot_id")
        self._rows: list[dict[str, Any]] = []
        self._records_key: tuple[int, ...] = ()
        self._summary: Any = None
        self._built_inputs: tuple[Any, ...] | None = None
        self._build_error_inputs: tuple[Any, ...] | None = None
        self._restoring_selection = False
        self._record_preview_key: tuple[Any, ...] | None = None
        css = [theme.component_css()]
        self.record_select = pn.widgets.Select(
            label=tr("Corrected record", "보정 기록"), options={},
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.record_select.param.watch(lambda _event: self._render_record(), "value")
        self.record_preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.record_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.record_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.table = pn.widgets.Tabulator(
            pd.DataFrame(columns=SPOT_COLUMNS),
            selectable="checkbox", hidden_columns=["spot_id"], show_index=False,
            titles=spot_column_titles(),
            page_size=10, pagination="local", disabled=True, sizing_mode="stretch_width",
            stylesheets=css, configuration=theme.tabulator_configuration(),
        )
        self.table.param.watch(self._on_selection, "selection")

        self.display_select = pn.widgets.Select(
            label=tr("SPOT mean display", "SPOT 평균 표시 방식"),
            options=display_modes(), value="baseline",
            stylesheets=css)
        self.low_target = pn.widgets.FloatInput(
            label=tr("Low-wavenumber endpoint target (counts)",
                     "낮은 파수 끝점 목표 강도 (counts)"),
            value=300.0, stylesheets=css)
        self.high_target = pn.widgets.FloatInput(
            label=tr("High-wavenumber endpoint target (counts)",
                     "높은 파수 끝점 목표 강도 (counts)"),
            value=150.0, stylesheets=css)
        self.edge_width = pn.widgets.FloatInput(
            label=tr("Endpoint window (cm⁻¹; 0 = one point)", "끝점 창 폭 (cm⁻¹; 0=한 점)"),
            value=5.0, start=0.0, stylesheets=css)

        self.build_button = pn.widgets.Button(
            label=tr("Build the selected SPOT mean figure", "선택한 SPOT 평균 그림 만들기"),
            disabled=True, stylesheets=css,
            description=tr("Apply a cohort and check at least one SPOT.",
                           "코호트를 적용하고 SPOT을 하나 이상 체크해야 합니다."))
        self.build_button.on_click(self._on_build)
        self.build_error = pn.pane.HTML("", sizing_mode="stretch_width", stylesheets=css)

        self.figure = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.stale_notice = pn.pane.HTML("", sizing_mode="stretch_width", stylesheets=css)
        self.display_select.param.watch(lambda _event: self.render(), "value")
        for widget in (self.low_target, self.high_target, self.edge_width):
            widget.param.watch(lambda _event: self._sync_button(), "value")
        self.download = pn.widgets.FileDownload(
            callback=self._archive, filename="spot-mean-review.zip",
            label=tr("Save PNG·PDF·SVG·CSV·processing record", "PNG·PDF·SVG·CSV·처리 기록 저장"),
            disabled=True, stylesheets=css)

        self.state.subscribe(self.render)
        self.render()

    # -- selection identity --------------------------------------------

    def _on_selection(self, _event: Any) -> None:
        if self._restoring_selection:
            return
        self.tracker.remember(self._rows, list(self.table.selection or ()))
        self._sync_button()
        if self.display_select.value == "baseline" and self.blocked_reason() is None:
            self._try_build()

    def selected_ids(self) -> tuple[str, ...]:
        return self.tracker.selected_ids(self._rows)

    def current_inputs(self) -> tuple[Any, ...]:
        """Every input that determines the built mean; a mismatch makes it stale."""
        workflow = self.state.workflow
        mode = self.display_select.value
        inputs: tuple[Any, ...] = (self._records_key, self.selected_ids(), mode)
        if mode == "baseline":
            inputs += (id(workflow.background),)
        elif mode == "endpoint":
            inputs += (float(self.low_target.value), float(self.high_target.value),
                       float(self.edge_width.value))
        return inputs

    def is_stale(self) -> bool:
        return self._summary is not None and self._built_inputs != self.current_inputs()

    # -- building ------------------------------------------------------

    def blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return tr("The mean figure can be built after the running operation "
                      "finishes or is cancelled.",
                      "계산이 끝나거나 취소된 뒤에 평균 그림을 만들 수 있습니다.")
        if not workflow.records:
            return tr("Load the data and apply a cohort first.",
                      "먼저 자료를 불러오고 코호트를 적용하세요.")
        if not self.selected_ids():
            return tr("Check at least one SPOT to average.", "평균할 SPOT을 하나 이상 체크하세요.")
        if self.display_select.value == "baseline" and workflow.background is None:
            return tr("The background-removal result must be ready after the cohort is applied.",
                      "코호트 적용 뒤 배경 제거 결과가 준비되어야 합니다.")
        return None

    def _on_build(self, _event: Any) -> None:
        if self.blocked_reason() is not None:
            return
        self.state.execute(self._build, tr("SPOT mean figure", "SPOT 평균 그림"),
                           background=False)
        if self.state.notice:
            self._build_error_inputs = self.current_inputs()
            self.build_error.object = (
                '<div class="sers-error" role="alert"><strong>'
                + escape(tr("The mean figure could not be built.", "평균 그림을 만들지 못했습니다."))
                + f'</strong> {escape(self.state.notice)} '
                + escape(tr(
                    "A previous figure, if shown, does not reflect the current settings. "
                    "Raw-intensity display or other processing settings can be used.",
                    "이전 그림이 있다면 현재 설정의 결과가 아닙니다. "
                    "원 강도 표시 또는 다른 처리 설정을 사용할 수 있습니다.",
                ))
                + "</div>"
            )
        else:
            self._build_error_inputs = None
            self.build_error.object = ""

    def _try_build(self) -> None:
        try:
            self._build()
        except (ValueError, RuntimeError) as error:
            self._summary = None
            self._built_inputs = None
            self._build_error_inputs = self.current_inputs()
            self.build_error.object = f'<div class="sers-error" role="alert">{escape(str(error))}</div>'
            self._render_summary()
        else:
            self._build_error_inputs = None
            self.build_error.object = ""

    def _build(self) -> None:
        workflow = self.state.workflow
        inputs = self.current_inputs()
        mode = self.display_select.value
        if mode == "baseline":
            from sers_core.discovery_background import summarize_discovery_background

            self._summary = summarize_discovery_background(workflow.background, self.selected_ids())
        else:
            from sers_core.spot_summary import summarize_spots

            targets = ((float(self.low_target.value), float(self.high_target.value))
                       if mode == "endpoint" else None)
            self._summary = summarize_spots(
                tuple(workflow.records), self.selected_ids(), endpoint_targets=targets,
                endpoint_window_cm1=float(self.edge_width.value),
            )
        self._built_inputs = inputs
        self._render_summary()

    def _archive(self) -> BytesIO:
        from sers_core.spot_summary import spot_summary_zip

        if self._summary is None:
            raise ValueError(tr("There is no SPOT mean to save. Build the figure first.",
                                "저장할 SPOT 평균이 없습니다. 먼저 그림을 만드세요."))
        if self.is_stale():
            raise ValueError(tr(
                "The SPOT selection or processing settings changed after the figure "
                "was built. Build it again before saving.",
                "SPOT 선택이나 처리 설정이 그림 생성 뒤 바뀌었습니다. 다시 만든 뒤 저장하세요.",
            ))
        return BytesIO(spot_summary_zip(self._summary))

    # -- rendering -----------------------------------------------------

    def _spot_rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in ux.spot_rows(self.state.workflow.records, spot_record_id)]

    def render(self) -> None:
        workflow = self.state.workflow
        key = tuple(id(record) for record in workflow.records)
        rows = self._spot_rows()
        if rows != self._rows:
            self._restoring_selection = True
            try:
                self._rows = rows
                self.table.value = pd.DataFrame(rows) if rows else pd.DataFrame(columns=SPOT_COLUMNS)
                # New rows default to every SPOT; a rebuild keeps the remembered ids.
                indices = self.tracker.indices_for(rows) if key == self._records_key else list(range(len(rows)))
                self.table.selection = indices
                self.tracker.remember(rows, indices)
            finally:
                self._restoring_selection = False
        if key != self._records_key:
            # The selected records changed underneath the figure; it is stale.
            self._records_key = key
            self._summary = None
            self._render_summary()
        background = workflow.background
        options = {
            f"{index + 1} · {Path(trace.filepath).name} · {Path(trace.spot_id).name}": index
            for index, trace in enumerate(background.traces if background is not None else ())
        }
        self.record_details.object = (
            f'<details><summary>{escape(tr("Details · corrected record paths", "상세 · 보정 기록 경로"))}</summary><pre>'
            + escape(repr([(trace.filepath, trace.spot_id)
                           for trace in background.traces])) + '</pre></details>'
            if background is not None else "")
        if options != self.record_select.options:
            self.record_select.options = options
            if self.record_select.value not in options.values():
                self.record_select.value = next(iter(options.values()), None)
        self._render_record()
        if self.display_select.value == "baseline" and self.blocked_reason() is None:
            if self._summary is None or self.is_stale():
                self._try_build()
            else:
                self._render_summary()  # Candidate markers can arrive after discovery.
        self._sync_button()

    def _render_record(self) -> None:
        workflow = self.state.workflow
        background = workflow.background
        index = self.record_select.value
        if background is None or index is None or not 0 <= index < len(background.traces):
            self._record_preview_key = None
            self.record_preview.object = ""
            self.record_status.object = ""
            return
        if workflow.busy:
            self.record_status.object = (
                '<p class="sers-muted-note">'
                + escape(tr("Busy · keeping the previous preview.", "작업 중 · 이전 미리보기를 유지합니다."))
                + "</p>"
            )
            return
        trace = background.traces[index]
        method = escape(baseline_label(background.method))
        name = escape(Path(trace.filepath).name)
        if trace.reason is not None:
            self._record_preview_key = None
            self.record_preview.object = (
                '<p class="sers-muted-note">'
                + escape(tr("The corrected record cannot be shown.", "보정 기록을 표시할 수 없습니다."))
                + "</p>"
            )
            self.record_status.object = (
                f'<div class="sers-error" role="alert">{name} · {method} · '
                f'{escape(tr("unavailable", "사용 불가"))}: {escape(trace.reason)}</div>'
            )
            return
        from sers_core.preview_views import background_record_preview

        draft = workflow.draft
        candidates = draft.candidates.candidates if draft and draft.candidates else ()
        regions = tuple(region.bounds_cm1 for region in draft.selected_regions) if draft else ()
        units = ux.result_intensity_unit(background.working_records, (trace.filepath,))
        if background.config is not None and background.config.spectrum_normalization != "none":
            units = "normalized units"
        elif units == "단위 미상":
            units = "units unknown"
        preview_key = (id(trace), background.display_window_cm1, tuple(candidates), regions, units)
        warning = (
            f' · {escape(tr("not converged", "수렴하지 않음"))} ({escape(tr(str(trace.termination), _TERMINATION_KO.get(str(trace.termination), str(trace.termination))))}) · '
            f'{escape(tr("included in the mean", "평균에 포함"))}'
            if trace.converged is False else ''
        )
        self.record_status.object = f'<p class="sers-evidence">{name} · {method}{warning}</p>'
        if preview_key == self._record_preview_key:
            return
        png = background_record_preview(
            trace, search_range_cm1=background.display_window_cm1,
            candidates=candidates, selected_regions=regions, intensity_units=units,
        )
        self.record_preview.object = (
            f'<img src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}" '
            f'alt="{escape(tr("Background-removed record with candidates", "배경 제거된 개별 기록과 후보"))}" '
            'style="width:100%;height:auto;">'
        )
        self._record_preview_key = preview_key

    def _sync_button(self) -> None:
        if (self._build_error_inputs is not None
                and self._build_error_inputs != self.current_inputs()):
            self._build_error_inputs = None
            self.build_error.object = ""
        reason = self.blocked_reason()
        self.build_button.disabled = reason is not None
        if reason:
            self.build_button.description = reason
        stale = self.is_stale()
        self.download.disabled = self._summary is None or stale
        self.stale_notice.object = (
            '<div class="sers-error" role="alert">'
            + escape(tr(
                "This figure was built with earlier settings. The SPOT selection or "
                "processing settings changed, so it differs from the current view. "
                "Build it again to save it.",
                "이전 설정으로 만든 그림입니다. SPOT 선택이나 처리 설정이 바뀌어 현재 "
                "화면 설정과 다릅니다. 다시 만들어야 저장할 수 있습니다.",
            ))
            + "</div>"
            if stale else ""
        )

    def _render_summary(self) -> None:
        summary = self._summary
        if summary is None:
            self.figure.object = (
                '<p class="sers-muted-note">'
                + escape(tr(
                    f"Choose SPOTs and a processing mode, then press "
                    f"'{self.build_button.label}'.",
                    "SPOT과 처리 방식을 고른 뒤 평균 그림 만들기를 누르세요.",
                ))
                + "</p>"
            )
            self.evidence.object = ""
            self.download.disabled = True
            return
        status = ux.summary_status(summary.provenance)
        if summary.provenance.get("display_mode") == "baseline_corrected":
            from sers_core.preview_views import background_spot_mean_preview

            draft = self.state.workflow.draft
            candidates = draft.candidates.candidates if draft and draft.candidates else ()
            png = background_spot_mean_preview(summary, candidates=candidates)
        else:
            from sers_core.spot_summary_ui import summary_preview_png

            png = summary_preview_png(summary)
        encoded = base64.b64encode(png).decode("ascii")
        self.figure.object = (
            f'<img src="data:image/png;base64,{encoded}" '
            f'alt="{escape(tr("Selected SPOT mean with between-SPOT SD", "선택 SPOT 평균과 SPOT 간 SD"))}" '
            'style="width:100%;height:auto;">'
        )
        coverage = status["coverage_cm1"]
        included = (status["included_records"]
                    or len(summary.provenance.get("contributor_record_ids", ())))
        cohort_records = status["cohort_records"] or len(self.state.workflow.records)
        mode = {
            "baseline_corrected": tr("background-removed mean", "배경 제거 후 평균"),
            "raw": tr("raw intensity", "원 강도"),
            "endpoint": tr("endpoint display scaling", "끝점 표시 보정"),
        }.get(status["display_mode"], status["display_mode"])
        method = baseline_label(
            summary.provenance.get("baseline_method", tr("not applicable", "해당 없음"))
        )
        units = ux.display_intensity_unit(str(status["units"]))
        line = tr(
            f"included SPOTs {status['included_spots']} · excluded SPOTs "
            f"{status['excluded_spots']} · included records {included}/{cohort_records} · "
            f"display {mode} · baseline method {method} · intensity: {units}",
            f"포함 SPOT {status['included_spots']} · 제외 SPOT {status['excluded_spots']} · "
            f"포함 기록 {included}/{cohort_records} · 표시 {mode} · 보정 방식 {method} · "
            f"강도: {units}",
        )
        if coverage:
            line += tr(f" · observed range {coverage[0]:g}–{coverage[1]:g} cm⁻¹",
                       f" · 관측 범위 {coverage[0]:g}–{coverage[1]:g} cm⁻¹")
        parts = [f'<p class="sers-evidence">{escape(line)}</p>']
        if not status["sd_available"]:
            parts.append(
                '<p class="sers-muted-note">'
                + escape(tr(
                    "With one SPOT the between-SPOT SD cannot be computed. It is not zero.",
                    "SPOT이 하나뿐이라 SPOT 간 SD는 계산할 수 없습니다. 0이 아닙니다.",
                ))
                + "</p>"
            )
        unverified = status["unverified"]
        unverified_text = (tr("not recorded", "기록되지 않음") if unverified is None
                           else ", ".join(unverified) or tr("none", "없음"))
        parts.append(
            '<p class="sers-muted-note">'
            + escape(tr("Unconfirmed measurement metadata", "미확인 측정 메타데이터"))
            + f': {escape(unverified_text)}</p>'
        )
        if summary.provenance.get("warnings"):
            parts.append(
                '<p class="sers-muted-note">'
                + escape(tr("Records that did not converge are included in the corrected mean.",
                            "수렴하지 않은 기록이 보정 평균에 포함되었습니다."))
                + "</p>"
            )
        self.evidence.object = "".join(parts)
        self._sync_button()

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                '<p class="sers-muted-note">' + tr(
                    "At each potential, repeats within a SPOT are averaged first and "
                    "every SPOT gets equal weight. The shading is the sample SD between "
                    "SPOTs (ddof=1), not SEM or a 95% CI. The raw/processed display here "
                    "is <b>not a fitting input</b>; unchecking a SPOT removes it from "
                    "this descriptive mean only. It neither just hides a trace nor "
                    "excludes the SPOT from quantitative fitting.",
                    "같은 전위에서 SPOT 내부 반복을 먼저 평균하고 "
                    "SPOT마다 동일 가중을 줍니다. 음영은 SPOT 간 표본 SD(ddof=1)이며 SEM·95% "
                    "CI가 아닙니다. 이 화면의 원자료/처리 표시는 <b>피팅 입력이 아니며</b>, "
                    "체크 해제는 이 기술 통계 평균에서 제외하는 동작입니다. 그림만 숨기는 "
                    "동작이나 정량 피팅 입력의 제외와는 다릅니다.",
                ) + "</p>", stylesheets=css),
            self.record_select,
            self.record_preview,
            self.record_status,
            self.record_details,
            self.table,
            self.build_button,
            self.build_error,
            self.figure,
            self.evidence,
            self.stale_notice,
            self.download,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
