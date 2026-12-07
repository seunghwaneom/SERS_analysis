"""Submitted controls and read-only evidence for exploratory peak selection."""

from __future__ import annotations

from html import escape
import io
import json
from typing import Any

import panel as pn
from bokeh.models import Span
from bokeh.plotting import figure

from sers_core.adaptive_peak_search_reporting import (
    adaptive_peak_search_csv,
    adaptive_peak_search_json,
)
from sers_core.ui_text import tr

from . import theme
from .state import SessionState, SubmitForm
from .widgets import AccessibleCheckbox


def _number(value: object) -> str:
    return "—" if value is None else escape(f"{value:.4g}" if isinstance(value, (int, float)) else str(value))


def _json_html(value: object) -> str:
    return escape(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


class AdaptivePeakSearchView:
    """Never infer a final decision or read a worker's private search state."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        self.region = pn.widgets.Select(
            label=tr("Search region", "확장 탐색 영역"), options={},
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.form = SubmitForm({
            "region_id": self.region,
            "minimum_fwhm_cm1": pn.widgets.FloatInput(
                label=tr("Minimum fit FWHM (cm⁻¹)", "탐색 피팅 최소 FWHM (cm⁻¹)"),
                value=0.5, start=0.01, stylesheets=css,
            ),
            "maximum_fwhm_cm1": pn.widgets.FloatInput(
                label=tr("Maximum fit FWHM (cm⁻¹)", "탐색 피팅 최대 FWHM (cm⁻¹)"),
                value=80.0, start=0.01, stylesheets=css,
            ),
            "max_components": pn.widgets.IntInput(
                label=tr("Component cap", "탐색 성분 수 상한"), value=3, start=1, end=6,
                stylesheets=css,
            ),
            "fit_attempts": pn.widgets.IntInput(
                label=tr("Optimizer starts", "최적화 시작점 수"), value=4, start=1, end=32,
                stylesheets=css,
            ),
            "max_nfev": pn.widgets.IntInput(
                label=tr("Evaluations per start", "시작점당 계산 한도"), value=1200,
                start=1, end=100000, stylesheets=css,
            ),
            "random_seed": pn.widgets.IntInput(
                label=tr("Random seed", "난수 seed"), value=0, start=0, stylesheets=css,
            ),
            "shape_policy": pn.widgets.Select(
                label=tr("Shape sharing", "전압·레코드 간 shape 공유"),
                options={tr("Shared shape", "공유 shape"): "shared",
                         tr("Independent shape", "독립 shape"): "independent"},
                value="shared", stylesheets=css,
            ),
            "compare_independent_shape": AccessibleCheckbox(
                label=tr("Compare independent-shape control", "독립 shape 대조 비교"),
                value=True, stylesheets=css,
            ),
            "compare_background_modes": AccessibleCheckbox(
                label=tr("Residual background sensitivity (no arPLS rerun)",
                         "잔차 background 민감도 비교 (arPLS 재실행 아님)"),
                value=False, stylesheets=css,
            ),
            "bootstrap_enabled": AccessibleCheckbox(
                label=tr("Estimate moving-block stability", "이동 블록 bootstrap 안정성 계산"),
                value=False, stylesheets=css,
            ),
            "bootstrap_samples": pn.widgets.IntInput(
                label=tr("Bootstrap replicates", "Bootstrap 반복 수"), value=32,
                start=1, end=200, stylesheets=css,
            ),
            "bootstrap_block_length": pn.widgets.IntInput(
                label=tr("Block length (native samples)", "블록 길이 (native sample 수)"),
                value=8, start=1, end=100000, stylesheets=css,
            ),
        }, submit_label=tr("Run expanded peak search", "확장 피크 탐색 실행"),
            on_submit=self._submit, stylesheets=css)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.evidence = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.json_download = pn.widgets.FileDownload(
            label=tr("Search evidence JSON", "확장 탐색 근거 JSON 저장"),
            filename="sers-adaptive-peak-search.json", callback=self._json_bytes,
            disabled=True, stylesheets=css,
        )
        self.csv_download = pn.widgets.FileDownload(
            label=tr("Model comparison CSV", "확장 모델 비교 CSV 저장"),
            filename="sers-adaptive-peak-search.csv", callback=self._csv_bytes,
            disabled=True, stylesheets=css,
        )
        self.plot_record = pn.widgets.Select(
            label=tr("Native record for overlay", "겹침 그림의 native 레코드"),
            options={}, stylesheets=css, sizing_mode="stretch_width",
        )
        self.plot_models = pn.widgets.MultiChoice(
            label=tr("Models in overlay", "겹침 비교할 모델"), options=[], value=[],
            stylesheets=css, sizing_mode="stretch_width",
        )
        self.fit_plot = pn.pane.Bokeh(sizing_mode="stretch_width")
        self.residual_plot = pn.pane.Bokeh(sizing_mode="stretch_width")
        self.plots = pn.Column(
            self.plot_record, self.plot_models, self.fit_plot, self.residual_plot,
            visible=False, sizing_mode="stretch_width",
        )
        self._syncing_plots = False
        self._plot_signature: tuple | None = None
        self.plot_record.param.watch(lambda _event: self._render_plots(), "value")
        self.plot_models.param.watch(lambda _event: self._render_plots(), "value")
        self.region.param.watch(lambda _event: self._render_result(), "value")
        self.state.subscribe(self.render)
        self.render()

    def _submit(self, _values: dict[str, Any]) -> None:
        from sers_core.adaptive_peak_search import AdaptivePeakSearchConfig

        # SubmitForm owns this reviewed snapshot. Capture it before dispatch so
        # subsequent widget edits cannot change a running scientific operation.
        values = self.form.value
        if values is None or self.form.submit_button.disabled:
            return
        region_id = values.pop("region_id")
        enabled = values.pop("bootstrap_enabled")
        if not enabled:
            values["bootstrap_samples"] = 0

        def execute() -> None:
            settings = AdaptivePeakSearchConfig(**values)
            self.state.workflow.run_adaptive_peak_search(region_id, settings)

        self.state.execute(execute, tr("Expanded peak search", "확장 피크 탐색"))

    def render(self) -> None:
        draft = self.state.workflow.draft
        regions = tuple(getattr(draft, "selected_regions", ()))
        previous = self.region.value
        options = {
            f"{item.region_id} · {item.bounds_cm1[0]:g}–{item.bounds_cm1[1]:g} cm⁻¹": item.region_id
            for item in regions
        }
        self.region.options = options
        if previous in options.values():
            self.region.value = previous
        elif options:
            self.region.value = next(iter(options.values()))
        else:
            self.region.value = None
        busy = bool(self.state.workflow.busy or getattr(self.state, "pending_label", None))
        disabled = busy or not regions
        self.form.submit_button.disabled = disabled
        for widget in self.form.widgets.values():
            widget.disabled = disabled
        self.notice.object = '<p class="sers-muted-note">' + escape(tr(
            "This exploratory search compares shapes and latent components on the same native data. "
            "Its FWHM limits are separate from discovery. Results do not change the confirmed model "
            "or certify component identity and voltage slopes. Bootstrap is conditional on this candidate set.",
            "같은 native 자료에서 새로운 shape와 잠재 성분을 탐색합니다. 피팅 FWHM 한도는 검출 폭 한도와 "
            "별개입니다. 결과는 확정 모델을 바꾸거나 성분 동일성·전압 기울기를 인증하지 않습니다. "
            "Bootstrap은 이번 후보 집합에 조건부인 안정성 평가입니다.",
        )) + "</p>"
        if not regions:
            self.notice.object += "<p>" + escape(tr(
                "Select candidate regions before running an expanded search.",
                "후보 피팅 영역을 선택한 뒤 확장 탐색을 실행하세요.",
            )) + "</p>"
        self._render_result()

    def _payload(self) -> dict[str, Any] | None:
        results = getattr(self.state.workflow, "adaptive_peak_search_results", {})
        return results.get(self.region.value)

    def _busy(self) -> bool:
        return bool(self.state.workflow.busy or getattr(self.state, "pending_label", None))

    def _render_result(self) -> None:
        payload = self._payload()
        blocked = payload is None or self._busy()
        self.json_download.disabled = self.csv_download.disabled = blocked
        if payload is None:
            self.evidence.object = ""
            self.plots.visible = False
            self.fit_plot.object = self.residual_plot.object = None
            self._plot_signature = None
            return
        detected = len(payload.get("detected_candidate_ids", ()))
        best = payload.get("best_choice_id")
        rows = []
        models = {model["choice_id"]: model for model in payload.get("models", ())}
        order = list(payload.get("ranking", ()))
        order.extend(choice for choice in models if choice not in order)
        for choice in order:
            model = models[choice]
            choice = model.get("choice_id", "")
            warnings = "; ".join(model.get("warning_codes", ())) or "—"
            suitability = model.get("quantification", {})
            center_status = suitability.get("center_status", suitability.get("center", "unavailable"))
            reason_codes = "; ".join(suitability.get("reason_codes", ()))
            center_use = escape(str(center_status))
            if reason_codes:
                center_use += "<br><small>" + escape(reason_codes) + "</small>"
            rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in (
                escape(str(choice)) + (" ★" if choice == best else ""),
                escape(str(model.get("component_count", "—"))),
                escape(str(model.get("latent_component_count", "—"))),
                escape(str(model.get("origin", "—"))),
                escape(str(model.get("shape_policy", "—"))),
                _number(model.get("aicc")), _number(model.get("delta_aicc")),
                _number(model.get("bic")),
                escape("fit" if model.get("fit_success") else "failed"),
                escape(str(model.get("center_definition", "—"))), center_use, escape(warnings),
            )) + "</tr>")
        headings = ("모델 · ★ 탐색 AICc 최저", "성분 K", "잠재 성분", "출처", "Shape", "AICc", "ΔAICc", "BIC", "Fit", "중심 정의", "중심 활용·보류 근거", "경고")
        quantification = payload.get("quantification", {})
        self.evidence.object = (
            f"<p><strong>{escape(str(payload.get('region_id', '')))}</strong> · "
            f"검출 후보 N = {detected} · 탐색 모델 {len(rows)}개</p>"
            '<div style="overflow-x:auto"><table class="sers-data-table"><thead><tr>'
            + "".join(f"<th>{escape(label)}</th>" for label in headings)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            + "<p><strong>정량화 상태: 탐색용</strong> · 중심 추정은 모델별 정의에 따릅니다. "
            + "전압 간 성분 동일성이 확립되지 않아 전압 기울기 보고는 보류합니다. "
            + "잠재 성분은 검출 후보의 확정된 동일성을 갖지 않습니다.</p>"
            + "<details><summary>정량화 보류 근거</summary><pre>"
            + _json_html(quantification) + "</pre></details>"
            + self._stability_html(payload)
            + self._sensitivity_html(payload)
            + "<details><summary>잔차 형태와 확장 근거</summary><pre>"
            + _json_html(payload.get("morphology", {})) + "</pre></details>"
            + "<details><summary>안정성 전체 근거</summary><pre>"
            + _json_html(payload.get("stability", {})) + "</pre></details>"
            + "<details><summary>실행 설정</summary><pre>"
            + _json_html(payload.get("policy", {})) + "</pre></details>"
        )
        self._syncing_plots = True
        try:
            previous_record = self.plot_record.value
            records = list(payload.get("record_ids", ()))
            self.plot_record.options = records
            self.plot_record.value = previous_record if previous_record in records else (records[0] if records else None)
            available = [choice for choice in order if models[choice].get("rows")]
            previous_models = [choice for choice in self.plot_models.value if choice in available]
            self.plot_models.options = available
            self.plot_models.value = previous_models or available[:3]
        finally:
            self._syncing_plots = False
        self._render_plots()

    def _render_plots(self) -> None:
        """Plot serialized native observations/predictions only, with no refit."""
        if self._syncing_plots:
            return
        payload = self._payload()
        self.plots.visible = bool(payload and payload.get("record_ids") and not self._busy())
        if not self.plots.visible or not payload:
            return
        signature = (payload.get("evidence_sha256"), self.plot_record.value, tuple(self.plot_models.value))
        if signature == self._plot_signature:
            return
        records = payload.get("record_ids", ())
        if self.plot_record.value not in records:
            return
        record_index = records.index(self.plot_record.value)
        fit = figure(
            height=340, sizing_mode="stretch_width", title="Native 관측값과 모델 겹침",
            x_axis_label="Raman shift (cm⁻¹)", y_axis_label="Native corrected intensity",
            tools="pan,wheel_zoom,box_zoom,reset,save",
            background_fill_color=theme.COLORS["surface"], border_fill_color=theme.COLORS["surface"],
        )
        residual = figure(
            height=240, sizing_mode="stretch_width", title="같은 native 지점의 표준화 잔차",
            x_range=fit.x_range, x_axis_label="Raman shift (cm⁻¹)", y_axis_label="(observed − fit) / σ",
            tools="pan,wheel_zoom,box_zoom,reset,save",
            background_fill_color=theme.COLORS["surface"], border_fill_color=theme.COLORS["surface"],
        )
        residual.add_layout(Span(location=0, dimension="width", line_color=theme.COLORS["muted"], line_dash="dotted"))
        models = {model["choice_id"]: model for model in payload.get("models", ())}
        colors = [theme.COLORS[name] for name in ("accent", "danger", "signal", "ink", "muted")]
        observed_added = False
        for index, choice in enumerate(self.plot_models.value):
            rows = models[choice].get("rows", ())
            if record_index >= len(rows):
                continue
            row = rows[record_index]
            x = row.get("x_cm1", ())
            if not x:
                continue
            if not observed_added and "observed_y" in row:
                fit.scatter(x, row["observed_y"], size=4, color=theme.COLORS["muted"],
                            legend_label="Native 관측값", alpha=0.7)
                observed_added = True
            color = colors[index % len(colors)]
            dash = ("solid", "dashed", "dotted")[index // len(colors) % 3]
            fit.line(x, row["prediction"], color=color, line_dash=dash, line_width=2, legend_label=choice)
            residual.line(x, row["standardized_residual"], color=color, line_dash=dash,
                          line_width=2, legend_label=choice)
        for plot in (fit, residual):
            if plot.legend:
                plot.legend.click_policy = "hide"
                plot.legend.label_text_font_size = "9pt"
                plot.legend.location = "top_left"
        self.fit_plot.object, self.residual_plot.object = fit, residual
        self._plot_signature = signature

    @staticmethod
    def _sensitivity_html(payload: dict[str, Any]) -> str:
        def table(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
            return (
                '<div style="overflow-x:auto"><table class="sers-data-table"><thead><tr>'
                + "".join(f"<th>{escape(value)}</th>" for value in headings)
                + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
                + "</tbody></table></div>"
            )

        initialization_rows = []
        for model in payload.get("models", ()):
            summary = model.get("initialization_stability", {})
            initialization_rows.append((
                escape(str(model["choice_id"])), _number(summary.get("requested_attempts")),
                _number(summary.get("successful_attempts")), _number(summary.get("maximum_center_span_cm1")),
            ))
        html = (
            "<p><strong>초기값 민감도</strong> · 수렴한 시작점의 같은 레코드·중심 순서에서 계산한 "
            "중심 범위 중 최대값입니다. 수렴한 시작점이 2개 미만이면 범위를 제시하지 않습니다.</p>"
            + table(("모델", "요청 시작점", "수렴 시작점", "최대 중심 범위 (cm⁻¹)"), initialization_rows)
        )
        background = payload.get("background_sensitivity", {})
        if background.get("status") != "computed":
            return html + "<p>잔차 background 민감도: 계산되지 않음.</p>"
        mode_rows = [(
            escape(str(mode.get("mode", ""))), escape(str(mode.get("best_choice_id") or "—")),
            _number(mode.get("successful_fit_count")), _number(mode.get("failed_fit_count")),
            _number(mode.get("reused_fit_count")),
        ) for mode in background.get("modes_summary", ())]
        center_rows = [(
            escape(str(model.get("choice_id", ""))), _number(model.get("maximum_center_span_cm1")),
        ) for model in background.get("models", ())]
        return (
            html + "<p><strong>잔차 background 민감도</strong> · 같은 native 자료와 고정 모델 집합에서 "
            "none·constant·linear 잔차 background를 비교합니다. linear는 기존 피팅을 재사용하며 "
            "주 순위와 bootstrap 기준은 그대로입니다. arPLS 전처리를 다시 계산한 결과가 아닙니다. "
            "중심 범위는 유효한 mode가 2개 이상일 때만 제공하며, 성분 동일성이나 보정된 신뢰도를 뜻하지 않습니다.</p>"
            + table(("잔차 background", "모드 내 AICc 최저", "비교 가능 모델", "실패·비교 불가", "재사용 피팅"), mode_rows)
            + table(("모델", "Mode 간 최대 중심 범위 (cm⁻¹)"), center_rows)
            + "<details><summary>잔차 background 전체 비교 근거</summary><pre>"
            + _json_html(background) + "</pre></details>"
        )

    @staticmethod
    def _stability_html(payload: dict[str, Any]) -> str:
        stability = payload.get("stability", {})
        if stability.get("status") != "computed":
            return "<p>Bootstrap 안정성: 계산되지 않음. 반복 수를 지정하여 별도로 실행할 수 있습니다.</p>"
        record_ids = payload.get("record_ids", ())
        rows = []
        for model in stability.get("models", ()):
            for record_index, components in enumerate(model.get("centers_by_record", ())):
                record = record_ids[record_index] if record_index < len(record_ids) else str(record_index + 1)
                for component_index, center in enumerate(components):
                    values = (escape(str(model.get("choice_id", ""))),
                              _number(model.get("selection_frequency")),
                              _number(model.get("failed_fit_count")), escape(str(record)),
                              str(component_index + 1), _number(center.get("standard_deviation_cm1")),
                              _number(center.get("sample_count")))
                    rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
            if not model.get("centers_by_record"):
                values = (escape(str(model.get("choice_id", ""))),
                          _number(model.get("selection_frequency")), _number(model.get("failed_fit_count")),
                          "—", "—", "—", "0")
                rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
        headings = ("모델", "선택 빈도", "모델 피팅 실패", "레코드", "중심 순서", "중심 SD (cm⁻¹)", "중심 표본 수")
        return (
            f"<p>Bootstrap 반복: {_number(stability.get('requested_samples'))} · "
            f"선택 가능: {_number(stability.get('successful_samples'))} · "
            f"전체 모델 실패: {_number(stability.get('failed_samples'))}. "
            "선택 빈도는 요청한 전체 반복에 대한 비율이며, 중심 SD는 같은 모델·레코드의 중심 순서별 "
            "변동입니다. 이 값은 보정된 신뢰구간이나 성분 동일성의 증명이 아닙니다.</p>"
            '<div style="overflow-x:auto"><table class="sers-data-table"><thead><tr>'
            + "".join(f"<th>{escape(value)}</th>" for value in headings)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        )

    def _export_payload(self) -> dict[str, Any]:
        payload = self._payload()
        if payload is None or self._busy():
            raise ValueError("A completed published adaptive search is required.")
        return payload

    def _json_bytes(self) -> io.BytesIO:
        return io.BytesIO(adaptive_peak_search_json(self._export_payload()))

    def _csv_bytes(self) -> io.BytesIO:
        return io.BytesIO(adaptive_peak_search_csv(self._export_payload()))

    def layout(self) -> pn.Accordion:
        widgets = self.form.widgets
        content = pn.Column(
            self.notice, self.region,
            pn.FlexBox(*(widget for key, widget in widgets.items() if key != "region_id"),
                       flex_wrap="wrap", gap=theme.SPACE["space-2"]),
            self.form.submit_button, self.evidence,
            self.plots,
            pn.Row(self.json_download, self.csv_download),
            sizing_mode="stretch_width",
        )
        return pn.Accordion(
            (tr("Expanded peak search · exploratory", "확장 피크 탐색 · 탐색용"), content),
            active=[], sizing_mode="stretch_width", stylesheets=[theme.component_css()],
        )
