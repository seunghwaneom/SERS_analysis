"""Stage 1: intake shared by workspaces A and B, then discovery for A.

Applying the source and settings is one explicit submit. It loads the native
admission ledger and nothing else: every discovered file is listed as admitted
or excluded, the analyst picks one acquisition cohort explicitly, and only
then does workspace A discover candidates inside that cohort. Workspace B uses
the same intake and cohort and never needs discovery.

The form is submit-gated. Loading runs on the submitted snapshot, never on
whatever the inputs hold at the moment a button is pressed, because the search
window and baseline choice are part of the analysis record.
"""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import panel as pn

from sers_core import workspace_ux as ux
from sers_core.spot_combination import spot_record_id

from .. import theme
from ..state import SessionState, SubmitForm

BASELINES = {"arPLS (기본)": "arpls", "Endpoint": "endpoint"}

LEDGER_COLUMNS = ["file", "status", "cohort", "spot", "voltage", "coverage_cm1",
                  "metadata", "reason", "path"]
SPOT_COLUMNS = ["spot_id", "SPOT", "원 스펙트럼 수", "전위 수"]


def default_source() -> str:
    project = Path(__file__).resolve().parents[2]
    return os.environ.get("SERS_DATA_ROOT", str(project / "Data"))


def browse_root() -> str:
    """Where the server-local picker opens: the data root when it exists."""
    root = Path(default_source())
    return str(root if root.is_dir() else Path(__file__).resolve().parents[2])


def _frame(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


class SourceSection:
    """Source form, admission ledger, cohort choice, discovery and raw preview."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        # The picker lists the analysis server's own disk. It is not an upload.
        self.browser = pn.widgets.FileSelector(
            directory=browse_root(), only_files=False, show_hidden=False,
            label="서버 로컬 ASC 파일/폴더 선택 (하나만 · 업로드 아님)",
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.form = SubmitForm(
            {
                "source_mode": pn.widgets.RadioButtonGroup(
                    label="source 입력 방식", options=ux.SOURCE_MODES, value="text",
                    color="default", stylesheets=css),
                "source": pn.widgets.TextInput(
                    label="ASC 파일 또는 폴더 경로 (서버 로컬)", value=default_source(),
                    sizing_mode="stretch_width", stylesheets=css,
                ),
                "browse": self.browser,
                "low": pn.widgets.FloatInput(
                    label="탐색 시작 (cm⁻¹)", value=2200.0, stylesheets=css),
                "high": pn.widgets.FloatInput(
                    label="탐색 끝 (cm⁻¹)", value=2280.0, stylesheets=css),
                "baseline": pn.widgets.Select(
                    label="배경 보정", options=BASELINES, value="arpls",
                    stylesheets=css),
                "endpoint_leveling": pn.widgets.Checkbox(
                    label="끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                    value=False, stylesheets=css),
                "assessment_fit_attempts": pn.widgets.IntInput(
                    label="선별 시작점 수", value=2, start=1, step=1, stylesheets=css),
                "assessment_fit_maxfev": pn.widgets.IntInput(
                    label="선별 평가 한도", value=1200, start=1, step=1, stylesheets=css),
            },
            submit_label="설정 적용 · 자료 불러오기",
            on_submit=self._on_apply,
            stylesheets=css,
        )
        self.form.subscribe(self.render)

        self.intake_state = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.ledger = pn.widgets.Tabulator(
            _frame([], LEDGER_COLUMNS), hidden_columns=["path"], show_index=False,
            page_size=10, disabled=True, sizing_mode="stretch_width",
            stylesheets=css,
        )
        self.warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.cohort_select = pn.widgets.Select(
            label="실험 폴더(cohort) 선택", options={}, sizing_mode="stretch_width",
            stylesheets=css,
        )
        self.cohort_select.param.watch(lambda _e: self._sync_buttons(), "value")
        self.cohort_button = pn.widgets.Button(
            label="선택한 코호트 적용", color="success", disabled=True,
            stylesheets=css, description="자료를 불러온 뒤 코호트를 고르면 활성화됩니다.",
        )
        self.cohort_button.on_click(self._on_cohort)
        self.cohort_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.cohort_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.spot_table = pn.widgets.Tabulator(
            _frame([], SPOT_COLUMNS), hidden_columns=["spot_id"], show_index=False,
            page_size=8, disabled=True, sizing_mode="stretch_width",
            stylesheets=css, visible=False,
        )
        self.metal_table = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.discover_button = pn.widgets.Button(
            label="1 · 선택 코호트에서 후보 탐색", color="success",
            disabled=True, stylesheets=css,
            description="자료를 불러오고 코호트를 적용해야 활성화됩니다.",
        )
        self.discover_button.on_click(self._on_discover)
        self.discover_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.record_select = pn.widgets.Select(
            label="원본 기록", options={}, stylesheets=css,
            sizing_mode="stretch_width",
        )
        self.record_select.param.watch(lambda _e: self.render_preview(), "value")
        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self._cohort_options: dict[str, str] = {}
        self._ledger_rows: tuple[dict[str, Any], ...] = ()
        self._spot_rows: tuple[dict[str, Any], ...] = ()
        self.state.subscribe(self.render)
        self.render()

    # -- submitted snapshot ---------------------------------------------

    @staticmethod
    def selection_of(values: dict[str, Any] | None) -> dict[str, Any] | None:
        """Resolve the submitted source from the explicitly chosen input mode."""
        if values is None:
            return None
        normalized = dict(values)
        normalized["browse"] = [{"path": path} for path in (values.get("browse") or ())]
        return ux.source_selection(normalized)

    # -- actions -------------------------------------------------------

    def _on_apply(self, values: dict[str, Any]) -> None:
        selection = self.selection_of(values)
        assert selection is not None
        settings = {
            "source": selection["path"],
            "low": values["low"],
            "high": values["high"],
            "baseline": values["baseline"],
            "endpoint_leveling": values["endpoint_leveling"],
            "assessment_fit_attempts": values["assessment_fit_attempts"],
            "assessment_fit_maxfev": values["assessment_fit_maxfev"],
        }

        def action() -> None:
            if selection["error"] is not None:
                raise ValueError(selection["error"])
            self.state.workflow.configure(**settings)
            self.state.workflow.load_native_records()

        self.state.execute(action, "자료 불러오기 (admission ledger)")

    def _on_cohort(self, _event: Any) -> None:
        cohort = self.cohort_select.value
        if not cohort:
            return
        self.state.execute(
            lambda: self.state.workflow.select_native_cohort(cohort),
            "코호트 선택", background=False,
        )

    def _on_discover(self, _event: Any) -> None:
        if self.discover_blocked_reason() is not None:
            return
        self.state.execute(self.state.workflow.discover, "후보 탐색")

    # -- gates ---------------------------------------------------------

    def discover_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        return ux.discover_blocked_reason(
            busy=workflow.busy, admission=workflow.native_admission,
            cohort_id=workflow.native_cohort_id,
        )

    def cohort_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return "계산이 끝난 뒤 선택할 수 있습니다."
        if workflow.native_admission is None:
            return "먼저 자료를 불러오세요."
        if not self.cohort_select.value:
            return "코호트를 고르세요."
        return None

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        self._render_intake()
        self._render_cohort()
        self._sync_buttons()

        workflow = self.state.workflow
        options = {
            f"{index + 1} · {os.path.basename(record.filepath)} · {record.spot_folder}": index
            for index, record in enumerate(workflow.records)
        }
        if options != self.record_select.options:
            self.record_select.options = options
            if self.record_select.value not in options.values():
                self.record_select.value = next(iter(options.values()), None)
        self.render_preview()

    def _render_intake(self) -> None:
        workflow = self.state.workflow
        admission = workflow.native_admission
        selection = self.selection_of(self.form.value)
        submitted = selection["path"] if selection else ""
        loaded = workflow.config.base_dir if workflow.config is not None else ""
        # The typed path and the stored resolved path differ textually for the
        # same source, so pending-versus-applied compares resolved paths.
        pending = bool(submitted) and not ux.same_source(submitted, loaded)
        if selection and selection["error"]:
            state, klass = selection["error"], "sers-error"
        elif pending:
            state, klass = "적용 대기: 제출한 경로가 아직 반영되지 않았습니다.", "sers-muted-note"
        elif not loaded:
            state, klass = "불러온 자료 없음", "sers-muted-note"
        else:
            state, klass = f"적용됨: {loaded}", "sers-muted-note"
        self.intake_state.object = f'<p class="{klass}">{escape(state)}</p>'

        counts = ux.admission_counts(admission)
        origin = (f"입력 방식: {escape(selection['origin'])} · 제출 경로: "
                  f"{escape(submitted) or '없음'} · " if selection else "")
        self.intake_evidence.object = (
            f'<p class="sers-evidence">{origin}'
            f"discovered {counts['discovered']} · admitted {counts['admitted']} · "
            f"excluded {counts['excluded']} · 완전 admission "
            f"{'예' if counts['complete'] else '아니오'}</p>"
        )

        rows = ux.admission_ledger_rows(admission)
        if rows != self._ledger_rows:
            self._ledger_rows = rows
            self.ledger.value = _frame([dict(row) for row in rows], LEDGER_COLUMNS)

        warnings = tuple(workflow.warnings)
        if warnings:
            digest = ux.warning_digest(warnings)
            headlines = "\n".join(escape(line) for line in digest["headlines"])
            detail = ""
            if digest["abbreviated"]:
                detail = (
                    f"<details><summary>불러오기 경고 상세 {digest['count']}건</summary>"
                    f"<pre class=\"sers-evidence\">{escape(chr(10).join(warnings))}</pre>"
                    "</details>"
                )
            self.warnings.object = (
                f'<div class="sers-error" role="alert">불러오기 경고 {digest["count"]}건\n'
                f"{headlines}</div>{detail}"
            )
        else:
            self.warnings.object = ""

    def _render_cohort(self) -> None:
        workflow = self.state.workflow
        admission = workflow.native_admission
        choices = ux.cohort_choices(admission.records if admission is not None else ())
        available = tuple(workflow.native_cohorts) or choices["ids"]
        labels = {label: cohort for label, cohort in choices["labels"].items()
                  if cohort in set(available)}
        labels = labels or {cohort: cohort for cohort in available}
        if labels != self._cohort_options:
            self._cohort_options = labels
            self.cohort_select.options = labels
            current = workflow.native_cohort_id
            if current in labels.values():
                self.cohort_select.value = current
            elif len(labels) == 1:
                self.cohort_select.value = next(iter(labels.values()))
            else:
                self.cohort_select.value = None

        mixed = len(labels) > 1 and workflow.native_cohort_id is None
        self.cohort_notice.object = (
            '<div class="sers-error" role="alert">여러 실험 폴더가 섞여 있습니다. '
            "하나를 명시적으로 선택해야 하며 자동으로 합치지 않습니다.</div>"
            if mixed else ""
        )

        records = workflow.records
        spot_rows = ux.spot_rows(records, spot_record_id)
        voltages = ux.voltage_ledger(records)
        coverage = ux.common_coverage(records)
        self.cohort_evidence.object = (
            f'<p class="sers-evidence">선택된 cohort: {escape(workflow.native_cohort_id or "없음")} · '
            f"기록 {len(records)}개 · SPOT {len(spot_rows)}개 · "
            f"인가 전위 {escape(', '.join(voltages['applied']) or '없음')} "
            f"({voltages['applied_records']}개 기록) · OCV "
            f"{escape(', '.join(voltages['ocv']) or '없음')} ({voltages['ocv_records']}개 기록) · "
            + (f"공통 관측 범위 {coverage[0]:g}–{coverage[1]:g} cm⁻¹" if coverage
               else "공통 관측 범위 없음 (파일마다 측정 구간이 다릅니다)")
            + "</p>"
        )
        if spot_rows != self._spot_rows:
            self._spot_rows = spot_rows
            self.spot_table.value = _frame([dict(row) for row in spot_rows], SPOT_COLUMNS)
        self.spot_table.visible = bool(spot_rows)

        metals = ux.metal_groups(records)
        if len(metals) > 1:
            body = "".join(
                f"<tr><td>{escape(group['metal'])}</td><td>{group['records']}</td>"
                f"<td>{group['coverage_cm1'][0]:g}–{group['coverage_cm1'][1]:g}</td></tr>"
                for group in metals
            )
            self.metal_table.object = (
                '<table class="sers-evidence"><caption>금속(Au/Ag)별 기록 수와 관측 범위 '
                "(cm⁻¹) · 섞어서 평균하지 않습니다</caption><thead><tr><th>금속</th>"
                "<th>기록</th><th>관측 범위</th></tr></thead>"
                f"<tbody>{body}</tbody></table>"
            )
        else:
            self.metal_table.object = ""

    def _sync_buttons(self) -> None:
        cohort_reason = self.cohort_blocked_reason()
        self.cohort_button.disabled = cohort_reason is not None
        if cohort_reason:
            self.cohort_button.description = cohort_reason
        reason = self.discover_blocked_reason()
        self.discover_button.disabled = reason is not None
        self.discover_reason.object = (
            f'<p class="sers-muted-note">{escape(reason)}</p>' if reason else ""
        )

    def render_preview(self) -> None:
        workflow = self.state.workflow
        if workflow.busy:
            # A partial worker result is never rendered.
            self.preview.object = (
                '<p class="sers-muted-note">계산 중에는 원본 미리보기를 잠시 쉽니다.</p>'
            )
            return
        index = self.record_select.value
        records = workflow.records
        if index is None or not (0 <= index < len(records)):
            self.preview.object = ""
            return
        from sers_core.preview_views import raw_preview

        try:
            png = raw_preview(records[index], workflow.draft)
        except (ValueError, RuntimeError) as error:
            self.preview.object = f'<div class="sers-error" role="alert">{escape(str(error))}</div>'
            return
        import base64

        encoded = base64.b64encode(png).decode("ascii")
        self.preview.object = (
            f'<img src="data:image/png;base64,{encoded}" '
            'alt="원 스펙트럼과 후보 피크·선택 영역" style="width:100%;height:auto;">'
        )

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        """Intake and cohort choice: the part workspaces A and B share."""
        css = [theme.component_css()]
        widgets = self.form.widgets
        return pn.Column(
            pn.pane.HTML('<h2 class="sers-heading">1 · 자료와 분석 범위 (A·B 공통)</h2>',
                         stylesheets=css),
            widgets["source_mode"],
            widgets["source"],
            pn.Accordion(("서버 로컬 파일 브라우저", widgets["browse"]),
                         stylesheets=css, sizing_mode="stretch_width"),
            pn.Row(widgets["low"], widgets["high"], widgets["baseline"], stylesheets=css),
            widgets["endpoint_leveling"],
            pn.Accordion(("고급 · 선별 계산량 (기본값 유지)", pn.Column(
                widgets["assessment_fit_attempts"], widgets["assessment_fit_maxfev"],
                pn.pane.HTML(
                    '<p class="sers-muted-note">선별 단계의 계산량 설정입니다. 과학적 '
                    '판정 기준이 아니며 분석 이력과 평가 해시에 기록됩니다.</p>',
                    stylesheets=css),
                stylesheets=css,
            )), stylesheets=css, sizing_mode="stretch_width"),
            self.form.submit_button,
            self.intake_state,
            self.intake_evidence,
            self.ledger,
            self.warnings,
            pn.pane.HTML('<h3 class="sers-heading">코호트 선택 (A·B 공통)</h3>',
                         stylesheets=css),
            self.cohort_select,
            self.cohort_button,
            self.cohort_notice,
            self.cohort_evidence,
            self.spot_table,
            self.metal_table,
            sizing_mode="stretch_width",
            stylesheets=css,
        )

    def discovery_layout(self) -> pn.Column:
        """Discovery and the raw preview: workspace A only."""
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML('<h3 class="sers-heading">후보 탐색 (A 전용)</h3>',
                         stylesheets=css),
            self.discover_button,
            self.discover_reason,
            pn.pane.HTML(
                '<p class="sers-muted-note">B(SPOT 요약)는 후보 탐색 없이 위의 '
                '불러오기·코호트 선택만 사용합니다.</p>', stylesheets=css),
            self.record_select,
            self.preview,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
