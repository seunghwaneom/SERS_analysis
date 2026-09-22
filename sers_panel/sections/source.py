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
from sers_core.cpa_band import CPABandSettings
from sers_core.cpa_preset import P0CPAPreset
from sers_core.io import UNCONFIRMED_ANALYSIS_PERMISSION_LABEL
from sers_core.spot_combination import spot_record_id

from .. import theme
from ..state import SessionState, SubmitForm
from ..widgets import AccessibleCheckbox

BASELINES = {"arPLS (기본)": "arpls", "Endpoint": "endpoint"}

LEDGER_COLUMNS = ["file", "status", "cohort", "spot", "voltage", "coverage_cm1",
                  "metadata", "reason", "path"]
SPOT_COLUMNS = ["spot_id", "SPOT", "원 스펙트럼 수", "전위 수"]
PROCESSING_RECORD_PREFIXES = (
    "baseline_execution:",
    "full_shared_spectral_range:",
    "relative_prominence_filter_applied:",
)


def default_source() -> str:
    project = Path(__file__).resolve().parents[2]
    return os.environ.get("SERS_DATA_ROOT", str(project / "Data"))


def browse_root() -> str:
    """Where the server-local picker opens: the data root when it exists."""
    root = Path(default_source())
    return str(root if root.is_dir() else Path(__file__).resolve().parents[2])


def browse_roots() -> list[str]:
    """Roots the picker may be bound to: the default one, then SERS_BROWSE_ROOTS.

    The picker never opens the whole disk; extra roots are listed explicitly
    in SERS_BROWSE_ROOTS (os.pathsep-separated) and must be existing folders.
    """
    candidates = [browse_root(), str(Path(__file__).resolve().parents[2])]
    candidates += [p for p in os.environ.get("SERS_BROWSE_ROOTS", "").split(os.pathsep) if p]
    roots: list[str] = []
    for candidate in candidates:
        path = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isdir(path) and path not in roots:
            roots.append(path)
    return roots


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
        roots = browse_roots()
        self.browse_root_select = pn.widgets.Select(
            label="탐색 허용 루트", options=roots, value=self.browser.root_directory
            if self.browser.root_directory in roots else roots[0], stylesheets=css)
        self.browse_root_select.param.watch(self._on_browse_root, "value")
        self.browse_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        # FileSelector silently reverts a path outside its root; say why instead.
        self.browser._directory.param.watch(self._on_browse_path, "value")
        self._render_browse_notice()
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
                "auto_range": AccessibleCheckbox(
                    label="전체 파수 범위 자동 (불러온 파일의 공통 관측 범위 · 직접 고치면 해제)",
                    value=True, stylesheets=css),
                "baseline": pn.widgets.Select(
                    label="배경 보정", options=BASELINES, value="arpls",
                    stylesheets=css),
                "endpoint_leveling": AccessibleCheckbox(
                    label="끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                    value=False, stylesheets=css),
                "assessment_fit_attempts": pn.widgets.IntInput(
                    label="선별 시작점 수", value=2, start=1, step=1, stylesheets=css),
                "assessment_fit_maxfev": pn.widgets.IntInput(
                    label="선별 평가 한도", value=1200, start=1, step=1, stylesheets=css),
            },
            submit_label="설정 적용 · 자료 불러오기",
            on_submit=self._on_apply,
            before_submit=self._before_apply,
            stylesheets=css,
        )
        self.form.subscribe(self.render)
        # The input the analyst just used decides the mode, so a typed path is
        # never silently ignored while the browser tab happens to be active.
        self.form.widgets["source"].param.watch(self._on_typed_source, "value")
        self.browser.param.watch(self._on_picked_source, "value")
        self._syncing_range = False
        for name in ("low", "high"):
            self.form.widgets[name].param.watch(self._on_range_edit, "value")

        self.intake_state = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.ledger = pn.widgets.Tabulator(
            _frame([], LEDGER_COLUMNS), hidden_columns=["path"], show_index=False,
            page_size=10, pagination="local", disabled=True,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.exclusion_acknowledgement = AccessibleCheckbox(
            label="현재 exclusion ledger의 제외 경로와 사유를 검토하고 인정",
            value=False,
            disabled=True,
            stylesheets=css,
        )
        self.exclusion_acknowledgement.param.watch(
            lambda _e: self._sync_buttons(), "value"
        )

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
        # Reloading or re-selecting a cohort retires the A result. When that
        # result was never saved, the first press only warns; the same press
        # again (same inputs, same result) confirms the discard.
        self._discard_armed: tuple[Any, ...] | None = None
        self.load_discard_notice = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.cohort_discard_notice = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.discover_discard_notice = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.batch_discard_notice = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.cohort_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.spot_table = pn.widgets.Tabulator(
            _frame([], SPOT_COLUMNS), hidden_columns=["spot_id"], show_index=False,
            page_size=8, pagination="local", disabled=True,
            sizing_mode="stretch_width", stylesheets=css, visible=False,
        )
        self.metal_table = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.batch_form = SubmitForm(
            {
                "bands": pn.widgets.CheckButtonGroup(
                    label="CPA band", options=["CC", "CN"], value=["CC"],
                    color="default", stylesheets=css,
                ),
                "display_low": pn.widgets.FloatInput(
                    label="관측 시작 (cm⁻¹)", value=1700.0, stylesheets=css),
                "display_high": pn.widgets.FloatInput(
                    label="관측 끝 (cm⁻¹)", value=2400.0, stylesheets=css),
                "cc_low": pn.widgets.FloatInput(
                    label="CC fit 시작 (cm⁻¹)", value=1930.0, stylesheets=css),
                "cc_high": pn.widgets.FloatInput(
                    label="CC fit 끝 (cm⁻¹)", value=2100.0, stylesheets=css),
                "cn_low": pn.widgets.FloatInput(
                    label="CN staged 시작 (cm⁻¹)", value=2190.0, stylesheets=css),
                "cn_high": pn.widgets.FloatInput(
                    label="CN staged 끝 (cm⁻¹)", value=2260.0, stylesheets=css),
                "permit_unconfirmed_analysis": AccessibleCheckbox(
                    label=UNCONFIRMED_ANALYSIS_PERMISSION_LABEL,
                    value=False, stylesheets=css,
                ),
                "source_approved": AccessibleCheckbox(
                    label="source 승인", value=False, stylesheets=css),
                "candidate_model_approved": AccessibleCheckbox(
                    label="CPA 5-model 후보군 승인", value=False, stylesheets=css),
                "review_approved": AccessibleCheckbox(
                    label="범위·검토 승인", value=False, stylesheets=css),
                "roles_approved": AccessibleCheckbox(
                    label="역할·해석 경계 승인", value=False, stylesheets=css),
                "maximum_fwhm_cm1": pn.widgets.FloatInput(
                    label="최대 FWHM (cm⁻¹)", value=80.0, stylesheets=css),
                "starts": pn.widgets.IntInput(
                    label="대칭 시작점", value=6, start=2, stylesheets=css),
                "asymmetric_starts": pn.widgets.IntInput(
                    label="비대칭 시작점", value=10, start=2, stylesheets=css),
                "max_nfev": pn.widgets.IntInput(
                    label="CPA 최적화 한도", value=650, start=2, stylesheets=css),
                "random_seed": pn.widgets.IntInput(
                    label="재현 seed", value=1337, start=0, stylesheets=css),
                "check_sensitivity": AccessibleCheckbox(
                    label="배경·창 민감도 검사", value=True, stylesheets=css),
                "center_drift_limit_cm1": pn.widgets.FloatInput(
                    label="중심 drift 한도 (cm⁻¹)", value=2.0, stylesheets=css),
                "max_optimization_rounds": pn.widgets.IntInput(
                    label="최대 최적화 round", value=3, start=1, end=10,
                    stylesheets=css),
            },
            submit_label="CPA batch 계획 고정",
            on_submit=self._on_batch_freeze,
            stylesheets=css,
        )
        self.batch_form.subscribe(self.render)
        self.batch_run_button = pn.widgets.Button(
            label="고정 계획 실행", color="success", disabled=True,
            stylesheets=css,
        )
        self.batch_run_button.on_click(self._on_batch_run)
        self.batch_cancel_button = pn.widgets.Button(
            label="실행 취소", color="warning", disabled=True,
            stylesheets=css,
        )
        self.batch_cancel_button.on_click(lambda _event: self.state.workflow.cancel())
        self.batch_export_path = pn.widgets.TextInput(
            label="새 frozen export 폴더", value=str(Path.cwd() / "p0-frozen-export"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.batch_export_button = pn.widgets.Button(
            label="Frozen export 저장", color="primary", disabled=True,
            stylesheets=css,
        )
        self.batch_export_button.on_click(self._on_batch_export)
        self.batch_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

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
        self._rendered_admission: Any = None
        self._rendered_exclusions_acknowledged = False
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

    def unsaved_result_warning(self) -> str | None:
        """Why the next reload or cohort change would lose unsaved A work."""
        workflow = self.state.workflow
        if (
            workflow.result is None
            or workflow.last_export is not None
            or workflow.publication_package is not None
            or workflow.a_reviewed_export is not None
        ):
            return None
        return (
            "저장하지 않은 A 최종 결과가 있습니다. 계속하면 최종 결과·모델 결정·"
            "피팅 영역이 모두 지워집니다. 먼저 5단계에서 저장하거나, 그대로 "
            "진행하려면 이 버튼을 한 번 더 누르세요."
        )

    def _confirm_discard(self, key: tuple[Any, ...], notice: Any) -> bool:
        warning = self.unsaved_result_warning()
        if warning is None:
            self._clear_discard()
            return True
        result = self.state.workflow.result
        # Compare the result object itself: an id() can be reused by a rerun.
        if (
            self._discard_armed is not None
            and self._discard_armed[0] == key
            and self._discard_armed[1] is result
        ):
            self._clear_discard()
            return True
        self._clear_discard()
        self._discard_armed = (key, result)
        notice.object = f'<div class="sers-error" role="alert">{escape(warning)}</div>'
        return False

    def _clear_discard(self) -> None:
        self._discard_armed = None
        for notice in (
            self.load_discard_notice,
            self.cohort_discard_notice,
            self.discover_discard_notice,
            self.batch_discard_notice,
        ):
            notice.object = ""

    def _before_apply(self, values: dict[str, Any]) -> bool:
        selection = self.selection_of(values)
        if selection is None or selection["error"] is not None:
            # Nothing would be discarded; let the apply report the path error.
            return True
        key = ("load", tuple(sorted((name, repr(value)) for name, value in values.items())))
        return self._confirm_discard(key, self.load_discard_notice)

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

        auto_range = bool(values.get("auto_range"))

        def action() -> None:
            if selection["error"] is not None:
                raise ValueError(selection["error"])
            workflow = self.state.workflow
            workflow.configure(**settings)
            workflow.load_native_records()
            if not auto_range:
                return
            # The search range is part of the configured profile, so the full
            # shared range is only known after one load; reload once with it.
            admission = workflow.native_admission
            coverage = ux.common_coverage(
                entry.record for entry in getattr(admission, "loaded", ())
            )
            if coverage is not None and coverage != (float(settings["low"]),
                                                     float(settings["high"])):
                workflow.configure(**{**settings, "low": coverage[0], "high": coverage[1]})
                workflow.load_native_records()

        self.state.execute(action, "자료 불러오기 (admission ledger)")

    def _on_cohort(self, _event: Any) -> None:
        cohort = self.cohort_select.value
        if not cohort:
            return
        if not self._confirm_discard(("cohort", cohort), self.cohort_discard_notice):
            return
        self.state.execute(
            lambda: self.state.workflow.select_native_cohort(
                cohort,
                acknowledge_exclusions=bool(
                    self.exclusion_acknowledgement.value
                ),
            ),
            "코호트 선택", background=False,
        )

    def _on_discover(self, _event: Any) -> None:
        if self.discover_blocked_reason() is not None:
            return
        if not self._confirm_discard(("discover",), self.discover_discard_notice):
            return
        self.state.execute(self.state.workflow.discover, "후보 탐색")

    def _on_batch_freeze(self, values: dict[str, Any]) -> None:
        def action() -> None:
            settings = CPABandSettings(
                bounds_cm1=(float(values["cc_low"]), float(values["cc_high"])),
                maximum_fwhm_cm1=float(values["maximum_fwhm_cm1"]),
                starts=int(values["starts"]),
                asymmetric_starts=int(values["asymmetric_starts"]),
                max_nfev=int(values["max_nfev"]),
                random_seed=int(values["random_seed"]),
                check_sensitivity=bool(values["check_sensitivity"]),
                center_drift_limit_cm1=float(values["center_drift_limit_cm1"]),
                max_optimization_rounds=int(values["max_optimization_rounds"]),
            )
            preset = P0CPAPreset(
                display_range_cm1=(
                    float(values["display_low"]), float(values["display_high"])
                ),
                cc_fit_range_cm1=settings.bounds_cm1,
                cn_search_range_cm1=(
                    float(values["cn_low"]), float(values["cn_high"])
                ),
                settings=settings,
            )
            approvals = {
                "source": bool(values["source_approved"]),
                "candidate_model": bool(values["candidate_model_approved"]),
                "review": bool(values["review_approved"]),
                "roles": bool(values["roles_approved"]),
            }
            self.state.workflow.freeze_cpa_batch(
                selected_bands=tuple(values["bands"]),
                permit_unconfirmed_analysis=bool(
                    values["permit_unconfirmed_analysis"]
                ),
                approvals=approvals,
                preset=preset,
            )

        self.state.execute(action, "CPA batch 계획 고정", background=False)

    def _on_batch_run(self, _event: Any) -> None:
        if self.batch_run_blocked_reason() is not None:
            return
        if not self._confirm_discard(("batch",), self.batch_discard_notice):
            return
        self.state.execute(self.state.workflow.run_cpa_batch, "CPA batch 실행")

    def _on_batch_export(self, _event: Any) -> None:
        if self.batch_export_blocked_reason() is not None:
            return
        self.state.execute(
            lambda: self.state.workflow.export_cpa_batch(
                self.batch_export_path.value
            ),
            "Frozen CPA export",
            background=False,
        )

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
        if (
            workflow.native_admission.has_skipped
            and not self.exclusion_acknowledgement.value
        ):
            return "제외된 파일의 경로와 사유를 검토하고 명시적으로 인정하세요."
        return None

    def batch_run_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return "현재 계산이 끝난 뒤 실행할 수 있습니다."
        if workflow.cpa_batch.plan is None:
            return "CPA batch 계획을 먼저 고정하세요."
        approvals = dict(workflow.cpa_batch.plan.approvals)
        missing = [name for name, approved in approvals.items() if not approved]
        if missing:
            return "필수 승인이 남았습니다: " + ", ".join(missing)
        return None

    def batch_export_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return "현재 계산이 끝난 뒤 저장할 수 있습니다."
        if not workflow.cpa_batch.band_results:
            return "고정 계획 실행을 완료한 뒤 저장하세요."
        return None

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        if self._discard_armed is not None and self.unsaved_result_warning() is None:
            self._clear_discard()
        self._sync_auto_range()
        self._render_intake()
        self._render_cohort()
        self._render_batch()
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

        if (
            admission is not self._rendered_admission
            or workflow.native_exclusions_acknowledged
            != self._rendered_exclusions_acknowledged
        ):
            self._rendered_admission = admission
            self._rendered_exclusions_acknowledged = (
                workflow.native_exclusions_acknowledged
            )
            self.exclusion_acknowledgement.value = (
                workflow.native_exclusions_acknowledged
            )
        self.exclusion_acknowledgement.disabled = (
            workflow.busy or admission is None or not admission.has_skipped
        )

        warnings = tuple(workflow.warnings)
        processing_records = tuple(
            warning for warning in warnings
            if warning.startswith(PROCESSING_RECORD_PREFIXES)
        )
        real_warnings = tuple(
            warning for warning in warnings
            if not warning.startswith(PROCESSING_RECORD_PREFIXES)
        )
        alert = ""
        if real_warnings:
            warning_rows = "".join(
                f"<li>{escape(warning)}</li>" for warning in real_warnings
            )
            alert = (
                f'<div class="sers-error" role="alert">경고 {len(real_warnings)}건'
                f"<ul>{warning_rows}</ul></div>"
            )
        processing_detail = ""
        if processing_records:
            processing_detail = (
                f"<details><summary>처리 기록 {len(processing_records)}건</summary>"
                f"<pre class=\"sers-evidence\">"
                f"{escape(chr(10).join(processing_records))}</pre></details>"
            )
        self.warnings.object = alert + processing_detail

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
        if coverage:
            coverage_text = f"공통 관측 범위 {coverage[0]:g}–{coverage[1]:g} cm⁻¹"
        elif records:
            coverage_text = "공통 관측 범위 없음 (파일마다 측정 구간이 다릅니다)"
        else:
            coverage_text = "공통 관측 범위: 코호트 적용 전"
        self.cohort_evidence.object = (
            f'<p class="sers-evidence">선택된 cohort: {escape(workflow.native_cohort_id or "없음")} · '
            f"기록 {len(records)}개 · SPOT {len(spot_rows)}개 · "
            f"인가 전위 {escape(', '.join(voltages['applied']) or '없음')} "
            f"({voltages['applied_records']}개 기록) · OCV "
            f"{escape(', '.join(voltages['ocv']) or '없음')} ({voltages['ocv_records']}개 기록) · "
            f"{coverage_text}</p>"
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

    def _render_batch(self) -> None:
        context = self.state.workflow.cpa_batch
        plan = context.plan
        if plan is None:
            self.batch_status.object = (
                '<p class="sers-muted-note">고정된 CPA batch 계획 없음 · '
                'permission은 metadata 확인이나 다른 승인을 대신하지 않습니다.</p>'
            )
            return
        status_counts: dict[str, int] = {}
        for record in plan.records:
            status_counts[record.status] = status_counts.get(record.status, 0) + 1
        counts = " · ".join(
            f"{escape(status)} {count}" for status, count in sorted(status_counts.items())
        )
        independent = len(plan.independent_results_view())
        band_counts: dict[str, dict[str, int]] = {}
        band_reasons: dict[str, set[str]] = {}
        for record in plan.records:
            for band in record.bands:
                statuses = band_counts.setdefault(band.band, {})
                statuses[band.status] = statuses.get(band.status, 0) + 1
                if band.reason:
                    band_reasons.setdefault(band.band, set()).add(band.reason)
        readiness = " · ".join(
            f"{escape(band)} " + ", ".join(
                f"{escape(status)} {count}"
                for status, count in sorted(statuses.items())
            )
            for band, statuses in band_counts.items()
        )
        reasons = " · ".join(
            f"{escape(band)} reason: {escape('; '.join(sorted(items)))}"
            for band, items in band_reasons.items()
        )
        self.batch_status.object = (
            f'<p class="sers-evidence">plan {escape(plan.plan_id[:16])}… · '
            f"bands {escape(', '.join(plan.selected_bands))} · targets {len(plan.records)} · "
            f"{counts} · readiness {readiness} · {reasons} · independent {independent} · export "
            f"{escape(str(context.last_export) if context.last_export else '없음')}</p>"
        )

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
        run_reason = self.batch_run_blocked_reason()
        self.batch_run_button.disabled = run_reason is not None
        self.batch_run_button.description = run_reason or "고정한 계획을 실행합니다."
        self.batch_cancel_button.disabled = not self.state.workflow.busy
        export_reason = self.batch_export_blocked_reason()
        self.batch_export_button.disabled = export_reason is not None
        self.batch_export_button.description = export_reason or "새 폴더에 저장합니다."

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

    # -- server-local browser roots -------------------------------------

    def _on_browse_root(self, event: Any) -> None:
        self.browser.root_directory = event.new
        self.browser.directory = event.new
        self._render_browse_notice()

    def _on_range_edit(self, _event: Any) -> None:
        if not self._syncing_range:
            self.form.widgets["auto_range"].value = False

    def _sync_auto_range(self) -> None:
        """Show the automatically applied range in the editable fields."""
        submitted = self.form.value
        draft = self.state.workflow.draft
        if not submitted or not submitted.get("auto_range") or draft is None:
            return
        low, high = (float(v) for v in draft.acquisition_profile.region_search.search_range_cm1)
        widgets = self.form.widgets
        if (widgets["low"].value, widgets["high"].value) == (low, high):
            return
        self._syncing_range = True
        try:
            self.form.adopt({"low": low, "high": high})
        finally:
            self._syncing_range = False

    def _on_typed_source(self, _event: Any) -> None:
        self.form.widgets["source_mode"].value = "text"

    def _on_picked_source(self, event: Any) -> None:
        if event.new:
            self.form.widgets["source_mode"].value = "browser"

    def _on_browse_path(self, event: Any) -> None:
        path = os.path.abspath(os.path.expanduser(str(event.new or "")))
        root = self.browser.root_directory
        inside = os.path.normcase(path) == os.path.normcase(root) or os.path.normcase(
            path).startswith(os.path.normcase(os.path.join(root, "")))
        if not os.path.isdir(path):
            self._render_browse_notice(f"존재하지 않는 폴더라 이동하지 않았습니다: {path}")
            return
        if not inside:
            # This server only listens on loopback and the typed-path mode can
            # already read any local folder, so an explicitly typed existing
            # folder becomes a browse root instead of being refused.
            if path not in self.browse_root_select.options:
                self.browse_root_select.options = [*self.browse_root_select.options, path]
            self.browse_root_select.value = path
            return
        self._render_browse_notice()

    def _render_browse_notice(self, reason: str | None = None) -> None:
        root = self.browser.root_directory
        text = (
            f'<p class="sers-muted-note">현재 탐색 루트: {escape(root)}. 다른 폴더·드라이브는 '
            "아래 Directory 칸에 경로를 적고 Enter를 누르면 그 폴더로 이동합니다. 자주 쓰는 "
            "위치는 SERS_BROWSE_ROOTS 환경변수(경로를 "
            f"{escape(os.pathsep)}로 구분)에 넣으면 위 루트 목록에 미리 나타납니다.</p>"
        )
        if reason:
            text = f'<div class="sers-error" role="alert">{escape(reason)}</div>' + text
        self.browse_notice.object = text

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
            pn.Accordion(("서버 로컬 파일 브라우저", pn.Column(
                self.browse_root_select, self.browse_notice, widgets["browse"],
                sizing_mode="stretch_width", stylesheets=css,
            )), stylesheets=css, sizing_mode="stretch_width"),
            pn.Row(widgets["low"], widgets["high"], widgets["baseline"], stylesheets=css),
            widgets["auto_range"],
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
            self.load_discard_notice,
            self.intake_state,
            self.intake_evidence,
            self.ledger,
            self.warnings,
            self.exclusion_acknowledgement,
            pn.pane.HTML('<h3 class="sers-heading">코호트 선택 (A·B 공통)</h3>',
                         stylesheets=css),
            self.cohort_select,
            self.cohort_button,
            self.cohort_discard_notice,
            self.cohort_notice,
            self.cohort_evidence,
            self.spot_table,
            self.metal_table,
            pn.Accordion(("CPA P0 batch review (선택 · 고급 배치 분석)", pn.Column(
                pn.pane.HTML(
                    '<p class="sers-muted-note">CC는 기존 CPA 5-model 엔진으로 원시 '
                    'count와 joint background를 사용합니다. CN은 위 A staged 후보·모델 '
                    '검토에서 2190–2260 cm⁻¹ 영역을 확정한 경우에만 실행됩니다.</p>',
                    stylesheets=css),
                self.batch_form.widgets["bands"],
                pn.Row(
                    self.batch_form.widgets["display_low"],
                    self.batch_form.widgets["display_high"],
                    stylesheets=css,
                ),
                pn.Row(
                    self.batch_form.widgets["cc_low"],
                    self.batch_form.widgets["cc_high"],
                    stylesheets=css,
                ),
                pn.Row(
                    self.batch_form.widgets["cn_low"],
                    self.batch_form.widgets["cn_high"],
                    stylesheets=css,
                ),
                self.batch_form.widgets["permit_unconfirmed_analysis"],
                pn.Row(
                    self.batch_form.widgets["source_approved"],
                    self.batch_form.widgets["candidate_model_approved"],
                    self.batch_form.widgets["review_approved"],
                    self.batch_form.widgets["roles_approved"],
                    stylesheets=css,
                ),
                pn.Accordion(("고급 · 기존 CPABandSettings", pn.Column(
                    self.batch_form.widgets["maximum_fwhm_cm1"],
                    self.batch_form.widgets["starts"],
                    self.batch_form.widgets["asymmetric_starts"],
                    self.batch_form.widgets["max_nfev"],
                    self.batch_form.widgets["random_seed"],
                    self.batch_form.widgets["check_sensitivity"],
                    self.batch_form.widgets["center_drift_limit_cm1"],
                    self.batch_form.widgets["max_optimization_rounds"],
                    stylesheets=css,
                )), stylesheets=css, sizing_mode="stretch_width"),
                self.batch_form.submit_button,
                pn.Row(self.batch_run_button, self.batch_cancel_button, stylesheets=css),
                self.batch_discard_notice,
                self.batch_status,
                self.batch_export_path,
                self.batch_export_button,
                sizing_mode="stretch_width", stylesheets=css,
            )), stylesheets=css, sizing_mode="stretch_width"),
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
            self.discover_discard_notice,
            pn.pane.HTML(
                '<p class="sers-muted-note">B(SPOT 요약)는 후보 탐색 없이 위의 '
                '불러오기·코호트 선택만 사용합니다.</p>', stylesheets=css),
            self.record_select,
            self.preview,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
