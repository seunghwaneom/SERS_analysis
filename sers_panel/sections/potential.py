"""Workspace C: observed potential response (CC / CN / 2176), guided.

Separate from the staged NIR analysis and run on raw native counts. The
observed profile is not calibrated and the 2176 identity is not settled by
candidate review, so nothing here may be presented as a calibrated conclusion.

The order is the researcher's: source and window first, raw records loaded
and one experiment chosen explicitly, then the raw review (hash and
candidates, no fitting), then roles and settings applied against that review,
then explicit approval of the current source/review/settings, and only then
the run. Three gates carry real scientific weight and are ported literally.

Submitting the source form is the explicit configuration boundary. Submitting
it *while a worker runs* does not reconfigure anything: it retires that
generation and clears its evidence, because the settings the running fit was
launched with no longer match what the analyst is looking at.

Roles reach the core only through the lossless form adapter, and the core's
``BandRole``/``PotentialResponseSettings`` loaders stay the sole validators.
Nothing here duplicates a numerical rule or borrows a neighbouring candidate.

Approval lives in the workflow, bound to the current review and settings.
Changing a relevant input clears it; an identical re-apply does not. The run
is refused until that approval holds.
"""

from __future__ import annotations

import base64
import io
import json
import os
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import panel as pn

from sers_core import workspace_ux as ux
from sers_core.potential_response_form import (
    POTENTIAL_RESPONSE_FORM_SCHEMA,
    new_potential_response_form,
    parse_potential_response_form,
    potential_response_form_from_settings,
)

from .. import theme
from ..state import SessionState, SubmitForm

BOOTSTRAP_MODELS = {
    "Choose a fitted model": None,
    "R": "R", "S": "S", "RS": "RS", "R_W": "R_W", "RS_W": "RS_W", "E3": "E3",
}
CANDIDATE_COLUMNS = ["candidate_id", "center_cm1", "width_cm1", "bounds",
                     "support", "total", "flags"]
SOURCE_COLUMNS = ["record", "voltage", "calibration", "conflicts", "unverified",
                  "raw_file_sha256"]
MODEL_COLUMNS = ["group_id", "model_id", "status", "fit_records",
                 "covariance_available", "flags"]
FIGURE_ORDER = (
    "native_fit_residual", "voltage_trajectories", "envelope_shift",
    "area_widths", "component_slopes", "counterfactual_shapley",
    "injection_recovery",
)


def default_source() -> str:
    project = Path(__file__).resolve().parents[2]
    return os.environ.get("SERS_DATA_ROOT", str(project / "Data"))


def default_export_dir() -> str:
    project = Path(__file__).resolve().parents[2]
    return str(project / "output" / "potential-response")


def valid_bootstrap_models(result: Any, settings: Any) -> tuple[str, ...]:
    """Models fitted in *every* group, narrowed to those configured.

    A model missing from one group cannot be bootstrapped across the set, so
    the intersection is the honest offer rather than the union.
    """
    payload = result.to_payload() if result is not None else {}
    groups = payload.get("groups", ()) if isinstance(payload, dict) else ()
    model_sets = [
        {str(model_id) for model_id in group.get("models", {})}
        for group in (groups if isinstance(groups, (tuple, list)) else ())
        if isinstance(group, dict) and isinstance(group.get("models", {}), dict)
    ]
    if not model_sets:
        return ()
    valid = set.intersection(*model_sets)
    configured = getattr(settings, "models", ())
    if configured:
        valid.intersection_update(str(model_id) for model_id in configured)
    return tuple(sorted(valid))


def _positive_replicates(value: Any) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and int(value) == value and value > 0
    )


def _frame(rows: Any, columns: list[str]) -> pd.DataFrame:
    rows = [dict(row) for row in rows]
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def _json_bytes(payload: Any) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload, ensure_ascii=False, indent=2,
                                 allow_nan=False).encode("utf-8"))


class RoleRow:
    """The guided controls for one catalogue role.

    Manual identity lives here, not behind JSON: a band the candidate engine
    did not discover is named with origin=manual, its own candidate_id, its
    own bounds and a rationale. Nothing is borrowed from a nearby candidate.
    """

    def __init__(self, role: str, meaning: str, css: list[str]) -> None:
        self.role = role
        self.meaning = meaning
        self.use = pn.widgets.Checkbox(label=f"{role} 사용", value=False, stylesheets=css)
        # Wide enough to read "peak-<hash> · 1949.96 cm⁻¹": the reviewed
        # identity is the evidence the analyst confirms.
        self.candidate = pn.widgets.Select(
            label="후보 (ID · 중심 cm⁻¹)", options={"선택 안 함": None}, value=None,
            width=420, stylesheets=css)
        self.use_candidate_bounds = pn.widgets.Checkbox(
            label="검토된 후보 bounds 사용", value=False, stylesheets=css)
        self.low = pn.widgets.FloatInput(label="하한 (cm⁻¹)", value=None, stylesheets=css)
        self.high = pn.widgets.FloatInput(label="상한 (cm⁻¹)", value=None, stylesheets=css)
        self.confirmed_by = pn.widgets.TextInput(
            label="검토자 (confirmed_by)", value="", stylesheets=css)
        self.origin = pn.widgets.Select(
            label="origin", options=list(ux.ORIGINS), value="automatic", stylesheets=css)
        self.manual_candidate = pn.widgets.TextInput(
            label="manual candidate_id (미검출 밴드용)", value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.rationale = pn.widgets.TextInput(
            label="manual rationale (검토 근거 · 필수)", value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.center_mode = pn.widgets.Select(
            label="center_mode", options=list(ux.CENTER_MODES), value="linear",
            stylesheets=css)
        self.width_mode = pn.widgets.Select(
            label="width_mode", options=list(ux.WIDTH_MODES), value="constant",
            stylesheets=css)

    def set_candidates(self, labels: dict[str, str]) -> None:
        options = {"선택 안 함": None, **labels}
        current = self.candidate.value
        self.candidate.options = options
        self.candidate.value = current if current in options.values() else None

    def hydrate(self, values: dict[str, Any]) -> None:
        self.use.value = bool(values["use"])
        self.candidate.value = (
            values["candidate"] if values["candidate"] in self.candidate.options.values()
            else None
        )
        self.use_candidate_bounds.value = bool(values["use_candidate_bounds"])
        self.low.value = values["low"]
        self.high.value = values["high"]
        self.confirmed_by.value = str(values["confirmed_by"])
        self.origin.value = str(values["origin"])
        self.manual_candidate.value = str(values["manual_candidate"])
        self.rationale.value = str(values["rationale"])
        self.center_mode.value = str(values["center_mode"])
        self.width_mode.value = str(values["width_mode"])

    def payload(self, candidate_bounds: dict[str, Any]) -> dict[str, Any]:
        return ux.guided_band_row(
            role=self.role,
            candidate_value=self.candidate.value,
            manual_candidate=self.manual_candidate.value,
            origin=self.origin.value,
            rationale=str(self.rationale.value),
            use_candidate_bounds=bool(self.use_candidate_bounds.value),
            candidate_bounds=candidate_bounds,
            low=self.low.value, high=self.high.value,
            confirmed_by=str(self.confirmed_by.value),
            center_mode=self.center_mode.value,
            width_mode=self.width_mode.value,
        )

    def basic_layout(self, css: list[str]) -> pn.Column:
        return pn.Column(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b> · '
                         f'{escape(self.meaning)}</p>', stylesheets=css),
            pn.Row(self.use, self.candidate, self.use_candidate_bounds, self.low,
                   self.high, self.confirmed_by, stylesheets=css),
            pn.Row(self.origin, self.manual_candidate, self.rationale, stylesheets=css),
            sizing_mode="stretch_width", stylesheets=css,
        )

    def advanced_layout(self, css: list[str]) -> pn.Row:
        return pn.Row(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b></p>',
                         stylesheets=css),
            self.center_mode, self.width_mode, stylesheets=css,
        )


class PotentialResponseSection:
    """Intake, raw review, guided roles, explicit approval, run, validation, export."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        self._candidate_rows: tuple[dict[str, Any], ...] = ()
        self._candidate_bounds: dict[str, Any] = {}
        self._source_rows: tuple[dict[str, Any], ...] = ()
        self._experiment_options: dict[str, str] = {}
        self._result_key: Any = None

        # -- intake -----------------------------------------------------
        metadata_widgets = {
            f"meta_{field}": pn.widgets.TextInput(
                label=f"선택 · 획득 메타데이터 {field}" + (" (숫자)" if kind == "number" else ""),
                value="", sizing_mode="stretch_width", stylesheets=css)
            for field, kind in ux.METADATA_OVERRIDE_FIELDS.items()
        }
        self.form = SubmitForm(
            {
                "source": pn.widgets.TextInput(
                    label="Potential-response ASC 파일 또는 폴더 (서버 로컬)",
                    value=default_source(), sizing_mode="stretch_width",
                    stylesheets=css),
                "window_low": pn.widgets.FloatInput(
                    label="관측 창 시작 (cm⁻¹)", value=1700.0, stylesheets=css),
                "window_high": pn.widgets.FloatInput(
                    label="관측 창 끝 (cm⁻¹)", value=2400.0, stylesheets=css),
                "settings_path": pn.widgets.TextInput(
                    label="선택 · 사전 바인딩 설정 JSON 파일 경로", value="",
                    sizing_mode="stretch_width", stylesheets=css),
                "metadata_path": pn.widgets.TextInput(
                    label="선택 · 메타데이터 override JSON 파일 경로", value="",
                    sizing_mode="stretch_width", stylesheets=css),
                **metadata_widgets,
            },
            submit_label="Potential-response source·창·메타데이터 적용",
            on_submit=self._on_form_submitted,
            stylesheets=css,
        )
        self.form.subscribe(self.render)

        self.load_button = pn.widgets.Button(
            label="C · 원자료 불러오기 (후보 탐색 없음)", disabled=True,
            stylesheets=css, description="먼저 source를 적용하세요.")
        self.load_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.load_potential_response_records,
            "Potential-response 원자료 불러오기"))
        self.experiment_select = pn.widgets.Select(
            label="실험(experiment) 선택", options={}, sizing_mode="stretch_width",
            stylesheets=css)
        self.experiment_select.param.watch(lambda _e: self._sync_buttons(), "value")
        self.experiment_button = pn.widgets.Button(
            label="선택한 실험 적용", disabled=True, stylesheets=css,
            description="원자료를 불러온 뒤 실험을 고르면 활성화됩니다.")
        self.experiment_button.on_click(self._on_experiment)
        self.experiment_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.review_button = pn.widgets.Button(
            label="C · 원자료·후보 검토 (자동 피팅 없음)", color="success",
            disabled=True, stylesheets=css,
            description="설정을 적용하고 실험을 선택해야 활성화됩니다.")
        self.review_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.review_potential_response,
            "Potential-response 원자료·후보 검토"))
        self.review_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # -- raw review -------------------------------------------------
        self.record_select = pn.widgets.Select(
            label="관측 원 스펙트럼", options={}, sizing_mode="stretch_width",
            stylesheets=css)
        self.record_select.param.watch(lambda _e: self.render_preview(), "value")
        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.review_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.source_table = pn.widgets.Tabulator(
            _frame((), SOURCE_COLUMNS), show_index=False, page_size=10, disabled=True,
            sizing_mode="stretch_width", stylesheets=css, visible=False)
        self.review_warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.review_table = pn.widgets.Tabulator(
            _frame((), CANDIDATE_COLUMNS), show_index=False, page_size=12,
            disabled=True, sizing_mode="stretch_width", stylesheets=css)

        # -- guided roles and settings -----------------------------------
        self.roles = {role: RoleRow(role, meaning, css) for role, meaning in ux.ROLE_CATALOG}
        self._role_order: tuple[str, ...] = ()
        self.extra_bands = pn.widgets.TextAreaInput(
            label="고급 · 추가/사용자 정의 역할 행 (BandRole JSON 배열; 비우면 없음)",
            value="", rows=4, sizing_mode="stretch_width", stylesheets=css)
        self.settings_controls = self._build_settings_controls(css)
        self.form_json = pn.widgets.TextAreaInput(
            label="고급 · 설정 JSON 가져오기 (기존 settings 또는 form/v1)", value="",
            rows=8, sizing_mode="stretch_width", stylesheets=css)

        self.apply_button = pn.widgets.Button(
            label="역할·설정 적용 (재검토 없이)", color="success", disabled=True,
            stylesheets=css, description="역할 적용 전에 원자료·후보 검토를 먼저 실행하세요.")
        self.apply_button.on_click(self._on_apply_roles)
        self.hydrate_button = pn.widgets.Button(
            label="적용된 설정으로 폼 다시 채우기", disabled=True, stylesheets=css,
            description="적용된 설정이 있어야 활성화됩니다.")
        self.hydrate_button.on_click(lambda _e: self.state.execute(
            self._hydrate, "적용된 설정으로 폼 채우기", background=False))
        self.import_button = pn.widgets.Button(
            label="가져온 설정 JSON 그대로 적용", disabled=True, stylesheets=css,
            description="역할 적용 전에 원자료·후보 검토를 먼저 실행하세요.")
        self.import_button.on_click(self._on_apply_json)
        self.apply_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.window_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # -- approval and run -------------------------------------------
        self.applied_table = pn.widgets.Tabulator(
            _frame((), ["항목", "값"]), show_index=False, page_size=12, disabled=True,
            sizing_mode="stretch_width", stylesheets=css, visible=False)
        self.applied_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.form_download = pn.widgets.FileDownload(
            callback=self._form_json_bytes, filename="potential-response-form.json",
            label="현재 적용된 폼 JSON 내려받기 (손실 없음)", disabled=True,
            stylesheets=css)
        self.settings_download = pn.widgets.FileDownload(
            callback=self._settings_json_bytes, filename="potential-response-settings.json",
            label="기존 CLI·Tk용 설정 JSON 내려받기", disabled=True, stylesheets=css)
        self.template_download = pn.widgets.FileDownload(
            callback=lambda: _json_bytes(new_potential_response_form()),
            filename="potential-response-form-template.json",
            label="빈 설정 양식 내려받기 (dataclass 기본값)", stylesheets=css)
        self.approve_button = pn.widgets.Button(
            label="현재 source·review·역할/설정 승인", color="success", disabled=True,
            stylesheets=css, description="승인 전에 역할·설정을 적용하세요.")
        self.approve_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.approve_potential_response,
            "Potential-response 승인", background=False))
        self.approval_evidence = pn.pane.HTML(sizing_mode="stretch_width",
                                              stylesheets=css)
        self.run_button = pn.widgets.Button(
            label="승인된 설정으로 실행", color="success", disabled=True,
            stylesheets=css,
            description="실행 전에 현재 source·review·역할/설정을 명시적으로 승인하세요.")
        self.run_button.on_click(self._on_run)
        self.run_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # -- result, validation, export ---------------------------------
        self.result_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.model_table = pn.widgets.Tabulator(
            _frame((), MODEL_COLUMNS), show_index=False, page_size=12, disabled=True,
            sizing_mode="stretch_width", stylesheets=css, visible=False)
        self.result_warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.result_figures = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.result_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.replicates = pn.widgets.IntInput(
            label="moving-block bootstrap replicates (0=disabled)",
            value=0, start=0, step=1, stylesheets=css)
        self.block_size = pn.widgets.IntInput(
            label="bootstrap block size", value=8, start=1, step=1, stylesheets=css)
        self.seed = pn.widgets.IntInput(
            label="bootstrap seed", value=1337, start=0, step=1, stylesheets=css)
        self.model = pn.widgets.Select(
            label="bootstrap model (select a fitted model)",
            options=BOOTSTRAP_MODELS, value=None, stylesheets=css)
        self.shared = pn.widgets.Checkbox(
            label="compatible native grids: share blocks across voltages",
            value=False, stylesheets=css)
        for widget in (self.replicates, self.model):
            widget.param.watch(lambda _e: self._sync_validation(), "value")
        self.model_hint = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.validate_button = pn.widgets.Button(
            label="Optional bootstrap validation (explicit)",
            disabled=True, stylesheets=css,
            description="양의 replicate 수와 현재 결과에 적합된 모델이 필요합니다.")
        self.validate_button.on_click(self._on_validate)

        self.export_path = pn.widgets.TextInput(
            label="새 potential-response report 폴더", value=default_export_dir(),
            sizing_mode="stretch_width", stylesheets=css)
        self.export_path.param.watch(lambda _e: self.render(), "value")
        self.export_button = pn.widgets.Button(
            label="Potential-response report 저장 (no refit)",
            disabled=True, stylesheets=css,
            description="실행 결과와 저장 폴더가 있어야 활성화됩니다.")
        self.export_button.on_click(lambda _e: self.state.execute(
            lambda: self.state.workflow.export_potential_response(
                str(self.export_path.value or "").strip()),
            "Potential-response report export"))
        self.export_paths = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.state.subscribe(self.render)
        self.render()

    # -- advanced numerical controls -------------------------------------

    @staticmethod
    def _build_settings_controls(css: list[str]) -> dict[str, Any]:
        """Advanced controls start at the installed dataclass defaults."""
        defaults = ux.settings_field_defaults()
        values = ux.settings_form_values(None)
        labels = ux.model_choice_labels(defaults["models"])
        number = lambda key, label, **kw: pn.widgets.FloatInput(  # noqa: E731
            label=label, value=float(values[key]), stylesheets=css, **kw)
        integer = lambda key, label, **kw: pn.widgets.IntInput(  # noqa: E731
            label=label, value=int(values[key]), stylesheets=css, **kw)
        return {
            "models": pn.widgets.MultiChoice(
                label="비교할 모형 (기본 전체)", options=labels,
                value=[model for model in values["models"]],
                sizing_mode="stretch_width", stylesheets=css),
            "cc_window_low": number("cc_window_low", "CC 창 시작 (cm⁻¹)"),
            "cc_window_high": number("cc_window_high", "CC 창 끝 (cm⁻¹)"),
            "background": pn.widgets.Select(
                label="배경 모형", options=list(ux.BACKGROUND_MODES),
                value=values["background"], stylesheets=css),
            "knot_spacing_cm1": number("knot_spacing_cm1", "knot 간격 (cm⁻¹)"),
            "baseline_penalty": number("baseline_penalty", "baseline curvature penalty"),
            "noise_model": pn.widgets.Select(
                label="잡음 모형", options=list(ux.NOISE_MODELS),
                value=values["noise_model"], stylesheets=css),
            "starts": integer("starts", "optimizer 시작점 수 (starts)", start=1, step=1),
            "max_nfev": integer("max_nfev", "평가 한도 (max_nfev)", start=1, step=1),
            "seed": integer("seed", "seed", start=0, step=1),
            "noise_max_iterations": integer(
                "noise_max_iterations", "잡음 반복 한도", start=1, step=1),
            "noise_tolerance": number("noise_tolerance", "잡음 수렴 허용오차"),
            "minimum_points": integer("minimum_points", "최소 관측점 수", start=1, step=1),
            "eta": number("eta", "eta"),
            "fit_eta": pn.widgets.Checkbox(label="fit_eta", value=bool(values["fit_eta"]),
                                           stylesheets=css),
            "asymmetry": number("asymmetry", "asymmetry"),
            "fit_asymmetry": pn.widgets.Checkbox(
                label="fit_asymmetry", value=bool(values["fit_asymmetry"]), stylesheets=css),
            "u0": pn.widgets.TextInput(label="u0 (V, 비우면 없음)", value=values["u0"],
                                       stylesheets=css),
            "reference_record_id": pn.widgets.TextInput(
                label="reference_record_id (비우면 없음)",
                value=values["reference_record_id"], stylesheets=css),
        }

    def _settings_values(self) -> dict[str, Any]:
        controls = self.settings_controls
        values = {key: controls[key].value for key in ux.WIDGET_OWNED_SETTINGS}
        values["models"] = list(controls["models"].value)
        values["cc_window_low"] = controls["cc_window_low"].value
        values["cc_window_high"] = controls["cc_window_high"].value
        values["u0"] = controls["u0"].value
        values["reference_record_id"] = controls["reference_record_id"].value
        return values

    def _hydrate(self) -> None:
        """Rebuild the guided controls from the applied settings, explicitly."""
        settings = self.state.workflow.potential_settings
        if settings is None:
            raise ValueError("적용된 설정이 없습니다.")
        values = ux.settings_form_values(settings)
        controls = self.settings_controls
        for key in ux.WIDGET_OWNED_SETTINGS:
            if key == "models":
                controls[key].value = list(values[key])
            else:
                controls[key].value = values[key]
        for key in ("cc_window_low", "cc_window_high", "u0", "reference_record_id"):
            controls[key].value = values[key]
        state = ux.role_form_values(settings, candidate_ids=self._candidate_bounds)
        for role, row in self.roles.items():
            row.hydrate(state["values"][role])
        self._role_order = tuple(state["order"])
        self.extra_bands.value = (
            json.dumps(list(state["extras"]), ensure_ascii=False, indent=2, allow_nan=False)
            if state["extras"] else ""
        )

    # -- the configuration boundary ------------------------------------

    def _on_form_submitted(self, values: dict[str, Any]) -> None:
        """A submit while busy retires that generation instead of reconfiguring."""
        workflow = self.state.workflow
        if workflow.busy:
            self.state.execute(
                workflow.block_form_submission_while_busy,
                "Potential-response settings changed while busy",
                background=False,
            )
            return

        def apply_form() -> None:
            guided = ux.metadata_override_payload({
                key[5:]: value for key, value in values.items() if key.startswith("meta_")
            })
            path = str(values["metadata_path"]).strip()
            if guided and path:
                raise ValueError(
                    "메타데이터는 안내 입력과 JSON 파일 중 하나만 사용하세요. 둘 다 유지할 수 없습니다.")
            source = str(values["source"]).strip()
            if not source:
                raise ValueError("Potential-response source 경로를 입력하세요.")
            workflow.configure_potential_response(
                source,
                settings=str(values["settings_path"]).strip() or None,
                metadata_overrides=path or (guided or None),
                window_cm1=(values["window_low"], values["window_high"]),
            )

        self.state.execute(apply_form, "Potential-response settings applied",
                           background=False)

    # -- actions -------------------------------------------------------

    def _on_experiment(self, _event: Any) -> None:
        experiment = self.experiment_select.value
        if not experiment:
            return
        self.state.execute(
            lambda: self.state.workflow.select_potential_response_experiment(experiment),
            "Potential-response 실험 선택", background=False)

    def _review_hash(self) -> str | None:
        review = self.state.workflow.potential_review
        return review.get("input_sha256") if review else None

    def _role_rows(self) -> tuple[dict[str, Any], ...]:
        guided = {
            role: row.payload(self._candidate_bounds)
            for role, row in self.roles.items() if row.use.value
        }
        extras = ux.parse_extra_band_rows(self.extra_bands.value)
        rows = ux.assemble_band_rows(guided, extras, self._role_order)
        if not rows:
            raise ValueError("역할을 최소 하나 선택하거나 추가 역할 행을 입력하세요.")
        return rows

    def _on_apply_roles(self, _event: Any) -> None:
        if self.apply_blocked_reason() is not None:
            return
        workflow = self.state.workflow
        review = workflow.potential_review

        def action() -> None:
            settings_payload = ux.settings_payload_from_values(
                self._settings_values(), retained=workflow.potential_settings,
                window_cm1=review.get("window_cm1"))
            payload = ux.band_rows_to_form(
                settings_payload, self._role_rows(), schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
            settings = parse_potential_response_form(
                payload, review_input_sha256=self._review_hash())
            workflow.apply_reviewed_potential_response_settings(settings)

        self.state.execute(action, "역할·설정 적용", background=False)

    def _on_apply_json(self, _event: Any) -> None:
        if self.apply_blocked_reason() is not None:
            return

        def action() -> None:
            text = str(self.form_json.value).strip()
            if not text:
                raise ValueError("가져올 JSON payload를 입력하세요.")
            settings = ux.parse_settings_import(text, review_input_sha256=self._review_hash())
            self.state.workflow.apply_reviewed_potential_response_settings(settings)
            # Imported values become the guided form, so a later re-apply
            # cannot silently fall back to defaults.
            self._hydrate()

        self.state.execute(action, "설정 JSON 적용", background=False)

    def _on_run(self, _event: Any) -> None:
        reason = self.run_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(self.state.workflow.run_approved_potential_response,
                           "Potential-response 관측 profile 피팅")

    def _validation_ready(self) -> bool:
        workflow = self.state.workflow
        valid = valid_bootstrap_models(workflow.potential_result,
                                       workflow.potential_settings)
        return (
            not workflow.busy
            and not workflow.potential_form_blocked
            and workflow.potential_result is not None
            and _positive_replicates(self.replicates.value)
            and self.model.value in valid
        )

    def _on_validate(self, _event: Any) -> None:
        if not self._validation_ready():
            self.state.notice = (
                "Choose a positive replicate count and a fitted model from the "
                "current result."
            )
            self.state.refresh(force=True)
            return
        self.state.execute(
            lambda: self.state.workflow.validate_potential_response(
                n_replicates=int(self.replicates.value),
                block_size=int(self.block_size.value),
                seed=int(self.seed.value),
                shared_across_voltages=bool(self.shared.value),
                model_id=str(self.model.value),
            ),
            "Potential-response bootstrap validation",
        )

    def _form_json_bytes(self) -> io.BytesIO:
        settings = self.state.workflow.potential_settings
        if settings is None:
            raise ValueError("적용된 설정이 없습니다.")
        return _json_bytes(potential_response_form_from_settings(settings))

    def _settings_json_bytes(self) -> io.BytesIO:
        settings = self.state.workflow.potential_settings
        if settings is None:
            raise ValueError("적용된 설정이 없습니다.")
        return _json_bytes(settings.to_dict())

    # -- gates ---------------------------------------------------------

    def load_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return "계산이 끝난 뒤 불러올 수 있습니다."
        if workflow.potential_form_blocked:
            return "계산 중 설정이 바뀌어 근거가 폐기되었습니다. 설정을 다시 제출하세요."
        if not workflow.potential_source:
            return "먼저 source를 적용하세요."
        return None

    def review_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        return ux.review_blocked_reason(
            busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
            source=workflow.potential_source,
            experiment_id=workflow.potential_experiment_id)

    def apply_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        return ux.apply_blocked_reason(
            busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
            review=workflow.potential_review)

    def approve_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        return ux.approve_blocked_reason(
            busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
            review=workflow.potential_review, settings=workflow.potential_settings)

    def run_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        return ux.run_blocked_reason(
            busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
            review=workflow.potential_review, settings=workflow.potential_settings,
            approved=workflow.potential_approved)

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        self._render_intake()
        self._render_review()
        self._render_roles()
        self._render_approval()
        self._render_result()
        self._sync_validation()
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        workflow = self.state.workflow
        load_reason = self.load_blocked_reason()
        self.load_button.disabled = load_reason is not None
        if load_reason:
            self.load_button.description = load_reason
        select_reason = load_reason or (
            "실험을 고르세요." if self.experiment_select.value is None else None)
        self.experiment_button.disabled = select_reason is not None
        if select_reason:
            self.experiment_button.description = select_reason
        review_reason = self.review_blocked_reason()
        self.review_button.disabled = review_reason is not None
        self.review_reason.object = (
            f'<p class="sers-muted-note">{escape(review_reason)}</p>' if review_reason else "")
        apply_reason = self.apply_blocked_reason()
        self.apply_button.disabled = apply_reason is not None
        self.import_button.disabled = apply_reason is not None
        self.apply_reason.object = (
            f'<p class="sers-muted-note">{escape(apply_reason)}</p>' if apply_reason else "")
        self.hydrate_button.disabled = workflow.potential_settings is None
        approve_reason = self.approve_blocked_reason()
        self.approve_button.disabled = approve_reason is not None
        if approve_reason:
            self.approve_button.description = approve_reason
        run_reason = self.run_blocked_reason()
        self.run_button.disabled = run_reason is not None
        self.run_reason.object = (
            f'<p class="sers-muted-note">{escape(run_reason)}</p>' if run_reason else "")
        destination = str(self.export_path.value or "").strip()
        self.export_button.disabled = (
            workflow.busy or workflow.potential_form_blocked
            or workflow.potential_result is None or not destination
        )
        self.export_paths.object = (
            f'<p class="sers-evidence">{escape(str(workflow.potential_last_export))}</p>'
            if workflow.potential_last_export else ""
        )

    def _render_intake(self) -> None:
        workflow = self.state.workflow
        available = tuple(workflow.potential_experiments)
        labels = {f"{Path(value).name or value} · {value}": value for value in available}
        if labels != self._experiment_options:
            self._experiment_options = labels
            self.experiment_select.options = labels
            current = workflow.potential_experiment_id
            if current in labels.values():
                self.experiment_select.value = current
            elif len(labels) == 1:
                self.experiment_select.value = next(iter(labels.values()))
            else:
                self.experiment_select.value = None
        mixed = len(labels) > 1 and workflow.potential_experiment_id is None
        self.experiment_notice.object = (
            '<div class="sers-error" role="alert">여러 실험이 섞여 있습니다. 후보 검토 전에 '
            "하나를 명시적으로 선택하세요.</div>" if mixed else ""
        )
        window = workflow.potential_window_cm1
        self.intake_evidence.object = (
            f'<p class="sers-evidence">source: {escape(workflow.potential_source or "없음")} · '
            f"관측 창 {window[0]:g}–{window[1]:g} cm⁻¹ · 선택 실험 "
            f"{escape(workflow.potential_experiment_id or '없음')} · 선택 기록 "
            f"{len(workflow.potential_records)}개</p>"
        )
        options = {
            f"{index + 1} · {os.path.basename(record.filepath)}": index
            for index, record in enumerate(workflow.potential_records)
        }
        if options != self.record_select.options:
            self.record_select.options = options
            if self.record_select.value not in options.values():
                self.record_select.value = next(iter(options.values()), None)

    def _render_review(self) -> None:
        workflow = self.state.workflow
        review = workflow.potential_review
        rows = ux.candidate_rows(review)
        if rows != self._candidate_rows:
            self._candidate_rows = rows
            self._candidate_bounds = {
                str(row["candidate_id"]): row["bounds_cm1"] for row in rows}
            self.review_table.value = _frame(
                ({**row, "bounds": (f"{row['bounds_cm1'][0]:g}–{row['bounds_cm1'][1]:g}"
                                    if row["bounds_cm1"] else "")} for row in rows),
                CANDIDATE_COLUMNS)
            labels = ux.candidate_choice_labels(rows)
            for row in self.roles.values():
                row.set_candidates(labels)
        source_rows = ux.source_review_rows(review)
        if source_rows != self._source_rows:
            self._source_rows = source_rows
            self.source_table.value = _frame(source_rows, SOURCE_COLUMNS)
        self.source_table.visible = bool(source_rows)
        digest = (f"input_sha256: {escape(str(review.get('input_sha256')))}" if review
                  else "후보 review가 아직 없습니다.")
        self.review_evidence.object = f'<p class="sers-evidence">{digest}</p>'
        warnings = tuple(workflow.potential_warnings)
        if warnings:
            folded = ux.warning_digest(warnings)
            detail = ""
            if folded["abbreviated"]:
                detail = (
                    f"<details><summary>검토 경고 상세 {folded['count']}건</summary>"
                    f"<pre class=\"sers-evidence\">{escape(chr(10).join(warnings))}</pre>"
                    "</details>"
                )
            self.review_warnings.object = (
                f'<div class="sers-error" role="alert">원자료 검토 경고 {folded["count"]}건 '
                "(제외·OCV·중복 포함)\n"
                + "\n".join(escape(line) for line in folded["headlines"]) + "</div>" + detail
            )
        else:
            self.review_warnings.object = ""
        self.render_preview()

    def render_preview(self) -> None:
        workflow = self.state.workflow
        if workflow.busy:
            self.preview.object = (
                '<p class="sers-muted-note">계산 중에는 관측 스펙트럼 미리보기를 잠시 쉽니다.</p>')
            return
        index = self.record_select.value
        records = workflow.potential_records
        if index is None or not (0 <= index < len(records)):
            self.preview.object = (
                '<p class="sers-muted-note">원자료를 불러오면 관측 스펙트럼이 먼저 표시됩니다.</p>')
            return
        from sers_core.preview_views import potential_raw_preview

        marks = tuple(
            (role, row.low.value if not row.use_candidate_bounds.value else
             self._candidate_bounds.get(str(row.candidate.value), (None, None))[0],
             row.high.value if not row.use_candidate_bounds.value else
             self._candidate_bounds.get(str(row.candidate.value), (None, None))[1])
            for role, row in self.roles.items() if row.use.value
        )
        bounds = tuple((role, (low, high)) for role, low, high in marks
                       if low is not None and high is not None)
        try:
            png = potential_raw_preview(records[index], workflow.potential_window_cm1, bounds)
        except (ValueError, RuntimeError) as error:
            self.preview.object = f'<div class="sers-error" role="alert">{escape(str(error))}</div>'
            return
        encoded = base64.b64encode(png).decode("ascii")
        self.preview.object = (
            f'<img src="data:image/png;base64,{encoded}" '
            'alt="관측 원 스펙트럼과 검토 창" style="width:100%;height:auto;">'
        )

    def _render_roles(self) -> None:
        review = self.state.workflow.potential_review
        window = review.get("window_cm1") if review else None
        self.window_evidence.object = (
            '<p class="sers-evidence">현재 관측 창: '
            + (f"{window[0]:g}–{window[1]:g} cm⁻¹" if window else "review 없음")
            + f" · review_input_sha256: {escape(str(self._review_hash()))}</p>"
        )

    def _render_approval(self) -> None:
        workflow = self.state.workflow
        settings = workflow.potential_settings
        rows = ux.applied_settings_rows(settings)
        self.applied_table.value = _frame(rows, ["항목", "값"])
        self.applied_table.visible = bool(rows)
        self.applied_note.object = (
            "" if rows else '<p class="sers-muted-note">아직 적용된 역할·설정이 없습니다.</p>')
        self.form_download.disabled = settings is None
        self.settings_download.disabled = settings is None
        summary = ux.approval_summary(workflow.potential_approved)
        self.approval_evidence.object = (
            '<pre class="sers-evidence">' + escape(json.dumps({
                **summary,
                "review_input_sha256": self._review_hash(),
                "settings_sha256": None if settings is None else settings.settings_hash,
            }, ensure_ascii=False, sort_keys=True, allow_nan=False)) + "</pre>"
        )

    def _render_result(self) -> None:
        workflow = self.state.workflow
        result = workflow.potential_result
        if result is None:
            self._result_key = None
            self.result_summary.object = (
                '<p class="sers-muted-note">실행 후 진단과 결과 그림이 표시됩니다.</p>')
            self.model_table.visible = False
            self.result_warnings.object = ""
            self.result_figures.object = ""
            self.result_details.object = ""
            return
        key = (id(result), workflow.busy)
        if key == self._result_key:
            return
        self._result_key = key

        payload = result.to_payload()
        validation = payload.get("validation", {})
        config = validation.get("configuration", {}) if isinstance(validation, dict) else {}
        groups = payload.get("groups", ()) or ()
        models = valid_bootstrap_models(result, None)
        model_rows = ux.potential_model_rows(payload)
        summary = [
            ("status", payload.get("status")),
            ("calibration_status", "observed_profile_uncalibrated"),
            ("input_sha256", payload.get("provenance", {}).get("input_sha256")),
            ("settings_sha256", payload.get("settings_sha256")),
            ("groups", len(groups)),
            ("원자료 record 수", len(payload.get("audit", {}).get("records", ()))),
            ("적합 모형", ", ".join(models) or "없음"),
            ("validation_status", validation.get("status", "not_requested")
             if isinstance(validation, dict) else "unavailable"),
            ("bootstrap_replicates", config.get("n_replicates", 0)
             if isinstance(config, dict) else 0),
        ]
        scope = payload.get("diagnostics", {}).get("voltage_scope", {})
        scope_rows = [
            (label, json.dumps(scope.get(key), ensure_ascii=False, allow_nan=False))
            for label, key in (
                ("Au/Ag 비교 상태", "status"),
                ("금속별 전체 측정 전위 범위 (V)", "full_ranges"),
                ("전위 범위 교집합 (V)", "overlap_au_ag_range"),
                ("실제 공통 측정 전위 (V)", "actual_common_au_ag_voltages"),
                ("실제 공통 측정 전위의 범위 (V)", "actual_common_au_ag_range"),
            )
        ]

        def table(caption: str, pairs: list[tuple[str, Any]]) -> str:
            body = "".join(f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>"
                           for k, v in pairs)
            return (f'<table class="sers-evidence"><caption>{caption}</caption>'
                    f"<tbody>{body}</tbody></table>")

        self.result_summary.object = (
            table("결과 요약 (관측 profile · 보정 없음)", summary)
            + table("Au/Ag 전위 범위 비교 · 교집합은 공통 측정점이 아닙니다", scope_rows)
        )
        self.model_table.value = _frame(model_rows, MODEL_COLUMNS)
        self.model_table.visible = bool(model_rows)
        flagged = [f"{row['group_id']} / {row['model_id']}: {row['status']} · {row['flags']}"
                   for row in model_rows if row["flags"]]
        self.result_warnings.object = (
            '<div class="sers-error" role="alert">수치 경고를 확인하세요. 실행 완료는 모형 '
            "수렴이나 불확도 검증을 뜻하지 않습니다.\n"
            + "\n".join(escape(line) for line in flagged) + "</div>" if flagged else ""
        )
        self.result_details.object = (
            "<details><summary>상세 진단·제외·해석 범위</summary>"
            '<pre class="sers-evidence">' + escape(json.dumps(
                {key: payload.get(key) for key in
                 ("exclusions", "failures", "interpretation_scope", "diagnostics")},
                ensure_ascii=False, indent=2, allow_nan=False, default=str))
            + "</pre></details>"
        )

        if workflow.busy:
            self.result_figures.object = (
                '<p class="sers-muted-note">계산 중에는 결과 그림을 잠시 쉽니다.</p>')
            return
        from sers_core.plotting import MATPLOTLIB_LOCK
        from sers_core.potential_response_reporting import (
            build_potential_response_figures,
        )

        parts = []
        with MATPLOTLIB_LOCK:
            built = build_potential_response_figures(payload)
            for name in dict.fromkeys((*FIGURE_ORDER, *built)):
                if name not in built:
                    continue
                figure = built[name]
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
                figure.clear()
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                parts.append(
                    f'<p class="sers-muted-note"><b>{escape(name)}</b></p>'
                    f'<img src="data:image/png;base64,{encoded}" alt="{escape(name)}" '
                    'style="width:100%;height:auto;">'
                )
        self.result_figures.object = "".join(parts)

    def _sync_validation(self) -> None:
        workflow = self.state.workflow
        valid = valid_bootstrap_models(workflow.potential_result,
                                       workflow.potential_settings)
        self.model_hint.object = (
            '<p class="sers-evidence">Valid fitted models: '
            f'{", ".join(valid)}</p>' if valid else
            '<p class="sers-muted-note">Run potential-response first; no fitted '
            'model is available.</p>'
        )
        self.validate_button.disabled = not self._validation_ready()

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        widgets = self.form.widgets
        meta = [widgets[key] for key in widgets if key.startswith("meta_")]
        controls = self.settings_controls
        return pn.Column(
            pn.pane.HTML(
                '<h2 class="sers-heading">C · 관측 전위 응답 · 자료와 창</h2>'
                '<p class="sers-muted-note">이 경로는 staged NIR 분석과 분리되어 원 native '
                'counts를 사용합니다. 관측 profile은 보정되지 않으며'
                '(observed_profile_uncalibrated), 2176 정체성은 후보 확인으로 확정되지 '
                '않습니다. CC/CPA/UV-Vis 보정 근거는 분리된 상태로 유지됩니다.</p>',
                stylesheets=css),
            widgets["source"],
            pn.Row(widgets["window_low"], widgets["window_high"], stylesheets=css),
            pn.Accordion(("선택 · 사전 바인딩 설정 파일과 획득 메타데이터", pn.Column(
                widgets["settings_path"], widgets["metadata_path"], *meta,
                pn.pane.HTML('<p class="sers-muted-note">빈 항목은 보내지 않습니다. '
                             '획득 메타데이터를 지어내지 않습니다.</p>', stylesheets=css),
                stylesheets=css)), stylesheets=css, sizing_mode="stretch_width"),
            self.form.submit_button,
            self.load_button,
            self.experiment_select,
            self.experiment_notice,
            self.experiment_button,
            self.intake_evidence,
            self.review_button,
            self.review_reason,

            pn.pane.HTML('<h3 class="sers-heading">C · 원자료 검토 → 후보 검토</h3>',
                         stylesheets=css),
            self.record_select,
            self.preview,
            self.review_evidence,
            self.source_table,
            self.review_warnings,
            self.review_table,

            pn.pane.HTML(
                '<h3 class="sers-heading">C · 역할 지정과 설정 적용</h3>'
                '<p class="sers-muted-note">역할 이름은 검색·보고용이며 화학종 배정이 '
                '아닙니다. CN·band_2090·band_2176·auxiliary는 각각 독립적으로 선택 사항이고, '
                'CC를 쓰면 <b>CC_low·CC_mid·CC_high 세 개를 모두</b> 지정해야 합니다(핵심 '
                'validator 규칙). 검토자(confirmed_by)는 비어 있으며 분석자가 직접 '
                '입력합니다.</p>'
                '<p class="sers-muted-note">후보 탐색이 찾지 못한 밴드(예: CC 가운데 성분)는 '
                '<b>origin=manual + manual candidate_id + 하한/상한(cm⁻¹) + manual '
                'rationale</b>로 직접 지정합니다. JSON은 필요하지 않습니다. 가까운 다른 후보를 '
                '대신 배정하거나 그 bounds를 빌려 쓰지 않으며, rationale이 비어 있으면 핵심 '
                'validator가 거부합니다.</p>', stylesheets=css),
            *(row.basic_layout(css) for row in self.roles.values()),
            pn.Row(self.apply_button, self.hydrate_button, stylesheets=css),
            self.apply_reason,
            self.window_evidence,
            pn.Accordion(("C · 고급 설정 (기본값 유지)", pn.Column(
                pn.pane.HTML('<p class="sers-muted-note">아래 값은 설치된 dataclass 기본값에서 '
                             '시작합니다. 수치 정책을 바꾸지 않고 경계 QA를 위해 노출합니다.</p>',
                             stylesheets=css),
                pn.Row(controls["models"], controls["background"], controls["noise_model"],
                       stylesheets=css),
                pn.Row(controls["cc_window_low"], controls["cc_window_high"],
                       controls["knot_spacing_cm1"], controls["baseline_penalty"],
                       stylesheets=css),
                pn.Row(controls["starts"], controls["max_nfev"], controls["seed"],
                       controls["noise_max_iterations"], controls["noise_tolerance"],
                       controls["minimum_points"], stylesheets=css),
                pn.Row(controls["eta"], controls["fit_eta"], controls["asymmetry"],
                       controls["fit_asymmetry"], controls["u0"],
                       controls["reference_record_id"], stylesheets=css),
                pn.pane.HTML('<p class="sers-muted-note">역할별 nuisance 모드 '
                             '(center_mode · width_mode)</p>', stylesheets=css),
                *(row.advanced_layout(css) for row in self.roles.values()),
                self.extra_bands,
                self.form_json,
                self.import_button,
                pn.pane.HTML('<p class="sers-muted-note">가져온 JSON은 같은 어댑터와 validator를 '
                             '그대로 통과합니다. 표현할 수 없는 값은 버리지 않고 오류로 '
                             '거부합니다.</p>', stylesheets=css),
                stylesheets=css)), stylesheets=css, sizing_mode="stretch_width"),

            pn.pane.HTML('<h3 class="sers-heading">C · 적용 결과 확인과 승인</h3>',
                         stylesheets=css),
            self.applied_note,
            self.applied_table,
            pn.Row(self.form_download, self.settings_download, self.template_download,
                   stylesheets=css),
            self.approve_button,
            self.approval_evidence,
            self.run_button,
            self.run_reason,
            pn.pane.HTML('<p class="sers-muted-note">실행 결과는 조건부 observed profile이며 '
                         'calibration이나 metal identity를 자동으로 부여하지 않습니다.</p>',
                         stylesheets=css),

            pn.pane.HTML('<h3 class="sers-heading">C · 결과 (요약 · 원자료/모델/잔차 · '
                         '전위 응답)</h3>', stylesheets=css),
            self.result_summary,
            self.model_table,
            self.result_warnings,
            self.result_figures,
            self.result_details,
            pn.pane.HTML('<p class="sers-muted-note">관측 FWHM(cm⁻¹), 전축 면적(counts·cm⁻¹), '
                         '중심 이동(cm⁻¹/V)은 모두 모형 조건부 관측량입니다. 보정되지 않은 '
                         'observed profile이므로 기기 응답·절대 농도·메커니즘 정체성을 뜻하지 '
                         '않습니다.</p>', stylesheets=css),

            pn.pane.HTML('<h3 class="sers-heading">Optional validation (no automatic '
                         'bootstrap)</h3>', stylesheets=css),
            pn.Row(self.replicates, self.block_size, self.seed, stylesheets=css),
            pn.Row(self.model, self.shared, stylesheets=css),
            self.model_hint,
            self.validate_button,
            pn.pane.HTML('<p class="sers-muted-note">Bootstrap output is conditional '
                         'observed-profile uncertainty only; it does not certify '
                         'calibration, reference covariance, or mechanism identity.</p>',
                         stylesheets=css),
            self.export_path,
            self.export_button,
            self.export_paths,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
