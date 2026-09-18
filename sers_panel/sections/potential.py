"""Optional path: observed potential response (CC / CN / 2176).

Separate from the staged NIR analysis and run on raw native counts. The
observed profile is not calibrated and the 2176 identity is not settled by
candidate review, so nothing here may be presented as a calibrated conclusion.

Two gates carry real scientific weight and are ported literally.

Submitting the form is the explicit configuration boundary. Submitting it
*while a worker runs* does not reconfigure anything: it retires that
generation and clears its evidence, because the settings the running fit was
launched with no longer match what the analyst is looking at.

The run is refused until the analyst explicitly approves the current source,
candidate review and roles. The approval travels in the submitted snapshot,
never from the live checkbox, so approval cannot be implied by a box that
happens to be ticked after the review it referred to was replaced.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import panel as pn

from .. import theme
from ..state import SessionState, SubmitForm

BOOTSTRAP_MODELS = {
    "Choose a fitted model": None,
    "R": "R", "S": "S", "RS": "RS", "R_W": "R_W", "RS_W": "RS_W", "E3": "E3",
}


def default_source() -> str:
    project = Path(__file__).resolve().parents[2]
    return os.environ.get("SERS_DATA_ROOT", str(project / "Data"))


def default_export_dir() -> str:
    project = Path(__file__).resolve().parents[2]
    return str(project / "output" / "potential-response")


def _maybe_json(text: str) -> Any:
    value = (text or "").strip() or None
    if value is not None and value.lstrip().startswith(("{", "[")):
        return json.loads(value)
    return value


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


class PotentialResponseSection:
    """Form, review, explicit-confirm run, optional bootstrap, and export."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.form = SubmitForm(
            {
                "source": pn.widgets.TextInput(
                    label="Potential-response ASC 파일 또는 폴더",
                    value=default_source(), sizing_mode="stretch_width",
                    stylesheets=css),
                "window_low": pn.widgets.FloatInput(
                    label="관측 창 시작 (cm⁻¹)", value=1700.0, stylesheets=css),
                "window_high": pn.widgets.FloatInput(
                    label="관측 창 끝 (cm⁻¹)", value=2400.0, stylesheets=css),
                "settings": pn.widgets.TextInput(
                    label="명시적 역할·모델 설정 JSON (선택; 실행 시 필요)",
                    value="", sizing_mode="stretch_width", stylesheets=css),
                "metadata": pn.widgets.TextInput(
                    label="획득 메타데이터 override JSON (선택)", value="",
                    sizing_mode="stretch_width", stylesheets=css),
                "confirm": pn.widgets.Checkbox(
                    label="현재 source/candidate review와 역할 확인을 명시적으로 승인",
                    value=False, stylesheets=css),
            },
            submit_label="Potential-response 설정 적용",
            on_submit=self._on_form_submitted,
            stylesheets=css,
        )
        self.form.subscribe(self.render)

        self.review_button = pn.widgets.Button(
            label="Potential-response source 검토 / 후보 탐색",
            disabled=True, stylesheets=css,
            description="설정을 적용한 뒤 source가 있어야 활성화됩니다.")
        self.review_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.review_potential_response,
            "Potential-response source/candidate review"))

        self.review_evidence = pn.pane.HTML(sizing_mode="stretch_width",
                                            stylesheets=css)
        self.review_table = pn.widgets.Tabulator(
            pd.DataFrame(columns=["candidate_id", "center_cm⁻¹", "width_cm⁻¹",
                                  "support", "flags"]),
            hidden_columns=["candidate_id"], show_index=False, page_size=12,
            disabled=True, sizing_mode="stretch_width", stylesheets=css)

        self.run_button = pn.widgets.Button(
            label="Potential-response run (explicit confirmed bands)",
            color="success", disabled=True, stylesheets=css,
            description="검토와 설정이 준비되고 승인 체크박스를 제출해야 합니다.")
        self.run_button.on_click(self._on_run)

        self.result_summary = pn.pane.HTML(sizing_mode="stretch_width",
                                           stylesheets=css)
        self.result_figures = pn.pane.HTML(sizing_mode="stretch_width",
                                           stylesheets=css)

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
        self.export_paths = pn.pane.HTML(sizing_mode="stretch_width",
                                         stylesheets=css)

        self.state.subscribe(self.render)
        self.render()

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
            workflow.configure_potential_response(
                values["source"],
                settings=_maybe_json(values["settings"]),
                metadata_overrides=_maybe_json(values["metadata"]),
                window_cm1=(values["window_low"], values["window_high"]),
            )

        self.state.execute(apply_form, "Potential-response settings applied",
                           background=False)

    # -- actions -------------------------------------------------------

    def _confirmed(self) -> bool:
        values = self.form.value
        return bool(values and values.get("confirm"))

    def _on_run(self, _event: Any) -> None:
        if not self._confirmed():
            self.state.notice = (
                "현재 potential-response source/candidate review와 역할을 먼저 승인하세요."
            )
            self.state.refresh(force=True)
            return
        self.state.execute(self.state.workflow.run_potential_response,
                           "Potential-response observed-profile fitting")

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

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        workflow = self.state.workflow
        values = self.form.value

        self.review_button.disabled = (
            workflow.busy or workflow.potential_form_blocked
            or values is None or not workflow.potential_source
        )
        self.run_button.disabled = (
            workflow.busy or workflow.potential_form_blocked
            or workflow.potential_review is None
            or workflow.potential_settings is None
            or not self._confirmed()
        )
        self._render_review()
        self._render_result()
        self._sync_validation()

        destination = str(self.export_path.value or "").strip()
        self.export_button.disabled = (
            workflow.busy or workflow.potential_form_blocked
            or workflow.potential_result is None or not destination
        )
        self.export_paths.object = (
            f'<p class="sers-evidence">{workflow.potential_last_export}</p>'
            if workflow.potential_last_export else ""
        )

    def _render_review(self) -> None:
        workflow = self.state.workflow
        review = workflow.potential_review
        candidate_set = review.get("candidate_set", {}) if isinstance(review, dict) else {}
        candidates = candidate_set.get("candidates", ()) if isinstance(candidate_set, dict) else ()
        rows = [
            {
                "candidate_id": candidate.get("candidate_id"),
                "center_cm⁻¹": candidate.get("center_cm1"),
                "width_cm⁻¹": candidate.get("width_cm1"),
                "support": candidate.get("support_record_count"),
                "flags": ", ".join(candidate.get("flags", ())),
            }
            for candidate in candidates if isinstance(candidate, dict)
        ]
        self.review_table.value = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["candidate_id", "center_cm⁻¹", "width_cm⁻¹", "support", "flags"])

        source_rows = (
            review.get("source_review", {}).get("records", ())
            if isinstance(review, dict) else ()
        )
        evidence = [
            {
                "record_id": row.get("record_id"),
                "calibration_status": row.get("metadata_evidence", {}).get(
                    "calibration_status", "unavailable"),
                "conflicts": row.get("metadata_evidence", {}).get(
                    "conflicts", "unavailable"),
                "unverified": row.get("metadata_evidence", {}).get(
                    "unverified", "unavailable"),
            }
            for row in source_rows if isinstance(row, dict)
        ]
        evidence_text = (
            json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)
            if evidence else "metadata evidence unavailable"
        )
        digest = (
            f"input_sha256: {review.get('input_sha256')}"
            if review else "후보 review가 아직 없습니다."
        )
        warnings = "\n".join(workflow.potential_warnings)
        self.review_evidence.object = (
            '<p class="sers-muted-note"><b>Source status:</b> '
            "observed_profile_uncalibrated · 역할(CN/CC/2176)은 설정 JSON의 "
            "<code>bands</code>에서 <code>candidate_id</code>, "
            "<code>bounds_cm1</code>, <code>confirmed_by</code>를 직접 "
            "확인하세요.</p>"
            f'<p class="sers-evidence">{digest}</p>'
            "<details><summary>획득 메타데이터·conflict·unverified evidence</summary>"
            f'<pre class="sers-evidence">{evidence_text}</pre></details>'
            + (
                "<details><summary>Potential-response review warnings</summary>"
                f'<pre class="sers-evidence">{warnings}</pre></details>'
                if warnings else ""
            )
        )

    def _render_result(self) -> None:
        workflow = self.state.workflow
        result = workflow.potential_result
        if result is None:
            self.result_summary.object = (
                '<p class="sers-muted-note">Potential-response run 후 '
                'diagnostics와 결과 figure가 표시됩니다.</p>'
            )
            self.result_figures.object = ""
            return

        payload = result.to_payload()
        validation = payload.get("validation", {})
        config = validation.get("configuration", {}) if isinstance(validation, dict) else {}
        summary = {
            "status": payload.get("status"),
            "calibration_status": "observed_profile_uncalibrated",
            "input_sha256": payload.get("provenance", {}).get("input_sha256"),
            "settings_sha256": payload.get("settings_sha256"),
            "groups": len(payload.get("groups", ())),
            "validation_status": (
                validation.get("status", "not_requested")
                if isinstance(validation, dict) else "unavailable"
            ),
            "bootstrap_replicates": (
                config.get("n_replicates", 0) if isinstance(config, dict) else 0
            ),
        }
        self.result_summary.object = (
            f'<pre class="sers-evidence">'
            f"{json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False)}"
            "</pre>"
        )

        if workflow.busy:
            self.result_figures.object = (
                '<p class="sers-muted-note">계산 중에는 결과 그림을 잠시 쉽니다.</p>'
            )
            return
        from sers_core.potential_response_reporting import (
            build_potential_response_figures,
        )
        from sers_core.plotting import MATPLOTLIB_LOCK

        parts = []
        with MATPLOTLIB_LOCK:
            for name, figure in build_potential_response_figures(payload).items():
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
                figure.clear()
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                parts.append(
                    f'<p class="sers-muted-note"><b>{name}</b></p>'
                    f'<img src="data:image/png;base64,{encoded}" alt="{name}" '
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

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                '<h2 class="sers-heading">Optional · observed potential '
                'response (CC/CN/2176)</h2>'
                '<p class="sers-muted-note">이 경로는 기존 staged NIR 분석과 '
                '분리되어 원 native counts를 사용합니다. 관측 profile은 '
                '보정되지 않으며 2176 정체성은 후보 확인으로 확정되지 '
                '않습니다.</p>', stylesheets=css),
            *self.form.widgets.values(),
            self.form.submit_button,
            self.review_button,
            pn.pane.HTML(
                '<p class="sers-muted-note">실행 전 이 버튼을 눌러 raw-source '
                'hash와 후보 표를 만드세요. 자동 fitting은 하지 않습니다.</p>',
                stylesheets=css),
            pn.pane.HTML('<h3 class="sers-heading">Potential-response candidate '
                         'review</h3>', stylesheets=css),
            self.review_evidence,
            self.review_table,
            self.run_button,
            pn.pane.HTML(
                '<p class="sers-muted-note">실행 결과는 조건부 observed '
                'profile이며 calibration/metal identity를 자동으로 부여하지 '
                '않습니다.</p>', stylesheets=css),
            self.result_summary,
            self.result_figures,
            pn.pane.HTML('<h3 class="sers-heading">Optional validation (no '
                         'automatic bootstrap)</h3>', stylesheets=css),
            pn.Row(self.replicates, self.block_size, self.seed, stylesheets=css),
            pn.Row(self.model, self.shared, stylesheets=css),
            self.model_hint,
            self.validate_button,
            pn.pane.HTML(
                '<p class="sers-muted-note">Bootstrap output is conditional '
                'observed-profile uncertainty only; it does not certify '
                'calibration, reference covariance, or mechanism identity.</p>',
                stylesheets=css),
            self.export_path,
            self.export_button,
            self.export_paths,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
