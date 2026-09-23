"""Potential summary from confirmed A fits, with an optional reviewed C joint fit.

The optional C engine runs on the same admitted raw native counts. Its observed
profile is uncalibrated; neither A model families nor chemistry assign C roles.

The order is the researcher's: source and window first, raw records loaded
and one experiment chosen explicitly, then the raw review (hash and
candidates, no fitting), then roles and settings applied against that review,
then explicit approval of the current source/review/settings, and only then
the run. The input gates carry real scientific weight and are ported literally.

Submitting the source form is the explicit configuration boundary. Submitting
it *while a worker runs* does not reconfigure anything: it retires that
generation and clears its evidence, because the settings the running fit was
launched with no longer match what the analyst is looking at.

Roles reach the core only through the lossless form adapter, and the core's
``BandRole``/``PotentialResponseSettings`` loaders stay the sole validators.
Nothing here duplicates a numerical rule or borrows a neighbouring candidate.

The input approval lives in the workflow, bound to the current review and
settings.
Changing a relevant input clears it; an identical re-apply does not. The run
is refused until that approval holds.

After an approved result is published, result/evidence references and their
review receipt are a separate explicit Stage 2 acknowledgement. Preparing that
snapshot never refits; the workflow remains the authority for currentness.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict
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
from sers_core.potential_response_reporting import (
    PotentialFigureSelection,
    PotentialFigureSpec,
)
from sers_core.publication_export import FixedPageSpec

from .. import theme
from ..state import SessionState, SubmitForm
from ..widgets import AccessibleCheckbox

BOOTSTRAP_MODELS = {
    "Choose a fitted model": None,
    "R": "R", "S": "S", "RS": "RS", "R_W": "R_W", "RS_W": "RS_W", "E3": "E3",
}
CANDIDATE_COLUMNS = ["candidate_id", "center_cm1", "width_cm1", "bounds",
                     "support", "total", "flags"]
SOURCE_COLUMNS = ["record", "voltage", "calibration", "conflicts", "unverified",
                  "raw_file_sha256"]
MODEL_COLUMNS = ["group_id", "model_id", "status", "fit_records",
                 "covariance_available", "flags", "wrss", "penalty", "objective",
                 "logdet", "neg2_log_likelihood", "aicc", "bic", "n_points",
                 "n_parameters", "information_criterion_scope", "record_ids",
                 "declared_window_cm1", "profile_id", "background",
                 "background_method",
                 "noise_model", "noise_rho", "noise_sigma", "noise_status",
                 "noise_converged", "declared_noise_max_iterations",
                 "optimizer_status", "optimizer_converged",
                 "optimizer_starts_requested",
                 "optimizer_starts_evaluated", "optimizer_final_noise_starts",
                 "optimizer_continuations", "optimizer_total_nfev",
                 "declared_max_nfev"]
FIGURE_ORDER = (
    "native_fit_residual", "voltage_trajectories", "envelope_shift",
    "area_widths", "component_slopes", "counterfactual_shapley",
    "injection_recovery",
)
PREPARABLE_FIGURES = {
    "native_fit_residual": "Native fit residual",
    "counterfactual_shapley": "Counterfactual Shapley",
    "area_widths": "선택 성분의 면적·폭",
    "voltage_trajectories": "저장된 중심 궤적·registration",
    "component_metrics": "전위별 위치·높이·면적·FWHM",
}
FIGURE_TYPE_PLACEHOLDER = "선택 · 그림 종류"
FIGURE_GROUP_PLACEHOLDER = "선택 · group ID"
FIGURE_MODEL_PLACEHOLDER = "선택 · model ID"
FIGURE_RECORD_PLACEHOLDER = "선택 · record ID"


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


def _potential_figure_payload(result: Any) -> Mapping[str, Any] | None:
    """Return the published result payload without projecting or sorting it."""
    if result is None:
        return None
    to_payload = getattr(result, "to_payload", None)
    if not callable(to_payload):
        return None
    payload = to_payload()
    return payload if isinstance(payload, Mapping) else None


def _figure_groups(payload: Mapping[str, Any] | None) -> tuple[Mapping[str, Any], ...]:
    """Keep the producer's group order for explicit figure scope controls."""
    if payload is None:
        return ()
    groups = payload.get("groups")
    if not isinstance(groups, (list, tuple)):
        return ()
    return tuple(group for group in groups if isinstance(group, Mapping))


def _figure_group_options(
    payload: Mapping[str, Any] | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {FIGURE_GROUP_PLACEHOLDER: None}
    for index, group in enumerate(_figure_groups(payload), start=1):
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            continue
        label = f"{index} · {group_id}"
        while label in options:
            label += " · duplicate"
        options[label] = group_id
    return options


def _figure_model_options(
    payload: Mapping[str, Any] | None,
    group_id: str | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {FIGURE_MODEL_PLACEHOLDER: None}
    if not group_id:
        return options
    groups = [
        group for group in _figure_groups(payload)
        if group.get("group_id") == group_id
    ]
    if len(groups) != 1:
        return options
    models = groups[0].get("models")
    if not isinstance(models, Mapping):
        return options
    for index, (model_key, model) in enumerate(models.items(), start=1):
        model_id = model_key
        if isinstance(model, Mapping) and isinstance(model.get("model_id"), str):
            model_id = model.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        label = f"{index} · {model_id}"
        while label in options:
            label += " · duplicate"
        options[label] = model_id
    return options


def _figure_record_options(
    payload: Mapping[str, Any] | None,
    group_id: str | None,
    model_id: str | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {FIGURE_RECORD_PLACEHOLDER: None}
    if not group_id or not model_id:
        return options
    groups = [
        group for group in _figure_groups(payload)
        if group.get("group_id") == group_id
    ]
    if len(groups) != 1:
        return options
    models = groups[0].get("models")
    if not isinstance(models, Mapping):
        return options
    model = models.get(model_id)
    if not isinstance(model, Mapping):
        return options
    records = model.get("records")
    if not isinstance(records, (list, tuple)):
        return options
    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            continue
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            continue
        voltage = record.get("voltage")
        voltage_text = ""
        if isinstance(voltage, (int, float)) and not isinstance(voltage, bool):
            if math.isfinite(float(voltage)):
                voltage_text = f" · {float(voltage):g} V"
        # The ordinal and record ID both remain visible.  Voltage is context,
        # never the identity, so equal voltages cannot collapse into one row.
        label = f"{index} · {record_id}{voltage_text}"
        while label in options:
            label += " · duplicate"
        options[label] = record_id
    return options


def _json_bytes(payload: Any) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload, ensure_ascii=False, indent=2,
                                 allow_nan=False).encode("utf-8"))


def _audit_text(value: Any, *, missing: str = "unavailable") -> str:
    """Render stored evidence without changing or deriving its value."""
    if value is None:
        return missing
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=False, allow_nan=False, default=str,
        )
    return str(value)


def _audit_entry_fields(entry: Any, *, final_solution: bool = False) -> dict[str, Any]:
    """Select producer fields for a compact, ordered attempt table."""
    raw = entry if isinstance(entry, dict) else {}
    if final_solution:
        evidence = raw.get("evidence")
        evidence = evidence if isinstance(evidence, dict) else {}
        source = {**raw, **evidence}
    else:
        source = raw
    return {
        "label": source.get("start", "not recorded"),
        "noise_iteration": source.get("noise_iteration", "not recorded"),
        "noise_rho": source.get("noise_rho", "not recorded"),
        "noise_sigma": source.get("noise_sigma", "not recorded"),
        "final_noise_pass": source.get("final_noise_pass", "not recorded"),
        "success": source.get("success", "not recorded"),
        "message": source.get("optimizer_message", "not recorded"),
        "nfev": source.get("nfev", "not recorded"),
        "objective": raw.get("objective", "not recorded"),
    }


def _audit_sequence_html(
    title: str,
    values: Any,
    *,
    final_solution: bool = False,
) -> str:
    """Render one producer sequence, preserving its stored order."""
    if values == "not recorded":
        return f"<p><b>{escape(title)}</b>: not recorded</p>"
    if not isinstance(values, (list, tuple)):
        return (
            f"<p><b>{escape(title)}</b>: "
            f"{escape(_audit_text(values))}</p>"
        )
    if not values:
        return f"<p><b>{escape(title)}</b>: recorded empty</p>"
    rows: list[str] = []
    for entry in values:
        fields = _audit_entry_fields(entry, final_solution=final_solution)
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(fields[key], missing='not recorded'))}</td>"
                for key in (
                    "label", "noise_iteration", "noise_rho", "noise_sigma",
                    "final_noise_pass", "success",
                    "message", "nfev", "objective",
                )
            )
            + "</tr>"
        )
    headings = (
        "label/start", "noise_iteration", "noise_rho", "noise_sigma",
        "final_noise_pass", "success",
        "message", "nfev", "stored objective",
    )
    header = "".join(f"<th>{escape(item)}</th>" for item in headings)
    raw = "".join(
        f"<details><summary>producer record {index + 1}</summary>"
        f"<pre>{escape(_audit_text(entry, missing='not recorded'))}</pre></details>"
        for index, entry in enumerate(values)
    )
    return (
        f"<p><b>{escape(title)}</b> · producer order; no ranking or counts inferred</p>"
        '<table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        f"{raw}"
    )


def _noise_history_html(values: Any) -> str:
    """Render noise updates and consistency checks, never as solve counts."""
    if values == "not recorded":
        return "<p><b>noise.history</b>: not recorded</p>"
    if not isinstance(values, (list, tuple)):
        return f"<p><b>noise.history</b>: {escape(_audit_text(values))}</p>"
    if not values:
        return "<p><b>noise.history</b>: recorded empty</p>"
    rows: list[str] = []
    raw: list[str] = []
    for entry in values:
        item = entry if isinstance(entry, dict) else {}
        iteration = item.get("iteration", "not recorded")
        kind = (
            "consistency check · not an independent start"
            if str(iteration).startswith("final_consistency_check_")
            else "noise update · not a solve count"
        )
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(item.get(key), missing='not recorded'))}</td>"
                for key in (
                    "iteration", "rho", "sigma", "updated_rho",
                    "updated_sigma", "delta",
                )
            )
            + f"<td>{escape(kind)}</td></tr>"
        )
        raw.append(
            f"<details><summary>producer noise record {len(raw) + 1}</summary>"
            f"<pre>{escape(_audit_text(entry, missing='not recorded'))}</pre></details>"
        )
    header = "".join(
        f"<th>{escape(item)}</th>"
        for item in (
            "iteration", "rho", "sigma", "updated_rho", "updated_sigma",
            "delta", "classification",
        )
    )
    return (
        "<p><b>noise.history</b> · producer order; a noise iteration is not a "
        "solve count</p>"
        '<table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        + "".join(raw)
    )


def _record_context_html(row: dict[str, Any]) -> str:
    context = row.get("record_context")
    if context == "not recorded":
        return "<p><b>residual/native context</b>: not recorded</p>"
    if not isinstance(context, (list, tuple)) or not context:
        return (
            "<p><b>residual/native context</b>: "
            f"{escape(_audit_text(context))}</p>"
        )
    rows = []
    for item in context:
        item = item if isinstance(item, dict) else {}
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(item.get(key), missing='not recorded'))}</td>"
                for key in (
                    "record_id", "native_indices", "raw_residual",
                    "whitened_residual", "lag_pairs", "pair_diagnostics",
                )
            )
            + "</tr>"
        )
    header = "".join(
        f"<th>{escape(item)}</th>"
        for item in (
            "native record_id", "native_indices", "raw residual",
            "whitened residual", "lag pairs", "pair diagnostics",
        )
    )
    return (
        "<p><b>residual/native context</b> · raw and whitened values are "
        "separate stored fields; no lag/pair diagnostics are computed</p>"
        '<table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _model_audit_html(rows: Any) -> str:
    """Build collapsed retained-evidence details for each model row."""
    if not rows:
        return (
            '<p class="sers-muted-note">retained model audit: unavailable</p>'
        )
    parts: list[str] = [
        "<p><b>Stored comparison formulas</b>: "
        "objective = WRSS + penalty; "
        "neg2_log_likelihood = objective - penalty + logdet + n * log(2*pi). "
        "Stored producer numbers are authoritative; this pane does not "
        "recompute scores or rank noise contexts.</p>",
        '<p class="sers-muted-note">A noise iteration is not a solve count. '
        "final_consistency_check_* history entries are checks, not independent "
        "starts. Missing evidence is shown as unavailable or not recorded.</p>",
    ]
    for row in rows:
        group_id = _audit_text(row.get("group_id"), missing="unavailable")
        model_id = _audit_text(row.get("model_id"), missing="unavailable")
        score_fields = (
            "wrss", "penalty", "objective", "logdet", "neg2_log_likelihood",
            "aicc", "bic", "n_points", "n_parameters",
            "information_criterion_scope",
        )
        score_rows = "".join(
            "<tr>"
            f"<td>{escape(field)}</td>"
            f"<td>{escape(_audit_text(row.get(field), missing='unavailable'))}</td>"
            "</tr>"
            for field in score_fields
        )
        context_rows = "".join(
            "<tr>"
            f"<td>{escape(field)}</td>"
            f"<td>{escape(_audit_text(row.get(field), missing='unavailable'))}</td>"
            "</tr>"
            for field in (
                "record_ids", "declared_window_cm1", "profile_id",
                "background", "background_method", "noise_model", "noise_rho",
                "noise_sigma", "noise_status", "noise_converged",
                "declared_noise_max_iterations", "optimizer_status", "optimizer_converged",
                "optimizer_starts_requested", "optimizer_starts_evaluated",
                "optimizer_final_noise_starts", "optimizer_continuations",
                "optimizer_total_nfev", "declared_max_nfev",
            )
        )
        parts.append(
            f"<details><summary>{escape(group_id)} / {escape(model_id)} · "
            "stored model/noise/optimizer audit</summary>"
            '<p class="sers-muted-note">Values below are read from this one '
            "group/model record; unrelated noise contexts are not mixed.</p>"
            '<table class="sers-evidence"><caption>stored scores and counts'
            "</caption><tbody>" + score_rows + "</tbody></table>"
            '<table class="sers-evidence"><caption>native/window/model/noise/'
            "optimizer context</caption><tbody>" + context_rows + "</tbody></table>"
            + _record_context_html(row)
            + _audit_sequence_html("starts", row.get("starts"))
            + _audit_sequence_html("continuations", row.get("continuations"))
            + _audit_sequence_html(
                "final_start_solutions", row.get("final_start_solutions"),
                final_solution=True,
            )
            + _noise_history_html(row.get("noise_history"))
            + "</details>"
        )
    return "".join(parts)


class RoleRow:
    """The guided controls for one catalogue role.

    Manual identity lives here, not behind JSON: a band the candidate engine
    did not discover is named with origin=manual, its own candidate_id, its
    own bounds and a rationale. Nothing is borrowed from a nearby candidate.
    """

    def __init__(self, role: str, meaning: str, css: list[str]) -> None:
        self.role = role
        self.meaning = meaning
        self.use = AccessibleCheckbox(label=f"{role} 사용", value=False, stylesheets=css)
        # Wide enough to read "peak-<hash> · 1949.96 cm⁻¹": the reviewed
        # identity is the evidence the analyst confirms.
        self.candidate = pn.widgets.Select(
            label="후보 (ID · 중심 cm⁻¹)", options={"선택 안 함": None}, value=None,
            width=420, stylesheets=css)
        self.use_candidate_bounds = AccessibleCheckbox(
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
            pn.Row(
                self.use, self.candidate, self.use_candidate_bounds,
                sizing_mode="stretch_width", stylesheets=css,
            ),
            pn.Row(
                self.low, self.high, self.confirmed_by,
                sizing_mode="stretch_width", stylesheets=css,
            ),
            pn.Row(
                self.origin, self.manual_candidate, self.rationale,
                sizing_mode="stretch_width", stylesheets=css,
            ),
            sizing_mode="stretch_width", stylesheets=css,
        )

    def advanced_layout(self, css: list[str]) -> pn.Row:
        return pn.Row(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b></p>',
                         stylesheets=css),
            self.center_mode, self.width_mode, stylesheets=css,
        )


class PotentialResponseSection:
    """Intake, review, roles, approvals, run, validation, and export."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        self._candidate_rows: tuple[dict[str, Any], ...] = ()
        self._candidate_bounds: dict[str, Any] = {}
        self._source_rows: tuple[dict[str, Any], ...] = ()
        self._experiment_options: dict[str, str] = {}
        self._result_key: Any = None
        self._result_figures_key: Any = None
        self._result_figures_html: str | None = None
        self._figure_scope_render_key: tuple[Any, ...] | None = None
        self._figure_payload_cache_key: int | None = None
        self._figure_payload_cache: Mapping[str, Any] | None = None
        self._joint_proposals_key: Any = None
        self.joint_roles: dict[str, RoleRow] = {}
        self._save_lane: pn.Column | None = None
        self._joint_lane: pn.Column | None = None
        self.summary_table = pn.widgets.Tabulator(
            _frame((), ["region_id", "component_id", "filepath", "spot", "potential_v",
                        "center_cm1", "height", "area", "fwhm_cm1", "reduced_chi2",
                        "warnings", "standard_errors"]),
            show_index=False, page_size=12, disabled=True,
            sizing_mode="stretch_width", stylesheets=css)
        self.summary_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.summary_region = pn.widgets.Select(
            label="A 영역", options={"선택 · 영역": None}, value=None, stylesheets=css)
        self.summary_family = pn.widgets.Select(
            label="A 전위별 그림", options={
                "중심·높이": "potential_position_intensity",
                "면적·FWHM": "area_fwhm",
            }, value="potential_position_intensity", stylesheets=css)
        self.summary_plot = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._summary_plot_key: tuple[Any, ...] | None = None
        for widget in (self.summary_region, self.summary_family):
            widget.param.watch(lambda _event: self.render_summary_plot(), "value")
        self.joint_button = pn.widgets.Button(
            label="선택 · 확인된 A 영역으로 joint 피팅 시작", color="primary",
            disabled=True, stylesheets=css)
        self.joint_button.on_click(self._on_joint)
        self.joint_groups = pn.Column(sizing_mode="stretch_width", stylesheets=css)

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
            sizing_mode="stretch_width", stylesheets=css, visible=False,
            configuration={"columnDefaults": {"headerSort": False}})
        self.result_warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.result_figures = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.result_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.prepare_result_review_button = pn.widgets.Button(
            label="결과 검토 reference 준비 (no refit)", color="primary",
            disabled=True, stylesheets=css,
            description="현재 승인된 결과가 있어야 reference를 준비할 수 있습니다.")
        self.prepare_result_review_button.on_click(self._on_prepare_result_review)
        self.approve_result_review_button = pn.widgets.Button(
            label="현재 결과·근거 검토 승인", color="success", disabled=True,
            stylesheets=css,
            description="먼저 현재 결과와 근거 reference를 준비하세요.")
        self.approve_result_review_button.on_click(self._on_approve_result_review)
        self.result_review_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        self.result_review_evidence = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)

        # -- reviewed figure preparation -------------------------------
        # These controls are deliberately separate from the ordinary report
        # figures above.  Values are captured by _on_prepare_figure before
        # SessionWorkflow.start() creates its private worker snapshot.
        self._figure_scope_syncing = False
        self.figure_type_select = pn.widgets.Select(
            label="준비할 그림 종류 (명시적 선택)",
            options={
                FIGURE_TYPE_PLACEHOLDER: None,
                **{label: figure_id for figure_id, label in PREPARABLE_FIGURES.items()},
            },
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_group_select = pn.widgets.Select(
            label="그룹 ID (published result에서 선택)",
            options={FIGURE_GROUP_PLACEHOLDER: None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_model_select = pn.widgets.Select(
            label="모형 ID (published result에서 선택)",
            options={FIGURE_MODEL_PLACEHOLDER: None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_record_select = pn.widgets.Select(
            label="record ID (published result에서 선택)",
            options={FIGURE_RECORD_PLACEHOLDER: None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_records_select = pn.widgets.MultiChoice(
            label="전위별 records (개별 ID · 선택 순서 유지)", options={}, value=[],
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_component_select = pn.widgets.Select(
            label="성분 role · candidate ID", options={"선택 · 성분": None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_type_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_group_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_model_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_record_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_records_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_component_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_width_preset = pn.widgets.Select(
            label="그림 폭 preset (mm, 선택 사항)",
            options={"Custom": None, "85 mm": 85.0, "180 mm": 180.0},
            value=None, stylesheets=css)
        self.figure_width_preset.param.watch(self._on_figure_width_preset, "value")
        self.figure_width_input = pn.widgets.FloatInput(
            label="그림 폭 (mm, 필수)", value=None, start=0.0,
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_height_input = pn.widgets.FloatInput(
            label="그림 높이 (mm, 필수)", value=None, start=0.0,
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_dpi_input = pn.widgets.IntInput(
            label="DPI (고정)", value=600, disabled=True, start=600, end=600,
            stylesheets=css)
        self.figure_svg_checkbox = AccessibleCheckbox(
            label="SVG companion 추가 (PDF·PNG는 항상 필수)", value=False,
            stylesheets=css)
        for widget in (
            self.figure_width_input, self.figure_height_input, self.figure_svg_checkbox,
        ):
            widget.param.watch(self._on_figure_draft_changed, "value")
        self.figure_form = SubmitForm(
            {
                "family": self.figure_type_select, "group": self.figure_group_select,
                "model": self.figure_model_select, "record": self.figure_record_select,
                "records": self.figure_records_select, "component": self.figure_component_select,
                "width": self.figure_width_input, "height": self.figure_height_input,
                "svg": self.figure_svg_checkbox,
            },
            submit_label="선택 snapshot 그림 준비 (no refit)",
            on_submit=self._on_figure_submitted, stylesheets=css)
        self.prepare_figure_button = self.figure_form.submit_button
        self.figure_prepare_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        self._prepared_figure_key: str | None = None
        self.prepared_figure_pane = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)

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
        self.shared = AccessibleCheckbox(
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
            label="새 C 검토 패키지 폴더", value=default_export_dir(),
            sizing_mode="stretch_width", stylesheets=css)
        self._ordinary_export_form = SubmitForm(
            {"destination": self.export_path},
            submit_label="Potential-response report 저장 (no refit)",
            on_submit=lambda values: self.state.execute(
                lambda destination=str(values["destination"]).strip():
                    self.state.workflow.export_potential_response(destination),
                "별도 Potential-response report export"),
            stylesheets=css)
        self.export_button = self._ordinary_export_form.submit_button
        self.figure_approval_form = SubmitForm(
            {"destination": self.export_path},
            submit_label="C 그림·CSV·새 폴더 최종 승인",
            on_submit=self._on_approve_figure, stylesheets=css)
        self.approve_figure_button = self.figure_approval_form.submit_button
        self.reviewed_export_button = pn.widgets.Button(
            label="승인한 C PDF·PNG·CSV 패키지 저장", color="success",
            disabled=True, stylesheets=css)
        self.reviewed_export_button.on_click(self._on_reviewed_export)
        self.reviewed_export_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        self.data_download = pn.widgets.FileDownload(
            label="C 그림의 정확한 CSV 확인", filename="plotted-data.csv",
            callback=self._prepared_data_bytes, disabled=True, stylesheets=css)
        self.export_path.param.watch(self._on_reviewed_destination_changed, "value")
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
            "fit_eta": AccessibleCheckbox(label="fit_eta", value=bool(values["fit_eta"]),
                                           stylesheets=css),
            "asymmetry": number("asymmetry", "asymmetry"),
            "fit_asymmetry": AccessibleCheckbox(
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
        if self.state.workflow.joint_role_proposals:
            by_role = {band.role: band for band in settings.bands}
            for role, row in self.joint_roles.items():
                band = by_role.get(role)
                if band is None:
                    row.use.value = False
                    continue
                row.hydrate({
                    "use": True,
                    "candidate": band.candidate_id if band.origin == "automatic" else None,
                    "use_candidate_bounds": False,
                    "low": band.bounds_cm1[0], "high": band.bounds_cm1[1],
                    "confirmed_by": band.confirmed_by,
                    "origin": band.origin,
                    "manual_candidate": band.candidate_id if band.origin == "manual" else "",
                    "rationale": band.rationale,
                    "center_mode": band.center_mode, "width_mode": band.width_mode,
                })
        else:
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
        if self.state.workflow.joint_role_proposals:
            return tuple(row.payload(self._candidate_bounds)
                         for row in self.joint_roles.values() if row.use.value)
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

    def _on_joint(self, _event: Any) -> None:
        workflow = self.state.workflow
        if workflow.busy or not self._resolved_a():
            self.state.notice = "먼저 A 모델을 확정하고 최종 결과를 실행하세요."
            self.state.refresh(force=True)
            return
        self.state.execute(workflow.initialize_joint_from_confirmed_a,
                           "A 확정 영역으로 C 원자료 검토")

    def _on_run(self, _event: Any) -> None:
        reason = self.run_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(self.state.workflow.run_approved_potential_response,
                           "Potential-response 관측 profile 피팅")

    def _on_prepare_result_review(self, _event: Any) -> None:
        reason = self.prepare_result_review_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(
            self.state.workflow.prepare_potential_result_review,
            "Potential-response 결과 검토 reference 준비",
        )

    def _on_approve_result_review(self, _event: Any) -> None:
        reason = self.approve_result_review_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(
            self.state.workflow.approve_potential_result_review,
            "Potential-response 결과 검토 승인",
            background=False,
        )

    def _on_figure_width_preset(self, event: Any) -> None:
        value = getattr(event, "new", None)
        if value in (85.0, 180.0):
            self.figure_width_input.value = value
        self._sync_figure_button()

    def _on_figure_scope_changed(self, _event: Any) -> None:
        if self._figure_scope_syncing:
            return
        self._sync_figure_scope()
        workflow = self.state.workflow
        self._figure_scope_render_key = (
            id(workflow.potential_result),
            self.figure_type_select.value,
            self.figure_group_select.value,
            self.figure_model_select.value,
        )
        self._on_figure_draft_changed(_event)

    def _on_figure_draft_changed(self, _event: Any) -> None:
        if self._figure_scope_syncing:
            return
        self.figure_form.invalidate()
        self.figure_approval_form.invalidate()
        workflow = self.state.workflow
        if not workflow.busy and workflow.potential_figure_review is not None:
            workflow.clear_potential_figure_review()
        self._sync_figure_button()
        self._sync_reviewed_save()

    def _on_reviewed_destination_changed(self, _event: Any) -> None:
        self.figure_approval_form.invalidate()
        workflow = self.state.workflow
        if not workflow.busy and workflow.potential_figure_review is not None:
            workflow.clear_potential_figure_review()
        self.render()

    def _figure_payload(self) -> Mapping[str, Any] | None:
        result = self.state.workflow.potential_result
        key = id(result)
        if key != self._figure_payload_cache_key:
            self._figure_payload_cache_key = key
            self._figure_payload_cache = _potential_figure_payload(result)
        return self._figure_payload_cache

    def _sync_figure_scope(self) -> None:
        """Refresh dependent IDs without ever selecting a first item."""
        self._figure_scope_syncing = True
        try:
            self._set_figure_scope_options()
        finally:
            self._figure_scope_syncing = False

    def _set_figure_scope_options(self) -> None:
        payload = self._figure_payload()
        if self.figure_type_select.value not in PREPARABLE_FIGURES:
            group_options: dict[str, str | None] = {FIGURE_GROUP_PLACEHOLDER: None}
        else:
            group_options = _figure_group_options(payload)
        if group_options != self.figure_group_select.options:
            self.figure_group_select.options = group_options
        if self.figure_group_select.value not in group_options.values():
            self.figure_group_select.value = None

        model_options = _figure_model_options(payload, self.figure_group_select.value)
        if model_options != self.figure_model_select.options:
            self.figure_model_select.options = model_options
        if self.figure_model_select.value not in model_options.values():
            self.figure_model_select.value = None

        record_options = _figure_record_options(
            payload, self.figure_group_select.value, self.figure_model_select.value)
        if record_options != self.figure_record_select.options:
            self.figure_record_select.options = record_options
        if self.figure_record_select.value not in record_options.values():
            self.figure_record_select.value = None
        self.figure_records_select.options = {
            label: value for label, value in record_options.items() if value is not None
        }
        self.figure_records_select.value = [
            value for value in self.figure_records_select.value if value in record_options.values()
        ]
        settings = payload.get("settings", {}) if payload is not None else {}
        bands = settings.get("bands", ()) if isinstance(settings, Mapping) else ()
        component_options = {"선택 · 성분": None}
        for band in bands:
            if isinstance(band, Mapping):
                role, candidate = band.get("role"), band.get("candidate_id")
                if isinstance(role, str) and isinstance(candidate, str):
                    component_options[f"{role} · {candidate}"] = (role, candidate)
        self.figure_component_select.options = component_options
        if self.figure_component_select.value not in component_options.values():
            self.figure_component_select.value = None
        family = self.figure_type_select.value
        multiple = family in {"voltage_trajectories", "component_metrics"}
        self.figure_records_select.visible = multiple
        self.figure_record_select.visible = not multiple
        self.figure_component_select.visible = multiple or family == "area_widths"

    @staticmethod
    def _figure_dimension_reason(value: Any, label: str) -> str | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{label}을(를) 양의 수로 명시하세요 (positive finite value required)."
        if not math.isfinite(float(value)) or float(value) <= 0:
            return f"{label}을(를) 양의 수로 명시하세요 (positive finite value required)."
        return None

    def prepare_figure_blocked_reason(self) -> str | None:
        """Return the first missing authority for reviewed preparation."""
        workflow = self.state.workflow
        if workflow.busy:
            return "계산 중에는 선택 그림을 준비할 수 없습니다."
        if workflow.potential_form_blocked:
            return "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요."
        if not workflow.potential_approved:
            return "현재 source·review·역할/설정을 먼저 승인하세요 (current approval required)."
        result = workflow.potential_result
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        receipt = workflow.potential_result_review
        if result is None:
            return "먼저 승인된 설정으로 결과를 실행하세요."
        if result_ref is None or evidence_ref is None or receipt is None:
            return "먼저 현재 결과·근거 reference를 준비하고 Stage 2를 승인하세요."
        if (
            getattr(receipt, "result_sha256", None) != getattr(result_ref, "sha256", None)
            or getattr(receipt, "evidence_sha256", None)
            != getattr(evidence_ref, "sha256", None)
        ):
            return "Stage 2 receipt가 현재 published result/evidence와 다릅니다."
        if workflow.potential_settings is None or workflow.potential_review is None:
            return "현재 제출된 source·review·설정이 필요합니다."
        receipt_identity = getattr(receipt, "pre_run_approval_identity", None)
        if not isinstance(receipt_identity, str) or not receipt_identity.strip():
            return "현재 결과에 bound 된 pre-run approval이 없습니다."
        if self.figure_type_select.value not in PREPARABLE_FIGURES:
            return "준비할 그림 종류를 명시적으로 선택하세요."
        scope_values = (self.figure_group_select.value, self.figure_model_select.value)
        if any(not isinstance(value, str) or not value.strip() for value in scope_values):
            return "group·model ID를 명시적으로 선택하세요."
        payload = self._figure_payload()
        group_options = _figure_group_options(payload)
        model_options = _figure_model_options(payload, scope_values[0])
        record_options = _figure_record_options(
            payload, scope_values[0], scope_values[1])
        if (
            scope_values[0] not in group_options.values()
            or scope_values[1] not in model_options.values()
        ):
            return "선택한 group·model이 현재 published result scope에 없습니다."
        multiple = self.figure_type_select.value in {"voltage_trajectories", "component_metrics"}
        records = (
            self.figure_records_select.value if multiple
            else [self.figure_record_select.value]
        )
        if not records or any(
            value is None or value not in record_options.values() for value in records
        ):
            return "현재 model의 record ID를 명시적으로 선택하세요."
        if (
            multiple or self.figure_type_select.value == "area_widths"
        ) and self.figure_component_select.value is None:
            return "성분 role과 candidate ID를 선택하세요."
        for value, label in (
            (self.figure_width_input.value, "width (그림 폭)"),
            (self.figure_height_input.value, "height (그림 높이)"),
        ):
            reason = self._figure_dimension_reason(value, label)
            if reason is not None:
                return reason
        return None

    def _figure_snapshot(
        self, values: dict[str, Any] | None = None,
    ) -> tuple[PotentialFigureSelection, PotentialFigureSpec]:
        """Project a submission, or inspect the current draft without running work."""
        if values is None:
            values = {name: widget.value for name, widget in self.figure_form.widgets.items()}
        family = values["family"]
        multiple = family in {"voltage_trajectories", "component_metrics"}
        component = values["component"]
        component_scope = multiple or family == "area_widths"
        selection = PotentialFigureSelection(
            "voltage_trajectories" if multiple else family,
            values["group"], values["model"],
            record_id=None if multiple else values["record"],
            record_ids=tuple(values["records"]) if multiple else (),
            component_role=component[0] if component_scope and component else None,
            component_candidate_id=component[1] if component_scope and component else None,
            trajectory_content="component_metrics" if family == "component_metrics" else None,
        )
        formats = ("pdf", "png", "svg") if values["svg"] else ("pdf", "png")
        page = FixedPageSpec(
            float(values["width"]), float(values["height"]),
            dpi=600,
            formats=formats,
        )
        return selection, PotentialFigureSpec.for_figure(selection.figure_id, page=page)

    def _on_prepare_figure(self, _event: Any) -> None:
        self.figure_form._submit()

    def _on_figure_submitted(self, values: dict[str, Any]) -> None:
        reason = self.prepare_figure_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        try:
            selection, spec = self._figure_snapshot(values)
        except (TypeError, ValueError) as error:
            self.state.notice = str(error)
            self.state.refresh(force=True)
            return
        workflow = self.state.workflow
        self.figure_approval_form.invalidate()
        # selection/spec are immutable and captured now; the worker never reads
        # mutable widgets after this point.
        self.state.execute(
            lambda selection=selection, spec=spec: workflow.prepare_potential_figure(
                selection, spec
            ),
            "Potential-response selected figure preparation",
        )

    def _prepared_matches_submission(self) -> bool:
        prepared = self.state.workflow.potential_prepared_figure
        values = self.figure_form.value
        if prepared is None or values is None:
            return False
        try:
            selection, spec = self._figure_snapshot(values)
        except (TypeError, ValueError):
            return False
        return prepared.selection == selection and prepared.spec == spec

    def _on_approve_figure(self, values: dict[str, Any]) -> None:
        if not self._prepared_matches_submission():
            self.state.notice = "현재 선택과 크기의 그림·CSV를 먼저 준비하세요."
            self.state.refresh(force=True)
            return
        destination = str(values["destination"])
        self.state.execute(
            lambda: self.state.workflow.approve_potential_figure_review(destination),
            "C 그림·데이터·목적지 최종 승인", background=False)

    def _on_reviewed_export(self, _event: Any) -> None:
        receipt = self.state.workflow.potential_figure_review
        if (
            receipt is None or self.figure_approval_form.value is None
            or not self._prepared_matches_submission()
        ):
            self.state.notice = "현재 그림·CSV와 새 저장 폴더를 최종 승인하세요."
            self.state.refresh(force=True)
            return
        destination = receipt.destination
        self.state.execute(
            lambda: self.state.workflow.export_reviewed_potential_package(destination),
            "승인한 C 패키지 저장")

    def _prepared_data_bytes(self) -> io.BytesIO:
        data = self.state.workflow.potential_prepared_data
        if data is None:
            raise ValueError("현재 그림·CSV를 먼저 준비하세요.")
        return io.BytesIO(data.csv_bytes)

    def _sync_reviewed_save(self) -> None:
        workflow = self.state.workflow
        current = self._prepared_matches_submission()
        self.approve_figure_button.disabled = workflow.busy or not current
        self.reviewed_export_button.disabled = (
            workflow.busy or not current or workflow.potential_figure_review is None
            or self.figure_approval_form.value is None
        )
        self.data_download.disabled = workflow.busy or workflow.potential_prepared_data is None
        reason = (
            "선택한 그림·CSV를 준비하고 원자료·상태·불확실성 의미를 확인하세요."
            if not current else
            "그림과 CSV를 확인한 뒤 입력 폴더 밖의 새 저장 폴더를 최종 승인하세요."
            if workflow.potential_figure_review is None else
            "승인된 바이트만 저장합니다. 재피팅·재렌더링·덮어쓰기는 없습니다."
        )
        self.reviewed_export_reason.object = f'<p class="sers-muted-note">{escape(reason)}</p>'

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

    def prepare_result_review_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return "계산 중에는 결과 검토 reference를 준비할 수 없습니다."
        if workflow.potential_form_blocked:
            return "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요."
        if not workflow.potential_approved:
            return "현재 source·review·역할/설정을 먼저 승인하세요."
        if workflow.potential_result is None:
            return "먼저 승인된 설정으로 결과를 실행하세요."
        return None

    def approve_result_review_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        reason = self.prepare_result_review_blocked_reason()
        if reason is not None:
            return reason
        if workflow.potential_result_ref is None or workflow.potential_evidence_ref is None:
            return "먼저 현재 결과의 result/evidence reference를 준비하세요."
        return None

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        self._render_summary()
        self._render_intake()
        self._render_review()
        self._render_joint_roles()
        self._render_roles()
        self._render_approval()
        self._render_result()
        self._render_result_review()
        self._render_figure_controls()
        self._sync_validation()
        self._sync_buttons()
        if self._save_lane is not None:
            self._save_lane.visible = (
                self.state.workflow.potential_result is not None
                and bool(self.state.workflow.joint_role_proposals)
            )
        if self._joint_lane is not None:
            self._joint_lane.visible = bool(self.state.workflow.joint_role_proposals)

    def _resolved_a(self) -> bool:
        result = self.state.workflow.result
        return result is not None and result.plan is not None and result.draft is None

    def _render_summary(self) -> None:
        workflow = self.state.workflow
        rows = workflow.potential_summary_rows if self._resolved_a() else ()
        columns = list(self.summary_table.value.columns)
        self.summary_table.value = _frame(
            ({**asdict(row), "warnings": ", ".join(row.warnings),
              "standard_errors": row.standard_errors} for row in rows), columns)
        self.summary_note.object = (
            f'<p class="sers-evidence">적용 전위 기록 {len(rows)}개 · '
            '중복 전위 기록은 별개로 유지하며 OCV는 궤적에서 제외합니다. '
            'A 피팅 결과를 다시 계산하지 않습니다.</p>'
            if self._resolved_a() else
            '<p class="sers-muted-note">A 최종 결과가 확정되면 전위별 표가 나타납니다.</p>'
        )
        regions = {"선택 · 영역": None}
        regions.update({row.region_id: row.region_id for row in rows})
        if regions != self.summary_region.options:
            self.summary_region.options = regions
            if self.summary_region.value not in regions.values():
                self.summary_region.value = None
        self.joint_button.disabled = workflow.busy or not self._resolved_a() or bool(
            workflow.joint_role_proposals)
        if not workflow.busy:
            self.render_summary_plot()

    def render_summary_plot(self) -> None:
        """Plot confirmed A rows without invoking either fitter."""
        workflow = self.state.workflow
        region_id = self.summary_region.value
        family = self.summary_family.value
        result = workflow.result
        key = (id(result), region_id, family)
        if key == self._summary_plot_key or workflow.busy:
            return
        self._summary_plot_key = key
        self.summary_plot.object = ""
        if not self._resolved_a() or region_id is None:
            return
        from sers_core.plotting import MATPLOTLIB_LOCK
        from sers_core.reviewed_a_publication import (
            AFigureSelection, _render_figure, _resolved_rows,
        )

        rows = [row for row in workflow.potential_summary_rows if row.region_id == region_id]
        if not rows:
            return
        selection = AFigureSelection(
            family, region_id, f"{rows[0].model_family}/{rows[0].component_count}",
            tuple(dict.fromkeys(row.filepath for row in rows)),
            tuple(range(rows[0].component_count)),
        )
        with MATPLOTLIB_LOCK:
            figure = _render_figure(
                selection, _resolved_rows(result, selection), FixedPageSpec(180, 180),
            )
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=120)
            figure.clear()
        self.summary_plot.object = (
            '<img alt="A 확정 결과 전위별 그림" style="width:100%;height:auto;" '
            f'src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode("ascii")}">'
        )

    def _render_joint_roles(self) -> None:
        proposals = self.state.workflow.joint_role_proposals
        if proposals == self._joint_proposals_key:
            return
        self._joint_proposals_key = proposals
        self.joint_roles = {}
        css = [theme.component_css()]
        groups = []
        labels = ux.candidate_choice_labels(self._candidate_rows)
        for group in proposals:
            controls = []
            for proposal in group.rows:
                row = RoleRow(proposal.role, group.region_label, css)
                row.set_candidates(labels)
                row.hydrate({
                    "use": True,
                    "candidate": proposal.candidate_id if proposal.origin == "automatic" else None,
                    "use_candidate_bounds": False,
                    "low": proposal.bounds_cm1[0], "high": proposal.bounds_cm1[1],
                    "confirmed_by": proposal.confirmed_by,
                    "origin": proposal.origin,
                    "manual_candidate": proposal.candidate_id if proposal.origin == "manual" else "",
                    "rationale": proposal.rationale,
                    "center_mode": proposal.center_mode, "width_mode": proposal.width_mode,
                })
                self.joint_roles[proposal.role] = row
                controls.extend((row.basic_layout(css), row.advanced_layout(css)))
            groups.append(pn.Column(
                pn.pane.HTML(f'<h4>{escape(group.region_label)} · '
                             f'{len(group.rows)}개 성분</h4>', stylesheets=css),
                *controls, stylesheets=css, sizing_mode="stretch_width"))
        self.joint_groups.objects = groups

    def _sync_figure_button(self) -> None:
        reason = self.prepare_figure_blocked_reason()
        self.prepare_figure_button.disabled = reason is not None
        self.prepare_figure_button.description = (
            reason
            or "현재 Stage 2 receipt와 명시적 scope·geometry에서 no-refit 준비를 시작합니다."
        )
        self.figure_prepare_reason.object = (
            f'<p class="sers-muted-note">{escape(reason)}</p>' if reason else ""
        )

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
        prepare_reason = self.prepare_result_review_blocked_reason()
        self.prepare_result_review_button.disabled = prepare_reason is not None
        self.prepare_result_review_button.description = (
            prepare_reason or "현재 승인된 결과에서 reference를 준비합니다. no refit.")
        approve_result_reason = self.approve_result_review_blocked_reason()
        self.approve_result_review_button.disabled = approve_result_reason is not None
        self.approve_result_review_button.description = (
            approve_result_reason or "현재 published result/evidence pair를 검토 승인합니다.")
        result_review_reason = approve_result_reason or prepare_reason
        self.result_review_reason.object = (
            f'<p class="sers-muted-note">{escape(result_review_reason)}</p>'
            if result_review_reason else "")
        destination = str(self.export_path.value or "").strip()
        self.export_button.disabled = (
            workflow.busy or workflow.potential_form_blocked
            or workflow.potential_result is None or not destination
        )
        self.export_paths.object = "".join(
            f'<p class="sers-evidence">{escape(str(path))}</p>'
            for path in (workflow.potential_last_export, workflow.potential_reviewed_export)
            if path is not None
        )
        self._sync_figure_button()
        self._sync_reviewed_save()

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
            self._result_figures_key = None
            self._result_figures_html = None
            self.result_summary.object = (
                '<p class="sers-muted-note">실행 후 진단과 결과 그림이 표시됩니다.</p>')
            self.model_table.visible = False
            self.result_warnings.object = ""
            self.result_figures.object = ""
            self.result_details.object = ""
            return
        key = id(result)
        if key == self._result_key and workflow.busy:
            self.result_figures.object = (
                '<p class="sers-muted-note">계산 중에는 결과 그림을 잠시 쉽니다.</p>')
            return
        if key == self._result_key and key == self._result_figures_key:
            if self._result_figures_html is not None:
                self.result_figures.object = self._result_figures_html
            return
        self._result_key = key

        payload = result.to_payload()
        validation = payload.get("validation", {})
        config = validation.get("configuration", {}) if isinstance(validation, dict) else {}
        groups = payload.get("groups", ()) or ()
        models = valid_bootstrap_models(result, None)
        model_rows = ux.potential_model_rows(payload)
        provenance = payload.get("provenance", {})
        provenance = provenance if isinstance(provenance, dict) else {}
        audit = payload.get("audit", {})
        audit = audit if isinstance(audit, dict) else {}
        summary = [
            ("status", payload.get("status") or "unavailable"),
            ("calibration_status", "observed_profile_uncalibrated"),
            ("input_sha256", provenance.get("input_sha256") or "unavailable"),
            ("settings_sha256", payload.get("settings_sha256") or "unavailable"),
            ("groups", len(groups)),
            ("원자료 record 수", len(audit.get("records", ()) or ())),
            ("적합 모형", ", ".join(models) or "없음"),
            ("validation_status", validation.get("status", "not_requested")
             if isinstance(validation, dict) else "unavailable"),
            ("bootstrap_replicates", config.get("n_replicates", "not recorded")
             if isinstance(config, dict) else "not recorded"),
        ]
        declared_window = (
            payload.get("settings", {}).get("window_cm1", "unavailable")
            if isinstance(payload.get("settings"), dict)
            else "unavailable"
        )
        summary.append(("declared_window_cm1", declared_window))
        diagnostics = payload.get("diagnostics", {})
        diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
        scope = diagnostics.get("voltage_scope", {})
        scope = scope if isinstance(scope, dict) else {}
        scope_rows = [
            (label, _audit_text(scope.get(key)))
            for label, key in (
                ("Au/Ag 비교 상태", "status"),
                ("금속별 전체 측정 전위 범위 (V)", "full_ranges"),
                ("전위 범위 교집합 (V)", "overlap_au_ag_range"),
                ("실제 공통 측정 전위 (V)", "actual_common_au_ag_voltages"),
                ("실제 공통 측정 전위의 범위 (V)", "actual_common_au_ag_range"),
            )
        ]

        def table(caption: str, pairs: list[tuple[str, Any]]) -> str:
            body = "".join(
                f"<tr><td>{escape(str(k))}</td><td>{escape(_audit_text(v))}</td></tr>"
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
                   for row in model_rows if row["has_recorded_flags"]]
        self.result_warnings.object = (
            '<div class="sers-error" role="alert">수치 경고를 확인하세요. 실행 완료는 모형 '
            "수렴이나 불확도 검증을 뜻하지 않습니다.\n"
            + "\n".join(escape(line) for line in flagged) + "</div>" if flagged else ""
        )
        self.result_details.object = (
            _model_audit_html(model_rows)
            + "<details><summary>상세 진단·제외·해석 범위</summary>"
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
        self._result_figures_key = key
        self._result_figures_html = self.result_figures.object

    def _render_result_review(self) -> None:
        """Render only published C reference and review-receipt state.

        Reference preparation and approval are explicit handlers.  Rendering
        this pane is deliberately read-only so a result or save-path refresh
        cannot start either action.
        """
        workflow = self.state.workflow
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        receipt = workflow.potential_result_review
        receipt_payload = (
            receipt.to_dict() if receipt is not None else None
        )
        receipt_text = (
            escape(json.dumps(
                receipt_payload, ensure_ascii=False, sort_keys=True, allow_nan=False,
            ))
            if receipt_payload is not None else "없음"
        )
        self.result_review_evidence.object = (
            '<div class="sers-evidence">'
            "<p>result_ref.sha256: "
            f"{escape(result_ref.sha256 if result_ref is not None else '없음')}</p>"
            "<p>evidence_ref.sha256: "
            f"{escape(evidence_ref.sha256 if evidence_ref is not None else '없음')}</p>"
            f"<p>potential_result_review: {receipt_text}</p>"
            "</div>"
        )

    def _render_figure_controls(self) -> None:
        """Refresh scope options and render only the published prepared bytes."""
        workflow = self.state.workflow
        scope_key = (
            id(workflow.potential_result),
            self.figure_type_select.value,
            self.figure_group_select.value,
            self.figure_model_select.value,
        )
        if scope_key != self._figure_scope_render_key:
            self._sync_figure_scope()
            self._figure_scope_render_key = (
                id(workflow.potential_result),
                self.figure_type_select.value,
                self.figure_group_select.value,
                self.figure_model_select.value,
            )
        prepared = workflow.potential_prepared_figure
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        receipt = workflow.potential_result_review
        if (
            prepared is not None
            and (
                result_ref is None
                or evidence_ref is None
                or receipt is None
                or getattr(receipt, "result_sha256", None)
                != getattr(prepared, "result_sha256", None)
                or getattr(receipt, "evidence_sha256", None)
                != getattr(prepared, "evidence_sha256", None)
            )
        ):
            prepared = None
        if prepared is None:
            if self._prepared_figure_key is None:
                self.prepared_figure_pane.object = (
                    '<p class="sers-muted-note">published prepared PNG가 아직 없습니다. '
                    "이 준비 단계는 최종 figure·package 승인이나 저장이 아닙니다 "
                    "(not final figure/package approval).</p>"
                )
            else:
                # Currentness retirement intentionally removes old bytes; a
                # draft control edit never reaches this branch.
                self._prepared_figure_key = None
                self.prepared_figure_pane.object = (
                    '<p class="sers-muted-note">현재 Stage 2 근거가 폐기되어 '
                    "prepared preview를 표시할 수 없습니다.</p>"
                )
            return
        key = prepared.prepared_sha256
        if key == self._prepared_figure_key:
            return
        png = prepared.asset("png")
        data = workflow.potential_prepared_data
        metadata = json.dumps(
            {"prepared": prepared.to_dict(), "data": data.to_dict() if data else None},
            ensure_ascii=False, indent=2, allow_nan=False,
        )
        asset = next(asset for asset in prepared.assets if asset.format == "png")
        encoded = base64.b64encode(png).decode("ascii")
        self.prepared_figure_pane.object = (
            '<div class="sers-evidence">'
            "<p><b>Published prepared PNG</b> · "
            "최종 figure·package 승인 또는 저장이 아닙니다 "
            "(not final figure/package approval).</p>"
            f'<img src="data:image/png;base64,{encoded}" '
            f'alt="{escape(prepared.selection.figure_id)} published prepared '
            'potential-response figure" '
            'style="width:100%;height:auto;">'
            f"<p>prepared_sha256: {escape(prepared.prepared_sha256)}</p>"
            f"<p>PNG asset sha256: {escape(asset.sha256)} · "
            f"bytes: {asset.byte_length}</p>"
            f"<pre>{escape(metadata)}</pre>"
            "</div>"
        )
        self._prepared_figure_key = key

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

    def summary_layout(self) -> pn.Column:
        """Step 5: no-fit A projection and opt-in raw C review/fit."""
        css = [theme.component_css()]
        controls = self.settings_controls
        self._joint_lane = pn.Column(
            pn.pane.HTML('<p class="sers-muted-note">선택 joint 피팅은 확인된 A의 원자료와 '
                         '코호트를 C 원자료 검토에 사용합니다. 성분 역할과 모형은 분석자가 '
                         '별도로 확인합니다. 보정된 화학종 판정이 아닙니다.</p>', stylesheets=css),
            self.intake_evidence,
            self.record_select, self.preview,
            self.review_evidence, self.source_table, self.review_warnings,
            self.review_table,
            self.joint_groups,
            self.window_evidence,
            pn.Row(controls["models"], controls["background"], controls["noise_model"],
                   stylesheets=css),
            pn.Accordion(("C · 상세 설정", pn.Column(
                pn.Row(controls["cc_window_low"], controls["cc_window_high"],
                       controls["knot_spacing_cm1"], controls["baseline_penalty"],
                       stylesheets=css),
                pn.Row(controls["starts"], controls["max_nfev"], controls["seed"],
                       controls["noise_max_iterations"], controls["noise_tolerance"],
                       controls["minimum_points"], stylesheets=css),
                pn.Row(controls["eta"], controls["fit_eta"], controls["asymmetry"],
                       controls["fit_asymmetry"], controls["u0"],
                       controls["reference_record_id"], stylesheets=css),
                stylesheets=css)), sizing_mode="stretch_width", stylesheets=css),
            pn.Row(self.apply_button, self.hydrate_button, stylesheets=css),
            self.apply_reason, self.applied_note, self.applied_table,
            pn.Row(self.form_download, self.settings_download, self.template_download,
                   stylesheets=css),
            self.approve_button, self.approval_evidence,
            self.run_button, self.run_reason,
            self.result_summary, self.model_table, self.result_warnings,
            self.result_figures, self.result_details,
            pn.Row(self.prepare_result_review_button,
                   self.approve_result_review_button, stylesheets=css),
            self.result_review_reason, self.result_review_evidence,
            pn.Accordion(("선택 · C bootstrap 검증", pn.Column(
                pn.Row(self.replicates, self.block_size, self.seed, stylesheets=css),
                pn.Row(self.model, self.shared, stylesheets=css),
                self.model_hint, self.validate_button,
                stylesheets=css)), sizing_mode="stretch_width", stylesheets=css),
            visible=bool(self.state.workflow.joint_role_proposals),
            sizing_mode="stretch_width", stylesheets=css,
        )
        return pn.Column(
            pn.pane.HTML('<h2 class="sers-heading">5 · 전위별 정리 (+ 선택 joint 피팅)</h2>',
                         stylesheets=css),
            self.summary_note, self.summary_table,
            pn.Row(self.summary_region, self.summary_family, stylesheets=css),
            self.summary_plot, self.joint_button, self._joint_lane,
            sizing_mode="stretch_width", stylesheets=css,
        )

    def save_layout(self) -> pn.Column:
        """Step 6: independent C result/figure/data approval and fresh save."""
        css = [theme.component_css()]
        self._save_lane = pn.Column(
            pn.pane.HTML('<h3 class="sers-heading">선택 joint 피팅 · C 그림·데이터 승인·저장</h3>',
                         stylesheets=css),
            pn.Row(self.figure_type_select, self.figure_group_select, stylesheets=css),
            pn.Row(self.figure_model_select, self.figure_record_select, stylesheets=css),
            self.figure_records_select, self.figure_component_select,
            pn.Row(self.figure_width_preset, self.figure_width_input,
                   self.figure_height_input, self.figure_dpi_input, stylesheets=css),
            self.figure_svg_checkbox, self.prepare_figure_button,
            self.figure_prepare_reason, self.prepared_figure_pane,
            self.data_download, self.export_path, self.approve_figure_button,
            self.reviewed_export_button, self.reviewed_export_reason,
            self.export_paths,
            pn.Accordion(("선택 · 별도 C 전체 진단 보고서", self.export_button),
                         stylesheets=css),
            visible=(self.state.workflow.potential_result is not None
                     and bool(self.state.workflow.joint_role_proposals)),
            sizing_mode="stretch_width", stylesheets=css,
        )
        return self._save_lane

    def layout(self) -> pn.Column:
        """Compatibility with callers that have not yet composed the six steps."""
        return self.summary_layout()

    def _legacy_layout(self) -> pn.Column:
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
            pn.pane.HTML('<h3 class="sers-heading">C · 결과 reference 검토</h3>',
                         stylesheets=css),
            pn.pane.HTML(
                '<p class="sers-muted-note">결과와 근거 reference를 별도로 확인한 뒤 '
                '명시적으로 승인합니다. 이 receipt는 아직 최종 그림·figure 또는 '
                'package 저장 승인이 아닙니다.</p>', stylesheets=css),
            pn.Row(self.prepare_result_review_button,
                   self.approve_result_review_button, stylesheets=css),
            self.result_review_reason,
            self.result_review_evidence,

            pn.pane.HTML(
                '<h3 class="sers-heading">C · 선택한 그림 snapshot 준비 · no refit</h3>'
                '<p class="sers-muted-note">현재 published C result에서 native·Shapley·'
                '성분 면적/폭·전위별 저장값을 선택합니다. group·model·record ID는 '
                'producer 순서와 record identity를 유지하며 전위가 같아도 합치지 않습니다. '
                '현재 Stage 2 result/evidence receipt와 원래 source·설정 승인만 권한입니다. '
                '이 준비 자체는 최종 승인이나 저장이 아닙니다. 그림과 정확한 CSV를 검토한 뒤 '
                '아래에서 새 폴더를 최종 승인하고 해당 snapshot만 저장합니다.</p>',
                stylesheets=css),
            pn.Row(self.figure_type_select, self.figure_group_select,
                   stylesheets=css),
            pn.Row(self.figure_model_select, self.figure_record_select,
                   stylesheets=css),
            self.figure_records_select,
            self.figure_component_select,
            pn.Row(self.figure_width_preset, self.figure_width_input,
                   self.figure_height_input, self.figure_dpi_input,
                   stylesheets=css),
            self.figure_svg_checkbox,
            self.prepare_figure_button,
            self.figure_prepare_reason,
            self.prepared_figure_pane,
            self.data_download,
            self.export_path,
            self.approve_figure_button,
            self.reviewed_export_button,
            self.reviewed_export_reason,
            self.export_paths,

            pn.Accordion(("선택 · 별도 검증 / 전체 진단 보고서", pn.Column(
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
            self.export_button,
            )), stylesheets=css, sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
            stylesheets=css,
        )
