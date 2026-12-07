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
import weakref
import io
import json
import math
import os
import re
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
from sers_core.ui_text import count_noun, tr

from .. import theme
from ..cn_local_view import CNLocalCorrectionView
from ..folder_preferences import default_folder
from ..display import (
    model_label, progress_items, region_names, short_record_names, substeps_html,
)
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
    "native_fit_residual", "voltage_trajectories",
    "area_widths", "component_slopes", "counterfactual_shapley",
    "injection_recovery",
)
# Built by the report but never shown in step 5: the Panel has no CC inputs.
# The saved report and package still contain it.
PANEL_HIDDEN_FIGURES = frozenset({"envelope_shift"})
# Stable summary-table keys. Display titles follow the interface language
# through ``summary_column_titles``; the keys never change with it.
SUMMARY_COLUMNS = ["Region", "Component", "File", "SPOT", "Potential (V)",
                   "Center (cm⁻¹)", "Height", "Area", "FWHM (cm⁻¹)",
                   "Reduced χ²", "Warnings", "Uncertainty"]
# Keys of ``ux.applied_settings_rows``; only their titles are translated.
APPLIED_COLUMNS = ["항목", "값"]


def summary_column_titles() -> dict[str, str]:
    return {
        "Region": tr("Region", "영역"),
        "Component": tr("Component", "성분"),
        "File": tr("File", "파일"),
        "SPOT": "SPOT",
        "Potential (V)": tr("Potential (V)", "전위 (V)"),
        "Center (cm⁻¹)": tr("Center (cm⁻¹)", "중심 (cm⁻¹)"),
        "Height": tr("Height", "높이"),
        "Area": tr("Area", "면적"),
        "FWHM (cm⁻¹)": "FWHM (cm⁻¹)",
        "Reduced χ²": tr("Reduced χ²", "축소 χ²"),
        "Warnings": tr("Warnings", "경고"),
        "Uncertainty": tr("Uncertainty", "불확도"),
    }


def applied_column_titles() -> dict[str, str]:
    return {"항목": tr("Setting", "항목"), "값": tr("Value", "값")}


def preparable_figures() -> dict[str, str]:
    """Figure ids the reviewed lane can prepare, with their display labels."""
    return {
        "native_fit_residual": "Native fit residual",
        "counterfactual_shapley": "Counterfactual Shapley",
        "area_widths": tr("Area · width of the selected component", "선택 성분의 면적·폭"),
        "voltage_trajectories": tr("Stored center trajectories", "저장된 중심 궤적"),
        "component_metrics": tr("Position · height · area · FWHM by potential",
                                "전위별 위치·높이·면적·FWHM"),
    }


def result_figure_titles() -> dict[str, str]:
    """Readable names for the joint result's figure families; ids stay visible."""
    return {
        "spot_mean": tr("Mean over SPOTs by potential · observed and fit",
                        "전위별 SPOT 평균 · 관측과 피팅"),
        "residual_map": tr("Residual map · every record", "잔차 지도 · 모든 기록"),
        # The report builder draws the first record of the first group only.
        "native_fit_residual": tr("First record: native fit and residual",
                                  "첫 기록: 원자료 피팅과 잔차"),
        "voltage_trajectories": tr("Center trajectories by potential", "전위별 중심 궤적"),
        "area_widths": tr("Area ratios and widths", "면적 비와 폭"),
        # The same family when the model holds every width over potential.
        "area_widths_fixed": tr("Area ratios · width fixed by the model",
                                "면적 비 · 모형이 고정한 폭"),
        "width_fixed": tr("Width fixed by the model · one value per SPOT",
                          "모형이 고정한 폭 · SPOT별 한 값"),
        "component_slopes": tr("Component slopes", "성분 기울기"),
        "counterfactual_shapley": tr("Shapley decomposition", "Shapley 분해"),
        "injection_recovery": tr("Injection recovery", "주입 회복"),
    }


def figure_type_placeholder() -> str:
    return tr("Choose · figure type", "선택 · 그림 종류")


def figure_group_placeholder() -> str:
    return tr("Choose · group ID", "선택 · group ID")


def figure_model_placeholder() -> str:
    return tr("Choose · model ID", "선택 · model ID")


def figure_record_placeholder() -> str:
    return tr("Choose · record ID", "선택 · record ID")


def _region_placeholder() -> str:
    return tr("Choose · region", "선택 · 영역")


def _component_placeholder() -> str:
    return tr("Choose · component", "선택 · 성분")


def _not_selected() -> str:
    return tr("Not selected", "선택 안 함")


def default_source() -> str:
    return default_folder()


def default_export_dir() -> str:
    return str(Path(default_folder()) / "output" / "potential-response")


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
    options: dict[str, str | None] = {figure_group_placeholder(): None}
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
    options: dict[str, str | None] = {figure_model_placeholder(): None}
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
    options: dict[str, str | None] = {figure_record_placeholder(): None}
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
        self.use = AccessibleCheckbox(label=tr(f"Use {role}", f"{role} 사용"), value=False,
                                      stylesheets=css)
        # Wide enough to read "peak-<hash> · 1949.96 cm⁻¹": the reviewed
        # identity is the evidence the analyst confirms.
        self.candidate = pn.widgets.Select(
            label=tr("Candidate (ID · center cm⁻¹)", "후보 (ID · 중심 cm⁻¹)"),
            options={_not_selected(): None}, value=None,
            width=420, stylesheets=css)
        self.use_candidate_bounds = AccessibleCheckbox(
            label=tr("Use reviewed candidate bounds", "검토된 후보 bounds 사용"), value=False,
            stylesheets=css)
        self.low = pn.widgets.FloatInput(
            label=tr("Lower bound (cm⁻¹)", "하한 (cm⁻¹)"), value=None, stylesheets=css)
        self.high = pn.widgets.FloatInput(
            label=tr("Upper bound (cm⁻¹)", "상한 (cm⁻¹)"), value=None, stylesheets=css)
        self.confirmed_by = pn.widgets.TextInput(
            label=tr("Reviewer (confirmed_by)", "검토자 (confirmed_by)"), value="",
            stylesheets=css)
        self.origin = pn.widgets.Select(
            label="origin", options=list(ux.ORIGINS), value="automatic", stylesheets=css)
        self.manual_candidate = pn.widgets.TextInput(
            label=tr("manual candidate_id (for undetected bands)",
                     "manual candidate_id (미검출 밴드용)"), value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.rationale = pn.widgets.TextInput(
            label=tr("manual rationale (review rationale · required)",
                     "manual rationale (검토 근거 · 필수)"), value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.center_mode = pn.widgets.Select(
            label="center_mode", options=list(ux.CENTER_MODES), value="linear",
            stylesheets=css)
        self.width_mode = pn.widgets.Select(
            label="width_mode", options=list(ux.WIDTH_MODES), value="constant",
            stylesheets=css)

    def set_candidates(self, labels: dict[str, str]) -> None:
        options = {_not_selected(): None, **labels}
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

    def basic_layout(self, css: list[str], factory: Any = None) -> pn.Column:
        def control(widget: Any, description: str, default: Any, unit: str,
                    label: str) -> Any:
            return factory(widget, description, default, unit, label) if factory else widget

        return pn.Column(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b> · '
                         f'{escape(self.meaning)}</p>', stylesheets=css),
            theme.responsive_row(
                control(self.use,
                        tr("Whether to include this role.", "해당 역할을 포함할지 결정합니다."),
                        False, tr("none", "없음"), tr("Use role", "역할 사용")),
                control(self.candidate,
                        tr("Choose the ID of a reviewed candidate.",
                           "검토된 후보의 ID를 선택합니다."),
                        None, tr("candidate ID", "후보 ID"),
                        tr("Reviewed candidate", "검토 후보")),
                control(self.use_candidate_bounds,
                        tr("Use the candidate's reviewed bounds.",
                           "후보의 검토된 경계를 사용합니다."),
                        False, tr("none", "없음"),
                        tr("Use reviewed candidate bounds", "검토 후보 경계 사용")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            theme.responsive_row(
                control(self.low,
                        tr("Lower observed bound of the role.", "역할 관측 하한입니다."),
                        None, "cm⁻¹", tr("Role lower bound", "역할 하한")),
                control(self.high,
                        tr("Upper observed bound of the role.", "역할 관측 상한입니다."),
                        None, "cm⁻¹", tr("Role upper bound", "역할 상한")),
                control(self.confirmed_by, tr("Reviewer of the role.", "역할 검토자입니다."),
                        "", tr("name", "이름"), tr("Reviewer", "검토자")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            theme.responsive_row(
                control(self.origin, tr("Choose the candidate origin.", "후보 출처를 고릅니다."),
                        "automatic", tr("origin", "출처"), tr("Candidate origin", "후보 출처")),
                control(self.manual_candidate,
                        tr("Manual candidate identifier.", "수동 후보 식별자입니다."), "",
                        tr("candidate ID", "후보 ID"), tr("Manual candidate ID", "수동 후보 ID")),
                control(self.rationale,
                        tr("Review rationale for a manual assignment.",
                           "수동 지정의 검토 근거입니다."),
                        "", tr("text", "텍스트"), tr("Manual rationale", "수동 근거")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            sizing_mode="stretch_width", stylesheets=css,
        )

    def advanced_layout(self, css: list[str]) -> pn.Row:
        return theme.responsive_row(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b></p>',
                         stylesheets=css),
            self.center_mode, self.width_mode, stylesheets=css,
        )

    def fields(self) -> tuple[Any, ...]:
        """The controls whose values make up this role's payload."""
        return (self.use, self.candidate, self.use_candidate_bounds, self.low,
                self.high, self.confirmed_by, self.origin, self.manual_candidate,
                self.rationale)

    def joint_layout(self, css: list[str], title: str) -> pn.Column:
        """One joint-fit role as a card: its name, origin and what a reviewer sets.

        Every field stays visible whatever the origin, so no hidden value can
        reach the payload unseen.
        """
        self.use.label = tr("Include in the joint fit", "결합 피팅에 포함")
        self.origin.label = tr("Candidate origin", "후보 출처")
        self.candidate.label = tr("Reviewed candidate (ID · center cm⁻¹)",
                                  "검토 후보 (ID · 중심 cm⁻¹)")
        self.manual_candidate.label = tr("Manual candidate ID (manual origin only)",
                                         "수동 후보 ID (수동 출처일 때만)")
        self.use_candidate_bounds.label = tr("Use the candidate's reviewed bounds",
                                             "후보의 검토된 경계 사용")
        self.confirmed_by.label = tr("Reviewer (required)", "검토자 (필수)")
        self.rationale.label = tr("Rationale (required for a manual role)",
                                  "근거 (수동 역할은 필수)")
        header = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        def sync(_event: Any = None) -> None:
            manual = str(self.origin.value).strip().casefold() == "manual"
            origin = (tr("Manual role", "수동 역할") if manual
                      else tr("Reviewed candidate", "검토 후보"))
            header.object = (
                '<div class="sers-role-card__head">'
                f'<span class="sers-role-card__name">{escape(title)}</span>'
                f'<span class="sers-role-card__origin" '
                f'data-origin="{"manual" if manual else "automatic"}">{escape(origin)}</span>'
                f'<span class="sers-role-card__id">{escape(self.role)}</span></div>'
            )

        self.origin.param.watch(sync, "value")
        sync()
        return pn.Column(
            header,
            theme.responsive_row(self.use, self.origin, self.confirmed_by,
                   sizing_mode="stretch_width", stylesheets=css),
            theme.responsive_row(self.candidate, self.manual_candidate,
                   sizing_mode="stretch_width", stylesheets=css),
            theme.responsive_row(self.low, self.high, self.use_candidate_bounds,
                   sizing_mode="stretch_width", stylesheets=css),
            self.rationale,
            styles={
                "background": theme.COLORS["surface"],
                "border": f"1px solid {theme.COLORS['border']}",
                "border-radius": "8px",
                "padding": theme.SPACE["space-3"],
                "margin-bottom": theme.SPACE["space-2"],
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width", stylesheets=css,
        )


class CustomRoleRow(RoleRow):
    """Repeatable typed role with the same validated guided payload."""

    def __init__(self, css: list[str]) -> None:
        super().__init__("", tr("Custom role", "사용자 정의 역할"), css)
        self.role_input = pn.widgets.TextInput(
            label=tr("Role name", "역할 이름"), value="", stylesheets=css)
        self.remove_button = pn.widgets.Button(
            label=tr("Remove role", "역할 삭제"), stylesheets=css)

    def basic_layout(self, css: list[str], factory: Any = None) -> pn.Column:
        layout = super().basic_layout(css, factory)
        layout.insert(0, factory(
            self.role_input, tr("Name of the custom role.", "사용자 정의 역할 이름입니다."), "",
            tr("text", "텍스트"), tr("Role name", "역할 이름"),
        ) if factory else self.role_input)
        layout.append(self.remove_button)
        return layout

    def payload(self, candidate_bounds: dict[str, Any]) -> dict[str, Any]:
        self.role = self.role_input.value
        return super().payload(candidate_bounds)

    def hydrate_band(self, band: dict[str, Any]) -> None:
        self.role_input.value = band["role"]
        candidate_id = band["candidate_id"]
        if band["origin"] != "manual" and candidate_id not in self.candidate.options.values():
            self.candidate.options = {**self.candidate.options, candidate_id: candidate_id}
        self.hydrate({
            "use": True, "candidate": candidate_id if band["origin"] != "manual" else None,
            "use_candidate_bounds": False,
            "low": band["bounds_cm1"][0], "high": band["bounds_cm1"][1],
            "confirmed_by": band["confirmed_by"], "origin": band["origin"],
            "manual_candidate": candidate_id if band["origin"] == "manual" else "",
            "rationale": band["rationale"], "center_mode": band["center_mode"],
            "width_mode": band["width_mode"],
        })


def _component_label(component_id: str) -> str:
    """Readable component name; the raw identifier stays in the Details fold."""
    match = re.match(r"component-(\d+)", component_id)
    if match:
        number = int(match.group(1)) + 1
        return tr(f"Component {number}", f"성분 {number}")
    return tr("Component (see Details)", "성분 (상세 참조)")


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
            _frame((), SUMMARY_COLUMNS), titles=summary_column_titles(),
            show_index=False, pagination="local", page_size=12, disabled=True,
            sizing_mode="stretch_width", stylesheets=css,
            configuration=theme.tabulator_configuration())
        self.summary_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.summary_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.summary_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.summary_region = pn.widgets.Select(
            label=tr("Region", "영역"), options={_region_placeholder(): None}, value=None,
            stylesheets=css)
        self.summary_family = pn.widgets.Select(
            label=tr("Figure by potential", "전위별 그림"), options={
                tr("Center · height", "중심·높이"): "potential_position_intensity",
                tr("Area · FWHM", "면적·FWHM"): "area_fwhm",
            }, value="potential_position_intensity", stylesheets=css)
        self.summary_plot = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.convergence_pane = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._convergence_result: Any = None
        self._convergence_traces: Any = None
        self._summary_plot_key: tuple[Any, ...] | None = None
        self.summary_spot_mean = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.cn_local = CNLocalCorrectionView(is_active=lambda owner=weakref.ref(self):
            (section := owner()) is not None and section.render in section.state._subscribers)
        self._summary_spot_mean_key: tuple[Any, ...] | None = None
        for widget in (self.summary_region, self.summary_family):
            widget.param.watch(lambda _event: self.render_summary_plot(), "value")
        # Optional, so never the step's primary action: "Next" is.
        self.joint_button = pn.widgets.Button(
            label=tr("Start joint fit from the confirmed regions",
                     "확정한 영역으로 결합 피팅 시작"),
            disabled=True, stylesheets=[*css, theme.ACTION_BUTTON_CSS])
        self.joint_button.on_click(self._on_joint)
        #: Why the joint fit cannot start, or what starting it means.
        self.joint_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: The joint fit's own five parts, shown once it has started.
        self.joint_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: One card per role, grouped by confirmed region.
        self.joint_groups = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        #: What still stops "Apply", from the same path the apply runs.
        self.role_check = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._joint_role_names: dict[str, str] = {}
        self._role_issue_count = 0

        # -- intake -----------------------------------------------------
        metadata_widgets = {
            f"meta_{field}": pn.widgets.TextInput(
                label=tr(f"Optional · acquisition metadata {field}",
                         f"선택 · 획득 메타데이터 {field}")
                + (tr(" (number)", " (숫자)") if kind == "number" else ""),
                value="", sizing_mode="stretch_width", stylesheets=css)
            for field, kind in ux.METADATA_OVERRIDE_FIELDS.items()
        }
        self.form = SubmitForm(
            {
                "source": pn.widgets.TextInput(
                    label=tr("Potential-response ASC file or folder (server-local)",
                             "Potential-response ASC 파일 또는 폴더 (서버 로컬)"),
                    value=default_source(), sizing_mode="stretch_width",
                    stylesheets=css),
                "window_low": pn.widgets.FloatInput(
                    label=tr("Observed window start (cm⁻¹)", "관측 창 시작 (cm⁻¹)"),
                    value=1700.0, stylesheets=css),
                "window_high": pn.widgets.FloatInput(
                    label=tr("Observed window end (cm⁻¹)", "관측 창 끝 (cm⁻¹)"),
                    value=2400.0, stylesheets=css),
                "settings_path": pn.widgets.TextInput(
                    label=tr("Optional · pre-bound settings JSON file path",
                             "선택 · 사전 바인딩 설정 JSON 파일 경로"), value="",
                    sizing_mode="stretch_width", stylesheets=css),
                "metadata_path": pn.widgets.TextInput(
                    label=tr("Optional · metadata override JSON file path",
                             "선택 · 메타데이터 override JSON 파일 경로"), value="",
                    sizing_mode="stretch_width", stylesheets=css),
                **metadata_widgets,
            },
            submit_label=tr("Apply potential-response source · window · metadata",
                            "Potential-response source·창·메타데이터 적용"),
            on_submit=self._on_form_submitted,
            stylesheets=css,
        )
        self.form.subscribe(self.render)

        self.load_button = pn.widgets.Button(
            label=tr("Load raw data (no candidate search)", "원자료 불러오기 (후보 탐색 없음)"),
            disabled=True, stylesheets=css,
            description=tr("Apply the source first.", "먼저 source를 적용하세요."))
        self.load_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.load_potential_response_records,
            tr("Load potential-response raw data", "Potential-response 원자료 불러오기")))
        self.experiment_select = pn.widgets.Select(
            label=tr("Choose experiment", "실험(experiment) 선택"), options={},
            sizing_mode="stretch_width",
            stylesheets=css)
        self.experiment_select.param.watch(lambda _e: self._sync_buttons(), "value")
        self.experiment_button = pn.widgets.Button(
            label=tr("Apply selected experiment", "선택한 실험 적용"), disabled=True,
            stylesheets=css,
            description=tr("Enabled after raw data are loaded and an experiment is chosen.",
                           "원자료를 불러온 뒤 실험을 고르면 활성화됩니다."))
        self.experiment_button.on_click(self._on_experiment)
        self.experiment_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.review_button = pn.widgets.Button(
            label=tr("Review raw data · candidates (no automatic fit)",
                     "원자료·후보 검토 (자동 피팅 없음)"),
            disabled=True, stylesheets=css,
            description=tr("Enabled once settings are applied and an experiment is chosen.",
                           "설정을 적용하고 실험을 선택해야 활성화됩니다."))
        self.review_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.review_potential_response,
            tr("Review potential-response raw data · candidates",
               "Potential-response 원자료·후보 검토")))
        self.review_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # -- raw review -------------------------------------------------
        self.record_select = pn.widgets.Select(
            label=tr("Observed raw spectrum", "관측 원 스펙트럼"), options={},
            sizing_mode="stretch_width",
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
        self.roles = {
            role: RoleRow(role, meaning, css) for role, meaning in ux.role_catalog()
        }
        self._role_order: tuple[str, ...] = ()
        self.custom_roles: list[CustomRoleRow] = []
        self.custom_role_layout = pn.Column(stylesheets=css)
        self.advanced_role_modes = pn.Column(stylesheets=css)
        self.advanced_role_rows = pn.Column(stylesheets=css)
        self.add_role_button = pn.widgets.Button(
            label=tr("Add role", "역할 추가"), stylesheets=css)
        self.add_role_button.on_click(lambda _event: self._add_custom_role())
        self.settings_controls = self._build_settings_controls(css)
        # A changed setting can lift or cause the apply refusal, so the role
        # check follows the settings too.
        for widget in self.settings_controls.values():
            widget.param.watch(lambda _event: self._render_role_check(), "value")
        self.settings_import_path = pn.widgets.TextInput(
            label=tr("Settings JSON file path (existing settings or form/v1)",
                     "설정 JSON 파일 경로 (기존 settings 또는 form/v1)"), value="",
            sizing_mode="stretch_width", stylesheets=css)

        self.apply_button = pn.widgets.Button(
            label=tr("Apply roles · settings (no re-review)", "역할·설정 적용 (재검토 없이)"),
            disabled=True, stylesheets=css,
            description=tr("Run the raw data · candidate review before applying roles.",
                           "역할 적용 전에 원자료·후보 검토를 먼저 실행하세요."))
        self.apply_button.on_click(self._on_apply_roles)
        self.hydrate_button = pn.widgets.Button(
            label=tr("Refill the form from applied settings", "적용된 설정으로 폼 다시 채우기"),
            disabled=True, stylesheets=css,
            description=tr("Enabled once settings have been applied.",
                           "적용된 설정이 있어야 활성화됩니다."))
        self.hydrate_button.on_click(lambda _e: self.state.execute(
            self._hydrate, tr("Fill the form from applied settings", "적용된 설정으로 폼 채우기"),
            background=False))
        self.import_button = pn.widgets.Button(
            label=tr("Apply settings file", "설정 파일 적용"), disabled=True, stylesheets=css,
            description=tr("Run the raw data · candidate review before applying roles.",
                           "역할 적용 전에 원자료·후보 검토를 먼저 실행하세요."))
        self.import_button.on_click(self._on_apply_json)
        self.apply_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.window_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # -- approval and run -------------------------------------------
        self.applied_table = pn.widgets.Tabulator(
            _frame((), APPLIED_COLUMNS), titles=applied_column_titles(),
            show_index=False, page_size=12, disabled=True,
            sizing_mode="stretch_width", stylesheets=css, visible=False)
        self.applied_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.form_download = pn.widgets.FileDownload(
            callback=self._form_json_bytes, filename="potential-response-form.json",
            label=tr("Download the applied form JSON (lossless)",
                     "현재 적용된 폼 JSON 내려받기 (손실 없음)"), disabled=True,
            stylesheets=css)
        self.settings_download = pn.widgets.FileDownload(
            callback=self._settings_json_bytes, filename="potential-response-settings.json",
            label=tr("Download settings JSON for the existing CLI · Tk",
                     "기존 CLI·Tk용 설정 JSON 내려받기"), disabled=True, stylesheets=css)
        self.template_download = pn.widgets.FileDownload(
            callback=lambda: _json_bytes(new_potential_response_form()),
            filename="potential-response-form-template.json",
            label=tr("Download a blank settings form (dataclass defaults)",
                     "빈 설정 양식 내려받기 (dataclass 기본값)"), stylesheets=css)
        self.approve_button = pn.widgets.Button(
            label=tr("Approve current source · review · roles/settings",
                     "현재 source·review·역할/설정 승인"), disabled=True,
            stylesheets=css,
            description=tr("Apply roles · settings before approving.",
                           "승인 전에 역할·설정을 적용하세요."))
        self.approve_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.approve_potential_response,
            tr("Approve potential-response", "Potential-response 승인"), background=False))
        self.approval_evidence = pn.pane.HTML(sizing_mode="stretch_width",
                                              stylesheets=css)
        self.run_button = pn.widgets.Button(
            label=tr("Run with approved settings", "승인된 설정으로 실행"),
            disabled=True, stylesheets=css,
            description=tr("Explicitly approve the current source · review · roles/settings "
                           "before running.",
                           "실행 전에 현재 source·review·역할/설정을 명시적으로 승인하세요."))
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
            label=tr("Prepare result review reference (no refit)",
                     "결과 검토 reference 준비 (no refit)"),
            disabled=True, stylesheets=css,
            description=tr("A current approved result is needed to prepare the reference.",
                           "현재 승인된 결과가 있어야 reference를 준비할 수 있습니다."))
        self.prepare_result_review_button.on_click(self._on_prepare_result_review)
        self.approve_result_review_button = pn.widgets.Button(
            label=tr("Approve current result and evidence review", "현재 결과·근거 검토 승인"),
            disabled=True, stylesheets=css,
            description=tr("Prepare the current result and evidence references first.",
                           "먼저 현재 결과와 근거 reference를 준비하세요."))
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
            label=tr("Figure type to prepare (explicit choice)", "준비할 그림 종류 (명시적 선택)"),
            options={
                figure_type_placeholder(): None,
                **{label: figure_id for figure_id, label in preparable_figures().items()},
            },
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_group_select = pn.widgets.Select(
            label=tr("Group ID (from the published result)", "그룹 ID (published result에서 선택)"),
            options={figure_group_placeholder(): None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_model_select = pn.widgets.Select(
            label=tr("Model ID (from the published result)", "모형 ID (published result에서 선택)"),
            options={figure_model_placeholder(): None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_record_select = pn.widgets.Select(
            label=tr("Record ID (from the published result)",
                     "record ID (published result에서 선택)"),
            options={figure_record_placeholder(): None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_records_select = pn.widgets.MultiChoice(
            label=tr("Records by potential (individual IDs · selection order kept)",
                     "전위별 records (개별 ID · 선택 순서 유지)"), options={}, value=[],
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_component_select = pn.widgets.Select(
            label=tr("Component role · candidate ID", "성분 role · candidate ID"),
            options={_component_placeholder(): None},
            value=None, sizing_mode="stretch_width", stylesheets=css)
        self.figure_type_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_group_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_model_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_record_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_records_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_component_select.param.watch(self._on_figure_scope_changed, "value")
        self.figure_width_preset = pn.widgets.Select(
            label=tr("Figure width preset (mm, optional)", "그림 폭 preset (mm, 선택 사항)"),
            options={"Custom": None, "85 mm": 85.0, "180 mm": 180.0},
            value=None, stylesheets=css)
        self.figure_width_preset.param.watch(self._on_figure_width_preset, "value")
        self.figure_width_input = pn.widgets.FloatInput(
            label=tr("Figure width (mm, required)", "그림 폭 (mm, 필수)"), value=None,
            start=0.0,
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_height_input = pn.widgets.FloatInput(
            label=tr("Figure height (mm, required)", "그림 높이 (mm, 필수)"), value=None,
            start=0.0,
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_dpi_input = pn.widgets.IntInput(
            label=tr("DPI (fixed)", "DPI (고정)"), value=600, disabled=True, start=600,
            end=600,
            stylesheets=css)
        self.figure_svg_checkbox = AccessibleCheckbox(
            label=tr("Add SVG companion (PDF · PNG always required)",
                     "SVG companion 추가 (PDF·PNG는 항상 필수)"), value=False,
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
            submit_label=tr("Prepare figure from the selected snapshot (no refit)",
                            "선택 snapshot 그림 준비 (no refit)"),
            on_submit=self._on_figure_submitted, stylesheets=css)
        self.prepare_figure_button = self.figure_form.submit_button
        self.figure_prepare_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        #: Step 6's three parts for the joint result, and the folded 6.1.
        self.save_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.approve_gate = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._editing_figure = False
        self.prepared_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.edit_figure_button = pn.widgets.Button(
            label=tr("Edit figure or size", "그림·크기 수정"), stylesheets=css)
        self.edit_figure_button.on_click(self._on_edit_figure)
        self.figure_inputs = pn.Column(sizing_mode="stretch_width", stylesheets=css)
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
            label=tr("Optional · run bootstrap validation", "선택 · bootstrap 검증 실행"),
            disabled=True, stylesheets=css,
            description=tr("Needs a positive replicate count and a model fitted in the "
                           "current result.",
                           "양의 replicate 수와 현재 결과에 적합된 모델이 필요합니다."))
        self.validate_button.on_click(self._on_validate)

        self.export_path = pn.widgets.TextInput(
            label=tr("New review package folder", "새 검토 패키지 폴더"),
            value=default_export_dir(),
            sizing_mode="stretch_width", stylesheets=css)
        self._ordinary_export_form = SubmitForm(
            {"destination": self.export_path},
            submit_label=tr("Save potential-response report (no refit)",
                            "Potential-response report 저장 (no refit)"),
            on_submit=lambda values: self.state.execute(
                lambda destination=str(values["destination"]).strip():
                    self.state.workflow.export_potential_response(destination),
                tr("Separate potential-response report export",
                   "별도 Potential-response report export")),
            stylesheets=css)
        self.export_button = self._ordinary_export_form.submit_button
        self.figure_approval_form = SubmitForm(
            {"destination": self.export_path},
            submit_label=tr("Approve figure · CSV · new folder (final approval)",
                            "그림·CSV·새 폴더 최종 승인"),
            on_submit=self._on_approve_figure, stylesheets=css)
        self.approve_figure_button = self.figure_approval_form.submit_button
        self.reviewed_export_button = pn.widgets.Button(
            label=tr("Save approved PDF · PNG · CSV package", "승인한 PDF·PNG·CSV 패키지 저장"),
            disabled=True, stylesheets=css)
        self.reviewed_export_button.on_click(self._on_reviewed_export)
        self.reviewed_export_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        self.data_download = pn.widgets.FileDownload(
            label=tr("Check the figure's exact CSV", "그림의 정확한 CSV 확인"),
            filename="plotted-data.csv",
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
        # Model IDs only: the core catalogue describes each model by its CC
        # terms, which the Panel does not offer.
        labels = {str(model): str(model) for model in defaults["models"]}
        number = lambda key, label, **kw: pn.widgets.FloatInput(  # noqa: E731
            label=label, value=float(values[key]), stylesheets=css, **kw)
        integer = lambda key, label, **kw: pn.widgets.IntInput(  # noqa: E731
            label=label, value=int(values[key]), stylesheets=css, **kw)
        return {
            "models": pn.widgets.MultiChoice(
                label=tr("Models to compare (default: all)", "비교할 모형 (기본 전체)"),
                options=labels,
                value=[model for model in values["models"]],
                sizing_mode="stretch_width", stylesheets=css),
            "background": pn.widgets.Select(
                label=tr("Background model", "배경 모형"), options=list(ux.BACKGROUND_MODES),
                value=values["background"], stylesheets=css),
            "knot_spacing_cm1": number(
                "knot_spacing_cm1", tr("Knot spacing (cm⁻¹)", "knot 간격 (cm⁻¹)")),
            "baseline_penalty": number("baseline_penalty", "baseline curvature penalty"),
            "noise_model": pn.widgets.Select(
                label=tr("Noise model", "잡음 모형"), options=list(ux.NOISE_MODELS),
                value=values["noise_model"], stylesheets=css),
            "starts": integer(
                "starts", tr("Optimizer start count (starts)", "optimizer 시작점 수 (starts)"),
                start=1, step=1),
            "max_nfev": integer(
                "max_nfev", tr("Evaluation limit (max_nfev)", "평가 한도 (max_nfev)"),
                start=1, step=1),
            "seed": integer("seed", "seed", start=0, step=1),
            "noise_max_iterations": integer(
                "noise_max_iterations", tr("Noise iteration limit", "잡음 반복 한도"),
                start=1, step=1),
            "noise_tolerance": number(
                "noise_tolerance", tr("Noise convergence tolerance", "잡음 수렴 허용오차")),
            "minimum_points": integer(
                "minimum_points", tr("Minimum observed points", "최소 관측점 수"),
                start=1, step=1),
            "eta": number("eta", "eta"),
            "fit_eta": AccessibleCheckbox(label="fit_eta", value=bool(values["fit_eta"]),
                                           stylesheets=css),
            "asymmetry": number("asymmetry", "asymmetry"),
            "fit_asymmetry": AccessibleCheckbox(
                label="fit_asymmetry", value=bool(values["fit_asymmetry"]), stylesheets=css),
            "u0": pn.widgets.TextInput(label=tr("u0 (V, blank for none)", "u0 (V, 비우면 없음)"),
                                       value=values["u0"], stylesheets=css),
            "reference_record_id": pn.widgets.TextInput(
                label=tr("reference_record_id (blank for none)",
                         "reference_record_id (비우면 없음)"),
                value=values["reference_record_id"], stylesheets=css),
        }

    def _settings_values(self, window_cm1: Any) -> dict[str, Any]:
        controls = self.settings_controls
        values = {key: controls[key].value for key in ux.WIDGET_OWNED_SETTINGS}
        values["models"] = list(controls["models"].value)
        values["cc_window_low"], values["cc_window_high"] = self._cc_window(window_cm1)
        values["u0"] = controls["u0"].value
        values["reference_record_id"] = controls["reference_record_id"].value
        return values

    def _cc_window(self, window_cm1: Any) -> tuple[float, float]:
        """The ``cc_window_cm1`` submitted with the form; the Panel has no control for it.

        Settings already applied on this same observed window keep theirs, so an
        imported file's value survives a re-apply. Otherwise it is the observed
        window itself: every role band already lies inside that, so the core's
        "CC window inside the observed window" rule always holds.
        """
        low, high = (float(value) for value in window_cm1)
        applied = self.state.workflow.potential_settings
        if applied is not None and tuple(map(float, applied.window_cm1)) == (low, high):
            applied_low, applied_high = applied.cc_window_cm1
            return float(applied_low), float(applied_high)
        return low, high

    def _hydrate(self) -> None:
        """Rebuild the guided controls from the applied settings, explicitly."""
        settings = self.state.workflow.potential_settings
        if settings is None:
            raise ValueError(tr("No settings have been applied.", "적용된 설정이 없습니다."))
        values = ux.settings_form_values(settings)
        controls = self.settings_controls
        for key in ux.WIDGET_OWNED_SETTINGS:
            if key == "models":
                controls[key].value = list(values[key])
            else:
                controls[key].value = values[key]
        for key in ("u0", "reference_record_id"):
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
        self.custom_roles.clear()
        self.custom_role_layout.objects = []
        for band in state["extras"]:
            row = self._add_custom_role()
            row.hydrate_band(band)

    def shown_guided_roles(self) -> dict[str, RoleRow]:
        """Catalogue rows the Panel shows: the CC triplet rows stay hidden.

        They remain in ``roles`` so an imported file's CC bands still hydrate
        and survive a re-apply instead of being dropped silently.
        """
        return {role: row for role, row in self.roles.items() if role not in ux.CC_ROLES}

    def _add_custom_role(self) -> CustomRoleRow:
        css = [theme.component_css()]
        row = CustomRoleRow(css)
        row.set_candidates(ux.candidate_choice_labels(self._candidate_rows))
        self.custom_roles.append(row)
        layout = row.basic_layout(css, getattr(self, "advanced_control_factory", None))
        self.custom_role_layout.append(layout)
        factory = getattr(self, "advanced_row_factory", None)
        row._advanced_layout = factory(row) if factory else row.advanced_layout(css)
        self.custom_role_layout.append(row._advanced_layout)
        row.remove_button.on_click(lambda _event: self._remove_custom_role(row, layout))
        return row

    def _remove_custom_role(self, row: CustomRoleRow, layout: pn.Column) -> None:
        self.custom_roles.remove(row)
        self.custom_role_layout.remove(layout)
        self.custom_role_layout.remove(row._advanced_layout)
        self._role_order = ()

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
                raise ValueError(tr(
                    "Use either the guided metadata inputs or a JSON file, not both.",
                    "메타데이터는 안내 입력과 JSON 파일 중 하나만 사용하세요. 둘 다 유지할 수 없습니다."))
            source = str(values["source"]).strip()
            if not source:
                raise ValueError(tr("Enter the potential-response source path.",
                                    "Potential-response source 경로를 입력하세요."))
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
            tr("Choose potential-response experiment", "Potential-response 실험 선택"),
            background=False)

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
        extras = tuple(row.payload(self._candidate_bounds)
                       for row in self.custom_roles if row.use.value)
        rows = ux.assemble_band_rows(guided, extras, self._role_order)
        if not rows:
            raise ValueError(tr("Select at least one role or enter an additional role row.",
                                "역할을 최소 하나 선택하거나 추가 역할 행을 입력하세요."))
        return rows

    def _build_settings(self) -> Any:
        """The settings "Apply" would submit, validated by the core parsers.

        Pure: the role check calls it to show, before the click, exactly the
        refusal the apply would raise.
        """
        workflow = self.state.workflow
        review = workflow.potential_review
        window = review.get("window_cm1")
        settings_payload = ux.settings_payload_from_values(
            self._settings_values(window), retained=workflow.potential_settings,
            window_cm1=window)
        payload = ux.band_rows_to_form(
            settings_payload, self._role_rows(), schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
        return parse_potential_response_form(
            payload, review_input_sha256=self._review_hash())

    def _on_apply_roles(self, _event: Any) -> None:
        if self.apply_blocked_reason() is not None:
            return
        workflow = self.state.workflow

        def action() -> None:
            workflow.apply_reviewed_potential_response_settings(self._build_settings())

        self.state.execute(action, tr("Apply roles · settings", "역할·설정 적용"),
                           background=False)

    def _on_apply_json(self, _event: Any) -> None:
        if self.apply_blocked_reason() is not None:
            return

        def action() -> None:
            path = str(self.settings_import_path.value).strip()
            if not path:
                raise ValueError(tr("Enter the path of the settings file to import.",
                                    "가져올 설정 파일 경로를 입력하세요."))
            text = Path(path).read_bytes().decode("utf-8")
            settings = ux.parse_settings_import(text, review_input_sha256=self._review_hash())
            self.state.workflow.apply_reviewed_potential_response_settings(settings)
            # Imported values become the guided form, so a later re-apply
            # cannot silently fall back to defaults.
            self._hydrate()

        self.state.execute(action, tr("Apply settings JSON", "설정 JSON 적용"),
                           background=False)

    def _on_joint(self, _event: Any) -> None:
        workflow = self.state.workflow
        if workflow.busy or not self._resolved_a():
            self.state.notice = tr("Confirm the A model and run the final analysis first.",
                                   "먼저 A 모델을 확정하고 최종 결과를 실행하세요.")
            self.state.refresh(force=True)
            return
        self.state.execute(workflow.initialize_joint_from_confirmed_a,
                           tr("Review C raw data with the confirmed A regions",
                              "A 확정 영역으로 C 원자료 검토"))

    def _on_run(self, _event: Any) -> None:
        reason = self.run_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(self.state.workflow.run_approved_potential_response,
                           tr("Potential-response observed profile fit",
                              "Potential-response 관측 profile 피팅"))

    def _on_prepare_result_review(self, _event: Any) -> None:
        reason = self.prepare_result_review_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(
            self.state.workflow.prepare_potential_result_review,
            tr("Prepare potential-response result review reference",
               "Potential-response 결과 검토 reference 준비"),
        )

    def _on_approve_result_review(self, _event: Any) -> None:
        reason = self.approve_result_review_blocked_reason()
        if reason is not None:
            self.state.notice = reason
            self.state.refresh(force=True)
            return
        self.state.execute(
            self.state.workflow.approve_potential_result_review,
            tr("Approve potential-response result review", "Potential-response 결과 검토 승인"),
            background=False,
            defer=True,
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
        if self.figure_type_select.value not in preparable_figures():
            group_options: dict[str, str | None] = {figure_group_placeholder(): None}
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
        component_options = {_component_placeholder(): None}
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
        reason = tr(f"Enter a positive finite value for {label}.",
                    f"{label}을(를) 양의 수로 명시하세요 (positive finite value required).")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return reason
        if not math.isfinite(float(value)) or float(value) <= 0:
            return reason
        return None

    def prepare_figure_blocked_reason(self) -> str | None:
        """Return the first missing authority for reviewed preparation."""
        workflow = self.state.workflow
        if workflow.busy:
            return tr("The selected figure cannot be prepared while busy.",
                      "계산 중에는 선택 그림을 준비할 수 없습니다.")
        if workflow.potential_form_blocked:
            return tr("A settings change discarded the evidence. Submit the settings again.",
                      "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
        if not workflow.potential_approved:
            return tr("Approve the current source · review · roles/settings first "
                      "(current approval required).",
                      "현재 source·review·역할/설정을 먼저 승인하세요 (current approval required).")
        result = workflow.potential_result
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        receipt = workflow.potential_result_review
        if result is None:
            return tr("Run the result with the approved settings first.",
                      "먼저 승인된 설정으로 결과를 실행하세요.")
        if result_ref is None or evidence_ref is None or receipt is None:
            return tr("Prepare the current result and evidence references and approve "
                      "Stage 2 first.",
                      "먼저 현재 결과·근거 reference를 준비하고 Stage 2를 승인하세요.")
        if (
            getattr(receipt, "result_sha256", None) != getattr(result_ref, "sha256", None)
            or getattr(receipt, "evidence_sha256", None)
            != getattr(evidence_ref, "sha256", None)
        ):
            return tr("The Stage 2 receipt does not match the current published "
                      "result/evidence.",
                      "Stage 2 receipt가 현재 published result/evidence와 다릅니다.")
        if workflow.potential_settings is None or workflow.potential_review is None:
            return tr("The currently submitted source · review · settings are required.",
                      "현재 제출된 source·review·설정이 필요합니다.")
        receipt_identity = getattr(receipt, "pre_run_approval_identity", None)
        if not isinstance(receipt_identity, str) or not receipt_identity.strip():
            return tr("No pre-run approval is bound to the current result.",
                      "현재 결과에 bound 된 pre-run approval이 없습니다.")
        if self.figure_type_select.value not in preparable_figures():
            return tr("Explicitly choose the figure type to prepare.",
                      "준비할 그림 종류를 명시적으로 선택하세요.")
        scope_values = (self.figure_group_select.value, self.figure_model_select.value)
        if any(not isinstance(value, str) or not value.strip() for value in scope_values):
            return tr("Explicitly choose the group and model IDs.",
                      "group·model ID를 명시적으로 선택하세요.")
        payload = self._figure_payload()
        group_options = _figure_group_options(payload)
        model_options = _figure_model_options(payload, scope_values[0])
        record_options = _figure_record_options(
            payload, scope_values[0], scope_values[1])
        if (
            scope_values[0] not in group_options.values()
            or scope_values[1] not in model_options.values()
        ):
            return tr("The selected group · model is not in the current published "
                      "result scope.",
                      "선택한 group·model이 현재 published result scope에 없습니다.")
        multiple = self.figure_type_select.value in {"voltage_trajectories", "component_metrics"}
        records = (
            self.figure_records_select.value if multiple
            else [self.figure_record_select.value]
        )
        if not records or any(
            value is None or value not in record_options.values() for value in records
        ):
            return tr("Explicitly choose record IDs from the current model.",
                      "현재 model의 record ID를 명시적으로 선택하세요.")
        if (
            multiple or self.figure_type_select.value == "area_widths"
        ) and self.figure_component_select.value is None:
            return tr("Choose the component role and candidate ID.",
                      "성분 role과 candidate ID를 선택하세요.")
        for value, label in (
            (self.figure_width_input.value, tr("the figure width", "width (그림 폭)")),
            (self.figure_height_input.value, tr("the figure height", "height (그림 높이)")),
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

    def _on_edit_figure(self, _event: Any) -> None:
        """Reopen the prepared joint figure's inputs. Presentation only."""
        self._editing_figure = True
        self._render_save_parts()

    def _on_figure_submitted(self, values: dict[str, Any]) -> None:
        self._editing_figure = False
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
            self.state.notice = tr(
                "Prepare the figure · CSV for the current selection and size first.",
                "현재 선택과 크기의 그림·CSV를 먼저 준비하세요.")
            self.state.refresh(force=True)
            return
        destination = str(values["destination"])
        self.state.execute(
            lambda: self.state.workflow.approve_potential_figure_review(destination),
            tr("Final approval of C figure · data · destination",
               "C 그림·데이터·목적지 최종 승인"), background=False, defer=True)

    def _on_reviewed_export(self, _event: Any) -> None:
        receipt = self.state.workflow.potential_figure_review
        if (
            receipt is None or self.figure_approval_form.value is None
            or not self._prepared_matches_submission()
        ):
            self.state.notice = tr(
                "Give final approval to the current figure · CSV and the new output folder.",
                "현재 그림·CSV와 새 저장 폴더를 최종 승인하세요.")
            self.state.refresh(force=True)
            return
        destination = receipt.destination
        self.state.execute(
            lambda: self.state.workflow.export_reviewed_potential_package(destination),
            tr("Save approved C package", "승인한 C 패키지 저장"))

    def _prepared_data_bytes(self) -> io.BytesIO:
        data = self.state.workflow.potential_prepared_data
        if data is None:
            raise ValueError(tr("Prepare the current figure · CSV first.",
                                "현재 그림·CSV를 먼저 준비하세요."))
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
            tr("Prepare the selected figure · CSV and check what the raw data, status "
               "and uncertainty mean.",
               "선택한 그림·CSV를 준비하고 원자료·상태·불확실성 의미를 확인하세요.")
            if not current else
            tr("After checking the figure and CSV, give final approval to a new output "
               "folder outside the input folder.",
               "그림과 CSV를 확인한 뒤 입력 폴더 밖의 새 저장 폴더를 최종 승인하세요.")
            if workflow.potential_figure_review is None else
            tr("Only the approved bytes are saved. No refit, re-rendering or overwriting.",
               "승인된 바이트만 저장합니다. 재피팅·재렌더링·덮어쓰기는 없습니다.")
        )
        self.reviewed_export_reason.object = f'<p class="sers-muted-note">{escape(reason)}</p>'
        self._render_save_parts()

    def save_substeps(self) -> list[dict[str, Any]]:
        """Step 6's three parts for the joint result, from published state only."""
        workflow = self.state.workflow
        current = self._prepared_matches_submission()
        approved = (current and workflow.potential_figure_review is not None
                    and self.figure_approval_form.value is not None)
        return progress_items([
            ("6.1", tr("Prepare figure and CSV", "그림·CSV 준비"), current, ""),
            ("6.2", tr("Final approval with a new folder", "새 폴더와 함께 최종 승인"),
             approved, ""),
            ("6.3", tr("Save the approved package", "승인한 패키지 저장"),
             approved and workflow.potential_reviewed_export is not None, ""),
        ])

    def _render_save_parts(self) -> None:
        workflow = self.state.workflow
        items = self.save_substeps()
        self.save_progress.object = substeps_html(
            items, tr("Step 6 progress · joint fit", "6단계 진행 · 결합 피팅"))
        now = next((item["number"] for item in items if item["status"] == "current"), None)
        reviewed = workflow.potential_result_review is not None
        for button, part in ((self.prepare_figure_button, "6.1"),
                             (self.approve_figure_button, "6.2"),
                             (self.reviewed_export_button, "6.3")):
            button.color = "primary" if reviewed and now == part else "default"
        prepared = workflow.potential_prepared_figure
        current = self._prepared_matches_submission()
        folded = current and not self._editing_figure and prepared is not None
        self.figure_inputs.visible = not folded
        self.prepared_summary.visible = folded
        self.edit_figure_button.visible = folded
        if folded:
            selection, page = prepared.selection, prepared.spec.page
            families = preparable_figures()
            records = len(selection.record_ids) or (1 if selection.record_id else 0)
            line = " · ".join(part for part in (
                families.get(selection.figure_id, selection.figure_id),
                selection.model_id,
                selection.component_role or "",
                tr(count_noun(records, "record"), f"기록 {records}개") if records else "",
                f"{page.width_mm:g} × {page.height_mm:g} mm",
            ) if part)
            formats = tuple(page.formats)
            files = " + ".join(
                [*(["PDF"] if "pdf" in formats else []),
                 *(["600 dpi PNG"] if "png" in formats else []),
                 *(["SVG"] if "svg" in formats else []),
                 tr("the figure's exact CSV", "그림에 쓰인 정확한 CSV")])
            self.prepared_summary.object = (
                f'<p class="sers-gate-note"><b>{escape(line)}</b></p>'
                f'<p class="sers-muted-note">{escape(files)} · '
                f'{escape(tr("no refit", "재피팅 없음"))}</p>'
            )
        else:
            self.prepared_summary.object = ""
        self.approve_gate.object = (
            "" if not self.approve_figure_button.disabled else
            f'<p class="sers-gate-note">{escape(tr("Prepare the figure and CSV first (6.1).", "그림·CSV를 먼저 준비하세요 (6.1)."))}</p>'
        )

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
            raise ValueError(tr("No settings have been applied.", "적용된 설정이 없습니다."))
        return _json_bytes(potential_response_form_from_settings(settings))

    def _settings_json_bytes(self) -> io.BytesIO:
        settings = self.state.workflow.potential_settings
        if settings is None:
            raise ValueError(tr("No settings have been applied.", "적용된 설정이 없습니다."))
        return _json_bytes(settings.to_dict())

    # -- gates ---------------------------------------------------------

    def load_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return tr("Data can be loaded once the calculation finishes.",
                      "계산이 끝난 뒤 불러올 수 있습니다.")
        if workflow.potential_form_blocked:
            return tr("Settings changed during the calculation, so the evidence was "
                      "discarded. Submit the settings again.",
                      "계산 중 설정이 바뀌어 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
        if not workflow.potential_source:
            return tr("Apply the source first.", "먼저 source를 적용하세요.")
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
            return tr("The result review reference cannot be prepared while busy.",
                      "계산 중에는 결과 검토 reference를 준비할 수 없습니다.")
        if workflow.potential_form_blocked:
            return tr("A settings change discarded the evidence. Submit the settings again.",
                      "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
        if not workflow.potential_approved:
            return tr("Approve the current source · review · roles/settings first.",
                      "현재 source·review·역할/설정을 먼저 승인하세요.")
        if workflow.potential_result is None:
            return tr("Run the result with the approved settings first.",
                      "먼저 승인된 설정으로 결과를 실행하세요.")
        return None

    def approve_result_review_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        reason = self.prepare_result_review_blocked_reason()
        if reason is not None:
            return reason
        if workflow.potential_result_ref is None or workflow.potential_evidence_ref is None:
            return tr("Prepare the result/evidence references for the current result first.",
                      "먼저 현재 결과의 result/evidence reference를 준비하세요.")
        return None

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        self._render_summary()
        self.cn_local.update(
            {"current": self.state.workflow.result} if self._resolved_a() else {},
            labels={"current": tr("Current fitted dataset", "현재 피팅 자료")},
            busy=self.state.workflow.busy,
        )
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
        # The role check ends by redrawing the joint progress and emphasis.
        self._render_role_check()
        if self._save_lane is not None:
            self._save_lane.visible = (
                self.state.workflow.potential_result is not None
                and bool(self.state.workflow.joint_role_proposals)
            )
        if self._joint_lane is not None:
            self._joint_lane.visible = bool(self.state.workflow.joint_role_proposals)

    def joint_gate_text(self) -> str:
        """Why the joint fit cannot start, or what to do with it, in words."""
        workflow = self.state.workflow
        if workflow.joint_role_proposals:
            return tr("Started from the confirmed regions. Work through the parts below.",
                      "확정한 영역으로 시작했습니다. 아래 순서대로 진행하세요.")
        if workflow.busy:
            return tr("Available after the running operation finishes.",
                      "진행 중인 작업이 끝나면 시작할 수 있습니다.")
        if not self._resolved_a():
            return tr("Available after the final analysis in step 4.",
                      "4단계 최종 분석을 마치면 시작할 수 있습니다.")
        return tr("Optional. If the summary above is all you need, continue to step 6.",
                  "선택 사항입니다. 위 요약만 필요하면 6단계로 넘어가세요.")

    def joint_substeps(self) -> list[dict[str, Any]]:
        """The joint fit's five parts and their state, from published state only."""
        workflow = self.state.workflow
        used = sum(1 for row in self.joint_roles.values() if row.use.value)
        missing = self._role_issue_count
        settings = workflow.potential_settings is not None
        return progress_items([
            ("5.1", tr("Review raw data and candidates", "원자료·후보 검토"),
             workflow.potential_review is not None, ""),
            ("5.2", tr("Confirm roles and apply settings", "역할 확인·설정 적용"), settings,
             tr(f"{used - missing} of {used} roles complete",
                f"역할 {used - missing}/{used} 완료")
             if used and not settings else ""),
            ("5.3", tr("Approve the inputs", "입력 승인"), bool(workflow.potential_approved), ""),
            ("5.4", tr("Run the joint fit", "결합 피팅 실행"),
             workflow.potential_result is not None, ""),
            ("5.5", tr("Approve result and evidence review", "결과·근거 검토 승인"),
             workflow.potential_result_review is not None, ""),
        ])

    def _render_joint_progress(self) -> None:
        """The strip, and the one button that is the next action, in primary."""
        workflow = self.state.workflow
        if not workflow.joint_role_proposals:
            self.joint_progress.object = ""
            return
        items = self.joint_substeps()
        self.joint_progress.object = substeps_html(
            items, tr("Joint fit progress", "결합 피팅 진행"))
        current = next((item["number"] for item in items if item["status"] == "current"),
                       None)
        prepared = (workflow.potential_result_ref is not None
                    and workflow.potential_evidence_ref is not None)
        emphasis = {
            self.apply_button: current == "5.2",
            self.approve_button: current == "5.3",
            self.run_button: current == "5.4",
            self.prepare_result_review_button: current == "5.5" and not prepared,
            self.approve_result_review_button: current == "5.5" and prepared,
        }
        for button, primary in emphasis.items():
            button.color = "primary" if primary else "default"

    def _role_issues(self) -> tuple[list[str], str | None, Any]:
        """Per-role problems, the settings-level refusal, and the built settings."""
        issues = []
        used = [(role, row) for role, row in self.joint_roles.items() if row.use.value]
        for role, row in used:
            name = self._joint_role_names.get(role, role)
            # The two fields a reviewer always types are named together; any
            # other refusal is the core's own, from the same payload builder.
            missing = []
            if not str(row.confirmed_by.value).strip():
                missing.append(tr("enter the reviewer", "검토자를 입력하세요"))
            if (str(row.origin.value).strip().casefold() == "manual"
                    and not str(row.rationale.value).strip()):
                missing.append(tr("enter a rationale (manual role)",
                                  "근거를 입력하세요 (수동 역할)"))
            if missing:
                issue = tr("; ", ", ").join(missing) + "."
            else:
                try:
                    row.payload(self._candidate_bounds)
                    issue = None
                except (TypeError, ValueError) as error:
                    text = str(error)
                    issue = text[len(role) + 2:] if text.startswith(f"{role}: ") else text
            if issue:
                issues.append(f"{name} — {issue}")
        if issues or not used or self.state.workflow.potential_review is None:
            return issues, None, None
        try:
            built = self._build_settings()
        except (TypeError, ValueError, KeyError) as error:
            return issues, str(error), None
        return issues, None, built

    def _render_role_check(self) -> None:
        if not self.state.workflow.joint_role_proposals:
            self.role_check.object = ""
            self._role_issue_count = 0
            self._render_joint_progress()
            return
        used = sum(1 for row in self.joint_roles.values() if row.use.value)
        issues, settings_issue, built = self._role_issues()
        self._role_issue_count = len(issues)
        applied = self.state.workflow.potential_settings
        if not used:
            ready, lead, items = False, tr("Include at least one role in the joint fit.",
                                           "결합 피팅에 포함할 역할을 하나 이상 고르세요."), []
        elif issues:
            ready = False
            lead = tr(f"Roles complete: {used - len(issues)} of {used}. Before applying:",
                      f"완료한 역할 {used - len(issues)}/{used}. 적용 전에:")
            items = issues
        elif settings_issue:
            ready, lead, items = False, tr("All roles are complete. One setting stops the apply:",
                                           "역할은 모두 완료했습니다. 적용을 막는 설정:"), [settings_issue]
        # The same comparison the workflow makes before replacing settings.
        elif applied is not None and built.to_dict() == applied.to_dict():
            ready, items = True, []
            lead = tr(f"Applied: these {used} roles and the settings are the current ones.",
                      f"적용됨: 이 역할 {used}개와 설정이 현재 값입니다.")
        elif applied is not None:
            ready, items = False, []
            lead = tr("Changed since the last apply. Apply again to use these values; "
                      "that clears the input approval and any joint result.",
                      "마지막 적용 이후 바뀌었습니다. 이 값을 쓰려면 다시 적용하세요. "
                      "입력 승인과 결합 결과는 해제됩니다.")
        else:
            ready = True
            lead = tr(f"All {used} roles are complete. Apply them together with the settings.",
                      f"역할 {used}개를 모두 완료했습니다. 설정과 함께 적용하세요.")
            items = []
        self.role_check.object = (
            f'<div class="sers-checklist" role="status" data-ready="{str(ready).lower()}">'
            f'<p>{escape(lead)}</p>'
            + ("<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"
               if items else "")
            + "</div>"
        )
        self._render_joint_progress()

    def _region_names(self, rows: Any) -> dict[str, str]:
        result = self.state.workflow.result
        ordered = [
            item.region.region_id
            for item in (getattr(result, "region_results", ()) if self._resolved_a() else ())
        ]
        return region_names([*ordered, *(row.region_id for row in rows)])

    def _resolved_a(self) -> bool:
        result = self.state.workflow.result
        return result is not None and result.plan is not None and result.draft is None

    def _render_summary(self) -> None:
        workflow = self.state.workflow
        rows = workflow.potential_summary_rows if self._resolved_a() else ()
        records = workflow.result.raw_records if self._resolved_a() else ()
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
        regions = {_region_placeholder(): None}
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

    def _render_convergence(self, region_label: Mapping[str, str]) -> None:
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

    def render_summary_plot(self) -> None:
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
        if not self._resolved_a() or region_id is None:
            return
        from sers_core.plotting import MATPLOTLIB_LOCK, _result_intensity_units
        from sers_core.reviewed_a_publication import (
            AFigureSelection, _render_figure, _resolved_rows, _selected_center_quantification,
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

    def _render_summary_spot_mean(self) -> None:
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
            MATPLOTLIB_LOCK, build_spot_mean_voltage_fit_figure, headless_figures,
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

    def _render_joint_roles(self) -> None:
        proposals = self.state.workflow.joint_role_proposals
        if proposals == self._joint_proposals_key:
            return
        self._joint_proposals_key = proposals
        self.joint_roles = {}
        self._joint_role_names = {}
        css = [theme.component_css()]
        groups = []
        labels = ux.candidate_choice_labels(self._candidate_rows)
        names = self._region_names(())
        for group in proposals:
            region = names.get(group.region_id, group.region_label)
            cards = []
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
                title = tr(f"{region} · Component {proposal.component_index + 1}",
                           f"{region} · 성분 {proposal.component_index + 1}")
                self._joint_role_names[proposal.role] = title
                cards.append(row.joint_layout(css, title))
                for widget in row.fields():
                    widget.param.watch(lambda _event: self._render_role_check(), "value")
            low, high = group.bounds_cm1
            count = len(group.rows)
            groups.append(pn.Column(
                pn.pane.HTML(
                    f'<h5 class="sers-heading">{escape(region)} · {low:g}–{high:g} cm⁻¹ · '
                    + escape(tr(f"{count} component{'' if count == 1 else 's'}",
                                f"성분 {count}개"))
                    + '</h5>', stylesheets=css),
                *cards, stylesheets=css, sizing_mode="stretch_width"))
        # The joint roles are the step's own decision, so they sit in the lane;
        # only how centre and width follow potential stays under Advanced.
        self.joint_groups.objects = groups
        factory = getattr(self, "advanced_row_factory", None)
        if factory:
            self.advanced_role_rows.objects = [] if proposals else [
                row.basic_layout(css, getattr(self, "advanced_control_factory", None))
                for row in self.shown_guided_roles().values()
            ]
        self.advanced_role_modes.objects = [
            factory(row) if factory else row.advanced_layout(css)
            for row in (self.joint_roles.values() if proposals
                        else self.shown_guided_roles().values())
        ]
        self._render_role_check()

    def _sync_figure_button(self) -> None:
        reason = self.prepare_figure_blocked_reason()
        self.prepare_figure_button.disabled = reason is not None
        self.prepare_figure_button.description = (
            reason
            or tr("Starts no-refit preparation from the current Stage 2 receipt and the "
                  "explicit scope · geometry.",
                  "현재 Stage 2 receipt와 명시적 scope·geometry에서 no-refit 준비를 시작합니다.")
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
            tr("Choose an experiment.", "실험을 고르세요.")
            if self.experiment_select.value is None else None)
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
            prepare_reason or tr("Prepares the reference from the current approved result. "
                                 "No refit.",
                                 "현재 승인된 결과에서 reference를 준비합니다. no refit."))
        approve_result_reason = self.approve_result_review_blocked_reason()
        self.approve_result_review_button.disabled = approve_result_reason is not None
        self.approve_result_review_button.description = (
            approve_result_reason
            or tr("Approves the review of the current published result/evidence pair.",
                  "현재 published result/evidence pair를 검토 승인합니다."))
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
            '<div class="sers-error" role="alert">'
            + tr("Several experiments are mixed. Explicitly choose one before the "
                 "candidate review.",
                 "여러 실험이 섞여 있습니다. 후보 검토 전에 하나를 명시적으로 선택하세요.")
            + "</div>" if mixed else ""
        )
        window = workflow.potential_window_cm1
        none = tr("none", "없음")
        source = escape(workflow.potential_source or none)
        experiment = escape(workflow.potential_experiment_id or none)
        count = len(workflow.potential_records)
        self.intake_evidence.object = (
            '<p class="sers-muted-note">'
            + tr(f"{count_noun(count, 'raw record')} · observed window "
                 f"{window[0]:g}–{window[1]:g} cm⁻¹",
                 f"원자료 기록 {count}개 · 관측 창 {window[0]:g}–{window[1]:g} cm⁻¹")
            + '</p><details><summary>' + escape(tr("Details · source and experiment",
                                                   "상세 · source와 실험"))
            + '</summary><p class="sers-evidence">'
            + tr(f"source: {source} · selected experiment {experiment}",
                 f"source: {source} · 선택 실험 {experiment}")
            + "</p></details>"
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
                  else tr("No candidate review yet.", "후보 review가 아직 없습니다."))
        self.review_evidence.object = f'<p class="sers-evidence">{digest}</p>'
        warnings = tuple(workflow.potential_warnings)
        if warnings:
            folded = ux.warning_digest(warnings)
            detail = ""
            if folded["abbreviated"]:
                detail = (
                    "<details><summary>"
                    + tr(f"Details · {folded['count']} review warnings",
                         f"검토 경고 상세 {folded['count']}건")
                    + "</summary>"
                    f"<pre class=\"sers-evidence\">{escape(chr(10).join(warnings))}</pre>"
                    "</details>"
                )
            self.review_warnings.object = (
                '<div class="sers-error" role="alert">'
                + tr(f'{folded["count"]} raw data review warnings '
                     "(including exclusions · OCV · duplicates)\n",
                     f'원자료 검토 경고 {folded["count"]}건 '
                     "(제외·OCV·중복 포함)\n")
                + "\n".join(escape(line) for line in folded["headlines"]) + "</div>" + detail
            )
        else:
            self.review_warnings.object = ""
        self.render_preview()

    def render_preview(self) -> None:
        workflow = self.state.workflow
        if workflow.busy:
            self.preview.object = (
                '<p class="sers-muted-note">'
                + tr("The observed spectrum preview pauses while busy.",
                     "계산 중에는 관측 스펙트럼 미리보기를 잠시 쉽니다.")
                + '</p>')
            return
        index = self.record_select.value
        records = workflow.potential_records
        if index is None or not (0 <= index < len(records)):
            self.preview.object = (
                '<p class="sers-muted-note">'
                + tr("The observed spectrum appears first once raw data are loaded.",
                     "원자료를 불러오면 관측 스펙트럼이 먼저 표시됩니다.")
                + '</p>')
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
            f'alt="{escape(tr("Observed raw spectrum and review window", "관측 원 스펙트럼과 검토 창"))}" '
            'style="width:100%;height:auto;">'
        )

    def _render_roles(self) -> None:
        review = self.state.workflow.potential_review
        window = review.get("window_cm1") if review else None
        self.window_evidence.object = (
            '<p class="sers-muted-note">'
            + tr("Observed window: ", "관측 창: ")
            + (f"{window[0]:g}–{window[1]:g} cm⁻¹" if window else tr("no review", "review 없음"))
            + '</p><details><summary>' + escape(tr("Details · review identity",
                                                   "상세 · 검토 식별값"))
            + f'</summary><pre class="sers-evidence">review_input_sha256: '
            f'{escape(str(self._review_hash()))}</pre></details>'
        )

    def _render_approval(self) -> None:
        workflow = self.state.workflow
        settings = workflow.potential_settings
        # cc_window_cm1 has no Panel control (it follows the observed window),
        # so its row stays in the downloaded settings, not on screen.
        rows = tuple(row for row in ux.applied_settings_rows(settings)
                     if row["항목"] != "cc_window_cm1")
        self.applied_table.value = _frame(rows, APPLIED_COLUMNS)
        self.applied_table.visible = bool(rows)
        if getattr(self, "applied_fold", None) is not None:
            self.applied_fold.visible = bool(rows)
        self.applied_note.object = (
            "" if rows else '<p class="sers-muted-note">'
            + tr("No roles · settings applied yet.", "아직 적용된 역할·설정이 없습니다.")
            + '</p>')
        self.form_download.disabled = settings is None
        self.settings_download.disabled = settings is None
        summary = ux.approval_summary(workflow.potential_approved)
        self.approval_evidence.object = (
            '<p class="sers-evidence">'
            + (tr("Current raw data · settings approved", "현재 원자료·설정 승인됨")
               if summary["approved"]
               else tr("Raw data · settings not yet approved", "원자료·설정 승인 전"))
            + '</p>'
            '<details><summary>' + tr("Details", "상세")
            + '</summary><pre class="sers-evidence">'
            + escape(json.dumps({
                **summary,
                "review_input_sha256": self._review_hash(),
                "settings_sha256": None if settings is None else settings.settings_hash,
            }, ensure_ascii=False, sort_keys=True, allow_nan=False)) + "</pre></details>"
        )

    def _render_result(self) -> None:
        workflow = self.state.workflow
        result = workflow.potential_result
        if result is None:
            self._result_key = None
            self._result_figures_key = None
            self._result_figures_html = None
            self.result_summary.object = (
                '<p class="sers-muted-note">'
                + tr("Diagnostics and result figures appear after the run.",
                     "실행 후 진단과 결과 그림이 표시됩니다.")
                + '</p>')
            self.model_table.visible = False
            self.result_warnings.object = ""
            self.result_figures.object = ""
            self.result_details.object = ""
            return
        key = id(result)
        if key == self._result_key and workflow.busy:
            self.result_figures.object = (
                '<p class="sers-muted-note">'
                + tr("Result figures pause while busy.", "계산 중에는 결과 그림을 잠시 쉽니다.")
                + '</p>')
            return
        if key == self._result_key and key == self._result_figures_key:
            if self._result_figures_html is not None:
                self.result_figures.object = self._result_figures_html
            return
        self._result_key = key
        from .. import potential_views as views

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
            ("groups", len(groups)),
            (tr("raw data record count", "원자료 record 수"),
             len(audit.get("records", ()) or ())),
            (tr("fitted models", "적합 모형"), ", ".join(models) or tr("none", "없음")),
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
                (tr("Au/Ag comparison status", "Au/Ag 비교 상태"), "status"),
                (tr("Full measured potential range per metal (V)",
                    "금속별 전체 측정 전위 범위 (V)"), "full_ranges"),
                (tr("Potential range intersection (V)", "전위 범위 교집합 (V)"),
                 "overlap_au_ag_range"),
                (tr("Actual common measured potentials (V)", "실제 공통 측정 전위 (V)"),
                 "actual_common_au_ag_voltages"),
                (tr("Range of the actual common measured potentials (V)",
                    "실제 공통 측정 전위의 범위 (V)"), "actual_common_au_ag_range"),
            )
        ]

        def table(caption: str, pairs: list[tuple[str, Any]]) -> str:
            body = "".join(
                f"<tr><td>{escape(str(k))}</td><td>{escape(_audit_text(v))}</td></tr>"
                           for k, v in pairs)
            return (f'<table class="sers-evidence"><caption>{caption}</caption>'
                    f"<tbody>{body}</tbody></table>")

        self.result_summary.object = (
            table(tr("Result summary (observed profile · uncalibrated)",
                     "결과 요약 (관측 profile · 보정 없음)"), summary)
            + table(tr("Au/Ag potential range comparison · the intersection is not a set "
                       "of common measured points",
                       "Au/Ag 전위 범위 비교 · 교집합은 공통 측정점이 아닙니다"), scope_rows)
            + '<details><summary>' + tr("Details", "상세")
            + '</summary><pre class="sers-evidence">'
            + escape(json.dumps({
                "input_sha256": provenance.get("input_sha256"),
                "settings_sha256": payload.get("settings_sha256"),
            }, ensure_ascii=False, sort_keys=True, allow_nan=False))
            + '</pre></details>'
        )
        self.model_table.value = _frame(model_rows, MODEL_COLUMNS)
        self.model_table.visible = bool(model_rows)
        flagged = [f"{row['group_id']} / {row['model_id']}: {row['status']} · {row['flags']}"
                   for row in model_rows if row["has_recorded_flags"]]
        self.result_warnings.object = (
            '<div class="sers-error" role="alert">'
            + tr("Check the numerical warnings. A completed run does not mean model "
                 "convergence or validated uncertainty.\n",
                 "수치 경고를 확인하세요. 실행 완료는 모형 "
                 "수렴이나 불확도 검증을 뜻하지 않습니다.\n")
            + "\n".join(escape(line) for line in flagged) + "</div>" if flagged else ""
        )
        self.result_details.object = (
            _model_audit_html(model_rows)
            + "<details><summary>"
            + tr("Details · diagnostics · exclusions · interpretation scope",
                 "상세 진단·제외·해석 범위")
            + "</summary><p class=\"sers-muted-note\">"
            + tr("Entries for roles the Panel does not offer are left out here; "
                 "the saved report keeps them.",
                 "Panel이 제공하지 않는 역할의 항목은 여기서 빠집니다. "
                 "저장 보고서에는 남습니다.")
            + "</p>"
            '<pre class="sers-evidence">' + escape(json.dumps(
                {key: views.without_cc(payload.get(key)) for key in
                 ("exclusions", "failures", "interpretation_scope", "diagnostics")},
                ensure_ascii=False, indent=2, allow_nan=False, default=str))
            + "</pre></details>"
        )

        if workflow.busy:
            self.result_figures.object = (
                '<p class="sers-muted-note">'
                + tr("Result figures pause while busy.", "계산 중에는 결과 그림을 잠시 쉽니다.")
                + '</p>')
            return
        from sers_core.plotting import MATPLOTLIB_LOCK
        from sers_core.potential_response_reporting import (
            build_potential_response_figures,
        )

        parts: list[str] = []
        empty: list[str] = []
        titles = result_figure_titles()

        def fold(title: str, tag: str, figure: Any, note: str = "") -> str:
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
            figure.clear()
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            # One figure per fold, the first open: the rest stay one click
            # away instead of one long scroll.
            return (
                f'<details class="sers-figure-fold"{" open" if not parts else ""}>'
                f'<summary><b>{escape(title)}</b> · '
                f'<span class="sers-role-card__id">{escape(tag)}</span></summary>'
                f'<img src="data:image/png;base64,{encoded}" alt="{escape(tag)}" '
                f'style="width:100%;height:auto;">{note}</details>'
            )

        display_only = tr("display only", "표시 전용")
        model_id = views.display_model(payload)
        with MATPLOTLIB_LOCK:
            # Display-only views of every record come first; the report's
            # own families follow unchanged.
            if model_id is not None:
                view = views.spot_mean_view(payload, model_id)
                notes = "".join(f"<li>{escape(line)}</li>"
                                for line in views.spot_mean_notes(view))
                parts.append(fold(titles["spot_mean"], display_only,
                                  views.spot_mean_figure(view),
                                  f'<ul class="sers-muted-note">{notes}</ul>'))
                parts.append(fold(titles["residual_map"], display_only,
                                  views.residual_map_figure(payload, model_id)))
            built = build_potential_response_figures(payload)
            fixed_widths = views.fixed_width_view(payload)

            def notes_html(lines: list[str]) -> str:
                items = "".join(f"<li>{escape(line)}</li>" for line in lines)
                return f'<ul class="sers-muted-note">{items}</ul>'

            for name in dict.fromkeys((*FIGURE_ORDER, *built)):
                if name not in built:
                    continue
                figure = built[name]
                # The center axis alone: the registration axis is a CC
                # quantity the Panel never fits. The saved report keeps it.
                if name == "voltage_trajectories":
                    figure.clear()
                    figure = views.center_trajectory_figure(payload)
                    if figure is None:
                        empty.append(f"{titles.get(name, name)} ({name})")
                    else:
                        parts.append(fold(titles[name], f"{name} · {display_only}", figure,
                                          notes_html(views.center_trajectory_notes())))
                    continue
                # A family whose every panel is the producer's own
                # "Unavailable" note says nothing for these roles: list it
                # once below instead of drawing it.
                if name in PANEL_HIDDEN_FIGURES or not views.figure_has_data(figure):
                    figure.clear()
                    if name not in PANEL_HIDDEN_FIGURES:
                        empty.append(f"{titles.get(name, name)} ({name})")
                    continue
                # Widths the model holds over potential are flat by
                # construction: one value per SPOT instead of flat lines.
                if name == "area_widths" and fixed_widths is not None:
                    figure.clear()
                    parts.append(fold(
                        titles["area_widths_fixed" if fixed_widths["ratios"] else "width_fixed"],
                        f"{name} · {display_only}", views.fixed_width_figure(fixed_widths),
                        notes_html(views.fixed_width_notes(fixed_widths))))
                    continue
                parts.append(fold(titles.get(name, name), name, figure))
        if empty:
            parts.append(
                '<p class="sers-muted-note">'
                + escape(tr("Nothing recorded for these roles, so not drawn here "
                            "(the saved report keeps them): ",
                            "이 역할에는 기록된 값이 없어 여기서는 그리지 않습니다 "
                            "(저장 보고서에는 남습니다): "))
                + escape(", ".join(empty)) + "</p>")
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
        binding = {
            "result_sha256": result_ref.sha256 if result_ref is not None else None,
            "evidence_sha256": evidence_ref.sha256 if evidence_ref is not None else None,
            "potential_result_review": receipt_payload,
        }
        self.result_review_evidence.object = (
            f'<p class="sers-evidence">{escape(ux.format_review_binding_ko(binding)["conclusion_ko"])}</p>'
            '<details><summary>' + tr("Details", "상세")
            + '</summary><pre class="sers-evidence">'
            + escape(json.dumps(binding, ensure_ascii=False, sort_keys=True, allow_nan=False))
            + '</pre></details>'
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
                    '<p class="sers-muted-note">'
                    + tr("No published prepared PNG yet. This preparation step is not final "
                         "figure/package approval or saving.",
                         "published prepared PNG가 아직 없습니다. "
                         "이 준비 단계는 최종 figure·package 승인이나 저장이 아닙니다 "
                         "(not final figure/package approval).")
                    + "</p>"
                )
            else:
                # Currentness retirement intentionally removes old bytes; a
                # draft control edit never reaches this branch.
                self._prepared_figure_key = None
                self.prepared_figure_pane.object = (
                    '<p class="sers-muted-note">'
                    + tr("The current Stage 2 evidence was discarded, so the prepared "
                         "preview cannot be shown.",
                         "현재 Stage 2 근거가 폐기되어 "
                         "prepared preview를 표시할 수 없습니다.")
                    + "</p>"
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
            + tr("not final figure/package approval or saving.",
                 "최종 figure·package 승인 또는 저장이 아닙니다 "
                 "(not final figure/package approval).")
            + "</p>"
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
        """Step 5: the no-fit summary by potential, then the optional joint fit."""
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        for button in (self.apply_button, self.approve_button, self.run_button,
                       self.prepare_result_review_button,
                       self.approve_result_review_button):
            button.stylesheets = action_css

        def part(text: str) -> pn.pane.HTML:
            return pn.pane.HTML(f'<h4 class="sers-part-heading">{escape(text)}</h4>',
                                stylesheets=css)

        def heading(text: str) -> pn.pane.HTML:
            return pn.pane.HTML(f'<h3 class="sers-heading">{escape(text)}</h3>',
                                stylesheets=css)

        self.lane_details = pn.Card(
            self.review_evidence, self.source_table, self.review_table,
            title=tr("Details · source records, candidates and review identity",
                     "상세 · 원자료 기록, 후보, 검토 식별값"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css)
        self.applied_fold = pn.Card(
            self.applied_table,
            title=tr("Applied roles and settings", "적용한 역할과 설정"),
            collapsed=True, visible=self.applied_table.visible,
            sizing_mode="stretch_width", stylesheets=css)
        self.result_folds = pn.Card(
            self.model_table, self.result_details,
            title=tr("Details · per-model table, audits and diagnostics",
                     "상세 · 모형별 표, 감사 기록, 진단"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css)
        self.settings_files = pn.Card(
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Optional: apply a saved settings file instead of the form, refill the "
                "form from the applied settings, or download them.",
                "선택: 폼 대신 저장한 설정 파일을 적용하거나, 적용한 설정으로 폼을 다시 "
                "채우거나, 설정을 내려받습니다.")) + '</p>', stylesheets=css),
            self.settings_import_path,
            theme.responsive_row(self.import_button, self.hydrate_button, stylesheets=css),
            theme.responsive_row(self.form_download, self.settings_download, self.template_download,
                   stylesheets=css),
            title=tr("Settings files", "설정 파일"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css)
        self._joint_lane = pn.Column(
            self.joint_progress,
            part(tr("1 · Raw data and candidates", "1 · 원자료와 후보")),
            self.intake_evidence,
            self.record_select, self.preview,
            self.review_warnings,
            self.lane_details,
            part(tr("2 · Component roles", "2 · 성분 역할")),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Each component of a confirmed region becomes a role. Check its candidate "
                "and bounds, then enter the reviewer; a manual role also needs a "
                "rationale. How centre and width follow potential is under Advanced "
                "settings.",
                "확정한 영역의 성분마다 역할이 하나씩 만들어집니다. 후보와 경계를 확인한 "
                "뒤 검토자를 입력하세요. 수동 역할에는 근거도 필요합니다. 중심과 폭이 "
                "전위에 따라 변하는 방식은 고급 설정에 있습니다.")) + '</p>',
                stylesheets=css),
            self.joint_groups,
            self.window_evidence,
            self.role_check,
            self.apply_button, self.apply_reason, self.applied_note, self.applied_fold,
            self.settings_files,
            part(tr("3 · Approve and run", "3 · 승인과 실행")),
            self.approve_button, self.approval_evidence,
            self.run_button, self.run_reason,
            part(tr("4 · Joint result", "4 · 결합 결과")),
            self.result_summary, self.result_warnings, self.result_figures,
            self.result_folds,
            part(tr("5 · Result and evidence review", "5 · 결과·근거 검토")),
            self.result_review_reason,
            theme.responsive_row(self.prepare_result_review_button,
                   self.approve_result_review_button, stylesheets=css),
            self.result_review_evidence,
            part(tr("Optional · bootstrap validation", "선택 · bootstrap 검증")),
            self.model_hint, self.validate_button,
            visible=bool(self.state.workflow.joint_role_proposals),
            sizing_mode="stretch_width", stylesheets=css,
        )
        joint_card = pn.Column(
            heading(tr("Optional · joint fit across potentials", "선택 · 전위 전체 결합 피팅")),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Fits each confirmed region across all potentials together, with "
                "component roles that you confirm. It reuses the confirmed raw records "
                "and leaves the summary above unchanged. It is not a calibrated "
                "chemical-species assignment.",
                "확정한 영역마다 모든 전위를 한꺼번에 피팅하며, 성분 역할은 분석자가 "
                "확인합니다. 확정한 원자료를 그대로 쓰고 위 요약은 바꾸지 않습니다. "
                "보정된 화학종 판정이 아닙니다.")) + '</p>', stylesheets=css),
            pn.FlexBox(self.joint_button, self.joint_reason, flex_wrap="wrap",
                       gap="12px", align_items="center", stylesheets=css),
            self._joint_lane,
            styles={
                "background": theme.COLORS["white"],
                "border": f"1px solid {theme.COLORS['border']}",
                "border-radius": "8px",
                "padding": theme.SPACE["space-4"],
                "margin-top": theme.SPACE["space-5"],
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width", stylesheets=css,
        )
        # The shell prints the step title above this column.
        return pn.Column(
            heading(tr("Summary by potential", "전위별 요약")),
            self.summary_note,
            theme.responsive_row(self.summary_region, self.summary_family, stylesheets=css),
            self.summary_plot,
            self.summary_spot_mean,
            self.cn_local.card,
            pn.pane.HTML('<h4 class="sers-heading">'
                         + escape(tr("Component rows by record", "기록별 성분 행"))
                         + '</h4>', stylesheets=css),
            self.summary_table, self.summary_details,
            pn.Card(
                self.convergence_pane,
                title=tr("Optimizer convergence (per iteration)",
                         "최적화 수렴 곡선 (반복별)"),
                collapsed=False, sizing_mode="stretch_width", stylesheets=css),
            joint_card,
            sizing_mode="stretch_width", stylesheets=css,
        )

    def save_layout(self) -> pn.Column:
        """Step 6, joint result: its own prepare, approval with a new folder, save."""
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        for button in (self.prepare_figure_button, self.approve_figure_button,
                       self.reviewed_export_button):
            button.stylesheets = action_css

        def part(text: str) -> pn.pane.HTML:
            return pn.pane.HTML(f'<h4 class="sers-part-heading">{escape(text)}</h4>',
                                stylesheets=css)

        self.figure_inputs.objects = [
            theme.responsive_row(self.figure_type_select, self.figure_group_select, stylesheets=css),
            theme.responsive_row(self.figure_model_select, self.figure_record_select, stylesheets=css),
            self.figure_records_select, self.figure_component_select,
            theme.responsive_row(self.figure_width_preset, self.figure_width_input,
                   self.figure_height_input, self.figure_dpi_input, stylesheets=css),
            self.figure_svg_checkbox, self.prepare_figure_button,
            self.figure_prepare_reason,
        ]
        left = pn.Column(
            part(tr("6.1 · Prepare figure and CSV", "6.1 · 그림·CSV 준비")),
            self.prepared_summary, self.edit_figure_button, self.figure_inputs,
            part(tr("6.2 · Final approval", "6.2 · 최종 승인")),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "This approval covers the prepared joint figure and its exact CSV "
                "(summary in 6.1, preview on the right) and the new folder below.",
                "이 승인에는 준비된 결합 그림과 정확한 CSV(6.1 요약, 오른쪽 미리보기), "
                "그리고 아래의 새 저장 폴더가 포함됩니다.")) + "</p>", stylesheets=css),
            self.export_path,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "A new folder that does not exist yet, outside the input data folder. "
                "The joint approval is separate from the A approval.",
                "아직 없는 새 폴더여야 하며 입력 자료 폴더 밖에 있어야 합니다. 결합 승인은 "
                "A 승인과 별개입니다.")) + "</p>", stylesheets=css),
            self.approve_figure_button, self.approve_gate,
            part(tr("6.3 · Save", "6.3 · 저장")),
            self.reviewed_export_button, self.reviewed_export_reason,
            self.export_paths,
            pn.Accordion((tr("Optional · separate full diagnostic report",
                             "선택 · 별도 전체 진단 보고서"), self.export_button),
                         stylesheets=css),
            styles={"flex": "1.3 1 460px", "min-width": "0"},
            sizing_mode="stretch_width", stylesheets=css,
        )
        right = pn.Column(
            pn.pane.HTML('<h4 class="sers-heading">'
                         + escape(tr("Prepared figure · original aspect",
                                     "준비된 그림 · 원래 비율")) + "</h4>", stylesheets=css),
            self.prepared_figure_pane, self.data_download,
            styles={"flex": "1 1 320px", "min-width": "0"},
            sizing_mode="stretch_width", stylesheets=css,
        )
        self._render_save_parts()
        self._save_lane = pn.Column(
            self.save_progress,
            pn.FlexBox(left, right, flex_wrap="wrap", gap="24px",
                       align_items="flex-start", sizing_mode="stretch_width",
                       stylesheets=css),
            visible=(self.state.workflow.potential_result is not None
                     and bool(self.state.workflow.joint_role_proposals)),
            sizing_mode="stretch_width", stylesheets=css,
        )
        return self._save_lane

    def layout(self) -> pn.Column:
        """Compatibility with callers that have not yet composed the six steps."""
        return self.summary_layout()
