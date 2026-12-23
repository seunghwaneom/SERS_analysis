"""Lossless role and settings edits, hydration and form export."""
from __future__ import annotations

import io
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.potential_response_form import (
    POTENTIAL_RESPONSE_FORM_SCHEMA,
    parse_potential_response_form,
    potential_response_form_from_settings,
)
from sers_core.ui_text import tr

from .. import theme
from ..widgets import AccessibleCheckbox
from .potential_roles import CustomRoleRow, RoleRow

if TYPE_CHECKING:
    from sers_core.potential_response_types import PotentialResponseSettings

    from .potential import PotentialResponseSection


def _json_bytes(payload: Any) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload, ensure_ascii=False, indent=2,
                                 allow_nan=False).encode("utf-8"))


def _build_settings_controls(css: list[str]) -> dict[str, Any]:
    """Advanced controls start at the installed dataclass defaults."""
    defaults = ux.settings_field_defaults()
    values = ux.settings_form_values(None)
    # Model IDs only: the core catalogue describes each model by its CC
    # terms, which the Panel does not offer.
    labels = {str(model): str(model) for model in defaults["models"]}

    def number(key: str, label: str) -> pn.widgets.FloatInput:
        return pn.widgets.FloatInput(label=label, value=float(values[key]), stylesheets=css)

    def integer(key: str, label: str, *, start: int, step: int) -> pn.widgets.IntInput:
        return pn.widgets.IntInput(
            label=label, value=int(values[key]), stylesheets=css, start=start, step=step)

    return {
        "models": pn.widgets.MultiChoice(
            label=tr("Models to compare (default: all)", "비교할 모형 (기본 전체)"),
            options=labels,
            value=list(values["models"]),
            placeholder=tr("Models to compare", "비교할 모형"),
            sizing_mode="stretch_width", stylesheets=css),
        "background": pn.widgets.Select(
            label=tr("Background model", "배경 모형"), options=list(ux.BACKGROUND_MODES),
            value=values["background"], stylesheets=css),
        "knot_spacing_cm1": number(
            "knot_spacing_cm1", tr("Knot spacing (cm⁻¹)", "knot 간격 (cm⁻¹)")),
        "baseline_penalty": number(
            "baseline_penalty", tr("baseline curvature penalty", "배경 곡률 패널티")),
        "noise_model": pn.widgets.Select(
            label=tr("Noise model", "잡음 모형"), options=list(ux.NOISE_MODELS),
            value=values["noise_model"], stylesheets=css),
        "starts": integer(
            "starts", tr("Optimizer start count (starts)", "optimizer 시작점 수 (starts)"),
            start=1, step=1),
        "max_nfev": integer(
            "max_nfev", tr("Evaluation limit (max_nfev)", "평가 한도 (max_nfev)"),
            start=1, step=1),
        "seed": integer("seed", tr("seed", "난수 시드 (seed)"), start=0, step=1),
        "noise_max_iterations": integer(
            "noise_max_iterations", tr("Noise iteration limit", "잡음 반복 한도"),
            start=1, step=1),
        "noise_tolerance": number(
            "noise_tolerance", tr("Noise convergence tolerance", "잡음 수렴 허용오차")),
        "minimum_points": integer(
            "minimum_points", tr("Minimum observed points", "최소 관측점 수"),
            start=1, step=1),
        "eta": number("eta", "eta"),
        "fit_eta": AccessibleCheckbox(label=tr("fit_eta", "eta 피팅 (fit_eta)"), value=bool(values["fit_eta"]),
                                       stylesheets=css),
        "asymmetry": number("asymmetry", tr("asymmetry", "비대칭 (asymmetry)")),
        "fit_asymmetry": AccessibleCheckbox(
            label=tr("fit_asymmetry", "비대칭 피팅 (fit_asymmetry)"), value=bool(values["fit_asymmetry"]), stylesheets=css),
        "u0": pn.widgets.TextInput(label=tr("u0 (V, blank for none)", "u0 (V, 비우면 없음)"),
                                   value=values["u0"], stylesheets=css),
        "reference_record_id": pn.widgets.TextInput(
            label=tr("reference_record_id (blank for none)",
                     "reference_record_id (비우면 없음)"),
            value=values["reference_record_id"], stylesheets=css),
    }


def _settings_values(self: PotentialResponseSection, window_cm1: Any) -> dict[str, Any]:
    controls = self.settings_controls
    values = {key: controls[key].value for key in ux.WIDGET_OWNED_SETTINGS}
    values["models"] = list(controls["models"].value)
    values["cc_window_low"], values["cc_window_high"] = self._cc_window(window_cm1)
    values["u0"] = controls["u0"].value
    values["reference_record_id"] = controls["reference_record_id"].value
    return values


def _cc_window(self: PotentialResponseSection, window_cm1: Any) -> tuple[float, float]:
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


def _applied_settings(section: PotentialResponseSection) -> PotentialResponseSettings:
    settings = section.state.workflow.potential_settings
    if settings is None:
        raise ValueError(tr("No settings have been applied.", "적용된 설정이 없습니다."))
    return settings


def _hydrate(self: PotentialResponseSection) -> None:
    """Rebuild the guided controls from the applied settings, explicitly."""
    settings = _applied_settings(self)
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


def shown_guided_roles(self: PotentialResponseSection) -> dict[str, RoleRow]:
    """Catalogue rows the Panel shows: the CC triplet rows stay hidden.

    They remain in ``roles`` so an imported file's CC bands still hydrate
    and survive a re-apply instead of being dropped silently.
    """
    return {role: row for role, row in self.roles.items() if role not in ux.CC_ROLES}


def _add_custom_role(self: PotentialResponseSection) -> CustomRoleRow:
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


def _remove_custom_role(self: PotentialResponseSection, row: CustomRoleRow, layout: pn.Column) -> None:
    self.custom_roles.remove(row)
    self.custom_role_layout.remove(layout)
    self.custom_role_layout.remove(row._advanced_layout)
    self._role_order = ()


def _role_rows(self: PotentialResponseSection) -> tuple[dict[str, Any], ...]:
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


def _build_settings(self: PotentialResponseSection) -> Any:
    """The settings "Apply" would submit, validated by the core parsers.

    Pure: the role check calls it to show, before the click, exactly the
    refusal the apply would raise.
    """
    workflow = self.state.workflow
    review = workflow.potential_review
    if review is None:
        raise ValueError(tr("Run the raw data · candidate review first.", "먼저 원자료·후보 검토를 실행하세요."))
    window = cast(Sequence[float], review.get("window_cm1"))
    settings_payload = ux.settings_payload_from_values(
        self._settings_values(window), retained=workflow.potential_settings,
        window_cm1=window)
    payload = ux.band_rows_to_form(
        settings_payload, self._role_rows(), schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
    return parse_potential_response_form(
        payload, review_input_sha256=self._review_hash())


def _form_json_bytes(self: PotentialResponseSection) -> io.BytesIO:
    return _json_bytes(potential_response_form_from_settings(_applied_settings(self)))


def _settings_json_bytes(self: PotentialResponseSection) -> io.BytesIO:
    return _json_bytes(_applied_settings(self).to_dict())
