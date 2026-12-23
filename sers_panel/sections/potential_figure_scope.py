"""Coordinate reviewed figure controls and display the published preview."""
from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from html import escape
from typing import TYPE_CHECKING, Any

from sers_core.ui_text import tr

from .potential_figure_options import (
    MULTI_RECORD_FIGURES,
    _figure_group_options,
    _figure_model_options,
    _figure_record_options,
    _potential_figure_payload,
    figure_group_placeholder,
    preparable_figures,
)
from .potential_labels import _component_placeholder

if TYPE_CHECKING:
    import panel as pn

    from .potential import PotentialResponseSection


def _scope_key(section: PotentialResponseSection) -> tuple[Any, ...]:
    return (
        id(section.state.workflow.potential_result),
        section.figure_type_select.value,
        section.figure_group_select.value,
        section.figure_model_select.value,
    )


def _invalidate_approval(section: PotentialResponseSection) -> None:
    section.figure_approval_form.invalidate()
    workflow = section.state.workflow
    if not workflow.busy and workflow.potential_figure_review is not None:
        workflow.clear_potential_figure_review()


def _on_figure_width_preset(self: PotentialResponseSection, event: Any) -> None:
    value = getattr(event, "new", None)
    if value in (85.0, 180.0):
        self.figure_width_input.value = value
    self._sync_figure_button()


def _on_figure_scope_changed(self: PotentialResponseSection, _event: Any) -> None:
    if self._figure_scope_syncing:
        return
    self._sync_figure_scope()
    self._figure_scope_render_key = _scope_key(self)
    self._on_figure_draft_changed(_event)


def _on_figure_draft_changed(self: PotentialResponseSection, _event: Any) -> None:
    if self._figure_scope_syncing:
        return
    self.figure_form.invalidate()
    _invalidate_approval(self)
    self._sync_figure_button()
    self._sync_reviewed_save()


def _on_reviewed_destination_changed(self: PotentialResponseSection, _event: Any) -> None:
    _invalidate_approval(self)
    self.render()


def _figure_payload(self: PotentialResponseSection) -> Mapping[str, Any] | None:
    result = self.state.workflow.potential_result
    key = id(result)
    if key != self._figure_payload_cache_key:
        self._figure_payload_cache_key = key
        self._figure_payload_cache = _potential_figure_payload(result)
    return self._figure_payload_cache


def _sync_figure_scope(self: PotentialResponseSection) -> None:
    """Refresh dependent IDs without ever selecting a first item."""
    self._figure_scope_syncing = True
    try:
        self._set_figure_scope_options()
    finally:
        self._figure_scope_syncing = False


def _sync_selection(widget: pn.widgets.Select, options: dict[str, str | None]) -> None:
    if options != widget.options:
        widget.options = options
    if widget.value not in options.values():
        widget.value = None


def _set_figure_scope_options(self: PotentialResponseSection) -> None:
    payload = self._figure_payload()
    if self.figure_type_select.value not in preparable_figures():
        group_options: dict[str, str | None] = {figure_group_placeholder(): None}
    else:
        group_options = _figure_group_options(payload)
    _sync_selection(self.figure_group_select, group_options)

    model_options = _figure_model_options(payload, self.figure_group_select.value)
    _sync_selection(self.figure_model_select, model_options)

    record_options = _figure_record_options(
        payload, self.figure_group_select.value, self.figure_model_select.value)
    _sync_selection(self.figure_record_select, record_options)
    self.figure_records_select.options = {
        label: value for label, value in record_options.items() if value is not None
    }
    self.figure_records_select.value = [
        value for value in self.figure_records_select.value if value in record_options.values()
    ]
    settings = payload.get("settings", {}) if payload is not None else {}
    bands = settings.get("bands", ()) if isinstance(settings, Mapping) else ()
    component_options: dict[str, tuple[str, str] | None] = {_component_placeholder(): None}
    for band in bands:
        if isinstance(band, Mapping):
            role, candidate = band.get("role"), band.get("candidate_id")
            if isinstance(role, str) and isinstance(candidate, str):
                component_options[f"{role} · {candidate}"] = (role, candidate)
    self.figure_component_select.options = component_options
    if self.figure_component_select.value not in component_options.values():
        self.figure_component_select.value = None
    family = self.figure_type_select.value
    multiple = family in MULTI_RECORD_FIGURES
    self.figure_records_select.visible = multiple
    self.figure_record_select.visible = not multiple
    self.figure_component_select.visible = multiple or family == "area_widths"


def _sync_figure_button(self: PotentialResponseSection) -> None:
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


def _render_figure_controls(self: PotentialResponseSection) -> None:
    """Refresh scope options and render only the published prepared bytes."""
    workflow = self.state.workflow
    if _scope_key(self) != self._figure_scope_render_key:
        self._sync_figure_scope()
        self._figure_scope_render_key = _scope_key(self)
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
        f"<p><b>{escape(tr('Published prepared PNG', '게시된 준비 PNG'))}</b> · "
        + tr("not final figure/package approval or saving.",
             "최종 figure·package 승인 또는 저장이 아닙니다 "
             "(not final figure/package approval).")
        + "</p>"
        f'<img src="data:image/png;base64,{encoded}" '
        f'alt="{escape(tr(f"{prepared.selection.figure_id} published prepared potential-response figure", f"{prepared.selection.figure_id} 게시된 준비 potential-response 그림"), quote=True)}" '
        'style="width:100%;height:auto;">'
        f"<p>prepared_sha256: {escape(prepared.prepared_sha256)}</p>"
        f"<p>PNG asset sha256: {escape(asset.sha256)} · "
        f"bytes: {asset.byte_length}</p>"
        f"<pre>{escape(metadata)}</pre>"
        "</div>"
    )
    self._prepared_figure_key = key
