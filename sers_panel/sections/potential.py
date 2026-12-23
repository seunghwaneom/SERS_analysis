"""Potential summary from confirmed A fits, with an optional reviewed C joint fit.

The optional C engine runs on the same admitted raw native counts. Its observed
profile is uncalibrated; neither A model families nor chemistry assign C roles.

Each section owns one set of controls. Submit and review handlers use the
published session state, while figures and exports use approved snapshots.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from ..state import SessionState
from . import (
    potential_actions as actions,
    potential_bootstrap as bootstrap,
    potential_figure_scope as figure_scope,
    potential_figure_submission as figure_submission,
    potential_gates as gates,
    potential_input_widgets as input_widgets,
    potential_joint as joint,
    potential_layout as step_layout,
    potential_output_widgets as output_widgets,
    potential_result as result,
    potential_review as review,
    potential_save as save,
    potential_settings as settings,
    potential_summary as summary,
    potential_summary_plots as summary_plots,
)
from .potential_audit import (
    _audit_entry_fields as _audit_entry_fields,
    _audit_sequence_html as _audit_sequence_html,
    _audit_text as _audit_text,
    _model_audit_html as _model_audit_html,
    _noise_history_html as _noise_history_html,
    _record_context_html as _record_context_html,
)
from .potential_bootstrap import (
    BOOTSTRAP_MODELS as BOOTSTRAP_MODELS,
    _bootstrap_integer as _bootstrap_integer,
    bootstrap_model_options as bootstrap_model_options,
    valid_bootstrap_models as valid_bootstrap_models,
)
from .potential_controls import PotentialControls
from .potential_figure_options import (
    _figure_group_options as _figure_group_options,
    _figure_groups as _figure_groups,
    _figure_model_options as _figure_model_options,
    _figure_record_options as _figure_record_options,
    _potential_figure_payload as _potential_figure_payload,
    figure_group_placeholder as figure_group_placeholder,
    figure_model_placeholder as figure_model_placeholder,
    figure_record_placeholder as figure_record_placeholder,
    figure_type_placeholder as figure_type_placeholder,
    preparable_figures as preparable_figures,
)
from .potential_labels import (
    APPLIED_COLUMNS as APPLIED_COLUMNS,
    CANDIDATE_COLUMNS as CANDIDATE_COLUMNS,
    MODEL_COLUMNS as MODEL_COLUMNS,
    SOURCE_COLUMNS as SOURCE_COLUMNS,
    SUMMARY_COLUMNS as SUMMARY_COLUMNS,
    _component_placeholder as _component_placeholder,
    _frame as _frame,
    _not_selected as _not_selected,
    _region_placeholder as _region_placeholder,
    applied_column_titles as applied_column_titles,
    candidate_column_titles as candidate_column_titles,
    default_export_dir as default_export_dir,
    default_source as default_source,
    model_column_titles as model_column_titles,
    source_column_titles as source_column_titles,
    summary_column_titles as summary_column_titles,
)
from .potential_result_figures import (
    FIGURE_ORDER as FIGURE_ORDER,
    PANEL_HIDDEN_FIGURES as PANEL_HIDDEN_FIGURES,
    result_figure_titles as result_figure_titles,
)
from .potential_roles import (
    CustomRoleRow as CustomRoleRow,
    RoleRow as RoleRow,
)
from .potential_settings import (
    _json_bytes as _json_bytes,
)
from .potential_summary import (
    _component_label as _component_label,
)


class PotentialResponseSection(PotentialControls):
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
        input_widgets.build_summary(self, css)
        input_widgets.build_intake(self, css)
        input_widgets.build_roles(self, css)
        output_widgets.build_run_controls(self, css)
        output_widgets.build_result_review(self, css)
        output_widgets.build_figure_form(self, css)
        bootstrap.build_bootstrap(self, css)
        output_widgets.build_exports(self, css)

        self.state.subscribe(self.render)
        self.render()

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

    # Keep callbacks bound to the same section and its published session.

    _validation_ready = bootstrap._validation_ready
    _on_validate = bootstrap._on_validate
    _sync_validation = bootstrap._sync_validation

    _build_settings_controls = staticmethod(settings._build_settings_controls)
    _settings_values = settings._settings_values
    _cc_window = settings._cc_window
    _hydrate = settings._hydrate
    shown_guided_roles = settings.shown_guided_roles
    _add_custom_role = settings._add_custom_role
    _remove_custom_role = settings._remove_custom_role
    _role_rows = settings._role_rows
    _build_settings = settings._build_settings
    _form_json_bytes = settings._form_json_bytes
    _settings_json_bytes = settings._settings_json_bytes

    _on_form_submitted = actions._on_form_submitted
    _on_experiment = actions._on_experiment
    _review_hash = actions._review_hash
    _apply_settings = actions._apply_settings
    _on_apply_roles = actions._on_apply_roles
    _on_apply_json = actions._on_apply_json
    _on_joint = actions._on_joint
    _on_run = actions._on_run
    _on_prepare_result_review = actions._on_prepare_result_review
    _on_approve_result_review = actions._on_approve_result_review

    _on_figure_width_preset = figure_scope._on_figure_width_preset
    _on_figure_scope_changed = figure_scope._on_figure_scope_changed
    _on_figure_draft_changed = figure_scope._on_figure_draft_changed
    _on_reviewed_destination_changed = figure_scope._on_reviewed_destination_changed
    _figure_payload = figure_scope._figure_payload
    _sync_figure_scope = figure_scope._sync_figure_scope
    _set_figure_scope_options = figure_scope._set_figure_scope_options
    _sync_figure_button = figure_scope._sync_figure_button
    _render_figure_controls = figure_scope._render_figure_controls

    _figure_dimension_reason = staticmethod(figure_submission._figure_dimension_reason)
    prepare_figure_blocked_reason = figure_submission.prepare_figure_blocked_reason
    _figure_snapshot = figure_submission._figure_snapshot
    _on_prepare_figure = figure_submission._on_prepare_figure
    _on_edit_figure = figure_submission._on_edit_figure
    _on_figure_submitted = figure_submission._on_figure_submitted
    _prepared_matches_submission = figure_submission._prepared_matches_submission
    _on_approve_figure = figure_submission._on_approve_figure
    _on_reviewed_export = figure_submission._on_reviewed_export
    _prepared_data_bytes = figure_submission._prepared_data_bytes

    _sync_reviewed_save = save._sync_reviewed_save
    save_substeps = save.save_substeps
    _render_save_parts = save._render_save_parts
    save_layout = save.save_layout

    load_blocked_reason = gates.load_blocked_reason
    review_blocked_reason = gates.review_blocked_reason
    apply_blocked_reason = gates.apply_blocked_reason
    approve_blocked_reason = gates.approve_blocked_reason
    run_blocked_reason = gates.run_blocked_reason
    prepare_result_review_blocked_reason = gates.prepare_result_review_blocked_reason
    approve_result_review_blocked_reason = gates.approve_result_review_blocked_reason
    joint_gate_text = gates.joint_gate_text
    joint_substeps = gates.joint_substeps
    _render_joint_progress = gates._render_joint_progress
    _sync_buttons = gates._sync_buttons

    _role_issues = joint._role_issues
    _render_role_check = joint._render_role_check
    _render_joint_roles = joint._render_joint_roles
    _render_roles = joint._render_roles

    _region_names = summary._region_names
    _resolved_a = summary._resolved_a
    _render_summary = summary._render_summary
    _render_convergence = summary._render_convergence

    render_summary_plot = summary_plots.render_summary_plot
    _render_summary_spot_mean = summary_plots._render_summary_spot_mean

    _render_intake = review._render_intake
    _render_review = review._render_review
    render_preview = review.render_preview
    _render_approval = review._render_approval

    _render_result = result._render_result
    _render_result_review = result._render_result_review

    summary_layout = step_layout.summary_layout
    layout = step_layout.layout
