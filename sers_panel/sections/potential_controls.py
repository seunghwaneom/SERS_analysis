"""Shared widget types for the potential section and its handlers."""
from __future__ import annotations

from typing import Any

import panel as pn

from ..cn_local_view import CNLocalCorrectionView
from ..state import SubmitForm
from ..widgets import AccessibleCheckbox
from .potential_roles import CustomRoleRow, RoleRow


class PotentialControls:
    """Controls owned by one section, including cards created at layout time."""

    summary_table: pn.widgets.Tabulator
    summary_note: pn.pane.HTML
    summary_details: pn.pane.HTML
    summary_region: pn.widgets.Select
    summary_family: pn.widgets.Select
    summary_plot: pn.pane.HTML
    convergence_pane: pn.pane.HTML
    _convergence_result: Any
    _convergence_traces: Any
    _summary_plot_key: tuple[Any, ...] | None
    summary_spot_mean: pn.pane.HTML
    cn_local: CNLocalCorrectionView
    _summary_spot_mean_key: tuple[Any, ...] | None
    joint_button: pn.widgets.Button
    joint_reason: pn.pane.HTML
    joint_progress: pn.pane.HTML
    apply_discard_notice: pn.pane.HTML
    import_discard_notice: pn.pane.HTML
    run_discard_notice: pn.pane.HTML
    joint_groups: pn.Column
    role_check: pn.pane.HTML
    _joint_role_names: dict[str, str]
    _role_issue_count: int

    form: SubmitForm
    load_button: pn.widgets.Button
    experiment_select: pn.widgets.Select
    experiment_button: pn.widgets.Button
    experiment_notice: pn.pane.HTML
    intake_evidence: pn.pane.HTML
    review_button: pn.widgets.Button
    review_reason: pn.pane.HTML

    record_select: pn.widgets.Select
    preview: pn.pane.HTML
    review_evidence: pn.pane.HTML
    source_table: pn.widgets.Tabulator
    review_warnings: pn.pane.HTML
    review_table: pn.widgets.Tabulator

    roles: dict[str, RoleRow]
    _role_order: tuple[str, ...]
    custom_roles: list[CustomRoleRow]
    custom_role_layout: pn.Column
    advanced_role_modes: pn.Column
    advanced_role_rows: pn.Column
    add_role_button: pn.widgets.Button
    settings_controls: dict[str, Any]
    settings_import_path: pn.widgets.TextInput
    apply_button: pn.widgets.Button
    hydrate_button: pn.widgets.Button
    import_button: pn.widgets.Button
    apply_reason: pn.pane.HTML
    window_evidence: pn.pane.HTML

    applied_table: pn.widgets.Tabulator
    applied_note: pn.pane.HTML
    form_download: pn.widgets.FileDownload
    settings_download: pn.widgets.FileDownload
    template_download: pn.widgets.FileDownload
    approve_button: pn.widgets.Button
    approval_evidence: pn.pane.HTML
    run_button: pn.widgets.Button
    run_reason: pn.pane.HTML

    result_summary: pn.pane.HTML
    model_table: pn.widgets.Tabulator
    result_warnings: pn.pane.HTML
    result_figures: pn.pane.HTML
    result_details: pn.pane.HTML
    prepare_result_review_button: pn.widgets.Button
    approve_result_review_button: pn.widgets.Button
    result_review_reason: pn.pane.HTML
    result_review_evidence: pn.pane.HTML

    _figure_scope_syncing: bool
    figure_type_select: pn.widgets.Select
    figure_group_select: pn.widgets.Select
    figure_model_select: pn.widgets.Select
    figure_record_select: pn.widgets.Select
    figure_records_select: pn.widgets.MultiChoice
    figure_component_select: pn.widgets.Select
    figure_width_preset: pn.widgets.Select
    figure_width_input: pn.widgets.FloatInput
    figure_height_input: pn.widgets.FloatInput
    figure_dpi_input: pn.widgets.IntInput
    figure_svg_checkbox: AccessibleCheckbox
    figure_form: SubmitForm
    prepare_figure_button: pn.widgets.Button
    figure_prepare_reason: pn.pane.HTML
    save_progress: pn.pane.HTML
    approve_gate: pn.pane.HTML
    _editing_figure: bool
    prepared_summary: pn.pane.HTML
    edit_figure_button: pn.widgets.Button
    figure_inputs: pn.Column
    _prepared_figure_key: str | None
    prepared_figure_pane: pn.pane.HTML

    replicates: pn.widgets.IntInput
    block_size: pn.widgets.IntInput
    seed: pn.widgets.IntInput
    model: pn.widgets.Select
    shared: AccessibleCheckbox
    model_hint: pn.pane.HTML
    validate_button: pn.widgets.Button

    export_path: pn.widgets.TextInput
    _ordinary_export_form: SubmitForm
    export_button: pn.widgets.Button
    figure_approval_form: SubmitForm
    approve_figure_button: pn.widgets.Button
    reviewed_export_button: pn.widgets.Button
    reviewed_export_reason: pn.pane.HTML
    data_download: pn.widgets.FileDownload
    export_paths: pn.pane.HTML

    lane_details: pn.Card
    applied_fold: pn.Card
    result_folds: pn.Card
    settings_files: pn.Card
