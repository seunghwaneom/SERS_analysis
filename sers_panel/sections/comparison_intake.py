"""Step-1 comparison membership and independent, existing cohort review views."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import panel as pn

from sers_core.assessment_parallel import AssessmentPool
from sers_core.config import resolve_analysis_plan
from sers_core.io import AdmissionResult
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import ResolvedAnalysisPlan

from . import (
    intake_assessment, intake_controls, intake_copy, intake_discovery, intake_folders,
    intake_loading, intake_membership, intake_outcomes, intake_readiness,
)
from .. import theme
from ..comparison_state import ComparisonState
from ..folder_preferences import FolderShortcuts
from ..spot_selection import SpotSelection
from ..state import SessionState, SubmitForm
from ..widgets import AccessibleCheckbox
from .intake_assessment import auto_accept_blockers
from .intake_items import (
    IntakeItem, MembershipSelection, SHARED_SETTINGS, _bounds_text, _busy_reason, _error_html,
    _outcome_word, _pending_reason, _unsaved_reason, area_heading, comparison_items,
    display_label, range_mode, range_mode_field, search_bound_labels, short_label,
)
from .intake_review import CohortReview
from .intake_tabs import ATTENTION_CODES, CohortBar, applied_range, cohort_step_status


class ComparisonIntake:
    """Build requests from explicitly confirmed membership and reviewed drafts."""

    mode: pn.widgets.RadioButtonGroup
    folder: pn.widgets.TextInput
    add_button: pn.widgets.Button
    browser: pn.widgets.FileSelector
    browse_root_select: pn.widgets.Select
    browse_notice: pn.pane.HTML
    add_selected_button: pn.widgets.Button
    folder_shortcuts: FolderShortcuts
    add_current_button: pn.widgets.Button
    load_status: pn.pane.HTML
    _queue: list[str]
    _load_cancelled: bool
    _errors: list[str]
    selection: MembershipSelection
    item_checks: dict[str, AccessibleCheckbox]
    _syncing: bool
    cohort_rows: pn.Column
    reference_rows: pn.Column
    reference_heading: pn.pane.HTML
    items_list: pn.Column
    _no_items: pn.pane.HTML
    confirm_button: pn.widgets.Button
    notice: pn.pane.HTML
    sif_exclusions: pn.Column
    members: pn.pane.HTML
    shared_form: SubmitForm
    pending_notices: tuple[pn.pane.HTML, ...]
    settings_status: pn.pane.HTML
    background_tabs: pn.Tabs
    bars: dict[str, CohortBar]
    bounds_row: pn.Row
    applied_ranges: pn.pane.HTML
    settings_area: pn.Column
    background: pn.Column
    discover_all_button: pn.widgets.Button
    copy_regions_button: pn.widgets.Button
    align_regions_button: pn.widgets.Button
    alignment_preview: pn.pane.HTML
    copy_source: pn.pane.HTML
    discovery_status: pn.pane.HTML
    discovery_tabs: pn.Tabs
    discovery: pn.Column
    assessment_workers: pn.widgets.Select
    align_before_assessment: AccessibleCheckbox
    assessment_form: SubmitForm
    assess_all_button: pn.widgets.Button
    accept_all_button: pn.widgets.Button
    accept_scope: pn.pane.HTML
    run_readiness: pn.pane.HTML
    models_status: pn.pane.HTML
    decision_list: pn.pane.HTML
    model_tabs: pn.Tabs
    models: pn.Column

    def __init__(self, comparison: ComparisonState) -> None:
        self.comparison = comparison
        self.items: dict[str, IntakeItem] = {}
        self.spot_selections: dict[str, SpotSelection] = {}
        self.admissions: dict[str, AdmissionResult] = {}
        self._confirmed_items: dict[str, IntakeItem] = {}
        self.folders: set[Path] = set()
        self.confirmed: tuple[str, ...] = ()
        self.reviews: dict[str, CohortReview] = {}
        self._plan_digest_cache: dict[str, tuple[ResolvedAnalysisPlan, str]] = {}
        self._assessment_pool: AssessmentPool | None = None
        self.loader = SessionState()
        self._loading: Path | None = None
        self._admission: AdmissionResult | None = None
        self._subscribers: list[Callable[[], None]] = []
        self._plans = TemporaryDirectory(prefix="sers-panel-comparison-")
        css = [theme.component_css()]
        intake_folders.build_selection(self, css)
        #: Confirmed applied cohorts in tab order: tab ``i`` shows ``_tab_keys[i]``.
        self._tab_keys: tuple[str, ...] = ()
        #: The last run of each batch action: cohort key -> (outcome code, text).
        self.outcomes: dict[str, dict[str, tuple[str, str]]] = {
            action: {} for action in ("settings", "discovery", "copy", "align", "assess", "accept")
        }
        self._alerts: dict[str, str] = dict.fromkeys(self.outcomes, "")
        intake_controls.build_background(self, css)
        intake_controls.build_discovery(self, css)
        intake_controls.build_models(self, css)
        self._layout = intake_folders.selection_layout(self, css)
        self.loader.subscribe(self._loaded)
        self.mode.param.watch(lambda _event: self._notify(), "value")
        self.comparison.subscribe(self._notify)
        self.render()

    @property
    def multiple(self) -> bool:
        return self.mode.value == "multiple"

    @property
    def membership_current(self) -> bool:
        return (
            bool(self.confirmed) and set(self.selection.value) == set(self.confirmed)
            and all(
                key not in self.spot_selections
                or set(self.spot_selections[key].value) == set(
                    self._confirmed_items.get(key, self.items[key]).entry.member_paths
                )
                for key in self.confirmed
            )
        )

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def _notify(self) -> None:
        self.render()
        for callback in self._subscribers:
            callback()

    @property
    def intake_busy(self) -> bool:
        """A dataset folder is loading or still waiting in the add queue."""
        return bool(self.loader.busy or self._loading is not None or self._queue)

    def _applied_reviews(self) -> tuple[tuple[str, CohortReview], ...]:
        return tuple((key, self.reviews[key]) for key in self._tab_keys)

    def _finish(self, action: str, outcomes: dict[str, tuple[str, str]], alert: str = "") -> None:
        self.outcomes[action] = outcomes
        self._alerts[action] = alert
        self._notify()

    @staticmethod
    def _started(review: CohortReview, text: str) -> tuple[str, str]:
        return ("failed", review.state.notice) if review.state.notice else ("started", text)

    _add = intake_folders.add
    _add_selected = intake_folders.add_selected
    _on_browse_root = intake_folders.on_browse_root
    _navigate_folder = intake_folders.navigate_folder
    _on_browse_path = intake_folders.on_browse_path
    _render_browse_notice = intake_folders.render_browse_notice

    _start = intake_loading.start
    cancel_intake = intake_loading.cancel_intake
    _validated_folder = intake_loading.validated_folder
    _next = intake_loading.load_next
    _show_errors = intake_loading.show_errors
    _load_folder = intake_loading.load_folder
    _loaded = intake_loading.loaded
    _add_admission = intake_loading.add_admission
    _review_sif_exclusions = intake_loading.review_sif_exclusions

    _add_rows = intake_membership.add_rows
    _on_check = intake_membership.on_check
    _on_selection = intake_membership.on_selection
    _on_spots = intake_membership.on_spots
    _selected_item = intake_membership.selected_item
    _confirm = intake_membership.confirm
    _label = intake_membership.label
    blocked_reason = intake_membership.blocked_reason
    build_request = intake_membership.build_request
    confirmed_membership = intake_membership.confirmed_membership
    plan_digests = intake_membership.plan_digests

    _before_apply_all = intake_discovery.before_apply_all
    _apply_all = intake_discovery.apply_all
    _discover_skip_reason = staticmethod(intake_discovery.discover_skip_reason)
    _discover_all = intake_discovery.discover_all
    _alignment_changes = intake_discovery.alignment_changes
    _alignment_text = intake_discovery.alignment_text
    _align_regions = intake_discovery.align_regions

    _copy_source_key = intake_copy.copy_source_key
    _copy_targets = intake_copy.copy_targets
    _copy_blocked_reason = intake_copy.copy_blocked_reason
    _copy_regions = intake_copy.copy_regions
    _copy_into = staticmethod(intake_copy.copy_into)

    _assess_skip_reason = staticmethod(intake_assessment.assess_skip_reason)
    _assess_all = intake_assessment.assess_all
    _accept_skip_reason = staticmethod(intake_assessment.accept_skip_reason)
    _unambiguous_regions = staticmethod(intake_assessment.unambiguous_regions)
    _accept_all = intake_assessment.accept_all

    accept_scope_counts = intake_readiness.accept_scope_counts
    run_readiness_counts = intake_readiness.run_readiness_counts
    _render_accept_scope = intake_readiness.render_accept_scope
    _ca_window_html = intake_readiness.ca_window_html
    _render_run_readiness = intake_readiness.render_run_readiness
    _decision_rows = intake_readiness.decision_rows

    _outcome_html = intake_outcomes.outcome_html
    _render_batch = intake_outcomes.render_batch
    _render_range = intake_outcomes.render_range
    render = intake_outcomes.render

    def layout(self) -> pn.Column:
        return self._layout

    def close(self) -> None:
        self._plan_digest_cache.clear()
        if self._assessment_pool is not None:
            self._assessment_pool.close()
        self.loader.close()
        for review in self.reviews.values():
            review.close()
        self._plans.cleanup()
