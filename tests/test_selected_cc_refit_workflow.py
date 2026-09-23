from dataclasses import replace
import tkinter as tk
from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft, candidate_region_bounds
from sers_local_gui.app import AnalysisController, SersGuiApp
from sers_local_gui.cc_comparison import (
    build_cc_fit_settings, build_cc_peak_selection, default_advanced_settings_json,
)
from sers_local_gui.state import create_gui_state
from tests.test_cc_gui_integration import _selected_peak_draft
from tests.test_local_gui_workflow import _assessed_multi_region_draft


@pytest.mark.parametrize("count", (2, 3, 4))
def test_selected_cc_components_preserve_intervals_and_allow_optional_cn(count):
    draft = _selected_peak_draft((2225.0, 2240.0, 2270.0), extra_selected=count == 4)
    ids = tuple(f"peak-{index + 1}" for index in range(count))
    selection = build_cc_peak_selection(
        draft, {"lower_cc": "peak-1", "upper_cc": "peak-2"},
        selected_cc_candidate_ids=ids, joint_center_order=True,
    )
    settings = build_cc_fit_settings(
        selection, instrument_sigma_text="1.3", noise_sigma_text="0.25",
        advanced_json=default_advanced_settings_json(),
    )
    assert selection.candidate_ids == ids
    assert len(settings.center_bounds_cm1) == count
    assert settings.cc_center_constraint_policy == "ordered"
    assert len(settings.cc_ordered_component_indices) == count
    assert "CN nuisance" not in settings.component_labels
    candidates = {item.candidate_id: item for item in draft.candidates.candidates}
    for role in selection.roles:
        region = next(region for region in draft.selected_regions if role.candidate_id in region.candidate_ids)
        low, high = candidate_region_bounds(
            draft.acquisition_profile, (candidates[role.candidate_id],), draft.candidates.search_range_cm1,
        )
        assert role.center_bounds_cm1 == (max(low, region.bounds_cm1[0]), min(high, region.bounds_cm1[1]))
    assert selection.center_bounds_cm1[0][1] > selection.center_bounds_cm1[1][0]


def test_failed_second_region_preserves_first_and_requires_reselection():
    base = _assessed_multi_region_draft()
    failed = replace(base.recommendations[1], status="fit_failed", recommendation=None,
        assessments=tuple(replace(item, eligible=False, fit_status="fit_failed",
                                  rejection_reasons=(), warning_codes=())
                          for item in base.recommendations[1].assessments))
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=base.acquisition_profile,
        candidates=base.candidates, selected_regions=base.selected_regions,
        recommendations=(base.recommendations[0], failed),
        preprocessing_provenance=base.preprocessing_provenance,
    )
    state = create_gui_state(tk.Tcl(), "D:/synthetic")
    state.workflow.draft = draft
    controller = AnalysisController(SimpleNamespace(state=state))
    controller.sync_decision_controls()
    state.workflow.decision_region_var.set("region-2")
    controller.sync_decision_choice()
    assert tuple(state.workflow.decision_choices_var.get()) == ()
    assert not controller.can_run
    assert draft.selected_regions == base.selected_regions
    assert not hasattr(controller, "refit_active_region")
    assert not hasattr(SersGuiApp, "widen_and_reassess")
