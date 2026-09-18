from dataclasses import replace
import tkinter as tk

import pytest

from sers_core.config import build_analysis_plan_draft, candidate_region_bounds
from sers_core.scenarios import analysis_plan_to_dict
from sers_local_gui.app import AnalysisController, SersGuiApp
from sers_local_gui.cc_comparison import build_cc_fit_settings, build_cc_peak_selection, default_advanced_settings_json
from sers_local_gui.state import create_gui_state
from tests.test_cc_gui_integration import _selected_peak_draft
from tests.test_local_gui_workflow import _assessed_multi_region_draft, _draft_result, _numerically_recoverable_draft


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


def test_completed_refit_keeps_second_region_and_reports_exhaustion():
    base = _assessed_multi_region_draft()
    rejected = replace(_numerically_recoverable_draft().recommendations[0], region_id="region-2")
    initial = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=base.acquisition_profile,
        candidates=base.candidates, selected_regions=base.selected_regions,
        recommendations=(base.recommendations[0], rejected), preprocessing_provenance={},
    )
    app = object.__new__(SersGuiApp)
    app.state = create_gui_state(tk.Tcl(), "D:/synthetic")
    app.state.workflow.draft = initial
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app.state.workflow.decision_region_var.set("region-2")
    app._is_busy = lambda: False
    requested = app.controller.refit_active_region()
    assert app.state.workflow.decision_region_var.get() == ""
    provenance = analysis_plan_to_dict(requested)["preprocessing_provenance"]
    provenance["iterative_refit"]["regions"]["region-2"][0]["attempts"].append({
        "attempt": 1, "assessment_input_sha256": "b" * 64,
        "status": "no_eligible_model", "outcome": "exhausted",
        "alternatives": [{"eligible": False, "matrices": [{"optimization_rounds": 6}]}],
    })
    completed = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=requested.acquisition_profile,
        candidates=requested.candidates, selected_regions=requested.selected_regions,
        recommendations=initial.recommendations, preprocessing_provenance=provenance,
    )
    result = _draft_result(completed)
    app.state.last_result = result
    app.controller.publish(result)
    assert app.state.workflow.decision_region_var.get() == "region-2"
    assert app.state.workflow.draft.selected_regions == initial.selected_regions
    assert app.state.workflow.decision_choice_var.get() == ""
    assert app.controller.can_run is False
    hint = app._workflow_hint(3)
    assert "region-2" in hint and "6 rounds" in hint
    assert "no eligible model" in hint and "disabled" in hint
