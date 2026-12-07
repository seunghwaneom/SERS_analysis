"""Batch settings are captured before independent workflow threads start."""
from threading import Event

from test_explorer_staged import _recommendation
from test_panel_comparison_intake import (
    _confirmed_reviews, _discover_all, _publish, intake,
)


def test_batch_uses_one_submitted_pool_and_cohort_options(intake, tmp_path, monkeypatch):
    reviews = _confirmed_reviews(intake, tmp_path, ("20260804", "20260805"))
    _discover_all(intake, reviews)
    entered = [Event(), Event()]
    release = Event()
    runners = []
    for index, review in enumerate(reviews):
        workflow = review.state.workflow
        workflow.add_candidate_regions((workflow.draft.candidates.candidates[0].candidate_id,))
        workflow.controller._assess_regions = lambda _paths, draft: tuple(
            _recommendation(region.region_id) for region in draft.selected_regions
        )
        original = workflow.assess
        def assess(*, runner, original=original, index=index):
            runners.append(runner)
            entered[index].set()
            assert release.wait(10)
            return original(runner=runner)
        monkeypatch.setattr(workflow, "assess", assess)
        review.state.refresh(force=True)
    reviews[1].models.covariance_conditioning_select.value = "column_scaled"
    reviews[1].models.width_parametrization_select.value = "fwhm"
    intake.assessment_workers.value = 2
    try:
        intake.assess_all_button.clicks += 1
        assert all(event.wait(10) for event in entered)
        assert intake.assessment_workers.disabled
        assert intake.align_before_assessment.disabled
        intake.assessment_workers.value = 8
        intake.align_before_assessment.value = False
        reviews[1].models.width_parametrization_select.value = "sigma"
        assert intake.assessment_form.value == {"workers": 2, "align_regions": True}
        assert runners[0] is runners[1]
        assert runners[0].workers == 2
        # No processes are started when the controller's assessment seam is replaced.
        assert runners[0]._executor is None
    finally:
        release.set()
        for review in reviews:
            _publish(review.state)
    assert not intake.assessment_workers.disabled
    assert all(review.state.workflow.draft.lifecycle == "assessed" for review in reviews)
    assert reviews[0].state.workflow.fit_options == {
        "covariance_conditioning": "column_scaled",
        "width_parametrization": "sigma",
        "voltage_solver": "dense_exact",
        "noise_model": "roi_first_diff_mad",
    }
    assert reviews[1].state.workflow.fit_options == {
        "covariance_conditioning": "column_scaled",
        "width_parametrization": "fwhm",
        "voltage_solver": "dense_exact",
        "noise_model": "roi_first_diff_mad",
    }
