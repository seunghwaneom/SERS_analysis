from hashlib import sha256
import json
from threading import Event

import pytest

import sers_core.session_workflow as workflow_module
from sers_core.config import build_analysis_plan_draft
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import AnalysisPlanDraft, AnalysisResult, ResolvedAnalysisPlan
from tests.test_explorer_staged import _final_region_results
from tests.test_session_workflow import (
    _native_export_workflow,
    _recommendation,
    _selection_workflow,
    configured,
    wait_until_idle,
)


@pytest.fixture
def selected_workflow(tmp_path):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-b",))
    yield workflow
    workflow.close()


def _capture_pipeline(monkeypatch):
    calls = []

    def capture(records, config, plan, **kwargs):
        calls.append((config, dict(kwargs)))
        if isinstance(plan, AnalysisPlanDraft):
            assessed = build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                suggested_regions=plan.suggested_regions,
                selected_regions=plan.selected_regions,
                recommendations=tuple(
                    _recommendation(region.region_id)
                    for region in plan.selected_regions
                ),
                preprocessing_provenance=plan.preprocessing_provenance,
            )
            return AnalysisResult(
                records=tuple(records), raw_records=tuple(records),
                draft=assessed, plan=None, region_results=(), diagnostics={},
            )
        assert isinstance(plan, ResolvedAnalysisPlan)
        return AnalysisResult(
            records=tuple(records), raw_records=tuple(records),
            draft=None, plan=plan, region_results=_final_region_results(plan),
            diagnostics={},
        )

    monkeypatch.setattr(workflow_module, "run_analysis_on_records", capture)
    return calls


def test_fit_options_defaults_are_detached_and_reset_by_configure(tmp_path, selected_workflow):
    fresh = SessionWorkflow()
    try:
        assert fresh.fit_options == {
            "covariance_conditioning": "column_scaled",
            "width_parametrization": "sigma",
            "voltage_solver": "dense_exact",
            "noise_model": "roi_first_diff_mad",
        }
        assert fresh.extra_search_prior is None
        assert fresh.extra_search_comparison is None
    finally:
        fresh.close()
    before = selected_workflow.draft
    exposed = selected_workflow.fit_options
    exposed["width_parametrization"] = "fwhm"
    assert selected_workflow.fit_options["width_parametrization"] == "sigma"
    selected_workflow.set_fit_options(
        covariance_conditioning="raw", width_parametrization="fwhm",
    )
    assert selected_workflow.draft is before
    assert analysis_plan_to_dict(selected_workflow.draft) == analysis_plan_to_dict(before)
    selected_workflow.configure(str(tmp_path), 2200, 2280)
    assert selected_workflow.fit_options == fresh.fit_options


@pytest.mark.parametrize(
    "conditioning,width,solver,noise",
    [
        ("invalid", "sigma", "dense_exact", "roi_first_diff_mad"),
        ("column_scaled", "invalid", "dense_exact", "roi_first_diff_mad"),
        ("column_scaled", "sigma", "invalid", "roi_first_diff_mad"),
        ("column_scaled", "sigma", "dense_exact", "invalid"),
    ],
)
def test_set_fit_options_rejects_unknown_values(selected_workflow, conditioning, width, solver, noise):
    before = selected_workflow.draft
    with pytest.raises(ValueError, match="must be one of"):
        selected_workflow.set_fit_options(
            covariance_conditioning=conditioning,
            width_parametrization=width,
            voltage_solver=solver,
            noise_model=noise,
        )
    assert selected_workflow.draft is before
    assert selected_workflow.fit_options == {
        "covariance_conditioning": "column_scaled",
        "width_parametrization": "sigma",
        "voltage_solver": "dense_exact",
        "noise_model": "roi_first_diff_mad",
    }


@pytest.mark.parametrize("lifecycle", ["needs_discovery", "discovered", "assessed", "awaiting_decisions"])
def test_set_fit_options_requires_selected_regions(tmp_path, monkeypatch, lifecycle):
    workflow = configured(tmp_path) if lifecycle == "needs_discovery" else _selection_workflow(tmp_path)
    try:
        if lifecycle in {"assessed", "awaiting_decisions"}:
            workflow.select_candidates(("candidate-b",))
            _capture_pipeline(monkeypatch)
            workflow.assess()
            if lifecycle == "awaiting_decisions":
                prior = workflow.draft
                controller = workflow.controller
                assert isinstance(prior, AnalysisPlanDraft)
                assert controller is not None
                controller._publish(build_analysis_plan_draft(
                    lifecycle="awaiting_decisions",
                    acquisition_profile=prior.acquisition_profile,
                    candidates=prior.candidates,
                    suggested_regions=prior.suggested_regions,
                    selected_regions=prior.selected_regions,
                    recommendations=prior.recommendations,
                    preprocessing_provenance=prior.preprocessing_provenance,
                ))
        before = workflow.draft
        with pytest.raises(ValueError, match="Select regions"):
            workflow.set_fit_options(
                covariance_conditioning="raw", width_parametrization="sigma",
            )
        assert workflow.draft is before
    finally:
        workflow.close()


@pytest.mark.parametrize(
    "conditioning,width,solver,noise,expected",
    [
        ("raw", "sigma", "lsmr", "roi_first_diff_mad", {}),
        ("column_scaled", "sigma", "dense_exact", "roi_first_diff_mad", {
            "covariance_conditioning": "column_scaled", "voltage_solver": "dense_exact",
        }),
        ("raw", "fwhm", "lsmr", "flank_ar1_profile", {
            "width_parametrization": "fwhm", "noise_model": "flank_ar1_profile",
        }),
        ("column_scaled", "fwhm", "dense_exact", "flank_ar1_profile", {
            "covariance_conditioning": "column_scaled", "width_parametrization": "fwhm",
            "voltage_solver": "dense_exact", "noise_model": "flank_ar1_profile",
        }),
    ],
)
def test_only_nondefault_options_reach_assessment_extra_search_and_final(
    selected_workflow, monkeypatch, conditioning, width, solver, noise, expected,
):
    calls = _capture_pipeline(monkeypatch)
    selected_workflow.set_fit_options(
        covariance_conditioning=conditioning, width_parametrization=width,
        voltage_solver=solver, noise_model=noise,
    )
    selected_workflow.assess()
    selected_workflow.extra_search()
    recommendation, = selected_workflow.draft.recommendations
    selected_workflow.decide(recommendation.region_id, recommendation.recommendation)
    selected_workflow.run_final()
    assert len(calls) == 3
    assert [kwargs["assessment_only"] for _config, kwargs in calls] == [True, True, False]
    for _config, kwargs in calls:
        forwarded = {name: kwargs[name] for name in selected_workflow.fit_options if name in kwargs}
        assert forwarded == expected
    assert [config.assessment_fit_attempts for config, _kwargs in calls] == [2, 4, 4]
    assert [config.assessment_fit_maxfev for config, _kwargs in calls] == [1200, 2400, 2400]


def test_extra_search_guards_leave_the_prior_draft_unchanged(selected_workflow, monkeypatch):
    before = selected_workflow.draft
    with pytest.raises(ValueError, match="at least 2"):
        selected_workflow.extra_search(1)
    with pytest.raises(ValueError, match="Assess selected regions"):
        selected_workflow.extra_search()
    assert selected_workflow.draft is before
    _capture_pipeline(monkeypatch)
    selected_workflow.assess()
    recommendation, = selected_workflow.draft.recommendations
    selected_workflow.decide(recommendation.region_id, recommendation.recommendation)
    before = selected_workflow.draft
    with pytest.raises(ValueError, match="partial decisions"):
        selected_workflow.extra_search()
    assert selected_workflow.draft is before
    assert selected_workflow.extra_search_prior is None
    assert selected_workflow.extra_search_comparison is None


@pytest.mark.parametrize("action", ["configure", "select_candidates", "select_manual_region", "assess"])
def test_extra_search_evidence_is_cleared_on_new_assessment_or_selection(
    tmp_path, selected_workflow, monkeypatch, action,
):
    _capture_pipeline(monkeypatch)
    selected_workflow.assess()
    selected_workflow.extra_search()
    assert selected_workflow.extra_search_prior is not None
    assert selected_workflow.extra_search_comparison is not None
    if action == "configure":
        selected_workflow.configure(str(tmp_path), 2200, 2280)
    elif action == "assess":
        prior = selected_workflow.draft
        selected_workflow.controller._publish(build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=prior.acquisition_profile,
            candidates=prior.candidates, selected_regions=prior.selected_regions,
            preprocessing_provenance=prior.preprocessing_provenance,
        ))
        selected_workflow.assess()
    else:
        selected_workflow.controller.preview((str(tmp_path),))
        if action == "select_candidates":
            selected_workflow.select_candidates(("candidate-b",))
        else:
            selected_workflow.select_manual_region(2250, 2260)
    assert selected_workflow.extra_search_prior is None
    assert selected_workflow.extra_search_comparison is None


@pytest.mark.parametrize("action", ["set_fit_options", "extra_search"])
def test_fit_actions_publish_worker_state_only_from_poll(selected_workflow, monkeypatch, action):
    _capture_pipeline(monkeypatch)
    if action == "extra_search":
        selected_workflow.assess()
    before = selected_workflow.draft
    entered, release = Event(), Event()

    def operation():
        if action == "extra_search":
            selected_workflow.extra_search()
        else:
            selected_workflow.set_fit_options(
                covariance_conditioning="column_scaled", width_parametrization="fwhm",
            )
        entered.set()
        assert release.wait(5)

    selected_workflow.start(operation, action)
    try:
        assert entered.wait(5)
        assert selected_workflow.draft is before
        assert selected_workflow.extra_search_prior is None
        assert selected_workflow.fit_options["width_parametrization"] == "sigma"
        with pytest.raises(ValueError, match="current operation"):
            selected_workflow.set_fit_options(
                covariance_conditioning="raw", width_parametrization="sigma",
            )
        with pytest.raises(ValueError, match="current operation"):
            selected_workflow.extra_search()
    finally:
        release.set()
        wait_until_idle(selected_workflow)
    assert selected_workflow.error is None
    if action == "extra_search":
        assert selected_workflow.extra_search_prior is before
    else:
        assert selected_workflow.fit_options["width_parametrization"] == "fwhm"


def test_extra_search_retains_real_assessment_and_changes_its_digest(tmp_path):
    workflow, _source, _x, _hashes, _card, _choice, _result = _native_export_workflow(tmp_path)
    try:
        workflow.load_native_records()
        discovered = workflow.discover()
        assert isinstance(discovered, AnalysisPlanDraft)
        candidates = discovered.candidates
        assert candidates is not None
        candidate = min(
            candidates.candidates,
            key=lambda item: abs(item.center_cm1 - 2240),
        )
        workflow.select_candidates((candidate.candidate_id,))
        workflow.set_fit_options(
            covariance_conditioning="column_scaled", width_parametrization="fwhm",
        )
        prior = workflow.assess()
        assert isinstance(prior, AnalysisPlanDraft)
        prior_payload = analysis_plan_to_dict(prior)
        expected_hash = sha256(json.dumps(
            prior_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        new = workflow.extra_search()
        controller = workflow.controller
        assert controller is not None
        assert new is workflow.draft and new is controller.draft
        assert workflow.extra_search_prior is prior
        assert analysis_plan_to_dict(prior) == prior_payload
        comparison = workflow.extra_search_comparison
        assert isinstance(comparison, dict)
        assert comparison["prior_plan_sha256"] == expected_hash
        attempts, maxfev = comparison["fit_attempts"], comparison["fit_maxfev"]
        assert isinstance(attempts, dict) and isinstance(maxfev, dict)
        assert attempts == {"prior": 2, "new": 4}
        assert maxfev == {"prior": 1200, "new": 2400}
        assert prior.recommendations[0].assessment_input_sha256 != new.recommendations[0].assessment_input_sha256
        attempts["new"] = 999
        assert workflow.extra_search_comparison != comparison
        recommendation, = new.recommendations
        choice = recommendation.recommendation or recommendation.assessments[0].choice
        workflow.decide(recommendation.region_id, choice)
        assert workflow.run_final().plan is not None
    finally:
        workflow.close()


def test_reassess_with_fit_options_reassesses_undecided_and_rejects_decided(selected_workflow, monkeypatch):
    calls = _capture_pipeline(monkeypatch)
    selected_workflow.assess()
    assert len(calls) == 1
    reassessed = selected_workflow.reassess_with_fit_options(
        covariance_conditioning="raw", width_parametrization="fwhm",
        voltage_solver="lsmr", noise_model="flank_ar1_profile",
    )
    assert reassessed.lifecycle == "assessed"
    assert len(calls) == 2
    assert calls[1][1]["width_parametrization"] == "fwhm"
    assert calls[1][1]["noise_model"] == "flank_ar1_profile"
    recommendation, = reassessed.recommendations
    selected_workflow.decide(recommendation.region_id, recommendation.recommendation)
    with pytest.raises(ValueError, match="decisions"):
        selected_workflow.reassess_with_fit_options(
            covariance_conditioning="column_scaled", width_parametrization="sigma",
        )
