from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from threading import Event

import pytest

import sers_core.config as plan_config
from sers_core.config import resolve_analysis_plan
from sers_core.fitters import build_region_assessment_scope
from sers_core.pipeline import (
    ProjectBaselineProvider, _assessment_bundle_matches_current_inputs,
    _build_staged_region_input, _prepare_staged_working_records,
    run_analysis_on_records,
)
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import ModelChoice

from iterative_fit_fixtures import DEEP_COHORT_FILE_SHA256, write_deep_cohort


def _thaw(value):
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: _thaw(nested) for key, nested in value}
        return [_thaw(item) for item in value]
    return value


def _frozen_workflow(tmp_path):
    source, hashes = write_deep_cohort(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2248, "endpoint", assessment_fit_attempts=1, assessment_fit_maxfev=1)
    workflow.discover()
    candidate_ids = tuple(item.candidate_id for item in workflow.draft.candidates.candidates)
    assert len(candidate_ids) == 3
    workflow.select_candidates(candidate_ids, merge=True)
    return workflow, source, hashes


def test_best_finite_assessment_never_offers_iterative_refit(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    draft = workflow.draft
    assert draft.schema_version == 2
    assert draft.recommendations[0].status == "recommended"
    assert draft.recommendations[0].recommendation == ModelChoice("pseudo_voigt", 3)
    assert any(item.warning_codes for item in draft.recommendations[0].assessments)
    assert not hasattr(workflow, "refit_region")
    assert all(
        not hasattr(plan_config, name)
        for name in (
            "_iterative_refit_requests",
            "iterative_refit_request",
            "iterative_refit_max_rounds",
            "can_iterative_refit_region",
            "iterative_refit_region",
        )
    )
    assert workflow.draft.content_sha256 == draft.content_sha256
    assert "iterative_refit" not in _thaw(draft.preprocessing_provenance)


def test_real_pipeline_v2_audit_hash_and_final_reuse(tmp_path) -> None:
    workflow, source, hashes = _frozen_workflow(tmp_path)
    workflow.assess()
    draft = workflow.draft
    region = draft.selected_regions[0]
    assert hashes == DEEP_COHORT_FILE_SHA256
    assert {sha256(path.read_bytes()).hexdigest() for path in source.glob("*.asc")} == set(hashes)
    assert draft.selected_regions[0].bounds_cm1 == (2200.0, 2248.0)
    repeated = workflow._run_pipeline(draft, assessment_only=True).draft
    assert repeated.content_sha256 == draft.content_sha256

    working = _prepare_staged_working_records(workflow.records, workflow.config, draft.acquisition_profile, cancel_check=None)
    provider = ProjectBaselineProvider(maximum_spacing_ratio=draft.acquisition_profile.discovery.maximum_spacing_ratio)
    region_input = _build_staged_region_input(working, region, draft, provider, cancel_check=None)
    scope_options = dict(random_seed=workflow.config.random_seed,
                         fit_attempts=workflow.config.assessment_fit_attempts,
                         fit_tolerance=workflow.config.assessment_fit_tolerance,
                         fit_maxfev=workflow.config.assessment_fit_maxfev)
    digest = build_region_assessment_scope(region, region_input, draft.acquisition_profile,
                                           {record.filepath: record for record in working}, **scope_options)[2]
    assert digest == draft.recommendations[0].assessment_input_sha256
    audit = _thaw(draft.preprocessing_provenance)["optimization_audit"]
    assert audit["schema"] == "sers-a-optimization-audit/v2"
    assert all(item["warning_codes"] == list(assessment.warning_codes)
               for item, assessment in zip(audit["regions"][0]["choices"], draft.recommendations[0].assessments, strict=True))
    with pytest.raises(ValueError, match="fitting"):
        run_analysis_on_records(workflow.records, replace(workflow.config, assessment_fit_maxfev=2), draft, assessment_only=True)

    workflow.decide(region.region_id, ModelChoice("pseudo_voigt", 3))
    resolved = resolve_analysis_plan(workflow.draft)
    assert _assessment_bundle_matches_current_inputs(resolved, {region.region_id: region_input}, working, workflow.config)
    result = workflow.run_final()
    assert result.plan is not None and result.draft is None
    assert all(item.success and isinstance(item.warnings, tuple) for item in result.region_results[0].fits)
    assert result.diagnostics["final_optimization_audit"]["schema"] == "sers-a-optimization-audit/v2"


def test_session_cancel_refuses_assessment_publication(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    original = workflow.draft
    entered, release = Event(), Event()
    actual_assess = workflow.controller._assess_regions

    def gated_assess(paths, draft):
        entered.set()
        assert release.wait(5)
        return actual_assess(paths, draft)

    workflow.controller._assess_regions = gated_assess
    workflow.start(workflow.assess, "Assess")
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    workflow.poll()
    assert workflow.draft is original and not workflow.busy


def test_session_stale_generation_refuses_assessment_publication(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    entered, release = Event(), Event()
    actual_assess = workflow.controller._assess_regions

    def gated_assess(paths, draft):
        entered.set()
        assert release.wait(5)
        return actual_assess(paths, draft)

    workflow.controller._assess_regions = gated_assess
    workflow.start(workflow.assess, "Assess")
    assert entered.wait(5)
    workflow.reset()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    workflow.poll()
    assert workflow.draft is None


def test_reselection_invalidates_assessments_without_targeted_refit(tmp_path) -> None:
    workflow, source, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    assessed_hash = workflow.draft.content_sha256
    first = workflow.draft.selected_regions[0]
    workflow.configure(str(source), 2200, 2248, "endpoint", assessment_fit_attempts=1, assessment_fit_maxfev=1)
    workflow.discover()
    workflow.select_candidates((first.candidate_ids[0],), merge=True)
    assert workflow.draft.lifecycle == "regions_selected"
    assert workflow.draft.content_sha256 != assessed_hash
    assert workflow.draft.recommendations == () and workflow.draft.partial_decisions == ()


def test_source_and_profile_changes_drop_assessment_scope(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    old_hash = workflow.draft.content_sha256
    changed_profile = workflow.controller.with_advanced_overrides({"step_cm1": 4.0})
    assert changed_profile.draft.content_sha256 != old_hash
    assert changed_profile.draft.recommendations == ()
    workflow.controller.invalidate_for_source_change(("different-source",))
    assert workflow.draft.lifecycle == "needs_discovery"
    assert workflow.draft.recommendations == ()


def test_session_default_screening_budget_is_preserved(tmp_path) -> None:
    workflow = SessionWorkflow()
    workflow.configure(str(tmp_path), 2200, 2248)
    fitting = _thaw(workflow.draft.preprocessing_provenance)["fitting"]
    assert workflow.config.assessment_fit_attempts == fitting["assessment_fit_attempts"] == 2
    assert workflow.config.assessment_fit_maxfev == fitting["assessment_fit_maxfev"] == 1200


@pytest.mark.parametrize("attempts,maxfev", [(0, 1), (1, 0), (True, 1), (1, 1.5)])
def test_session_screening_budget_requires_positive_integers(tmp_path, attempts, maxfev) -> None:
    workflow = SessionWorkflow()
    with pytest.raises(ValueError, match="positive integer"):
        workflow.configure(str(tmp_path), 2200, 2248, assessment_fit_attempts=attempts,
                           assessment_fit_maxfev=maxfev)
