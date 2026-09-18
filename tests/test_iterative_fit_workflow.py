from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from threading import Event

import pytest

import sers_core.config as plan_config
from sers_core.config import build_analysis_plan_draft, resolve_analysis_plan
from sers_core.fitters import build_region_assessment_scope
from sers_core.session_workflow import SessionWorkflow
from sers_core.pipeline import (
    ProjectBaselineProvider, _assessment_bundle_matches_current_inputs,
    _build_staged_region_input, _prepare_staged_working_records,
    run_analysis_on_records,
)
from sers_core.types import ModelChoice

from iterative_fit_fixtures import DEEP_COHORT_FILE_SHA256, write_deep_cohort


def _thaw(value):
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: _thaw(item) for key, item in value}
        return [_thaw(item) for item in value]
    return value


def _frozen_workflow(tmp_path):
    source, hashes = write_deep_cohort(tmp_path)
    assert source == tmp_path / "iterative-fit-cohort"
    workflow = SessionWorkflow()
    workflow.configure(
        str(source), 2200, 2248, "endpoint",
        assessment_fit_attempts=1, assessment_fit_maxfev=1,
    )
    workflow.discover()
    candidate_ids = tuple(item.candidate_id for item in workflow.draft.candidates.candidates)
    assert len(candidate_ids) == 3
    workflow.select_candidates(candidate_ids, merge=True)
    return workflow, source, hashes


def _assess_and_request(workflow):
    workflow.assess()
    current = workflow.draft
    region = current.selected_regions[0]
    assert current.recommendations[0].status == "no_eligible_model"
    assert plan_config.can_iterative_refit_region(current, region.region_id)
    recovered = workflow.refit_region(region.region_id)
    return current, recovered, region


def test_iterative_refit_plan_transform_is_same_scope_once_only(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    current, recovered, region = _assess_and_request(workflow)

    assert recovered.lifecycle == "awaiting_decisions"
    assert recovered.selected_regions == current.selected_regions
    assert recovered.partial_decisions == ()
    assert recovered.recommendations[0].status == "ambiguous"
    assert recovered.recommendations[0].recommendation == ModelChoice("pseudo_voigt", 3)
    provenance = _thaw(recovered.preprocessing_provenance)
    request = provenance["iterative_refit"]["regions"][region.region_id][0]
    assert request["bounds_cm1"] == list(region.bounds_cm1)
    assert request["candidate_ids"] == list(region.candidate_ids)
    assert request["requested_max_rounds"] == 6
    assert len(request["attempts"]) == 1
    assert request["attempts"][0]["outcome"] == "recovered"
    assert not plan_config.can_iterative_refit_region(recovered, region.region_id)
    with pytest.raises(ValueError, match="no eligible model|completed iterative refit"):
        plan_config.iterative_refit_region(recovered, region.region_id)


def test_real_pipeline_recovery_audit_hash_and_final_reuse(tmp_path) -> None:
    workflow, source, hashes = _frozen_workflow(tmp_path)
    current, recovered, region = _assess_and_request(workflow)
    assert hashes == DEEP_COHORT_FILE_SHA256
    assert {sha256(path.read_bytes()).hexdigest() for path in source.glob("*.asc")} == set(hashes)
    assert recovered.selected_regions[0].bounds_cm1 == (2200.0, 2248.0)
    assert recovered.candidates.record_ids == current.candidates.record_ids
    assert recovered.candidates.record_digests == current.candidates.record_digests

    repeated = workflow._run_pipeline(recovered, assessment_only=True).draft
    assert repeated.content_sha256 == recovered.content_sha256
    assert workflow._run_pipeline(recovered, assessment_only=True).draft.content_sha256 == recovered.content_sha256
    recommendation = recovered.recommendations[0]
    working = _prepare_staged_working_records(
        workflow.records, workflow.config, recovered.acquisition_profile,
        cancel_check=None,
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=recovered.acquisition_profile.discovery.maximum_spacing_ratio
    )
    region_input = _build_staged_region_input(
        working, region, recovered, provider, cancel_check=None,
    )
    records_by_id = {record.filepath: record for record in working}
    scope_options = dict(
        random_seed=workflow.config.random_seed,
        fit_attempts=workflow.config.assessment_fit_attempts,
        fit_tolerance=workflow.config.assessment_fit_tolerance,
        fit_maxfev=workflow.config.assessment_fit_maxfev,
    )
    default_digest = build_region_assessment_scope(
        region, region_input, recovered.acquisition_profile, records_by_id,
        **scope_options,
    )[2]
    explicit_default_digest = build_region_assessment_scope(
        region, region_input, recovered.acquisition_profile, records_by_id,
        assessment_max_rounds=3, **scope_options,
    )[2]
    recovery_digest = build_region_assessment_scope(
        region, region_input, recovered.acquisition_profile, records_by_id,
        assessment_max_rounds=6, **scope_options,
    )[2]
    assert default_digest == explicit_default_digest
    assert recovery_digest == recommendation.assessment_input_sha256
    assert recovery_digest != default_digest
    provenance = _thaw(recovered.preprocessing_provenance)
    attempt = provenance["iterative_refit"]["regions"][region.region_id][0]["attempts"][0]
    assert attempt["assessment_input_sha256"] == recommendation.assessment_input_sha256
    matrix = next(
        matrix
        for alternative in attempt["alternatives"]
        if alternative["choice_id"] == "pseudo_voigt_3"
        for matrix in alternative["matrices"]
    )
    assert 4 <= matrix["optimization_rounds"] <= 6
    assert len(matrix["round_history"]) == matrix["optimization_rounds"]
    assert matrix["optimization_termination"] == "eligible"
    json.dumps(attempt, allow_nan=False)
    assert any(
        not alternative["eligible"]
        and any(item["optimization_termination"] == "round_limit" for item in alternative["matrices"])
        for alternative in attempt["alternatives"]
    )
    changed_region = replace(region, bounds_cm1=(2200.0, 2247.0))
    assert plan_config.iterative_refit_max_rounds(
        recovered.preprocessing_provenance, changed_region,
    ) == 3

    independent = SessionWorkflow()
    independent.configure(
        str(source), 2200, 2248, "endpoint",
        assessment_fit_attempts=1, assessment_fit_maxfev=1,
    )
    independent.discover()
    independent.select_candidates(
        tuple(item.candidate_id for item in independent.draft.candidates.candidates),
        merge=True,
    )
    independent.assess()
    independent.refit_region(independent.draft.selected_regions[0].region_id)
    assert independent.draft.content_sha256 == recovered.content_sha256

    with pytest.raises(ValueError, match="fitting"):
        run_analysis_on_records(
            workflow.records,
            replace(workflow.config, assessment_fit_maxfev=2),
            recovered,
            assessment_only=True,
        )

    workflow.decide(region.region_id, ModelChoice("pseudo_voigt", 3))
    resolved = resolve_analysis_plan(workflow.draft)
    assert _assessment_bundle_matches_current_inputs(
        resolved,
        {region.region_id: region_input},
        working,
        workflow.config,
    )
    result = workflow.run_final()
    assert result.plan is not None and result.draft is None


def test_session_cancel_refuses_refit_publication(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    original = workflow.draft
    region_id = original.selected_regions[0].region_id
    entered, release = Event(), Event()
    actual_assess = workflow.controller._assess_regions

    def gated_assess(paths, draft):
        entered.set()
        assert release.wait(5)
        return actual_assess(paths, draft)

    workflow.controller._assess_regions = gated_assess
    workflow.start(lambda: workflow.refit_region(region_id), "Iterative refit")
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    workflow.poll()
    assert workflow.draft is original
    assert not workflow.busy


def test_session_stale_generation_refuses_refit_publication(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    entered, release = Event(), Event()
    actual_assess = workflow.controller._assess_regions

    def gated_assess(paths, draft):
        entered.set()
        assert release.wait(5)
        return actual_assess(paths, draft)

    workflow.controller._assess_regions = gated_assess
    workflow.start(lambda: workflow.refit_region(workflow.draft.selected_regions[0].region_id), "Iterative refit")
    assert entered.wait(5)
    workflow.reset()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    workflow.poll()
    assert workflow.draft is None


def test_other_region_assessment_is_unchanged_by_targeted_refit(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    first = workflow.draft.selected_regions[0]
    second = replace(first, region_id="region-2", rationale="Independent unchanged region.")
    workflow.controller._publish(build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=workflow.draft.acquisition_profile,
        candidates=workflow.draft.candidates,
        selected_regions=(first, second),
        preprocessing_provenance=workflow.draft.preprocessing_provenance,
    ))
    workflow.assess()
    before = {item.region_id: item for item in workflow.draft.recommendations}
    assert before["region-1"].status == "no_eligible_model"
    assert before["region-2"].status == "no_eligible_model"
    workflow.refit_region("region-1")
    after = {item.region_id: item for item in workflow.draft.recommendations}
    assert after["region-1"].status != "no_eligible_model"
    assert after["region-2"] == before["region-2"]


def test_source_and_profile_changes_drop_pending_recovery_scope(tmp_path) -> None:
    workflow, _, _ = _frozen_workflow(tmp_path)
    workflow.assess()
    region_id = workflow.draft.selected_regions[0].region_id
    workflow.controller.iterative_refit_region(region_id)
    assert "iterative_refit" in _thaw(workflow.draft.preprocessing_provenance)

    changed_profile = workflow.controller.with_advanced_overrides({"step_cm1": 4.0})
    assert "iterative_refit" not in _thaw(changed_profile.draft.preprocessing_provenance)

    workflow.controller.invalidate_for_source_change(("different-source",))
    assert workflow.draft.lifecycle == "needs_discovery"
    assert "iterative_refit" not in _thaw(workflow.draft.preprocessing_provenance)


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
