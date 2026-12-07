from concurrent.futures import CancelledError
import ast
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest

from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.config import build_analysis_plan_draft, derive_acquisition_profile
from sers_core.io import InputAdmissionError
from sers_core.potential_response_types import PotentialResponseResult
from sers_core.potential_response_reporting import PotentialFigureSelection
from sers_core.session_workflow import SessionWorkflow
from sers_core.models import pseudo_voigt
from sers_core.reporting import load_report_manifest
from sers_core.types import ModelChoice
from tests.test_explorer_staged import _candidate_set, _recommendation
from tests.test_potential_response_reporting import _figure_spec, _payload
from tests.test_session_workflow_intake import _reviewed_workflow, _settings


def test_screening_budget_defaults_are_preserved_by_the_browser_surface():
    """The two screening-budget fields keep their documented defaults.

    They are computational settings, not scientific thresholds, but they are
    recorded in the analysis history and the assessment hash, so a surface must
    not quietly start from different numbers.
    """
    from sers_panel.sections.source import SourceSection
    from sers_panel.state import SessionState

    state = SessionState(SessionWorkflow())
    try:
        widgets = SourceSection(state).form.widgets
        assert widgets["assessment_fit_attempts"].value == 2
        assert widgets["assessment_fit_maxfev"].value == 1200
    finally:
        state.workflow.close()


def test_live_recovery_routes_are_retired():
    from sers_panel.sections.models import ModelSection

    assert not hasattr(SessionWorkflow, "refit_region")
    assert not hasattr(SessionWorkflow, "widen_region")
    assert not hasattr(ModelSection, "_on_refit")
    assert not hasattr(ModelSection, "_on_widen")


def test_the_refit_audit_is_downloadable_from_the_browser_surface():
    """Historical iterative-refit evidence remains downloadable, not runnable."""
    from sers_panel.refit_audit import AUDIT_SCHEMA, build_audit
    from sers_panel.sections.models import ModelSection
    from sers_panel.state import SessionState

    state = SessionState(SessionWorkflow())
    try:
        section = ModelSection(state)
        assert section.audit_download.label == "Save iterative refit history (JSON)"
        assert section.audit_download.filename == "sers-iterative-refit-audit.json"
        # No retry has happened, so there is nothing to offer yet.
        assert section.audit_download.disabled is True
        assert section.audit_download.visible is False
        assert build_audit(None) is None
        assert AUDIT_SCHEMA == "sers-iterative-refit-audit/v1"
    finally:
        state.workflow.close()


def wait_until_idle(workflow):
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive(), workflow.status
    workflow.poll()
    assert not workflow.busy, workflow.status


def configured(tmp_path):
    workflow = SessionWorkflow()
    workflow.configure(str(tmp_path), 2200, 2280)
    return workflow


@pytest.mark.parametrize("outcome", ["success", "cancel", "failure", "reset", "close"])
def test_background_snapshot_publishes_only_from_poll(tmp_path, outcome):
    workflow = configured(tmp_path)
    original = workflow.draft
    entered, release = Event(), Event()

    def operation():
        workflow.configure(str(tmp_path), 2100, 2300)
        entered.set()
        assert release.wait(5)
        if outcome == "failure":
            raise ValueError("test failure")

    workflow.start(operation, "Configure")
    assert entered.wait(5)
    assert workflow.draft is original
    with pytest.raises(ValueError, match="current operation"):
        workflow.start(lambda: None, "Concurrent operation")
    with pytest.raises(ValueError, match="current operation"):
        workflow.configure(str(tmp_path), 2000, 2400)
    if outcome == "cancel":
        workflow.cancel()
    elif outcome == "reset":
        workflow.reset()
        assert workflow.draft is None
        assert workflow.busy
    elif outcome == "close":
        workflow.close()
        assert workflow.draft is None
    release.set()
    wait_until_idle(workflow)
    if outcome == "success":
        assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (2100, 2300)
    elif outcome in {"cancel", "failure"}:
        assert workflow.draft is original
        assert bool(workflow.error) == (outcome == "failure")
    else:
        assert workflow.draft is None
    if outcome != "close":
        workflow.start(lambda: workflow.configure(str(tmp_path), 2200, 2280), "Retry")
        wait_until_idle(workflow)
        assert workflow.error is None
        assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (2200, 2280)
    else:
        with pytest.raises(ValueError, match="closed"):
            workflow.start(lambda: None, "Retry")


def test_cancelled_result_pending_before_poll_is_not_published(tmp_path):
    workflow = configured(tmp_path)
    original = workflow.draft
    workflow.start(lambda: workflow.configure(str(tmp_path), 2100, 2300), "Configure")
    workflow._worker.join(5)
    workflow.cancel()
    workflow.poll()
    assert workflow.draft is original
    assert not workflow.busy


def test_explicit_cancelled_error_preserves_valid_draft(tmp_path):
    workflow = configured(tmp_path)
    original = workflow.draft

    def operation():
        workflow.configure(str(tmp_path), 2100, 2300)
        raise CancelledError()

    workflow.start(operation, "Cancelled task")
    wait_until_idle(workflow)
    assert workflow.draft is original
    assert workflow.error is None
    assert "cancelled" in workflow.status.lower()


def test_grouped_candidate_choices_keep_provenance_and_reject_unfitted(tmp_path):
    workflow = configured(tmp_path)
    controller = workflow.controller
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    def assess(_paths, draft):
        recommendations = tuple(
            _recommendation(region.region_id, selected_peak_count=len(region.candidate_ids))
            for region in draft.selected_regions
        )
        return tuple(replace(item, assessments=(
            *item.assessments[:-1],
            replace(item.assessments[-1], eligible=False, fit_status="fit_failed", aicc=None),
        )) for item in recommendations)

    controller._assess_regions = assess
    controller.preview((str(tmp_path),))
    workflow.select_candidates(("candidate-a", "candidate-b"), merge=True)
    assert workflow.draft.selected_regions[0].candidate_ids == ("candidate-a", "candidate-b")
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    assert card.choices == (
        ModelChoice("pseudo_voigt", 1), ModelChoice("asymmetric_pseudo_voigt", 1),
        ModelChoice("pseudo_voigt", 2),
    )
    assert card.warning_codes[-1] == ("active_parameter_bound",)
    workflow._state.result = object()
    workflow._state.publication_package = object()
    workflow._state.last_export = tmp_path / "previous-report"
    workflow.accept_recommendations()
    assert workflow.result is None
    assert workflow.publication_package is None
    assert workflow.last_export is None
    before = workflow.draft
    with pytest.raises(ValueError, match="fitted"):
        workflow.decide(card.region_id, ModelChoice("asymmetric_pseudo_voigt", 2))
    assert workflow.draft is before
    workflow.decide(card.region_id, card.choices[-1])
    assert "fitted models" in workflow.draft.partial_decisions[0].override_reason
    assert "eligible" not in workflow.draft.partial_decisions[0].override_reason
    assert workflow.draft.partial_decisions[0].origin == "analyst_override"
    workflow.decide(card.region_id, card.recommendation)
    assert workflow.draft.partial_decisions[0].origin == "analyst_accept"


def _selection_workflow(tmp_path, *, narrow=False):
    workflow = configured(tmp_path)
    controller = workflow.controller
    if narrow:
        profile = controller.draft.acquisition_profile
        profile = derive_acquisition_profile(
            profile,
            region_search=replace(profile.region_search, suggested_region_width_cm1=8.0),
        )
        controller._publish(build_analysis_plan_draft(
            lifecycle="needs_discovery", acquisition_profile=profile,
            preprocessing_provenance=controller.draft.preprocessing_provenance,
        ))
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    controller.preview((str(tmp_path),))
    return workflow


def test_add_candidate_regions_rejects_mixed_assigned_new_and_preserves_draft(tmp_path):
    from sers_core.config import RegionSelectionConflict

    workflow = _selection_workflow(tmp_path, narrow=True)
    workflow.select_candidates(("candidate-a",))
    before = workflow.draft
    revision = workflow.revision
    with pytest.raises(RegionSelectionConflict) as error:
        workflow.add_candidate_regions(("candidate-a", "candidate-c"))
    assert error.value.reason_code == "duplicate"
    assert error.value.candidate_ids == ("candidate-a",)
    assert error.value.region_ids == ("region-1",)
    assert workflow.draft is before
    assert workflow.draft.content_sha256 == before.content_sha256
    assert workflow.revision == revision

    added = workflow.add_candidate_regions(("candidate-c",))
    assert added.selected_regions[0] is before.selected_regions[0]
    assert added.selected_regions[1].candidate_ids == ("candidate-c",)


def test_manual_region_adds_disjoint_and_rejects_endpoint_contact(tmp_path):
    from sers_core.config import RegionSelectionConflict

    workflow = _selection_workflow(tmp_path)
    first = workflow.select_manual_region(2200.0, 2210.0).selected_regions[0]
    workflow.select_manual_region(2240.0, 2250.0)
    assert workflow.draft.selected_regions[0] is first
    before = workflow.draft
    with pytest.raises(RegionSelectionConflict) as error:
        workflow.select_manual_region(2210.0, 2220.0)
    assert error.value.reason_code == "overlap"
    assert error.value.region_ids == (first.region_id,)
    assert workflow.draft is before


def test_transitive_merge_keeps_earliest_id_candidate_order_and_untouched_regions(tmp_path):
    from sers_core.config import RegionProposal, RegionSelectionConflict

    workflow = _selection_workflow(tmp_path, narrow=True)
    workflow.select_candidates(("candidate-a",))
    workflow.add_candidate_regions(("candidate-b", "candidate-c"))
    before = workflow.draft
    untouched = before.selected_regions[-1]
    proposal = RegionProposal(kind="manual", bounds_cm1=(2224.0, 2226.0))
    with pytest.raises(RegionSelectionConflict) as error:
        workflow.select_manual_region(*proposal.bounds_cm1)
    assert error.value.reason_code == "overlap"
    assert workflow.draft is before
    merged = workflow.merge_overlapping_region(proposal)
    assert len(merged.selected_regions) == 2
    assert merged.selected_regions[0].region_id == before.selected_regions[0].region_id
    assert merged.selected_regions[0].bounds_cm1 == (2216.0, 2234.0)
    assert merged.selected_regions[0].candidate_ids == ("candidate-a", "candidate-b")
    assert merged.selected_regions[-1] is untouched
    assert merged.selected_regions[0].selection_origin == "automatic"


def test_manual_only_merge_keeps_manual_origin_and_recomputes_current_conflict(tmp_path):
    from sers_core.config import RegionProposal, RegionSelectionConflict

    workflow = _selection_workflow(tmp_path)
    workflow.select_manual_region(2200.0, 2210.0)
    workflow.select_manual_region(2230.0, 2240.0)
    proposal = RegionProposal(kind="manual", bounds_cm1=(2210.0, 2230.0))
    with pytest.raises(RegionSelectionConflict):
        workflow.select_manual_region(*proposal.bounds_cm1)
    merged = workflow.merge_overlapping_region(proposal)
    assert len(merged.selected_regions) == 1
    assert merged.selected_regions[0].region_id == "region-1"
    assert merged.selected_regions[0].bounds_cm1 == (2200.0, 2240.0)
    assert merged.selected_regions[0].candidate_ids == ()
    assert merged.selected_regions[0].selection_origin == "manual"

    workflow.select_manual_region(2250.0, 2260.0)
    merged_again = workflow.merge_overlapping_region(
        RegionProposal(kind="manual", bounds_cm1=(2240.0, 2250.0))
    )
    assert merged_again.selected_regions[0].bounds_cm1 == (2200.0, 2260.0)
    assert merged_again.selected_regions[0].region_id == merged.selected_regions[0].region_id


def test_native_admission_does_not_silently_drop_bad_files(tmp_path):
    np.savetxt(tmp_path / "A_0V.asc", np.c_[np.arange(30), np.arange(30)])
    (tmp_path / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    workflow = configured(tmp_path)
    with pytest.raises(InputAdmissionError, match="broken.asc"):
        workflow.discover()
    assert not workflow.records
    assert workflow.draft.lifecycle == "needs_discovery"


def test_single_asc_source_does_not_admit_neighbor_files(tmp_path):
    source = tmp_path / "A_0V.asc"
    x = np.linspace(2160, 2320, 321)
    np.savetxt(source, np.c_[x, 80 + pseudo_voigt(x, 160, 2240, 4, 0.45)])
    (tmp_path / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2280)
    workflow.discover()
    assert [record.filepath for record in workflow.records] == [str(source.resolve())]
    assert workflow.draft.candidates.candidates


def test_candidate_window_filters_full_domain_evidence_without_cropping_raw(tmp_path):
    source = tmp_path / "A_0V.asc"
    x = np.linspace(1800, 2500, 1401)
    y = 80 + sum(pseudo_voigt(x, 160, center, 4, 0.45) for center in (1960, 2240, 2360))
    np.savetxt(source, np.c_[x, y])
    original_hash = sha256(source.read_bytes()).hexdigest()
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2280)
    workflow.discover()
    candidates = workflow.draft.candidates
    assert candidates.search_range_cm1 == (2200, 2280)
    assert candidates.candidates
    assert all(2200 <= item.center_cm1 <= 2280 for item in candidates.candidates)
    scope = dict(dict(workflow.draft.preprocessing_provenance)["candidate_window"])
    assert scope["policy"] == "filter_full_domain_candidate_centers"
    assert scope["source_discovery_range_cm1"] == (1800, 2500)
    assert len(scope["excluded_candidate_ids"]) >= 2
    assert np.array_equal(workflow.records[0].wavenumbers, x)
    assert sha256(source.read_bytes()).hexdigest() == original_hash
    with pytest.raises(ValueError, match="inside the discovered candidate domain"):
        workflow.select_manual_region(2190, 2250)


@pytest.mark.parametrize("window", [(1790, 2280), (2200, 2510)])
def test_candidate_window_outside_native_coverage_is_rejected(tmp_path, window):
    source = tmp_path / "A_0V.asc"
    x = np.linspace(1800, 2500, 1401)
    np.savetxt(source, np.c_[x, 80 + pseudo_voigt(x, 160, 2240, 4, 0.45)])
    workflow = SessionWorkflow()
    workflow.configure(str(source), *window)
    workflow.start(workflow.discover, "Discover")
    wait_until_idle(workflow)
    assert "outside shared native coverage" in workflow.error
    assert workflow.draft.lifecycle == "needs_discovery"
    assert not workflow.records


def test_no_finite_fit_requires_region_reselection_not_recovery(tmp_path):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-b",))
    base = _recommendation("region-1")
    failed = replace(base, status="fit_failed", recommendation=None,
                     assessments=tuple(replace(item, eligible=False, fit_status="fit_failed",
                                               aicc=None) for item in base.assessments))
    workflow.controller._assess_regions = lambda _paths, _draft: (failed,)
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    assert card.status == "fit_failed"
    assert card.choices == ()
    with pytest.raises(ValueError, match="fitted"):
        workflow.decide(card.region_id, base.recommendation)
    with pytest.raises(ValueError, match="Remaining regions"):
        workflow.accept_recommendations()
    assert workflow.draft.selected_regions[0].candidate_ids == ("candidate-b",)
    workflow.controller.invalidate_for_source_change((str(tmp_path),))
    workflow.controller.preview((str(tmp_path),))
    workflow.select_candidates(("candidate-a",))
    assert workflow.draft.lifecycle == "regions_selected"
    assert workflow.draft.recommendations == ()


def test_bulk_accept_fills_remaining_and_preserves_explicit_override(tmp_path):
    workflow = _selection_workflow(tmp_path, narrow=True)
    workflow.select_candidates(("candidate-a", "candidate-c"))
    workflow.controller._assess_regions = lambda _paths, draft: tuple(
        _recommendation(region.region_id) for region in draft.selected_regions
    )
    workflow.assess()
    first, second = build_staged_decision_cards(workflow.draft)
    workflow.decide(first.region_id, first.choices[-1])
    explicit = workflow.draft.partial_decisions[0]
    assert explicit.choice != first.recommendation
    assert workflow.draft.lifecycle == "awaiting_decisions"
    workflow.accept_recommendations()
    assert workflow.draft.partial_decisions[0] is explicit
    assert workflow.draft.partial_decisions[1].region_id == second.region_id
    assert workflow.draft.partial_decisions[1].choice == second.recommendation
    assert workflow.draft.lifecycle == "assessed"
    complete = workflow.draft
    revision = workflow.revision
    workflow.accept_recommendations()
    assert workflow.draft is complete
    assert workflow.revision == revision


def test_no_finite_aicc_still_allows_manual_fitted_decision(tmp_path):
    workflow = _selection_workflow(tmp_path)
    workflow.select_candidates(("candidate-b",))
    base = _recommendation("region-1")
    review = replace(base, status="review_required_no_finite_aicc", recommendation=None,
                     assessments=tuple(replace(item, aicc=None, warning_codes=("aicc_undefined",))
                                       for item in base.assessments))
    workflow.controller._assess_regions = lambda _paths, _draft: (review,)
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    assert card.status == "review_required_no_finite_aicc"
    assert card.recommendation is None
    assert card.choices == tuple(item.choice for item in review.assessments)
    workflow.decide(card.region_id, card.choices[-1])
    assert workflow.draft.partial_decisions[0].choice == card.choices[-1]


def _native_export_workflow(tmp_path):
    source = tmp_path / "Spot A"
    source.mkdir()
    x = np.linspace(2160, 2320, 321)
    rng = np.random.default_rng(47)
    for voltage in (-0.4, -0.2, 0.0, 0.2):
        intensity = 80 + 0.025 * (x - 2240)
        intensity += pseudo_voigt(x, 160, 2240 + 2.0 * voltage, 4.0, 0.45)
        intensity += rng.normal(0, 0.08, x.size)
        np.savetxt(source / f"sample_{voltage:+.1f}V.asc", np.c_[x, intensity])
    hashes = {path: sha256(path.read_bytes()).hexdigest() for path in source.glob("*.asc")}
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2280, "endpoint")
    workflow.discover()
    candidate = min(workflow.draft.candidates.candidates, key=lambda item: abs(item.center_cm1 - 2240))
    workflow.select_candidates((candidate.candidate_id,))
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    selected_choice = card.recommendation or card.choices[0]
    workflow.decide(card.region_id, selected_choice)
    result = workflow.run_final()
    return workflow, source, x, hashes, card, selected_choice, result


def test_native_numerical_workflow_preserves_raw_and_exports_resolved_report(tmp_path):
    workflow, source, x, hashes, card, selected_choice, result = _native_export_workflow(tmp_path)
    assert len(workflow.records) == 4
    assert {record.voltage for record in workflow.records} == {-0.4, -0.2, 0, 0.2}
    assert card.choices, workflow.draft.recommendations
    assert result.plan is not None and result.draft is None
    assert result.region_results[0].fits
    assert all(np.array_equal(record.wavenumbers, x) for record in result.raw_records)
    assert hashes == {path: sha256(path.read_bytes()).hexdigest() for path in hashes}
    output = workflow.export_result(str(tmp_path / "report"))
    manifest = load_report_manifest(output)
    assert manifest is not None and output.is_file()
    assert workflow.last_export == output
    report_hash = sha256(output.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError, match="already exists"):
        workflow.export_result(str(output.parent))
    assert sha256(output.read_bytes()).hexdigest() == report_hash
    alternative = next(choice for choice in card.choices if choice != selected_choice)
    workflow.decide(card.region_id, alternative)
    assert workflow.result is None
    assert workflow.last_export is None
    with pytest.raises(ValueError, match="Run final analysis"):
        workflow.export_result(str(tmp_path / "stale-report"))


def test_export_result_refuses_admitted_a_intake_before_writing(tmp_path, monkeypatch):
    workflow, source, *_ = _native_export_workflow(tmp_path)
    assert workflow._state.a_source_admission is not None
    original_files = {path.relative_to(source) for path in source.rglob("*")}
    inside = source / "new-report"
    monkeypatch.chdir(tmp_path)
    relative = os.path.relpath(source / "relative-report", Path.cwd())

    for destination in (source, inside, relative):
        with pytest.raises(ValueError, match=r"^Report output must be outside the original intake\.$"):
            workflow.export_result(str(destination))
        assert {path.relative_to(source) for path in source.rglob("*")} == original_files
        assert workflow.last_export is None

    assert not inside.exists()
    assert not (source / "relative-report").exists()
    outside = tmp_path / "outside-report"
    output = workflow.export_result(str(outside))
    assert output == outside / "summary_manifest.json"
    assert output.is_file()


def _approved_potential_workflow(tmp_path):
    workflow = _reviewed_workflow(tmp_path)
    payload = _payload()
    audit = payload["audit"]
    assert isinstance(audit, dict)
    result_input_hash = audit["input_sha256"]
    assert isinstance(result_input_hash, str)
    review = workflow._state.potential_review
    assert isinstance(review, dict)
    review["input_sha256"] = result_input_hash
    source_review = review["source_review"]
    assert isinstance(source_review, dict)
    source_review["input_sha256"] = result_input_hash
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow.approve_potential_response()
    return workflow


def _review_result(workflow):
    payload = _payload()
    settings = workflow.potential_settings
    assert settings is not None
    payload["settings"] = settings.to_dict()
    payload["settings_sha256"] = settings.settings_hash
    groups = payload["groups"]
    assert isinstance(groups, list)
    for group in groups:
        assert isinstance(group, dict)
        models = group["models"]
        assert isinstance(models, dict)
        group["models"] = {"R": models["R"]}
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    provenance["settings_sha256"] = settings.settings_hash
    return PotentialResponseResult(payload)


def test_review_run_keeps_c_references_private_until_poll(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )

    workflow.start(workflow.run_potential_response_for_review, "C review run")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow.potential_result is None
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None

    assert workflow.poll()
    assert workflow.error is None, workflow.error
    assert workflow.potential_result is result
    bundle = workflow.potential_result_references
    assert bundle is not None
    assert bundle.result_ref.sha256 == workflow.potential_result_ref.sha256
    assert bundle.evidence_ref.sha256 == workflow.potential_evidence_ref.sha256


def test_prepare_existing_ordinary_result_needs_no_second_numerical_run(
    tmp_path, monkeypatch,
):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    calls = []

    def runner(*_args, **_kwargs):
        calls.append(True)
        return result

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response", runner,
    )
    workflow.run_approved_potential_response()
    assert len(calls) == 1
    assert workflow.potential_result_ref is None
    existing_export = tmp_path / "ordinary-report"
    workflow._state.potential_last_export = existing_export

    workflow.start(workflow.prepare_potential_result_review, "Prepare C review")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow.potential_result_ref is None
    assert workflow.potential_last_export == existing_export
    assert workflow.poll()
    assert workflow.error is None, workflow.error
    assert len(calls) == 1
    assert workflow.potential_result is result
    assert workflow.potential_last_export == existing_export
    assert workflow.potential_result_ref is not None
    assert workflow.potential_evidence_ref is not None
    assert workflow.potential_result_review is None


def test_failed_reference_capture_retires_old_export_and_refs(
    tmp_path, monkeypatch,
):
    workflow = _approved_potential_workflow(tmp_path)
    old_result = _review_result(workflow)
    new_result = _review_result(workflow)
    results = iter((old_result, new_result))
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: next(results),
    )
    workflow.run_potential_response_for_review()
    workflow.approve_potential_result_review()
    old_export = tmp_path / "old-report"
    workflow._state.potential_last_export = old_export
    assert workflow.potential_result_ref is not None
    assert workflow.potential_evidence_ref is not None
    assert workflow.potential_result_review is not None

    def failed_builder(_result):
        raise ValueError("unsupported reviewed reference")

    monkeypatch.setattr("sers_core.session_workflow.build_c_references", failed_builder)
    with pytest.raises(ValueError, match="unsupported reviewed reference"):
        workflow.run_potential_response_for_review()

    assert workflow.potential_result is new_result
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None
    assert workflow.potential_last_export is None


def test_source_read_oserror_retires_c_evidence_directly(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.run_potential_response_for_review()
    workflow.approve_potential_result_review()
    workflow._state.potential_last_export = tmp_path / "old-report"

    def source_read_race(*_args, **_kwargs):
        raise OSError("source read race")

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        source_read_race,
    )
    with pytest.raises(OSError, match="source read race"):
        workflow.run_potential_response_for_review()

    assert workflow.potential_result is None
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None
    assert workflow.potential_last_export is None


def test_source_read_oserror_retires_c_evidence_after_async_poll(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.run_potential_response_for_review()
    workflow.approve_potential_result_review()
    workflow._state.potential_last_export = tmp_path / "old-report"

    def source_read_race(*_args, **_kwargs):
        raise OSError("source read race")

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        source_read_race,
    )
    workflow.start(workflow.run_potential_response_for_review, "C review run")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow.potential_result_ref is not None
    assert workflow.poll()
    assert workflow.error is not None
    assert "source read race" in workflow.error
    assert workflow.potential_result is None
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None
    assert workflow.potential_last_export is None


def test_private_worker_cannot_approve_published_result_review(tmp_path):
    workflow = _approved_potential_workflow(tmp_path)
    rejected = []

    def operation():
        try:
            workflow.approve_potential_result_review()
        except ValueError as error:
            rejected.append(str(error))

    workflow.start(operation, "Private result-review attempt")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow.poll()
    assert workflow.error is None, workflow.error
    assert rejected == [
        "Result review approval is allowed only on the published idle state."
    ]


def test_cancelled_review_run_cannot_publish_c_references(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    entered, release = Event(), Event()

    def blocked_runner(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        blocked_runner,
    )
    workflow.start(workflow.run_potential_response_for_review, "C review run")
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    workflow.poll()
    assert workflow.error is None, workflow.error

    assert workflow.potential_result is None
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None


def test_result_review_receipt_binds_refs_and_current_pre_run_approval(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.start(workflow.run_potential_response_for_review, "C review run")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    workflow.poll()
    assert workflow.error is None, workflow.error

    receipt = workflow.approve_potential_result_review(
        reviewer="analyst",
        reviewed_at="2026-09-21T00:00:00Z",
    )
    assert receipt.result_sha256 == workflow.potential_result_ref.sha256
    assert receipt.evidence_sha256 == workflow.potential_evidence_ref.sha256
    assert receipt.pre_run_approval_identity == workflow._state.potential_approval_identity
    assert workflow.potential_result_review is receipt

    same_settings = workflow.potential_settings
    assert same_settings is not None
    assert workflow.apply_reviewed_potential_response_settings(same_settings) is same_settings
    assert workflow.potential_result_review is receipt


def test_ordinary_result_paths_retire_c_references_and_receipt(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.run_potential_response_for_review()
    workflow.approve_potential_result_review()
    assert workflow.potential_result_review is not None

    workflow.run_potential_response()
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None

    monkeypatch.setattr(
        "sers_core.session_workflow.validate_potential_response_result",
        lambda *_args, **_kwargs: _review_result(workflow),
    )
    workflow.run_potential_response_for_review()
    workflow.validate_potential_response()
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None


def test_staged_configuration_preserves_c_review_state_and_manual_receipts_have_no_authority(
    tmp_path, monkeypatch,
):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.run_potential_response_for_review()
    receipt = workflow.approve_potential_result_review()

    staged_source = tmp_path / "staged.asc"
    np.savetxt(staged_source, np.c_[np.linspace(2160, 2320, 8), np.ones(8)])
    workflow.configure(str(staged_source), 2200, 2280)
    assert workflow.potential_result_ref is not None
    assert workflow.potential_result_review is receipt

    fresh = _approved_potential_workflow(tmp_path)
    from sers_core.session_workflow import PotentialResultReviewReceipt

    fresh._state.potential_result_review = PotentialResultReviewReceipt(
        "a" * 64, "b" * 64, "c" * 64,
    )
    with pytest.raises(ValueError, match="reviewed potential-response path"):
        fresh.approve_potential_result_review()


def _receipt_ready_workflow(tmp_path, monkeypatch):
    workflow = _approved_potential_workflow(tmp_path)
    result = _review_result(workflow)
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: result,
    )
    workflow.run_potential_response_for_review()
    receipt = workflow.approve_potential_result_review()
    return workflow, result, receipt


def test_result_review_rejects_foreign_idle_thread_without_touching_evidence(
    tmp_path, monkeypatch,
):
    workflow, result, receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    result_ref = workflow.potential_result_ref
    evidence_ref = workflow.potential_evidence_ref
    errors = []

    def approve_from_foreign_thread():
        try:
            workflow.approve_potential_result_review()
        except Exception as error:
            errors.append(error)

    def forbid_currentness(*_args, **_kwargs):
        raise AssertionError("Foreign approval reached source verification.")

    with monkeypatch.context() as guarded:
        guarded.setattr(
            "sers_core.session_workflow.verify_potential_response_source_current",
            forbid_currentness,
        )
        worker = Thread(target=approve_from_foreign_thread)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "owner thread" in str(errors[0])
    assert workflow.potential_result_review is receipt
    assert workflow.potential_result is result
    assert workflow.potential_result_ref is result_ref
    assert workflow.potential_evidence_ref is evidence_ref
    renewed = workflow.approve_potential_result_review()
    assert renewed is workflow.potential_result_review
    assert renewed is not receipt


def test_prepare_potential_figure_preserves_stage2_identity_and_rejects_visual_errors(
    tmp_path, monkeypatch,
):
    workflow, result, receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-0"
    )
    spec = _figure_spec(85.0, 100.0)
    result_ref = workflow.potential_result_ref
    evidence_ref = workflow.potential_evidence_ref
    prepared = workflow.prepare_potential_figure(selection, spec)
    assert prepared is workflow.potential_prepared_figure
    assert workflow.potential_result is result
    assert workflow.potential_result_ref is result_ref
    assert workflow.potential_evidence_ref is evidence_ref
    assert workflow.potential_result_review is receipt
    with pytest.raises(TypeError):
        workflow.prepare_potential_figure(selection)
    with pytest.raises(ValueError, match="Unknown reviewed"):
        workflow.prepare_potential_figure(
            PotentialFigureSelection(
                "native_fit_residual", "group-0", "R", "missing"
            ),
            _figure_spec(85.0, 100.0),
        )
    assert workflow.potential_prepared_figure is prepared
    assert workflow.potential_result_review is receipt
    with pytest.raises(TypeError):
        workflow.prepare_potential_figure(
            selection, _figure_spec(85.0, 100.0), receipt=receipt
        )


def test_prepare_potential_figure_private_until_poll_and_cancelled_worker_does_not_attach(
    tmp_path, monkeypatch,
):
    workflow, _result, _receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    spec = _figure_spec(85.0, 100.0)
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-0"
    )
    entered, release = Event(), Event()
    original = __import__(
        "sers_core.potential_response_reporting",
        fromlist=["prepare_potential_response_figure"],
    ).prepare_potential_response_figure

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "sers_core.potential_response_reporting.prepare_potential_response_figure",
        blocked,
    )
    workflow.start(
        lambda: workflow.prepare_potential_figure(selection, spec),
        "Prepare reviewed figure",
    )
    assert entered.wait(5)
    assert workflow.potential_prepared_figure is None
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert workflow.potential_prepared_figure is None
    assert workflow.poll()
    assert workflow.error is None, workflow.error
    assert workflow.potential_prepared_figure is not None

    old_prepared = workflow.potential_prepared_figure
    entered.clear()
    release.clear()
    workflow.start(
        lambda: workflow.prepare_potential_figure(selection, spec),
        "Prepare reviewed figure cancellation",
    )
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    workflow.poll()
    assert workflow.error is None
    assert workflow.potential_prepared_figure is old_prepared


def test_prepare_potential_figure_source_retirement_and_unrelated_a_preservation(
    tmp_path, monkeypatch,
):
    workflow, _result, receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    workflow._state.potential_prepared_figure = object()
    source_verifier = __import__(
        "sers_core.session_workflow",
        fromlist=["verify_potential_response_source_current"],
    ).verify_potential_response_source_current
    monkeypatch.setattr(
        "sers_core.session_workflow.verify_potential_response_source_current",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("source changed")),
    )
    with pytest.raises(OSError, match="source changed"):
        workflow.prepare_potential_figure(
            PotentialFigureSelection(
                "native_fit_residual", "group-0", "R", "synthetic-0"
            ),
            _figure_spec(85.0, 100.0),
        )
    assert workflow.potential_result is None
    assert workflow.potential_result_ref is None
    assert workflow.potential_evidence_ref is None
    assert workflow.potential_result_review is None
    assert workflow.potential_prepared_figure is None

    monkeypatch.setattr(
        "sers_core.session_workflow.verify_potential_response_source_current",
        source_verifier,
    )
    preserved, _result, receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    staged_source = tmp_path / "staged-preserve.asc"
    np.savetxt(staged_source, np.c_[np.linspace(2160, 2320, 8), np.ones(8)])
    preserved.configure(str(staged_source), 2200, 2280)
    assert preserved.potential_result_review is receipt
    assert preserved.potential_result_ref is not None
    assert preserved.potential_evidence_ref is not None


def test_remove_region_keeps_other_regions_and_returns_to_discovered_when_empty(tmp_path):
    workflow = _selection_workflow(tmp_path)
    first = workflow.select_manual_region(2200.0, 2210.0).selected_regions[0]
    second = workflow.select_manual_region(2240.0, 2250.0).selected_regions[1]
    removed = workflow.remove_region(first.region_id)
    assert removed.lifecycle == "regions_selected"
    assert removed.selected_regions == (second,)
    with pytest.raises(ValueError, match="Unknown selected region"):
        workflow.remove_region(first.region_id)
    emptied = workflow.remove_region(second.region_id)
    assert emptied.lifecycle == "discovered"
    assert emptied.selected_regions == ()
    assert workflow.select_manual_region(2200.0, 2210.0).selected_regions[0].bounds_cm1 == (2200.0, 2210.0)


def test_select_all_candidates_groups_touching_windows_and_keeps_separate_peaks(tmp_path):
    from sers_core.fitters import assessment_policy_for_selected_peaks

    narrow = _selection_workflow(tmp_path, narrow=True)
    narrow.select_candidates(("candidate-a",))
    regions = narrow.select_all_candidates().selected_regions
    assert [region.candidate_ids for region in regions] == [
        ("candidate-a",), ("candidate-b",), ("candidate-c",),
    ]
    assert all(left.bounds_cm1[1] < right.bounds_cm1[0]
               for left, right in zip(regions, regions[1:]))

    wide = _selection_workflow(tmp_path)
    region, = wide.select_all_candidates().selected_regions
    assert region.candidate_ids == ("candidate-a", "candidate-b", "candidate-c")
    status, choices, _ = assessment_policy_for_selected_peaks(region)
    assert status == "ready"
    assert {choice.component_count for choice in choices} == {1, 2, 3}


def test_arpls_stable_and_manual_bounds_only_region_reach_final_publication_bundle(tmp_path):
    from sers_core.reporting import (
        build_a_references,
        validate_a_evidence_reference,
        validate_a_result_reference,
    )

    source_dir = tmp_path / "cohort"
    source_dir.mkdir()
    x = np.linspace(2160.0, 2320.0, 321)
    for spot in ("SPOT_A", "SPOT_B"):
        spot_dir = source_dir / spot
        spot_dir.mkdir()
        for idx, (label, shift) in enumerate((("-0_1V", -0.5), ("0_0V", 0.0), ("0_1V", 0.5))):
            # Keep the primary discovery peak at 2240 cm-1 while placing a weak shoulder near 2212 cm-1.
            y = 100.0 + pseudo_voigt(x, 120.0, 2240.0, 4.0, 0.45) + pseudo_voigt(x, 18.0, 2212.0 + shift, 3.0, 0.4)
            np.savetxt(spot_dir / f"{spot}_{idx}_{label}.asc", np.c_[x, y])

    workflow = SessionWorkflow()
    try:
        workflow.configure(
            str(source_dir),
            2200.0,
            2280.0,
            baseline="arpls_stable",
            assessment_fit_attempts=1,
            assessment_fit_maxfev=250,
        )
        assert workflow.draft is not None
        assert workflow.draft.acquisition_profile.profile_id.startswith("nir-cn-stable-v2")

        workflow.discover()
        manual_region = workflow.select_manual_region(2202.0, 2222.0).selected_regions[0]
        assert manual_region.selection_origin == "manual"
        assert manual_region.candidate_ids == ()

        assessed = workflow.assess()
        assert assessed.recommendations[0].assessment_operation == "ready"
        workflow.accept_recommendations()
        final_result = workflow.run_final()
        assert final_result.plan is not None and final_result.draft is None
        components = final_result.region_results[0].fits[0].components
        assert len(components) == 1
        assert components[0].candidate_id == f"manual-{manual_region.region_id}-0"

        refs = build_a_references(final_result)
        validate_a_result_reference(refs.result_ref)
        validate_a_evidence_reference(refs.evidence_ref)

        exported = workflow.export_result(str(tmp_path / "manual_report"))
        manifest = load_report_manifest(exported)
        assert manifest["regions"][0]["region"]["candidate_ids"] == ()
    finally:
        workflow.close()
