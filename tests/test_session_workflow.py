from concurrent.futures import CancelledError
import ast
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.io import InputAdmissionError
from sers_core.session_workflow import SessionWorkflow
from sers_core.models import pseudo_voigt
from sers_core.reporting import load_report_manifest
from sers_core.types import ModelChoice
from tests.test_explorer_staged import _candidate_set, _recommendation


NOTEBOOK = Path(__file__).resolve().parents[1] / "SERS data analysis marimo.py"


def test_notebook_wires_iterative_refit_budget_action_and_audit_serializer():
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"), filename=str(NOTEBOOK))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    batch_mappings = [
        node.args[1]
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and node.func.attr == "batch"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Dict)
    ]
    fields = {
        key.value: value
        for mapping in batch_mappings
        for key, value in zip(mapping.keys, mapping.values)
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    for key, default in (
        ("assessment_fit_attempts", 2),
        ("assessment_fit_maxfev", 1200),
    ):
        widget = fields[key]
        assert isinstance(widget, ast.Call)
        assert isinstance(widget.func, ast.Attribute) and widget.func.attr == "number"
        values = {item.arg: item.value for item in widget.keywords}
        assert isinstance(values["value"], ast.Constant)
        assert values["value"].value == default

    configure = next(
        node for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == "configure"
    )
    assert any(item.arg is None and isinstance(item.value, ast.Name)
               and item.value.id == "settings" for item in configure.keywords)

    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "can_iterative_refit_region" in names
    assert "analysis_plan_to_dict" in names
    assert "refit_region" in attributes
    assert "download" in attributes

    refit_line = min(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "refit_region"
    )
    widen_line = min(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "widen_region"
    )
    assert refit_line < widen_line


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


def test_grouped_candidate_choices_keep_provenance_and_reject_ineligible(tmp_path):
    workflow = configured(tmp_path)
    controller = workflow.controller
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    controller._assess_regions = lambda _paths, draft: tuple(
        _recommendation(region.region_id, selected_peak_count=len(region.candidate_ids))
        for region in draft.selected_regions
    )
    controller.preview((str(tmp_path),))
    workflow.select_candidates(("candidate-a", "candidate-b"), merge=True)
    assert workflow.draft.selected_regions[0].candidate_ids == ("candidate-a", "candidate-b")
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    assert card.eligible_choices == (ModelChoice("pseudo_voigt", 1), ModelChoice("asymmetric_pseudo_voigt", 1))
    workflow._state.result = object()
    workflow._state.publication_package = object()
    workflow._state.last_export = tmp_path / "previous-report"
    workflow.accept_recommendations()
    assert workflow.result is None
    assert workflow.publication_package is None
    assert workflow.last_export is None
    before = workflow.draft
    with pytest.raises(ValueError, match="eligible"):
        workflow.decide(card.region_id, ModelChoice("pseudo_voigt", 2))
    assert workflow.draft is before
    workflow.decide(card.region_id, card.eligible_choices[1])
    assert workflow.draft.partial_decisions[0].origin == "analyst_override"
    workflow.decide(card.region_id, card.recommendation)
    assert workflow.draft.partial_decisions[0].origin == "analyst_accept"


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
    scope = dict(dict(workflow.draft.preprocessing_provenance)["marimo_candidate_window"])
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


def test_widen_region_reassesses_expanded_bounds(tmp_path):
    workflow = configured(tmp_path)
    controller = workflow.controller
    controller._discover_candidates = lambda _paths, profile: _candidate_set(profile)
    controller.preview((str(tmp_path),))
    workflow.select_candidates(("candidate-b",))
    base = _recommendation("region-1")
    rejected = replace(base, status="no_eligible_model", recommendation=None,
                       assessments=tuple(replace(item, eligible=False,
                                                  rejection_reasons=("fixture_ineligible",))
                                         for item in base.assessments))
    controller._assess_regions = lambda _paths, _draft: (rejected,)
    workflow.assess()
    before = workflow.draft.selected_regions[0].bounds_cm1
    assessed_bounds = []

    def reassess(_paths, draft):
        assessed_bounds.append(draft.selected_regions[0].bounds_cm1)
        return (base,)

    controller._assess_regions = reassess
    workflow.widen_region("region-1")
    assert len(assessed_bounds) == 1
    assert assessed_bounds[0][0] < before[0] and assessed_bounds[0][1] > before[1]
    assert workflow.draft.lifecycle == "assessed"
    assert workflow.draft.recommendations[0].status == "recommended"


def test_native_numerical_workflow_preserves_raw_and_exports_resolved_report(tmp_path):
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
    assert len(workflow.records) == 4
    assert {record.voltage for record in workflow.records} == {-0.4, -0.2, 0, 0.2}
    candidate = min(workflow.draft.candidates.candidates, key=lambda item: abs(item.center_cm1 - 2240))
    workflow.select_candidates((candidate.candidate_id,))
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    assert card.eligible_choices, workflow.draft.recommendations
    selected_choice = card.recommendation or card.eligible_choices[0]
    workflow.decide(card.region_id, selected_choice)
    result = workflow.run_final()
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
    alternative = next(choice for choice in card.eligible_choices if choice != selected_choice)
    workflow.decide(card.region_id, alternative)
    assert workflow.result is None
    assert workflow.last_export is None
    with pytest.raises(ValueError, match="Run final analysis"):
        workflow.export_result(str(tmp_path / "stale-report"))
