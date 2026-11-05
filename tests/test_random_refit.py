from concurrent.futures import CancelledError
from copy import copy, deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from random_refit_support import build_withheld_workflow
from sers_core.center_permissions import region_center_permissions
from sers_core.config import analysis_plan_content_sha256
from sers_core.random_refit import retry_targets, retry_withheld_matrices
from sers_core.session_workflow import SessionWorkflow


@pytest.fixture(scope="module")
def real_workflow(tmp_path_factory):
    return build_withheld_workflow(tmp_path_factory.mktemp("random-refit"), include_control=True)


@pytest.fixture
def workflow(real_workflow):
    session = SessionWorkflow()
    session._published = replace(
        real_workflow._published, controller=copy(real_workflow.controller),
    )
    return session


def _join(session):
    worker = session._worker
    assert worker is not None
    worker.join(30)
    assert not worker.is_alive()


def _fake_matrix(monkeypatch, original, *, factor=1.0, failed=False, no_covariance=False):
    """Control solver proposals while retaining the exact native objective."""
    source = {
        matrix.matrix_id: (region, matrix)
        for region in original.region_results for matrix in region.voltage_matrices
    }

    def fit(self, matrix, inputs, choice, **kwargs):
        region, _ = source[matrix.matrix_id]
        rows = {row.record_id for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate")}
        fitted = tuple(deepcopy(item) for item in region.fits if item.filepath in rows)
        by_path = {item.filepath: item for item in fitted}
        fitted = tuple(by_path[row.record_id] for row in matrix.rows if row.record_id in rows)
        for item in fitted:
            item.fitted_y = item.y_roi + factor * (item.fitted_y - item.y_roi)
            if failed:
                item.success = False
        provenance = next(item for item in region.final_fit_provenance if item.matrix_id == matrix.matrix_id)
        if no_covariance:
            provenance = replace(
                provenance, center_covariance=None, covariance_method=None,
                covariance_source=None, center_covariance_axis_ids=(),
            )
        self._last_voltage_fit_diagnostics = {
            "optimization_audit": {
                "rng": {"seed": self.random_seed}, "rounds": [],
                "matrix_id": matrix.matrix_id, "fit_attempts": self.fit_attempts,
            },
        }
        return fitted, provenance

    monkeypatch.setattr("sers_core.random_refit.StagedRegionFitter.fit_voltage_matrix", fit)


def test_real_retry_uses_new_recorded_starts_and_keeps_complete_matrices(workflow):
    original = workflow.result
    original_regions = original.region_results
    original_audit = deepcopy(original.diagnostics["final_optimization_audit"])
    arrays = [fit.fitted_y.copy() for region in original_regions for fit in region.fits]
    assert workflow.random_refit_status["eligible"], dict(workflow.random_refit_status)
    assert workflow.random_refit_status["target_count"] == 1
    assert any(
        permission.trend_quantification == "withheld"
        and "severe_linear_inadequacy" in permission.reasons
        for permission in region_center_permissions(original_regions[0])
    )
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)
    assert workflow.result is original
    assert workflow.random_refit_receipt is None
    workflow.poll()
    assert workflow.error is None, workflow.error
    receipt = workflow.random_refit_receipt
    assert receipt["seed"] == workflow.config.random_seed + 1
    assert receipt["attempts"] == workflow.config.fit_attempts
    row, = receipt["rows"]
    assert row["selected_loss"] == min(row["prior_loss"], row["retry_loss"])
    assert row["selected"] == ("retry" if row["retry_loss"] < row["prior_loss"] else "prior")
    new_audit = row["audit"]
    old_audit = next(
        matrix for region in original_audit["regions"] for matrix in region["matrices"]
        if matrix["matrix_id"] == row["matrix_id"]
    )
    assert new_audit["rng"]["seed"] != old_audit["rng"]["seed"]
    old_starts = [event["initial_parameters"] for event in old_audit["rounds"][0]["events"]]
    new_starts = [event["initial_parameters"] for event in new_audit["rounds"][0]["events"]]
    assert len(new_starts) == workflow.config.fit_attempts
    assert len(new_audit["rounds"]) == 1
    assert all(old != new for old, new in zip(old_starts, new_starts, strict=True))
    assert workflow.random_refit_prior is original
    assert original.diagnostics["final_optimization_audit"] == original_audit
    for fit, saved in zip((fit for region in original_regions for fit in region.fits), arrays, strict=True):
        np.testing.assert_array_equal(fit.fitted_y, saved)
    final = workflow.result.region_results[0]
    for before, after in zip(original_regions[0].fits, final.fits, strict=True):
        if before.global_fit_id != row["matrix_id"]:
            assert after is before
        elif receipt["adopted"]:
            assert after is not before
    for before, after in zip(original_regions[0].final_fit_provenance, final.final_fit_provenance, strict=True):
        if before.matrix_id != row["matrix_id"] or not receipt["adopted"]:
            assert after is before
        else:
            assert after.matrix_input_sha256 == before.matrix_input_sha256
            assert after.objective_row_ids == before.objective_row_ids
            assert after.assessment_input_sha256 != before.assessment_input_sha256
            covariance = after.center_covariance
            assert covariance is None or covariance.values.shape == (5, 5)
    assert workflow.random_refit_status["seed"] == receipt["seed"] + 1


@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_original_tie_or_lower_loss_retains_result_reviews_and_cache(workflow, monkeypatch, factor):
    original = workflow.result
    review, cache = object(), object()
    workflow._published.a_result_review = review
    workflow._published.a_prepared_figure = cache
    _fake_matrix(monkeypatch, original, factor=factor)
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)
    workflow.poll()
    assert workflow.error is None, workflow.error
    assert workflow.result is original
    assert workflow.a_result_review is review
    assert workflow.a_prepared_figure is cache
    assert workflow.random_refit_receipt["adopted"] is False
    assert workflow.random_refit_receipt["rows"][0]["selected"] == "prior"


def test_lower_loss_wins_even_when_permission_remains_withheld(workflow, monkeypatch):
    original = workflow.result
    _fake_matrix(monkeypatch, original, factor=0.5)
    workflow._published.a_result_review = object()
    workflow._published.a_prepared_figure = object()
    workflow._published.publication_package = object()
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)
    assert workflow.result is original
    workflow.poll()
    assert workflow.error is None, workflow.error
    row, = workflow.random_refit_receipt["rows"]
    assert row["retry_loss"] < row["prior_loss"]
    assert row["selected"] == "retry"
    assert any(item["trend_quantification"] == "withheld" for item in row["after_permissions"])
    assert workflow.a_result_review is None
    assert workflow.a_prepared_figure is None
    assert workflow.publication_package is None
    assert workflow.result.plan is original.plan
    assert workflow.result.region_results[0].recommendation is original.region_results[0].recommendation


def test_failed_retry_and_unavailable_covariance_are_honest(workflow, monkeypatch):
    original = workflow.result
    _fake_matrix(monkeypatch, original, failed=True)
    selected, receipt = retry_withheld_matrices(original, workflow.config, seed=1)
    assert selected is original
    assert receipt["rows"][0]["retry_loss"] is None
    assert receipt["rows"][0]["selected"] == "prior"
    _fake_matrix(monkeypatch, original, factor=0.5, no_covariance=True)
    selected, receipt = retry_withheld_matrices(original, workflow.config, seed=2)
    assert selected is not original
    assert receipt["rows"][0]["after_permissions"][0]["trend_quantification"] == "not_assessed"


@pytest.mark.parametrize("ending", ["cancel", "stale", "error"])
def test_retry_owner_publication_retains_original_on_cancel_stale_or_error(workflow, monkeypatch, ending):
    original = workflow.result
    review = workflow._published.a_result_review = object()
    entered, release = Event(), Event()
    _fake_matrix(monkeypatch, original, factor=0.5)
    from sers_core import random_refit
    real_retry = random_refit.retry_withheld_matrices

    def gated(*args, **kwargs):
        result = real_retry(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        if ending == "error":
            raise RuntimeError("controlled failure")
        return result

    monkeypatch.setattr(random_refit, "retry_withheld_matrices", gated)
    workflow.start(workflow.retry_withheld, "Retry")
    assert entered.wait(20)
    assert workflow.result is original
    if ending == "cancel":
        workflow.cancel()
    elif ending == "stale":
        workflow._generation += 1
    release.set()
    _join(workflow)
    workflow.poll()
    assert workflow.result is original
    assert workflow.a_result_review is review
    assert workflow.random_refit_receipt is None


def test_cancel_after_successful_worker_before_poll_preserves_reviews(workflow, monkeypatch):
    original = workflow.result
    review = workflow._published.a_result_review = object()
    _fake_matrix(monkeypatch, original, factor=0.5)
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)
    workflow.cancel()
    workflow.poll()
    assert workflow.result is original
    assert workflow.a_result_review is review
    assert workflow.random_refit_receipt is None


def test_failed_final_matrix_is_reassessed_with_real_solver(workflow):
    original = workflow.result
    region = original.region_results[0]
    target_id = retry_targets(original)[0][1]
    failed = replace(
        region,
        fits=tuple(
            replace(
                fit, success=False, components=(), covariance=None,
                error="controlled original final failure", x_roi=None,
                y_roi=None, sigma=None, fitted_y=None,
            ) if fit.global_fit_id == target_id else fit for fit in region.fits
        ),
        final_fit_provenance=tuple(
            replace(
                item, fit_status="fit_failed", center_covariance=None,
                covariance_method=None, covariance_source=None,
                center_covariance_axis_ids=(), used_all_active_native_points=False,
            ) if item.matrix_id == target_id else item for item in region.final_fit_provenance
        ),
    )
    failed_original = replace(original, region_results=(failed,))
    selected, receipt = retry_withheld_matrices(failed_original, workflow.config, seed=1)
    row, = receipt["rows"]
    assert row["prior_loss"] is None and row["retry_loss"] is not None
    assert row["selected"] == "retry"
    assert all(item["center_quantification"] == "allowed" for item in row["after_permissions"])
    assert all(fit.success for fit in selected.region_results[0].fits)
    assert all(not fit.success for fit in failed.fits if fit.global_fit_id == target_id)


def test_identity_warning_is_reassessed_without_mutating_screening(workflow):
    original = workflow.result
    region = original.region_results[0]
    target_id = retry_targets(original)[0][1]
    ambiguous = replace(
        region, fits=tuple(
            replace(fit, warnings=(*fit.warnings, "component_identity_ambiguous"))
            if fit.global_fit_id == target_id else fit for fit in region.fits
        ),
    )
    ambiguous_original = replace(original, region_results=(ambiguous,))
    selected, receipt = retry_withheld_matrices(ambiguous_original, workflow.config, seed=1)
    row, = receipt["rows"]
    assert any("component_identity_ambiguous" in item["reasons"] for item in row["before_permissions"])
    if row["selected"] == "retry":
        assert all("component_identity_ambiguous" not in item["reasons"] for item in row["after_permissions"])
    else:
        assert selected is ambiguous_original
    assert selected.plan is original.plan
    assert selected.region_results[0].recommendation is region.recommendation


def test_screening_identity_blocker_is_not_dropped_to_pass(workflow, monkeypatch):
    original = workflow.result
    region = original.region_results[0]
    recommendation = replace(
        region.recommendation,
        assessments=tuple(
            replace(item, warning_codes=(*item.warning_codes, "component_identity_ambiguous"))
            if item.choice == region.final_decision.choice else item
            for item in region.recommendation.assessments
        ),
    )
    plan = replace(original.plan, recommendations=(recommendation,))
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    blocked = replace(
        original, plan=plan, region_results=(replace(region, recommendation=recommendation),),
    )
    _fake_matrix(monkeypatch, blocked, factor=0.5)
    selected, receipt = retry_withheld_matrices(blocked, workflow.config, seed=1)
    assert receipt["adopted"]
    assert selected.plan is plan
    assert all(
        item["center_quantification"] == "withheld"
        and "component_identity_ambiguous" in item["reasons"]
        for row in receipt["rows"] for item in row["after_permissions"]
    )


def test_real_two_component_retry_preserves_full_coupled_covariance(tmp_path):
    workflow = build_withheld_workflow(tmp_path, component_count=2)
    original = workflow.result
    original_config = workflow.config
    assert workflow.random_refit_status["eligible"], dict(workflow.random_refit_status)
    for expected_seed in (1, 2):
        prior = workflow.result
        workflow.start(workflow.retry_withheld, "Retry")
        _join(workflow)
        workflow.poll()
        assert workflow.error is None, workflow.error
        row, = workflow.random_refit_receipt["rows"]
        assert workflow.random_refit_receipt["seed"] == expected_seed
        assert workflow.random_refit_prior is prior
        assert workflow.config is original_config
        region = workflow.result.region_results[0]
        matrix, = region.voltage_matrices
        provenance, = region.final_fit_provenance
        assert matrix is original.region_results[0].voltage_matrices[0]
        assert len(region.fits) == 5 and all(len(fit.components) == 2 for fit in region.fits)
        assert provenance.objective_row_ids == original.region_results[0].final_fit_provenance[0].objective_row_ids
        assert provenance.center_covariance is not None
        assert provenance.center_covariance.values.shape == (10, 10)
        assert len(provenance.center_covariance_axis_ids) == 10
        assert row["selected_loss"] <= row["prior_loss"]
        assert all(
            (new is old) == (row["selected"] == "prior")
            for old, new in zip(prior.region_results[0].fits, region.fits, strict=True)
        )


def test_source_changed_before_poll_cannot_attach_retry(workflow, monkeypatch):
    original = workflow.result
    _fake_matrix(monkeypatch, original, factor=0.5)
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)

    def changed(state):
        raise ValueError("raw source changed before publication")

    monkeypatch.setattr(workflow, "_verify_a_result_sources", changed)
    workflow.poll()
    assert workflow.result is original
    assert workflow.random_refit_receipt is None
    assert "raw source changed" in workflow.error


def test_refuses_no_result_and_no_target_without_solver(workflow, monkeypatch):
    assert SessionWorkflow().random_refit_status["reason"] == "no_final_result"
    original = workflow.result
    control = next(
        matrix for matrix in original.region_results[0].voltage_matrices
        if not any(item.matrix_id == matrix.matrix_id and item.trend_quantification == "withheld"
                   for item in region_center_permissions(original.region_results[0]))
    )
    monkeypatch.setattr(
        "sers_core.random_refit.region_center_permissions",
        lambda region: tuple(item for item in region_center_permissions(region) if item.matrix_id == control.matrix_id),
    )
    assert workflow.random_refit_status["reason"] == "no_withheld_targets"
    with pytest.raises(ValueError, match="No withheld"):
        retry_targets(original)
    with pytest.raises(ValueError, match="SessionWorkflow.start"):
        workflow.retry_withheld()


def test_refuses_changed_inputs_and_source_bindings(workflow, monkeypatch):
    original = workflow.result
    region = original.region_results[0]
    invalid = replace(region.fits[0], y_roi=region.fits[0].y_roi + 1.0)
    workflow._published.result = replace(
        original, region_results=(replace(region, fits=(invalid, *region.fits[1:])),),
    )
    assert workflow.random_refit_status["reason"] == "input_integrity_error"
    workflow._published.result = replace(original, input_admission=None)
    assert workflow.random_refit_status["reason"] == "source_binding_error"
    workflow._published.result = original

    def changed(state):
        raise ValueError("raw source changed")

    monkeypatch.setattr(workflow, "_verify_a_result_sources", changed)
    # Read-only status never rehashes live files on the owner's render tick.
    assert workflow.random_refit_status["eligible"]
    workflow.start(workflow.retry_withheld, "Retry")
    _join(workflow)
    workflow.poll()
    assert workflow.result is original
    assert "raw source changed" in workflow.error


def test_core_cancellation_and_readonly_status(workflow):
    original = workflow.result
    with pytest.raises(TypeError):
        workflow.random_refit_status["eligible"] = False

    def cancel():
        raise CancelledError()

    with pytest.raises(CancelledError):
        retry_withheld_matrices(original, workflow.config, seed=1, cancel_check=cancel)
    assert workflow.result is original
