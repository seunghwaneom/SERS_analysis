from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core import pipeline
from sers_core.config import (
    AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile,
)
from sers_core.fitters import StagedRegionFitter
from sers_core.types import FitResult, ModelChoice
from tests.test_fitters import _global_voltage_input


def _two_matrix_input():
    region, inputs, records = _global_voltage_input(points=61)
    renamed = {
        path: path.replace("/global-voltage/", "/second-matrix/")
        for path in inputs.record_ids
    }
    records.update({
        renamed[path]: replace(record, filepath=renamed[path])
        for path, record in tuple(records.items())
    })
    expanded = replace(
        inputs,
        record_ids=inputs.record_ids + tuple(renamed.values()),
        filepaths=inputs.filepaths + tuple(renamed.values()),
        x_values=inputs.x_values * 2,
        corrected_y_values=inputs.corrected_y_values * 2,
        fit_masks=inputs.fit_masks * 2,
        sigma_values=inputs.sigma_values * 2,
        baseline_values=inputs.baseline_values * 2,
    )
    return region, expanded, records


def test_voltage_progress_precedes_work_and_preserves_numerical_results(monkeypatch):
    region, inputs, records = _two_matrix_input()
    options = dict(fit_attempts=1, fit_maxfev=200, random_seed=7)
    choice = ModelChoice("pseudo_voigt", 2)
    profile = built_in_acquisition_profile()
    reference = StagedRegionFitter(region, profile, **options).fit_voltage_sets(
        inputs, choice, records,
    )
    fitter = StagedRegionFitter(region, profile, **options)
    events = []
    matrix_starts = []
    original = fitter.fit_voltage_matrix

    def checked_matrix(*args, **kwargs):
        matrix_starts.append(events[-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(fitter, "fit_voltage_matrix", checked_matrix)
    actual = fitter.fit_voltage_sets(
        inputs, choice, records,
        progress_callback=lambda completed, total: events.append((completed, total)),
    )
    assert matrix_starts == [(0, 6), (3, 6)]
    assert events == [(count, 6) for count in range(7)]
    for observed, expected in zip(actual, reference, strict=True):
        assert observed.filepath == expected.filepath
        assert observed.success == expected.success
        assert observed.fit_strategy == expected.fit_strategy
        assert observed.parameter_order == expected.parameter_order
        np.testing.assert_array_equal(observed.fitted_y, expected.fitted_y)
        np.testing.assert_array_equal(observed.covariance, expected.covariance)


@pytest.mark.parametrize("cancel_at, expected_matrices", [(0, 0), (3, 1)])
def test_voltage_progress_cancellation_stops_before_next_matrix(
    monkeypatch, cancel_at, expected_matrices,
):
    region, inputs, records = _two_matrix_input()
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1, fit_maxfev=200,
    )
    cancelled = False
    matrices = 0
    original = fitter.fit_voltage_matrix

    class Cancelled(Exception):
        pass

    def check_cancel():
        if cancelled:
            raise Cancelled

    def progress(completed, total):
        nonlocal cancelled
        assert total == 6
        cancelled = completed == cancel_at

    def checked_matrix(*args, **kwargs):
        nonlocal matrices
        matrices += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fitter, "fit_voltage_matrix", checked_matrix)
    with pytest.raises(Cancelled):
        fitter.fit_voltage_sets(
            inputs, ModelChoice("pseudo_voigt", 2), records,
            cancel_check=check_cancel, progress_callback=progress,
        )
    assert matrices == expected_matrices


def test_independent_fallback_progress_is_delivered_between_records(monkeypatch):
    region, inputs, records = _global_voltage_input(points=61)
    for record in records.values():
        record.metadata["is_voltage_applied"] = False
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1, fit_maxfev=200,
    )
    events = []
    starts = []
    original = fitter._fit_record

    def checked_record(*args, **kwargs):
        starts.append(events[-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(fitter, "_fit_record", checked_record)
    fitter.fit_voltage_sets(
        inputs, ModelChoice("pseudo_voigt", 2), records,
        progress_callback=lambda completed, total: events.append((completed, total)),
    )
    assert starts == [(0, 3), (1, 3), (2, 3)]
    assert events == [(count, 3) for count in range(4)]


def test_final_pipeline_progress_accumulates_across_regions(monkeypatch):
    region, inputs, record_map = _global_voltage_input(points=61)
    records = list(record_map.values())
    regions = (region, replace(region, region_id="second-region"))
    choice = ModelChoice("pseudo_voigt", 2)
    profile = built_in_acquisition_profile()
    plan = SimpleNamespace(
        recommendations=tuple(SimpleNamespace(
            region_id=item.region_id, assessment_input_sha256=None,
            status="recommended",
        ) for item in regions),
        final_decisions=tuple(SimpleNamespace(region_id=item.region_id, choice=choice)
                              for item in regions),
        selected_regions=regions, acquisition_profile=profile, content_sha256="a" * 64,
    )
    events = []
    starts = []

    class Fitter:
        last_voltage_matrices = ()
        last_matrix_fit_provenance = ()
        last_iteration_traces = ()
        last_voltage_audit = {}
        last_record_audit = ()

        def __init__(self, selected_region, _profile, **_kwargs):
            self.region = selected_region

        def fit_voltage_sets(self, region_input, _choice, _records, *,
                             cancel_check=None, progress_callback=None):
            starts.append(events[-1])
            results = []
            progress_callback(0, len(region_input.record_ids))
            for index, record_id in enumerate(region_input.record_ids):
                results.append(FitResult(
                    filepath=record_id, region_id=self.region.region_id,
                    region_bounds_cm1=self.region.bounds_cm1,
                    model_family="pseudo_voigt", components=(), parameter_order=(),
                    covariance=None, success=True, error=None,
                ))
                progress_callback(index + 1, len(region_input.record_ids))
            return tuple(results)

    monkeypatch.setattr(pipeline, "StagedRegionFitter", Fitter)
    monkeypatch.setattr(pipeline, "_with_staged_record_metadata", lambda fit, _: fit)
    monkeypatch.setattr(pipeline, "_final_optimization_audit", lambda *a, **k: {"regions": [{}]})
    monkeypatch.setattr(pipeline, "_assessment_policy_diagnostics", lambda *a, **k: {})
    config = AnalysisConfig(
        base_dir="/synthetic", verbose=False, acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
    )
    result = pipeline._run_staged_final_fits(
        records, records, config,
        plan, {item.region_id: inputs for item in regions},
        progress_callback=lambda *event: events.append(event), cancel_check=None,
    )
    assert starts == [("final_fit", 0, 6), ("final_fit", 3, 6)]
    counts = [current for stage, current, total in events if stage == "final_fit"]
    assert counts == sorted(counts)
    assert set(counts) == set(range(7))
    assert all(total == 6 for stage, _, total in events if stage == "final_fit")
    assert events[-1] == ("finalize", 2, 2)
    assert result.diagnostics["fit_count"] == 6
