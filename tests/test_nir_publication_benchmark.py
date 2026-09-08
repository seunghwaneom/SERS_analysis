from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from sers_core import pipeline
from nir_publication_benchmark_fixture import _write_corpus, _request


def test_benchmark_uses_region_seam_and_preserves_full_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one detectable spectrum, one no-candidate spectrum, and invalid truth bytes.
    corpus = tmp_path / "corpus"
    expected_x, expected_y = _write_corpus(corpus)
    before = {
        path.name: path.read_bytes()
        for path in corpus.iterdir()
    }
    fit_benchmark, request = _request(corpus)
    original = pipeline.fit_publication_region
    requests = []

    def observe(region_request, *, cancel_check=None):
        requests.append(region_request)
        return original(region_request, cancel_check=cancel_check)

    monkeypatch.setattr(pipeline, "fit_publication_region", observe)

    # When: the truth-free benchmark prediction runs through the real fitter.
    result = fit_benchmark(request)

    # Then: every observation is retained and fitting used exact full support.
    assert result.record_count == 2
    assert result.point_count == 482
    assert len(result.observations) == 2
    assert len(requests) == 1
    supplied = requests[0]
    assert supplied.baseline_specs == request.baseline_specs
    assert supplied.region.bounds_cm1 == (
        float(expected_x[0]),
        float(expected_x[-1]),
    )
    np.testing.assert_array_equal(
        supplied.records[0].wavenumbers,
        expected_x,
    )
    np.testing.assert_array_equal(
        supplied.records[0].intensities,
        expected_y,
    )
    assert "shape" not in supplied.records[0].metadata
    assert "fwhm_cm1" not in supplied.records[0].metadata
    assert result.observations[0].region_results
    variants = result.observations[0].region_results[0].variants
    assert variants
    assert any(
        variant.fit is not None
        and variant.fit.success
        and variant.fit.covariance is not None
        and variant.quantities is not None
        and variant.quantities.derived_covariance is not None
        for variant in variants
    )
    assert result.observations[1].status == "no_candidate"
    assert result.observations[1].region_results == ()
    assert len(result.predictions) == 1, {
        "status": result.observations[0].status,
        "reasons": result.observations[0].reasons,
        "recommendation": result.observations[0].region_results[0].recommendation,
    }
    if result.observations[0].region_results[0].recommendation.status != "recommended":
        assert not any(component.supported_before_truth for component in result.predictions[0].components)
    assert {
        path.name: path.read_bytes()
        for path in corpus.iterdir()
    } == before


def test_benchmark_retains_numerical_failure_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid candidate whose supplied-region fit fails numerically.
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    fit_benchmark, request = _request(corpus)

    def fail_region(region_request, *, cancel_check=None):
        del region_request, cancel_check
        raise FloatingPointError("fixture failure")

    monkeypatch.setattr(pipeline, "fit_publication_region", fail_region)

    # When: independent observations continue after the failure.
    result = fit_benchmark(replace(request, max_workers=2))

    # Then: both the failed and no-candidate observations remain accounted.
    assert [item.record_id for item in result.observations] == [
        "synthetic-0000-00",
        "synthetic-0000-01",
    ]
    assert result.observations[0].status == "numerical_failure"
    assert result.observations[0].reasons
    assert result.observations[1].status == "no_candidate"
    assert result.predictions == ()
