from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np

from nir_publication_benchmark_fixture import _request, _write_corpus
from scripts.nir_benchmark_support.nir_benchmark_evidence import persist_prediction_evidence
from sers_core.nir_publication_result import OperationalValidity


def test_driver_hashes_every_executed_numerical_dependency() -> None:
    # Given: the operational driver without executing its main entry point.
    namespace = runpy.run_module(
        "scripts.nir_benchmark_support.run_nir_publication_benchmark",
        run_name="benchmark_hash_audit",
    )

    # When: its actual executed code-hash paths are inspected.
    paths = set(namespace["CODE_PATHS"])

    # Then: numerical, protocol, scoring, and operational dependencies are bound.
    assert {
        "sers_core/fitters.py",
        "sers_core/models.py",
        "sers_core/preprocess.py",
        "sers_core/candidate_discovery.py",
        "sers_core/nir_publication_fitting.py",
        "sers_core/types.py",
        "sers_core/nir_publication_geometry.py",
        "sers_core/nir_publication_protocol.py",
        "scripts/nir_benchmark_support/nir_benchmark_arrays.py",
        "scripts/nir_benchmark_support/nir_candidate_projection.py",
    } <= paths
    assert namespace["persist_prediction_evidence"] is persist_prediction_evidence
    root = Path(__file__).resolve().parents[1]
    assert all((root / relative).is_file() for relative in paths)


def test_prediction_evidence_retains_joint_and_alternative_numerics(tmp_path: Path) -> None:
    # Given: a tiny corpus fitted through the real publication-region API.
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    fit_benchmark, request = _request(corpus)
    result = fit_benchmark(request)

    # When: truth-free prediction evidence is persisted.
    output = tmp_path / "evidence"
    persist_prediction_evidence(result, output)

    # Then: ragged covariance and parameter projections audit every fit variant.
    rows = [json.loads(line) for line in (output / "benchmark-predictions.jsonl").read_text().splitlines()]
    executed = [variant for row in rows for variant in row["variants"] if variant["fit_success"] is not None]
    assert executed
    assert all(variant["parameter_order"] and variant["parameters"] for variant in executed)
    assert all("assessment" in variant and "baseline_provenance" in variant for variant in executed)
    with np.load(output / "benchmark-predictions.npz", allow_pickle=False) as arrays:
        assert arrays["prediction_covariance_offsets"].shape == (result.record_count + 1,)
        assert arrays["prediction_covariance_shapes"].shape == (result.record_count, 2)
        assert arrays["variant_parameter_offsets"].shape == (sum(len(row["variants"]) for row in rows) + 1,)
        assert arrays["variant_fit_covariance_values"].size > 0
        assert arrays["variant_quantity_covariance_values"].size > 0
        prediction = result.observations[0].prediction
        assert prediction is not None and prediction.quantities.derived_covariance is not None
        start, stop = arrays["prediction_covariance_offsets"][:2]
        np.testing.assert_array_equal(
            arrays["prediction_covariance_values"][start:stop].reshape(arrays["prediction_covariance_shapes"][0]),
            prediction.quantities.derived_covariance,
        )
        first_variant = result.observations[0].region_results[0].variants[0]
        assert first_variant.fit is not None and first_variant.fit.covariance is not None
        start, stop = arrays["variant_fit_covariance_offsets"][:2]
        np.testing.assert_array_equal(
            arrays["variant_fit_covariance_values"][start:stop].reshape(arrays["variant_fit_covariance_shapes"][0]),
            first_variant.fit.covariance,
        )


def test_failed_alternative_preserves_unavailable_parameters_and_metrics(tmp_path: Path) -> None:
    # Given: a retained failed alternative with a declared model but no parameters.
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    fit_benchmark, request = _request(corpus)
    result = fit_benchmark(request)
    observation = result.observations[0]
    region = observation.region_results[0]
    variant = region.variants[-1]
    assert variant.fit is not None and variant.assessment is not None
    failed = replace(
        variant,
        fit=replace(variant.fit, success=False, components=(), covariance=None, error="solver_failure", aicc=float("inf")),
        assessment=replace(variant.assessment, eligible=False, covariance_condition=float("inf"), rejection_reasons=("solver_failure",)),
        quantities=None, components=(),
        operational_validity=OperationalValidity("fit_failed", ("solver_failure",)),
    )
    changed_region = replace(region, variants=(*region.variants[:-1], failed))
    changed_observation = replace(observation, region_results=(changed_region,))
    changed = replace(result, observations=(changed_observation, *result.observations[1:]))

    # When: strict prediction evidence is written.
    output = tmp_path / "failed-evidence"
    persist_prediction_evidence(changed, output)

    # Then: missing numerics stay unavailable and their reasons survive.
    first = json.loads((output / "benchmark-predictions.jsonl").read_text().splitlines()[0])
    saved = first["variants"][-1]
    assert saved["fit"]["parameters"] == []
    assert saved["fit"]["aicc"] is None
    assert saved["assessment"]["covariance_condition"] is None
    assert saved["operational_reasons"] == ["solver_failure"]
    assert saved["assessment"]["rejection_reasons"] == ["solver_failure"]
