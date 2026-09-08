from dataclasses import replace
import copy

import numpy as np
import pytest

from sers_core.analysis import aggregate_spot_slopes
from sers_core.reporting import _plain_json
from sers_core.types import SlopeCovariance, SlopeCovarianceOrderEntry, SpotSlopeResult


def _slope(spot: str, value: float) -> SpotSlopeResult:
    return SpotSlopeResult(
        region_id="region", matrix_id="a" * 64, selected_choice_id="pseudo_voigt_1",
        candidate_id="peak", component_id="component-1", spot_id=spot,
        status="slope_included", method="correlated_gls", voltage_count=3,
        slope=value, standard_error=1.0, interval_95=(value - 1.96, value + 1.96),
        interval_type="local-linear correlated-covariance 95% interval",
    )


def test_aggregate_rejects_mixed_selected_model_context() -> None:
    rows = (_slope("A", 1.0), replace(_slope("B", 3.0), selected_choice_id="asymmetric_pseudo_voigt_1"))
    with pytest.raises(ValueError, match="selected.*choice|model context"):
        aggregate_spot_slopes(rows, None)


def test_aggregate_rejects_duplicate_full_slope_rows() -> None:
    row = _slope("A", 1.0)
    with pytest.raises(ValueError, match="duplicate.*slope|duplicate.*identity"):
        aggregate_spot_slopes((row, row), None)


def test_native_correlated_weights_may_be_negative_and_are_not_clipped() -> None:
    rows = (_slope("A", 1.0), _slope("B", 3.0))
    matrix = np.array([[1.0, 1.5], [1.5, 4.0]])
    covariance = SlopeCovariance(
        matrix, tuple(SlopeCovarianceOrderEntry(*row.identity) for row in rows),
        "center_covariance_gls_propagation", "local-linear correlated-covariance 95% interval",
    )
    result = aggregate_spot_slopes(rows, covariance)[0]
    weights = np.linalg.solve(matrix, np.ones(2))
    weights /= weights.sum()
    assert weights[1] < 0
    assert result.mean_slope == pytest.approx(weights @ np.array([1.0, 3.0]))
    assert result.standard_error == pytest.approx(np.sqrt(weights @ matrix @ weights))
    payload = _plain_json(result)
    assert payload.get("aggregation") is not None
    assert payload["aggregation"]["actual_weights"] == pytest.approx(weights.tolist())


def test_covariance_fallback_keeps_missing_interval_and_descriptive_spread() -> None:
    result = aggregate_spot_slopes((_slope("A", 1.0), _slope("B", 3.0)), None)[0]
    assert result.mean_slope == 2.0
    assert result.standard_error is None and result.interval_95 is None
    assert result.between_spot_sd == pytest.approx(np.sqrt(2.0))


def test_new_inference_discloses_conditional_plugin_interval_without_population_claim() -> None:
    from sers_core.analysis import compute_correlated_slope_inference
    from tests.test_analysis import _correlated_slope_fixture

    fits, provenance, _ = _correlated_slope_fixture()
    slopes, _, _ = compute_correlated_slope_inference(fits[0].region_id, "pseudo_voigt_1", fits, provenance)
    assert slopes
    assert slopes[0].interval_95 is not None
    payload = _plain_json(slopes[0])
    assert payload.get("inference") is not None
    assert payload["inference"]["uncertainty_kind"] == "conditional_fit_covariance"
    assert payload["inference"]["plug_in_covariance"] is True
    assert payload["inference"]["independent_unit_count"] is None
    assert payload["inference"]["potential_effect_attribution"] == "unresolved"


def _annotated_manifest(tmp_path):
    from sers_core.analysis import _inference_contract
    from sers_core.reporting import write_report_manifest
    from tests.test_reporting import _global_reporting_result

    result = _global_reporting_result(str(tmp_path / "source.asc"))
    region = result.region_results[0]
    spot = region.spot_slopes[0]
    spot = replace(spot, inference=_inference_contract(spot, (-0.5, 0.5)))
    region = replace(region, spot_slopes=(spot,), aggregate_slopes=aggregate_spot_slopes((spot,), region.slope_covariance))
    return write_report_manifest(replace(result, region_results=(region,)), tmp_path / "report")


def test_report_rejects_changed_aggregate_weights_and_covariance_basis(tmp_path) -> None:
    from sers_core.reporting import load_report_manifest

    manifest = _annotated_manifest(tmp_path)
    loaded = load_report_manifest(manifest)
    assert loaded.inference_support == "declared_conditional_or_descriptive"
    assert loaded.experimental_inference_supported is False
    for mutation in ("weights", "source_covariance", "independent_count", "interval_kind"):
        changed = copy.deepcopy(manifest)
        region = changed["regions"][0]
        if mutation == "weights":
            region["aggregate_slopes"][0]["aggregation"]["actual_weights"][0] = 0.5
        elif mutation == "source_covariance":
            region["slope_covariance"]["values"][0][0] *= 4.0
        elif mutation == "independent_count":
            region["spot_slopes"][0]["inference"]["independent_unit_count"] = 5
        else:
            region["spot_slopes"][0]["inference"]["uncertainty_kind"] = "hierarchical"
        expected_error = {
            "weights": "[Aa]ggregate|covariance",
            "source_covariance": "[Aa]ggregate|covariance",
            "independent_count": "independent|[Ee]xperimental",
            "interval_kind": "uncertainty|producer",
        }[mutation]
        with pytest.raises(ValueError, match=expected_error):
            load_report_manifest(changed)


def test_historical_unproduced_method_is_readable_but_not_supported(tmp_path) -> None:
    from sers_core.reporting import load_report_manifest, write_report_manifest
    from tests.test_reporting import _global_reporting_result

    old = write_report_manifest(_global_reporting_result(str(tmp_path / "source.asc")), tmp_path / "old-report")
    loaded = load_report_manifest(old)
    assert loaded.inference_support == "unsupported_method"
    assert loaded.experimental_inference_supported is False


def test_aggregate_rejects_different_projection_targets() -> None:
    from sers_core.analysis import _inference_contract

    first, second = _slope("A", 1.0), _slope("B", 3.0)
    first = replace(first, inference=_inference_contract(first, (-0.5, 0.5)))
    second = replace(second, inference=_inference_contract(second, (-0.4, 0.4)))
    with pytest.raises(ValueError, match="target mappings"):
        aggregate_spot_slopes((first, second), None)
