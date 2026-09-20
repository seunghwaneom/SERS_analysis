from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Literal, assert_never

import numpy as np
import pytest

from sers_core._cpa_evidence_cn_validation import _matrix_input_sha256
from sers_core.cpa_batch_evidence import decode_cn_result, encode_cn_result
from sers_core.scenarios import analysis_plan_to_dict
from tests.p1_support import actual_cn_result

def test_real_cn_round_trip_restores_plan_records_matrices_slopes_and_ownership(
    tmp_path: Path,
) -> None:
    # Given: a genuinely reviewed and resolved coupled CN workflow result.
    original = actual_cn_result(tmp_path)
    matrix = original.region_results[0].voltage_matrices[0]
    padded_shape = (matrix.x.shape[0], matrix.x.shape[1] + 1)
    active_mask = np.zeros(padded_shape, dtype=bool)
    active_mask[:, :-1] = matrix.active_mask
    padded = []
    for array in (matrix.x, matrix.y, matrix.sigma):
        values = np.full(padded_shape, np.nan)
        values[:, :-1] = array
        padded.append(values)
    padded_matrix = replace(
        matrix,
        x=padded[0],
        y=padded[1],
        sigma=padded[2],
        active_mask=active_mask,
    )
    padded_matrix = replace(
        padded_matrix,
        matrix_input_sha256=_matrix_input_sha256(padded_matrix),
    )
    region = original.region_results[0]
    original.region_results = (
        replace(
            region,
            voltage_matrices=(padded_matrix,),
            final_fit_provenance=tuple(
                replace(item, matrix_input_sha256=padded_matrix.matrix_input_sha256)
                for item in region.final_fit_provenance
            ),
        ),
    )

    # When: the complete result is encoded and decoded twice.
    payload = encode_cn_result(original)
    first = decode_cn_result(payload)
    second = decode_cn_result(payload)

    # Then: the genuine plan and all already-computed coupled evidence are restored.
    assert encode_cn_result(first) == payload
    assert first.plan is not None and original.plan is not None
    assert analysis_plan_to_dict(first.plan) == analysis_plan_to_dict(original.plan)
    assert first.plan.content_sha256 == original.plan.content_sha256
    assert first.draft is None
    assert len(first.region_results) == 1
    actual_region = first.region_results[0]
    expected_region = original.region_results[0]
    assert actual_region.summaries == expected_region.summaries
    assert actual_region.spot_slopes == expected_region.spot_slopes
    assert actual_region.aggregate_slopes == expected_region.aggregate_slopes
    assert first.diagnostics == original.diagnostics
    for actual, expected in zip(first.raw_records, original.raw_records, strict=True):
        assert actual.filepath == expected.filepath
        assert actual.metadata == expected.metadata
        np.testing.assert_array_equal(actual.wavenumbers, expected.wavenumbers)
        np.testing.assert_array_equal(actual.intensities, expected.intensities)
    for actual, expected in zip(actual_region.fits, expected_region.fits, strict=True):
        assert actual.fit_strategy == expected.fit_strategy
        assert actual.global_fit_id == expected.global_fit_id
        assert actual.global_shared_parameters == expected.global_shared_parameters
        assert actual.components == expected.components
        np.testing.assert_array_equal(actual.covariance, expected.covariance)
        np.testing.assert_array_equal(actual.x_roi, expected.x_roi)
        np.testing.assert_array_equal(actual.y_roi, expected.y_roi)
        np.testing.assert_array_equal(actual.fitted_y, expected.fitted_y)
        np.testing.assert_array_equal(actual.fit_mask, expected.fit_mask)
    actual_matrix = actual_region.voltage_matrices[0]
    np.testing.assert_array_equal(actual_matrix.active_mask, active_mask)
    assert np.all(np.isnan(actual_matrix.x[:, -1]))
    assert np.all(np.isnan(actual_matrix.y[:, -1]))
    assert np.all(np.isnan(actual_matrix.sigma[:, -1]))
    assert actual_region.final_fit_provenance[0].center_covariance is not None
    np.testing.assert_array_equal(
        actual_region.final_fit_provenance[0].center_covariance.values,
        expected_region.final_fit_provenance[0].center_covariance.values,
    )
    assert not np.shares_memory(first.records[0].intensities, second.records[0].intensities)
    assert not np.shares_memory(first.region_results[0].fits[0].fitted_y,
                                second.region_results[0].fits[0].fitted_y)
    first.records[0].intensities[0] += 1.0
    assert first.records[0].intensities[0] != second.records[0].intensities[0]

def test_cn_schema_shape_mask_plan_and_json_corruption_are_rejected(tmp_path: Path) -> None:
    # Given: canonical genuine coupled CN evidence.
    payload = encode_cn_result(actual_cn_result(tmp_path))
    document = json.loads(payload)

    # When/Then: each closed-schema or coupled numerical corruption refuses.
    changed = dict(document)
    changed["unknown"] = True
    with pytest.raises(ValueError, match="unknown"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    changed = json.loads(payload)
    changed["schema_version"] = "sers-cpa-cn-evidence/v999"
    with pytest.raises(ValueError, match="schema_version"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    changed = json.loads(payload)
    changed["result"]["records"][0]["wavenumbers"]["shape"] = [999]
    with pytest.raises(ValueError, match="shape"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    changed = json.loads(payload)
    numeric = changed["result"]["regions"][0]["voltage_matrices"][0]["numeric"]
    active_row, active_column = next(
        (row_index, column_index)
        for row_index, row in enumerate(numeric["active_mask"])
        for column_index, is_active in enumerate(row) if is_active
    )
    numeric["x"][active_row][active_column] = None
    with pytest.raises(ValueError, match="active"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    changed = json.loads(payload)
    changed["result"]["plan"]["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="plan|content"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    changed = json.loads(payload)
    changed["result"]["regions"][0]["fits"][0]["filepath"] = "C:/unknown-target.asc"
    with pytest.raises(ValueError, match="target|cover"):
        decode_cn_result(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="duplicate"):
        decode_cn_result(b'{"schema_version":"x","schema_version":"y"}')
    with pytest.raises(ValueError, match="numeric constant"):
        decode_cn_result(b'{"schema_version":NaN}')

type CNCorruption = Literal[
    "truncated_fitted_curve",
    "covariance_parameter_order_mismatch",
    "matrix_hash_disagrees_with_retained_provenance",
    "changed_active_matrix_value_with_old_digest",
    "nan_center_in_successful_fit",
]

@pytest.fixture(scope="module")
def retained_cn_payload(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    return encode_cn_result(actual_cn_result(tmp_path_factory.mktemp("cn-corruption")))

@pytest.mark.parametrize(
    "corruption",
    (
        "truncated_fitted_curve",
        "covariance_parameter_order_mismatch",
        "matrix_hash_disagrees_with_retained_provenance",
        "changed_active_matrix_value_with_old_digest",
        "nan_center_in_successful_fit",
    ),
)
def test_cn_rejects_internally_inconsistent_retained_evidence(
    retained_cn_payload: bytes,
    corruption: CNCorruption,
) -> None:
    # Given: one targeted corruption of otherwise genuine retained CN evidence.
    document = json.loads(retained_cn_payload)
    result = document["result"]
    match corruption:
        case "truncated_fitted_curve":
            curve = result["regions"][0]["fits"][0]["arrays"]["fitted_y"]
            curve["shape"] = [1]
            curve["values"] = curve["values"][:1]
        case "covariance_parameter_order_mismatch":
            covariance = result["regions"][0]["fits"][0]["arrays"]["covariance"]
            assert covariance is not None
            covariance["shape"] = [1, 1]
            covariance["values"] = covariance["values"][:1]
        case "matrix_hash_disagrees_with_retained_provenance":
            result["regions"][0]["voltage_matrices"][0]["matrix_input_sha256"] = "0" * 64
        case "changed_active_matrix_value_with_old_digest":
            numeric = result["regions"][0]["voltage_matrices"][0]["numeric"]
            row, column = next(
                (row_index, column_index)
                for row_index, cells in enumerate(numeric["active_mask"])
                for column_index, active in enumerate(cells) if active
            )
            numeric["y"][row][column] += 1.0
        case "nan_center_in_successful_fit":
            fit = result["regions"][0]["fits"][0]
            assert fit["success"]
            fit["components"][0]["center_cm1"] = {
                "availability": "nonfinite", "nonfinite": "nan", "value": None,
            }
        case unreachable:
            assert_never(unreachable)

    # When/Then: decode refuses rather than restoring inconsistent evidence.
    with pytest.raises(ValueError):
        decode_cn_result(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode(),
        )
