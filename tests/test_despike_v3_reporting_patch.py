"""Closed, version-preserving despike provenance in reviewed A evidence."""
from dataclasses import replace

import pytest

from sers_core.config import analysis_plan_content_sha256
from sers_core.preprocess import DESPIKE_ALGORITHM
from sers_core.reporting import (
    _a_preprocessing_payload,
    _plain_json,
    build_a_references,
    validate_a_evidence_reference,
    validate_a_result_reference,
)
from sers_core.types import freeze_json_mapping
from tests.test_reporting import _a_reference_result


@pytest.mark.parametrize("algorithm", [
    "guarded_modified_z_aggregate_edges/v2",
    "guarded_modified_z_aggregate_edges/v3",
    "guarded_modified_z_aggregate_edges/v4",
])
def test_versioned_despike_provenance_round_trips_without_relabelling(tmp_path, algorithm):
    result = _a_reference_result(str(tmp_path / "source.asc"))
    preprocessing = _plain_json(result.plan.preprocessing_provenance)
    assert preprocessing["despike"]["algorithm"] == DESPIKE_ALGORITHM
    preprocessing["despike"]["algorithm"] = algorithm
    plan = replace(result.plan, preprocessing_provenance=freeze_json_mapping(preprocessing))
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    references = build_a_references(replace(result, plan=plan))
    result_payload = references.result_ref.to_dict()
    evidence_payload = references.evidence_ref.to_dict()
    assert result_payload["projection"]["preprocessing"]["despike"]["algorithm"] == algorithm
    assert evidence_payload["projection"]["preprocessing"]["despike"]["algorithm"] == algorithm
    assert validate_a_result_reference(result_payload).sha256 == references.result_ref.sha256
    assert validate_a_evidence_reference(evidence_payload).sha256 == references.evidence_ref.sha256


@pytest.mark.parametrize("algorithm", [
    "guarded_modified_z_aggregate_edges/v2",
    "guarded_modified_z_aggregate_edges/v3",
    "guarded_modified_z_aggregate_edges/v4",
])
@pytest.mark.parametrize("change", [
    {"algorithm": "guarded_modified_z_aggregate_edges/v5"},
    {"algorithm": None},
    {"enabled": "true"},
    {"threshold": float("inf")},
    {"max_passes": 0},
    {"max_width_cm1": -1.0},
    {"unregistered_setting": 1},
])
def test_versioned_despike_provenance_keeps_closed_validation(tmp_path, algorithm, change):
    result = _a_reference_result(str(tmp_path / "source.asc"))
    preprocessing = _plain_json(result.plan.preprocessing_provenance)
    preprocessing["despike"].update(algorithm=algorithm)
    preprocessing["despike"].update(change)
    with pytest.raises(ValueError, match="despike"):
        _a_preprocessing_payload(preprocessing)
