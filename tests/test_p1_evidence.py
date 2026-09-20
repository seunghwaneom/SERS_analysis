from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

import pytest

from sers_core.cpa_batch_evidence import (
    CPAExecutionSpec, CPAUnitIdentity, CompletedCPAUnit, band_payload_from_dict,
    encode_cc_result,
)
from sers_core.types import canonical_sha256, freeze_json_mapping
from tests.p1_support import actual_cc_fixture, recovery_cc_fixture, scalar_hierarchy_fixture

def _execution_spec() -> CPAExecutionSpec:
    settings = freeze_json_mapping({"bounds_cm1": [1930.0, 2100.0], "seed": 1337})
    revision = freeze_json_mapping({"python": "3.13", "source_sha256": "a" * 64})
    revision_sha = canonical_sha256(revision)
    execution_sha = canonical_sha256({
        "schema_version": "sers-cpa-execution-spec/v1",
        "band": "CC",
        "effective_settings": settings,
        "numerical_revision_sha256": revision_sha,
    })
    return CPAExecutionSpec("CC", settings, revision, revision_sha, execution_sha)

def _identity(spec: CPAExecutionSpec) -> CPAUnitIdentity:
    dependencies = freeze_json_mapping({"source_sha256": "b" * 64})
    key = canonical_sha256({
        "schema_version": "sers-cpa-unit-identity/v1",
        "kind": "cc_record",
        "target_ids": ["target-a"],
        "dependency_manifest": dependencies,
        "execution_sha256": spec.execution_sha256,
        "staged_plan_sha256": None,
    })
    return CPAUnitIdentity(
        "cc_record", ("target-a",), dependencies, spec.execution_sha256, None, key,
    )

def test_execution_identity_and_completed_unit_enforce_canonical_hashes(tmp_path: Path) -> None:
    # Given: canonical execution, dependency, and evidence identities.
    spec = _execution_spec()
    identity = _identity(spec)
    evidence = encode_cc_result(actual_cc_fixture(tmp_path / "completed-unit").results[0])
    evidence_sha = sha256(evidence).hexdigest()

    # When: a completed immutable unit is constructed.
    unit = CompletedCPAUnit(
        identity,
        "completed_review_required",
        evidence,
        evidence_sha,
        freeze_json_mapping({
            "origin_plan_id": "c" * 64,
            "numerical_call": "sers_core.cpa_band.compare_cpa_band",
            "unit_kind": "cc_record",
            "evidence_sha256": evidence_sha,
        }),
    )

    # Then: bytes and all coupled hashes are retained and malformed copies refuse.
    assert unit.evidence_json == evidence
    with pytest.raises(ValueError, match="numerical_revision_sha256"):
        replace(spec, numerical_revision_sha256="0" * 64)
    with pytest.raises(ValueError, match="execution_sha256"):
        replace(spec, execution_sha256="0" * 64)
    with pytest.raises(ValueError, match="key"):
        replace(identity, key="0" * 64)
    with pytest.raises(ValueError, match="evidence_sha256"):
        replace(unit, evidence_sha256="0" * 64)
    with pytest.raises(ValueError, match="canonical"):
        replace(unit, evidence_json=b" " + evidence)

def test_identity_maps_own_nested_mutable_tuple_inputs(tmp_path: Path) -> None:
    # Given: canonical tuple maps containing caller-owned nested lists.
    settings_values = [1.0]
    dependency_values = ["source-a"]
    origin_values = ["worker-a"]
    settings = (("values", settings_values),)
    revision = freeze_json_mapping({"version": "synthetic"})
    revision_sha = canonical_sha256(revision)
    execution_sha = canonical_sha256({
        "schema_version": "sers-cpa-execution-spec/v1",
        "band": "CC",
        "effective_settings": settings,
        "numerical_revision_sha256": revision_sha,
    })
    spec = CPAExecutionSpec("CC", settings, revision, revision_sha, execution_sha)
    dependencies = (("sources", dependency_values),)
    key = canonical_sha256({
        "schema_version": "sers-cpa-unit-identity/v1",
        "kind": "cc_record",
        "target_ids": ["target-a"],
        "dependency_manifest": dependencies,
        "execution_sha256": execution_sha,
        "staged_plan_sha256": None,
    })
    identity = CPAUnitIdentity(
        "cc_record", ("target-a",), dependencies, execution_sha, None, key,
    )
    evidence = encode_cc_result(actual_cc_fixture(tmp_path / "owned-maps").results[0])
    evidence_sha = sha256(evidence).hexdigest()
    origin = (
        ("evidence_sha256", evidence_sha),
        ("numerical_call", "sers_core.cpa_band.compare_cpa_band"),
        ("origin_plan_id", "c" * 64),
        ("unit_kind", "cc_record"),
        ("workers", origin_values),
    )
    unit = CompletedCPAUnit(
        identity, "completed_review_required", evidence, evidence_sha, origin,
    )

    # When: each caller mutates its original nested list after validation.
    settings_values.append(2.0)
    dependency_values.append("source-b")
    origin_values.append("worker-b")

    # Then: every validated identity map retains its originally hashed value.
    assert spec.effective_settings == freeze_json_mapping({"values": [1.0]})
    assert identity.dependency_manifest == freeze_json_mapping({"sources": ["source-a"]})
    assert unit.origin == freeze_json_mapping({
        "evidence_sha256": evidence_sha,
        "numerical_call": "sers_core.cpa_band.compare_cpa_band",
        "origin_plan_id": "c" * 64,
        "unit_kind": "cc_record",
        "workers": ["worker-a"],
    })

def test_band_payload_from_dict_is_strict_deep_owned_and_importable(tmp_path: Path) -> None:
    # Given: fixture S's retained scalar payload dictionary.
    fixture = scalar_hierarchy_fixture(tmp_path)
    source = fixture.band_results[0][2].as_dict()

    # When: two payloads are reconstructed through the public boundary.
    first = band_payload_from_dict(source)
    second = band_payload_from_dict(source)

    # Then: values are immutable/deep-owned and malformed schema or shape refuses.
    assert first.as_dict() == source == second.as_dict()
    assert first.model_evidence is not second.model_evidence
    changed = dict(source)
    changed["unknown"] = True
    with pytest.raises(ValueError, match="unknown"):
        band_payload_from_dict(changed)
    changed = dict(source)
    changed["raw_y"] = changed["raw_y"][:-1]
    with pytest.raises(ValueError, match="equal length"):
        band_payload_from_dict(changed)

def test_recovery_fixture_uses_pretrigger_event_and_bounded_join(tmp_path: Path) -> None:
    # Given: fixture R's events exist before either real numerical call starts.
    fixture = recovery_cc_fixture(tmp_path)
    fixture.engine(fixture.records[0], fixture.settings)
    completed = Event()
    succeeded: list[bool] = []

    def run_second() -> None:
        try:
            fixture.engine(fixture.records[1], fixture.settings)
            succeeded.append(True)
        finally:
            completed.set()

    # When: the second real unit reaches the subscribed barrier.
    worker = Thread(target=run_second, name="p1-recovery-fixture", daemon=False)
    worker.start()
    assert fixture.second_entered.wait(timeout=30.0)
    assert fixture.call_count() == 2
    fixture.release_second.set()

    # Then: completion and join are bounded, with no timing sleep or swallowed failure.
    assert completed.wait(timeout=30.0)
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert succeeded == [True]
