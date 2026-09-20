"""Closed reversible numerical evidence for CPA cache and checkpoint units."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, assert_never

from ._cpa_evidence_band import band_payload_from_dict as _band_payload_from_dict
from ._cpa_evidence_cc import decode_cc_result as _decode_cc_result
from ._cpa_evidence_cc import encode_cc_result as _encode_cc_result
from ._cpa_evidence_cn_result import decode_cn_result as _decode_cn_result
from ._cpa_evidence_cn_result import encode_cn_result as _encode_cn_result
from ._cpa_evidence_schema import (
    JsonValue, _EXECUTION_SCHEMA, _IDENTITY_SCHEMA, _fail, _frozen_map,
    _parse_canonical_json, _plain_frozen, _sha,
)
from .cpa_band import CPABandResult
from .frozen_export import BandResultPayload
from .types import AnalysisResult, FrozenJsonMap, canonical_sha256


def encode_cc_result(result: CPABandResult) -> bytes:
    """Encode one pre-assignment CC engine result as canonical immutable JSON."""
    return _encode_cc_result(result)


def decode_cc_result(payload: bytes) -> CPABandResult:
    """Decode a closed CC evidence envelope into fresh mutable engine objects."""
    return _decode_cc_result(payload)


def encode_cn_result(result: AnalysisResult) -> bytes:
    """Encode a complete resolved coupled CN result without recomputation."""
    return _encode_cn_result(result)


def decode_cn_result(payload: bytes) -> AnalysisResult:
    """Decode complete coupled CN evidence into an independently owned result."""
    return _decode_cn_result(payload)


def band_payload_from_dict(payload: Mapping[str, JsonValue]) -> BandResultPayload:
    """Parse the existing frozen-output projection without permissive coercion."""
    return _band_payload_from_dict(payload)

@dataclass(frozen=True, slots=True)
class CPAExecutionSpec:
    band: Literal["CC", "CN"]
    effective_settings: FrozenJsonMap
    numerical_revision: FrozenJsonMap
    numerical_revision_sha256: str
    execution_sha256: str

    def __post_init__(self) -> None:
        if self.band not in ("CC", "CN"):
            _fail("CPAExecutionSpec.band", "must be CC or CN")
        settings = _frozen_map(self.effective_settings, "CPAExecutionSpec.effective_settings")
        revision = _frozen_map(self.numerical_revision, "CPAExecutionSpec.numerical_revision")
        object.__setattr__(self, "effective_settings", settings)
        object.__setattr__(self, "numerical_revision", revision)
        expected_revision = canonical_sha256(revision)
        if self.numerical_revision_sha256 != expected_revision:
            _fail("CPAExecutionSpec.numerical_revision_sha256", "does not match numerical_revision")
        expected_execution = canonical_sha256({
            "schema_version": _EXECUTION_SCHEMA,
            "band": self.band,
            "effective_settings": settings,
            "numerical_revision_sha256": expected_revision,
        })
        if self.execution_sha256 != expected_execution:
            _fail("CPAExecutionSpec.execution_sha256", "does not match the complete execution identity")

@dataclass(frozen=True, slots=True)
class CPAUnitIdentity:
    kind: Literal["cc_record", "cn_resolved_group"]
    target_ids: tuple[str, ...]
    dependency_manifest: FrozenJsonMap
    execution_sha256: str
    staged_plan_sha256: str | None
    key: str

    def __post_init__(self) -> None:
        targets = tuple(self.target_ids)
        if not targets or any(not isinstance(item, str) or not item for item in targets):
            _fail("CPAUnitIdentity.target_ids", "must contain nonblank target IDs")
        if len(set(targets)) != len(targets):
            _fail("CPAUnitIdentity.target_ids", "cannot contain duplicates")
        match self.kind:
            case "cc_record":
                if len(targets) != 1:
                    _fail("CPAUnitIdentity.target_ids", "cc_record requires exactly one target")
                if self.staged_plan_sha256 is not None:
                    _fail("CPAUnitIdentity.staged_plan_sha256", "must be null for cc_record")
            case "cn_resolved_group":
                if self.staged_plan_sha256 is None:
                    _fail("CPAUnitIdentity.staged_plan_sha256", "is required for cn_resolved_group")
            case unreachable:
                assert_never(unreachable)
        manifest = _frozen_map(self.dependency_manifest, "CPAUnitIdentity.dependency_manifest")
        object.__setattr__(self, "target_ids", targets)
        object.__setattr__(self, "dependency_manifest", manifest)
        _sha(self.execution_sha256, "CPAUnitIdentity.execution_sha256")
        if self.staged_plan_sha256 is not None:
            _sha(self.staged_plan_sha256, "CPAUnitIdentity.staged_plan_sha256")
        expected = canonical_sha256({
            "schema_version": _IDENTITY_SCHEMA,
            "kind": self.kind,
            "target_ids": list(targets),
            "dependency_manifest": manifest,
            "execution_sha256": self.execution_sha256,
            "staged_plan_sha256": self.staged_plan_sha256,
        })
        if self.key != expected:
            _fail("CPAUnitIdentity.key", "does not hash the complete canonical identity")

@dataclass(frozen=True, slots=True)
class CompletedCPAUnit:
    identity: CPAUnitIdentity
    outcome: Literal["completed_eligible", "completed_review_required"]
    evidence_json: bytes
    evidence_sha256: str
    origin: FrozenJsonMap

    def __post_init__(self) -> None:
        if not isinstance(self.identity, CPAUnitIdentity):
            _fail("CompletedCPAUnit.identity", "must be a CPAUnitIdentity")
        if self.outcome not in ("completed_eligible", "completed_review_required"):
            _fail("CompletedCPAUnit.outcome", "is not a reusable completed outcome")
        _parse_canonical_json(self.evidence_json, "CompletedCPAUnit.evidence_json")
        match self.identity.kind:
            case "cc_record":
                decode_cc_result(self.evidence_json)
            case "cn_resolved_group":
                decode_cn_result(self.evidence_json)
            case unreachable:
                assert_never(unreachable)
        _sha(self.evidence_sha256, "CompletedCPAUnit.evidence_sha256")
        if sha256(self.evidence_json).hexdigest() != self.evidence_sha256:
            _fail("CompletedCPAUnit.evidence_sha256", "does not match evidence_json")
        origin = _frozen_map(self.origin, "CompletedCPAUnit.origin")
        plain = _plain_frozen(origin)
        required = {"origin_plan_id", "numerical_call", "unit_kind", "evidence_sha256"}
        if not required <= set(plain):
            _fail("CompletedCPAUnit.origin", "must bind plan, numerical call, unit kind, and evidence hash")
        _sha(plain["origin_plan_id"], "CompletedCPAUnit.origin.origin_plan_id")
        if not isinstance(plain["numerical_call"], str) or not plain["numerical_call"].strip():
            _fail("CompletedCPAUnit.origin.numerical_call", "must be nonblank")
        if plain["unit_kind"] != self.identity.kind:
            _fail("CompletedCPAUnit.origin.unit_kind", "does not match identity.kind")
        if plain["evidence_sha256"] != self.evidence_sha256:
            _fail("CompletedCPAUnit.origin.evidence_sha256", "does not match evidence_json")
        object.__setattr__(self, "origin", origin)
