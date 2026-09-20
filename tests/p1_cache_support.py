from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

from sers_core.cpa_batch_evidence import (
    CPAExecutionSpec,
    CPAUnitIdentity,
    CompletedCPAUnit,
    encode_cc_result,
    encode_cn_result,
)
from sers_core.types import canonical_sha256, freeze_json_mapping
from tests.p1_support import actual_cc_fixture, actual_cn_result


@dataclass(frozen=True, slots=True)
class CacheEvidence:
    cc: bytes
    cn: bytes
    failed_cn: bytes
    cn_target_ids: tuple[str, ...]


def build_cc_evidence(root: Path) -> bytes:
    """Fit one real N0 CC fixture once and retain only its immutable bytes."""
    return encode_cc_result(actual_cc_fixture(root).results[0])


def build_cache_evidence(root: Path) -> CacheEvidence:
    """Build module-scoped immutable CC/CN evidence through the N0 codecs."""
    cc = build_cc_evidence(root / "cc")
    cn_result = actual_cn_result(root / "cn")
    region = cn_result.region_results[0]
    failed_region = replace(
        region,
        fits=tuple(
            replace(fit, success=False, error="synthetic completed-call member failure")
            for fit in region.fits
        ),
        spot_slopes=(),
        slope_covariance=None,
        aggregate_slopes=(),
        final_fit_provenance=tuple(
            replace(
                item,
                fit_status="fit_failed",
                center_covariance=None,
                covariance_method=None,
                covariance_source=None,
                used_all_active_native_points=False,
                center_covariance_axis_ids=(),
            )
            for item in region.final_fit_provenance
        ),
    )
    failed_result = replace(cn_result, region_results=(failed_region,))
    target_ids = tuple(f"cn-target-{index}" for index in range(len(cn_result.records)))
    return CacheEvidence(
        cc=cc,
        cn=encode_cn_result(cn_result),
        failed_cn=encode_cn_result(failed_result),
        cn_target_ids=target_ids,
    )


def unit_identity(
    kind: Literal["cc_record", "cn_resolved_group"],
    target_ids: tuple[str, ...],
    marker: str,
) -> CPAUnitIdentity:
    """Construct a genuine typed identity with a distinct synthetic dependency revision."""
    band: Literal["CC", "CN"] = "CC" if kind == "cc_record" else "CN"
    settings = freeze_json_mapping({"fixture_revision": marker})
    revision = freeze_json_mapping({
        "implementation_sha256": sha256(marker.encode()).hexdigest(),
    })
    revision_sha = canonical_sha256(revision)
    execution_sha = canonical_sha256({
        "schema_version": "sers-cpa-execution-spec/v1",
        "band": band,
        "effective_settings": settings,
        "numerical_revision_sha256": revision_sha,
    })
    specification = CPAExecutionSpec(
        band, settings, revision, revision_sha, execution_sha,
    )
    dependencies = freeze_json_mapping({"fixture_dependency": marker})
    staged_plan_sha = (
        None if kind == "cc_record" else sha256(f"plan:{marker}".encode()).hexdigest()
    )
    key = canonical_sha256({
        "schema_version": "sers-cpa-unit-identity/v1",
        "kind": kind,
        "target_ids": list(target_ids),
        "dependency_manifest": dependencies,
        "execution_sha256": specification.execution_sha256,
        "staged_plan_sha256": staged_plan_sha,
    })
    return CPAUnitIdentity(
        kind,
        target_ids,
        dependencies,
        specification.execution_sha256,
        staged_plan_sha,
        key,
    )


def completed_unit(
    evidence: bytes,
    identity: CPAUnitIdentity,
    *,
    outcome: Literal["completed_eligible", "completed_review_required"] = "completed_eligible",
) -> CompletedCPAUnit:
    """Bind genuine codec bytes to a typed completed unit."""
    evidence_sha = sha256(evidence).hexdigest()
    return CompletedCPAUnit(
        identity=identity,
        outcome=outcome,
        evidence_json=evidence,
        evidence_sha256=evidence_sha,
        origin=freeze_json_mapping({
            "origin_plan_id": sha256(f"origin:{identity.key}".encode()).hexdigest(),
            "numerical_call": "tests.p1_cache_support.synthetic_n0_fixture",
            "unit_kind": identity.kind,
            "evidence_sha256": evidence_sha,
        }),
    )
