"""Source-bound factories for complete CPA numerical cache identities."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Final, Literal, assert_never

from ._cpa_cache_sources import _path_id, _resolve, source_dependencies
from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_types import fail
from .batch_plan import FrozenBatchPlan
from .cpa_batch_evidence import CPAExecutionSpec, CPAUnitIdentity
from .pipeline import _validate_staged_record_identity
from .scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from .types import (
    AnalysisPlanDraft,
    ResolvedAnalysisPlan,
    SpectralRecord,
    canonical_json_bytes,
    canonical_sha256,
    freeze_json_mapping,
)

_SOURCE_SCHEMA: Final = "sers-cpa-source-dependencies/v1"
_IDENTITY_SCHEMA: Final = "sers-cpa-unit-identity/v1"
_REVISION_SCHEMA: Final = "sers-cpa-numerical-revision/v1"
_REVISION_FIELDS: Final = {
    "schema_version", "band", "sources", "codec", "python", "dependencies",
    "optional_backends", "thread_environment",
}
_EFFECTIVE_FIELDS: Final = {
    "CC": {"schema_version", "cc_settings", "models", "input_policy"},
    "CN": {
        "schema_version", "analysis_config", "resolved_plan",
        "staged_plan_sha256", "input_policy",
    },
}
_EFFECTIVE_SCHEMAS: Final = {
    "CC": "sers-cpa-effective-cc/v1",
    "CN": "sers-cpa-effective-cn/v1",
}


def _plain_map(value: JsonValue, location: str) -> dict[str, JsonValue]:
    try:
        decoded = json.loads(canonical_json_bytes(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        fail(f"{location} must be finite canonical JSON: {exc}")
    if not isinstance(decoded, dict):
        fail(f"{location} must be a JSON object")
    return {str(key): item for key, item in decoded.items()}


def _spec_settings(
    spec: CPAExecutionSpec,
    band: Literal["CC", "CN"],
) -> dict[str, JsonValue]:
    if not isinstance(spec, CPAExecutionSpec) or spec.band != band:
        fail(f"{band} identity requires a matching CPAExecutionSpec")
    settings = _plain_map(spec.effective_settings, "spec.effective_settings")
    revision = _plain_map(spec.numerical_revision, "spec.numerical_revision")
    if set(settings) != _EFFECTIVE_FIELDS[band]:
        fail(f"{band} effective settings must use the closed schema fields")
    if settings["schema_version"] != _EFFECTIVE_SCHEMAS[band]:
        fail(f"{band} effective settings schema is invalid")
    if set(revision) != _REVISION_FIELDS:
        fail("Numerical revision must use the closed schema fields")
    if revision["schema_version"] != _REVISION_SCHEMA or revision["band"] != band:
        fail("Numerical revision schema or band does not match the identity")
    return settings


def _validate_plan_band(plan: FrozenBatchPlan, band: Literal["CC", "CN"]) -> None:
    if (
        len(plan.selected_bands) != len(set(plan.selected_bands))
        or band not in plan.selected_bands
    ):
        fail(f"Frozen plan does not select exactly one {band} band binding")


def _resolved_payload(
    resolved_plan: ResolvedAnalysisPlan,
) -> dict[str, JsonValue]:
    payload = _plain_map(
        freeze_json_mapping(analysis_plan_to_dict(resolved_plan)),
        "resolved_plan",
    )
    restored = analysis_plan_from_dict(payload)
    match restored:
        case ResolvedAnalysisPlan():
            if analysis_plan_to_dict(restored) != payload:
                fail("Resolved plan decoder changed or reset the supplied plan")
        case AnalysisPlanDraft():
            fail("CN identity requires a current resolved plan, not a reset draft")
        case unreachable:
            assert_never(unreachable)
    if len(resolved_plan.selected_regions) != 1:
        fail("CN identity requires exactly one selected resolved region")
    return payload


def cc_unit_identity(
    plan: FrozenBatchPlan,
    record: SpectralRecord,
    spec: CPAExecutionSpec,
    *,
    source_root: Path,
) -> CPAUnitIdentity:
    """Bind one CC record to its independent frozen source and execution inputs."""
    _validate_plan_band(plan, "CC")
    _spec_settings(spec, "CC")
    dependencies = source_dependencies(plan, (record,), source_root=source_root)
    target_id, source_record = dependencies[0]
    manifest = freeze_json_mapping({
        "schema_version": _SOURCE_SCHEMA,
        "records": [source_record],
        "resolved_plan": None,
    })
    key = canonical_sha256({
        "schema_version": _IDENTITY_SCHEMA,
        "kind": "cc_record",
        "target_ids": [target_id],
        "dependency_manifest": manifest,
        "execution_sha256": spec.execution_sha256,
        "staged_plan_sha256": None,
    })
    return CPAUnitIdentity(
        "cc_record", (target_id,), manifest, spec.execution_sha256, None, key,
    )


def cn_unit_identity(
    plan: FrozenBatchPlan,
    records: tuple[SpectralRecord, ...],
    resolved_plan: ResolvedAnalysisPlan,
    spec: CPAExecutionSpec,
    *,
    source_root: Path,
) -> CPAUnitIdentity:
    """Bind one complete ordered CN invocation without member-level aliases."""
    _validate_plan_band(plan, "CN")
    settings = _spec_settings(spec, "CN")
    payload = _resolved_payload(resolved_plan)
    if plan.staged_plan_sha256 != resolved_plan.content_sha256:
        fail("Frozen batch staged plan binding is missing or stale")
    if (
        settings["staged_plan_sha256"] != resolved_plan.content_sha256
        or canonical_sha256(settings["resolved_plan"]) != canonical_sha256(payload)
    ):
        fail("CN execution spec does not bind the supplied resolved plan")
    record_ids = tuple(record.filepath for record in records)
    candidate_ids = resolved_plan.candidates.record_ids
    if (
        not records
        or len(record_ids) != len(set(record_ids))
        or len(record_ids) != len(candidate_ids)
        or set(record_ids) != set(candidate_ids)
    ):
        fail("CN invocation must contain the complete unique resolved-plan membership")
    invocation_sources = tuple(
        _path_id(_resolve(record.filepath, "CN invocation source", strict=True))
        for record in records
    )
    selected_sources = tuple(
        _path_id(_resolve(entry.source_path, "CN selected plan source", strict=True))
        for entry in plan.records
    )
    if (
        len(invocation_sources) != len(set(invocation_sources))
        or len(selected_sources) != len(set(selected_sources))
        or len(invocation_sources) != len(selected_sources)
        or set(invocation_sources) != set(selected_sources)
    ):
        fail("CN invocation must cover the complete selected plan membership")
    _validate_staged_record_identity(list(records), resolved_plan)
    dependencies = source_dependencies(plan, records, source_root=source_root)
    target_ids = tuple(target_id for target_id, _ in dependencies)
    manifest = freeze_json_mapping({
        "schema_version": _SOURCE_SCHEMA,
        "records": [source_record for _, source_record in dependencies],
        "resolved_plan": payload,
    })
    key = canonical_sha256({
        "schema_version": _IDENTITY_SCHEMA,
        "kind": "cn_resolved_group",
        "target_ids": list(target_ids),
        "dependency_manifest": manifest,
        "execution_sha256": spec.execution_sha256,
        "staged_plan_sha256": resolved_plan.content_sha256,
    })
    return CPAUnitIdentity(
        "cn_resolved_group",
        target_ids,
        manifest,
        spec.execution_sha256,
        resolved_plan.content_sha256,
        key,
    )
