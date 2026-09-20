from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal, assert_never

import numpy as np

from sers_core._cpa_evidence_schema import JsonValue
from sers_core._cpa_statistics_bindings import cpa_statistics_plan_settings
from sers_core.batch_plan import (
    BatchExclusion,
    BatchPlanSource,
    FrozenBatchPlan,
    freeze_batch_plan,
)
from sers_core.config import AnalysisConfig, acquisition_profile_sha256
from sers_core.cpa_band import CPA_BAND_MODELS, CPABandSettings
from sers_core.cpa_batch_evidence import CPAExecutionSpec, CPAUnitIdentity
from sers_core.io import load_spectral_record
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import (
    FrozenJsonMap,
    ResolvedAnalysisPlan,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
)
from tests.p1_support import actual_cn_result


@dataclass(frozen=True, slots=True)
class IdentityCase:
    source_root: Path
    records: tuple[SpectralRecord, ...]
    resolved_plan: ResolvedAnalysisPlan
    plan: FrozenBatchPlan
    cc_spec: CPAExecutionSpec
    cn_spec: CPAExecutionSpec


def _sources(records: tuple[SpectralRecord, ...]) -> tuple[BatchPlanSource, ...]:
    return tuple(
        BatchPlanSource(
            source_path=record.filepath,
            permitted_unconfirmed=True,
            unconfirmed_fields=tuple(record.metadata.get("unconfirmed_fields", ())),
            metadata=record.metadata,
        )
        for record in records
    )


def freeze_identity_plan(
    records: tuple[SpectralRecord, ...],
    resolved_plan: ResolvedAnalysisPlan,
    exclusions: tuple[BatchExclusion, ...] = (),
) -> FrozenBatchPlan:
    def freeze(settings: Mapping[str, JsonValue]) -> FrozenBatchPlan:
        return freeze_batch_plan(
            sources=_sources(records),
            settings_sha256="5" * 64,
            seed=47,
            revision="p1-cache-identity-test/v1",
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
            unconfirmed_analysis_permitted=True,
            bands=("CC", "CN"),
            settings=settings,
            staged_plan_sha256=resolved_plan.content_sha256,
            exclusions=exclusions,
        )

    initial = freeze({
        "fixture": "identity",
        "source_admission": {
            "discovered_count": len(records) + len(exclusions),
            "admitted_count": len(records),
            "excluded_count": len(exclusions),
            "exclusions_acknowledged": True,
        },
    })
    final = freeze(cpa_statistics_plan_settings(initial, records))
    assert tuple(item.source_sha256 for item in initial.records) == tuple(
        item.source_sha256 for item in final.records
    )
    return final


def _revision(band: Literal["CC", "CN"]) -> FrozenJsonMap:
    return freeze_json_mapping({
        "schema_version": "sers-cpa-numerical-revision/v1",
        "band": band,
        "sources": [{
            "path": "tests/p1_cache_identity_support.py",
            "symbol": None,
            "sha256": sha256(b"identity-fixture-source").hexdigest(),
        }],
        "codec": {
            "execution_schema": "sers-cpa-execution-spec/v1",
            "identity_schema": "sers-cpa-unit-identity/v1",
            "evidence_schema": (
                "sers-cpa-cc-evidence/v1" if band == "CC"
                else "sers-cpa-cn-evidence/v1"
            ),
        },
        "python": {
            "implementation": "fixture",
            "version": "fixture",
            "cache_tag": "fixture",
            "compiler": "fixture",
            "platform": "fixture",
            "machine": "fixture",
        },
        "dependencies": {
            name: {"version": "fixture", "build": None}
            for name in (
                "numpy", "scipy", "pybaselines", "numba", "llvmlite", "pentapy"
            )
        },
        "optional_backends": {"numba": False, "pentapy": False},
        "thread_environment": {},
    })


def execution_spec(
    band: Literal["CC", "CN"],
    resolved_plan: ResolvedAnalysisPlan,
) -> CPAExecutionSpec:
    match band:
        case "CC":
            effective = {
                "schema_version": "sers-cpa-effective-cc/v1",
                "cc_settings": asdict(CPABandSettings()),
                "models": [asdict(model) for model in CPA_BAND_MODELS],
                "input_policy": {
                    "native": True,
                    "normalization": "none",
                    "despike": False,
                    "endpoint_leveling": False,
                    "background": "joint_centered_polynomial",
                },
            }
        case "CN":
            config = AnalysisConfig(
                base_dir="identity-fixture",
                acquisition_profile=resolved_plan.acquisition_profile,
                acquisition_profile_sha256=acquisition_profile_sha256(
                    resolved_plan.acquisition_profile
                ),
                profile_source_kind="built_in",
                profile_base_id=resolved_plan.acquisition_profile.profile_id,
            )
            excluded = {"base_dir", "plot_scope", "verbose", "max_plots", "io_workers"}
            projected = asdict(config)
            effective = {
                "schema_version": "sers-cpa-effective-cn/v1",
                "analysis_config": {
                    field.name: projected[field.name]
                    for field in fields(config)
                    if field.name not in excluded
                },
                "resolved_plan": analysis_plan_to_dict(resolved_plan),
                "staged_plan_sha256": resolved_plan.content_sha256,
                "input_policy": {
                    "native": True,
                    "execution": "resolved_staged_analysis_plan",
                    "assessment_only": False,
                },
            }
        case unreachable:
            assert_never(unreachable)
    frozen_effective = freeze_json_mapping(effective)
    revision = _revision(band)
    revision_sha = canonical_sha256(revision)
    execution_sha = canonical_sha256({
        "schema_version": "sers-cpa-execution-spec/v1",
        "band": band,
        "effective_settings": frozen_effective,
        "numerical_revision_sha256": revision_sha,
    })
    return CPAExecutionSpec(
        band, frozen_effective, revision, revision_sha, execution_sha,
    )


def build_identity_case(root: Path) -> IdentityCase:
    result = actual_cn_result(root)
    assert result.plan is not None
    records = tuple(result.raw_records)
    plan = freeze_identity_plan(records, result.plan)
    return IdentityCase(
        root.resolve(),
        records,
        result.plan,
        plan,
        execution_spec("CC", result.plan),
        execution_spec("CN", result.plan),
    )


def with_ancillary(
    record: SpectralRecord,
    path: Path,
    *,
    field: str = "metadata",
) -> SpectralRecord:
    payload = path.read_bytes()
    metadata = dict(record.metadata)
    metadata["ancillary_bindings"] = [{
        "field": field,
        "path": str(path.resolve()),
        "sha256": sha256(payload).hexdigest(),
        "byte_size": len(payload),
    }]
    return replace(record, metadata=metadata)


def replace_record(
    records: tuple[SpectralRecord, ...],
    original: SpectralRecord,
    changed: SpectralRecord,
) -> tuple[SpectralRecord, ...]:
    return tuple(changed if record is original else record for record in records)


def changed_record(record: SpectralRecord, mutation: Literal["native_x", "native_y", "metadata", "timestamp"]) -> SpectralRecord:
    match mutation:
        case "native_x":
            values = record.wavenumbers.copy()
            values[0] += 0.125
            return replace(record, wavenumbers=values)
        case "native_y":
            values = record.intensities.copy()
            values[0] += 1.0
            return replace(record, intensities=values)
        case "metadata":
            return replace(record, metadata={**record.metadata, "identity_probe": "changed"})
        case "timestamp":
            assert record.datetime is not None
            return replace(record, datetime=record.datetime + timedelta(seconds=1))
        case unreachable:
            assert_never(unreachable)


def plan_with_additional_record(case: IdentityCase) -> tuple[FrozenBatchPlan, SpectralRecord, bytes]:
    path = case.source_root / "additional-selected" / "SPOTX" / "cpa_SPOTX_+0.4V.asc"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = Path(case.records[0].filepath).read_bytes()
    path.write_bytes(raw)
    extra = load_spectral_record(str(path.resolve()))
    return freeze_identity_plan((*case.records, extra), case.resolved_plan), extra, raw


def assert_cc_manifest(identity: CPAUnitIdentity, record: SpectralRecord) -> None:
    manifest = dict(identity.dependency_manifest)
    assert set(manifest) == {"schema_version", "records", "resolved_plan"}
    assert manifest["schema_version"] == "sers-cpa-source-dependencies/v1"
    assert manifest["resolved_plan"] is None
    source_record = dict(manifest["records"][0])
    assert set(source_record) == {
        "source_path", "source_sha256", "acquisition", "metadata",
        "unconfirmed_fields", "native_length", "ancillary_bindings",
    }
    assert source_record["source_path"] == Path(record.filepath).resolve().as_posix().casefold()
    assert source_record["native_length"] == record.wavenumbers.size
