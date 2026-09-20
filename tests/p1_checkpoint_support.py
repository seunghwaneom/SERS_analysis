"""Genuine synthetic checkpoint inputs, independent of checkpoint implementation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Literal, assert_never
from unittest.mock import patch

import pytest

from sers_core._cpa_evidence_schema import JsonValue
from sers_core.batch_plan import (
    BandLedgerEntry, BatchExclusion, BatchPlanSource, FrozenBatchPlan, freeze_batch_plan,
)
from sers_core.config import AnalysisConfig
from sers_core.cpa_band import native_band_input_sha256
from sers_core.cpa_batch_cache import (
    cc_execution_spec, cc_unit_identity, cn_execution_spec, cn_unit_identity,
    snapshot_numerical_revision,
)
from sers_core.cpa_batch_evidence import (
    CPAExecutionSpec, CPAUnitIdentity, CompletedCPAUnit, encode_cc_result, encode_cn_result,
)
from sers_core.cpa_statistics import cpa_statistics_plan_settings
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import (
    FrozenJsonMap, ResolvedAnalysisPlan, SpectralRecord, canonical_json_bytes,
    freeze_json_mapping,
)
import sers_core.session_workflow as workflow_module
from tests.p1_support import actual_cc_fixture, actual_cn_result


@dataclass(frozen=True, slots=True)
class CheckpointCase:
    band: Literal["CC", "CN"]
    header: FrozenJsonMap
    initial: FrozenBatchPlan
    complete: FrozenBatchPlan
    units: tuple[CompletedCPAUnit, ...]
    source_root: Path


def plain(value: JsonValue) -> JsonValue:
    return json.loads(canonical_json_bytes(value))


def header_copy(case: CheckpointCase) -> dict[str, JsonValue]:
    return json.loads(canonical_json_bytes(case.header))


def api() -> ModuleType:
    """Make missing new behavior an assertion, rather than a collection error."""
    assert importlib.util.find_spec("sers_core.cpa_checkpoint") is not None, (
        "The checkpoint API has not been implemented."
    )
    return importlib.import_module("sers_core.cpa_checkpoint")


def ledger_dict(plan: FrozenBatchPlan) -> dict[str, JsonValue]:
    data = asdict(plan)
    data["approvals"] = dict(plan.approvals)
    data["settings"] = plain(plan.settings)
    data["run_spec"] = plain(plan.run_spec)
    for output, record in zip(data["records"], plan.records, strict=True):
        output["metadata"] = plain(record.metadata)
    return json.loads(canonical_json_bytes(data))


def completed_ledger(plan: FrozenBatchPlan) -> FrozenBatchPlan:
    return replace(plan, records=tuple(
        replace(
            row, status="completed_review_required", reason="synthetic_review",
            bands=tuple(
                BandLedgerEntry(band.band, "completed_review_required", "synthetic_review")
                for band in row.bands
            ),
        ) for row in plan.records
    ))


def _freeze(
    records: tuple[SpectralRecord, ...],
    spec: CPAExecutionSpec,
    resolved: ResolvedAnalysisPlan | None,
) -> FrozenBatchPlan:
    effective = plain(spec.effective_settings)
    assert isinstance(effective, Mapping)
    match spec.band:
        case "CC":
            settings = effective["cc_settings"]
        case "CN":
            settings = effective["analysis_config"]
        case unreachable:
            assert_never(unreachable)
    assert isinstance(settings, Mapping)
    arguments = {
        "sources": tuple(BatchPlanSource(
            record.filepath, True, tuple(record.metadata.get("unconfirmed_fields", ())),
            record.metadata,
        ) for record in records),
        "settings_sha256": spec.execution_sha256,
        "seed": settings["random_seed"], "revision": spec.numerical_revision_sha256,
        "approvals": {"source": True, "candidate_model": True, "review": True, "roles": True},
        "unconfirmed_analysis_permitted": True, "bands": (spec.band,),
        "staged_plan_sha256": None if resolved is None else resolved.content_sha256,
        "exclusions": (BatchExclusion(str(Path(records[0].filepath).parent / "excluded.asc"), "not_selected"),),
    }
    initial = freeze_batch_plan(**arguments, settings={"source_admission": {
        "discovered_count": len(records) + 1, "admitted_count": len(records),
        "excluded_count": 1, "exclusions_acknowledged": True,
    }})
    return freeze_batch_plan(**arguments, settings=cpa_statistics_plan_settings(initial, records))


def _unit(
    evidence: bytes, identity: CPAUnitIdentity, plan: FrozenBatchPlan,
) -> CompletedCPAUnit:
    digest = sha256(evidence).hexdigest()
    return CompletedCPAUnit(identity, "completed_review_required", evidence, digest,
        freeze_json_mapping({
            "origin_plan_id": plan.plan_id, "numerical_call": "actual_synthetic_fixture",
            "unit_kind": identity.kind, "evidence_sha256": digest,
        }))


def _case(
    root: Path, records: tuple[SpectralRecord, ...], spec: CPAExecutionSpec,
    resolved: ResolvedAnalysisPlan | None, evidence: tuple[bytes, ...],
) -> CheckpointCase:
    plan = _freeze(records, spec, resolved)
    match resolved:
        case None:
            identities = tuple(cc_unit_identity(plan, row, spec, source_root=root) for row in records)
        case ResolvedAnalysisPlan():
            identities = (cn_unit_identity(plan, records, resolved, spec, source_root=root),)
        case unreachable:
            assert_never(unreachable)
    units = tuple(_unit(data, identity, plan) for data, identity in zip(evidence, identities, strict=True))
    dependencies = {
        target: dependency
        for identity in identities
        for target, dependency in zip(
            identity.target_ids, plain(identity.dependency_manifest)["records"], strict=True,
        )
    }
    by_path = {str(Path(row.filepath)): row for row in records}
    bindings = []
    effective = plain(spec.effective_settings)
    for entry in plan.records:
        source = by_path[entry.source_path]
        match spec.band:
            case "CC":
                bounds = effective["cc_settings"]["bounds_cm1"]
                x, y = source.wavenumbers, source.intensities
                mask = (x >= bounds[0]) & (x <= bounds[1])
                cc_input = {
                    "native_sha256": native_band_input_sha256(x, y),
                    "primary_sha256": native_band_input_sha256(x[mask], y[mask]),
                    "primary_length": int(mask.sum()),
                    "narrow_sha256": None, "narrow_length": None,
                }
            case "CN":
                cc_input = None
            case unreachable:
                assert_never(unreachable)
        bindings.append({
            "target_id": entry.target_id, "dependency": dependencies[entry.target_id],
            "cc_input": cc_input,
        })
    spec_data = asdict(spec)
    spec_data["effective_settings"] = plain(spec.effective_settings)
    spec_data["numerical_revision"] = plain(spec.numerical_revision)
    header = freeze_json_mapping({
        "schema_version": "sers-cpa-run/v1", "origin_ledger": ledger_dict(plan),
        "execution_specs": [spec_data], "source_bindings": bindings,
        "resolved_cn_plan": None if resolved is None else analysis_plan_to_dict(resolved),
        "log": ["genuine synthetic numerical calls completed"],
        "provenance": {"fixture": "checkpoint", "historical_permission_only": True},
    })
    return CheckpointCase(spec.band, header, plan, completed_ledger(plan), units, root)


def build_cases(root: Path) -> tuple[CheckpointCase, CheckpointCase]:
    cc = actual_cc_fixture(root / "cc")
    with patch.object(
        workflow_module, "run_analysis_on_records",
        wraps=workflow_module.run_analysis_on_records,
    ) as observed:
        cn = actual_cn_result(root / "cn")
    assert observed.call_args is not None
    config = observed.call_args.args[1]
    assert isinstance(config, AnalysisConfig)
    assert cn.plan is not None
    cc_spec = cc_execution_spec(cc.results[0].settings, numerical_revision=snapshot_numerical_revision("CC"))
    cn_spec = cn_execution_spec(config, cn.plan, numerical_revision=snapshot_numerical_revision("CN"))
    return (
        _case(root / "cc", cc.records, cc_spec, None, tuple(encode_cc_result(row) for row in cc.results)),
        _case(root / "cn", tuple(cn.raw_records), cn_spec, cn.plan, (encode_cn_result(cn),)),
    )


@pytest.fixture(scope="module")
def checkpoint_cases(tmp_path_factory: pytest.TempPathFactory) -> tuple[CheckpointCase, CheckpointCase]:
    return build_cases(tmp_path_factory.mktemp("checkpoint-sources"))
