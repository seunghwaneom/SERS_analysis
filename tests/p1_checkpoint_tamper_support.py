from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal, assert_never

from sers_core._cpa_evidence_schema import JsonValue

from sers_core.config import analysis_plan_content_sha256
from sers_core.cpa_batch_evidence import (
    CPAUnitIdentity,
    CompletedCPAUnit,
    decode_cc_result,
    decode_cn_result,
    encode_cc_result,
    encode_cn_result,
)
from sers_core.types import (
    ResolvedAnalysisPlan,
    canonical_json_bytes,
    canonical_sha256,
    freeze_json_mapping,
)
from tests.p1_checkpoint_support import (
    CheckpointCase,
    api,
    header_copy,
)


def manifest_path(root: Path, checkpoint_id: str) -> Path:
    return root / "checkpoints" / f"{checkpoint_id}.json"


def checkpoint_manifest(root: Path, checkpoint_id: str) -> dict[str, JsonValue]:
    value = json.loads(manifest_path(root, checkpoint_id).read_bytes())
    assert isinstance(value, dict)
    return value


def create_checkpoint(
    case: CheckpointCase,
    root: Path,
    units: tuple[CompletedCPAUnit, ...] | None = None,
) -> str:
    store = api().CPACheckpointStore.create(root, header_copy(case))
    checkpoint_id = ""
    for unit in case.units if units is None else units:
        checkpoint_id = store.commit_completed(unit, case.complete)
    assert checkpoint_id
    return checkpoint_id


def reseal_manifest(
    root: Path,
    checkpoint_id: str,
    payload: dict[str, JsonValue],
) -> str:
    body = {
        key: value
        for key, value in payload.items()
        if key != "checkpoint_sha256"
    }
    digest = sha256(canonical_json_bytes(body)).hexdigest()
    payload["checkpoint_sha256"] = digest
    new_id = f"{payload['sequence']:06d}-{digest}"
    old_path = manifest_path(root, checkpoint_id)
    new_path = manifest_path(root, new_id)
    if old_path != new_path:
        old_path.unlink()
    new_path.write_bytes(canonical_json_bytes(payload))
    return new_id


def _refresh_asset(
    payload: dict[str, JsonValue],
    relative: str,
    raw: bytes,
) -> None:
    matches = [
        item for item in payload["assets"]
        if item["path"] == relative
    ]
    assert len(matches) == 1
    matches[0]["sha256"] = sha256(raw).hexdigest()
    matches[0]["byte_size"] = len(raw)


def replace_run(
    root: Path,
    checkpoint_id: str,
    run: dict[str, JsonValue],
) -> str:
    raw = canonical_json_bytes(run)
    (root / "run.json").write_bytes(raw)
    payload = checkpoint_manifest(root, checkpoint_id)
    payload["run_sha256"] = sha256(raw).hexdigest()
    _refresh_asset(payload, "run.json", raw)
    return reseal_manifest(root, checkpoint_id, payload)


def replace_evidence(
    root: Path,
    checkpoint_id: str,
    raw: bytes,
    *,
    unit_index: int = 0,
) -> str:
    payload = checkpoint_manifest(root, checkpoint_id)
    unit = payload["completed_units"][unit_index]
    key = unit["identity"]["key"]
    relative = f"units/{key}/evidence.json"
    (root / "units" / key / "evidence.json").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    unit["evidence_sha256"] = digest
    unit["origin"]["evidence_sha256"] = digest
    _refresh_asset(payload, relative, raw)
    return reseal_manifest(root, checkpoint_id, payload)


def cc_evidence(
    case: CheckpointCase,
    fault: Literal["wrong_target", "postassignment"],
) -> bytes:
    if fault == "wrong_target":
        result = decode_cc_result(case.units[0].evidence_json)
        other = decode_cc_result(case.units[1].evidence_json)
        return encode_cc_result(replace(result, filepath=other.filepath))
    payload = json.loads(case.units[0].evidence_json)
    payload["tracking_phase"] = "post_assignment"
    return canonical_json_bytes(payload)


def cn_evidence(
    case: CheckpointCase,
    fault: Literal["partial", "failed", "wrong_plan"],
) -> bytes:
    result = decode_cn_result(case.units[0].evidence_json)
    if fault == "partial":
        return encode_cn_result(replace(
            result,
            records=result.records[:-1],
            raw_records=result.raw_records[:-1],
            source_records=result.source_records[:-1],
        ))
    region = result.region_results[0]
    if fault == "failed":
        failed_region = replace(
            region,
            fits=tuple(
                replace(
                    fit,
                    success=False,
                    error="synthetic completed-call member failure",
                )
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
        return encode_cn_result(replace(
            result,
            region_results=(failed_region,),
        ))
    plan = result.plan
    assert isinstance(plan, ResolvedAnalysisPlan)
    changed_region = replace(
        plan.selected_regions[0],
        rationale=plan.selected_regions[0].rationale + " altered",
    )
    changed_plan = replace(
        plan,
        selected_regions=(changed_region,),
        content_sha256="",
    )
    changed_plan = replace(
        changed_plan,
        content_sha256=analysis_plan_content_sha256(changed_plan),
    )
    rebound_region = replace(
        region,
        region=changed_plan.selected_regions[0],
        recommendation=changed_plan.recommendations[0],
        final_decision=changed_plan.final_decisions[0],
    )
    return encode_cn_result(replace(
        result,
        plan=changed_plan,
        region_results=(rebound_region,),
    ))


def tamper_run(
    root: Path,
    checkpoint_id: str,
    fault: Literal["source", "metadata", "native", "spec"],
) -> str:
    run = json.loads((root / "run.json").read_bytes())
    binding = run["source_bindings"][0]
    dependency = binding["dependency"]
    if fault == "source":
        dependency["source_sha256"] = "0" * 64
    elif fault == "metadata":
        dependency["metadata"]["checkpoint_tamper"] = True
    elif fault == "native":
        dependency["native_length"] += 1
    else:
        spec = run["execution_specs"][0]
        spec["effective_settings"]["cc_settings"]["random_seed"] += 1
        spec["execution_sha256"] = canonical_sha256({
            "schema_version": "sers-cpa-execution-spec/v1",
            "band": spec["band"],
            "effective_settings": spec["effective_settings"],
            "numerical_revision_sha256": spec["numerical_revision_sha256"],
        })
    return replace_run(root, checkpoint_id, run)


def unit_directory(root: Path, checkpoint_id: str) -> Path:
    payload = checkpoint_manifest(root, checkpoint_id)
    key = payload["completed_units"][0]["identity"]["key"]
    return root / "units" / key


def trim_cn_identity(root: Path, checkpoint_id: str) -> str:
    payload = checkpoint_manifest(root, checkpoint_id)
    unit = payload["completed_units"][0]
    identity = unit["identity"]
    old_key = identity["key"]
    evidence = (root / "units" / old_key / "evidence.json").read_bytes()
    identity["target_ids"].pop()
    identity["dependency_manifest"]["records"].pop()
    body = {key: value for key, value in identity.items() if key != "key"}
    body["schema_version"] = "sers-cpa-unit-identity/v1"
    body["dependency_manifest"] = freeze_json_mapping(identity["dependency_manifest"])
    identity["key"] = canonical_sha256(body)
    typed = CPAUnitIdentity(
        identity["kind"], tuple(identity["target_ids"]), body["dependency_manifest"],
        identity["execution_sha256"], identity["staged_plan_sha256"], identity["key"],
    )
    CompletedCPAUnit(
        typed, unit["outcome"], evidence, unit["evidence_sha256"],
        freeze_json_mapping(unit["origin"]),
    )
    assert len(decode_cn_result(evidence).raw_records) == len(typed.target_ids) + 1
    (root / "units" / old_key).rename(root / "units" / typed.key)
    for item in payload["assets"]:
        if item["path"] == f"units/{old_key}/evidence.json":
            item["path"] = f"units/{typed.key}/evidence.json"
    return reseal_manifest(root, checkpoint_id, payload)
