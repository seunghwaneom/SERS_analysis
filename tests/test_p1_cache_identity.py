from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import importlib
from pathlib import Path
from typing import Literal, assert_never, get_args

import numpy as np
import pytest

from sers_core.batch_plan import BatchExclusion
from sers_core.config import analysis_plan_content_sha256
from sers_core.cpa_batch_evidence import CPAUnitIdentity
from sers_core.io import load_spectral_record
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import canonical_sha256, freeze_json_mapping
from tests.p1_cache_identity_support import (
    IdentityCase,
    assert_cc_manifest,
    build_identity_case,
    changed_record,
    execution_spec,
    freeze_identity_plan,
    plan_with_additional_record,
    replace_record,
    with_ancillary,
)

type IdentityMutation = Literal["source_bytes", "native_x", "native_y", "metadata", "timestamp", "ancillary"]
type InvalidInput = Literal[
    "root_escape", "nonfinite", "duplicate_native", "duplicate_member", "target_mismatch",
    "exclusion_collision", "ancillary_escape", "ancillary_duplicate", "ancillary_malformed",
]

@pytest.fixture(scope="module")
def identity_case(tmp_path_factory: pytest.TempPathFactory) -> IdentityCase:
    return build_identity_case(tmp_path_factory.mktemp("p1-cache-identity"))


def _factories() -> tuple[Callable[..., CPAUnitIdentity], Callable[..., CPAUnitIdentity]]:
    try:
        module = importlib.import_module("sers_core._cpa_cache_identity")
    except ModuleNotFoundError:
        module = None
    assert module is not None and callable(getattr(module, "cc_unit_identity", None)), (
        "cc_unit_identity production callable is absent"
    )
    assert callable(getattr(module, "cn_unit_identity", None)), (
        "cn_unit_identity production callable is absent"
    )
    from sers_core._cpa_cache_identity import cc_unit_identity, cn_unit_identity
    return cc_unit_identity, cn_unit_identity


def _forbidden_read(_path: str | Path) -> bytes:
    raise AssertionError("incomplete or unauthorized input reached a byte-read seam")


def _forbid_byte_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    source_module = importlib.import_module("sers_core._cpa_cache_sources")
    monkeypatch.setattr(source_module, "_file_sha256", _forbidden_read)
    monkeypatch.setattr(Path, "read_bytes", _forbidden_read)


@pytest.mark.parametrize("mutation", get_args(IdentityMutation.__value__))
def test_stale_source_native_metadata_and_ancillary_refuse(
    identity_case: IdentityCase,
    mutation: IdentityMutation,
) -> None:
    cc_unit_identity, _ = _factories()
    original = identity_case.records[0]
    records = identity_case.records
    plan = identity_case.plan
    path = Path(original.filepath)
    original_bytes = path.read_bytes()
    ancillary: Path | None = None
    if mutation == "ancillary":
        ancillary = identity_case.source_root / "ancillary-metadata.json"
        ancillary.write_bytes(b'{"metal":"Au"}')
        original = with_ancillary(original, ancillary)
        records = replace_record(records, identity_case.records[0], original)
        plan = freeze_identity_plan(records, identity_case.resolved_plan)
    baseline = cc_unit_identity(
        plan, original, identity_case.cc_spec, source_root=identity_case.source_root,
    )

    try:
        match mutation:
            case "source_bytes":
                lines = original_bytes.splitlines(keepends=True)
                row = bytearray(lines[3])
                row[-3] = ord("1") if row[-3] != ord("1") else ord("2")
                lines[3] = bytes(row)
                path.write_bytes(b"".join(lines))
                changed = load_spectral_record(str(path.resolve()))
            case "native_x" | "native_y" | "metadata" | "timestamp":
                changed = changed_record(original, mutation)
            case "ancillary":
                assert ancillary is not None
                ancillary.write_bytes(b'{"metal":"Ag"}')
                changed = with_ancillary(original, ancillary)
            case unreachable:
                assert_never(unreachable)

        with pytest.raises(ValueError):
            cc_unit_identity(
                plan, original if mutation in ("source_bytes", "ancillary") else changed,
                identity_case.cc_spec, source_root=identity_case.source_root,
            )

        fresh_records = replace_record(records, original, changed)
        fresh_plan = freeze_identity_plan(fresh_records, identity_case.resolved_plan)
        fresh = cc_unit_identity(
            fresh_plan, changed, identity_case.cc_spec,
            source_root=identity_case.source_root,
        )
        assert fresh.key != baseline.key
    finally:
        path.write_bytes(original_bytes)


def test_cc_record_scope_and_intake_authority(identity_case: IdentityCase, monkeypatch: pytest.MonkeyPatch) -> None:
    cc_unit_identity, cn_unit_identity = _factories()
    first = identity_case.records[0]
    expanded_plan, extra, raw = plan_with_additional_record(identity_case)
    expected = cc_unit_identity(
        identity_case.plan, first, identity_case.cc_spec,
        source_root=identity_case.source_root,
    )
    assert_cc_manifest(expected, first)
    raw_path = Path(extra.filepath)
    changed = bytearray(raw)
    changed[-3] = ord("1") if changed[-3] != ord("1") else ord("2")
    raw_path.write_bytes(changed)
    try:
        actual = cc_unit_identity(
            expanded_plan, first, identity_case.cc_spec,
            source_root=identity_case.source_root,
        )
        broader_root = cc_unit_identity(
            expanded_plan, first, identity_case.cc_spec,
            source_root=identity_case.source_root.parent,
        )
        assert actual == expected == broader_root
        _forbid_byte_reads(monkeypatch)
        with pytest.raises(ValueError, match="complete.*selected|membership"):
            cn_unit_identity(expanded_plan, identity_case.records, identity_case.resolved_plan, identity_case.cn_spec, source_root=identity_case.source_root)
    finally:
        raw_path.write_bytes(raw)

    settings = dict(identity_case.plan.settings)
    bindings = dict(settings["acquisition_bindings"])
    bindings.pop(expected.target_ids[0])
    settings["acquisition_bindings"] = bindings
    missing = replace(identity_case.plan, settings=freeze_json_mapping(settings))
    with pytest.raises(ValueError, match="binding"):
        cc_unit_identity(
            missing, first, identity_case.cc_spec,
            source_root=identity_case.source_root,
        )


def test_cn_order_membership_and_decision_invalidate(identity_case: IdentityCase) -> None:
    _, cn_unit_identity = _factories()
    baseline = cn_unit_identity(
        identity_case.plan, identity_case.records, identity_case.resolved_plan,
        identity_case.cn_spec, source_root=identity_case.source_root,
    )
    resolved_payload = dict(baseline.dependency_manifest)["resolved_plan"]
    assert canonical_sha256(resolved_payload) == canonical_sha256(
        analysis_plan_to_dict(identity_case.resolved_plan)
    )
    reordered = cn_unit_identity(
        identity_case.plan, tuple(reversed(identity_case.records)),
        identity_case.resolved_plan, identity_case.cn_spec,
        source_root=identity_case.source_root,
    )
    assert reordered.key != baseline.key
    assert reordered.target_ids == tuple(reversed(baseline.target_ids))

    with pytest.raises(ValueError):
        cn_unit_identity(
            identity_case.plan, identity_case.records[:-1], identity_case.resolved_plan,
            identity_case.cn_spec, source_root=identity_case.source_root,
        )

    decision = replace(
        identity_case.resolved_plan.final_decisions[0], decided_by="identity-change",
    )
    stale = replace(identity_case.resolved_plan, final_decisions=(decision,))
    with pytest.raises(ValueError, match="content_sha256"):
        cn_unit_identity(
            identity_case.plan, identity_case.records, stale,
            identity_case.cn_spec, source_root=identity_case.source_root,
        )

    changed = replace(stale, content_sha256="")
    changed = replace(changed, content_sha256=analysis_plan_content_sha256(changed))
    changed_plan = freeze_identity_plan(identity_case.records, changed)
    changed_spec = execution_spec("CN", changed)
    fresh = cn_unit_identity(
        changed_plan, identity_case.records, changed, changed_spec,
        source_root=identity_case.source_root,
    )
    assert fresh.key != baseline.key
    with pytest.raises(ValueError):
        cn_unit_identity(
            changed_plan, identity_case.records, changed, identity_case.cn_spec,
            source_root=identity_case.source_root,
        )


@pytest.mark.parametrize("invalid", get_args(InvalidInput.__value__))
def test_invalid_and_unauthorized_inputs_never_open(
    identity_case: IdentityCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: InvalidInput,
) -> None:
    cc_unit_identity, cn_unit_identity = _factories()
    record = identity_case.records[0]
    plan = identity_case.plan
    root = identity_case.source_root
    call_cn = False
    match invalid:
        case "root_escape":
            root = tmp_path / "authorized"
            root.mkdir()
        case "nonfinite":
            values = record.intensities.copy()
            values[0] = np.nan
            record = replace(record, intensities=values)
        case "duplicate_native":
            record = replace(record, wavenumbers=np.concatenate((record.wavenumbers[:1], record.wavenumbers[:-1])))
            plan = freeze_identity_plan(replace_record(identity_case.records, identity_case.records[0], record), identity_case.resolved_plan)
        case "duplicate_member":
            call_cn = True
        case "target_mismatch":
            entry = replace(plan.records[0], target_id="target-00000000000000000000")
            plan = replace(plan, records=(entry, *plan.records[1:]))
        case "exclusion_collision":
            plan = replace(plan, exclusions=(BatchExclusion(record.filepath, "excluded"),))
        case "ancillary_escape":
            outside = tmp_path / "outside.json"
            outside.write_bytes(b"{}")
            record = with_ancillary(record, outside)
            records = replace_record(identity_case.records, identity_case.records[0], record)
            plan = freeze_identity_plan(records, identity_case.resolved_plan)
        case "ancillary_duplicate":
            ancillary = root / "duplicate.json"
            ancillary.write_bytes(b"{}")
            record = with_ancillary(record, ancillary)
            metadata = dict(record.metadata)
            metadata["ancillary_bindings"] *= 2
            record = replace(record, metadata=metadata)
            records = replace_record(identity_case.records, identity_case.records[0], record)
            plan = freeze_identity_plan(records, identity_case.resolved_plan)
        case "ancillary_malformed":
            metadata = dict(record.metadata)
            metadata["ancillary_bindings"] = [{"field": "metadata"}]
            record = replace(record, metadata=metadata)
            records = replace_record(identity_case.records, identity_case.records[0], record)
            plan = freeze_identity_plan(records, identity_case.resolved_plan)
        case unreachable:
            assert_never(unreachable)

    _forbid_byte_reads(monkeypatch)
    with pytest.raises(ValueError):
        if call_cn:
            cn_unit_identity(
                plan, (record, record), identity_case.resolved_plan,
                identity_case.cn_spec, source_root=root,
            )
        else:
            cc_unit_identity(plan, record, identity_case.cc_spec, source_root=root)
