"""Closed checkpoint format and immutable candidate contracts."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Literal, assert_never

import numpy as np
import pytest

from sers_core._cpa_evidence_schema import JsonValue
from sers_core.config import build_analysis_plan_draft
from sers_core.cpa_batch_evidence import decode_cc_result
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import (
    AnalysisPlanDraft, ResolvedAnalysisPlan, canonical_json_bytes,
    canonical_sha256, freeze_json_mapping,
)
from tests.p1_checkpoint_read_guard import block_source_reads
from tests.p1_checkpoint_support import (
    CheckpointCase, api, checkpoint_cases, header_copy, ledger_dict, plain,
)

type Cases = tuple[CheckpointCase, CheckpointCase]


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def _manifest(root: Path, identifier: str) -> dict[str, JsonValue]:
    return json.loads((root / "checkpoints" / f"{identifier}.json").read_bytes())


@pytest.mark.parametrize("index", (0, 1))
def test_cc_cn_cold_roundtrip(tmp_path: Path, checkpoint_cases: Cases, monkeypatch: pytest.MonkeyPatch, index: int) -> None:
    case = checkpoint_cases[index]
    module = api()
    root = tmp_path / "roundtrip"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    identifiers = tuple(store.commit_completed(unit, case.complete) for unit in case.units)
    del store
    with monkeypatch.context() as guarded:
        block_source_reads(guarded, case.source_root)
        candidate = module.read_cpa_checkpoint(root, identifiers[-1])
    assert candidate.checkpoint_id == identifiers[-1]
    assert candidate.checkpoint_sha256 == identifiers[-1].split("-", 1)[1]
    assert candidate.checkpoint_root == root.resolve()
    assert canonical_json_bytes(candidate.header) == canonical_json_bytes(case.header)
    assert plain(candidate.ledger) == ledger_dict(case.complete)
    expected = tuple(sorted(case.units, key=lambda item: item.identity.key))
    assert candidate.completed_units == expected
    expected_plan = header_copy(case)["resolved_cn_plan"]
    if expected_plan is None:
        assert candidate.resolved_cn_plan is None
    else:
        assert isinstance(candidate.resolved_cn_plan, ResolvedAnalysisPlan)
        assert analysis_plan_to_dict(candidate.resolved_cn_plan) == expected_plan
    expected_files = {".sers_run_output", "run.json"}
    expected_files.update(f"checkpoints/{value}.json" for value in identifiers)
    expected_files.update(f"units/{unit.identity.key}/evidence.json" for unit in case.units)
    assert set(_tree(root)) == expected_files
    assert (root / ".sers_run_output").read_bytes() == b"sers-cpa-checkpoint/v1\n"
    assert (root / "run.json").read_bytes() == canonical_json_bytes(case.header)


def test_full_ledger_origins_and_exclusions(tmp_path: Path, checkpoint_cases: Cases) -> None:
    module = api()
    case, other = checkpoint_cases
    changed = []
    for unit in case.units:
        origin = plain(unit.origin)
        origin["origin_plan_id"] = other.initial.plan_id
        changed.append(replace(unit, origin=freeze_json_mapping(origin)))
    root = tmp_path / "historical-origins"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    identifiers = [store.commit_completed(unit, case.complete) for unit in changed]
    candidate = module.read_cpa_checkpoint(root, identifiers[-1])
    assert plain(candidate.ledger) == ledger_dict(case.complete)
    assert plain(candidate.ledger)["exclusions"] == ledger_dict(case.complete)["exclusions"]
    assert case.complete.exclusions
    assert {unit.identity.key: unit.origin for unit in candidate.completed_units} == {
        unit.identity.key: unit.origin for unit in changed
    }


@pytest.mark.parametrize("change", ("unknown", "missing", "nonfinite", "duplicate", "unselected"))
def test_header_closed_finite_and_exact_specs(
    tmp_path: Path, checkpoint_cases: Cases,
    change: Literal["unknown", "missing", "nonfinite", "duplicate", "unselected"],
) -> None:
    module = api()
    case = checkpoint_cases[1] if change == "unselected" else checkpoint_cases[0]
    header = header_copy(case)
    match change:
        case "unknown":
            header["unknown"] = True
        case "missing":
            header["execution_specs"] = []
        case "nonfinite":
            header["provenance"]["invalid"] = float("inf")
        case "duplicate":
            header["execution_specs"].append(header["execution_specs"][0])
        case "unselected":
            header["execution_specs"].append(header_copy(checkpoint_cases[0])["execution_specs"][0])
        case unreachable:
            assert_never(unreachable)
    root = tmp_path / "invalid-header"
    with pytest.raises(ValueError):
        module.CPACheckpointStore.create(root, header)
    assert not root.exists()


def test_resolved_plan_cannot_reset(tmp_path: Path, checkpoint_cases: Cases) -> None:
    module = api()
    header = header_copy(checkpoint_cases[1])
    resolved = analysis_plan_from_dict(header["resolved_cn_plan"])
    assert isinstance(resolved, ResolvedAnalysisPlan)
    draft = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=resolved.acquisition_profile,
        candidates=resolved.candidates, selected_regions=resolved.selected_regions,
        preprocessing_provenance=resolved.preprocessing_provenance,
    )
    payload = analysis_plan_to_dict(draft)
    assert isinstance(analysis_plan_from_dict(payload), AnalysisPlanDraft)
    header["resolved_cn_plan"] = payload
    spec = header["execution_specs"][0]
    spec["effective_settings"]["resolved_plan"] = payload
    spec["effective_settings"]["staged_plan_sha256"] = draft.content_sha256
    spec["execution_sha256"] = canonical_sha256({
        "schema_version": "sers-cpa-execution-spec/v1", "band": "CN",
        "effective_settings": spec["effective_settings"],
        "numerical_revision_sha256": spec["numerical_revision_sha256"],
    })
    ledger = header["origin_ledger"]
    ledger["staged_plan_sha256"] = draft.content_sha256
    ledger["settings_sha256"] = spec["execution_sha256"]
    ledger["plan_id"] = canonical_sha256({key: ledger[key] for key in (
        "source_manifest_sha256", "settings_sha256", "settings", "selected_bands",
        "seed", "revision", "approvals", "unconfirmed_analysis_permitted",
        "run_spec_sha256", "staged_plan_sha256", "exclusions",
    )})
    root = tmp_path / "draft-refusal"
    with pytest.raises(ValueError):
        module.CPACheckpointStore.create(root, header)
    assert not root.exists()


@pytest.mark.parametrize("occupied", (False, True))
def test_existing_destination_refused(tmp_path: Path, checkpoint_cases: Cases, occupied: bool) -> None:
    module = api()
    root = tmp_path / "existing"
    root.mkdir()
    if occupied:
        (root / "sentinel").write_bytes(b"prior owner")
    before = _tree(root)
    with pytest.raises(FileExistsError):
        module.CPACheckpointStore.create(root, header_copy(checkpoint_cases[0]))
    assert root.is_dir() and _tree(root) == before


def test_two_snapshots_preserve_bytes(tmp_path: Path, checkpoint_cases: Cases) -> None:
    module = api()
    case = checkpoint_cases[0]
    root = tmp_path / "append-only"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    first_id = store.commit_completed(case.units[0], case.complete)
    before = _tree(root)
    second_id = store.commit_completed(case.units[1], case.complete)
    assert first_id.startswith("000001-") and second_id.startswith("000002-")
    for name, data in before.items():
        assert (root / name).read_bytes() == data
    fields = {"schema_version", "sequence", "run_sha256", "ledger",
              "completed_units", "assets", "reason", "checkpoint_sha256"}
    assert set(_manifest(root, first_id)) == set(_manifest(root, second_id)) == fields
    assert _manifest(root, first_id)["reason"] == "completed_unit"
    first, second = (module.read_cpa_checkpoint(root, item) for item in (first_id, second_id))
    assert first.completed_units == case.units[:1]
    assert {unit.identity.key for unit in second.completed_units} == {
        unit.identity.key for unit in case.units[:2]
    }


def test_candidate_owns_data(tmp_path: Path, checkpoint_cases: Cases) -> None:
    module = api()
    case = checkpoint_cases[0]
    root = tmp_path / "ownership"
    header = header_copy(case)
    store = module.CPACheckpointStore.create(root, header)
    header["provenance"]["changed_after_creation"] = True
    identifier = store.commit_completed(case.units[0], case.complete)
    first, second = (module.read_cpa_checkpoint(root, identifier) for _ in range(2))
    assert first.completed_units[0] is not second.completed_units[0]
    assert canonical_json_bytes(first.header) == canonical_json_bytes(case.header)
    left, right = (decode_cc_result(item.completed_units[0].evidence_json).fits[0].raw_y for item in (first, second))
    assert not np.shares_memory(left, right)
    expected = right.copy()
    left[0] += 1000
    np.testing.assert_array_equal(right, expected)
    assert module.read_cpa_checkpoint(root, identifier).completed_units[0] == case.units[0]


def test_completed_without_reference_is_historical(tmp_path: Path, checkpoint_cases: Cases) -> None:
    module = api()
    case = checkpoint_cases[0]
    root = tmp_path / "historical-misses"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    identifier = store.commit_ledger(case.complete, "historical_only")
    candidate = module.read_cpa_checkpoint(root, identifier)
    assert plain(candidate.ledger) == ledger_dict(case.complete)
    assert candidate.completed_units == ()
    assert _manifest(root, identifier)["reason"] == "historical_only"
    assert not tuple((root / "units").rglob("evidence.json"))
