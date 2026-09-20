from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import sers_core.cpa_band as cpa_band_module
import sers_core.pipeline as pipeline_module
import sers_core.session_workflow as workflow_module
from sers_core.types import canonical_json_bytes
from tests.p1_checkpoint_read_guard import block_source_reads
from tests.p1_checkpoint_support import api, checkpoint_cases, completed_ledger, header_copy
from tests.p1_checkpoint_tamper_support import (
    cc_evidence, checkpoint_manifest, cn_evidence, create_checkpoint, manifest_path, replace_evidence,
    reseal_manifest, tamper_run, trim_cn_identity, unit_directory,
)


@pytest.mark.parametrize("fault", ("noncanonical", "nonfinite", "duplicate", "unknown"))
def test_noncanonical_nonfinite_duplicate_and_unknown_json(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    case = checkpoint_cases[1]
    root = tmp_path / "strict-json"
    checkpoint_id = create_checkpoint(case, root)
    path = manifest_path(root, checkpoint_id)
    raw = path.read_bytes()
    if fault == "noncanonical":
        path.write_bytes(raw + b"\n")
    elif fault == "nonfinite":
        needle = b'"sequence":1'
        assert needle in raw
        path.write_bytes(raw.replace(needle, b'"sequence":NaN', 1))
    elif fault == "duplicate":
        path.write_bytes(b'{"reason":"duplicate",' + raw[1:])
    else:
        payload = checkpoint_manifest(root, checkpoint_id)
        payload["unknown"] = True
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize("fault", ("filename", "body", "run", "unit"))
def test_filename_body_run_and_unit_digest_copies(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    root = tmp_path / "digest-copies"
    checkpoint_id = create_checkpoint(checkpoint_cases[1], root)
    payload = checkpoint_manifest(root, checkpoint_id)
    if fault == "filename":
        bad_id = checkpoint_id.split("-", 1)[0] + "-" + "0" * 64
        manifest_path(root, checkpoint_id).rename(manifest_path(root, bad_id))
        checkpoint_id = bad_id
    elif fault == "body":
        payload["reason"] = payload["reason"] + "_tampered"
        manifest_path(root, checkpoint_id).write_bytes(
            canonical_json_bytes(payload),
        )
    elif fault == "run":
        payload["run_sha256"] = "0" * 64
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    else:
        payload["completed_units"][0]["origin"]["evidence_sha256"] = "0" * 64
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize("fault", ("source", "metadata", "native", "spec"))
def test_rehashed_source_metadata_native_and_spec_mismatches(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    root = tmp_path / "rehashed-run"
    checkpoint_id = create_checkpoint(checkpoint_cases[0], root, checkpoint_cases[0].units[:1])
    checkpoint_id = tamper_run(root, checkpoint_id, fault)
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize("fault", ("wrong_target", "postassignment"))
def test_wrong_target_and_postassignment_cc(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    case = checkpoint_cases[0]
    root = tmp_path / "cc-evidence"
    checkpoint_id = create_checkpoint(case, root, case.units[:1])
    checkpoint_id = replace_evidence(
        root,
        checkpoint_id,
        cc_evidence(case, fault),
    )
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize("fault", ("partial", "partial_identity", "failed", "wrong_plan"))
def test_partial_failed_and_wrong_plan_cn(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    case = checkpoint_cases[1]
    root = tmp_path / "cn-evidence"
    checkpoint_id = create_checkpoint(case, root)
    if fault == "partial_identity":
        checkpoint_id = trim_cn_identity(root, checkpoint_id)
    else:
        checkpoint_id = replace_evidence(root, checkpoint_id, cn_evidence(case, fault))
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize(
    ("status", "reason"),
    (
        ("not_run", "not completed"),
        ("running", None),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
    ),
)
def test_noncompleted_reference_refused(tmp_path: Path, checkpoint_cases, status: str, reason: str | None) -> None:
    case = checkpoint_cases[0]
    root = tmp_path / "noncompleted-reference"
    checkpoint_id = create_checkpoint(case, root, case.units[:1])
    payload = checkpoint_manifest(root, checkpoint_id)
    target = payload["completed_units"][0]["identity"]["target_ids"][0]
    row = next(
        item for item in payload["ledger"]["records"]
        if item["target_id"] == target
    )
    band = next(item for item in row["bands"] if item["band"] == "CC")
    row["status"], row["reason"] = status, reason
    band["status"], band["reason"] = status, reason
    checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize(
    "fault",
    (
        "absolute", "drive", "unc", "backslash", "empty_component",
        "dot", "traversal", "colon", "nul", "duplicate", "case_alias",
    ),
)
def test_unsafe_duplicate_and_case_alias_inventory_paths(tmp_path: Path, checkpoint_cases, fault: str) -> None:
    root = tmp_path / "unsafe-inventory"
    checkpoint_id = create_checkpoint(checkpoint_cases[1], root)
    payload = checkpoint_manifest(root, checkpoint_id)
    assets = payload["assets"]
    unsafe = {
        "absolute": "/escape",
        "drive": "C:/escape",
        "unc": "//server/share",
        "backslash": "units\\escape",
        "empty_component": "units//evidence.json",
        "dot": "units/./evidence.json",
        "traversal": "units/../run.json",
        "colon": "units/bad:name",
        "nul": "units/bad\0name",
    }
    if fault in unsafe:
        assets[0]["path"] = unsafe[fault]
    elif fault == "duplicate":
        assets.append(dict(assets[0]))
    else:
        alias = dict(assets[0])
        alias["path"] = alias["path"].upper()
        assert alias["path"] != assets[0]["path"]
        assets.append(alias)
    checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_id)


@pytest.mark.parametrize(
    ("fault", "error"),
    (
        ("physical_missing", OSError),
        ("inventory_missing", ValueError),
        ("root_extra", ValueError),
        ("unit_extra", ValueError),
        ("size", ValueError),
        ("hash", ValueError),
    ),
)
def test_missing_extra_size_and_hash_mismatched_assets(tmp_path: Path, checkpoint_cases, fault: str, error) -> None:
    root = tmp_path / "asset-integrity"
    checkpoint_id = create_checkpoint(checkpoint_cases[1], root)
    payload = checkpoint_manifest(root, checkpoint_id)
    if fault == "physical_missing":
        (unit_directory(root, checkpoint_id) / "evidence.json").unlink()
    elif fault == "inventory_missing":
        payload["assets"].pop()
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    elif fault == "root_extra":
        (root / "unexpected.bin").write_bytes(b"unexpected")
    elif fault == "unit_extra":
        (unit_directory(root, checkpoint_id) / "unexpected.bin").write_bytes(
            b"unexpected",
        )
    elif fault == "size":
        payload["assets"][0]["byte_size"] += 1
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    else:
        payload["assets"][0]["sha256"] = "0" * 64
        checkpoint_id = reseal_manifest(root, checkpoint_id, payload)
    with pytest.raises(error):
        api().read_cpa_checkpoint(root, checkpoint_id)


def test_symlink_and_junction_escape(tmp_path: Path, checkpoint_cases) -> None:
    root = tmp_path / "linked-unit"
    checkpoint_id = create_checkpoint(checkpoint_cases[1], root)
    link = unit_directory(root, checkpoint_id)
    evidence = (link / "evidence.json").read_bytes()
    outside = tmp_path / "outside-unit"
    outside.mkdir()
    (outside / "evidence.json").write_bytes(evidence)
    shutil.rmtree(link)
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError):
            api().read_cpa_checkpoint(root, checkpoint_id)
    finally:
        if sys.platform == "win32":
            os.rmdir(link)
        else:
            link.unlink()


def test_selected_corruption_never_falls_back(tmp_path: Path, checkpoint_cases) -> None:
    case = checkpoint_cases[0]
    root = tmp_path / "selected-only"
    store = api().CPACheckpointStore.create(root, header_copy(case))
    ledger = completed_ledger(case.initial)
    checkpoint_ids = [
        store.commit_completed(unit, ledger)
        for unit in case.units
    ]
    manifest_path(root, checkpoint_ids[0]).write_bytes(b"{")
    orphan = root / "units" / ("f" * 64)
    orphan.mkdir()
    (orphan / "evidence.json").write_bytes(b"not-json")
    assert len(api().read_cpa_checkpoint(root, checkpoint_ids[1]).completed_units) == 2
    selected = manifest_path(root, checkpoint_ids[2])
    selected.write_bytes(selected.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, checkpoint_ids[2])


def test_p0_unsupported(tmp_path: Path) -> None:
    root = tmp_path / "p0-checkpoint"
    root.mkdir()
    (root / ".sers_run_output").write_bytes(b"1" * 64 + b"\n")
    (root / "manifest.json").write_bytes(canonical_json_bytes({"schema_version": "sers-p0-frozen-export/v1"}))
    with pytest.raises(ValueError):
        api().read_cpa_checkpoint(root, "000001-" + "0" * 64)


@pytest.mark.parametrize("case_index", (0, 1))
def test_reader_never_opens_sources_or_refits(tmp_path: Path, checkpoint_cases, monkeypatch: pytest.MonkeyPatch, case_index: int) -> None:
    case = checkpoint_cases[case_index]
    root = tmp_path / f"source-free-{case.band.lower()}"
    checkpoint_id = create_checkpoint(case, root)
    block_source_reads(monkeypatch, case.source_root)

    def forbidden_refit(*args, **kwargs):
        raise AssertionError("checkpoint reader invoked a numerical engine")

    monkeypatch.setattr(cpa_band_module, "compare_cpa_band", forbidden_refit)
    monkeypatch.setattr(pipeline_module, "run_analysis_on_records", forbidden_refit)
    monkeypatch.setattr(workflow_module, "run_analysis_on_records", forbidden_refit)
    candidate = api().read_cpa_checkpoint(root, checkpoint_id)
    assert {unit.identity.key: unit.evidence_json for unit in candidate.completed_units} == {
        unit.identity.key: unit.evidence_json for unit in case.units
    }
