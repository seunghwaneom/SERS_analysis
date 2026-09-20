"""Writer trust-boundary scenarios collected by the atomic contract module."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from tests.p1_checkpoint_support import CheckpointCase, api, header_copy

type Cases = tuple[CheckpointCase, CheckpointCase]


def test_changed_run_refuses_write(tmp_path: Path, checkpoint_cases: Cases) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "changed-header"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    original = (root / "run.json").read_bytes()
    (root / "run.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        store.commit_completed(case.units[0], case.complete)
    assert not tuple((root / "units").iterdir())
    assert not tuple((root / "checkpoints").iterdir())
    (root / "run.json").write_bytes(original)
    with pytest.raises(RuntimeError):
        store.commit_ledger(case.initial, "poisoned")


def test_junction_has_no_side_effect(tmp_path: Path, checkpoint_cases: Cases) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "changed-units"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    units = root / "units"
    units.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(units), str(outside)],
            check=True, capture_output=True, timeout=10.0,
        )
    else:
        units.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises((OSError, ValueError)):
            store.commit_completed(case.units[0], case.complete)
        assert not tuple(outside.iterdir())
        assert not tuple((root / "checkpoints").iterdir())
    finally:
        if os.name == "nt":
            units.rmdir()
        else:
            units.unlink()


def test_validation_failure_leaves_writer_usable(tmp_path: Path, checkpoint_cases: Cases) -> None:
    cc, cn = checkpoint_cases
    module = api()
    root = tmp_path / "validation-only"
    store = module.CPACheckpointStore.create(root, header_copy(cc))
    with pytest.raises(ValueError):
        store.commit_completed(cn.units[0], cc.complete)
    identifier = store.commit_completed(cc.units[0], cc.complete)
    assert identifier.startswith("000001-")
    assert module.read_cpa_checkpoint(root, identifier).completed_units == cc.units[:1]
