from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from queue import Queue
import re
from threading import Barrier, Event, Thread

import pytest

from tests.p1_checkpoint_support import CheckpointCase, api, checkpoint_cases, header_copy
from tests.p1_checkpoint_writer_cases import test_changed_run_refuses_write, test_junction_has_no_side_effect, test_validation_failure_leaves_writer_usable


_CHECKPOINT_ID = re.compile(r"[0-9]{6}-[0-9a-f]{64}\Z")
_Cases = tuple[CheckpointCase, CheckpointCase]


def _race(*actions):
    barrier = Barrier(len(actions))
    outcomes = Queue()

    def worker(action) -> None:
        try:
            barrier.wait(timeout=30.0)
            outcomes.put((True, action()))
        except (OSError, ValueError, RuntimeError, AssertionError) as error:
            outcomes.put((False, error))

    threads = tuple(Thread(target=worker, args=(action,), daemon=True) for action in actions)
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert all(not thread.is_alive() for thread in threads)
    return [outcomes.get_nowait() for _ in actions]


def _sequence(checkpoint_id: str) -> int:
    assert _CHECKPOINT_ID.fullmatch(checkpoint_id) is not None
    return int(checkpoint_id[:6])


def _ids(root: Path) -> tuple[str, ...]:
    return tuple(path.stem for path in sorted((root / "checkpoints").glob("[0-9]*.json")))


def _manifest(root: Path, checkpoint_id: str):
    return json.loads((root / "checkpoints" / f"{checkpoint_id}.json").read_bytes())


def _is_manifest(root: Path, target: str | os.PathLike[str]) -> bool:
    path = Path(target)
    return path.parent == root / "checkpoints" and path.suffix == ".json" and _CHECKPOINT_ID.fullmatch(path.stem) is not None


def test_concurrent_create_one_winner(tmp_path: Path, checkpoint_cases: _Cases) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "create-race"
    results = _race(
        lambda: module.CPACheckpointStore.create(root, header_copy(case)),
        lambda: module.CPACheckpointStore.create(root, header_copy(case)),
    )
    stores = [value for ok, value in results if ok]
    failures = [value for ok, value in results if not ok]
    assert len(stores) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], OSError)
    checkpoint_id = stores[0].commit_ledger(case.initial, reason="create_winner")
    module.read_cpa_checkpoint(root, checkpoint_id)


def test_single_store_concurrent_sequences(tmp_path: Path, checkpoint_cases: _Cases) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "sequence-race"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    results = _race(
        lambda: store.commit_ledger(case.complete, reason="concurrent"),
        lambda: store.commit_ledger(case.complete, reason="concurrent"),
    )
    assert all(ok for ok, _ in results)
    checkpoint_ids = sorted(value for ok, value in results if ok)
    assert [_sequence(value) for value in checkpoint_ids] == [1, 2]
    assert _ids(root) == tuple(checkpoint_ids)
    for checkpoint_id in checkpoint_ids:
        assert _manifest(root, checkpoint_id)["completed_units"] == []
        module.read_cpa_checkpoint(root, checkpoint_id)


def test_link_collision_preserves_existing_bytes(
    tmp_path: Path, checkpoint_cases: _Cases, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "link-collision"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    first_id = store.commit_ledger(case.initial, reason="initial")
    first_path = root / "checkpoints" / f"{first_id}.json"
    first_bytes = first_path.read_bytes()
    foreign = b"concurrent checkpoint collision\x00\xff"
    collisions: list[Path] = []
    real_link = os.link

    def collide(source, target, *args, **kwargs):
        target_path = Path(target)
        if _is_manifest(root, target_path):
            assert Path(source).name.startswith(".staging-")
            target_path.write_bytes(foreign)
            collisions.append(target_path)
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", collide)
    with pytest.raises(OSError):
        store.commit_ledger(case.complete, reason="colliding")
    assert len(collisions) == 1
    collision = collisions[0]
    assert [_sequence(first_id), _sequence(collision.stem)] == [1, 2]
    assert _ids(root) == (first_id, collision.stem)
    assert first_path.read_bytes() == first_bytes
    assert collision.read_bytes() == foreign
    module.read_cpa_checkpoint(root, first_id)


def test_interruption_before_manifest_leaves_ineligible_orphan(
    tmp_path: Path, checkpoint_cases: _Cases, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "pre-manifest-interruption"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    prior_id = store.commit_ledger(case.initial, reason="initial")
    unit = case.units[0]
    orphan = root / "units" / unit.identity.key / "evidence.json"
    unit_published = Event()
    real_link = os.link

    def interrupt(source, target, *args, **kwargs):
        target_path = Path(target)
        if target_path == orphan:
            assert Path(source).name.startswith(".staging-")
            result = real_link(source, target, *args, **kwargs)
            unit_published.set()
            return result
        if _is_manifest(root, target_path):
            assert Path(source).name.startswith(".staging-")
            assert unit_published.is_set()
            assert orphan.read_bytes() == unit.evidence_json
            raise OSError(errno.EIO, "injected interruption", str(target_path))
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", interrupt)
    with pytest.raises(OSError):
        store.commit_completed(unit, case.complete)
    assert unit_published.is_set()
    assert orphan.read_bytes() == unit.evidence_json
    assert _ids(root) == (prior_id,)
    module.read_cpa_checkpoint(root, prior_id)
    assert _manifest(root, prior_id)["completed_units"] == []


def test_published_manifest_survives_cleanup_failure(
    tmp_path: Path, checkpoint_cases: _Cases, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "cleanup-after-publication"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    manifest_stages: list[Path] = []
    manifest_targets: list[Path] = []
    published = Event()
    real_link = os.link
    real_unlink = os.unlink

    def observe_link(source, target, *args, **kwargs):
        result = real_link(source, target, *args, **kwargs)
        if _is_manifest(root, target):
            stage = Path(source)
            assert stage.name.startswith(".staging-")
            manifest_stages.append(stage)
            manifest_targets.append(Path(target))
            published.set()
        return result

    def fail_cleanup(path, *args, **kwargs):
        candidate = Path(path)
        if manifest_stages and candidate == manifest_stages[0]:
            assert published.is_set()
            assert manifest_targets[0].is_file()
            raise OSError(errno.EIO, "injected cleanup failure", str(candidate))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "link", observe_link)
    monkeypatch.setattr(os, "unlink", fail_cleanup)
    with pytest.raises(OSError):
        store.commit_completed(case.units[0], case.complete)
    assert published.is_set()
    checkpoint_id = manifest_targets[0].stem
    assert _sequence(checkpoint_id) == 1
    assert _ids(root) == (checkpoint_id,)
    assert manifest_stages[0].is_file()
    assert len(_manifest(root, checkpoint_id)["completed_units"]) == 1
    module.read_cpa_checkpoint(root, checkpoint_id)
    with pytest.raises(RuntimeError):
        store.commit_ledger(case.complete, reason="poisoned")


def test_storage_failure_poisoning_preserves_history(
    tmp_path: Path, checkpoint_cases: _Cases, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "poison-history"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    first_id = store.commit_completed(case.units[0], case.complete)
    manifest_path = root / "checkpoints" / f"{first_id}.json"
    evidence_path = root / "units" / case.units[0].identity.key / "evidence.json"
    manifest_bytes = manifest_path.read_bytes()
    evidence_bytes = evidence_path.read_bytes()
    failed_target = root / "units" / case.units[1].identity.key / "evidence.json"
    failed = Event()
    real_link = os.link

    def fail_unit(source, target, *args, **kwargs):
        if Path(target) == failed_target:
            assert Path(source).name.startswith(".staging-")
            failed.set()
            raise OSError(errno.EIO, "injected unit storage failure", str(target))
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", fail_unit)
    with pytest.raises(OSError):
        store.commit_completed(case.units[1], case.complete)
    assert failed.is_set()
    assert _ids(root) == (first_id,)
    assert manifest_path.read_bytes() == manifest_bytes
    assert evidence_path.read_bytes() == evidence_bytes
    module.read_cpa_checkpoint(root, first_id)
    with pytest.raises(RuntimeError):
        store.commit_ledger(case.complete, reason="poisoned")


def test_unknown_unit_is_not_adopted(tmp_path: Path, checkpoint_cases: _Cases) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "unknown-unit"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    unit = case.units[2]
    orphan = root / "units" / unit.identity.key / "evidence.json"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(unit.evidence_json)
    with pytest.raises(OSError):
        store.commit_completed(unit, case.complete)
    assert orphan.read_bytes() == unit.evidence_json
    assert _ids(root) == ()


def test_unsupported_link_and_sequence_exhaustion(
    tmp_path: Path, checkpoint_cases: _Cases, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = checkpoint_cases[0]
    module = api()
    root = tmp_path / "unsupported-link"
    store = module.CPACheckpointStore.create(root, header_copy(case))
    attempted = Event()
    real_link = os.link

    def unsupported(source, target, *args, **kwargs):
        if _is_manifest(root, target):
            assert Path(source).name.startswith(".staging-")
            attempted.set()
            raise OSError(errno.ENOSYS, "hard links unavailable", str(target))
        return real_link(source, target, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(os, "link", unsupported)
        with pytest.raises(OSError):
            store.commit_ledger(case.initial, reason="unsupported_link")
    assert attempted.is_set()
    assert _ids(root) == ()
    with pytest.raises(RuntimeError):
        store.commit_ledger(case.initial, reason="poisoned")
    exhausted_root = tmp_path / "sequence-exhaustion"
    exhausted = module.CPACheckpointStore.create(exhausted_root, header_copy(case))
    before = tuple(sorted(exhausted_root.rglob("*")))
    exhausted._sequence = 999999
    with pytest.raises(ValueError):
        exhausted.commit_ledger(case.initial, reason="exhausted")
    assert tuple(sorted(exhausted_root.rglob("*"))) == before
    assert _ids(exhausted_root) == ()
