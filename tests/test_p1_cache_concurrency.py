from __future__ import annotations

from importlib import import_module
from threading import Event, Thread

import pytest

from tests.p1_cache_support import build_cc_evidence, completed_unit, unit_identity


def _cache_type() -> type:
    try:
        module = import_module("sers_core.cpa_batch_cache")
    except ModuleNotFoundError:
        pytest.fail(
            "sers_core.cpa_batch_cache.CPANumericalCache public callable is absent",
            pytrace=False,
        )
    cache_type = getattr(module, "CPANumericalCache", None)
    assert callable(cache_type), "CPANumericalCache must be a public callable"
    return cache_type


@pytest.fixture(scope="module")
def cc_evidence(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    return build_cc_evidence(tmp_path_factory.mktemp("p1-cache-concurrency"))


def test_stale_worker_cannot_repopulate_after_clear(cc_evidence: bytes) -> None:
    # Given: a worker captures the current epoch before reset and blocks on a pre-trigger event.
    cache = _cache_type()(("target-a",))
    identity = unit_identity("cc_record", ("target-a",), "clear-race")
    unit = completed_unit(cc_evidence, identity)
    entered = Event()
    release = Event()
    completed = Event()
    accepted: list[bool] = []

    def worker() -> None:
        token = cache.epoch
        entered.set()
        if not release.wait(timeout=30.0):
            completed.set()
            return
        accepted.append(cache.remember(unit, epoch=token))
        completed.set()

    thread = Thread(target=worker, name="p1-cache-clear-race", daemon=False)
    thread.start()
    try:
        assert entered.wait(timeout=5.0)

        # When: clear retires the captured generation before the worker commits.
        cache.clear()
        current_epoch = cache.epoch
        release.set()
        assert completed.wait(timeout=30.0)
    finally:
        release.set()
        thread.join(timeout=5.0)

    # Then: stale insertion refuses, while a current token can add the valid unit.
    assert not thread.is_alive()
    assert accepted == [False]
    assert cache.lookup(identity) is None
    assert cache.remember(unit, epoch=current_epoch)
    assert cache.lookup(identity) == unit


def test_stale_worker_cannot_repopulate_after_cohort_prune(cc_evidence: bytes) -> None:
    # Given: a worker for a target retained by the next cohort captures the old epoch.
    cache = _cache_type()(("target-a", "target-b"))
    identity = unit_identity("cc_record", ("target-a",), "prune-race")
    unit = completed_unit(cc_evidence, identity)
    entered = Event()
    release = Event()
    completed = Event()
    accepted: list[bool] = []

    def worker() -> None:
        token = cache.epoch
        entered.set()
        if not release.wait(timeout=30.0):
            completed.set()
            return
        accepted.append(cache.remember(unit, epoch=token))
        completed.set()

    thread = Thread(target=worker, name="p1-cache-prune-race", daemon=False)
    thread.start()
    try:
        assert entered.wait(timeout=5.0)

        # When: prune retires the old cohort but keeps the worker's target selected.
        cache.prune(("target-a",))
        current_epoch = cache.epoch
        release.set()
        assert completed.wait(timeout=30.0)
    finally:
        release.set()
        thread.join(timeout=5.0)

    # Then: epoch retirement, not target removal, blocks stale insertion.
    assert not thread.is_alive()
    assert accepted == [False]
    assert cache.lookup(identity) is None
    assert cache.remember(unit, epoch=current_epoch)
    assert cache.lookup(identity) == unit
