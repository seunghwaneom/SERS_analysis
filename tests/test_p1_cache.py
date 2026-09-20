from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from importlib import import_module

import pytest

from sers_core.cpa_batch_evidence import CompletedCPAUnit, decode_cc_result
from tests.p1_cache_support import (
    CacheEvidence,
    build_cache_evidence,
    completed_unit,
    unit_identity,
)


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
def cache_evidence(tmp_path_factory: pytest.TempPathFactory) -> CacheEvidence:
    return build_cache_evidence(tmp_path_factory.mktemp("p1-cache-evidence"))


@pytest.mark.parametrize("selection", (("target-a", "target-a"), ("",), ("  ",)))
def test_empty_cache_and_invalid_target_selections(selection: tuple[str, ...]) -> None:
    # Given: an explicit empty cohort and an identity outside it.
    cache_type = _cache_type()
    cache = cache_type(())
    identity = unit_identity("cc_record", ("target-a",), "empty-miss")

    # When / Then: empty is valid and invalid or duplicate cohorts refuse.
    assert cache.lookup(identity) is None
    assert cache.count == 0
    assert len(cache) == 0
    with pytest.raises(ValueError, match="target selection"):
        cache_type(selection)


def test_genuine_cc_and_cn_hits_preserve_immutable_evidence(cache_evidence: CacheEvidence) -> None:
    # Given: completed real CC and coupled CN N0 evidence for the selected cohort.
    cache_type = _cache_type()
    cache = cache_type(cache_evidence.cn_target_ids)
    cc_identity = unit_identity("cc_record", (cache_evidence.cn_target_ids[0],), "cc-hit")
    cn_identity = unit_identity("cn_resolved_group", cache_evidence.cn_target_ids, "cn-hit")
    cc_unit = completed_unit(
        cache_evidence.cc,
        cc_identity,
        outcome="completed_review_required",
    )
    cn_unit = completed_unit(cache_evidence.cn, cn_identity)

    # When: both units are remembered and a decoded mutable CC object is changed.
    assert cache.remember(cc_unit)
    assert cache.remember(cn_unit)
    hit = cache.lookup(cc_identity)
    assert hit is not None
    decoded = decode_cc_result(hit.evidence_json)
    original_value = decoded.fits[0].raw_y[0]
    decoded.fits[0].raw_y[0] += 10_000.0

    # Then: exact bytes, digest, origin, and both genuine hits remain unchanged.
    second_hit = cache.lookup(cc_identity)
    assert second_hit is not None
    assert second_hit.evidence_json == cache_evidence.cc
    assert second_hit.evidence_sha256 == sha256(cache_evidence.cc).hexdigest()
    assert second_hit.origin == cc_unit.origin
    assert decode_cc_result(second_hit.evidence_json).fits[0].raw_y[0] == original_value
    assert cache.lookup(cn_identity) == cn_unit
    assert cache.count == 2
    assert cache.count <= len(cache_evidence.cn_target_ids) + 1


def test_changed_identity_misses_and_latest_cc_slot_replaces(cache_evidence: CacheEvidence) -> None:
    # Given: one selected logical CC target with completed evidence.
    cache_type = _cache_type()
    cache = cache_type(("target-a",))
    first_identity = unit_identity("cc_record", ("target-a",), "cc-v1")
    changed_identity = unit_identity("cc_record", ("target-a",), "cc-v2")
    first = completed_unit(cache_evidence.cc, first_identity)
    changed = completed_unit(cache_evidence.cc, changed_identity)
    assert cache.remember(first)

    # When: exact changed identity is queried and then remembered.
    miss = cache.lookup(changed_identity)
    assert cache.remember(changed)

    # Then: lookup never aliases by target and only the latest logical slot remains.
    assert miss is None
    assert cache.lookup(first_identity) is None
    assert cache.lookup(changed_identity) == changed
    assert cache.count == len(cache) == 1


def test_cn_has_one_exact_ordered_group_slot(cache_evidence: CacheEvidence) -> None:
    # Given: a selected ordered cohort, its CC slots, and two CN identities.
    cache_type = _cache_type()
    targets = cache_evidence.cn_target_ids
    reversed_targets = tuple(reversed(targets))
    cache = cache_type(targets)
    cc_units = tuple(
        completed_unit(
            cache_evidence.cc,
            unit_identity("cc_record", (target,), f"ordered-cc-{index}"),
        )
        for index, target in enumerate(targets)
    )
    for unit in cc_units:
        assert cache.remember(unit)
    first_identity = unit_identity("cn_resolved_group", targets, "cn-v1")
    second_identity = unit_identity("cn_resolved_group", targets, "cn-v2")
    reversed_identity = unit_identity("cn_resolved_group", reversed_targets, "cn-v3")
    assert cache.remember(completed_unit(cache_evidence.cn, first_identity))

    # When: latest evidence replaces the slot, then prune reverses the ordered cohort.
    assert cache.remember(completed_unit(cache_evidence.cn, second_identity))
    assert not cache.remember(completed_unit(cache_evidence.cn, reversed_identity))
    cache.prune(reversed_targets)

    # Then: old CN evidence retires, CC remains, and the new exact order can fill one slot.
    assert cache.lookup(first_identity) is None
    assert cache.lookup(second_identity) is None
    assert all(cache.lookup(unit.identity) == unit for unit in cc_units)
    assert cache.count == len(targets)
    assert cache.remember(completed_unit(cache_evidence.cn, reversed_identity))
    assert cache.lookup(reversed_identity) is not None
    assert cache.count == len(targets) + 1


def test_only_complete_reusable_units_are_accepted(cache_evidence: CacheEvidence) -> None:
    # Given: eligible/review CC units, a valid CN unit, and failed/incomplete CN evidence.
    cache_type = _cache_type()
    targets = cache_evidence.cn_target_ids
    cache = cache_type(targets)
    cc_identity = unit_identity("cc_record", (targets[0],), "outcome-cc")
    cn_identity = unit_identity("cn_resolved_group", targets, "outcome-cn")
    failed_cn_identity = unit_identity("cn_resolved_group", targets, "failed-cn")
    incomplete_targets = (*targets, "missing-member")
    incomplete_identity = unit_identity(
        "cn_resolved_group", incomplete_targets, "incomplete-cn",
    )
    incomplete_cache = cache_type(incomplete_targets)
    retained_cc_identity = unit_identity(
        "cc_record", (targets[0],), "incomplete-retained-cc",
    )
    retained_cc = completed_unit(cache_evidence.cc, retained_cc_identity)
    assert incomplete_cache.remember(retained_cc)

    # When: each supported and unsupported completion shape crosses the boundary.
    eligible = cache.remember(completed_unit(cache_evidence.cc, cc_identity))
    review = cache.remember(completed_unit(
        cache_evidence.cc,
        unit_identity("cc_record", (targets[1],), "review-cc"),
        outcome="completed_review_required",
    ))
    complete_cn = cache.remember(completed_unit(cache_evidence.cn, cn_identity))
    failed_cn = cache.remember(completed_unit(cache_evidence.failed_cn, failed_cn_identity))
    incomplete_cn = incomplete_cache.remember(
        completed_unit(cache_evidence.cn, incomplete_identity),
    )

    # Then: exact-cohort member mismatch refuses without replacing retained evidence.
    assert eligible and review and complete_cn
    assert not failed_cn
    assert not incomplete_cn
    assert incomplete_cache.lookup(incomplete_identity) is None
    assert incomplete_cache.lookup(retained_cc_identity) == retained_cc
    assert incomplete_cache.count == 1
    assert not cache.remember(None)
    valid = completed_unit(cache_evidence.cc, cc_identity)
    for outcome in ("failed", "cancelled", "running"):
        with pytest.raises(ValueError, match="reusable completed outcome"):
            replace(valid, outcome=outcome)
    with pytest.raises(ValueError, match="canonical"):
        CompletedCPAUnit(
            identity=cc_identity,
            outcome="completed_eligible",
            evidence_json=cache_evidence.cc + b"\n",
            evidence_sha256=sha256(cache_evidence.cc + b"\n").hexdigest(),
            origin=valid.origin,
        )


def test_prune_retains_subset_cc_and_retires_mismatched_cn(cache_evidence: CacheEvidence) -> None:
    # Given: one CC slot per selected target plus the selected CN group.
    cache_type = _cache_type()
    targets = cache_evidence.cn_target_ids
    cache = cache_type(targets)
    cc_units = tuple(
        completed_unit(
            cache_evidence.cc,
            unit_identity("cc_record", (target,), f"prune-{index}"),
        )
        for index, target in enumerate(targets)
    )
    for unit in cc_units:
        assert cache.remember(unit)
    cn_identity = unit_identity("cn_resolved_group", targets, "prune-cn")
    assert cache.remember(completed_unit(cache_evidence.cn, cn_identity))
    initial_epoch = cache.epoch

    # When: the cohort becomes an ordered subset, then empty.
    subset = targets[1:]
    cache.prune(subset)

    # Then: unaffected CC remains, outside CC and mismatched CN retire, and empty is valid.
    assert cache.epoch == initial_epoch + 1
    assert cache.lookup(cc_units[0].identity) is None
    assert all(cache.lookup(unit.identity) == unit for unit in cc_units[1:])
    assert cache.lookup(cn_identity) is None
    assert cache.count == len(subset)
    assert cache.count <= len(subset) + 1
    cache.prune(())
    assert cache.count == 0
    assert not cache.remember(cc_units[-1])


def test_cache_instances_do_not_share_entries(cache_evidence: CacheEvidence) -> None:
    # Given: two caches with the same explicit selection.
    cache_type = _cache_type()
    first = cache_type(("target-a",))
    second = cache_type(("target-a",))
    identity = unit_identity("cc_record", ("target-a",), "instance")
    unit = completed_unit(cache_evidence.cc, identity)

    # When: one instance remembers the unit.
    assert first.remember(unit)

    # Then: the other instance remains empty.
    assert first.lookup(identity) == unit
    assert second.lookup(identity) is None
    assert second.count == 0
