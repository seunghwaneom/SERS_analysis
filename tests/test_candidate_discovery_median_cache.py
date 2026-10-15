from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from sers_core.candidate_discovery import _ObservationCluster, _aggregate_candidates
from sers_core.config import built_in_acquisition_profile
from sers_core.types import PeakObservation


def _observation(record: str, center: float, *, index: int = 0) -> PeakObservation:
    return PeakObservation(
        record_id=record,
        sample_index=index,
        center_cm1=center,
        prominence=5.0,
        width_cm1=12.0,
        left_base_cm1=center - 6.0,
        right_base_cm1=center + 6.0,
        plateau_width_cm1=None,
    )


def _uncached(cluster: _ObservationCluster) -> float:
    return float(np.median([item.center_cm1 for item in cluster.by_record.values()]))


def test_median_computed_once_until_insert_replace_merge_or_clear() -> None:
    cluster = _ObservationCluster({"a": _observation("a", 2220.0)})
    with patch("sers_core.candidate_discovery.np.median", wraps=np.median) as median:
        assert cluster.median_center == cluster.median_center == 2220.0
        assert median.call_count == 1
        cluster.select(_observation("b", 2224.0))
        assert cluster.median_center == cluster.median_center == 2222.0
        assert median.call_count == 2
        cluster.select(_observation("a", 2222.0))
        assert cluster.median_center == cluster.median_center == 2223.0
        assert median.call_count == 3
        other = _ObservationCluster({"c": _observation("c", 2228.0)})
        assert other.median_center == 2228.0
        cluster.merge(other)
        assert cluster.median_center == cluster.median_center == 2224.0
        assert median.call_count == 5
        assert not other.by_record
        assert other._median_center is None
        other.select(_observation("d", 2230.0))
        assert other.median_center == 2230.0
        cluster.clear()
        assert cluster._median_center is None
        cluster.select(_observation("e", 2240.0))
        assert cluster.median_center == cluster.median_center == 2240.0
        assert median.call_count == 7


@pytest.mark.parametrize("merge", [False, True])
def test_equal_prominence_and_merges_match_uncached_median(monkeypatch, merge) -> None:
    profile = built_in_acquisition_profile()
    profile = replace(
        profile,
        discovery=replace(
            profile.discovery,
            aggregation_tolerance_cm1=1.0,
            minimum_separation_cm1=6.0,
            minimum_support_records=1,
            minimum_support_fraction=0.0,
            minimum_relative_prominence=0.0,
        ),
    )
    observations = [
        _observation("a", 2220.0, index=2),
        _observation("a", 2220.0, index=1),
        _observation("a", 2220.5, index=3),
        _observation("b", 2221.0),
        _observation("c", 2224.0 if merge else 2240.0),
        _observation("d", 2225.0 if merge else 2241.0),
    ]
    actual_warnings: list[str] = []
    actual = _aggregate_candidates(observations, profile, 4, actual_warnings, None)
    monkeypatch.setattr(_ObservationCluster, "median_center", property(_uncached))
    expected_warnings: list[str] = []
    expected = _aggregate_candidates(observations, profile, 4, expected_warnings, None)
    assert actual == expected
    assert actual_warnings == expected_warnings
    assert len(actual) == (1 if merge else 2)
    retained = [item for candidate in actual for item in candidate.observations]
    assert next(item for item in retained if item.record_id == "a").sample_index == 1
