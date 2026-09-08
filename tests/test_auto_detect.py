from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import built_in_acquisition_profile, validate_acquisition_profile
from sers_core.types import BaselineChallengeSpec, BaselineSpec, SpectralRecord, freeze_json_mapping


def _profile():
    base = built_in_acquisition_profile()
    baseline = BaselineSpec(
        method="endpoint",
        parameters=freeze_json_mapping({}),
        context_pad_cm1=0.0,
        provider="project_endpoint",
        provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    discovery = replace(
        base.discovery,
        baseline=baseline,
        challengers=BaselineChallengeSpec(False, (), 1.0, 0.25, True),
        smoothing_window_cm1=None,
    )
    return validate_acquisition_profile(replace(base, discovery=discovery))


def _record(name: str, x: np.ndarray, y: np.ndarray) -> SpectralRecord:
    return SpectralRecord(name, datetime(2026, 1, 1), 0.0, 0, "SPOT A1", "A", x, y)


def test_discovery_does_not_preselect_a_component_count() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    y = sum(
        height * np.exp(-0.5 * ((x - center) / 1.2) ** 2)
        for center, height in ((2220.0, 12.0), (2240.0, 10.0), (2260.0, 9.0))
    )
    candidates = discover_peak_candidates([_record("three.asc", x, y)], _profile())
    assert len(candidates.candidates) == 3
    assert [round(item.center_cm1) for item in candidates.candidates] == [2220, 2240, 2260]


def test_discovery_hash_and_order_are_record_order_independent() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    y = 12.0 * np.exp(-0.5 * ((x - 2230.0) / 1.5) ** 2)
    records = [_record("a.asc", x, y), _record("b.asc", x, y)]
    left = discover_peak_candidates(records, _profile())
    right = discover_peak_candidates(list(reversed(records)), _profile())
    assert left.record_ids == right.record_ids
    assert left.candidates == right.candidates
