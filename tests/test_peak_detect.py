from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import built_in_acquisition_profile, validate_acquisition_profile
from sers_core.types import BaselineChallengeSpec, BaselineSpec, SpectralRecord, freeze_json_mapping


def _profile():
    base = built_in_acquisition_profile()
    endpoint = BaselineSpec(
        "endpoint", freeze_json_mapping({}), 0.0,
        "project_endpoint", "project-endpoint/v1", "uniform_baseline_interpolation",
    )
    return validate_acquisition_profile(
        replace(
            base,
            discovery=replace(
                base.discovery,
                baseline=endpoint,
                challengers=BaselineChallengeSpec(False, (), 1.0, 0.25, True),
                smoothing_window_cm1=None,
            ),
        )
    )


def _record(name: str, x: np.ndarray, y: np.ndarray) -> SpectralRecord:
    return SpectralRecord(name, datetime(2026, 1, 1), 0.0, 0, "SPOT A1", "A", x, y)


def test_candidate_center_uses_cross_record_median() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    records = [
        _record(f"{center}.asc", x, 10.0 * np.exp(-0.5 * ((x - center) / 1.5) ** 2))
        for center in (2229.0, 2230.0, 2231.0)
    ]
    result = discover_peak_candidates(records, _profile())
    assert len(result.candidates) == 1
    assert result.candidates[0].center_cm1 == 2230.0


def test_empty_evidence_is_a_valid_candidate_set() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    result = discover_peak_candidates([_record("flat.asc", x, np.zeros_like(x))], _profile())
    assert result.candidates == ()
    assert result.record_ids == ("flat.asc",)
