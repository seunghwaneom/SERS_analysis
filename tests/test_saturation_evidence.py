from dataclasses import replace

import numpy as np
import pytest

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import built_in_acquisition_profile
from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping


@pytest.mark.parametrize(
    ("kind", "expected_saturation"),
    [
        ("smooth", False),
        ("clipped", True),
        ("known_ceiling", True),
        ("separated_maxima", False),
    ],
)
def test_plateau_requires_clipping_evidence(kind: str, expected_saturation: bool) -> None:
    # Given a densely sampled peak with a visibly near-flat top.
    x = np.linspace(2100.0, 2300.0, 2001)
    y = 10.0 + 100.0 * np.exp(-0.5 * ((x - 2200.0) / 5.0) ** 2)
    metadata = {}
    if kind == "clipped":
        y = np.minimum(y, 109.0)
    elif kind == "known_ceiling":
        metadata["instrument_ceiling"] = 110.0
    elif kind == "separated_maxima":
        y[998:1003] = [110.0, 109.99, 110.0, 109.99, 110.0]
    original = y.copy()
    records = [
        SpectralRecord(
            filepath=f"/synthetic/clipping-{index}.asc",
            datetime=None, voltage=float(index), suffix=0,
            spot_folder="synthetic", spot_letter="A",
            wavenumbers=x.copy(), intensities=y.copy(), metadata=metadata.copy(),
        )
        for index in range(2)
    ]
    base = built_in_acquisition_profile()
    profile = replace(
        base,
        discovery=replace(
            base.discovery,
            baseline=BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}),
                context_pad_cm1=0.0, provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
        ),
    )

    # When the public discovery surface classifies the peak.
    result = discover_peak_candidates(records, profile)

    # Then plateau evidence remains, but only clipping evidence excludes it.
    assert result.candidates
    peak = min(result.candidates, key=lambda item: abs(item.center_cm1 - 2200.0))
    assert "plateau" in peak.flags
    assert ("possible_saturation" in peak.flags) is expected_saturation
    for record in records:
        np.testing.assert_array_equal(record.intensities, original)
