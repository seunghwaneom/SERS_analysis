from __future__ import annotations

from dataclasses import replace

from sers_core import pipeline
from nir_publication_fitting_fixture import build_fitting_request


def test_baseline_trials_preserve_frozen_discovery_and_region_support() -> None:
    # Given: frozen arPLS candidate evidence and separate fitting baselines.
    original = build_fitting_request()
    original_baseline = original.config.acquisition_profile.discovery.baseline
    trial_baseline = replace(original_baseline, method="iarpls")
    request = replace(original, baseline_specs=(trial_baseline, original_baseline))

    # When: numerical baseline alternatives are fitted without re-discovery.
    result = pipeline.fit_publication_region(request)[0]

    # Then: the trial ordering changes, but frozen discovery and support do not.
    assert result.candidates is original.candidates
    assert result.candidates.config.baseline.method == "arpls"
    assert result.region is original.region
    assert len(result.variants) == 8
    assert [variant.baseline_method for variant in result.variants] == ["iarpls"] * 4 + ["arpls"] * 4
    assert all(variant.fit is not None for variant in result.variants)
    assert all(variant.fit.region_bounds_cm1 == original.region.bounds_cm1 for variant in result.variants)
    assert len({variant.configuration_sha256 for variant in result.variants}) == 2
