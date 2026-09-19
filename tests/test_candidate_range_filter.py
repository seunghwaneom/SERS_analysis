from dataclasses import replace
import json

import numpy as np
import pytest

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import (
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    validate_acquisition_profile,
)
from sers_core.pipeline import _suggest_staged_regions
from sers_core.scenarios import analysis_plan_to_dict, load_analysis_plan
from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping


@pytest.fixture
def discovery_case():
    x = np.linspace(2200.0, 2280.0, 801)
    y = sum(np.exp(-0.5 * ((x - center) / 0.8) ** 2) for center in (2212, 2240, 2268))
    records = [
        SpectralRecord(
            filepath=f"/synthetic/filter-{index}.asc",
            datetime=None, voltage=float(index), suffix=0,
            spot_folder="synthetic", spot_letter="A",
            wavenumbers=x.copy(), intensities=y.copy(),
        )
        for index in range(2)
    ]
    base = built_in_acquisition_profile()
    profile = replace(
        base, discovery=replace(
            base.discovery, baseline=BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}),
                context_pad_cm1=0.0, provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
        ),
    )
    return records, profile


def test_filter_keeps_closed_interval_candidates_and_full_domain_evidence(discovery_case):
    records, profile = discovery_case
    full = discover_peak_candidates(records, profile)
    filtered_profile = replace(
        profile, region_search=replace(
            profile.region_search, candidate_filter_cm1=(2212.0, 2240.0),
        ),
    )

    filtered = discover_peak_candidates(records, filtered_profile)

    assert len(full.candidates) == 3
    assert filtered.candidates == tuple(
        item for item in full.candidates if 2212.0 <= item.center_cm1 <= 2240.0
    )
    assert len(filtered.candidates) == 2
    assert filtered.search_range_cm1 == full.search_range_cm1 == (2200.0, 2280.0)
    assert filtered.record_digests == full.record_digests
    assert filtered.record_ids == full.record_ids


def test_empty_filter_does_not_suggest_an_unrelated_fallback(discovery_case):
    records, profile = discovery_case
    filtered_profile = replace(
        profile, region_search=replace(
            profile.region_search, candidate_filter_cm1=(2220.0, 2225.0),
        ),
    )

    filtered = discover_peak_candidates(records, filtered_profile)

    assert filtered.candidates == ()
    assert _suggest_staged_regions(filtered_profile, filtered) == ()
    assert any(item.startswith("candidate_filter_empty:") for item in filtered.warnings)


@pytest.mark.parametrize("bounds", [(2100.0, 2220.0), (2260.0, 2300.0)])
def test_filter_outside_shared_coverage_is_rejected(discovery_case, bounds):
    records, profile = discovery_case
    filtered_profile = replace(
        profile, region_search=replace(profile.region_search, candidate_filter_cm1=bounds),
    )

    with pytest.raises(ValueError, match="candidate filter"):
        discover_peak_candidates(records, filtered_profile)


@pytest.mark.parametrize(
    "bounds", [(2240.0, 2212.0), (2240.0, 2240.0), (float("nan"), 2240.0), (True, 2240.0)]
)
def test_invalid_filter_is_rejected_at_profile_boundary(discovery_case, bounds):
    _, profile = discovery_case
    filtered_profile = replace(
        profile, region_search=replace(profile.region_search, candidate_filter_cm1=bounds),
    )

    with pytest.raises(ValueError):
        validate_acquisition_profile(filtered_profile)


def test_filter_roundtrips_and_changes_hash_without_changing_legacy_payload(
    discovery_case, tmp_path,
):
    _, profile = discovery_case
    legacy = build_analysis_plan_draft(
        lifecycle="needs_discovery", acquisition_profile=profile,
        preprocessing_provenance={},
    )
    filtered_profile = replace(
        profile, region_search=replace(
            profile.region_search, candidate_filter_cm1=(2212.0, 2240.0),
        ),
    )
    plan = build_analysis_plan_draft(
        lifecycle="needs_discovery", acquisition_profile=filtered_profile,
        preprocessing_provenance={},
    )
    path = tmp_path / "filtered-plan.json"
    path.write_text(json.dumps(analysis_plan_to_dict(plan)), encoding="utf-8")

    restored = load_analysis_plan(path)

    assert restored == plan
    assert "candidate_filter_cm1" not in analysis_plan_to_dict(legacy)["acquisition_profile"]["region_search"]
    assert acquisition_profile_sha256(filtered_profile) != acquisition_profile_sha256(profile)
    assert restored.acquisition_profile.region_search.candidate_filter_cm1 == (2212.0, 2240.0)
