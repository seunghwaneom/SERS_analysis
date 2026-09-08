from dataclasses import replace
from datetime import datetime

import numpy as np

from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.pipeline import run_analysis_on_records
from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping


def test_stage_timings_do_not_change_scientific_provenance() -> None:
    base = built_in_acquisition_profile()
    profile = replace(base, discovery=replace(
        base.discovery,
        baseline=BaselineSpec(
            method="endpoint", parameters=freeze_json_mapping({}),
            context_pad_cm1=25.0, provider="project_endpoint",
            provider_version="project-endpoint/v1",
            irregular_grid_policy="uniform_baseline_interpolation",
        ),
        challengers=replace(base.discovery.challengers, enabled=False, methods=()),
    ))
    config = AnalysisConfig(
        base_dir="/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        verbose=False,
    )
    x = np.linspace(2180.0, 2300.0, 241)
    record = SpectralRecord(
        filepath="/synthetic/timing.asc", datetime=datetime(2026, 1, 1),
        voltage=0.0, suffix=0, spot_folder="A1", spot_letter="A",
        wavenumbers=x, intensities=0.001 * x + np.exp(-((x - 2240.0) / 3.0) ** 2),
    )

    first = run_analysis_on_records([record], config)
    second = run_analysis_on_records([record], config)

    assert first.draft is not None and second.draft is not None
    assert first.draft.preprocessing_provenance == second.draft.preprocessing_provenance
    assert first.draft.content_sha256 == second.draft.content_sha256
    for result in (first, second):
        timings = result.diagnostics["execution_timing_seconds"]
        assert set(timings) == {"preprocessing", "candidate_discovery", "total"}
        assert all(np.isfinite(value) and value >= 0.0 for value in timings.values())
        assert timings["total"] >= timings["preprocessing"] + timings["candidate_discovery"]

