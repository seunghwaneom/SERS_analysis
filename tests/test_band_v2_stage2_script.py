"""Fast native synthetic end-to-end characterization and seed contracts."""

from dataclasses import replace
import json

import numpy as np

from scripts import band_v2_stage2_pipeline as stage2
from sers_core.background_sensitivity import SensitivityInputs
from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.pipeline import _build_staged_region_input, _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider, _spectrum_array_sha256
from sers_core.types import (
    AnalysisPlanDraft,
    CandidateSet,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


def _tiny_context(tmp_path):
    profile = built_in_acquisition_profile()
    profile = replace(profile, discovery=replace(
        profile.discovery, baseline=replace(
            profile.discovery.baseline, parameters=freeze_json_mapping({
                "lam": 100000.0, "tol": 1e-6, "max_iter": 30, "diff_order": 2,
            }),
        ),
    ))
    config = AnalysisConfig(
        base_dir=str(tmp_path), acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="cli_override", profile_base_id=profile.profile_id,
        spectrum_normalization="none", despike_enabled=True,
        despike_threshold=8.0, despike_max_passes=3, despike_max_width_cm1=2.0,
        endpoint_leveling_enabled=True, endpoint_leveling_fraction=0.02,
    )
    grid = np.linspace(2175.0, 2276.2, 103)
    source = SpectralRecord(
        filepath="tiny/source", datetime=None, voltage=-0.6, suffix=0,
        spot_folder="SPOTA1", spot_letter="A", wavenumbers=grid,
        intensities=10000.0 + 0.3 * (grid - 2225.5) + stage2.scenario_signal(grid, 1, -0.6)
        + np.random.default_rng(17).normal(0.0, 5.0, grid.size),
    )
    region = SelectedRegion("tiny-region", (2200.0, 2251.2), (), "cli_plan", "Synthetic fixture")
    plan = AnalysisPlanDraft(
        schema_version=2, lifecycle="awaiting_decisions", acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=(2200.0, 2280.0), candidates=(), config=profile.discovery,
            record_ids=(source.filepath,),
        ),
        suggested_regions=(), selected_regions=(region,), recommendations=(),
        partial_decisions=(), preprocessing_provenance=freeze_json_mapping({}),
        content_sha256="0" * 64,
    )
    working = _prepare_staged_working_records(
        [source], config, profile, cancel_check=None,
    )
    inputs = _build_staged_region_input(
        working, region, plan, ProjectBaselineProvider(), cancel_check=None,
    )
    return SensitivityInputs(
        tmp_path / "injected-plan.json", "0" * 64, plan, config, region, inputs,
        {source.filepath: source}, (), {},
    )


def test_tiny_pipeline_end_to_end_and_deterministic_seeds(tmp_path):
    context = _tiny_context(tmp_path)
    first = stage2.run_characterization(context, replicates=2)
    second = stage2.run_characterization(context, replicates=2)
    assert first == second
    slopes, records, preprocessing = first
    assert len(preprocessing) == 5 * 2 * 7
    assert len(slopes) == 5 * 2 * 18
    assert len(records) == 5 * 2 * 7 * 18
    assert {r["scenario"] for r in slopes} == {1, 2, 3, 4, 5}
    assert all(r["n_records"] == 7 for r in slopes)
    assert all(r["n_ols"] + len(r["ols_exclusions"]) == 7 for r in slopes)
    assert all(r["n_wls"] + len(r["wls_exclusions"]) == 7 for r in slopes)
    assert all(r["n_wls"] <= r["n_ols"] for r in slopes)
    assert all(r["n_ols"] == 7 and r["n_wls"] == 7 for r in slopes
               if (r["descriptor"], r["window"], r["background"]) == ("C", "W_full", "B_none"))
    for slope in slopes:
        members = [r for r in records if (
            r["scenario"], r["replicate"], r["descriptor"], r["window"], r["background"]
        ) == (
            slope["scenario"], slope["replicate"], slope["descriptor"],
            slope["window"], slope["background"],
        )]
        assert slope["ols_record_refusals"] == sum(r["value"] is None for r in members)
        assert slope["wls_record_refusals"] == sum(
            r["value"] is None or r["se"] is None or r["se"] <= 0 for r in members
        )
    assert all(r["ols_slope"] is not None and r["wls_slope"] is not None for r in slopes)
    assert all(r["descriptor"] != "C_f_0_50" for r in slopes)
    assert not any(r["window"] == "W_inner" and r["descriptor"] == "C_half" for r in slopes)
    np.testing.assert_allclose(
        stage2._component_fwhm_cm1(stage2.BASE_SIGMA, 0.3, 0.0), 15.0,
        rtol=4 * np.finfo(float).eps, atol=0,
    )
    _, grid, background, noise = stage2.source_setup(context)
    expected = background + stage2.scenario_signal(grid, 1, -0.6)
    expected += np.random.default_rng(20261013 + 1000).normal(0.0, noise, grid.size)
    assert preprocessing[0]["despike_input_sha256"] == _spectrum_array_sha256(grid, expected)
    assert preprocessing[0]["seed"] == 20262013
    assert preprocessing[7]["seed"] == 20262014
    assert preprocessing[0]["despike_input_sha256"] != preprocessing[7]["despike_input_sha256"]
    assert all(r["baseline_run"]["record_id"] == r["record_id"] for r in preprocessing)
    summaries = stage2.summarize(slopes)
    assert len(summaries) == 5 * 18
    assert len(stage2.primary_rows(summaries)) == 5 * 4
    output = tmp_path / "results"
    output.mkdir()
    manifest = {"replicates": 2, "report_only": True}
    stage2.write_outputs(output, context, first, manifest)
    result = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert result["counts"] == {
        "raw_records": 70, "descriptor_values": 1260,
        "slope_rows": 180, "summary_rows": 90,
    }
    assert all(stage2.file_sha256(output / name) == digest
               for name, digest in result["outputs_sha256"].items())
