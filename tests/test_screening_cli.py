from pathlib import Path
import runpy

import pytest

from sers_core.config import built_in_acquisition_profile


@pytest.fixture(scope="module")
def runner():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "SERS data analysis local.py"))


@pytest.mark.parametrize("speed", ["accurate", "balanced"])
def test_explicit_stability_profile_retains_fixed_iteration_budget(runner, speed):
    args = runner["build_parser"]().parse_args([
        "--base-dir", "synthetic",
        "--acquisition-profile", "nir-cn-stable-v2",
        "--speed-profile", speed,
    ])

    spec, _ = runner["resolve_staged_nir_request"](args, source_paths=("synthetic",))

    parameters = dict(spec.acquisition_profile.discovery.baseline.parameters)
    assert parameters["max_iter"] == 200
    assert parameters["stability_comparison_max_iter"] == 400
    assert parameters["stability_max_difference_noise_ratio"] == 0.1


def test_search_range_becomes_an_explicit_candidate_filter(runner):
    args = runner["build_parser"]().parse_args([
        "--base-dir", "synthetic", "--search-range", "2212", "2240",
    ])

    spec, _ = runner["resolve_staged_nir_request"](args, source_paths=("synthetic",))

    assert spec.acquisition_profile.region_search.candidate_filter_cm1 == (2212.0, 2240.0)


@pytest.mark.parametrize("speed", ["accurate", "balanced"])
def test_default_cli_resolves_to_iarpls_v3_with_fixed_iteration_budget(runner, speed):
    args = runner["build_parser"]().parse_args([
        "--base-dir", "synthetic",
        "--speed-profile", speed,
    ])

    spec, _ = runner["resolve_staged_nir_request"](args, source_paths=("synthetic",))

    parameters = dict(spec.acquisition_profile.discovery.baseline.parameters)
    assert spec.acquisition_profile.discovery.baseline.method == "iarpls"
    assert parameters["max_iter"] == 200
    assert parameters["reference_dx_cm1"] == 0.63
    expected_id = "nir-cn-iarpls-v3" if speed == "accurate" else "nir-cn-iarpls-v3@"
    if speed == "accurate":
        assert spec.profile_id == expected_id
    else:
        assert spec.profile_id.startswith(expected_id)


def test_gui_importable_profile_matches_builtin_policy(runner):
    for profile_id in ("nir-cn-stable-v2", "nir-cn-iarpls-v3"):
        path = Path(__file__).resolve().parents[1] / f"config/acquisition_profiles/{profile_id}.json"

        imported = runner["load_staged_acquisition_profile"](path)

        assert imported == built_in_acquisition_profile(profile_id)


def test_fallback_region_remains_an_explicit_geometry_override(runner):
    args = runner["build_parser"]().parse_args([
        "--base-dir", "synthetic", "--fallback-region", "2210", "2260",
    ])

    spec, _ = runner["resolve_staged_nir_request"](args, source_paths=("synthetic",))

    assert spec.acquisition_profile.region_search.fallback_region_cm1 == (2210.0, 2260.0)
