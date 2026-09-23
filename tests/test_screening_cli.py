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


def test_gui_importable_profile_matches_builtin_policy(runner):
    path = Path(__file__).resolve().parents[1] / "config/acquisition_profiles/nir-cn-stable-v2.json"

    imported = runner["load_staged_acquisition_profile"](path)

    assert imported == built_in_acquisition_profile("nir-cn-stable-v2")


def test_fallback_region_remains_an_explicit_geometry_override(runner):
    args = runner["build_parser"]().parse_args([
        "--base-dir", "synthetic", "--fallback-region", "2210", "2260",
    ])

    spec, _ = runner["resolve_staged_nir_request"](args, source_paths=("synthetic",))

    assert spec.acquisition_profile.region_search.fallback_region_cm1 == (2210.0, 2260.0)
