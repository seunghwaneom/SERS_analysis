from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

import sers_core.background_sensitivity as runner
import sers_core.background_sensitivity_cli as cli
from sers_core.background_projection import (
    background_coefficients,
    build_background_basis,
    project_residual,
)
from sers_core.background_sensitivity_types import SensitivitySpec
from sers_core.candidate_discovery import record_content_digests
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
)
from sers_core.fitters import StagedRegionFitter
from sers_core.io import load_spectral_data
from sers_core.models import composite_pseudo_voigt
from sers_core.pipeline import _staged_preprocessing_provenance
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import CandidateSet, PeakCandidate, SelectedRegion

from test_fit_performance_accuracy import _fixture
from test_staged_pipeline import _no_eligible_recommendation


@pytest.fixture(scope="module")
def synthetic_run():
    region, inputs, records, _ = _fixture(points=41, variable_grids=True)
    trials = runner.run_background_sensitivity(
        inputs, region, built_in_acquisition_profile(), records,
        fit_maxfev=100, voltage_solver="dense_exact",
    )
    return region, inputs, records, trials


def test_full_grid_keeps_native_counts_and_exact_parameter_counts(synthetic_run):
    _, inputs, _, trials = synthetic_run
    assert len(trials) == 15
    assert all(trial.status == "ok" for trial in trials), [
        trial.reason for trial in trials if trial.status != "ok"
    ]
    assert [
        (trial.choice.background_mode, trial.choice.component_count, trial.choice.family)
        for trial in trials
    ] == [
        (mode, count, family)
        for mode in ("none", "constant", "linear")
        for count in (0, 1, 2)
        for family in ((None,) if count == 0 else ("pseudo_voigt", "asymmetric_pseudo_voigt"))
    ]
    n = sum(np.count_nonzero(mask) for mask in inputs.fit_masks)
    for trial in trials:
        count = trial.choice.component_count
        q = ("none", "constant", "linear").index(trial.choice.background_mode)
        shared = 3 if trial.choice.family == "asymmetric_pseudo_voigt" else 2
        assert trial.n_points == n == sum(record.n_points for record in trial.records)
        assert trial.k_total == 6 * count + shared * count + 3 * q
        assert trial.k_background == 3 * q
        assert trial.winner_source == (
            "independent_starts_only" if count else "direct_projection"
        )
        for record in trial.records:
            assert record.centers_cm1 == tuple(sorted(record.centers_cm1))


def test_k0_is_direct_projection_with_no_integrated_points(synthetic_run):
    region, inputs, _, trials = synthetic_run
    null_trials = [trial for trial in trials if trial.choice.component_count == 0]
    assert [trial.k_total for trial in null_trials] == [0, 3, 6]
    for trial in null_trials:
        chi2 = likelihood = 0.0
        for index, record in enumerate(trial.records):
            mask = inputs.fit_masks[index]
            x = inputs.x_values[index][mask]
            y = inputs.corrected_y_values[index][mask]
            sigma = inputs.sigma_values[index][mask]
            basis = build_background_basis(
                x, sigma, region.bounds_cm1, trial.choice.background_mode,
            )
            residual = project_residual(basis, -y / sigma)
            beta = background_coefficients(basis, -y / sigma)
            chi2 += float(residual @ residual)
            likelihood += float(residual @ residual + np.sum(np.log(2 * np.pi * sigma**2)))
            assert record.background_b0 == pytest.approx(beta[0] if beta.size else 0.0)
            assert record.band_area == 0.0
            assert record.band_centroid_cm1 is None
            assert record.peak_max_over_sigma == 0.0
        assert trial.chi2 == pytest.approx(chi2)
        assert trial.neg2_log_likelihood == pytest.approx(likelihood)


def test_fit_exception_becomes_one_failed_trial_not_a_missing_row(monkeypatch):
    region, inputs, records, _ = _fixture(points=31)
    original = StagedRegionFitter.fit_voltage_matrix

    def fit(self, matrix, inputs, choice, **kwargs):
        if self.residual_background == "constant" and choice.family == "pseudo_voigt" and choice.component_count == 2:
            raise RuntimeError("forced runner regression")
        return original(self, matrix, inputs, choice, **kwargs)

    monkeypatch.setattr(StagedRegionFitter, "fit_voltage_matrix", fit)
    trials = runner.run_background_sensitivity(
        inputs, region, built_in_acquisition_profile(), records,
        fit_maxfev=60, voltage_solver="dense_exact",
    )
    failed = [trial for trial in trials if trial.status == "failed"]
    assert len(trials) == 15
    assert len(failed) == 1
    assert failed[0].reason == "RuntimeError: forced runner regression"
    assert failed[0].chi2 is None
    assert failed[0].neg2_log_likelihood is None


def test_invalid_linear_design_keeps_all_five_linear_rows(monkeypatch):
    region, inputs, records, _ = _fixture(points=31)
    original = runner.build_background_basis

    def basis(x, sigma, bounds, mode):
        if mode == "linear":
            return original(np.full_like(x, np.mean(x)), sigma, bounds, mode)
        return original(x, sigma, bounds, mode)

    monkeypatch.setattr(runner, "build_background_basis", basis)
    trials = runner.run_background_sensitivity(
        inputs, region, built_in_acquisition_profile(), records,
        fit_maxfev=60, voltage_solver="dense_exact",
    )
    assert len(trials) == 15
    linear = [trial for trial in trials if trial.choice.background_mode == "linear"]
    assert len(linear) == 5
    assert all(trial.status == "invalid_background_design" for trial in linear)
    assert all("rank below 2" in trial.reason for trial in linear)


def test_peak_only_area_is_unchanged_by_background_terms(synthetic_run):
    _, _, _, trials = synthetic_run
    for mode in ("none", "constant", "linear"):
        trial = next(
            trial for trial in trials
            if trial.choice.background_mode == mode
            and trial.choice.component_count == 2
            and trial.choice.family == "pseudo_voigt"
        )
        assert trial.coupling.rank_deficient is False
        assert trial.coupling.scaled_condition is not None
        assert trial.coupling.minimum_retained_sensitivity is not None
        assert all(record.band_area is not None and record.band_area > 0 for record in trial.records)


def test_parent_hash_guard_detects_byte_changes(tmp_path):
    path = tmp_path / "plan.json"
    path.write_bytes(b'{"plan": "immutable"}\r\n')
    digest = runner.file_sha256(path)
    runner.assert_parent_plan_unchanged(path, digest)
    path.write_bytes(b'{"plan": "immutable"}\n')
    with pytest.raises(ValueError, match="Parent analysis plan bytes changed"):
        runner.assert_parent_plan_unchanged(path, digest)


def _tiny_parent(tmp_path: Path) -> tuple[Path, Path, str]:
    raw = tmp_path / "SPOTA1"
    raw.mkdir()
    x = np.linspace(2175.0, 2270.0, 151)
    for row, voltage in enumerate((-0.3, 0.0)):
        y = 10.0 + 0.02 * (x - 2200.0) + composite_pseudo_voigt(
            x, np.asarray([12.0 + row, 2212.0, 1.8, 0.3, 7.0, 2224.0, 1.9, 0.4]),
            family="pseudo_voigt", component_count=2,
        ) + 0.03 * np.sin(x * 1.7 + row)
        (raw / f"fixture {voltage:.2f}V.asc").write_text(
            "\n".join(f"{xx:.12f} {yy:.12f}" for xx, yy in zip(x, y, strict=True)) + "\n",
            encoding="utf-8",
        )
    records = sorted(
        load_spectral_data(str(raw)).require_complete().records,
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    profile = built_in_acquisition_profile()
    candidates = tuple(
        PeakCandidate(f"peak-{index}", center, 10.0, 4.2, 2, 2, 1.0, (), ())
        for index, center in enumerate((2212.0, 2224.0))
    )
    region = SelectedRegion(
        "tiny", (2200.0, 2240.0), tuple(item.candidate_id for item in candidates),
        "cli_plan", "Tiny immutable-parent fixture",
    )
    config = AnalysisConfig(
        base_dir=str(raw), acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        despike_enabled=False, endpoint_leveling_enabled=False,
        assessment_fit_attempts=2, assessment_fit_maxfev=60,
    )
    provenance = _staged_preprocessing_provenance(config)
    provenance["optimization_audit"] = {
        "regions": [{
            "region_id": region.region_id,
            "choices": [{
                "matrices": [{
                    "optimization": {
                        "execution": "executed",
                        "voltage_solver": {"requested": "dense_exact", "applied": "dense_exact"},
                    },
                }],
            }],
        }],
    }
    plan = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=CandidateSet(
            profile.region_search.search_range_cm1, candidates, profile.discovery,
            tuple(record.filepath for record in records), record_content_digests(records),
        ),
        selected_regions=(region,),
        recommendations=(_no_eligible_recommendation(region.region_id, 2, 2),),
        preprocessing_provenance=provenance,
    )
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(analysis_plan_to_dict(plan)), encoding="utf-8")
    return path, raw, region.region_id


def test_cli_real_raw_fixture_writes_artifacts_without_changing_parent(tmp_path, capsys):
    parent, raw, region_id = _tiny_parent(tmp_path)
    before = parent.read_bytes()
    output = tmp_path / "sidecar"
    args = [
        "--analysis-plan", str(parent), "--base-dir", str(raw),
        "--analysis-type", "nir", "--region-id", region_id,
        "--output-dir", str(output),
    ]
    assert cli.main(args) == 0
    assert parent.read_bytes() == before
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "background_sensitivity.json", "model_comparison.csv",
        "record_diagnostics.csv", "sensitivity_summary.md",
    }
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    payload = json.loads((output / "background_sensitivity.json").read_text(encoding="utf-8"))
    assert manifest["parent_plan_file_sha256"] == sha256(before).hexdigest()
    assert manifest["execution"]["fit_attempts"] == 4
    assert manifest["execution"]["fit_maxfev"] == 60
    assert manifest["execution"]["voltage_solver"] == "dense_exact"
    assert manifest["execution"]["incumbent_policy"] == "independent_starts_only"
    assert len(payload["trials"]) == 15
    assert len(manifest["input"]["records"]) == 2
    assert all(len(record["sigma_sha256"]) == 64 for record in manifest["input"]["records"])
    captured = capsys.readouterr()
    assert "sensitivity_observation:" in captured.out
    assert "assessment_completeness:" in captured.out
    receipt = (output / "manifest.json").read_bytes()
    assert cli.main(args) == 2
    assert (output / "manifest.json").read_bytes() == receipt


def test_cli_guard_fails_when_runner_changes_parent(tmp_path, monkeypatch):
    parent, raw, region_id = _tiny_parent(tmp_path)

    def changed(*args, **kwargs):
        parent.write_bytes(parent.read_bytes() + b"\n")
        return ()

    monkeypatch.setattr(cli, "run_background_sensitivity", changed)
    output = tmp_path / "sidecar"
    assert cli.main([
        "--analysis-plan", str(parent), "--base-dir", str(raw),
        "--analysis-type", "nir", "--region-id", region_id,
        "--output-dir", str(output),
    ]) == 2
    assert not (output / "background_sensitivity.json").exists()


def test_inherited_options_reject_inconsistent_parent_solver(tmp_path):
    parent, raw, region_id = _tiny_parent(tmp_path)
    context = runner.load_sensitivity_inputs(parent, raw, "nir", region_id)
    provenance = dict(_staged_preprocessing_provenance(context.config))
    provenance["optimization_audit"] = {
        "regions": [{
            "region_id": region_id,
            "choices": [{
                "matrices": [
                    {"optimization": {"execution": "executed", "voltage_solver": solver}}
                    for solver in ("lsmr", "dense_exact")
                ],
            }],
        }],
    }
    from sers_core.types import freeze_json_mapping

    changed = replace(context.plan, preprocessing_provenance=freeze_json_mapping(provenance))
    with pytest.raises(ValueError, match="inconsistent numerical settings"):
        runner._inherited_fitter_options(changed, region_id)


def test_manifest_freezes_policy_and_native_hashes(tmp_path):
    parent, raw, region_id = _tiny_parent(tmp_path)
    context = runner.load_sensitivity_inputs(parent, raw, "nir", region_id)
    manifest = cli.build_manifest(context, SensitivitySpec())
    index = 0
    mask = context.inputs.fit_masks[index]
    record = manifest["input"]["records"][index]
    assert record["x_sha256"] == sha256(
        np.ascontiguousarray(context.inputs.x_values[index][mask], dtype="<f8").tobytes()
    ).hexdigest()
    assert manifest["spec"]["coupling_scaled_condition"] == 1e6
    assert manifest["spec"]["center_change_cm1"] == 0.5
    assert manifest["base_input_sha256"] == cli.build_manifest(context, SensitivitySpec())["base_input_sha256"]
