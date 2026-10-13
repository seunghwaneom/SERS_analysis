from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.optimize._numdiff import approx_derivative

import sers_core.shape_sensitivity as engine
import sers_core.shape_sensitivity_cli as cli
from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import RegionModelInput, StagedRegionFitter
from sers_core.models import composite_pseudo_voigt
from sers_core.shape_sensitivity_types import ShapeChoice, ShapeSensitivitySpec
from sers_core.types import PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping

from test_background_sensitivity_runner import _tiny_parent


def _width_fixture():
    region = SelectedRegion(
        "width-relaxation", (2200.0, 2251.2), ("main", "shoulder"),
        "cli_plan", "Frozen synthetic width relaxation",
    )
    x = np.linspace(*region.bounds_cm1, 81)
    paths, ys, records = [], [], {}
    widths = np.linspace(2.0, 3.2, 7)
    for row, (voltage, width) in enumerate(zip(np.linspace(-0.6, 0.0, 7), widths, strict=True)):
        path = f"C:/synthetic/SPOTA1/shape {voltage:.2f}V.asc"
        y = composite_pseudo_voigt(
            x, np.asarray([200.0, 2225.0, width, 0.3]),
            family="pseudo_voigt", component_count=1,
        )
        paths.append(path)
        ys.append(y)
        records[path] = SpectralRecord(
            path, None, float(voltage), row, "SPOTA1", None, x.copy(), y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage} V"},
        )
    candidates = (
        PeakCandidate("main", 2225.0, 200.0, 5.5, 7, 7, 1.0, (), ()),
        PeakCandidate("shoulder", 2219.0, 20.0, 4.5, 7, 7, 1.0, (), ()),
    )
    inputs = RegionModelInput(
        tuple(paths), tuple(paths), tuple(x.copy() for _ in paths), tuple(ys),
        tuple(np.ones(x.size, dtype=bool) for _ in paths),
        tuple(np.ones(x.size) for _ in paths),
        tuple(np.zeros(x.size) for _ in paths),
        candidates, freeze_json_mapping({"method": "synthetic"}),
    )
    return region, inputs, records, widths


@pytest.fixture(scope="module")
def width_run():
    region, inputs, records, widths = _width_fixture()
    trials = engine.run_shape_sensitivity(
        inputs, region, built_in_acquisition_profile(), records,
        fit_maxfev=300, voltage_solver="dense_exact",
    )
    return region, inputs, records, widths, trials


def _trial(trials, family="pseudo_voigt", count=1, variant="shared"):
    return next(
        trial for trial in trials
        if (trial.choice.family, trial.choice.component_count, trial.choice.variant)
        == (family, count, variant)
    )


def _aicc(trial):
    assert trial.status == "ok", trial.reason
    k, n = trial.k_total, trial.n_points
    return trial.neg2_log_likelihood + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def test_width_relaxation_recovers_fixed_centers_and_record_widths(width_run):
    _, _, _, widths, trials = width_run
    shared = _trial(trials)
    relaxed = _trial(trials, variant="width_free")
    second = _trial(trials, count=2)
    slope = shared.center_slopes[0].slope_cm1_per_v
    count_difference = _aicc(shared) - _aicc(second)
    diagnostic = f"shared center slope={slope!r} cm-1/V; shared AICc(K1)-AICc(K2)={count_difference!r}"
    assert relaxed.status == "ok", relaxed.reason
    physical = json.loads(dict(relaxed.optimization)["record_parameters"])
    observed_widths = [record["parameters"][0][2] for record in physical]
    np.testing.assert_allclose(observed_widths, widths, rtol=0.01, err_msg=diagnostic)
    np.testing.assert_allclose(
        [record.centers_cm1[0] for record in relaxed.records],
        2225.0, atol=0.01, rtol=0.0, err_msg=diagnostic,
    )
    assert _aicc(relaxed) < _aicc(shared), diagnostic
    assert relaxed.chi2 <= shared.chi2, diagnostic
    assert relaxed.repeat_convergence_confirmed is True
    assert relaxed.winner_source in {
        "incumbent", "independent_start_1", "independent_start_2", "independent_start_3",
    }
    assert all(event["converged"] for event in json.loads(dict(relaxed.optimization)["starts"]))
    assert relaxed.center_slopes[0].slope_cm1_per_v == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "family,count,variant,expected",
    [
        ("pseudo_voigt", 1, "shared", 16),
        ("pseudo_voigt", 1, "width_free", 22),
        ("asymmetric_pseudo_voigt", 1, "shared", 17),
        ("asymmetric_pseudo_voigt", 1, "width_free", 23),
        ("asymmetric_pseudo_voigt", 1, "asymmetry_free", 23),
        ("pseudo_voigt", 2, "shared", 32),
        ("pseudo_voigt", 2, "width_free", 44),
        ("asymmetric_pseudo_voigt", 2, "shared", 34),
        ("asymmetric_pseudo_voigt", 2, "width_free", 46),
        ("asymmetric_pseudo_voigt", 2, "asymmetry_free", 46),
    ],
)
def test_parameter_counts_match_frozen_policy(width_run, family, count, variant, expected):
    trials = width_run[-1]
    choice = ShapeChoice(family, count, variant)
    assert engine.shape_parameter_count(7, choice) == expected
    assert _trial(trials, family, count, variant).k_total == expected


def test_rows_masks_background_and_nonapplicability_are_preserved(width_run):
    _, inputs, _, _, trials = width_run
    assert len(trials) == 12
    for count in (1, 2):
        trial = _trial(trials, count=count, variant="asymmetry_free")
        assert trial.status == "not_applicable"
        assert trial.reason == "symmetric_family_has_no_asymmetry_parameter"
        assert trial.chi2 is trial.neg2_log_likelihood is None
    for trial in trials:
        assert trial.n_points == sum(np.count_nonzero(mask) for mask in inputs.fit_masks) == 567
        if trial.status != "ok":
            assert trial.reason
            continue
        assert sum(record.n_points for record in trial.records) == trial.n_points
        for record in trial.records:
            assert record.centers_cm1 == tuple(sorted(record.centers_cm1))
            assert all(getattr(record, name) is None for name in (
                "background_b0", "background_b1_per_cm1", "background_z_offset",
                "background_z_span", "background_z_rms",
            ))
            assert record.band_area > 0
            assert record.band_centroid_cm1 is not None
        if trial.choice.variant != "shared":
            shared = _trial(trials, trial.choice.family, trial.choice.component_count)
            assert trial.chi2 <= shared.chi2 + 1e-6 * max(1.0, shared.chi2)


@pytest.mark.parametrize(
    "family,variant",
    [
        ("pseudo_voigt", "width_free"),
        ("asymmetric_pseudo_voigt", "width_free"),
        ("asymmetric_pseudo_voigt", "asymmetry_free"),
    ],
)
def test_relaxed_dense_jacobian_matches_finite_difference(family, variant):
    x_values = [np.linspace(2200, 2251.2, 31 + row) for row in range(3)]
    local = np.tile([150.0, 2221.0, 100.0, 2232.0], 3)
    shared = [2.5, 0.3, 0.12, 3.0, 0.4, -0.08] if family == "asymmetric_pseudo_voigt" else [2.5, 0.3, 3.0, 0.4]
    objective = engine._ShapeObjective(
        x_values, [np.zeros_like(x) for x in x_values],
        [np.full_like(x, 1.7) for x in x_values],
        ShapeChoice(family, 2, variant), np.concatenate((local, shared)),
        (2200.0, 2251.2), (0.1, 20.0),
    )
    expected = approx_derivative(objective.residuals, objective.initial, method="3-point")
    np.testing.assert_allclose(objective.jacobian(objective.initial), expected, atol=1e-4, rtol=1e-4)
    start = objective.independent_start(42, "SPOTA1", 1)
    np.testing.assert_array_equal(start, objective.independent_start(42, "SPOTA1", 1))
    assert not np.array_equal(start, objective.independent_start(42, "SPOTA1", 2))
    assert np.all(start >= objective.lower) and np.all(start <= objective.upper)


def test_shared_exception_keeps_failed_and_nonapplicable_rows(monkeypatch):
    region, inputs, records, _ = _width_fixture()

    def failed(*args, **kwargs):
        raise RuntimeError("forced shared failure")

    monkeypatch.setattr(StagedRegionFitter, "fit_voltage_matrix", failed)
    spec = replace(ShapeSensitivitySpec(), families=("pseudo_voigt",), component_counts=(1,))
    trials = engine.run_shape_sensitivity(
        inputs, region, built_in_acquisition_profile(), records, spec=spec,
    )
    assert len(trials) == 3
    assert [trial.status for trial in trials] == ["failed", "failed", "not_applicable"]
    assert all("forced shared failure" in trial.reason for trial in trials[:2])


@pytest.mark.parametrize("failure", ("exception", "non_finite"))
def test_relaxed_failure_keeps_the_shared_control_and_failed_row(monkeypatch, failure):
    region, inputs, records, _ = _width_fixture()

    def failed(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("forced relaxed failure")
        return OptimizeResult(
            x=np.full_like(args[1], np.nan), success=True, status=1,
            message="forced non-finite optimum", nfev=1,
        )

    monkeypatch.setattr(engine, "least_squares", failed)
    spec = replace(ShapeSensitivitySpec(), families=("pseudo_voigt",), component_counts=(1,))
    trials = engine.run_shape_sensitivity(
        inputs, region, built_in_acquisition_profile(), records,
        spec=spec, voltage_solver="dense_exact",
    )
    assert [trial.status for trial in trials] == ["ok", "failed", "not_applicable"]
    assert trials[1].chi2 is trials[1].neg2_log_likelihood is None
    assert "No finite relaxed start converged" in trials[1].reason


def test_slopes_require_three_distinct_voltages(width_run):
    records = _trial(width_run[-1], variant="width_free").records
    repeated = tuple(replace(record, voltage=0.0) for record in records)
    slope = engine._center_slopes(repeated, 1)[0]
    assert slope.slope_cm1_per_v is None
    assert slope.reason == "fewer_than_three_distinct_voltages"


def test_cli_real_fixture_writes_all_artifacts_and_refuses_overwrite(tmp_path, capsys):
    parent, raw, region_id = _tiny_parent(tmp_path)
    before = parent.read_bytes()
    output = tmp_path / "shape-sidecar"
    args = [
        "--analysis-plan", str(parent), "--base-dir", str(raw),
        "--analysis-type", "nir", "--region-id", region_id, "--output-dir", str(output),
    ]
    assert cli.main(args) == 0
    assert parent.read_bytes() == before
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "shape_sensitivity.json", "model_comparison.csv",
        "record_diagnostics.csv", "shape_sensitivity_summary.md",
    }
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    payload = json.loads((output / "shape_sensitivity.json").read_text(encoding="utf-8"))
    assert manifest["parent_plan_file_sha256"] == sha256(before).hexdigest()
    assert manifest["schema"] == "sers-shape-sensitivity/v1"
    assert manifest["execution"]["fit_attempts"] == 4
    assert manifest["execution"]["fit_maxfev"] == 60
    assert manifest["execution"]["incumbent_policy"] == "expanded_shared_optimum_plus_independent_starts"
    assert manifest["execution"]["background_mode"] == "none"
    assert len(payload["trials"]) == 12
    assert all(len(record["sigma_sha256"]) == 64 for record in manifest["input"]["records"])
    assert "sensitivity_observation:" in capsys.readouterr().out
    receipt = (output / "manifest.json").read_bytes()
    assert cli.main(args) == 2
    assert (output / "manifest.json").read_bytes() == receipt


def test_cli_hash_guard_refuses_results_after_parent_byte_change(tmp_path, monkeypatch, capsys):
    parent, raw, region_id = _tiny_parent(tmp_path)

    def changed(*args, **kwargs):
        parent.write_bytes(parent.read_bytes() + b"\n")
        return ()

    monkeypatch.setattr(cli, "run_shape_sensitivity", changed)
    output = tmp_path / "shape-sidecar"
    assert cli.main([
        "--analysis-plan", str(parent), "--base-dir", str(raw),
        "--analysis-type", "nir", "--region-id", region_id, "--output-dir", str(output),
    ]) == 2
    assert not (output / "shape_sensitivity.json").exists()
    assert "Parent analysis plan bytes changed" in capsys.readouterr().err
