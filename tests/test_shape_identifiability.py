from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

import sers_core.shape_identifiability as study
import sers_core.shape_identifiability_cli as cli
from sers_core.background_sensitivity import file_sha256, load_sensitivity_inputs
from sers_core.fitters import RegionModelInput, build_voltage_matrices
from sers_core.models import composite_pseudo_voigt
from sers_core.shape_sensitivity_cli import build_manifest
from sers_core.shape_sensitivity_types import ShapeSensitivitySpec
from sers_core.types import PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping

from test_background_sensitivity_runner import _tiny_parent


def _sidecar(context, parameters):
    manifest = build_manifest(context, ShapeSensitivitySpec())
    trials, scores = [], []
    matrix = context.matrices[0]
    record_ids = [row.record_id for row in matrix.rows]
    points = [
        int(np.count_nonzero(context.inputs.fit_masks[context.inputs.record_ids.index(record_id)]))
        for record_id in record_ids
    ]
    for truth, variant in study.TRUTHS.items():
        physical = parameters[truth]
        k = 2 * len(record_ids) + 3 if variant == "shared" else 3 * len(record_ids) + 2
        likelihood = 100.0 if variant == "shared" else 90.0
        aicc = likelihood + 2 * k + 2 * k * (k + 1) / (sum(points) - k - 1)
        trials.append({
            "region_id": context.region.region_id, "spot_id": matrix.rows[0].spot_id,
            "choice": {"family": "asymmetric_pseudo_voigt", "component_count": 1, "variant": variant},
            "status": "ok", "reason": None, "n_points": sum(points), "k_total": k,
            "neg2_log_likelihood": likelihood,
            "optimization": [["record_parameters", json.dumps([
                {"record_id": record_id, "parameters": [values.tolist()]}
                for record_id, values in zip(record_ids, physical, strict=True)
            ])]],
            "records": [
                {"record_id": record_id, "n_points": count}
                for record_id, count in zip(record_ids, points, strict=True)
            ],
        })
        scores.append({
            "region_id": context.region.region_id, "spot_id": matrix.rows[0].spot_id,
            "family": "asymmetric_pseudo_voigt", "component_count": 1, "variant": variant,
            "status": "ok", "aicc": aicc,
        })
    return {"provenance": manifest, "trials": trials, "spot_scores": scores}, manifest


@pytest.fixture(scope="module")
def synthetic_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("identifiability")
    parent, raw, region_id = _tiny_parent(root)
    context = load_sensitivity_inputs(parent, raw, "nir", region_id)
    region = SelectedRegion(
        "synthetic-identifiability", (2200.0, 2251.2), ("peak",),
        "cli_plan", "Frozen injection recovery fixture",
    )
    x = np.linspace(2200.0, 2251.2, 81)
    voltages = np.linspace(-0.6, 0.0, 7)
    shift = np.asarray([[100.0 + row, 2225.0 + 2.0 * voltage, 2.8, 0.35, 0.12]
                        for row, voltage in enumerate(voltages)])
    asym = shift.copy()
    asym[:, 1] = 2225.0
    asym[:, 4] = np.linspace(-0.2, 0.2, 7)
    records, paths, ys = {}, [], []
    for index, (voltage, physical) in enumerate(zip(voltages, shift, strict=True)):
        path = f"C:/synthetic/SPOTA1/fixture {voltage:.2f}V.asc"
        y = composite_pseudo_voigt(x, physical, family="asymmetric_pseudo_voigt", component_count=1)
        paths.append(path)
        ys.append(y)
        records[path] = SpectralRecord(
            path, None, float(voltage), index, "SPOTA1", None, x.copy(), y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage} V"},
        )
    inputs = RegionModelInput(
        tuple(paths), tuple(paths), tuple(x.copy() for _ in paths), tuple(ys),
        tuple(np.ones(x.size, dtype=bool) for _ in paths),
        tuple(np.ones(x.size) for _ in paths), tuple(np.zeros(x.size) for _ in paths),
        (PeakCandidate("peak", 2225.0, 100.0, 6.0, 7, 7, 1.0, (), ()),),
        freeze_json_mapping({"method": "synthetic"}),
    )
    context = replace(
        context, region=region, inputs=inputs, records_by_id=records,
        matrices=build_voltage_matrices(region, inputs, records),
        fitter_options={**context.fitter_options, "fit_maxfev": 300},
    )
    parameters = {"H_shift": shift, "H_asym": asym}
    payload, manifest = _sidecar(context, parameters)
    return context, payload, manifest, parameters


@pytest.fixture(scope="module")
def recovery(synthetic_case):
    context, payload, manifest, _ = synthetic_case
    return study.run_shape_identifiability(context, payload, manifest, replicates=2)


def test_zero_noise_recovers_generating_model_and_truth_slope(recovery):
    shift, asym = [
        next(row for row in recovery["replicate_rows"] if row["truth"] == truth and row["replicate"] == 0)
        for truth in study.TRUTHS
    ]
    assert shift["status"] == asym["status"] == "ok"
    assert shift["M_shared_chi2"] < 1e-6
    assert shift["M_shared_slope_cm1_per_v"] == pytest.approx(shift["truth_slope_cm1_per_v"], abs=1e-6)
    assert shift["truth_slope_cm1_per_v"] == pytest.approx(2.0, abs=1e-6)
    assert asym["M_asym_chi2"] < 1e-6
    assert asym["M_asym_slope_cm1_per_v"] == pytest.approx(asym["truth_slope_cm1_per_v"], abs=1e-6)
    assert asym["M_asym_max_center_error_cm1"] < 1e-6
    for row in (shift, asym):
        assert row["M_shared_k_total"] == 17 and row["M_asym_k_total"] == 23
        assert row["M_shared_n_points"] == row["M_asym_n_points"] == 567
        assert row["delta_aicc"] == row["M_shared_aicc"] - row["M_asym_aicc"]
        for model in study.MODELS:
            k, n = row[f"{model}_k_total"], row[f"{model}_n_points"]
            assert row[f"{model}_aicc"] == pytest.approx(
                row[f"{model}_chi2"] + n * np.log(2 * np.pi) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
            )


def test_seeds_and_full_runs_are_deterministic(synthetic_case, recovery):
    context, payload, manifest, _ = synthetic_case
    again = study.run_shape_identifiability(context, payload, manifest, replicates=2)
    assert again == recovery
    assert study.replicate_seed("SPOTA1", "H_shift", 1) == study.replicate_seed("SPOTA1", "H_shift", 1)
    assert len({
        study.replicate_seed(spot, truth, replicate)
        for spot in ("SPOTA1", "SPOTB1") for truth in study.TRUTHS for replicate in range(3)
    }) == 12


def test_incumbents_starts_and_local_jacobian_diagnostics(synthetic_case, recovery):
    context, _, _, parameters = synthetic_case
    for row in recovery["replicate_rows"]:
        truth = parameters[row["truth"]]
        shared = json.loads(row["M_shared_optimization"]["starts"])
        asym = json.loads(row["M_asym_optimization"]["starts"])
        assert len(shared) == len(asym) == 4
        assert [event["source"] for event in shared] == [
            "incumbent", "independent_start_1", "independent_start_2", "independent_start_3",
        ]
        np.testing.assert_array_equal(np.asarray(shared[0]["initial_parameters"])[:14], truth[:, :2].ravel())
        assert shared[0]["initial_parameters"][-1] == np.mean(truth[:, 4])
        np.testing.assert_array_equal(np.asarray(asym[0]["initial_parameters"])[:21], truth[:, [0, 1, 4]].ravel())
    for local in recovery["local_identifiability"]:
        physical = parameters[local["truth"]]
        objective = study._objective(
            context.inputs.x_values, context.inputs.corrected_y_values, context.inputs.sigma_values,
            physical, "asymmetry_free", context.region.bounds_cm1, (0.1, 20.0),
        )
        jacobian = objective.jacobian(objective.initial)
        expected = np.linalg.cond(jacobian / np.linalg.norm(jacobian, axis=0))
        assert local["column_scaled_condition_number"] == pytest.approx(expected)
        assert len(local["records"]) == 7
        for index, record in enumerate(local["records"]):
            columns = jacobian[index * 81:(index + 1) * 81, objective.indices[index, 0, [1, 4]]]
            assert record["abs_center_asymmetry_correlation"] == pytest.approx(abs(np.corrcoef(columns.T)[0, 1]))
            assert record["reason"] is None


def test_aggregates_exclude_zero_noise_and_report_sample_slope_metrics(recovery):
    for summary in recovery["summary_rows"]:
        rows = [row for row in recovery["replicate_rows"] if row["truth"] == summary["truth"] and row["replicate"] > 0]
        assert summary["replicates"] == summary["eligible_count"] == 2
        assert sum(summary["delta_category_counts"].values()) == 2
        assert summary["failed_count"] == 0
        assert summary["selection_rate"] == summary["selection_count"] / 2
        assert summary["simulated_delta_at_least_real_fraction"] == sum(
            row["delta_aicc"] >= summary["real_delta_aicc"] for row in rows
        ) / 2
        for model in study.MODELS:
            slopes = np.asarray([row[f"{model}_slope_cm1_per_v"] for row in rows])
            assert summary[f"{model}_slope_mean"] == pytest.approx(np.mean(slopes))
            assert summary[f"{model}_slope_sd"] == pytest.approx(np.std(slopes, ddof=1))
            assert summary[f"{model}_slope_rmse"] == pytest.approx(
                np.sqrt(np.mean((slopes - summary["truth_slope_cm1_per_v"])**2))
            )


def test_forced_fit_failure_stays_row_and_is_excluded_from_rates(synthetic_case, monkeypatch):
    context, payload, manifest, _ = synthetic_case
    original = study._fit_relaxed
    calls = 0

    def forced(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:  # H_shift, noisy replicate 1, M_shared only.
            raise RuntimeError("forced identifiability failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(study, "_fit_relaxed", forced)
    result = study.run_shape_identifiability(context, payload, manifest, replicates=2)
    assert len(result["replicate_rows"]) == 6
    row = next(row for row in result["replicate_rows"] if row["truth"] == "H_shift" and row["replicate"] == 1)
    assert row["status"] == "failed" and "forced identifiability failure" in row["reason"]
    assert row["delta_aicc"] is row["delta_category"] is row["M_shared_chi2"] is None
    assert row["M_asym_status"] == "ok"
    summary = next(row for row in result["summary_rows"] if row["truth"] == "H_shift")
    assert summary["failed_count"] == summary["eligible_count"] == 1
    assert summary["selection_rate"] == summary["selection_count"]
    assert sum(summary["delta_category_counts"].values()) == 1
    assert summary["M_shared_slope_count"] == 1
    assert summary["M_asym_slope_count"] == 2


@pytest.mark.parametrize("value,category", [
    (-11, "strong_M_shared"), (-10, "strong_M_shared"), (-9.99, "favor_M_shared"),
    (-2, "favor_M_shared"), (-1.99, "unresolved"), (0, "unresolved"),
    (1.99, "unresolved"), (2, "favor_M_asym"), (9.99, "favor_M_asym"),
    (10, "strong_M_asym"), (11, "strong_M_asym"), (None, None), (float("nan"), None),
])
def test_delta_category_inclusive_edges(value, category):
    assert study.delta_category(value, negative="M_shared", positive="M_asym") == category


def test_sidecar_truth_record_ids_and_native_input_bindings_are_checked(synthetic_case):
    context, payload, manifest, _ = synthetic_case
    changed = deepcopy(payload)
    changed["trials"][0]["records"][0]["record_id"] = "wrong"
    with pytest.raises(ValueError, match="record ids"):
        study.run_shape_identifiability(context, changed, manifest, replicates=1)
    changed_manifest = deepcopy(manifest)
    changed_manifest["base_input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native input fingerprint"):
        study.run_shape_identifiability(context, payload, changed_manifest, replicates=1)
    changed_manifest["parent_plan_file_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parent plan SHA-256"):
        study.run_shape_identifiability(context, payload, changed_manifest, replicates=1)


def _write_sidecar(directory, payload, manifest):
    directory.mkdir()
    for name, content in (("shape_sensitivity.json", payload), ("manifest.json", manifest)):
        (directory / name).write_text(json.dumps(content, sort_keys=True, allow_nan=False), encoding="utf-8")


def test_cli_real_loader_writes_finite_artifacts_and_refuses_nonempty_output(tmp_path, capsys):
    parent, raw, region_id = _tiny_parent(tmp_path)
    context = load_sensitivity_inputs(parent, raw, "nir", region_id)
    size = len(context.inputs.record_ids)
    shift = np.tile([30.0, 2220.0, 2.8, 0.35, 0.12], (size, 1))
    asym = shift.copy()
    asym[:, 4] = np.linspace(-0.2, 0.2, size)
    payload, manifest = _sidecar(context, {"H_shift": shift, "H_asym": asym})
    sidecar = tmp_path / "shape"
    _write_sidecar(sidecar, payload, manifest)
    before = {name: file_sha256(sidecar / name) for name in cli.INPUT_FILES}
    output = tmp_path / "study"
    args = ["--shape-sidecar-dir", str(sidecar), "--output-dir", str(output), "--replicates", "1"]
    assert cli.main(args) == 0
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "identifiability.json", "replicates.csv", "summary.csv",
        "identifiability_summary.md",
    }
    output_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((output / "identifiability.json").read_text(encoding="utf-8"))
    assert output_manifest["input_sidecar_sha256_before"] == output_manifest["input_sidecar_sha256_after"] == before
    assert output_manifest["parent_plan_file_sha256"] == file_sha256(parent)
    assert output_manifest["protocol_sha256"] == file_sha256(cli.PROTOCOL_PATH)
    assert len(output_manifest["code_commit"]) == 40
    assert output_manifest["replicates"] == 1 and output_manifest["replicates_explicitly_changed"] is True
    assert len(result["replicate_rows"]) == 4
    assert cli.render_identifiability_summary(result)
    receipt = sha256((output / "manifest.json").read_bytes()).hexdigest()
    assert cli.main(args) == 2
    assert "never overwrite" in capsys.readouterr().err
    assert sha256((output / "manifest.json").read_bytes()).hexdigest() == receipt


@pytest.mark.parametrize("changed_file", cli.INPUT_FILES)
def test_cli_fails_when_input_sidecar_changes_during_run(synthetic_case, tmp_path, monkeypatch, capsys, changed_file):
    context, payload, manifest, _ = synthetic_case
    sidecar = tmp_path / "shape"
    _write_sidecar(sidecar, payload, manifest)
    monkeypatch.setattr(cli, "load_sensitivity_inputs", lambda *args: context)

    def changed(*args, **kwargs):
        path = sidecar / changed_file
        path.write_bytes(path.read_bytes() + b"\n")
        return {}

    monkeypatch.setattr(cli, "run_shape_identifiability", changed)
    output = tmp_path / "study"
    assert cli.main(["--shape-sidecar-dir", str(sidecar), "--output-dir", str(output)]) == 2
    assert "Input shape sidecar file bytes changed" in capsys.readouterr().err
    assert not output.exists()
