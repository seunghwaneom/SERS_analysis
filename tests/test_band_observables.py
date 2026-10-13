from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import matplotlib
import numpy as np
import pytest

from sers_core.background_sensitivity import SensitivityInputs
import sers_core.band_observables as band
import sers_core.band_observables_cli as cli


def _native_grid() -> np.ndarray:
    x = np.arange(2199.97, 2252.0, 0.13)
    return x + 0.005 * np.sin(np.arange(x.size) * 0.8)


def _gaussian(x: np.ndarray, center: float = 2225.3, width: float = 2.2) -> np.ndarray:
    return 100.0 * np.exp(-0.5 * ((x - center) / width)**2)


def _primary(rows, background="B_none", window="W_full"):
    return next(row for row in rows if row["background"] == background and row["window"] == window)


def test_gaussian_on_nonsymmetric_native_grid():
    x = _native_grid()
    result = _primary(band.evaluate_record(x, _gaussian(x), 0.0))
    assert result["C"] == pytest.approx(2225.3, abs=0.05)
    assert result["P"] == pytest.approx(2225.3, abs=0.02)
    assert result["A_se"] == result["C_se"] == result["P_se"] == 0.0
    assert result["C_reason"] is result["P_reason"] is None


@pytest.mark.parametrize("noise_sigma", [0.0, 0.04])
def test_seven_moving_gaussians_have_centroid_and_peak_slopes(noise_sigma):
    x = _native_grid()
    records = []
    for index, potential in enumerate(np.linspace(-0.6, 0.6, 7)):
        records.extend(
            {
                "region_id": "synthetic", "spot_id": "A", "record_id": str(index),
                "potential_v": float(potential), **row,
            }
            for row in band.evaluate_record(x, _gaussian(x, 2225.3 + 1.5 * potential), noise_sigma)
        )
    slopes = [
        row for row in band.slope_rows(records)
        if row["window"] == "W_full" and row["background"] == "B_none"
        and row["observable"] in ("C", "P")
    ]
    assert len(slopes) == 2
    for row in slopes:
        assert row["ols_slope"] == pytest.approx(1.5, rel=0.02)
        if noise_sigma:
            assert row["weighted_slope"] == pytest.approx(1.5, rel=0.02)
            assert row["weighted_se"] > 0
        else:
            assert row["weighted_slope"] is None
            assert row["weighted_reason"] == "fewer_than_two_records"
            assert row["n_wls"] == 0
            assert row["n_ols"] == 7


def test_endpoint_removes_linear_background_without_native_resampling():
    x = _native_grid()
    y = _gaussian(x) + 25.0 + 0.8 * (x - 2200.0)
    rows = band.evaluate_record(x, y, 0.04)
    assert abs(_primary(rows)["C"] - 2225.3) > 0.1
    assert _primary(rows, "B_endpoint")["C"] == pytest.approx(2225.3, abs=0.1)
    selected = (x >= 2200.0) & (x <= 2251.2)
    xx, yy = x[selected], y[selected]
    corrected, transform = band.endpoint_background(xx, yy)
    line_fraction = (xx - xx[:5].mean()) / (xx[-5:].mean() - xx[:5].mean())
    direct = yy - (yy[:5].mean() + line_fraction * (yy[-5:].mean() - yy[:5].mean()))
    np.testing.assert_allclose(corrected, direct, atol=1e-12)
    np.testing.assert_allclose(transform @ yy, corrected, atol=1e-12)


@pytest.mark.parametrize("background", ["B_none", "B_endpoint"])
def test_seeded_monte_carlo_matches_propagated_area_centroid_peak_se(background):
    x = np.arange(2200.03, 2251.2, 0.4)
    y = _gaussian(x)
    sigma = 0.04 * (1.0 + 0.2 * np.sin(np.arange(x.size)))
    transform = None
    if background == "B_endpoint":
        y, transform = band.endpoint_background(x, y)
    functions = (band.band_area, band.centroid, band.parabola_peak)
    predictions = [function(x, y, sigma, noise_transform=transform) for function in functions]
    rng = np.random.default_rng(20261013)
    noise = rng.normal(size=(2000, x.size)) * sigma
    if transform is not None:
        noise = noise @ transform.T
    samples = np.empty((2000, 3))
    for index, draw in enumerate(noise):
        for column, function in enumerate(functions):
            result = function(x, y + draw, sigma, noise_transform=transform)
            assert result.value is not None
            samples[index, column] = result.value
    for column, prediction in enumerate(predictions):
        assert prediction.se is not None and prediction.se > 0
        assert np.std(samples[:, column], ddof=1) == pytest.approx(prediction.se, rel=0.10)


def test_non_evaluable_centroid_and_peak_keep_reasons():
    x = np.linspace(2200.0, 2251.2, 21)
    negative = band.centroid(x, -np.ones(x.size), 0.1)
    assert negative.value is negative.se is None
    assert negative.reason == "non_positive_area"
    edge = band.parabola_peak(x, np.arange(x.size, dtype=float), 0.1)
    assert edge.value is edge.se is None
    assert edge.reason == "maximum_near_window_edge"
    assert band.band_area(x[:1], np.ones(1), 0.0).reason == "fewer_than_two_native_points"
    assert band.half_height_centroid(x, -np.ones(x.size), 0.1).reason == "non_positive_maximum"
    rows = band.evaluate_record(x[:3], np.ones(3), 0.1)
    assert _primary(rows, "B_endpoint")["C_reason"] == "endpoint_requires_five_native_points"


def test_half_height_centroid_uses_only_the_contiguous_run():
    x = np.arange(11.0)
    y = np.asarray([0, 7, 0, 0, 6, 10, 8, 0, 0, 7, 0], dtype=float)
    sigma = np.full(x.size, 0.1)
    half = band.half_height_centroid(x, y, sigma)
    expected = band.centroid(x[4:7], y[4:7], sigma[4:7])
    assert half == expected


def test_native_mask_excludes_values_and_no_boundary_points_are_interpolated():
    x = _native_grid()
    y = _gaussian(x)
    mask = np.arange(x.size) % 3 != 0
    y[~mask] = np.nan
    rows = band.evaluate_record(x, y, 0.04, mask)
    selected = mask & (x >= 2200.0) & (x <= 2251.2)
    direct = band.centroid(x[selected], y[selected], 0.04)
    primary = _primary(rows)
    assert primary["n_points"] == np.count_nonzero(selected)
    assert primary["C"] == direct.value
    assert primary["C_se"] == direct.se


def test_slope_standard_errors_and_degenerate_inputs():
    potential = np.asarray([-1.0, 0.0, 1.0])
    values = np.asarray([0.0, 1.0, 3.0])
    errors = np.asarray([0.1, 0.2, 0.3])
    design = np.column_stack((np.ones(3), potential))
    weights = np.diag(1.0 / errors**2)
    covariance = np.linalg.inv(design.T @ weights @ design)
    expected = covariance @ design.T @ weights @ values
    result = band.linear_slope(potential, values, errors)
    assert result.value == pytest.approx(expected[1])
    assert result.se == pytest.approx(np.sqrt(covariance[1, 1]))
    ols = band.linear_slope(potential, values)
    assert ols.value == pytest.approx(1.5)
    assert ols.se == pytest.approx(np.sqrt(1.0 / 12.0))
    two = band.linear_slope(potential[:2], values[:2])
    assert two.value == pytest.approx(1.0)
    assert two.se is None and two.se_reason == "no_residual_degrees_of_freedom"
    assert band.linear_slope(np.zeros(3), values).reason == "no_potential_span"
    assert band.linear_slope(potential, values, np.zeros(3)).value is None


def _cli_fixture(tmp_path: Path, monkeypatch):
    parent = tmp_path / "plan.json"
    parent.write_bytes(b'{"synthetic_parent":true}\n')
    sidecar = tmp_path / "shape"
    sidecar.mkdir()
    shape_slopes = [
        {
            "region_id": "synthetic", "spot_id": spot, "component_count": count,
            "component_index": 0, "family": family, "variant": variant,
            "shared_slope_cm1_per_v": 3.5, "variant_slope_cm1_per_v": -1.4,
            "reason": None, "status": "ok",
        }
        for spot in ("A", "B") for count in (1, 2)
        for family, variant in (
            ("pseudo_voigt", "width_free"), ("asymmetric_pseudo_voigt", "width_free"),
            ("asymmetric_pseudo_voigt", "asymmetry_free"),
        )
    ]
    (sidecar / "shape_sensitivity.json").write_text(
        json.dumps({"slopes": shape_slopes}, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    x = _native_grid()
    identities = [
        SimpleNamespace(record_id=f"{spot}-{index}", spot_id=spot, voltage=float(potential))
        for spot in ("B", "A")
        for index, potential in reversed(list(enumerate(np.linspace(-0.6, 0.6, 7))))
    ]
    inputs = SimpleNamespace(
        record_ids=tuple(row.record_id for row in identities),
        x_values=tuple(x.copy() for _ in identities),
        corrected_y_values=tuple(_gaussian(x, 2225.3 + 1.5 * row.voltage) for row in identities),
        sigma_values=tuple(np.full(x.size, 0.04) for _ in identities),
        fit_masks=tuple(np.ones(x.size, dtype=bool) for _ in identities),
    )
    context = cast(SensitivityInputs, SimpleNamespace(
        parent_plan_file_sha256=sha256(parent.read_bytes()).hexdigest(),
        region=SimpleNamespace(region_id="synthetic"), inputs=inputs,
        matrices=(SimpleNamespace(rows=identities),),
    ))
    monkeypatch.setattr(cli, "load_sensitivity_inputs", lambda *args: context)
    output = tmp_path / "report"
    args = [
        "--analysis-plan", str(parent), "--base-dir", str(tmp_path),
        "--analysis-type", "nir", "--region-id", "synthetic",
        "--shape-sidecar-dir", str(sidecar), "--output-dir", str(output),
    ]
    return parent, sidecar, output, args


def test_cli_writes_finite_guarded_report_and_refuses_nonempty_output(tmp_path, monkeypatch):
    parent, sidecar, output, args = _cli_fixture(tmp_path, monkeypatch)
    before = parent.read_bytes()
    backend = matplotlib.get_backend()
    assert cli.main(args) == 0
    assert matplotlib.get_backend() == backend
    assert parent.read_bytes() == before
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "band_observables.json", "records.csv", "slopes.csv",
        "comparison.csv", "band_observables.png", "band_observables_inner_endpoint.png",
        "band_observables_summary.md",
    }
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parent_plan_sha256_before"] == manifest["parent_plan_sha256_after"] == sha256(before).hexdigest()
    assert manifest["protocol_sha256"] == sha256(cli.PROTOCOL_PATH.read_bytes()).hexdigest()
    assert manifest["shape_sidecar_json_sha256"] == sha256((sidecar / "shape_sensitivity.json").read_bytes()).hexdigest()
    assert len(manifest["code_commit"]) == 40
    assert set(manifest["library_versions"]) == {"python", "numpy", "scipy", "pybaselines", "matplotlib"}
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    json.dumps(payload, allow_nan=False)
    assert len(payload["records"]) == 14 * 4
    assert len(payload["slopes"]) == 2 * 16
    assert len(payload["comparison"]) == 2 * 4 * 3
    assert all(row["comparison_label"] == "different quantity" for row in payload["comparison"])
    assert all(row["component_count"] == 1 for row in payload["comparison"])
    assert all(row["shape_shared_center_slope_cm1_per_v"] == 3.5 for row in payload["comparison"])
    keys = [(row["spot_id"], row["potential_v"]) for row in payload["records"]]
    assert keys == sorted(keys)
    for figure_name in ("band_observables.png", "band_observables_inner_endpoint.png"):
        assert (output / figure_name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    receipts = {path.name: path.read_bytes() for path in output.iterdir()}
    assert cli.main(args) == 2
    assert {path.name: path.read_bytes() for path in output.iterdir()} == receipts


def test_cli_accepts_empty_output_directory(tmp_path, monkeypatch):
    _, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    output.mkdir()
    assert cli.main(args) == 0


def test_cli_parent_change_during_evaluation_fails_without_publication(tmp_path, monkeypatch, capsys):
    parent, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    original = cli.evaluate_records

    def changed(context):
        rows = original(context)
        parent.write_bytes(parent.read_bytes() + b"\n")
        return rows

    monkeypatch.setattr(cli, "evaluate_records", changed)
    assert cli.main(args) == 2
    assert "Parent analysis plan bytes changed" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".band-observables-*"))


def test_cli_parent_change_during_rendering_fails_without_publication(tmp_path, monkeypatch):
    parent, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    original = cli.write_figure

    def changed(path, records):
        original(path, records)
        parent.write_bytes(parent.read_bytes() + b"\n")

    monkeypatch.setattr(cli, "write_figure", changed)
    assert cli.main(args) == 2
    assert not output.exists()


def test_comparison_keeps_missing_shape_values_unavailable(tmp_path, monkeypatch):
    _, _, _, _ = _cli_fixture(tmp_path, monkeypatch)
    context = cli.load_sensitivity_inputs("unused", "unused", "nir", "synthetic")
    slopes = band.slope_rows(band.evaluate_records(context))
    rows = band.comparison_rows(slopes, {"slopes": []})
    assert len(rows) == 24
    assert all(row["shape_shared_center_slope_cm1_per_v"] is None for row in rows)
    assert all(row["shape_shared_reason"] == "missing_shape_sidecar_row" for row in rows)
