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


def _evaluate_v2(x, y, sigma, fit_mask=None):
    return band.evaluate_record(
        x, y, sigma, fit_mask, protocol_version="v2",
        native_indices=np.arange(x.size), acquisition_grid=x,
    )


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
        SimpleNamespace(record_id=f"{spot}-{index}", spot_id=spot, voltage=float(potential),
                        row_status="included_global")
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
        region=SimpleNamespace(region_id="synthetic", bounds_cm1=(2200.0, 2251.2)), inputs=inputs,
        plan=SimpleNamespace(
            preprocessing_provenance={},
            acquisition_profile=SimpleNamespace(
                region_search=SimpleNamespace(minimum_region_points=6),
            ),
        ),
        records_by_id={
            row.record_id: SimpleNamespace(wavenumbers=x.copy()) for row in identities
        },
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


def test_evaluate_records_excludes_reference_zero_from_potential_and_slopes(tmp_path, monkeypatch):
    _cli_fixture(tmp_path, monkeypatch)
    context = cli.load_sensitivity_inputs("unused", "unused", "nir", "synthetic")
    identity = next(row for row in context.matrices[0].rows if row.voltage == 0.0)
    before = band.evaluate_records(context)
    monkeypatch.setattr(identity, "row_status", "individual_only_non_applied")
    after = band.evaluate_records(context)
    reference = [row for row in after if row["record_id"] == identity.record_id]
    assert reference and all(row["potential_v"] is None for row in reference)
    assert all(row["potential_reason"] == "non_applied_potential" for row in reference)
    assert any(row["potential_v"] == 0.0 for row in after)
    expected = band.slope_rows([
        row for row in before if row["record_id"] != identity.record_id
    ])
    actual = band.slope_rows(after)
    for left, right in zip(actual, expected, strict=True):
        for field in ("ols_slope", "ols_se", "n_ols", "weighted_slope", "weighted_se", "n_wls"):
            assert left[field] == right[field]


def test_v1_synthetic_serialization_matches_before_edit_golden():
    x = np.linspace(2199, 2253, 28)
    rows, records = [], []
    for index, potential in enumerate((-0.5, 0.0, 0.5)):
        values = band.evaluate_record(x, 3 + np.exp(-((x - 2225 - potential) / 3)**2) * 10, 0.1)
        assert values == band.evaluate_record(
            x, 3 + np.exp(-((x - 2225 - potential) / 3)**2) * 10, 0.1, protocol_version="v1",
        )
        rows.extend(values)
        records.extend(
            dict(region_id="synthetic", spot_id="A", record_id=str(index), potential_v=potential, **row)
            for row in values
        )
    serialized = json.dumps(
        dict(records=rows, slopes=band.slope_rows(records)),
        sort_keys=True, indent=2, allow_nan=False,
    ).encode()
    assert sha256(serialized).hexdigest() == "7576915371be63c6d1fa056d79335f237940225bbc82cf4606194ea478a4114d"
    assert band.slope_rows(records) == band.slope_rows(records, protocol_version="v1")


def test_v2_masked_native_sample_withholds_only_its_window():
    x = _native_grid()
    y = _gaussian(x)
    mask = np.ones(x.size, dtype=bool)
    missing = int(np.argmin(abs(x - 2205.0)))
    mask[missing] = False
    y[missing] = np.nan
    rows = _evaluate_v2(x, y, 0.04, mask)
    for background in band.BACKGROUNDS:
        full = _primary(rows, background)
        assert full["support_reason"] == "incomplete_window_support"
        assert full["n_masked_points"] == 1
        assert full["n_points"] == full["n_expected_points"] - 1
        assert missing not in full["native_indices"]
        assert missing in full["expected_native_indices"]
        for name in (*band.OBSERVABLES, *band.FRACTIONS):
            assert full[name] is None
            assert full[f"{name}_reason"] == "incomplete_window_support"
        assert _primary(rows, background, "W_inner")["C"] is not None


def test_v2_missing_sample_bound_to_acquisition_grid_is_refused():
    grid = np.linspace(2199.0, 2253.0, 55)
    native = np.delete(np.arange(grid.size), 25)
    rows = band.evaluate_record(
        grid[native], _gaussian(grid[native]), 0.1, protocol_version="v2",
        native_indices=native, acquisition_grid=grid,
    )
    full = _primary(rows)
    assert full["C_reason"] == "incomplete_window_support"
    assert full["n_missing_points"] == 1
    assert full["n_expected_points"] == 52
    assert full["n_points"] == 51


def test_v2_native_index_gap_is_not_confused_with_nonuniform_spacing():
    x = _native_grid()
    full = _primary(_evaluate_v2(x, _gaussian(x), 0.1))
    assert full["complete_window_support"]
    native = np.arange(x.size)
    native[x.size // 2:] += 1
    grid = np.insert(x, x.size // 2, (x[x.size // 2 - 1] + x[x.size // 2]) / 2)
    gap = _primary(band.evaluate_record(
        x, _gaussian(x), 0.1, protocol_version="v2", native_indices=native, acquisition_grid=grid,
    ))
    assert gap["C_reason"] == "incomplete_window_support"
    assert gap["n_missing_points"] == 1


def test_v2_acquisition_must_cover_nominal_bounds_without_padding():
    x = np.arange(2201.0, 2250.0)
    rows = _evaluate_v2(x, _gaussian(x), 0.1)
    full = _primary(rows)
    assert not full["acquisition_covers_window"]
    assert full["C_reason"] == "incomplete_window_support"
    assert full["sampled_lower_cm1"] == 2201.0
    assert full["sampled_upper_cm1"] == 2249.0
    assert _primary(rows, window="W_inner")["complete_window_support"]


def test_v2_exact_maximum_tie_selects_first_ascending_native_coordinate():
    x = np.linspace(2200.0, 2251.2, 7)
    y = np.asarray([0, 6, 10, 0, 10, 6, 0], dtype=float)
    row = _primary(_evaluate_v2(x, y, 0.1))
    assert row["C_f_0_50_maximum_x_cm1"] == x[2]
    assert row["C_f_0_50_maximum_native_index"] == 2
    assert row["C_f_0_50_maximum_tie_count"] == 2
    assert row["C_f_0_50_maximum_tied"]
    assert row["C_f_0_50_first_native_index"] == 1
    assert row["C_f_0_50_last_native_index"] == 2
    assert row["C_f_0_50_n_points"] == 2
    expected = band.fraction_centroid(x[:3], y[:3], 0.1, 0.5)
    assert row["C_f_0_50"] == expected.value


def test_v2_disconnected_fraction_run_does_not_join_a_lower_peak():
    x = np.linspace(2200.0, 2251.2, 11)
    y = np.asarray([0, 7, 0, 0, 6, 10, 8, 0, 0, 7, 0], dtype=float)
    row = _primary(_evaluate_v2(x, y, 0.1))
    for name in ("C_f_0_25", "C_f_0_50"):
        assert row[f"{name}_first_native_index"] == 4
        assert row[f"{name}_last_native_index"] == 6
        assert row[f"{name}_n_points"] == 3
    native = np.asarray([0, 1, 3, 4])
    direct = band.fraction_centroid(
        np.asarray([0.0, 1.0, 3.0, 4.0]), np.asarray([6.0, 10.0, 8.0, 6.0]),
        0.1, 0.5, native_indices=native,
    )
    assert direct.value == band.centroid(np.asarray([0.0, 1.0]), np.asarray([6.0, 10.0]), 0.1).value


def test_v2_one_point_fraction_run_is_explicitly_refused():
    x = np.linspace(2200.0, 2251.2, 5)
    y = np.asarray([0, 1, 10, 1, 0], dtype=float)
    row = _primary(_evaluate_v2(x, y, 0.1))
    for name in (*band.FRACTIONS, "C_half"):
        assert row[name] is None
        assert row[f"{name}_reason"] == "fewer_than_two_native_points"
        assert row[f"{name}_n_points"] == 1
        assert row[f"{name}_first_native_index"] == row[f"{name}_last_native_index"] == 2


@pytest.mark.parametrize("points", [6, 7, 8, 9, 10])
def test_v2_endpoint_anchor_membership_and_overlap_are_recorded(points):
    x = np.linspace(2200.0, 2251.2, points)
    row = _primary(
        _evaluate_v2(x, _gaussian(x), 0.1), "B_endpoint",
    )
    assert row["endpoint_left_native_indices"] == list(range(5))
    assert row["endpoint_right_native_indices"] == list(range(points - 5, points))
    assert row["endpoint_anchor_overlap"] == (points < 10)
    np.testing.assert_allclose(
        row["endpoint_line_cm1_intensity"],
        [[x[:5].mean(), _gaussian(x)[:5].mean()], [x[-5:].mean(), _gaussian(x)[-5:].mean()]],
    )


@pytest.mark.parametrize("level", [-1.0, 0.0, 1e-200])
def test_v2_nonpositive_area_is_refused_but_tiny_positive_area_is_not_clipped(level):
    x = np.linspace(2200.0, 2251.2, 11)
    row = _primary(_evaluate_v2(x, np.full(x.size, level), 0.0))
    if level <= 0:
        assert row["C"] is None
        assert row["C_reason"] == "non_positive_area"
    else:
        assert row["A"] > 0
        assert row["C"] == pytest.approx((x[0] + x[-1]) / 2)
        assert row["C_se"] == 0
        assert row["C_reason"] is None


def test_v2_signed_centroid_outside_window_is_flagged_not_clipped():
    x = np.asarray([2200.0, 2251.2])
    y = np.asarray([-1.0, 2.0])
    row = _primary(_evaluate_v2(x, y, 0.1))
    assert row["A"] > 0
    assert row["C"] == pytest.approx(2302.4)
    assert row["C_reason"] is None
    assert row["C_flag"] == "centroid_outside_window"
    weights = np.full(2, (x[-1] - x[0]) / 2)
    assert row["C_se"] == pytest.approx(np.linalg.norm(weights * (x - row["C"]) / row["A"] * 0.1))


def test_v2_fraction_boundary_contact_and_half_height_alias():
    x = np.linspace(2200.0, 2251.2, 11)
    y = np.ones(x.size)
    rows = _evaluate_v2(x, y, 0.1)
    full = _primary(rows)
    assert full["C_f_0_25_boundary_contact"]
    assert full["C_f_0_25_left_boundary_contact"]
    assert full["C_f_0_25_right_boundary_contact"]
    assert full["C_f_0_25_first_x_cm1"] == x[0]
    assert full["C_f_0_25_last_x_cm1"] == x[-1]
    for row in rows:
        if row["window"] == "W_full":
            for key in [key for key in row if key == "C_half" or key.startswith("C_half_")]:
                assert row[key] == row[key.replace("C_half", "C_f_0_50", 1)]


def _v2_series():
    x = _native_grid()
    return [
        dict(region_id="synthetic", spot_id="A", record_id=str(index), potential_v=potential, **row)
        for index, potential in enumerate((-0.5, 0.0, 0.5))
        for row in _evaluate_v2(
            x, _gaussian(x, 2225.3 + 1.5 * potential), 0.04,
        )
    ]


@pytest.mark.parametrize("binding", ["none", "grid_only", "indices_only"])
def test_v2_unbound_acquisition_support_withholds_without_changing_v1(binding):
    x = _native_grid()
    y = _gaussian(x)
    options = {}
    if binding == "grid_only":
        options["acquisition_grid"] = x
    elif binding == "indices_only":
        options["native_indices"] = np.arange(x.size)
    rows = band.evaluate_record(x, y, 0.1, protocol_version="v2", **options)
    for row in rows:
        assert row["support_status"] == "unknown"
        assert not row["complete_window_support"]
        assert row["support_reason"] == "acquisition_grid_unbound"
        names = (*band.OBSERVABLES, *(band.FRACTIONS if row["window"] == "W_full" else ()))
        for name in names:
            assert row[name] is row[f"{name}_se"] is None
            assert row[f"{name}_reason"] == "acquisition_grid_unbound"
    v1 = band.evaluate_record(x, y, 0.1)
    assert v1 == band.evaluate_record(x, y, 0.1, protocol_version="v1", **options)
    assert _primary(v1)["C"] is not None
    assert all("support_status" not in row for row in v1)


def test_v2_ols_first_slopes_and_common_record_comparison_preserve_eligibility():
    records = _v2_series()
    inner = next(
        row for row in records if row["record_id"] == "0"
        and row["window"] == "W_inner" and row["background"] == "B_none"
    )
    inner.update(C=None, C_reason="fixture_unavailable")
    primary = next(
        row for row in records if row["record_id"] == "1"
        and row["window"] == "W_full" and row["background"] == "B_none"
    )
    primary["C_se"] = 0.0
    slopes = band.slope_rows(records, protocol_version="v2")
    main = next(
        row for row in slopes if row["window"] == "W_full"
        and row["background"] == "B_none" and row["observable"] == "C"
    )
    assert main["summary_order"] == ["OLS", "WLS"]
    assert main["default_summary"] == "OLS with intercept"
    assert main["n_ols"] == 3 and main["n_wls"] == 2
    assert main["ols_slope"] == pytest.approx(1.5, rel=0.02)
    assert main["wls_excluded_record_ids"] == ["1"]
    assert main["weighted_exclusions"][0]["reason"] == "non_positive_or_non_finite_standard_error"
    assert main["ols_record_ids"] == ["0", "1", "2"]
    assert main["ols_potential_min_v"] == -0.5 and main["ols_potential_max_v"] == 0.5
    assert len(main["ols_residuals"]) == 3
    common = next(
        row for row in band.common_record_comparison_rows(records)
        if row["window"] == "W_inner" and row["background"] == "B_none" and row["observable"] == "C"
    )
    assert common["n_common"] == 2
    assert common["record_ids"] == ["1", "2"]
    assert common["reference_ols"]["record_ids"] == common["descriptor_ols"]["record_ids"]
    assert common["reference_ols"]["se_reason"] == "no_residual_degrees_of_freedom"
    assert common["difference_se"] is None
    assert common["exclusions"][0]["descriptor_reason"] == "fixture_unavailable"
    assert len(common["record_differences"]) == 2
    by_id = {row["record_id"]: row for row in records if row["window"] == "W_inner" and row["background"] == "B_none"}
    for difference in common["record_differences"]:
        assert difference["difference"] == by_id[difference["record_id"]]["C"] - difference["reference_C"]


def test_v2_slope_finite_eligibility_and_condition_specific_peak_failures():
    records = _v2_series()
    row = _primary(records)
    row.update(C=float("nan"), P=None, P_reason="maximum_near_window_edge")
    slopes = band.slope_rows(records, protocol_version="v2")
    primary = next(
        row for row in slopes if row["window"] == "W_full" and row["background"] == "B_none"
        and row["observable"] == "C"
    )
    assert primary["n_ols"] == primary["n_wls"] == 2
    assert primary["ols_exclusions"][0]["reason"] == "non_finite_observable"
    conditions = band.peak_failure_rows(records)
    main = _primary(conditions)
    assert main["failure_numerator"] == 1 and main["failure_denominator"] == 3
    assert main["failures_by_reason"] == {"maximum_near_window_edge": 1}
    assert main["failed_record_ids"] == ["0"]
    assert _primary(conditions, window="W_inner")["failure_numerator"] == 0


@pytest.mark.parametrize("protocol_present", [False, True])
def test_cli_v2_protocol_hashes_fraction_columns_and_common_comparisons(tmp_path, monkeypatch, protocol_present):
    parent, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    protocol = tmp_path / "v2.md"
    if protocol_present:
        protocol.write_bytes(b"synthetic frozen protocol\n")
    monkeypatch.setattr(cli, "V2_PROTOCOL_PATH", protocol)
    before = parent.read_bytes()
    backend = matplotlib.get_backend()
    assert cli.main([*args, "--protocol-version", "v2"]) == 0
    assert parent.read_bytes() == before
    assert matplotlib.get_backend() == backend
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == manifest["schema_version"] == 2
    assert payload["protocol_version"] == manifest["protocol_version"] == "v2"
    expected_hash = sha256(protocol.read_bytes()).hexdigest() if protocol_present else "pending"
    assert payload["protocol_sha256"] == manifest["protocol_sha256"] == expected_hash
    assert manifest["decision_sha256"] == sha256(cli.DECISION_PATH.read_bytes()).hexdigest()
    assert payload["protocol_path"] == str(protocol)
    assert payload["common_record_comparison"] and len(payload["peak_failures"]) == 4
    assert len(payload["slopes"]) == 2 * 22
    assert all(row["summary_order"] == ["OLS", "WLS"] for row in payload["slopes"])
    assert all(row["comparison_label"] == "different quantity" for row in payload["comparison"])
    header = (output / "records.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"C_f_0_25", "C_f_0_50", "C_f_0_75", "native_indices", "endpoint_anchor_overlap"} <= set(header)
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "band_observables.json", "records.csv", "slopes.csv",
        "comparison.csv", "band_observables.png", "band_observables_inner_endpoint.png",
        "band_observables_summary.md",
    }
    for name in ("band_observables.png", "band_observables_inner_endpoint.png"):
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    json.dumps(payload, allow_nan=False)


def test_cli_v2_mask_policy_binds_plan_grid_indices_mask_and_withholding(tmp_path, monkeypatch):
    parent, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    context = cli.load_sensitivity_inputs("unused", "unused", "nir", "synthetic")
    grid = _native_grid()
    native = np.delete(np.arange(grid.size), 25)
    x = grid[native]
    mask = np.ones(x.size, dtype=bool)
    mask[10] = False
    y = _gaussian(x)
    y[15] = np.nan
    context.inputs.x_values = (x, *context.inputs.x_values[1:])
    context.inputs.corrected_y_values = (y, *context.inputs.corrected_y_values[1:])
    context.inputs.fit_masks = (mask, *context.inputs.fit_masks[1:])
    context.inputs.sigma_values = (np.full(x.size, 0.04), *context.inputs.sigma_values[1:])
    context.plan.acquisition_profile.region_search.minimum_region_points = 9
    before = parent.read_bytes()
    assert cli.main([*args, "--protocol-version", "v2"]) == 0
    assert parent.read_bytes() == before
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    policy = payload["mask_policy"]
    assert policy == manifest["mask_policy"]
    assert policy["mask_policy_id"] == "staged_region_inclusive_bounds_min_points"
    assert policy["mask_policy_version"] == 1
    assert policy["parent_plan_mask_policy"] == "absent_as_explicit_serialized_field"
    assert policy["mask_parameters"] == {
        "region_id": "synthetic", "region_bounds_cm1": [2200.0, 2251.2],
        "minimum_region_points": 9,
        "minimum_region_points_source": "$.acquisition_profile.region_search.minimum_region_points",
    }
    generator_hash = sha256((Path(cli.__file__).parent / "pipeline.py").read_bytes()).hexdigest()
    assert policy["mask_generator_code_sha256"] == generator_hash
    assert policy["mask_generator"] == {
        "module": "sers_core.pipeline", "function": "_build_staged_region_input",
        "rule_source_commit": "6bc1cb1", "code_sha256": generator_hash,
    }
    assert len(policy["records"]) == len(context.inputs.record_ids)
    receipt = policy["records"][0]
    assert receipt["record_id"] == context.inputs.record_ids[0]
    expected_hashes = {
        "acquisition_grid_sha256": sha256(np.asarray(grid, dtype="<f8").tobytes()).hexdigest(),
        "native_indices_sha256": sha256(np.asarray(native, dtype="<i8").tobytes()).hexdigest(),
        "active_mask_sha256": sha256(np.asarray(mask, dtype="u1").tobytes()).hexdigest(),
    }
    assert {key: receipt[key] for key in expected_hashes} == expected_hashes
    assert receipt["masked_indices"] == [10]
    assert receipt["missing_indices"] == [15, 25]
    assert receipt["support_status"] == {"W_full": "incomplete", "W_inner": "complete"}
    assert receipt["withholding_reasons"]
    assert all(
        reason["window"] == "W_full" and reason["reason"] == "incomplete_window_support"
        for reason in receipt["withholding_reasons"]
    )
    record_rows = [row for row in payload["records"] if row["record_id"] == receipt["record_id"]]
    for row in record_rows:
        assert {key: row[key] for key in expected_hashes} == expected_hashes
    assert all(
        row["masked_indices"] == [10] and row["missing_indices"] == [15, 25]
        for row in record_rows if row["window"] == "W_full"
    )
    assert all(
        not row["masked_indices"] and not row["missing_indices"]
        for row in record_rows if row["window"] == "W_inner"
    )
    assert all(not row["withholding_reasons"] for row in policy["records"][1:])
    json.dumps(payload, allow_nan=False)


def test_cli_v2_unbound_loader_records_publish_unknown_support(tmp_path, monkeypatch):
    _, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    context = cli.load_sensitivity_inputs("unused", "unused", "nir", "synthetic")
    context.records_by_id.clear()
    assert cli.main([*args, "--protocol-version", "v2"]) == 0
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    assert all(row["C_reason"] == "acquisition_grid_unbound" for row in payload["records"])
    for receipt in payload["mask_policy"]["records"]:
        assert receipt["acquisition_grid_sha256"] is receipt["native_indices_sha256"] is None
        assert receipt["support_status"] == {"W_full": "unknown", "W_inner": "unknown"}
        assert all(reason["reason"] == "acquisition_grid_unbound" for reason in receipt["withholding_reasons"])


def test_cli_explicit_v1_is_byte_identical_to_default(tmp_path, monkeypatch):
    _, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    assert cli.main(args) == 0
    explicit = tmp_path / "explicit-v1"
    explicit_args = list(args)
    explicit_args[explicit_args.index("--output-dir") + 1] = str(explicit)
    assert cli.main([*explicit_args, "--protocol-version", "v1"]) == 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == {
        path.name: path.read_bytes() for path in explicit.iterdir()
    }


def _evaluate_v2_1(x, y, sigma, fit_mask=None):
    return band.evaluate_record(
        x, y, sigma, fit_mask, protocol_version="v2.1",
        native_indices=np.arange(x.size), acquisition_grid=x,
    )


@pytest.mark.parametrize("background", band.BACKGROUNDS)
def test_v2_1_symmetric_gaussian_second_moment_equals_sigma_squared(background):
    x = np.linspace(2199.0, 2253.0, 541)
    width = 2.2
    row = _primary(_evaluate_v2_1(x, _gaussian(x, 2225.6, width), 0.0), background)
    assert row["M2_signed"] == pytest.approx(width**2, rel=1e-6)
    assert row["M2_signed_se"] == 0.0
    assert row["M2_signed_reason"] is None
    assert not row["negative_M2_flag"]


def test_v2_1_negative_signed_second_moment_is_flagged_not_converted():
    x = np.linspace(2200.0, 2251.2, 11)
    y = np.full(x.size, -0.4)
    y[5] = 10.0
    row = _primary(_evaluate_v2_1(x, y, 0.1))
    expected = np.trapezoid((x - row["C"])**2 * y, x) / np.trapezoid(y, x)
    assert row["A"] > 0
    assert row["M2_signed"] == pytest.approx(expected)
    assert row["M2_signed"] < 0 and row["negative_M2_flag"]
    assert row["M2_signed_reason"] is None
    assert row["M2_signed_se"] > 0


@pytest.mark.parametrize("background", band.BACKGROUNDS)
def test_v2_1_moment_refuses_when_area_refuses(background):
    x = _native_grid()
    mask = np.ones(x.size, dtype=bool)
    mask[np.argmin(abs(x - 2205.0))] = False
    row = _primary(_evaluate_v2_1(x, _gaussian(x), 0.04, mask), background)
    assert row["A"] is row["C"] is row["M2_signed"] is row["M2_signed_se"] is None
    assert row["M2_signed_reason"] == row["A_reason"] == "incomplete_window_support"
    assert not row["negative_M2_flag"]


@pytest.mark.parametrize("binding", ["none", "grid_only", "indices_only"])
def test_v2_1_unbound_support_withholds_supplementary_descriptors(binding):
    x = _native_grid()
    options = {}
    if binding == "grid_only":
        options["acquisition_grid"] = x
    elif binding == "indices_only":
        options["native_indices"] = np.arange(x.size)
    rows = band.evaluate_record(x, _gaussian(x), 0.04, protocol_version="v2.1", **options)
    for row in rows:
        for name in band.supplementary_observables(row["window"], row["background"]):
            assert row[name] is row[f"{name}_se"] is None
            assert row[f"{name}_reason"] == "acquisition_grid_unbound"


def test_v2_1_moment_refuses_with_centroid_and_endpoint_reasons():
    x = np.linspace(2200.0, 2251.2, 11)
    row = _primary(_evaluate_v2_1(x, -np.ones(x.size), 0.1))
    assert row["A"] < 0
    assert row["M2_signed"] is row["M2_signed_se"] is None
    assert row["M2_signed_reason"] == row["C_reason"] == "non_positive_area"
    row = _primary(_evaluate_v2_1(x[[0, -1]], np.ones(2), 0.1), "B_endpoint")
    assert row["M2_signed"] is row["M2_signed_se"] is None
    assert row["M2_signed_reason"] == row["A_reason"] == "endpoint_requires_five_native_points"


def test_v2_1_core_ratio_known_native_split_and_reporting_grid():
    x = np.asarray([2199.0, 2200.0, 2210.0, 2220.0, 2241.0, 2251.2, 2252.0])
    rows = _evaluate_v2_1(x, np.full(x.size, 2.0), 0.1)
    full, inner = _primary(rows), _primary(rows, window="W_inner")
    assert full["R_core"] == pytest.approx(31.0 / 51.2)
    assert full["R_core"] == inner["A"] / full["A"]
    assert full["R_core_reason"] is None
    assert not full["ratio_outside_unit_interval_flag"]
    for row in rows:
        assert ("M2_signed" in row) == (row["window"] == "W_full")
        assert ("R_core" in row) == (row["window"] == "W_full" and row["background"] == "B_none")


@pytest.mark.parametrize("outside", ["below_zero", "above_one"])
def test_v2_1_signed_core_ratio_outside_unit_interval_is_not_clipped(outside):
    x = np.linspace(2199.0, 2253.0, 541)
    inner = (x >= 2210.0) & (x <= 2241.0)
    y = np.where(inner, -1.0, 4.0) if outside == "below_zero" else np.where(inner, 4.0, -1.0)
    rows = _evaluate_v2_1(x, y, 0.1)
    full = _primary(rows)
    assert full["R_core"] == _primary(rows, window="W_inner")["A"] / full["A"]
    assert full["R_core"] < 0 if outside == "below_zero" else full["R_core"] > 1
    assert full["ratio_outside_unit_interval_flag"]
    assert full["R_core_reason"] is None


@pytest.mark.parametrize("masked_x", [2205.0, 2220.0])
def test_v2_1_core_ratio_refuses_if_either_area_is_unavailable(masked_x):
    x = _native_grid()
    mask = np.ones(x.size, dtype=bool)
    mask[np.argmin(abs(x - masked_x))] = False
    rows = _evaluate_v2_1(x, _gaussian(x), 0.04, mask)
    full = _primary(rows)
    assert full["R_core"] is full["R_core_se"] is None
    assert full["R_core_reason"] == "incomplete_window_support"
    inner = _primary(rows, window="W_inner")
    assert (inner["A"] is None) == (masked_x == 2220.0)


def test_v2_1_core_ratio_refuses_nonpositive_full_area_and_too_few_inner_points():
    x = np.linspace(2200.0, 2251.2, 11)
    row = _primary(_evaluate_v2_1(x, -np.ones(x.size), 0.1))
    assert row["R_core"] is row["R_core_se"] is None
    assert row["R_core_reason"] == "non_positive_area"
    x = np.asarray([2200.0, 2225.0, 2251.2])
    row = _primary(_evaluate_v2_1(x, np.ones(x.size), 0.1))
    assert row["R_core"] is row["R_core_se"] is None
    assert row["R_core_reason"] == "fewer_than_two_native_points"


def test_v2_1_correlated_core_ratio_se_matches_4000_seeded_draws():
    x = _native_grid()
    y = _gaussian(x, width=10.0)
    sigma = 0.4 * (1.0 + 0.2 * np.sin(np.arange(x.size)))
    rows = _evaluate_v2_1(x, y, sigma)
    full, inner_row = _primary(rows), _primary(rows, window="W_inner")
    rng = np.random.default_rng(20261014)
    draws = y + rng.normal(size=(4000, x.size)) * sigma
    full_mask = (x >= 2200.0) & (x <= 2251.2)
    inner_mask = (x >= 2210.0) & (x <= 2241.0)
    ratios = (
        np.trapezoid(draws[:, inner_mask], x[inner_mask], axis=1)
        / np.trapezoid(draws[:, full_mask], x[full_mask], axis=1)
    )
    assert np.std(ratios, ddof=1) == pytest.approx(full["R_core_se"], rel=0.10)
    independent_se = np.hypot(
        inner_row["A_se"] / full["A"],
        inner_row["A"] * full["A_se"] / full["A"]**2,
    )
    assert independent_se > 1.3 * full["R_core_se"]


@pytest.mark.parametrize("background", band.BACKGROUNDS)
def test_v2_1_second_moment_se_includes_endpoint_transform(background):
    x = np.arange(2200.0, 2251.2, 0.4)
    y = _gaussian(x)
    sigma = 0.04 * (1.0 + 0.2 * np.sin(np.arange(x.size)))
    transform = None
    if background == "B_endpoint":
        y, transform = band.endpoint_background(x, y)
    predicted = band.signed_second_moment(x, y, sigma, noise_transform=transform)
    rng = np.random.default_rng(20261014)
    noise = rng.normal(size=(4000, x.size)) * sigma
    if transform is not None:
        noise = noise @ transform.T
    draws = y + noise
    areas = np.trapezoid(draws, x, axis=1)
    centers = x[0] + np.trapezoid((x - x[0]) * draws, x, axis=1) / areas
    moments = np.trapezoid((x - centers[:, None])**2 * draws, x, axis=1) / areas
    assert np.std(moments, ddof=1) == pytest.approx(predicted.se, rel=0.10)


def test_v2_serialization_is_byte_identical_to_pre_v2_1_fixture():
    records = _v2_series()
    payload = {
        "records": records, "slopes": band.slope_rows(records, protocol_version="v2"),
        "common": band.common_record_comparison_rows(records),
        "peak": band.peak_failure_rows(records),
    }
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode()
    assert sha256(serialized).hexdigest() == "ab9249a2e080686a89fa420997d5ed258e5874bb831a3d8a4dc25e20d59a7aad"


def test_v2_1_preserves_all_v2_record_fields_and_existing_summaries():
    x = _native_grid()
    old_records, new_records = [], []
    for index, potential in enumerate((-0.5, 0.0, 0.5)):
        y = _gaussian(x, 2225.3 + 1.5 * potential)
        old, new = _evaluate_v2(x, y, 0.04), _evaluate_v2_1(x, y, 0.04)
        for before, after in zip(old, new, strict=True):
            assert after["protocol_version"] == "v2.1"
            assert {key: after[key] for key in before if key != "protocol_version"} == {
                key: value for key, value in before.items() if key != "protocol_version"
            }
            metadata = dict(region_id="synthetic", spot_id="A", record_id=str(index), potential_v=potential)
            old_records.append(dict(**metadata, **before))
            new_records.append(dict(**metadata, **after))
    new_slopes = band.slope_rows(new_records, protocol_version="v2.1")
    assert [row for row in new_slopes if row["observable"] not in ("M2_signed", "R_core")] == (
        band.slope_rows(old_records, protocol_version="v2")
    )
    comparisons = band.common_record_comparison_rows(new_records, protocol_version="v2.1")
    assert [row for row in comparisons if row["observable"] not in ("M2_signed", "R_core")] == (
        band.common_record_comparison_rows(old_records)
    )
    supplementary = [row for row in new_slopes if row["observable"] in ("M2_signed", "R_core")]
    assert len(supplementary) == 3
    for row in supplementary:
        assert row["summary_order"] == ["OLS", "WLS"]
        assert row["n_ols"] == row["n_wls"] == 3
        assert row["ols_slope"] is not None and row["weighted_slope"] is not None
        assert row["units"] == ("(cm-1)^2 / V" if row["observable"] == "M2_signed" else "1 / V")
    supplementary_common = [
        row for row in comparisons if row["observable"] in ("M2_signed", "R_core")
    ]
    assert len(supplementary_common) == 3
    for row in supplementary_common:
        assert row["n_common"] == 3
        assert row["reference_ols"]["record_ids"] == row["descriptor_ols"]["record_ids"]
        assert row["slope_difference"] is None
        assert row["difference_reason"] == "dimensionally_incompatible_descriptors"
        assert all(difference["difference"] is None for difference in row["record_differences"])


def test_cli_v2_1_binds_frozen_protocol_and_reports_all_supplementary_values(tmp_path, monkeypatch):
    parent, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    before = parent.read_bytes()
    assert cli.main([*args, "--protocol-version", "v2.1"]) == 0
    assert parent.read_bytes() == before
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert payload["protocol_version"] == manifest["protocol_version"] == "v2.1"
    assert payload["protocol_path"] == manifest["protocol_path"] == str(cli.V2_1_PROTOCOL_PATH)
    assert payload["protocol_sha256"] == manifest["protocol_sha256"] == (
        sha256(cli.V2_1_PROTOCOL_PATH.read_bytes()).hexdigest()
    )
    assert payload["base_protocol_sha256"] == manifest["base_protocol_sha256"] == (
        sha256(cli.V2_PROTOCOL_PATH.read_bytes()).hexdigest()
    )
    assert len(payload["slopes"]) == 2 * 25
    assert len(payload["supplementary_descriptors"]) == 3
    assert payload["supplementary_descriptors"] == manifest["supplementary_descriptors"]
    assert payload["supplementary_4ab_status"] == "post-hoc exploratory"
    assert all(row["summary_order"] == ["OLS", "WLS"] for row in payload["slopes"])
    header = (output / "records.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"M2_signed", "M2_signed_se", "negative_M2_flag", "R_core", "R_core_se",
            "ratio_outside_unit_interval_flag"} <= set(header)
    assert (output / "band_observables_supplementary.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    json.dumps(payload, allow_nan=False)


def test_cli_v2_1_unavailable_support_keeps_new_withholding_reasons(tmp_path, monkeypatch):
    _, _, output, args = _cli_fixture(tmp_path, monkeypatch)
    context = cli.load_sensitivity_inputs("unused", "unused", "nir", "synthetic")
    context.records_by_id.clear()
    assert cli.main([*args, "--protocol-version", "v2.1"]) == 0
    payload = json.loads((output / "band_observables.json").read_text(encoding="utf-8"))
    for receipt in payload["mask_policy"]["records"]:
        supplementary = [
            row for row in receipt["withholding_reasons"] if row["observable"] in ("M2_signed", "R_core")
        ]
        assert len(supplementary) == 3
        assert all(row["reason"] == "acquisition_grid_unbound" for row in supplementary)
