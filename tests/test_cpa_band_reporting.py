from __future__ import annotations

import csv
import json
from concurrent.futures import CancelledError
from hashlib import sha256

import numpy as np
import pytest

from sers_core.cpa_band import BandModelFit, CPABandResult, CPABandSettings
from sers_core.cpa_band_reporting import save_cpa_band_report
from sers_core.types import ModelChoice


PRIMARY_MODELS = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
    ModelChoice("pseudo_voigt", 2),
    ModelChoice("asymmetric_pseudo_voigt", 2),
    ModelChoice("pseudo_voigt", 3),
)


def _fit(choice: ModelChoice, offset: float = 0.0, flags: tuple[str, ...] = ()) -> BandModelFit:
    x = np.linspace(1930.0, 2100.0, 12)
    baseline = 100.0 + 0.04 * (x - 2010.0)
    centers = tuple(1980.0 + 18.0 * index + offset for index in range(choice.component_count))
    fwhm = tuple(22.0 + index for index in range(choice.component_count))
    heights = tuple(10.0 + index for index in range(choice.component_count))
    components = np.vstack([
        height * np.exp(-0.5 * ((x - center) / (width / 2.355)) ** 2)
        for height, center, width in zip(heights, centers, fwhm)
    ])
    fitted = baseline + components.sum(axis=0)
    raw = fitted + np.linspace(-0.2, 0.2, x.size)
    block = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
    parameters = np.zeros((choice.component_count, block), dtype=float)
    for index, (height, center, width) in enumerate(zip(heights, centers, fwhm)):
        parameters[index, :4] = (height, center, width / 2.355, 0.45)
        if block == 5:
            parameters[index, 4] = -0.1
    return BandModelFit(
        choice=choice,
        bounds_cm1=(1930.0, 2100.0),
        baseline_degree=1,
        success=True,
        flags=flags,
        n_points=x.size,
        n_parameters=choice.component_count * block + 3,
        successful_starts=5,
        near_best_starts=3,
        rmse_counts=0.1 + offset,
        aicc=100.0 + offset,
        bic=105.0 + offset,
        residual_lag1=0.12,
        noise_sigma_counts=0.3,
        jacobian_condition=12.0,
        centers_cm1=centers,
        fwhm_cm1=fwhm,
        heights_counts=heights,
        center_standard_errors_cm1=tuple(0.2 + index * 0.01 for index in range(choice.component_count)),
        center_start_spans_cm1=tuple(0.4 + index * 0.01 for index in range(choice.component_count)),
        component_areas=tuple(float(np.trapezoid(row, x)) for row in components),
        band_area=float(np.trapezoid(components.sum(axis=0), x)),
        band_centroid_cm1=float(np.average(x, weights=np.maximum(components.sum(axis=0), 1e-12))),
        parameters=parameters,
        baseline_coefficients=np.array([100.0, 4.0]),
        x=x,
        raw_y=raw,
        baseline=baseline,
        components=components,
        fitted_y=fitted,
    )


def _result() -> CPABandResult:
    fits = tuple(_fit(choice, index) for index, choice in enumerate(PRIMARY_MODELS))
    sensitivity_fit = _fit(PRIMARY_MODELS[-1], 0.25, ("multiple_start_instability",))
    return CPABandResult(
        filepath=r"D:\raw\<unsafe>&</script>.txt",
        metal="Au<script>",
        spot="A & B",
        voltage=0.0,
        settings=CPABandSettings(check_sensitivity=True),
        input_sha256="a" * 64,
        fits=fits,
        sensitivity_fits=(sensitivity_fit,),
        center_drifts_cm1={"pseudo_voigt/3": (0.4, 0.5, 0.6)},
        status="review_required",
        preferred_model=None,
        notes=("Empirical <component> & conditional local errors.",),
        voltage_label="OCV <unsafe>",
        is_voltage_applied=False,
    )


def test_report_escapes_embedded_payload_and_exports_manifest(tmp_path):
    index = save_cpa_band_report([_result()], tmp_path)

    html_text = index.read_text(encoding="utf-8")
    assert "\\u003cunsafe\\u003e" in html_text
    assert "</script>.txt" not in html_text
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["record_count"] == 1
    assert manifest["metrics"]["status_counts"] == {"review_required": 1}
    assert manifest["records"][0]["voltage_label"] == "OCV <unsafe>"
    fit_window_hash = manifest["records"][0]["fit_window_array_sha256"]
    expected_x_hash = sha256(_result().fits[0].x.astype("<f8").tobytes()).hexdigest()
    assert fit_window_hash["x"] == expected_x_hash
    assert fit_window_hash["input_native_spectrum"] == "a" * 64
    assert {asset["path"] for asset in manifest["assets"]} == {"models.csv", "components.csv", "records.json"}
    for asset in manifest["assets"]:
        payload = (tmp_path / asset["path"]).read_bytes()
        assert asset["byte_size"] == len(payload)
        assert asset["sha256"] == sha256(payload).hexdigest()

    records = json.loads((tmp_path / "records.json").read_text(encoding="utf-8"))
    first_fit = records[0]["fits"][0]
    assert first_fit["basis"]["terms"] == [
        "((x_cm1 - 2010.0) / 100.0)^0",
        "((x_cm1 - 2010.0) / 100.0)^1",
    ]
    assert first_fit["parameter_columns"] == ["height_counts", "center_cm1", "sigma_cm1", "eta"]
    assert first_fit["center_interpretation"] == "effective_envelope_center"
    assert first_fit["parameters"][0][1] == 1980.0
    assert first_fit["baseline_coefficients"] == [100.0, 4.0]


def test_report_exports_all_primary_model_and_component_values(tmp_path):
    result = _result()
    result.settings = CPABandSettings(check_sensitivity=True, max_optimization_rounds=4)
    result.fits[0].optimization_rounds = 1
    result.fits[0].optimization_termination = "eligible"
    result.fits[-1].optimization_rounds = 2
    result.fits[-1].optimization_termination = "eligible"
    result.sensitivity_fits[0].optimization_rounds = 4
    result.sensitivity_fits[0].optimization_termination = "round_limit"
    save_cpa_band_report([result], tmp_path)

    with (tmp_path / "models.csv").open(encoding="utf-8", newline="") as stream:
        model_rows = list(csv.DictReader(stream))
    assert len(model_rows) == 5
    assert {row["run_kind"] for row in model_rows} == {"primary"}
    assert {row["model_key"] for row in model_rows} == {
        "pseudo_voigt/1",
        "asymmetric_pseudo_voigt/1",
        "pseudo_voigt/2",
        "asymmetric_pseudo_voigt/2",
        "pseudo_voigt/3",
    }
    pv3 = next(row for row in model_rows if row["model_key"] == "pseudo_voigt/3")
    assert pv3["sensitivity_center_drifts_cm1"] == "[0.4,0.5,0.6]"
    assert json.loads(pv3["centers_cm1"]) == [1984.0, 2002.0, 2020.0]

    with (tmp_path / "components.csv").open(encoding="utf-8", newline="") as stream:
        component_rows = list(csv.DictReader(stream))
    assert len(component_rows) == 12
    assert any(row["run_kind"] == "sensitivity" and row["status_flags"] == "multiple_start_instability" for row in component_rows)
    assert any(row["local_center_standard_error_cm1"] == "0.2" for row in component_rows)

    record = json.loads((tmp_path / "records.json").read_text(encoding="utf-8"))[0]
    assert record["settings"]["max_optimization_rounds"] == 4
    diagnostics = {
        (fit["run_kind"], fit["choice"]["key"]): (
            fit["optimization_rounds"], fit["optimization_termination"], fit["eligible"]
        )
        for fit in record["fits"] + record["sensitivity_fits"]
    }
    assert diagnostics[("primary", "pseudo_voigt/1")] == (1, "eligible", True)
    assert diagnostics[("primary", "pseudo_voigt/3")] == (2, "eligible", True)
    assert diagnostics[("sensitivity", "pseudo_voigt/3")] == (4, "round_limit", False)
    for row in model_rows + component_rows:
        assert (
            int(row["optimization_rounds"]),
            row["optimization_termination"],
            row["eligible"] == "True",
        ) == diagnostics[(row["run_kind"], row["model_key"])]


def test_report_exports_ambiguous_identity_without_branch_labels(tmp_path):
    result = _result()
    fit = next(item for item in result.fits if item.key == "pseudo_voigt/2")
    fit.component_identity_status = "ambiguous_post_fit"
    fit.component_labels = ()

    save_cpa_band_report([result], tmp_path)

    records = json.loads((tmp_path / "records.json").read_text(encoding="utf-8"))
    exported_fit = next(
        item for item in records[0]["fits"] if item["choice"]["key"] == fit.key
    )
    assert exported_fit["component_identity_status"] == "ambiguous_post_fit"
    assert exported_fit["component_labels"] == []
    with (tmp_path / "components.csv").open(encoding="utf-8", newline="") as stream:
        component_rows = list(csv.DictReader(stream))
    exported_rows = [
        row
        for row in component_rows
        if row["run_kind"] == "primary" and row["model_key"] == fit.key
    ]
    assert len(exported_rows) == 2
    assert {row["component_identity_status"] for row in exported_rows} == {
        "ambiguous_post_fit"
    }
    assert {row["component_label"] for row in exported_rows} == {""}


def test_v1_report_accepts_legacy_four_model_result(tmp_path):
    result = _result()
    result.fits = tuple(
        fit for fit in result.fits if fit.key != "pseudo_voigt/1"
    )

    save_cpa_band_report([result], tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "sers-cpa-band-report/v1"
    assert manifest["model_keys"] == [
        "asymmetric_pseudo_voigt/1",
        "pseudo_voigt/2",
        "asymmetric_pseudo_voigt/2",
        "pseudo_voigt/3",
    ]
    assert manifest["records"][0]["missing_primary_models"] == []


def test_report_rejects_mixed_legacy_and_current_model_sets(tmp_path):
    current = _result()
    legacy = _result()
    legacy.fits = tuple(
        fit for fit in legacy.fits if fit.key != "pseudo_voigt/1"
    )

    with pytest.raises(ValueError):
        save_cpa_band_report([legacy, current], tmp_path)

    assert not (tmp_path / "index.html").exists()


def test_report_rejects_missing_primary_model(tmp_path):
    result = _result()
    result.fits = result.fits[:-1]

    with pytest.raises(ValueError):
        save_cpa_band_report([result], tmp_path)

    assert not (tmp_path / "index.html").exists()


def test_report_refuses_to_overwrite_existing_index(tmp_path):
    (tmp_path / "index.html").write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_cpa_band_report([_result()], tmp_path)


def test_report_cancel_does_not_leave_complete_index(tmp_path):
    calls = 0

    def cancel_check() -> None:
        nonlocal calls
        calls += 1
        if calls >= 5:
            raise CancelledError("stop")

    with pytest.raises(CancelledError):
        save_cpa_band_report([_result()], tmp_path, cancel_check=cancel_check)

    assert not (tmp_path / "index.html").exists()
    assert not list(tmp_path.glob(".*.tmp"))
