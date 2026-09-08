from __future__ import annotations

import ast
import importlib.util
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from sers_core import preprocess
from sers_core.models import pseudo_voigt
from sers_core.types import AnalysisResult, BaselineSpec, SpectralRecord, freeze_json_mapping


ROOT = Path(__file__).resolve().parents[1]


def _pipeline_calls(source: str) -> tuple[ast.Call, ...]:
    tree = ast.parse(source)
    return tuple(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_analysis_on_records"
    )


def test_local_cli_and_notebooks_share_global_analysis_contract() -> None:
    local_source = (ROOT / "SERS data analysis local.py").read_text(encoding="utf-8")
    local_tree = ast.parse(local_source)
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "sers_core.pipeline"
        and any(alias.name == "run_analysis_on_records" for alias in node.names)
        for node in ast.walk(local_tree)
    )
    local_calls = _pipeline_calls(local_source)
    assert len(local_calls) >= 2
    assert all(
        not any(keyword.arg == "assessment_only" for keyword in call.keywords)
        for call in local_calls
    )

    for notebook_name in ("SERS data analysis.ipynb", "SERS data analysis local.ipynb"):
        notebook_source = "\n".join(
            cell.source
            for cell in __import__("nbformat").read(ROOT / notebook_name, as_version=4).cells
            if cell.cell_type == "code"
        )
        calls = _pipeline_calls(notebook_source)
        assert len(calls) >= 2
        assert any(
            any(keyword.arg == "assessment_only" and keyword.value.value is True for keyword in call.keywords)
            for call in calls
        )
        assert any(
            not any(keyword.arg == "assessment_only" for keyword in call.keywords)
            for call in calls
        )


def _spiked_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    x = np.linspace(2180.0, 2280.0, 501)
    clean = (
        120.0
        + 0.08 * (x - x[0])
        + pseudo_voigt(x, 900.0, 2224.0, 3.0, 0.4)
    )
    spike_index = int(np.argmin(np.abs(x - 2233.0)))
    spiked = clean.copy()
    spiked[spike_index] += 5000.0
    return x, clean, spiked, spike_index


def _record(index: int, voltage: float, intensities: np.ndarray) -> SpectralRecord:
    return SpectralRecord(
        filepath=f"synthetic-{index}.asc",
        datetime=datetime(2026, 8, 27, 12, 0, index),
        voltage=voltage,
        suffix=index,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=np.linspace(2180.0, 2280.0, intensities.size),
        intensities=intensities,
        metadata={
            "is_voltage_applied": True,
            "voltage_label": f"{voltage:.2f}V",
        },
    )


def test_oss_reference_happy_path() -> None:
    assert hasattr(preprocess, "despike_spectrum"), (
        "open-source-derived despike_spectrum is not implemented"
    )
    x, clean, spiked, spike_index = _spiked_spectrum()

    corrected, audit = preprocess.despike_spectrum(
        x,
        spiked,
        threshold=8.0,
        max_passes=3,
        max_width_cm1=1.0,
    )

    assert audit["candidate_indices"] == [spike_index]
    assert audit["corrected_indices"] == [spike_index]
    assert audit["rejected_indices"] == []
    assert audit["index_space"] == "sorted_full_spectrum"
    assert audit["candidate_wavenumbers"] == [float(x[spike_index])]
    assert audit["corrected_wavenumbers"] == [float(x[spike_index])]
    assert audit["rejected_wavenumbers"] == []
    unchanged = np.ones(spiked.size, dtype=bool)
    unchanged[spike_index] = False
    np.testing.assert_array_equal(corrected[unchanged], spiked[unchanged])
    assert abs(float(corrected[spike_index] - clean[spike_index])) < 0.5

    clean_control, clean_audit = preprocess.despike_spectrum(x, clean)
    np.testing.assert_array_equal(clean_control, clean)
    assert clean_audit["candidate_indices"] == []
    assert clean_audit["corrected_indices"] == []


def test_oss_reference_rejects_malformed_input() -> None:
    assert hasattr(preprocess, "DespikeInputError"), (
        "typed DespikeInputError is not implemented"
    )
    assert hasattr(preprocess, "despike_spectrum"), (
        "open-source-derived despike_spectrum is not implemented"
    )
    error_type = preprocess.DespikeInputError

    with pytest.raises(error_type, match="same length"):
        preprocess.despike_spectrum(
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([1.0, 2.0]),
        )
    with pytest.raises(error_type, match="finite"):
        preprocess.despike_spectrum(
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([1.0, np.nan, 3.0]),
        )
    with pytest.raises(error_type, match="strictly increasing"):
        preprocess.despike_spectrum(
            np.asarray([3.0, 2.0, 1.0]),
            np.asarray([1.0, 2.0, 3.0]),
        )
    with pytest.raises(error_type, match="at least three"):
        preprocess.despike_spectrum(
            np.asarray([1.0, 2.0]),
            np.asarray([1.0, 2.0]),
        )


@pytest.mark.parametrize("sigma", [0.10, 0.05])
def test_narrow_pseudo_voigt_is_rejected_as_ambiguous(sigma: float) -> None:
    x = np.linspace(2180.0, 2280.0, 501)
    center_index = int(np.argmin(np.abs(x - 2224.0)))
    narrow_peak = (
        120.0
        + 0.08 * (x - x[0])
        + pseudo_voigt(x, 900.0, 2224.0, sigma, 0.4)
    )

    corrected, audit = preprocess.despike_spectrum(x, narrow_peak)

    np.testing.assert_array_equal(corrected, narrow_peak)
    assert audit["candidate_indices"] == [center_index]
    assert audit["corrected_indices"] == []
    assert audit["rejected_indices"] == [center_index]
    assert audit["candidate_wavenumbers"] == [float(x[center_index])]
    assert audit["corrected_wavenumbers"] == []
    assert audit["rejected_wavenumbers"] == [float(x[center_index])]
    assert audit["rejection_reasons"] == {str(center_index): "ambiguous_shape"}


def test_spike_on_broad_peak_center_fails_closed_as_ambiguous() -> None:
    x = np.linspace(2180.0, 2280.0, 501)
    center_index = int(np.argmin(np.abs(x - 2224.0)))
    intensities = (
        120.0
        + 0.08 * (x - x[0])
        + pseudo_voigt(x, 900.0, 2224.0, 3.0, 0.4)
    )
    intensities[center_index] += 5000.0

    corrected, audit = preprocess.despike_spectrum(x, intensities)

    np.testing.assert_array_equal(corrected, intensities)
    assert audit["candidate_indices"] == [center_index]
    assert audit["corrected_indices"] == []
    assert audit["rejected_indices"] == [center_index]
    assert audit["candidate_wavenumbers"] == [float(x[center_index])]
    assert audit["corrected_wavenumbers"] == []
    assert audit["rejected_wavenumbers"] == [float(x[center_index])]
    assert audit["rejection_reasons"] == {
        str(center_index): "ambiguous_shape"
    }


def test_opposite_sign_adjacent_spikes_are_rejected_as_one_component() -> None:
    x = 2180.0 + np.arange(101, dtype=float) * 0.2
    intensities = 0.01 * np.sin(np.arange(x.size, dtype=float) * 1.234)
    intensities[50] += 100.0
    intensities[51] -= 100.0

    corrected, audit = preprocess.despike_spectrum(x, intensities, max_passes=3)

    np.testing.assert_array_equal(corrected, intensities)
    assert audit["candidate_indices"] == [50, 51]
    assert audit["corrected_indices"] == []
    assert audit["rejected_indices"] == [50, 51]
    assert audit["rejection_reasons"] == {"50": "multi_sample", "51": "multi_sample"}


def test_separate_nearby_spikes_do_not_claim_normal_bridge_points() -> None:
    x = 2180.0 + np.arange(101, dtype=float) * 0.2
    intensities = 0.01 * np.sin(np.arange(x.size, dtype=float) * 1.234)
    intensities[50] += 100.0
    intensities[53] += 100.0

    corrected, audit = preprocess.despike_spectrum(
        x,
        intensities,
        max_passes=1,
    )

    candidates = set(audit["candidate_indices"])
    corrected_indices = set(audit["corrected_indices"])
    rejected_indices = set(audit["rejected_indices"])
    assert candidates == {50, 53}
    assert 51 not in candidates and 52 not in candidates
    assert corrected_indices.isdisjoint(rejected_indices)
    assert corrected_indices | rejected_indices == candidates
    assert "multi_sample" not in audit["rejection_reasons"].values()
    unchanged = np.ones(intensities.size, dtype=bool)
    unchanged[[50, 53]] = False
    np.testing.assert_array_equal(corrected[unchanged], intensities[unchanged])


def test_repeated_passes_do_not_inflate_raw_candidate_audit() -> None:
    x, _, spiked, spike_index = _spiked_spectrum()

    corrected_once, audit_once = preprocess.despike_spectrum(
        x,
        spiked,
        max_passes=1,
    )
    corrected_repeated, audit_repeated = preprocess.despike_spectrum(
        x,
        spiked,
        max_passes=3,
    )

    np.testing.assert_array_equal(corrected_repeated, corrected_once)
    for audit in (audit_once, audit_repeated):
        assert audit["candidate_indices"] == [spike_index]
        assert audit["corrected_indices"] == [spike_index]
        assert audit["rejected_indices"] == []
        assert audit["candidate_wavenumbers"] == [float(x[spike_index])]
        assert audit["corrected_wavenumbers"] == [float(x[spike_index])]
        assert audit["rejected_wavenumbers"] == []
        assert audit["rejection_reasons"] == {}


@pytest.mark.parametrize("spike_index", [1, 99])
def test_endpoint_adjacent_candidate_does_not_include_normal_endpoint(
    spike_index: int,
) -> None:
    x = 2180.0 + np.arange(101, dtype=float) * 0.2
    intensities = 0.01 * np.sin(np.arange(x.size, dtype=float) * 0.731)
    intensities[spike_index] += 100.0

    corrected, audit = preprocess.despike_spectrum(x, intensities)

    assert audit["candidate_indices"] == [spike_index]
    assert audit["corrected_indices"] == [spike_index]
    assert audit["rejected_indices"] == []
    unchanged = np.ones(intensities.size, dtype=bool)
    unchanged[spike_index] = False
    np.testing.assert_array_equal(corrected[unchanged], intensities[unchanged])


def test_endpoint_and_nearby_spike_do_not_claim_bridge_points() -> None:
    x = 2180.0 + np.arange(101, dtype=float) * 0.2
    intensities = 0.01 * np.sin(np.arange(x.size, dtype=float) * 0.731)
    intensities[0] += 100.0
    intensities[3] += 100.0

    corrected, audit = preprocess.despike_spectrum(
        x,
        intensities,
        max_passes=1,
    )

    candidates = set(audit["candidate_indices"])
    corrected_indices = set(audit["corrected_indices"])
    rejected_indices = set(audit["rejected_indices"])
    assert candidates == {0, 3}
    assert 1 not in candidates and 2 not in candidates
    assert corrected_indices.isdisjoint(rejected_indices)
    assert corrected_indices | rejected_indices == candidates
    assert 0 in rejected_indices
    assert audit["rejection_reasons"]["0"] == "endpoint"
    assert corrected[0] == intensities[0]
    np.testing.assert_array_equal(corrected[1:3], intensities[1:3])


def test_over_width_candidate_is_visible_and_unchanged() -> None:
    x = 2100.0 + np.arange(101, dtype=float) * 2.0
    intensities = 0.01 * np.sin(np.arange(x.size, dtype=float) * 0.731)
    intensities[50] += 100.0

    corrected, audit = preprocess.despike_spectrum(
        x,
        intensities,
        max_width_cm1=1.0,
    )

    np.testing.assert_array_equal(corrected, intensities)
    assert audit["candidate_indices"] == [50]
    assert audit["rejected_indices"] == [50]
    assert audit["rejection_reasons"] == {"50": "over_width"}


def test_zero_mad_candidate_is_explicitly_rejected() -> None:
    x = np.linspace(2180.0, 2280.0, 101)
    intensities = np.zeros_like(x)
    intensities[50] = 100.0

    corrected, audit = preprocess.despike_spectrum(x, intensities)

    np.testing.assert_array_equal(corrected, intensities)
    assert audit["candidate_indices"] == [50]
    assert audit["corrected_indices"] == []
    assert audit["rejected_indices"] == [50]
    assert audit["rejection_reasons"] == {"50": "zero_mad"}


@pytest.mark.parametrize("parameter", ["threshold", "max_width_cm1"])
@pytest.mark.parametrize("value", [True, False, "8", None, np.asarray([8.0])])
def test_despike_primitive_rejects_non_real_numbers(
    parameter: str,
    value: object,
) -> None:
    x = np.asarray([1.0, 2.0, 3.0])
    y = np.asarray([0.0, 10.0, 0.0])
    with pytest.raises(ValueError, match=parameter):
        preprocess.despike_spectrum(x, y, **{parameter: value})


def test_despike_max_passes_retains_positive_integer_contract() -> None:
    x = np.asarray([1.0, 2.0, 3.0])
    y = np.asarray([0.0, 10.0, 0.0])
    preprocess.despike_spectrum(x, y, max_passes=1)
    for invalid in (True, 1.0, np.int64(1)):
        with pytest.raises(ValueError, match="max_passes"):
            preprocess.despike_spectrum(x, y, max_passes=invalid)


BASELINE_PARITY_MAX_ABS_NORMALIZED = 0.02
BASELINE_PARITY_RMSE_NORMALIZED = 0.005


@pytest.mark.parametrize(
    ("method", "parameters", "native_estimator"),
    (
        (
            "arpls",
            {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
            lambda values: preprocess.arpls_baseline(
                values,
                lam=100000.0,
                ratio=1e-6,
                niter=50,
            ),
        ),
        (
            "asls",
            {"lam": 100000.0, "p": 0.001, "tol": 0.0, "max_iter": 10, "diff_order": 2},
            lambda values: preprocess.als_baseline(
                values,
                lam=100000.0,
                p=0.001,
                niter=10,
            ),
        ),
    ),
)
def test_native_and_provider_baselines_meet_reviewed_parity_tolerances(
    method: str,
    parameters: dict[str, object],
    native_estimator,
) -> None:
    assert importlib.util.find_spec("pybaselines") is not None, (
        "pybaselines==1.2.1 must be installed for native/provider parity review."
    )
    provider_type = getattr(preprocess, "ProjectBaselineProvider", None)
    assert provider_type is not None, "ProjectBaselineProvider is not implemented"
    x = np.linspace(2180.0, 2280.0, 401, dtype=np.float64)
    y = (
        100.0
        + 0.12 * (x - x[0])
        + 35.0 * np.exp(-0.5 * ((x - 2224.0) / 2.8) ** 2)
        + 4.0 * np.exp(-0.5 * ((x - 2258.0) / 7.0) ** 2)
    )
    spec = BaselineSpec(
        method=method,
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=25.0,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )

    provider_result = provider_type().estimate(x, y, spec)
    native_result = native_estimator(y)
    normalized_delta = (provider_result.baseline - native_result) / np.ptp(y)

    assert float(np.max(np.abs(normalized_delta))) <= BASELINE_PARITY_MAX_ABS_NORMALIZED, (
        f"{method} native/provider maximum normalized baseline delta exceeded review tolerance"
    )
    assert float(np.sqrt(np.mean(normalized_delta**2))) <= BASELINE_PARITY_RMSE_NORMALIZED, (
        f"{method} native/provider normalized baseline RMSE exceeded review tolerance"
    )
    np.testing.assert_allclose(
        provider_result.corrected,
        y - provider_result.baseline,
        rtol=0.0,
        atol=0.0,
    )
