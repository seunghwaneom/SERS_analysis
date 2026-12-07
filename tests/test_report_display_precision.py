from __future__ import annotations

import csv
from dataclasses import replace
import io
import json
import re
from types import SimpleNamespace

from matplotlib.figure import Figure
import numpy as np
import pytest

from sers_core import potential_response_reporting as potential
from sers_core import reviewed_a_publication as reviewed
from sers_core.cpa_band_reporting import save_cpa_band_report
from sers_core.voltage_independent_reporting import _voltage_panel
from sers_local_gui.analysis_rendering import (
    _format_interval,
    _format_metric,
    render_spectra,
    render_voltage_independent,
)
from test_analysis_visualization import _discovered_result
from test_cpa_band_reporting import _result
from test_voltage_independent_ui import independent_result


@pytest.mark.parametrize(
    ("value", "error", "expected"),
    [
        (2220.123456, 0.0004, ("2220.12346", "0.00040")),
        (2220.123456, 123.4, ("2220", "120")),
        (-0.000001, 0.0004, ("0.00000", "0.00040")),
        (2220.123456, None, ("2220.12", "불확도 없음")),
        (2220.123456, 0.0, ("2.22e+03", "0")),
    ],
)
def test_reviewed_summary_pairs_precision_without_changing_rows(value, error, expected):
    row = reviewed.AFigureRow(
        "center_cm1", "region", "record", "pseudo_voigt/1", 0,
        0.1, 0.1, value, error,
        "unavailable" if error is None else "conditional_local_1se",
        "no_covariance" if error is None else None, "fit_success", "track",
    )
    summary = next(csv.DictReader(
        reviewed._summary_ko_bytes((row,)).decode("utf-8-sig").splitlines(),
    ))
    assert (summary["값 (계열 단위)"], summary["표준오차 (계열 단위)"]) == expected
    assert row.y == value
    assert row.standard_error == error


@pytest.mark.parametrize(
    ("unit", "expected"),
    [("cm^-1", "0.00"), ("V", "0.000"), ("counts*cm^-1", "0.0"), ("1", "-1e-06")],
)
def test_potential_fallback_keeps_legacy_precision_without_signed_zero(unit, expected):
    assert potential._c_summary_number("-0.000001", unit) == expected


@pytest.mark.parametrize("error", ["0.0004", "", "nan"])
def test_potential_summary_pairs_values_and_endpoints_without_changing_csv(error):
    row = {
        "source_id": "record", "spot_id": "spot", "group_id": "group",
        "model_id": "model", "observable": "fitted_center_cm1", "feature": "",
        "role_id": "CN", "voltage_V": "0.1", "axis_x_cm1": "",
        "observable_value": "2220.123456", "unit": "cm^-1",
        "uncertainty_value": error, "lower": "2220.122672", "upper": "2220.124240",
    }
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(row))
    writer.writeheader()
    writer.writerow(row)
    machine = stream.getvalue().encode("utf-8")
    data = SimpleNamespace(csv_bytes=machine)
    summary = next(csv.DictReader(
        potential._c_summary_csv_bytes(data).decode("utf-8-sig").splitlines(),
    ))
    if error == "0.0004":
        assert summary["값 (표시 단위)"] == "2220.12346"
        assert summary["불확도 (표시 단위)"] == "0.00040"
        assert summary["하한 (표시 단위)"] == "2220.12267"
        assert summary["상한 (표시 단위)"] == "2220.12424"
    else:
        assert summary["값 (표시 단위)"] == "2220.12"
        assert summary["불확도 (표시 단위)"] == "불확도 없음"
    assert data.csv_bytes == machine


def test_generated_cpa_report_uses_paired_display_strings_and_exact_machine_numbers(tmp_path):
    result = _result()
    fit = replace(result.fits[0], center_standard_errors_cm1=(0.0004,))
    result = replace(result, fits=(fit, *result.fits[1:]))
    index = save_cpa_band_report((result,), tmp_path / "report")
    page = index.read_text(encoding="utf-8")
    payload = re.search(r'<script id="payload" type="application/json">(.*?)</script>', page, re.S)
    assert payload is not None
    embedded = json.loads(payload.group(1))
    record = embedded["records"][0]
    paired = embedded["measurements"][record["id"]][fit.key]["centers_cm1"][0]
    assert paired == ["1980.00000", "0.00040"]
    machine = json.loads((index.parent / "records.json").read_text(encoding="utf-8"))
    assert machine[0]["fits"][0]["center_standard_errors_cm1"] == [0.0004]
    assert machine[0]["fits"][0]["centers_cm1"] == list(fit.centers_cm1)
    assert "measurements" not in machine[0]
    assert "DATA.measurements[r.id][f.choice.key].centers_cm1[i][1]" in page


def test_voltage_report_precomputes_paired_display_without_changing_numeric_rows():
    row = {
        "center_cm1": 2220.123456, "local_center_standard_error_cm1": 0.0004,
        "area_counts_cm1": 0.123456, "local_area_standard_error_counts_cm1": 0.00004,
        "fwhm_cm1": 12.123456, "local_fwhm_standard_error_cm1": None,
    }
    context = {
        "region": {}, "global_assessment_input_sha256": "a" * 64,
        "global_rejection_reasons": [], "maximum_component_count": 1,
        "independent_policy": {}, "voltage_rows": [row],
    }
    original = dict(row)
    _panel, script = _voltage_panel(context)
    displays = json.loads(script.split(" = ", 1)[1].split(";\n", 1)[0])
    assert displays[0]["center_cm1"] == ["2220.12346", "0.00040"]
    assert displays[0]["area_counts_cm1"] == ["0.123456", "0.000040"]
    assert displays[0]["fwhm_cm1"] == ["12.1", "unavailable"]
    assert row == original


def test_native_slope_and_interval_keep_small_available_uncertainty_visible():
    assert _format_metric(1234.567, 0.0004) == "1234.56700"
    assert _format_interval((1234.566, 1234.568), 0.0004) == "[1234.56600, 1234.56800]"
    assert _format_interval(None, 0.0004) == "unavailable"
    assert _format_metric(-0.0, None) == "0"


@pytest.mark.parametrize("units", [None, "counts", "photons"])
def test_native_independent_views_use_recorded_units_without_rescaling(units):
    result = independent_result()
    metadata = {} if units is None else {"intensity_units": units}
    raw = tuple(replace(record, metadata={**record.metadata, **metadata}) for record in result.raw_records)
    result = replace(result, raw_records=raw)
    figure = Figure()
    originals = tuple(record.intensities.copy() for record in result.records)
    try:
        render_voltage_independent(figure, result)
        assert figure.axes[0].get_ylabel() == f"Intensity ({units or 'units unknown'})"
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), originals[0])
        figure.clear()
        render_voltage_independent(figure, result, metric="Area")
        assert figure.axes[0].get_ylabel() == f"Component area ({units or 'units unknown'} × cm⁻¹)"
        for record, original in zip(result.records, originals, strict=True):
            np.testing.assert_array_equal(record.intensities, original)
    finally:
        figure.clear()


@pytest.mark.parametrize("units", [None, "counts", "photons"])
def test_native_raw_discovery_label_uses_recorded_units(units):
    result = _discovered_result()
    raw = tuple(replace(record, metadata={} if units is None else {"intensity_units": units})
                for record in result.raw_records)
    result = replace(result, raw_records=raw)
    figure = Figure()
    try:
        render_spectra(figure, result, result.draft, frozenset(), (), evidence_basis="raw")
        assert figure.axes[0].get_ylabel() == f"Raw intensity ({units or 'units unknown'})"
    finally:
        figure.clear()
