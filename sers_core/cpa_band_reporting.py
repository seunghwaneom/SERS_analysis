from __future__ import annotations

import csv
import html
import json
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .cpa_band import BandModelFit, CPABandResult, voltage_independent_models
from .display_formatting import format_measurement
from .types import CancelCheck


REPORT_SCHEMA_VERSION = "sers-cpa-band-report/v1"
_LEGACY_MODEL_KEYS = (
    "asymmetric_pseudo_voigt/1",
    "pseudo_voigt/2",
    "asymmetric_pseudo_voigt/2",
    "pseudo_voigt/3",
)
_MODEL_KEYS = (
    "pseudo_voigt/1",
    *_LEGACY_MODEL_KEYS,
)
_SUPPORTED_MODEL_KEY_SETS = {frozenset(_LEGACY_MODEL_KEYS), frozenset(_MODEL_KEYS)}


def _check_cancel(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _json_number(value: object) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("Boolean values are not numeric report values.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    result = float(value)
    if not np.isfinite(result):
        return None
    return result


def _json_array(values: Iterable[object]) -> list[int | float | None]:
    return [_json_number(value) for value in values]


def _array_payload(values: np.ndarray) -> tuple[list[float], str]:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 1:
        raise ValueError("CPA report arrays must be one-dimensional.")
    if not np.all(np.isfinite(array)):
        raise ValueError("CPA report arrays must contain only finite values.")
    return [float(value) for value in array], sha256(array.astype("<f8", copy=False).tobytes()).hexdigest()


def _matrix_payload(values: np.ndarray) -> tuple[list[list[float]], str]:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 2:
        raise ValueError("CPA report component arrays must be two-dimensional.")
    if not np.all(np.isfinite(array)):
        raise ValueError("CPA report component arrays must contain only finite values.")
    return (
        [[float(value) for value in row] for row in array],
        sha256(array.astype("<f8", copy=False).tobytes()).hexdigest(),
    )


def _settings_payload(result: CPABandResult) -> dict[str, object]:
    settings = result.settings
    if is_dataclass(settings):
        payload = asdict(settings)
    elif isinstance(settings, Mapping):
        payload = dict(settings)
    else:
        payload = {
            name: getattr(settings, name)
            for name in dir(settings)
            if not name.startswith("_") and not callable(getattr(settings, name))
        }
    return _plain_json(payload)


def _choice_payload(fit: BandModelFit) -> dict[str, object]:
    return {
        "family": fit.choice.family,
        "component_count": fit.choice.component_count,
        "key": fit.key,
    }


def _plain_json(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    if isinstance(value, list):
        return [_plain_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _json_number(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    return str(value)


def _fit_payload(fit: BandModelFit, sensitivity_index: int | None = None) -> dict[str, object]:
    x, x_sha = _array_payload(fit.x)
    raw, raw_sha = _array_payload(fit.raw_y)
    baseline, baseline_sha = _array_payload(fit.baseline)
    fitted, fitted_sha = _array_payload(fit.fitted_y)
    components, components_sha = _matrix_payload(fit.components)
    parameters, parameters_sha = _matrix_payload(fit.parameters)
    baseline_coefficients, baseline_coefficients_sha = _array_payload(fit.baseline_coefficients)
    residual = np.asarray(fit.raw_y, dtype=np.float64) - np.asarray(fit.fitted_y, dtype=np.float64)
    residual_values, residual_sha = _array_payload(residual)
    return {
        "choice": _choice_payload(fit),
        "run_kind": "sensitivity" if sensitivity_index is not None else "primary",
        "sensitivity_index": sensitivity_index,
        "bounds_cm1": _json_array(fit.bounds_cm1),
        "baseline_degree": int(fit.baseline_degree),
        "success": bool(fit.success),
        "eligible": bool(fit.eligible),
        "optimization_rounds": int(fit.optimization_rounds),
        "optimization_termination": fit.optimization_termination,
        "flags": list(fit.flags),
        "n_points": int(fit.n_points),
        "n_parameters": int(fit.n_parameters),
        "successful_starts": int(fit.successful_starts),
        "near_best_starts": int(fit.near_best_starts),
        "rmse_counts": _json_number(fit.rmse_counts),
        "aicc": _json_number(fit.aicc),
        "bic": _json_number(fit.bic),
        "residual_lag1": _json_number(fit.residual_lag1),
        "noise_sigma_counts": _json_number(fit.noise_sigma_counts),
        "jacobian_condition": _json_number(fit.jacobian_condition),
        "centers_cm1": _json_array(fit.centers_cm1),
        "fwhm_cm1": _json_array(fit.fwhm_cm1),
        "heights_counts": _json_array(fit.heights_counts),
        "center_standard_errors_cm1": _json_array(fit.center_standard_errors_cm1),
        "fwhm_standard_errors_cm1": _json_array(fit.fwhm_standard_errors_cm1),
        "component_area_standard_errors": _json_array(fit.component_area_standard_errors),
        "center_start_spans_cm1": _json_array(fit.center_start_spans_cm1),
        "component_areas": _json_array(fit.component_areas),
        "band_area": _json_number(fit.band_area),
        "band_centroid_cm1": _json_number(fit.band_centroid_cm1),
        "center_interpretation": (
            "effective_envelope_center"
            if fit.choice.component_count == 1
            else "empirical_component_centers"
        ),
        "component_labels": list(fit.component_labels),
        "component_identity_status": fit.component_identity_status,
        "component_identity_note": fit.component_identity_note,
        "assignment_rms_cm1": _json_number(fit.assignment_rms_cm1),
        "assignment_runner_up_rms_cm1": _json_number(fit.assignment_runner_up_rms_cm1),
        "basis": {
            "name": "centered_polynomial",
            "terms": [f"((x_cm1 - 2010.0) / 100.0)^{degree}" for degree in range(int(fit.baseline_degree) + 1)],
            "coefficient_order": "ascending_degree",
        },
        "parameters": parameters,
        "parameter_columns": [
            "height_counts",
            "center_cm1",
            "sigma_cm1",
            "eta",
            *(["asymmetry"] if fit.choice.family == "asymmetric_pseudo_voigt" else []),
        ],
        "baseline_coefficients": baseline_coefficients,
        "arrays": {
            "x": x,
            "raw_y": raw,
            "baseline": baseline,
            "components": components,
            "fitted_y": fitted,
            "residual": residual_values,
        },
        "array_sha256": {
            "x": x_sha,
            "raw_y": raw_sha,
            "baseline": baseline_sha,
            "components": components_sha,
            "fitted_y": fitted_sha,
            "residual": residual_sha,
            "parameters": parameters_sha,
            "baseline_coefficients": baseline_coefficients_sha,
        },
    }


def _record_payload(
    result: CPABandResult, expected_model_keys: tuple[str, ...] | None = None
) -> dict[str, object]:
    primary = [_fit_payload(fit) for fit in result.fits]
    sensitivity = [_fit_payload(fit, index) for index, fit in enumerate(result.sensitivity_fits)]
    actual_keys = {str(item["choice"]["key"]) for item in primary}
    expected_keys = frozenset(expected_model_keys) if expected_model_keys is not None else next(
        (keys for keys in _SUPPORTED_MODEL_KEY_SETS if actual_keys == keys),
        frozenset(_MODEL_KEYS),
    )
    missing = sorted(expected_keys.difference(actual_keys))
    return {
        "id": _record_id(result),
        "filepath": result.filepath,
        "metal": result.metal,
        "spot": result.spot,
        "voltage": _json_number(result.voltage),
        "voltage_label": str(getattr(result, "voltage_label", "")),
        "is_voltage_applied": bool(getattr(result, "is_voltage_applied", True)),
        "settings": _settings_payload(result),
        "input_sha256": result.input_sha256,
        "fit_window_array_sha256": {
            "x": primary[0]["array_sha256"]["x"] if primary else None,
            "raw_y": primary[0]["array_sha256"]["raw_y"] if primary else None,
            "range_cm1": primary[0]["bounds_cm1"] if primary else None,
            "input_native_spectrum": result.input_sha256,
        },
        "status": result.status,
        "preferred_model": result.preferred_model,
        "preferred_component_count": result.preferred_component_count,
        "notes": list(result.notes),
        "missing_primary_models": missing,
        "center_drifts_cm1": _plain_json(result.center_drifts_cm1),
        "fits": primary,
        "sensitivity_fits": sensitivity,
    }


def _record_id(result: CPABandResult) -> str:
    voltage_label = str(getattr(result, "voltage_label", ""))
    applied = "applied" if bool(getattr(result, "is_voltage_applied", True)) else "not_applied"
    basis = "\0".join((
        result.filepath,
        result.metal,
        result.spot,
        float(result.voltage).hex(),
        voltage_label,
        applied,
        result.input_sha256,
    ))
    return sha256(basis.encode("utf-8")).hexdigest()[:16]


def _model_rows(results: Iterable[CPABandResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for fit in result.fits:
            drift = result.center_drifts_cm1.get(fit.key)
            rows.append({
                "record_id": _record_id(result),
                "metal": result.metal,
                "spot": result.spot,
                "voltage": result.voltage,
                "voltage_label": getattr(result, "voltage_label", ""),
                "is_voltage_applied": getattr(result, "is_voltage_applied", True),
                "filepath": result.filepath,
                "run_kind": "primary",
                "model_key": fit.key,
                "family": fit.choice.family,
                "component_count": fit.choice.component_count,
                "success": fit.success,
                "eligible": fit.eligible,
                "optimization_rounds": fit.optimization_rounds,
                "optimization_termination": fit.optimization_termination,
                "status_flags": "|".join(fit.flags),
                "aicc": fit.aicc,
                "bic": fit.bic,
                "rmse_counts": fit.rmse_counts,
                "residual_lag1": fit.residual_lag1,
                "noise_sigma_counts": fit.noise_sigma_counts,
                "jacobian_condition": fit.jacobian_condition,
                "successful_starts": fit.successful_starts,
                "near_best_starts": fit.near_best_starts,
                "centers_cm1": json.dumps(_json_array(fit.centers_cm1), separators=(",", ":")),
                "fwhm_cm1": json.dumps(_json_array(fit.fwhm_cm1), separators=(",", ":")),
                "component_areas": json.dumps(_json_array(fit.component_areas), separators=(",", ":")),
                "center_standard_errors_cm1": json.dumps(_json_array(fit.center_standard_errors_cm1), separators=(",", ":")),
                "fwhm_standard_errors_cm1": json.dumps(_json_array(fit.fwhm_standard_errors_cm1), separators=(",", ":")),
                "component_area_standard_errors": json.dumps(_json_array(fit.component_area_standard_errors), separators=(",", ":")),
                "assignment_rms_cm1": _json_number(fit.assignment_rms_cm1),
                "assignment_runner_up_rms_cm1": _json_number(fit.assignment_runner_up_rms_cm1),
                "center_start_spans_cm1": json.dumps(_json_array(fit.center_start_spans_cm1), separators=(",", ":")),
                "sensitivity_center_drifts_cm1": json.dumps(_json_array(drift or ()), separators=(",", ":")),
                "band_area": fit.band_area,
                "band_centroid_cm1": fit.band_centroid_cm1,
            })
    return rows


def _component_rows(results: Iterable[CPABandResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        all_fits = [(fit, "primary", None) for fit in result.fits]
        all_fits.extend((fit, "sensitivity", index) for index, fit in enumerate(result.sensitivity_fits))
        for fit, run_kind, sensitivity_index in all_fits:
            drift = result.center_drifts_cm1.get(fit.key, ())
            for index, center in enumerate(fit.centers_cm1):
                rows.append({
                    "record_id": _record_id(result),
                    "metal": result.metal,
                    "spot": result.spot,
                    "voltage": result.voltage,
                    "voltage_label": getattr(result, "voltage_label", ""),
                    "is_voltage_applied": getattr(result, "is_voltage_applied", True),
                    "filepath": result.filepath,
                    "run_kind": run_kind,
                    "sensitivity_index": "" if sensitivity_index is None else sensitivity_index,
                    "model_key": fit.key,
                    "family": fit.choice.family,
                    "component_count": fit.choice.component_count,
                    "component_index": index + 1,
                    "component_label": (
                        fit.component_labels[index] if index < len(fit.component_labels) else ""
                    ),
                    "component_identity_status": fit.component_identity_status,
                    "center_interpretation": (
                        "effective_envelope_center"
                        if fit.choice.component_count == 1
                        else "empirical_component_center"
                    ),
                    "success": fit.success,
                    "eligible": fit.eligible,
                    "optimization_rounds": fit.optimization_rounds,
                    "optimization_termination": fit.optimization_termination,
                    "status_flags": "|".join(fit.flags),
                    "center_cm1": center,
                    "fwhm_cm1": fit.fwhm_cm1[index],
                    "height_counts": fit.heights_counts[index],
                    "area_counts_cm1": fit.component_areas[index],
                    "local_center_standard_error_cm1": fit.center_standard_errors_cm1[index],
                    "local_fwhm_standard_error_cm1": fit.fwhm_standard_errors_cm1[index] if index < len(fit.fwhm_standard_errors_cm1) else "",
                    "local_area_standard_error_counts_cm1": fit.component_area_standard_errors[index] if index < len(fit.component_area_standard_errors) else "",
                    "assignment_rms_cm1": _json_number(fit.assignment_rms_cm1),
                    "assignment_runner_up_rms_cm1": _json_number(fit.assignment_runner_up_rms_cm1),
                    "center_start_span_cm1": fit.center_start_spans_cm1[index],
                    "sensitivity_center_drift_cm1": drift[index] if index < len(drift) else "",
                })
    return rows


def _write_csv_tmp(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_text_tmp(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _json_text(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _html_json_text(payload: object) -> str:
    return (
        _json_text(payload)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("</", "<\\/")
    )


def _asset_descriptor(path: Path, kind: str, public_name: str | None = None) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "kind": kind,
        "path": public_name or path.name,
        "byte_size": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }


def _report_metrics(
    records: list[dict[str, object]], model_keys: tuple[str, ...]
) -> dict[str, object]:
    status_counts: dict[str, int] = {}
    preferred_counts: dict[str, int] = {}
    model_summary = {key: {"success": 0, "eligible": 0, "flagged": 0} for key in model_keys}
    for record in records:
        status = str(record.get("status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
        preferred = str(record.get("preferred_model") or "review")
        preferred_counts[preferred] = preferred_counts.get(preferred, 0) + 1
        for fit in record.get("fits", []):
            key = str(fit["choice"]["key"])
            if key not in model_summary:
                model_summary[key] = {"success": 0, "eligible": 0, "flagged": 0}
            model_summary[key]["success"] += int(bool(fit.get("success")))
            model_summary[key]["eligible"] += int(bool(fit.get("eligible")))
            model_summary[key]["flagged"] += int(bool(fit.get("flags")))
    return {
        "status_counts": status_counts,
        "preferred_model_counts": preferred_counts,
        "primary_model_summary": model_summary,
    }


def _render_html(manifest: Mapping[str, object], records: list[dict[str, object]]) -> str:
    measurements = {
        record["id"]: {
            fit["choice"]["key"]: {
                name: [
                    format_measurement(
                        value,
                        fit[error_name][index] if index < len(fit[error_name]) else None,
                    )
                    for index, value in enumerate(fit[name])
                ]
                for name, error_name in (
                    ("centers_cm1", "center_standard_errors_cm1"),
                    ("fwhm_cm1", "fwhm_standard_errors_cm1"),
                    ("component_areas", "component_area_standard_errors"),
                )
            }
            for fit in record["fits"]
        }
        for record in records
    }
    manifest_json = _html_json_text({
        "manifest": manifest, "records": records, "measurements": measurements,
    })
    context = manifest.get("voltage_independent_context")
    preprocessed_input = bool(context) and context.get("independent_policy", {}).get("input") == "audited_preprocessed_native_spectrum"
    curve_label = "preprocessed" if preprocessed_input else "raw"
    title = html.escape(
        "Voltage-independent fallback · native multi-peak analysis"
        if context else "CPA 2000 cm-1 band model comparison"
    )
    extra_html = extra_script = ""
    subtitle = "1930-2100 cm⁻¹ native raw data; each spectrum has an independent peak/background fit. Components are empirical and do not establish chemical assignments or Stark slopes."
    if context:
        from .voltage_independent_reporting import _voltage_panel

        extra_html, extra_script = _voltage_panel(context)
        lo, hi = context["region"]["bounds_cm1"]
        input_label = "preprocessed native data" if preprocessed_input else "native raw data"
        subtitle = f"{lo:.6f}–{hi:.6f} cm⁻¹ {input_label}. Voltage-independent fallback, NOT a global fit. Global rejection is unchanged; no global covariance or Stark slopes are claimed."
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: Arial, "Malgun Gothic", sans-serif; color: #18202a; background: #f5f7fb; }}
header {{ padding: 18px 24px; background: #17202c; color: white; }}
h1 {{ margin: 0 0 6px; font-size: 22px; }}
main {{ display: grid; grid-template-columns: 310px minmax(0, 1fr); gap: 18px; padding: 18px; }}
aside, section {{ min-width: 0; background: white; border: 1px solid #d8dee8; border-radius: 6px; }}
aside {{ padding: 14px; max-height: calc(100vh - 120px); overflow: auto; }}
section {{ padding: 16px; }}
label {{ display: block; margin: 10px 0 4px; font-size: 12px; font-weight: 700; color: #475467; }}
select, button {{ width: 100%; padding: 7px 8px; border: 1px solid #b8c2d2; border-radius: 4px; background: white; }}
button.record {{ margin: 6px 0; text-align: left; cursor: pointer; }}
button.record.active {{ border-color: #2454a6; background: #edf4ff; }}
.badge {{ display: inline-block; margin-right: 6px; padding: 2px 6px; border-radius: 999px; background: #e8eef7; font-size: 12px; }}
.bad {{ background: #fee4e2; }}
.ok {{ background: #dcfae6; }}
.grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 12px 0; }}
.metric {{ border: 1px solid #e1e6ef; border-radius: 6px; padding: 8px; }}
.metric strong {{ display: block; font-size: 12px; color: #667085; }}
.metric span {{ font-size: 18px; }}
.plot-wrap {{ width: 100%; max-width: 100%; overflow-x: auto; }}
canvas {{ width: 100%; min-width: 720px; height: 520px; border: 1px solid #d8dee8; border-radius: 4px; background: white; }}
table {{ display: block; width: 100%; max-width: 100%; overflow-x: auto; border-collapse: collapse; margin-top: 12px; font-size: 12px; white-space: nowrap; }}
th, td {{ border-bottom: 1px solid #e6ebf2; padding: 6px; text-align: left; vertical-align: top; }}
th {{ color: #475467; }}
.note {{ color: #475467; line-height: 1.45; }}
@media (max-width: 900px) {{ main {{ grid-template-columns: minmax(0, 1fr); }} aside {{ max-height: none; }} .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
</style>
</head>
<body>
<header>
<h1>{title}</h1>
<div>{html.escape(subtitle)}</div>
</header>
<main>
<aside>
<label for="metal">Metal</label><select id="metal"></select>
<label for="spot">Spot</label><select id="spot"></select>
<label for="voltage">Voltage</label><select id="voltage"></select>
<label for="model">Displayed model</label><select id="model"></select>
<div id="records"></div>
</aside>
<section>
<h2 id="record-title">Record</h2>
<p class="note" id="record-note"></p>
<div class="grid" id="metrics"></div>
<div class="plot-wrap"><canvas id="plot" width="1200" height="620"></canvas></div>
<h3>Primary model comparison</h3>
<p class="note" id="optimization-note"></p>
<table id="models"></table>
<h3>Components and sensitivity drift</h3>
<table id="components"></table>
<h3>Sensitivity fits</h3>
<table id="sensitivity"></table>
{extra_html}
</section>
</main>
<script id="payload" type="application/json">{manifest_json}</script>
<script>
const DATA = JSON.parse(document.getElementById('payload').textContent);
const records = DATA.records;
const modelOrder = DATA.manifest.model_keys;
function fmt(v, digits=3) {{ return v === null || v === undefined || v === "" ? "" : Number(v).toFixed(digits); }}
function terminationLabel(fit) {{
  if (fit.optimization_termination === "eligible") return "eligible";
  if (fit.optimization_termination === "round_limit") return "round limit";
  return "not recorded";
}}
function uniq(values) {{ return [...new Set(values.map(v => String(v)))].sort((a,b) => a.localeCompare(b, undefined, {{numeric:true}})); }}
function optionList(select, values, allLabel) {{
  select.innerHTML = "";
  const all = document.createElement("option"); all.value = ""; all.textContent = allLabel; select.appendChild(all);
  values.forEach(value => {{ const option = document.createElement("option"); option.value = value; option.textContent = value; select.appendChild(option); }});
}}
function optionPairs(select, pairs, allLabel) {{
  select.innerHTML = "";
  const all = document.createElement("option"); all.value = ""; all.textContent = allLabel; select.appendChild(all);
  pairs.forEach(pair => {{ const option = document.createElement("option"); option.value = pair.value; option.textContent = pair.label; select.appendChild(option); }});
}}
function voltageKey(r) {{ return `${{r.is_voltage_applied ? "applied" : "ocv"}}|${{r.voltage}}|${{r.voltage_label || ""}}`; }}
function voltageDisplay(r) {{ return r.voltage_label || (r.is_voltage_applied ? `${{fmt(r.voltage,2)}} V` : "OCV"); }}
function uniqueVoltagePairs(items) {{
  const seen = new Map();
  items.forEach(r => {{ const key = voltageKey(r); if (!seen.has(key)) seen.set(key, {{value: key, label: voltageDisplay(r)}}); }});
  return [...seen.values()].sort((a,b) => a.label.localeCompare(b.label, undefined, {{numeric:true}}));
}}
const metal = document.getElementById("metal"), spot = document.getElementById("spot"), voltage = document.getElementById("voltage"), model = document.getElementById("model");
optionList(metal, uniq(records.map(r => r.metal)), "All");
optionList(spot, uniq(records.map(r => r.spot)), "All");
optionPairs(voltage, uniqueVoltagePairs(records), "All");
optionList(model, modelOrder, "Best / preferred");
for (const control of [metal, spot, voltage]) control.addEventListener("change", renderList);
model.addEventListener("change", renderRecord);
let selected = records[0]?.id;
function filtered() {{
  return records.filter(r => (!metal.value || String(r.metal) === metal.value) && (!spot.value || String(r.spot) === spot.value) && (!voltage.value || voltageKey(r) === voltage.value));
}}
function renderList() {{
  const box = document.getElementById("records"); box.innerHTML = "";
  const items = filtered();
  if (!items.find(r => r.id === selected)) selected = items[0]?.id;
  for (const r of items) {{
    const b = document.createElement("button"); b.className = "record" + (r.id === selected ? " active" : "");
    b.textContent = `${{r.metal}} ${{r.spot}} ${{voltageDisplay(r)}} · ${{r.status}}`;
    b.onclick = () => {{ selected = r.id; renderList(); renderRecord(); }};
    box.appendChild(b);
  }}
  if (!items.length) {{
    const empty = document.createElement("p"); empty.className = "note"; empty.textContent = "No records match the current filters.";
    box.appendChild(empty);
  }}
  renderRecord();
}}
function currentRecord() {{ return filtered().find(r => r.id === selected); }}
function bestFit(r) {{
  const preferred = r.fits.find(f => f.choice.key === r.preferred_model);
  if (preferred) return preferred;
  if (r.preferred_component_count) {{
    const countFits = r.fits.filter(f => f.eligible && f.choice.component_count === r.preferred_component_count);
    if (countFits.length) return countFits.sort((a,b) => (a.aicc ?? Infinity) - (b.aicc ?? Infinity))[0];
  }}
  return r.fits.find(f => f.choice.key === "pseudo_voigt/1")
    || r.fits.find(f => f.choice.component_count === 1)
    || r.fits.slice().sort((a,b) => (a.aicc ?? Infinity) - (b.aicc ?? Infinity))[0];
}}
function selectedFit(r) {{ return (model.value && r.fits.find(f => f.choice.key === model.value)) || bestFit(r); }}
function selectedModelDrift(r, fit) {{
  const values = ((r.center_drifts_cm1 || {{}})[fit?.choice?.key] || []).filter(v => typeof v === "number" && Number.isFinite(v));
  return values.length ? Math.max(...values) : null;
}}
function fitPanelValues(item) {{
  const baseline = item.arrays.baseline;
  const componentsOnBaseline = item.arrays.components.flatMap(component => component.map((v, index) => v + baseline[index]));
  return item.arrays.raw_y.concat(baseline).concat(item.arrays.fitted_y).concat(componentsOnBaseline);
}}
function draw(r) {{
  const c = document.getElementById("plot"), ctx = c.getContext("2d");
  ctx.clearRect(0,0,c.width,c.height);
  const fit = selectedFit(r); if (!fit) return;
  const x = fit.arrays.x, raw = fit.arrays.raw_y, base = fit.arrays.baseline, fitted = fit.arrays.fitted_y, residual = fit.arrays.residual;
  const xmin = x[0], xmax = x[x.length-1];
  let ymin = Infinity, ymax = -Infinity;
  for (const item of r.fits) for (const value of fitPanelValues(item)) {{
    ymin = Math.min(ymin, value); ymax = Math.max(ymax, value);
  }}
  const yPad = Math.max((ymax - ymin) * 0.04, 1e-9);
  ymin -= yPad; ymax += yPad;
  const pad = {{l:70,r:20,t:24,b:54}}, split = 405, h2top = 442, h2bot = 590;
  function sx(v) {{ return pad.l + (v-xmin)/(xmax-xmin)*(c.width-pad.l-pad.r); }}
  function sy(v) {{ return split - (v-ymin)/(ymax-ymin)*(split-pad.t-20); }}
  let rmax = 1e-12;
  for (const item of r.fits) for (const value of item.arrays.residual) rmax = Math.max(rmax, Math.abs(value));
  function ry(v) {{ return (h2top+h2bot)/2 - v/rmax*(h2bot-h2top)/2*0.86; }}
  ctx.strokeStyle = "#d0d7e2"; ctx.lineWidth = 1;
  ctx.fillStyle = "#475467"; ctx.font = "12px Arial";
  for (let i=0;i<6;i++) {{
    const xx = pad.l+i*(c.width-pad.l-pad.r)/5;
    const xv = xmin+i*(xmax-xmin)/5;
    ctx.beginPath(); ctx.moveTo(xx,pad.t); ctx.lineTo(xx,h2bot); ctx.stroke();
    ctx.fillText(fmt(xv,0), xx-14, 600);
  }}
  function line(xs, ys, color, width=2, panel="fit") {{
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    xs.forEach((v,i) => {{ const yy = panel === "residual" ? ry(ys[i]) : sy(ys[i]); if (i) ctx.lineTo(sx(v), yy); else ctx.moveTo(sx(v), yy); }});
    ctx.stroke();
  }}
  line(x, raw, "#162338", 1.5); line(x, base, "#7a8797", 1.3); line(x, fitted, "#b42318", 2.0);
  const colors = ["#2454a6","#00876c","#9b5c00","#7a3db8"];
  fit.arrays.components.forEach((comp,i) => line(x, comp.map((v,j) => v + base[j]), colors[i % colors.length], 1.4));
  ctx.strokeStyle = "#98a2b3"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, ry(0)); ctx.lineTo(c.width-pad.r, ry(0)); ctx.stroke();
  r.fits.forEach((item,i) => line(item.arrays.x, item.arrays.residual, colors[i % colors.length], item.choice.key === fit.choice.key ? 2.0 : 1.0, "residual"));
  ctx.fillStyle = "#18202a"; ctx.font = "14px Arial"; ctx.fillText(`${{fit.choice.key}} {curve_label} / baseline / fitted / components`, pad.l, 18);
  ctx.fillText(`Residual overlay for ${{r.fits.length}} primary models, fixed axes`, pad.l, 435);
  ctx.fillText(`${{fmt(ymin,1)}}`, 8, split); ctx.fillText(`${{fmt(ymax,1)}}`, 8, pad.t + 8);
  ctx.fillText(`${{fmt(-rmax,1)}}`, 8, h2bot); ctx.fillText(`${{fmt(rmax,1)}}`, 8, h2top + 8);
  ctx.fillText("Raman shift (cm⁻¹)", c.width/2-60, 616);
  ctx.save(); ctx.translate(18, 245); ctx.rotate(-Math.PI/2); ctx.fillText("counts", 0, 0); ctx.restore();
  ctx.save(); ctx.translate(18, 535); ctx.rotate(-Math.PI/2); ctx.fillText("residual counts", 0, 0); ctx.restore();
  r.fits.forEach((item,i) => {{
    const columns = Math.max(1, Math.floor((c.width - pad.l - pad.r) / 245));
    const lx = pad.l + (i % columns) * 245, ly = 456 + Math.floor(i / columns) * 15;
    ctx.fillStyle = colors[i % colors.length]; ctx.fillRect(lx, ly, 12, 3);
    ctx.fillStyle = "#18202a"; ctx.font = "12px Arial"; ctx.fillText(item.choice.key, lx + 18, ly + 4);
  }});
}}
function table(node, headers, rows) {{
  node.innerHTML = "";
  const tr = document.createElement("tr"); headers.forEach(h => {{ const th = document.createElement("th"); th.textContent = h; tr.appendChild(th); }}); node.appendChild(tr);
  rows.forEach(row => {{ const tr = document.createElement("tr"); row.forEach(cell => {{ const td = document.createElement("td"); td.textContent = cell; tr.appendChild(td); }}); node.appendChild(tr); }});
}}
function renderRecord() {{
  const r = currentRecord();
  if (!r) {{
    document.getElementById("record-title").textContent = "No record selected";
    document.getElementById("record-note").textContent = "No spectra match the current filters.";
    document.getElementById("metrics").innerHTML = "";
    document.getElementById("optimization-note").textContent = "";
    table(document.getElementById("models"), ["model"], []);
    table(document.getElementById("components"), ["model"], []);
    table(document.getElementById("sensitivity"), ["model"], []);
    document.getElementById("plot").getContext("2d").clearRect(0,0,1200,620);
    return;
  }}
  document.getElementById("record-title").textContent = `${{r.metal}} · ${{r.spot}} · ${{voltageDisplay(r)}}`;
  document.getElementById("record-note").textContent = `${{r.filepath}} · ${{r.id}} · ${{r.status}}. ${{r.notes.join(" ")}}`;
  const maxRounds = r.settings.max_optimization_rounds;
  document.getElementById("optimization-note").textContent =
    `${{maxRounds === undefined ? "Maximum optimization rounds not recorded." : `Maximum ${{maxRounds}} optimization rounds per primary or sensitivity fit.`}} ` +
    "Optimization stops when eligible or at the round limit; eligibility is not guaranteed. " +
    "Eligibility thresholds stay unchanged, and all flags remain visible. A primary fit can still require review after sensitivity checks.";
  const f = selectedFit(r);
  document.getElementById("metrics").innerHTML = [
    ["Preferred", r.preferred_model || (r.preferred_component_count ? `${{r.preferred_component_count}} components` : "review")],
    ["RMSE", f ? fmt(f.rmse_counts,2) : ""],
    ["AICc", f ? fmt(f.aicc,2) : ""],
    ["Selected model drift (cm⁻¹)", fmt(selectedModelDrift(r, f),3)],
  ].map(m => `<div class="metric"><strong>${{m[0]}}</strong><span>${{m[1]}}</span></div>`).join("");
  table(document.getElementById("models"), ["model","status","rounds","stopped","AICc","BIC","RMSE","rho1","centers","FWHM","flags"], r.fits.map(f => [
    f.choice.key, f.eligible ? "eligible" : (f.success ? "review" : "failed"), fmt(f.optimization_rounds,0), terminationLabel(f),
    fmt(f.aicc,2), fmt(f.bic,2), fmt(f.rmse_counts,2), fmt(f.residual_lag1,3),
    DATA.measurements[r.id][f.choice.key].centers_cm1.map(v => v[0]).join(", "), DATA.measurements[r.id][f.choice.key].fwhm_cm1.map(v => v[0]).join(", "), f.flags.join(", ")
  ]));
  const componentRows = [];
  for (const f of r.fits) f.centers_cm1.forEach((center, i) => componentRows.push([
    f.choice.key, (f.component_labels[i] || String(i+1)), f.component_identity_status, DATA.measurements[r.id][f.choice.key].centers_cm1[i][0], DATA.measurements[r.id][f.choice.key].fwhm_cm1[i][0], DATA.measurements[r.id][f.choice.key].component_areas[i][0],
    DATA.measurements[r.id][f.choice.key].centers_cm1[i][1], fmt(f.center_start_spans_cm1[i],3),
    (r.center_drifts_cm1[f.choice.key] || [])[i] === undefined ? "" : fmt(r.center_drifts_cm1[f.choice.key][i],3)
  ]));
  table(document.getElementById("components"), ["model","component","identity status","center","FWHM","area","local SE","start span","sensitivity drift"], componentRows);
  table(document.getElementById("sensitivity"), ["model","window (cm⁻¹)","background degree","status","rounds","stopped","AICc","BIC","centers","flags"], r.sensitivity_fits.map(f => [
    f.choice.key, f.bounds_cm1.map(v => fmt(v,0)).join("–"), f.baseline_degree,
    f.eligible ? "eligible" : (f.success ? "review" : "failed"), fmt(f.optimization_rounds,0), terminationLabel(f),
    fmt(f.aicc,2), fmt(f.bic,2), f.centers_cm1.map(v => fmt(v,2)).join(", "), f.flags.join(", ")
  ]));
  draw(r);
}}
renderList();
{extra_script}
</script>
</body>
</html>
"""


def cpa_band_result_payload(result: CPABandResult) -> dict[str, object]:
    """Return the reporter's complete immutable-input projection for one result.

    This adapter performs no fitting and lets session publication retain the
    exact model/native/residual evidence that the established CPA reporter uses.
    """
    if not isinstance(result, CPABandResult):
        raise TypeError("result must be CPABandResult.")
    return _record_payload(result)


def render_cpa_band_report(
    results: list[CPABandResult],
    *,
    voltage_independent_context: Mapping[str, object] | None = None,
) -> str:
    """Render established CPA HTML from precomputed results without writing files."""
    if not results:
        raise ValueError("CPA band report requires at least one result.")
    records = [_record_payload(result) for result in results]
    model_sets = [
        tuple(str(fit["choice"]["key"]) for fit in record["fits"])
        for record in records
    ]
    if len(set(model_sets)) != 1:
        raise ValueError("A CPA report cannot mix primary model sets.")
    model_keys = model_sets[0]
    manifest: dict[str, object] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "type": "sers-cpa-band-report",
        "generated_at": None,
        "record_count": len(records),
        "model_keys": list(model_keys),
        "records": [
            {
                "id": record["id"],
                "filepath": record["filepath"],
                "status": record["status"],
                "preferred_model": record["preferred_model"],
                "input_sha256": record["input_sha256"],
                "settings": record["settings"],
            }
            for record in records
        ],
        "metrics": _report_metrics(records, model_keys),
        "notes": [
            "Frozen session projection of precomputed CPA results; no fit occurs during export.",
            "Component curves are empirical and do not establish chemical identities or Stark slopes.",
        ],
        "assets": [],
    }
    if voltage_independent_context is not None:
        manifest["voltage_independent_context"] = _plain_json(
            voltage_independent_context
        )
    return _render_html(manifest, records)


def save_cpa_band_report(
    results: list[CPABandResult],
    output_dir: Path,
    *,
    cancel_check: CancelCheck | None = None,
    voltage_independent_context: Mapping[str, object] | None = None,
) -> Path:
    _check_cancel(cancel_check)
    if not results:
        raise ValueError("CPA band report requires at least one result.")
    output = Path(output_dir).resolve(strict=False)
    index_path = output / "index.html"
    if index_path.exists():
        raise FileExistsError(f"CPA band report already exists: {index_path}")
    output.mkdir(parents=True, exist_ok=True)
    fallback_keys = None
    if voltage_independent_context is not None:
        count = voltage_independent_context.get("maximum_component_count")
        if type(count) is not int or count < 1:
            raise ValueError("Voltage-independent reports require a positive maximum component count.")
        fallback_keys = tuple(
            f"{choice.family}/{choice.component_count}" for choice in voltage_independent_models(count)
        )

    record_payloads: list[dict[str, object]] = []
    for result in results:
        _check_cancel(cancel_check)
        record_payloads.append(_record_payload(result, fallback_keys))
    model_rows = _model_rows(results)
    component_rows = _component_rows(results)
    record_model_sets = [
        frozenset(str(fit["choice"]["key"]) for fit in record["fits"])
        for record in record_payloads
    ]
    supported = {frozenset(fallback_keys)} if fallback_keys is not None else _SUPPORTED_MODEL_KEY_SETS
    if any(keys not in supported for keys in record_model_sets) or any(
        len(record["fits"]) != len(keys) for record, keys in zip(record_payloads, record_model_sets)
    ):
        raise ValueError("Each CPA record must contain a supported primary model set.")
    if len(set(record_model_sets)) != 1:
        raise ValueError("A CPA report cannot mix legacy and current primary model sets.")
    model_keys = fallback_keys or tuple(key for key in _MODEL_KEYS if key in record_model_sets[0])

    manifest: dict[str, object] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "type": "sers-cpa-band-report",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
        "record_count": len(record_payloads),
        "model_keys": list(model_keys),
        "records": [
            {
                "id": record["id"],
                "metal": record["metal"],
                "spot": record["spot"],
                "voltage": record["voltage"],
                "voltage_label": record["voltage_label"],
                "is_voltage_applied": record["is_voltage_applied"],
                "status": record["status"],
                "preferred_model": record["preferred_model"],
                "preferred_component_count": record["preferred_component_count"],
                "input_sha256": record["input_sha256"],
                "fit_window_array_sha256": record["fit_window_array_sha256"],
                "settings": record["settings"],
                "missing_primary_models": record["missing_primary_models"],
            }
            for record in record_payloads
        ],
        "metrics": _report_metrics(record_payloads, model_keys),
        "notes": [
            "One-component centers are effective envelope centers, not resolved normal-mode centers.",
            "Multi-component curves are empirical and must not be interpreted as chemical or adsorption-site assignments.",
            "Branch labels are post-fit continuity labels from independent spectra, not a joint fit or a center-potential law.",
            "Center standard errors are local conditional errors; baseline/window drift is reported separately.",
        ],
        "assets": [],
    }
    if voltage_independent_context is not None:
        manifest["voltage_independent_context"] = _plain_json(voltage_independent_context)

    tmp_manifest = output / ".manifest.json.tmp"
    tmp_records = output / ".records.json.tmp"
    tmp_models = output / ".models.csv.tmp"
    tmp_components = output / ".components.csv.tmp"
    tmp_index = output / ".index.html.tmp"
    final_manifest = output / "manifest.json"
    final_records = output / "records.json"
    final_models = output / "models.csv"
    final_components = output / "components.csv"
    tmp_paths = (tmp_manifest, tmp_records, tmp_models, tmp_components, tmp_index)
    try:
        _check_cancel(cancel_check)
        _write_csv_tmp(tmp_models, model_rows)
        _check_cancel(cancel_check)
        _write_csv_tmp(tmp_components, component_rows)
        _check_cancel(cancel_check)
        _write_text_tmp(tmp_records, _json_text(record_payloads) + "\n")
        _check_cancel(cancel_check)
        manifest["assets"] = [
            _asset_descriptor(tmp_models, "models_csv", "models.csv"),
            _asset_descriptor(tmp_components, "components_csv", "components.csv"),
            _asset_descriptor(tmp_records, "records_json", "records.json"),
        ]
        _write_text_tmp(tmp_manifest, _json_text(manifest) + "\n")
        _check_cancel(cancel_check)
        html_text = _render_html(manifest, record_payloads)
        _write_text_tmp(tmp_index, html_text)
        _check_cancel(cancel_check)
        os.replace(tmp_models, final_models)
        os.replace(tmp_components, final_components)
        os.replace(tmp_records, final_records)
        os.replace(tmp_manifest, final_manifest)
        os.replace(tmp_index, index_path)
        return index_path
    finally:
        for path in tmp_paths:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
