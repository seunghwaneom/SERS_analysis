from __future__ import annotations

import html
import json
import os
import re
import secrets
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath

import numpy as np

from .display_formatting import format_measurement
from .assessment_reporting import _closed, _validate_json
from .cpa_band import (
    CPABandResult,
    CPABandSettings,
    _fit_is_identifiable,
    _record_identity,
    native_band_input_sha256,
    supports_voltage_independent_bounds,
    voltage_independent_models,
)
from .cpa_band_reporting import (
    _asset_descriptor,
    _check_cancel,
    _json_number,
    _json_text,
    _record_id,
    _write_csv_tmp,
    save_cpa_band_report,
)
from .plotting import _remove_export_tree
from .reporting import ReportManifestView, _assessment_payload, _plain_json
from .scenarios import analysis_plan_to_dict, archived_analysis_plan_from_dict
from .types import AnalysisPlanDraft, AnalysisResult, CancelCheck, SpectralRecord

REPORT_SCHEMA_VERSION = "sers-voltage-independent-report/v3"
_FINAL_STATE_SCHEMAS = {REPORT_SCHEMA_VERSION, "sers-voltage-independent-report/v2"}
_MANIFEST_NAME = "voltage_independent_manifest.json"
_REPORT_TYPE = "sers-voltage-independent-report"


def _content_hash(payload: Mapping[str, object]) -> str:
    return sha256(_json_text({key: value for key, value in payload.items() if key != "content_sha256"}).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> object:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        if len({key for key, _ in items}) != len(items):
            raise ValueError("Voltage-independent report contains duplicate JSON keys.")
        return dict(items)

    def constant(value: str) -> None:
        raise ValueError(f"Invalid JSON numeric constant: {value}.")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def _safe_asset_path(value: object, directory: Path | None = None) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Report asset path must be a nonempty relative path.")
    relative = PurePosixPath(value)
    if relative.is_absolute() or relative.as_posix() != value or any(
        part in {".", ".."} or part.endswith((".", " "))
        or re.search(r'[\\:<>"|?*\x00-\x1f]', part)
        for part in relative.parts
    ):
        raise ValueError("Unsafe report asset path.")
    path = Path(*relative.parts)
    if directory is not None:
        path = directory.joinpath(*relative.parts)
        current = directory
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("Report assets must not traverse symbolic links.")
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Report asset escapes its publication directory.")
    return path


def _voltage_rows(results: Iterable[CPABandResult]) -> list[dict[str, object]]:
    rows = []
    for result in results:
        for fit in result.fits:
            identifiable = (
                fit.component_identity_status == "tracked_post_fit"
                and result.is_voltage_applied and np.isfinite(result.voltage)
                and result.preferred_component_count == fit.choice.component_count
                and len(fit.component_labels) == fit.choice.component_count
                and _fit_is_identifiable(result, fit)
            )
            drift = result.center_drifts_cm1.get(fit.key, ())
            for index, center in enumerate(fit.centers_cm1):
                label = fit.component_labels[index] if index < len(fit.component_labels) else ""
                rows.append({
                    "record_id": _record_id(result), "filepath": result.filepath,
                    "metal": result.metal, "spot": result.spot,
                    "voltage": _json_number(result.voltage), "voltage_label": result.voltage_label,
                    "is_voltage_applied": result.is_voltage_applied,
                    "record_status": result.status, "preferred_component_count": result.preferred_component_count,
                    "model_key": fit.key, "component_count": fit.choice.component_count,
                    "component_index": index + 1, "component_label": label,
                    "identity_status": fit.component_identity_status,
                    "identity_note": fit.component_identity_note,
                    "track_id": _json_text([result.metal, result.spot, fit.key, label]) if identifiable and label else None,
                    "interpretation": "identified_empirical_continuity" if identifiable else "diagnostic_only_untracked",
                    "center_cm1": _json_number(center), "area_counts_cm1": _json_number(fit.component_areas[index]),
                    "fwhm_cm1": _json_number(fit.fwhm_cm1[index]),
                    "local_center_standard_error_cm1": _json_number(fit.center_standard_errors_cm1[index]),
                    "local_fwhm_standard_error_cm1": _json_number(fit.fwhm_standard_errors_cm1[index]) if index < len(fit.fwhm_standard_errors_cm1) else None,
                    "local_area_standard_error_counts_cm1": _json_number(fit.component_area_standard_errors[index]) if index < len(fit.component_area_standard_errors) else None,
                    "assignment_rms_cm1": _json_number(fit.assignment_rms_cm1),
                    "assignment_runner_up_rms_cm1": _json_number(fit.assignment_runner_up_rms_cm1),
                    "center_start_span_cm1": _json_number(fit.center_start_spans_cm1[index]),
                    "sensitivity_center_drift_cm1": _json_number(drift[index]) if index < len(drift) else None,
                    "flags": "|".join(fit.flags),
                })
    return rows


def _voltage_panel(context: Mapping[str, object]) -> tuple[str, str]:
    measurements = [
        {
            name: format_measurement(row[name], row[error_name])
            for name, error_name in (
                ("center_cm1", "local_center_standard_error_cm1"),
                ("area_counts_cm1", "local_area_standard_error_counts_cm1"),
                ("fwhm_cm1", "local_fwhm_standard_error_cm1"),
            )
        }
        for row in context.get("voltage_rows", ())
    ]
    evidence = html.escape(json.dumps({key: context[key] for key in (
        "region", "global_assessment_input_sha256", "global_rejection_reasons", "maximum_component_count", "independent_policy",
    )}, ensure_ascii=False, indent=2))
    panel = f'''<h2>Voltage-independent fallback evidence</h2>
<p class="note">The original global rejection is unchanged. All spectra and replicates are independent; no averaging, global covariance, or Stark slope is inferred. Branches are empirical continuity labels, not chemical identities. OCV and missing-voltage records remain in the tables and native-fit selector, not on an applied-voltage axis.</p>
<details><summary>Original global rejection, exact scope hash and independent settings</summary><pre style="white-space:pre-wrap">{evidence}</pre></details>
<h3>Centers, component area and FWHM versus applied voltage</h3>
<p class="note">Colored lines connect identifiable branches only within the same metal, spot, model/count and uninterrupted segment. Hollow gray points are diagnostic-only fits, not asserted tracks. Gaps, count changes, ambiguous identities and replicate voltages are not bridged. Local SE is conditional and is not a global covariance estimate; background/window sensitivity is separate.</p>
<div class="plot-wrap"><canvas id="voltage-plot" width="1200" height="620"></canvas></div>
<div id="voltage-legend" class="note"></div>
<table id="voltage-components"></table>
<p><a href="voltage_components.csv">Download all voltage-component diagnostics (CSV)</a> · <a href="../../index.html">Return to fallback overview and record-error ledger</a></p>'''
    script = "const voltageMeasurements = " + _json_text(measurements) + ";\n" + r'''
const voltageRows = DATA.manifest.voltage_independent_context.voltage_rows;
function renderVoltageAnalysis() {
  const key = model.value || currentRecord()?.preferred_model || selectedFit(currentRecord() || {fits:[]})?.choice.key;
  const items = voltageRows.filter(r => (!metal.value || r.metal === metal.value) && (!spot.value || r.spot === spot.value) && (!key || r.model_key === key));
  table(document.getElementById("voltage-components"), ["record / replicate", "metal", "spot", "voltage", "model", "component", "identity", "interpretation", "center cm⁻¹", "area counts·cm⁻¹", "FWHM cm⁻¹", "local center SE", "local area SE", "local FWHM SE", "start span", "sensitivity drift", "assignment RMS", "runner-up RMS", "flags / identity note"], items.map(r => {
    const d = voltageMeasurements[voltageRows.indexOf(r)];
    return [r.filepath + " · " + r.record_id, r.metal, r.spot, r.voltage_label || (r.voltage === null ? "missing voltage" : fmt(r.voltage,3)), r.model_key, r.component_label || r.component_index, r.identity_status, r.interpretation,
      d.center_cm1[0], d.area_counts_cm1[0], d.fwhm_cm1[0],
      d.center_cm1[1], d.area_counts_cm1[1], d.fwhm_cm1[1],
      fmt(r.center_start_span_cm1,3), fmt(r.sensitivity_center_drift_cm1,3), fmt(r.assignment_rms_cm1,3), fmt(r.assignment_runner_up_rms_cm1,3), r.flags + " " + r.identity_note];
  }));
  const canvas = document.getElementById("voltage-plot"), ctx = canvas.getContext("2d");
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const applied = items.filter(r => r.is_voltage_applied && Number.isFinite(r.voltage));
  const metrics = [["center_cm1", "Center (cm⁻¹)"], ["area_counts_cm1", "Area (counts·cm⁻¹)"], ["fwhm_cm1", "FWHM (cm⁻¹)"]];
  const colors = ["#2454a6", "#00876c", "#9b5c00", "#7a3db8", "#b42318"];
  const trackKeys = [...new Set(applied.map(r => r.track_id).filter(Boolean))];
  const legend = document.getElementById("voltage-legend"); legend.replaceChildren();
  if (!trackKeys.length) legend.textContent = "No identifiable branches for this model/filter; plotted values are diagnostic-only independent fits.";
  trackKeys.forEach((key,index) => {
    const item = document.createElement("span"); item.style.color = colors[index % colors.length]; item.style.marginRight = "16px";
    item.textContent = JSON.parse(key).join(" · "); legend.appendChild(item);
  });
  metrics.forEach(([field,label], panel) => {
    const rows = applied.filter(r => Number.isFinite(r[field]));
    const top = 32 + panel*194, bottom = top + 140, left = 100, right = 1160;
    ctx.fillStyle = "#18202a"; ctx.font = "13px Arial"; ctx.fillText(`${label} · ${key || "all models"}`, left, top-12);
    if (!rows.length) { ctx.fillText("No applied-voltage data for this model/filter", left, top+45); return; }
    let xmin = Math.min(...rows.map(r=>r.voltage)), xmax = Math.max(...rows.map(r=>r.voltage));
    let ymin = Math.min(...rows.map(r=>r[field])), ymax = Math.max(...rows.map(r=>r[field]));
    if (xmin === xmax) { xmin -= 0.1; xmax += 0.1; }
    const delta = Math.max((ymax-ymin)*0.1, 0.01); ymin -= delta; ymax += delta;
    const sx = v => left+(v-xmin)/(xmax-xmin)*(right-left), sy = v => bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
    ctx.strokeStyle = "#d0d7e2"; ctx.strokeRect(left,top,right-left,bottom-top);
    for(let i=0;i<5;i++) { const v=xmin+i*(xmax-xmin)/4; ctx.fillText(fmt(v,2), sx(v)-12,bottom+16); }
    ctx.fillText(fmt(ymin,2),5,bottom); ctx.fillText(fmt(ymax,2),5,top+8);
    rows.forEach(r=>{ctx.strokeStyle=r.track_id?colors[trackKeys.indexOf(r.track_id)%colors.length]:"#98a2b3"; ctx.beginPath(); ctx.arc(sx(r.voltage),sy(r[field]),3,0,Math.PI*2); ctx.stroke();});
    trackKeys.forEach((track,index)=>{
      const series=rows.filter(r=>r.track_id===track).sort((a,b)=>a.voltage-b.voltage);
      ctx.strokeStyle=colors[index%colors.length]; ctx.beginPath();
      series.forEach((r,i)=>{if(i)ctx.lineTo(sx(r.voltage),sy(r[field]));else ctx.moveTo(sx(r.voltage),sy(r[field]));});ctx.stroke();
    });
  });
  ctx.fillText("Applied potential (V); unconnected gray points are diagnostic only",100,617);
}
for(const control of [metal,spot,voltage,model]) control.addEventListener("change",renderVoltageAnalysis);
document.getElementById("records").addEventListener("click",renderVoltageAnalysis);
renderVoltageAnalysis();
'''
    return panel, script


def _render_root(manifest: Mapping[str, object]) -> str:
    escape = lambda value: html.escape(str(value))
    finalized = manifest.get("voltage_independent_finalized", False)
    title = "Final independent analysis" if finalized else "Assessed independent analysis"
    state = (
        "Completed native fits are finalized as independent diagnostic results, "
        "not as an approved global model or component count."
        if finalized else
        "Independent fits have been assessed but have not entered Final analysis."
    )
    final_regions = ", ".join(manifest.get("finalized_region_ids", ())) or "None"
    unresolved_regions = ", ".join(manifest.get("unresolved_region_ids", ())) or "None"
    regions = []
    for region in manifest["regions"]:
        rows = []
        for entry in region["record_ledger"]:
            source = next(item for item in manifest["sources"] if item["source_id"] == entry["source_id"])
            rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in (
                source["filepath"], source["source_id"], source["metal"], source["spot"],
                source["voltage_label"] or source["voltage"], source["is_voltage_applied"],
                entry["status"], entry.get("preferred_model") or "review", entry.get("preferred_component_count") or "review",
                ", ".join(map(str, entry.get("review_component_counts", []))), entry.get("error", ""),
            )) + "</tr>")
        link = f'<a href="{escape(region["report_path"])}">Open native fits, residuals, sensitivity and voltage-dependent multi-peak analysis</a>' if region["report_path"] else "No independent fits succeeded; see the complete error ledger below."
        regions.append(f'''<section><h2>{escape(region["region"]["region_id"])} · {escape(region["region"]["bounds_cm1"])} cm⁻¹</h2>
<p>{link}</p><p><strong>Global rejection:</strong> {escape(", ".join(region["global_rejection_reasons"]))}</p>
<p>Original global assessment input SHA-256: <code>{escape(region["global_assessment_input_sha256"])}</code></p>
<p>Independent counts 1–{region["maximum_component_count"]}, symmetric and asymmetric pseudo-Voigt families. {escape(region["summary"])}</p>
<details><summary>Exact independent fitting settings</summary><pre>{escape(json.dumps(region["independent_policy"], ensure_ascii=False, indent=2))}</pre></details>
<table><thead><tr>{"".join(f"<th>{value}</th>" for value in ("Native source / replicate", "Source ID", "Metal", "Spot", "Voltage / OCV", "Applied", "Status", "Preferred model", "Preferred count", "Review counts", "Record error"))}</tr></thead><tbody>{"".join(rows)}</tbody></table></section>''')
    audit = escape(json.dumps({"draft": manifest["draft"], "global_assessments": manifest["global_assessments"], "diagnostics": manifest["diagnostics"]}, ensure_ascii=False, indent=2))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · voltage-independent fallback</title>
<style>body{{font:15px Arial,sans-serif;margin:24px;background:#f5f7fb;color:#18202a}}section{{background:white;padding:20px;margin:20px 0;border:1px solid #d8dee8;border-radius:6px;overflow:auto}}table{{border-collapse:collapse;font-size:12px;white-space:nowrap}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}code{{overflow-wrap:anywhere}}</style></head><body>
<h1>{title} · native multi-peak analysis</h1>
<p><strong>{state}</strong> No numerical fits are rerun by finalization. Per-record errors and review requirements remain unchanged.</p>
<p><strong>Independent final regions:</strong> {escape(final_regions)}<br><strong>Selected regions not finalized:</strong> {escape(unresolved_regions)}</p>
<p><strong>This is not a global fit.</strong> The original assessed draft remains unresolved and global no-eligible recommendations are unchanged. Each spectrum is fitted independently on its audited preprocessed native ROI with a simultaneous background; original raw measurements are archived separately; the independent 80 cm⁻¹ width limit and bounded optimization are not changes to the global profile.</p>
<p>No global covariance, chemical branch identity, averaging of replicates, or Stark slopes are asserted. Review-only and failed spectra remain visible. Local center SE and baseline/window sensitivity have different meanings and are exported separately.</p>
<p><a href="{_MANIFEST_NAME}">Immutable report manifest</a> · <a href="record_ledger.csv">Complete per-region record ledger (CSV)</a></p>
{"".join(regions)}<section><h2>Original global assessment audit (all selected regions)</h2><details><summary>Original draft, recommendations, acquisition profile and diagnostics</summary><pre>{audit}</pre></details></section></body></html>'''


def write_voltage_independent_report(
    result: AnalysisResult, output_dir: str | Path, *, cancel_check: CancelCheck | None = None,
) -> Path:
    """Publish precomputed fallback results without resolving or rerunning global fits."""
    if not isinstance(result, AnalysisResult) or not result.voltage_independent_results or result.draft is None or result.plan is not None:
        raise ValueError("Voltage-independent reporting requires a draft with precomputed fallback results.")
    result = replace(result)
    output = Path(output_dir).absolute()
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Report destination already contains data: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".{output.name}.voltage-independent-staging-{secrets.token_hex(8)}"
    published = False
    try:
        _check_cancel(cancel_check)
        stage.mkdir()
        (stage / "native").mkdir()
        (stage / "working").mkdir()
        working_by_path = {record.filepath: record for record in result.records}
        sources, native_assets = [], []
        for index, record in enumerate(result.raw_records):
            _check_cancel(cancel_check)
            x, y = np.asarray(record.wavenumbers, dtype="<f8"), np.asarray(record.intensities, dtype="<f8")
            native_sha = native_band_input_sha256(x, y)
            metal, spot = _record_identity(record, require_cpa=False)
            applied = bool(record.metadata.get("is_voltage_applied", True))
            label = str(record.metadata.get("voltage_label", f"{record.voltage:g} V" if applied else "OCV"))
            source_id = f"source-{index + 1:04d}"
            relative = f"native/{source_id}.npz"
            np.savez(stage / relative, x=x, raw_y=y)
            native_assets.append(_asset_descriptor(stage / relative, "native_spectrum", relative))
            working = working_by_path[record.filepath]
            working_relative = f"working/{source_id}.npz"
            np.savez(stage / working_relative, x=np.asarray(working.wavenumbers, dtype="<f8"),
                     working_y=np.asarray(working.intensities, dtype="<f8"))
            native_assets.append(_asset_descriptor(stage / working_relative, "working_spectrum", working_relative))
            sources.append({
                "source_id": source_id, "filepath": record.filepath, "metal": metal, "spot": spot,
                "voltage": _json_number(record.voltage), "voltage_label": label, "is_voltage_applied": applied,
                "replicate_suffix": record.suffix, "input_sha256": native_sha, "native_asset": relative,
                "working_input_sha256": native_band_input_sha256(working.wavenumbers, working.intensities),
                "working_asset": working_relative,
                "record_datetime": record.datetime.isoformat() if record.datetime else None,
                "spot_folder": record.spot_folder, "spot_letter": record.spot_letter,
                "raw_metadata": _plain_json(record.metadata),
                "working_metadata": _plain_json(working.metadata),
            })
        if not sources or len({item["filepath"] for item in sources}) != len(sources):
            raise ValueError("Fallback source ledger requires distinct native record paths.")
        by_path = {item["filepath"]: item for item in sources}
        finalized_region_ids = [
            fallback.region.region_id for fallback in result.voltage_independent_results
            if result.voltage_independent_finalized and fallback.records
        ]
        finalized_region_set = set(finalized_region_ids)
        manifest = {
            "schema_version": REPORT_SCHEMA_VERSION, "type": _REPORT_TYPE,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "analysis_kind": "voltage_independent_fallback", "global_decision_state": "unresolved",
            "voltage_independent_finalized": result.voltage_independent_finalized,
            "finalized_region_ids": finalized_region_ids,
            "unresolved_region_ids": [
                region.region_id for region in result.draft.selected_regions
                if region.region_id not in finalized_region_set
            ],
            "draft": analysis_plan_to_dict(result.draft),
            "global_assessments": [_assessment_payload(item) for item in result.draft.recommendations],
            "diagnostics": _plain_json(result.diagnostics), "sources": sources, "regions": [], "assets": [],
        }
        assets = native_assets
        all_ledger = []
        for region_index, fallback in enumerate(result.voltage_independent_results):
            _check_cancel(cancel_check)
            count = len(fallback.region.candidate_ids)
            fits_by_path = {item.filepath: item for item in fallback.records}
            errors = dict(fallback.record_errors)
            if len(fits_by_path) != len(fallback.records) or len(errors) != len(fallback.record_errors) or set(fits_by_path) & set(errors) or set(fits_by_path) | set(errors) != set(by_path):
                raise ValueError("Every native source requires exactly one independent result or record error per region.")
            settings = [_plain_json(asdict(item.settings)) for item in fallback.records]
            defaults = CPABandSettings(bounds_cm1=fallback.region.bounds_cm1)
            policy = {
                "engine": "cpa_band", "input": "audited_preprocessed_native_spectrum", "maximum_fwhm_cm1": defaults.maximum_fwhm_cm1,
                "maximum_optimization_rounds": defaults.max_optimization_rounds, "primary_background_degree": 1,
                "default_settings": _plain_json(asdict(defaults)),
                "sensitivity_background_degrees": [1, 2], "narrow_window_cm1": [max(fallback.region.bounds_cm1[0], 1940.0), min(fallback.region.bounds_cm1[1], 2090.0)],
                "record_settings": settings,
            }
            ledger = []
            for source in sources:
                entry = {"source_id": source["source_id"], "input_sha256": source["input_sha256"],
                         "working_input_sha256": source["working_input_sha256"]}
                fit_result = fits_by_path.get(source["filepath"])
                if fit_result is None:
                    entry.update(status="record_error", error=errors[source["filepath"]])
                else:
                    if fit_result.input_sha256 != source["working_input_sha256"] or tuple(fit_result.settings.bounds_cm1) != fallback.region.bounds_cm1:
                        raise ValueError("Independent fit source hash or exact ROI does not match its preprocessed native record.")
                    entry.update(record_id=_record_id(fit_result), status=fit_result.status,
                                 preferred_model=fit_result.preferred_model, preferred_component_count=fit_result.preferred_component_count,
                                 review_component_counts=sorted({fit.choice.component_count for fit in fit_result.fits if not fit.eligible or fit.choice.component_count != fit_result.preferred_component_count}))
                ledger.append(entry)
                all_ledger.append({"region_id": fallback.region.region_id, **source, "status": entry["status"],
                                   "preferred_model": entry.get("preferred_model"), "preferred_component_count": entry.get("preferred_component_count"),
                                   "review_component_counts": _json_text(entry.get("review_component_counts", [])), "error": entry.get("error", "")})
            folder = f"regions/region-{region_index + 1:04d}"
            context = {
                "region": _plain_json(asdict(fallback.region)),
                "global_assessment_input_sha256": fallback.global_assessment_input_sha256,
                "global_rejection_reasons": list(fallback.global_rejection_reasons),
                "maximum_component_count": count, "independent_policy": policy,
                "voltage_rows": _voltage_rows(fallback.records),
            }
            report_path = None
            if fallback.records:
                save_cpa_band_report(list(fallback.records), stage / folder, cancel_check=cancel_check, voltage_independent_context=context)
                _write_csv_tmp(stage / folder / "voltage_components.csv", context["voltage_rows"])
                report_path = f"{folder}/index.html"
                for name, kind in (("index.html", "region_report"), ("manifest.json", "region_manifest"), ("records.json", "region_records"), ("models.csv", "model_diagnostics"), ("components.csv", "component_diagnostics"), ("voltage_components.csv", "voltage_components")):
                    relative = f"{folder}/{name}"
                    assets.append(_asset_descriptor(stage / relative, kind, relative))
            manifest["regions"].append({
                **{key: value for key, value in context.items() if key != "voltage_rows"},
                "report_path": report_path, "record_ledger": ledger,
                "summary": dict(Counter(entry["status"] for entry in ledger)),
            })
        _write_csv_tmp(stage / "record_ledger.csv", all_ledger)
        (stage / "index.html").write_text(_render_root(manifest), encoding="utf-8", newline="\n")
        assets.extend(_asset_descriptor(stage / name, kind, name) for name, kind in (("index.html", "fallback_overview"), ("record_ledger.csv", "record_ledger")))
        manifest["assets"] = assets
        manifest["content_sha256"] = _content_hash(manifest)
        (stage / _MANIFEST_NAME).write_text(_json_text(manifest) + "\n", encoding="utf-8", newline="\n")
        load_voltage_independent_report_manifest(stage, cancel_check=cancel_check)
        _check_cancel(cancel_check)
        if output.exists():
            output.rmdir()  # Only an empty destination is allowed; concurrent writes abort publication.
        os.rename(stage, output)
        published = True
        return output / "index.html"
    finally:
        if not published and stage.exists():
            _remove_export_tree(stage, ignore_errors=True)


def _validate_fit_arrays(fit: Mapping[str, object], native: tuple[np.ndarray, np.ndarray]) -> None:
    arrays, hashes = fit["arrays"], fit["array_sha256"]
    for name in ("x", "raw_y", "baseline", "components", "fitted_y", "residual", "parameters", "baseline_coefficients"):
        values = np.asarray(fit[name] if name in {"parameters", "baseline_coefficients"} else arrays[name], dtype="<f8")
        if not np.isfinite(values).all() or sha256(values.tobytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Independent fit {name} array SHA-256 mismatch.")
    x, raw = np.asarray(arrays["x"]), np.asarray(arrays["raw_y"])
    low, high = fit["bounds_cm1"]
    native_x, native_y = native
    mask = (native_x >= low) & (native_x <= high)
    if not np.array_equal(x, native_x[mask]) or not np.array_equal(raw, native_y[mask]):
        raise ValueError("Independent fit arrays are not the recorded native fit-input ROI.")
    if x.ndim != 1 or len(x) != fit["n_points"] or raw.shape != x.shape:
        raise ValueError("Independent fit arrays have inconsistent native dimensions.")
    components = np.asarray(arrays["components"])
    if components.shape != (fit["choice"]["component_count"], x.size):
        raise ValueError("Independent fit component dimensions do not match the model.")
    if not np.allclose(np.asarray(arrays["baseline"]) + components.sum(axis=0), arrays["fitted_y"], rtol=1e-12, atol=1e-10) or not np.array_equal(raw - np.asarray(arrays["fitted_y"]), np.asarray(arrays["residual"])):
        raise ValueError("Independent fit background/components/residual curves are inconsistent.")


def _validate_manifest(
    payload: Mapping[str, object], directory: Path | None, cancel_check: CancelCheck | None = None,
) -> Mapping[str, object]:
    fields = {"schema_version", "type", "generated_at", "analysis_kind", "global_decision_state", "draft", "global_assessments", "diagnostics", "sources", "regions", "assets", "content_sha256"}
    if payload.get("schema_version") in _FINAL_STATE_SCHEMAS:
        fields |= {"voltage_independent_finalized", "finalized_region_ids", "unresolved_region_ids"}
    data = _closed(payload, "voltage-independent manifest", fields)
    _validate_json(data, "voltage-independent manifest")
    if data["schema_version"] not in {*_FINAL_STATE_SCHEMAS, "sers-voltage-independent-report/v1"} or data["type"] != _REPORT_TYPE or data["analysis_kind"] != "voltage_independent_fallback" or data["global_decision_state"] != "unresolved":
        raise ValueError("Unsupported voltage-independent manifest schema or analysis state.")
    if data["content_sha256"] != _content_hash(data):
        raise ValueError("Voltage-independent manifest content_sha256 mismatch.")
    finalized = data.get("voltage_independent_finalized", False)
    if type(finalized) is not bool:
        raise ValueError("Independent finalized status must be a boolean.")
    draft = archived_analysis_plan_from_dict(data["draft"])
    if not isinstance(draft, AnalysisPlanDraft) or draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Fallback manifest requires the original assessed draft.")
    if data["global_assessments"] != [_assessment_payload(item) for item in draft.recommendations]:
        raise ValueError("Global assessments do not match the original draft recommendations.")
    assets = {}
    for descriptor in data["assets"]:
        _check_cancel(cancel_check)
        asset = _closed(descriptor, "voltage-independent asset", {"kind", "path", "byte_size", "sha256"})
        path = _safe_asset_path(asset["path"], directory)
        key = asset["path"].casefold()
        if key in assets or type(asset["byte_size"]) is not int or asset["byte_size"] < 0 or not isinstance(asset["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
            raise ValueError("Invalid or duplicate voltage-independent asset descriptor.")
        assets[key] = asset
        if directory is not None:
            if not path.is_file() or _asset_descriptor(path, asset["kind"], asset["path"]) != dict(asset):
                raise ValueError(f"Voltage-independent asset byte size or SHA-256 mismatch: {asset['path']}")
    required_assets = {"index.html", "record_ledger.csv"}
    sources, natives = {}, {}
    has_working = data["schema_version"] == REPORT_SCHEMA_VERSION
    raw_records, working_records = [], []
    source_paths = set()
    for source in data["sources"]:
        source_fields = {"source_id", "filepath", "metal", "spot", "voltage", "voltage_label", "is_voltage_applied", "replicate_suffix", "input_sha256", "native_asset"}
        if has_working:
            source_fields |= {"working_input_sha256", "working_asset", "record_datetime", "spot_folder", "spot_letter", "raw_metadata", "working_metadata"}
        _closed(source, "native source", source_fields)
        if source["source_id"] in sources or source["filepath"] in source_paths or not re.fullmatch(r"[0-9a-f]{64}", source["input_sha256"]):
            raise ValueError("Invalid or duplicate native source identity.")
        sources[source["source_id"]] = source
        source_paths.add(source["filepath"])
        required_assets.add(source["native_asset"])
        if has_working:
            if not isinstance(source["working_input_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", source["working_input_sha256"]):
                raise ValueError("Invalid working source input SHA-256.")
            required_assets.add(source["working_asset"])
        if directory is not None:
            with np.load(_safe_asset_path(source["native_asset"], directory), allow_pickle=False) as archive:
                x, y = archive["x"], archive["raw_y"]
            if native_band_input_sha256(x, y) != source["input_sha256"]:
                raise ValueError("Native source input SHA-256 mismatch.")
            natives[source["source_id"]] = (x, y)
            if has_working:
                with np.load(_safe_asset_path(source["working_asset"], directory), allow_pickle=False) as archive:
                    working_x, working_y = archive["x"], archive["working_y"]
                if native_band_input_sha256(working_x, working_y) != source["working_input_sha256"]:
                    raise ValueError("Working source input SHA-256 mismatch.")
                record = SpectralRecord(
                    source["filepath"], datetime.fromisoformat(source["record_datetime"]) if source["record_datetime"] else None,
                    float(source["voltage"]) if source["voltage"] is not None else float("nan"),
                    source["replicate_suffix"], source["spot_folder"], source["spot_letter"],
                    x, y, dict(source["raw_metadata"]),
                )
                if (_record_identity(record, require_cpa=False) != (source["metal"], source["spot"])
                        or bool(record.metadata.get("is_voltage_applied", True)) != source["is_voltage_applied"]
                        or str(record.metadata.get("voltage_label", f"{record.voltage:g} V" if source["is_voltage_applied"] else "OCV")) != source["voltage_label"]):
                    raise ValueError("Archived raw identity does not match its source ledger.")
                raw_records.append(record)
                working_records.append(replace(record, wavenumbers=working_x, intensities=working_y,
                                               metadata=dict(source["working_metadata"])))
                natives[source["source_id"]] = (working_x, working_y)
    if has_working and directory is not None:
        from .pipeline import _validate_staged_working_evidence

        # Recompute preprocessing only from the original native archive and
        # frozen draft settings; never trust a coherently rehashed working array.
        _check_cancel(cancel_check)
        _validate_staged_working_evidence(raw_records, working_records, draft)
        _check_cancel(cancel_check)
    if not sources or not data["regions"]:
        raise ValueError("Fallback report requires native sources and regions.")
    recommendations = {item.region_id: item for item in draft.recommendations}
    selected = {item.region_id: item for item in draft.selected_regions}
    seen_regions = set()
    completed_regions = []
    for region in data["regions"]:
        _check_cancel(cancel_check)
        _closed(region, "fallback region", {"region", "global_assessment_input_sha256", "global_rejection_reasons", "maximum_component_count", "independent_policy", "report_path", "record_ledger", "summary"})
        region_id = region["region"]["region_id"]
        recommendation = recommendations.get(region_id)
        if region_id in seen_regions or recommendation is None or recommendation.status != "no_eligible_model" or any(item.eligible for item in recommendation.assessments):
            raise ValueError("Fallback region is not a uniquely rejected global region.")
        seen_regions.add(region_id)
        expected_reasons = sorted({reason for item in recommendation.assessments for reason in item.rejection_reasons})
        if region["region"] != _plain_json(asdict(selected[region_id])) or region["global_assessment_input_sha256"] != recommendation.assessment_input_sha256 or sorted(region["global_rejection_reasons"]) != expected_reasons:
            raise ValueError("Fallback scope, global rejection or input hash does not match its draft recommendation.")
        count = len(selected[region_id].candidate_ids)
        if region["maximum_component_count"] != count or count < 1:
            raise ValueError("Fallback component count does not match the selected pool.")
        expected_input_policy = "audited_preprocessed_native_spectrum" if has_working else "original_native_raw_spectrum"
        if region["independent_policy"].get("input") != expected_input_policy:
            raise ValueError("Independent input policy does not match its report schema.")
        ledger = region["record_ledger"]
        if len(ledger) != len(sources) or {item["source_id"] for item in ledger} != set(sources):
            raise ValueError("Fallback record ledger does not cover every native source exactly once.")
        if region["summary"] != dict(Counter(item["status"] for item in ledger)):
            raise ValueError("Fallback record summary does not match its ledger.")
        for entry in ledger:
            if entry["input_sha256"] != sources[entry["source_id"]]["input_sha256"]:
                raise ValueError("Fallback record ledger input hash mismatch.")
            if has_working and entry.get("working_input_sha256") != sources[entry["source_id"]]["working_input_sha256"]:
                raise ValueError("Fallback record ledger working input hash mismatch.")
            if entry["status"] == "record_error" and (not isinstance(entry.get("error"), str) or not entry["error"] or "record_id" in entry):
                raise ValueError("Fallback record error must contain an explicit error, not a fitted record.")
        fitted_entries = [item for item in ledger if item["status"] != "record_error"]
        if not fitted_entries:
            if region["report_path"] is not None:
                raise ValueError("An error-only region cannot reference a fitted report.")
            continue
        completed_regions.append(region_id)
        if not isinstance(region["report_path"], str):
            raise ValueError("Fitted fallback region is missing its native report.")
        folder = PurePosixPath(region["report_path"]).parent
        if PurePosixPath(region["report_path"]).name != "index.html":
            raise ValueError("Fallback region report must reference index.html.")
        required_assets.update(f"{folder}/{name}" for name in ("index.html", "manifest.json", "records.json", "models.csv", "components.csv", "voltage_components.csv"))
        if directory is None:
            continue
        child = _load_json(_safe_asset_path(f"{folder}/manifest.json", directory))
        records = _load_json(_safe_asset_path(f"{folder}/records.json", directory))
        expected_keys = [f"{choice.family}/{choice.component_count}" for choice in voltage_independent_models(count)]
        if child["model_keys"] != expected_keys or child["record_count"] != len(fitted_entries) or len(records) != len(fitted_entries):
            raise ValueError("Fallback region primary model/record coverage mismatch.")
        context = child["voltage_independent_context"]
        for key in ("region", "global_assessment_input_sha256", "global_rejection_reasons", "maximum_component_count", "independent_policy"):
            if context[key] != region[key]:
                raise ValueError("Fallback region context differs from its root evidence.")
        by_id = {item["id"]: item for item in records}
        if len(by_id) != len(records) or set(by_id) != {item.get("record_id") for item in fitted_entries}:
            raise ValueError("Fallback fitted records do not match the record ledger.")
        for entry in fitted_entries:
            record = by_id[entry["record_id"]]
            source = sources[entry["source_id"]]
            if any(record[key] != source[key] for key in ("filepath", "metal", "spot", "voltage", "voltage_label", "is_voltage_applied")) or any(record[key] != entry[key] for key in ("status", "preferred_model", "preferred_component_count")):
                raise ValueError("Fallback record identity or preferred/review evidence mismatch.")
            input_key = "working_input_sha256" if has_working else "input_sha256"
            if record["input_sha256"] != source[input_key]:
                raise ValueError("Fallback record fit input hash mismatch.")
            if [fit["choice"]["key"] for fit in record["fits"]] != expected_keys:
                raise ValueError("Fallback record lacks the full selected-count family comparison.")
            if record["settings"]["bounds_cm1"] != region["region"]["bounds_cm1"]:
                raise ValueError("Fallback record settings do not preserve the exact ROI.")
            for fit in record["fits"] + record["sensitivity_fits"]:
                _check_cancel(cancel_check)
                _validate_fit_arrays(fit, natives[entry["source_id"]])
    if data["schema_version"] in _FINAL_STATE_SCHEMAS:
        expected_regions = [
            region.region_id for region in draft.selected_regions
            if recommendations[region.region_id].status == "no_eligible_model"
            and recommendations[region.region_id].assessment_operation == "ready"
            and recommendations[region.region_id].assessment_input_sha256 is not None
            and region.candidate_ids
            and supports_voltage_independent_bounds(region.bounds_cm1)
        ]
        if [region["region"]["region_id"] for region in data["regions"]] != expected_regions:
            raise ValueError("Independent report regions must match rejected selected-region order.")
        finalized_region_ids = completed_regions if finalized else []
        finalized_region_set = set(finalized_region_ids)
        unresolved_region_ids = [
            region.region_id for region in draft.selected_regions
            if region.region_id not in finalized_region_set
        ]
        if finalized and not finalized_region_ids:
            raise ValueError("Independent final analysis requires completed native fits.")
        if data["finalized_region_ids"] != finalized_region_ids or data["unresolved_region_ids"] != unresolved_region_ids:
            raise ValueError("Independent final scope must preserve all other selected regions as unresolved.")
    if set(assets) != {path.casefold() for path in required_assets}:
        raise ValueError("Fallback manifest must cover exactly its referenced native/report assets.")
    return data


def load_voltage_independent_report_manifest(
    source: str | Path | Mapping[str, object], *, cancel_check: CancelCheck | None = None,
) -> ReportManifestView:
    """Read immutable evidence with solver-free replay; v1/v2 retain raw-fit semantics."""
    _check_cancel(cancel_check)
    directory = None
    if isinstance(source, Mapping):
        payload = _plain_json(source)
    else:
        path = Path(source)
        if path.is_dir():
            path = path / _MANIFEST_NAME
        elif path.name == "index.html":
            path = path.parent / _MANIFEST_NAME
        directory = path.parent
        if path.is_symlink():
            raise ValueError("Fallback manifest must not be a symbolic link.")
        payload = _load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("Voltage-independent manifest must contain an object.")
    try:
        validated = _validate_manifest(payload, directory, cancel_check)
    except (KeyError, TypeError, IndexError, OSError) as exc:
        raise ValueError(f"Invalid voltage-independent report evidence: {exc}") from exc
    return ReportManifestView(validated)
