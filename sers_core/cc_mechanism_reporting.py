from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Mapping

import numpy as np

from .types import CancelCheck

_MODEL_IDS = ("S-free", "E-ratio", "F-dark")
_BRANCHES = ("CC low", "CC high", "CN nuisance")
_COMPONENT_COLORS = ("#087f78", "#e4a13a", "#6854a2", "#b54949", "#4278a4", "#a46a9b", "#687d40", "#81634a")


def _csv_value(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _component_labels(payload: Mapping[str, Any]) -> tuple[str, ...]:
    labels = payload.get("component_labels", _BRANCHES)
    if (not isinstance(labels, (list, tuple)) or len(labels) < 2
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("CC report requires distinct labels for each selected component.")
    labels = tuple(labels)
    settings = payload.get("settings", {})
    bounds = settings.get("center_bounds_cm1")
    if bounds is not None and len(bounds) != len(labels):
        raise ValueError("CC report components must match the declared center bounds.")
    if settings.get("component_labels") is not None and tuple(settings["component_labels"]) != labels:
        raise ValueError("CC report component labels must match the declared settings.")
    return labels


def _validated_payload(result: Any) -> dict[str, Any]:
    payload = result.to_payload() if hasattr(result, "to_payload") else dict(result)
    if payload.get("schema_version") != "sers-cc-mechanism/v1":
        raise ValueError("Unsupported CC comparison schema.")
    models = payload.get("models", [])
    if len(models) != 3 or {m.get("model_id") for m in models} != set(_MODEL_IDS):
        raise ValueError("A CC comparison report requires all three competing models.")
    component_count = len(_component_labels(payload))
    source_records: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    provenance = payload.get("provenance", {})
    if "records" in provenance:
        snapshots = provenance["records"]
        if not isinstance(snapshots, list):
            raise ValueError("CC report source snapshots must be a list.")
        source_records = {}
        for snapshot in snapshots:
            if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("record_id"), str):
                raise ValueError("Invalid CC report source record identity.")
            record_id = snapshot["record_id"]
            if record_id in source_records:
                raise ValueError("Duplicate CC report source record identity.")
            source_x = np.asarray(snapshot.get("x"), dtype=float)
            source_y = np.asarray(snapshot.get("y"), dtype=float)
            if (source_x.ndim != 1 or source_x.size < 2 or source_y.shape != source_x.shape
                    or not np.isfinite(source_x).all() or not np.isfinite(source_y).all()):
                raise ValueError("CC report source snapshots require finite spectral arrays.")
            source_records[record_id] = (source_x, source_y)
    reference: dict[str, tuple[Any, ...]] | None = None
    for model in models:
        current: dict[str, tuple[Any, ...]] = {}
        for record in model.get("records", []):
            record_id = record["record_id"]
            if record_id in current:
                raise ValueError("Duplicate CC report record identity.")
            x = np.asarray(record["x"], dtype=float)
            if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
                raise ValueError("CC report requires finite native spectral arrays.")
            if not np.all(np.diff(x) > 0):
                raise ValueError("CC report native coordinates must be increasing.")
            for name in ("y", "noise_sigma", "baseline", "fitted", "residual"):
                value = np.asarray(record[name], dtype=float)
                if value.shape != x.shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid CC report {name} array for {record_id}.")
            if np.any(np.asarray(record["noise_sigma"]) <= 0):
                raise ValueError("CC report noise standard deviations must be positive.")
            if not np.allclose(np.asarray(record["y"]) - np.asarray(record["fitted"]), record["residual"], rtol=1e-8, atol=1e-8):
                raise ValueError("CC report residuals must equal observations minus fitted values.")
            indices = record.get("native_indices")
            if (not isinstance(indices, (list, tuple)) or len(indices) != x.size
                    or any(type(index) is not int or index < 0 for index in indices)
                    or any(right <= left for left, right in zip(indices, indices[1:]))):
                raise ValueError("CC report native_indices must be nonnegative, strictly increasing integers, one per sample.")
            if source_records is not None:
                source = source_records.get(record_id)
                if source is None:
                    raise ValueError(f"Missing CC report source snapshot for {record_id}.")
                source_x, source_y = source
                if indices[-1] >= source_x.size:
                    raise ValueError("CC report native_indices exceed the source snapshot.")
                if (not np.array_equal(source_x[indices], x)
                        or not np.array_equal(source_y[indices], np.asarray(record["y"]))):
                    raise ValueError("CC report native_indices do not reference the displayed source observations.")
            components = np.asarray(record["components"], dtype=float)
            if components.shape != (component_count, x.size) or not np.isfinite(components).all():
                raise ValueError("CC report requires one finite curve per declared component.")
            for name in ("centers_cm1", "areas", "fwhm_cm1"):
                value = np.asarray(record[name], dtype=float)
                if value.shape != (component_count,) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid CC report component {name}.")
            if not np.allclose(np.asarray(record["baseline"]) + components.sum(axis=0), record["fitted"], rtol=1e-8, atol=1e-8):
                raise ValueError("CC report component curves do not reconstruct the fit.")
            current[record_id] = (
                record["voltage"], tuple(record["x"]), tuple(record["y"]),
                tuple(record["noise_sigma"]), tuple(record["native_indices"]),
            )
        if current:
            if reference is None:
                reference = current
            elif current != reference:
                raise ValueError("Competing CC models must use identical native observations and noise.")
    if reference is None:
        raise ValueError("No numerical CC fit is available; no report was published.")
    # Reject NaN rather than silently changing failed computations to a number.
    json.dumps(payload, allow_nan=False)
    return payload


def _html_document(payload: Mapping[str, Any]) -> str:
    provenance = payload.get("provenance", {})
    review = payload.get("gui_selection", {}).get("peak_selection", {}).get("candidate_review", {})
    candidate_review = (
        "Candidate review: required; local support unavailable / not remeasured."
        if review.get("status") == "review_required" else "Candidate review: not recorded."
    )
    identity = html.escape(f"{provenance.get('metal', '')} / {provenance.get('spot', '')}")
    status = html.escape(str(payload.get("status", "unknown")))
    notes = "".join(f"<li>{html.escape(str(note))}</li>" for note in payload.get("notes", []))
    assumptions = "".join(f"<li>{html.escape(str(note))}</li>" for note in provenance.get("assumptions", []))
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    component_legend = "".join(
        f'<span style="--c:{_COMPONENT_COLORS[index % len(_COMPONENT_COLORS)]}">{html.escape(label)}</span>'
        for index, label in enumerate(_component_labels(payload))
    )
    values = {"IDENTITY": identity, "STATUS": status, "NOTES": notes, "ASSUMPTIONS": assumptions,
              "DATA": data, "COMPONENT_LEGEND": component_legend,
              "CANDIDATE_REVIEW": html.escape(candidate_review)}
    return re.sub(r"__(IDENTITY|STATUS|NOTES|ASSUMPTIONS|DATA|COMPONENT_LEGEND|CANDIDATE_REVIEW)__", lambda match: values[match[1]], _REPORT_HTML)


def _file_stamp(value: os.stat_result) -> tuple[int, int, int, int, int]:
    # Link creation changes ctime; inode identity, data timestamps and size do not.
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns


def _stream_digest(stream: BinaryIO) -> bytes:
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.digest()


def _remove_unchanged_publication(
    target: Path, stamp: tuple[int, int, int, int, int], digest: bytes,
) -> None:
    try:
        if _file_stamp(target.lstat()) != stamp:
            return
        with target.open("rb") as stream:
            if _file_stamp(os.fstat(stream.fileno())) != stamp or _stream_digest(stream) != digest:
                return
            if _file_stamp(os.fstat(stream.fileno())) != stamp:
                return
        # Best effort only: portable stat/unlink is not an atomic conditional unlink.
        if _file_stamp(target.lstat()) == stamp:
            target.unlink()
    except OSError:
        pass  # Missing, replaced or inaccessible entries must not mask the failure.


def save_cc_mechanism_report(
    result: Any,
    output_dir: str | Path,
    *,
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Publish a new standalone report; never overwrite an existing directory."""
    if cancel_check:
        cancel_check()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"CC report destination already exists: {output}")
    payload = _validated_payload(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".cc-report-", dir=output.parent))
    published: list[tuple[Path, tuple[int, int, int, int, int], bytes]] = []
    reserved = False
    try:
        (staging / "comparison.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        with (staging / "models.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            fields = ("model_id", "status", "n_points", "n_parameters", "chi2", "neg2_log_likelihood", "aicc", "bic", "flags")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for model in payload["models"]:
                writer.writerow({name: _csv_value("; ".join(model.get(name, [])) if name == "flags" else model.get(name)) for name in fields})
        with (staging / "components.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("model_id", "record_id", "voltage_V", "branch", "center_cm1", "full_line_area", "fwhm_cm1"))
            for model in payload["models"]:
                for record in model.get("records", []):
                    for index, branch in enumerate(_component_labels(payload)):
                        writer.writerow(tuple(_csv_value(value) for value in (
                            model["model_id"], record["record_id"], record["voltage"], branch,
                            record["centers_cm1"][index], record["areas"][index], record["fwhm_cm1"][index],
                        )))
        (staging / "index.html").write_text(_html_document(payload), encoding="utf-8")
        if cancel_check:
            cancel_check()
        # Reserve without replacement. Publish the entrypoint only after assets.
        output.mkdir(exist_ok=False)
        reserved = True
        for name in ("comparison.json", "models.csv", "components.csv", "index.html"):
            if cancel_check:
                cancel_check()
            target = output / name
            source = staging / name
            # Capture the private source before linking; a later target lookup may
            # already name another actor's replacement or modified file.
            with source.open("rb") as stream:
                stamp = _file_stamp(os.fstat(stream.fileno()))
                digest = _stream_digest(stream)
                if _file_stamp(os.fstat(stream.fileno())) != stamp:
                    raise OSError("CC report staging asset changed during publication.")
            os.link(source, target)
            published.append((target, stamp, digest))
    except BaseException:
        for target, stamp, digest in reversed(published):
            _remove_unchanged_publication(target, stamp, digest)
        if reserved:
            try:
                output.rmdir()
            except OSError:
                pass  # Never remove unrelated files created by another actor.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(staging)
    return output / "index.html"


_REPORT_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CC mechanism comparison</title><style>
:root{color-scheme:light;--ink:#163a37;--muted:#526965;--accent:#087f78;--orange:#e4a13a;--border:#cbd9d5}
*{box-sizing:border-box}body{margin:0;background:#f3f7f5;color:var(--ink);font:15px/1.5 system-ui,sans-serif}header{background:#163a37;color:white;padding:24px 4vw}header p{color:#b9cecb;margin:6px 0}main{max-width:1400px;margin:auto;padding:20px}section{background:white;border:1px solid var(--border);border-radius:6px;margin-bottom:18px;padding:20px}h1{margin:0;font-size:27px}h2{font-size:20px;margin:0 0 14px}h3{font-size:16px}a{color:var(--accent)}.warning{border-left:5px solid var(--orange)}.muted{color:var(--muted)}.controls{display:flex;gap:20px;flex-wrap:wrap;align-items:end;margin:12px 0}label{display:flex;flex-direction:column;gap:5px}select{font:inherit;padding:7px;max-width:min(650px,85vw);border:1px solid var(--border);background:white;color:var(--ink)}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid var(--border)}.scroll{overflow:auto}svg{display:block;width:100%;height:auto;border:1px solid #e0e8e4;background:white}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;max-height:420px;overflow:auto}.pill{display:inline-block;padding:3px 10px;background:#d6eae6;border-radius:4px}.legend{display:flex;flex-wrap:wrap;gap:18px;font-size:13px}.legend span:before{content:"";display:inline-block;width:16px;height:3px;background:var(--c);vertical-align:middle;margin-right:5px}@media(max-width:800px){main{padding:10px}section{padding:12px}}
</style></head><body><header><h1>CC mechanism comparison</h1><p>__IDENTITY__ · Native-spectrum joint fitting</p></header>
<main><section class="warning"><h2>Interpretation: <span class="pill">__STATUS__</span></h2><p id="candidate-review-status">__CANDIDATE_REVIEW__</p><p>This is a comparison of declared spectral models, not a molecular assignment. F-dark estimates are conditional on a dark combination state, constant coupling and constant relative optical response. Empirical areas are not adsorption populations.</p><ul>__NOTES__</ul><p><a href="comparison.json">Full JSON evidence</a> · <a href="models.csv">Model scores CSV</a> · <a href="components.csv">Components CSV</a></p></section>
<section><h2>Competing models</h2><p id="preference"></p><div class="scroll"><table id="scores"><thead><tr><th>Model</th><th>Status</th><th>n / k</th><th>χ²</th><th>AICc</th><th>BIC</th><th>Flags</th></tr></thead><tbody></tbody></table></div><p class="muted">Scores refer to found solutions on identical observations and noise. Convergence and basin reproducibility must be assessed before comparing small score differences.</p></section>
<section><h2>Native fit and residuals</h2><div class="controls"><label>Model<select id="model"></select></label><label>Record<select id="record"></select></label></div><p id="record-info" class="muted"></p><svg id="spectrum" viewBox="0 0 1000 360" role="img" aria-label="Native spectrum, fitted sum, background and selected components"></svg><div class="legend"><span style="--c:#83918e">Observed</span><span style="--c:#163a37">Fitted</span><span style="--c:#aa8370">Background</span>__COMPONENT_LEGEND__</div><svg id="residual" viewBox="0 0 1000 200" role="img" aria-label="Standardized residuals on measured native points"></svg></section>
<section><h2>Voltage response</h2><label>Quantity<select id="quantity"><option value="centers_cm1">Centers (cm⁻¹)</option><option value="areas">Full-line areas</option><option value="fwhm_cm1">FWHM (cm⁻¹)</option><option value="ratio">Observed high/low area ratio</option></select></label><svg id="trend" viewBox="0 0 1000 330" role="img" aria-label="Fitted branch properties versus applied voltage"></svg><p class="muted">Lines are model predictions through fitted records, not independent estimates of chemical identity or experimental reproducibility.</p></section>
<section><h2>Coupling and optical-response profile</h2><p id="profile-status"></p><svg id="profile" viewBox="0 0 900 400" role="img" aria-label="Joint g and log kappa profile with nuisance refitted"></svg><p class="muted">Contours use a nominal two-parameter likelihood reference, not calibrated coverage. Open boundaries, failed nodes and degeneracies require identification to be withheld. Hover over a cell for its conditional refit result.</p><details><summary>Full profile refit evidence</summary><pre id="profile-detail"></pre></details></section>
<section><h2>Assumptions and provenance</h2><ul>__ASSUMPTIONS__</ul><details><summary>Declared settings and input provenance</summary><pre id="settings"></pre></details><details><summary>Parameters and deterministic starts</summary><pre id="starts"></pre></details></section></main>
<script id="cc-data" type="application/json">__DATA__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('cc-data').textContent), ns='http://www.w3.org/2000/svg';
const palette=['#087f78','#e4a13a','#6854a2','#b54949','#4278a4','#a46a9b','#687d40','#81634a'];
const colors=(data.component_labels||['CC low','CC high','CN nuisance']).map((_,i)=>palette[i%palette.length]);
const byId=id=>document.getElementById(id), fmt=v=>typeof v==='number'&&Number.isFinite(v)?Number(v.toPrecision(7)).toString():'unavailable';
function element(tag,attrs={},text){const e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,String(v)));if(text!==undefined)e.textContent=text;return e;}
function text(svg,x,y,value,attrs={}){svg.append(element('text',{x,y,fill:'#526965','font-size':12,...attrs},value));}
function chart(id,series,xLabel,yLabel,windows){const svg=byId(id);svg.replaceChildren();const box=svg.viewBox.baseVal,w=box.width,h=box.height;
let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
for(const s of series){for(let i=0;i<s.x.length;i++){const x=s.x[i],y=s.y[i];if(!Number.isFinite(x)||!Number.isFinite(y))continue;if(x<xmin)xmin=x;if(x>xmax)xmax=x;if(y<ymin)ymin=y;if(y>ymax)ymax=y;}}
if(xmin===Infinity){text(svg,40,45,'No available numerical values');return;}
if(xmax===xmin){xmin-=.5;xmax+=.5;}const dy=ymax-ymin||1;ymin-=dy*.06;ymax+=dy*.06;
const X=x=>65+(x-xmin)/(xmax-xmin)*(w-90),Y=y=>20+(ymax-y)/(ymax-ymin)*(h-70);
for(let i=0;i<=5;i++){let x=xmin+i*(xmax-xmin)/5,y=ymin+i*(ymax-ymin)/5;svg.append(element('line',{x1:X(x),y1:20,x2:X(x),y2:h-50,stroke:'#e7eeeb'}));text(svg,X(x),h-30,Number(x.toPrecision(5)),{'text-anchor':'middle'});svg.append(element('line',{x1:65,y1:Y(y),x2:w-25,y2:Y(y),stroke:'#e7eeeb'}));text(svg,58,Y(y)+4,Number(y.toPrecision(4)),{'text-anchor':'end'});}
series.forEach(s=>{let d='',last=-99;for(let i=0;i<s.x.length;i++){const x=s.x[i],y=s.y[i];if(!Number.isFinite(x)||!Number.isFinite(y)){last=-99;continue;}let segment=windows?windows.findIndex(win=>x>=win[0]&&x<=win[1]):0;d+=(segment!==last?'M':'L')+X(x)+' '+Y(y)+' ';last=segment;}svg.append(element('path',{d,fill:'none',stroke:s.color,'stroke-width':s.width||1.6}));});text(svg,w/2,h-7,xLabel,{'text-anchor':'middle'});text(svg,70,15,yLabel);}
for(const model of data.models){const row=document.createElement('tr');[model.model_id,model.status,`${model.n_points} / ${model.n_parameters}`,fmt(model.chi2),fmt(model.aicc),fmt(model.bic),(model.flags||[]).join('; ')].forEach(v=>{const td=document.createElement('td');td.textContent=v;row.append(td);});byId('scores').tBodies[0].append(row);if(model.records.length){const opt=document.createElement('option');opt.value=model.model_id;opt.textContent=model.model_id;byId('model').append(opt);}}
byId('preference').textContent=data.preferred_model?`Descriptive IC preference: ${data.preferred_model} (not mechanism confirmation)`:'Descriptive IC preference: withheld / ambiguous';
function chosen(){return data.models.find(m=>m.model_id===byId('model').value);}
function updateRecords(){const old=byId('record').value;byId('record').replaceChildren();for(const r of chosen().records){const opt=document.createElement('option');opt.value=r.record_id;opt.textContent=`${r.voltage} V · ${r.record_id}`;byId('record').append(opt);}if([...byId('record').options].some(o=>o.value===old))byId('record').value=old;render();}
function render(){const model=chosen(),r=model.records.find(r=>r.record_id===byId('record').value);if(!r)return;byId('record-info').textContent=`${r.x.length} native samples · ${r.voltage} V · areas refer to full normalized line profiles`;
chart('spectrum',[{x:r.x,y:r.y,color:'#83918e',width:1},{x:r.x,y:r.fitted,color:'#163a37',width:2},{x:r.x,y:r.baseline,color:'#aa8370'},...r.components.map((y,i)=>({x:r.x,y,color:colors[i]}))],'Raman shift (cm⁻¹)','Intensity',data.settings.windows_cm1);
chart('residual',[{x:r.x,y:r.residual.map((v,i)=>v/r.noise_sigma[i]),color:'#087f78'}],'Raman shift (cm⁻¹)','Residual / declared σ',data.settings.windows_cm1);
const records=[...model.records].sort((a,b)=>a.voltage-b.voltage),x=records.map(r=>r.voltage),q=byId('quantity').value;
const series=q==='ratio'?[{x,y:records.map(r=>r.areas[0]>0?r.areas[1]/r.areas[0]:null),color:colors[1]}]:colors.map((color,i)=>({x,y:records.map(r=>r[q][i]),color}));chart('trend',series,'Applied voltage (V)',byId('quantity').selectedOptions[0].textContent);
byId('starts').textContent=JSON.stringify({model:model.model_id,parameters:model.parameters,starts:model.starts},null,2);}
const profile=data.profile||{};byId('profile-status').textContent=[profile.status||'not available',...(profile.flags||[]),'Cells show sampled parameter pairs at equal display spacing, not an interpolated confidence region.'].join(' · ');byId('profile-detail').textContent=JSON.stringify(profile,null,2);
const svg=byId('profile'),gs=profile.g_grid||[],ks=profile.log_kappa_grid||[],zs=profile.delta_chi2||[];
if(gs.length&&ks.length&&zs.length){const cw=700/ks.length,ch=280/gs.length,ref=profile.reference_delta_chi2||5.991464547107979;gs.forEach((g,i)=>ks.forEach((k,j)=>{const z=zs[i]?.[j],valid=Number.isFinite(z),within=valid&&z<=ref;const fill=!valid?'#e1e4e3':within?'#087f78':'#e9bf77';const cell=element('rect',{x:110+j*cw,y:25+i*ch,width:cw-2,height:ch-2,fill});cell.append(element('title',{},`g=${g} cm⁻¹, κ=${Math.exp(k)}, Δχ²=${fmt(z)}`));svg.append(cell);if(cw>65&&ch>25)text(svg,110+(j+.5)*cw,25+(i+.55)*ch,fmt(z),{'text-anchor':'middle',fill:within?'white':'#163a37'});}));gs.forEach((g,i)=>text(svg,100,25+(i+.6)*ch,fmt(g),{'text-anchor':'end'}));ks.forEach((k,j)=>text(svg,110+(j+.5)*cw,330,fmt(Math.exp(k)),{'text-anchor':'middle'}));text(svg,465,365,'Relative response κ (grid uniformity is not assumed)',{'text-anchor':'middle'});text(svg,10,18,'g (cm⁻¹)');}else{text(svg,35,55,'Joint profile not run or unavailable: identification withheld');}
byId('settings').textContent=JSON.stringify({gui_selection:data.gui_selection,settings:data.settings,provenance:data.provenance,voltage_reference:data.voltage_reference},null,2);
byId('model').addEventListener('change',updateRecords);byId('record').addEventListener('change',render);byId('quantity').addEventListener('change',render);updateRecords();
</script></body></html>'''
