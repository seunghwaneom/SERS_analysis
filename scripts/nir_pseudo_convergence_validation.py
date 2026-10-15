"""arPLS pseudo-convergence validation-1 (docs/protocols/nir-arpls-pseudo-convergence-validation-1.md)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/protocols/nir-arpls-pseudo-convergence-validation-1.md"
TEMPLATE_PLAN = ROOT / ".omc/state/noise-review-20261013/lead/default-plan.json"
TEMPLATE_SHA256 = "67734d991f751521435ec4d157944c01efffc77438af1622c2a247ddf440a312"
REGION_ID = "region-2cb1df23e41c"
NIR_ROOT = Path("D:/Google/KAIST/_CCM/SERS/NIR/20260826")
COHORTS = {
    "Au_4AB": NIR_ROOT / "Au/4AB",
    "Ag_CPA": NIR_ROOT / "Ag/CPA",
    "Au_CPA": NIR_ROOT / "Au/CPA",
}
FORBIDDEN = "artifacts/nir-publication"
TOL = 1e-6
TRACE_CAP = 2000
PRIMARY_CAP = 200
SECONDARY_CAP = 100
CHECK_CAPS = (100, 200, 400)
WINDOW = 64
WINDOW_RATIO = 0.1
ENDPOINT_RATIO = 0.1
LATE = (200, 2000)
PRIMARY = ("C/W_full/B_none", "A/W_full/B_none")

Row = dict[str, Any]


def first_hit(tol_history: np.ndarray, tol: float = TOL) -> int | None:
    hits = np.flatnonzero(np.asarray(tol_history) < tol)
    return int(hits[0]) if hits.size else None


def cap_index(k_hit: int | None, cap: int) -> int:
    return cap if k_hit is None else min(k_hit, cap)


def label_from_prefix(
    tol_prefix: np.ndarray,
    baselines_prefix: np.ndarray,
    sigma: float | None,
    cap: int,
    degenerate_index: int | None = None,
    width: int = WINDOW,
    ratio: float = WINDOW_RATIO,
) -> Row:
    """Decide the cap label from trace indices 0..cap only."""
    if len(baselines_prefix) > cap + 1 or len(tol_prefix) > cap + 1:
        raise ValueError("label_from_prefix accepts only indices 0..cap")
    if degenerate_index is not None and degenerate_index <= cap:
        return {"label": "provider_degenerate", "k_hit": None, "W": None, "D": None}
    k_hit = first_hit(tol_prefix)
    if k_hit is not None and k_hit <= cap:
        return {"label": "weight_criterion_met", "k_hit": k_hit, "W": None, "D": None}
    if len(baselines_prefix) != cap + 1 or cap < width:
        return {
            "label": "unevaluable",
            "k_hit": None,
            "W": None,
            "D": None,
            "reason": "incomplete_prefix",
        }
    window = np.asarray(baselines_prefix[cap - width : cap + 1], dtype=np.float64)
    if (
        sigma is None
        or not np.isfinite(sigma)
        or sigma <= 0
        or not np.all(np.isfinite(window))
    ):
        return {
            "label": "unevaluable",
            "k_hit": None,
            "W": None,
            "D": None,
            "reason": "sigma_or_nonfinite",
        }
    radius = float(np.max(np.abs(window - window[-1])) / sigma)
    peak = float(np.max(window.max(axis=0) - window.min(axis=0)) / sigma)
    return {
        "label": "pseudo_converged_window" if radius <= ratio else "not_window_stable",
        "k_hit": None,
        "W": radius,
        "D": peak,
    }


def v1_compare(
    primary_terminated_at_limit: bool,
    b_primary: np.ndarray,
    b_comparison: np.ndarray,
    comparison_negative_count: int | None,
    sigma: float | None,
    ratio: float = WINDOW_RATIO,
) -> Row:
    if not primary_terminated_at_limit:
        return {
            "v1_applicable": False,
            "v1_ratio": None,
            "v1_pass": None,
            "v1_reason": "not_applicable",
        }
    if not (np.all(np.isfinite(b_primary)) and np.all(np.isfinite(b_comparison))):
        reason = "nonfinite_comparison_output_or_diagnostics"
    elif comparison_negative_count is None or comparison_negative_count < 2:
        reason = "comparison_insufficient_negative_residuals"
    elif sigma is None or not np.isfinite(sigma) or sigma <= 0:
        reason = "unsupported_or_nonpositive_noise"
    else:
        value = float(np.max(np.abs(b_primary - b_comparison)) / sigma)
        if not np.isfinite(value):
            return {
                "v1_applicable": True,
                "v1_ratio": None,
                "v1_pass": None,
                "v1_reason": "nonfinite_baseline_difference",
            }
        return {
            "v1_applicable": True,
            "v1_ratio": value,
            "v1_pass": value <= ratio,
            "v1_reason": "stable" if value <= ratio else "difference_exceeds_budget",
        }
    return {
        "v1_applicable": True,
        "v1_ratio": None,
        "v1_pass": None,
        "v1_reason": reason,
    }


def late_endpoint(
    d_cap: np.ndarray,
    se_cap: np.ndarray,
    late_values: np.ndarray,
    ratio: float = ENDPOINT_RATIO,
) -> Row:
    d_cap, se_cap, late_values = (
        np.asarray(v, dtype=np.float64) for v in (d_cap, se_cap, late_values)
    )
    r_env: list[float | None] = []
    observed_exceedance = False
    evaluable = True
    for j in range(d_cap.size):
        column = late_values[:, j] if late_values.size else np.asarray([])
        valid_se = bool(np.isfinite(se_cap[j]) and se_cap[j] > 0)
        finite = column[np.isfinite(column)]
        if valid_se and np.isfinite(d_cap[j]) and finite.size:
            partial = float(np.max(np.abs(finite - d_cap[j])) / se_cap[j])
            observed_exceedance |= partial > ratio
        else:
            partial = None
        complete = (
            valid_se
            and np.isfinite(d_cap[j])
            and column.size > 0
            and finite.size == column.size
        )
        evaluable &= complete
        r_env.append(partial if complete else None)
    if observed_exceedance:
        status = "disagree"
    elif not evaluable:
        status = "endpoint_unevaluable"
    else:
        status = "agree"
    return {
        "status": status,
        "r_env": r_env,
        "observed_counterexample": observed_exceedance,
    }


def primary_result(rows: list[Row]) -> Row:
    pseudo = [r for r in rows if r["label_200"] == "pseudo_converged_window"]
    counter = [r for r in pseudo if r["endpoint_200"]["observed_counterexample"]]
    unevaluable = [
        r for r in pseudo if r["endpoint_200"]["status"] == "endpoint_unevaluable"
    ]
    if counter:
        state = "COUNTEREXAMPLE_OBSERVED"
    elif unevaluable:
        state = "INCOMPLETE_EVALUATION"
    elif not pseudo:
        state = "NOT_TESTABLE"
    else:
        state = "NO_COUNTEREXAMPLE_OBSERVED"
    evaluable_labels = {
        "weight_criterion_met",
        "pseudo_converged_window",
        "not_window_stable",
    }
    return {
        "state": state,
        "short_form": {
            "COUNTEREXAMPLE_OBSERVED": "FAIL_OUTPUT_MISMATCH",
            "NO_COUNTEREXAMPLE_OBSERVED": "PASS_BENCHMARK_ONLY",
        }.get(state),
        "n_planned": len(rows),
        "n_label_evaluable": sum(r["label_200"] in evaluable_labels for r in rows),
        "n_weight_criterion_unmet_at_200": sum(
            r["label_200"] in {"pseudo_converged_window", "not_window_stable"}
            for r in rows
        ),
        "n_pseudo_converged": len(pseudo),
        "n_endpoint_evaluable_among_pseudo": len(pseudo) - len(unevaluable),
        "n_agreement_among_pseudo": sum(
            r["endpoint_200"]["status"] == "agree" for r in pseudo
        ),
        "n_counterexamples": len(counter),
        "contributing_cohorts": sorted({r["cohort"] for r in pseudo}),
        "contributing_spots": sorted({f"{r['cohort']}/{r['spot']}" for r in pseudo}),
        "contributing_potentials": sorted({r["potential_V"] for r in pseudo}),
    }


def slope_ratio(
    potentials: np.ndarray, d_cap: np.ndarray, d_ref: np.ndarray, se_cap: np.ndarray
) -> Row:
    v = np.asarray(potentials, dtype=np.float64)
    lw = (v - v.mean()) / np.sum((v - v.mean()) ** 2)
    se_beta = float(np.sqrt(np.sum(lw**2 * np.asarray(se_cap) ** 2)))
    s_cap, s_ref = float(np.sum(lw * d_cap)), float(np.sum(lw * d_ref))
    return {
        "slope_cap": s_cap,
        "slope_ref": s_ref,
        "se_beta_cond": se_beta,
        "r_slope": abs(s_cap - s_ref) / se_beta if se_beta > 0 else None,
    }


def exact_cycle_lag(
    weights: np.ndarray, start: int = LATE[0], max_lag: int = WINDOW
) -> int | None:
    for lag in range(1, max_lag + 1):
        ks = np.arange(start + lag, len(weights))
        if (
            ks.size
            and float(
                np.median(np.linalg.norm(weights[ks] - weights[ks - lag], axis=1))
            )
            == 0.0
        ):
            return lag
    return None


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_context(cohort: str) -> Row:
    sys.path.insert(0, str(ROOT))
    from sers_core.scenarios import load_analysis_plan
    from sers_core.config import AnalysisConfig
    from sers_core.io import load_spectral_data
    from sers_core.pipeline import _prepare_staged_working_records, _thaw_staged_json

    assert _sha(TEMPLATE_PLAN) == TEMPLATE_SHA256
    plan = load_analysis_plan(TEMPLATE_PLAN)
    region = next(item for item in plan.selected_regions if item.region_id == REGION_ID)
    provenance = cast(dict[str, Any], _thaw_staged_json(plan.preprocessing_provenance))
    despike, leveling, fitting = (
        provenance[k] for k in ("despike", "endpoint_leveling", "fitting")
    )
    base = COHORTS[cohort]
    config = AnalysisConfig(
        base_dir=str(base.resolve(strict=True)),
        acquisition_profile=plan.acquisition_profile,
        acquisition_profile_sha256=provenance["profile_sha256"],
        profile_source_kind=provenance["profile_source_kind"],
        profile_base_id=provenance["profile_base_id"],
        spectrum_normalization=provenance["normalization"],
        despike_enabled=despike["enabled"],
        despike_threshold=despike["threshold"],
        despike_max_passes=despike["max_passes"],
        despike_max_width_cm1=despike["max_width_cm1"],
        endpoint_leveling_enabled=leveling["enabled"],
        endpoint_leveling_fraction=leveling["fraction"],
        **{
            name: fitting[name]
            for name in (
                "assessment_fit_attempts",
                "assessment_fit_maxfev",
                "assessment_fit_tolerance",
                "fit_attempts",
                "fit_maxfev",
                "random_seed",
            )
        },
    )
    admission = load_spectral_data(config.base_dir, max_workers=config.io_workers)
    records = sorted(
        admission.require_complete().records,
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    ids = tuple(record.filepath for record in records)
    assert plan.candidates is not None
    cohort_plan = replace(plan, candidates=replace(plan.candidates, record_ids=ids))
    working = _prepare_staged_working_records(
        records, config, plan.acquisition_profile, cancel_check=None
    )
    return {
        "plan": cohort_plan,
        "region": region,
        "records": records,
        "working": working,
        "baseline_spec": plan.acquisition_profile.discovery.baseline,
        "provenance": provenance,
    }


def snapshot(out: Path, cohort: str, ctx: Row) -> None:
    import pybaselines
    import scipy

    spec = ctx["baseline_spec"]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
    ).stdout.strip()
    data = {
        "cohort": cohort,
        "base_dir": str(COHORTS[cohort]),
        "commit": commit,
        "argv": sys.argv,
        "protocol_sha256": _sha(PROTOCOL),
        "template_plan_sha256": TEMPLATE_SHA256,
        "region_id": REGION_ID,
        "region_bounds_cm1": list(ctx["region"].bounds_cm1),
        "baseline": {
            "method": spec.method,
            "provider": spec.provider,
            "provider_version": spec.provider_version,
            "parameters": json.loads(json.dumps(dict(spec.parameters), default=str)),
            "context_pad_cm1": spec.context_pad_cm1,
            "irregular_grid_policy": spec.irregular_grid_policy,
        },
        "maximum_spacing_ratio": ctx[
            "plan"
        ].acquisition_profile.discovery.maximum_spacing_ratio,
        "minimum_region_points": ctx[
            "plan"
        ].acquisition_profile.region_search.minimum_region_points,
        "preprocessing_provenance": ctx["provenance"],
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pybaselines": pybaselines.__version__,
        },
        "records": [
            {
                "record_id": r.filepath,
                "voltage": r.voltage,
                "raw_sha256": _sha(Path(r.filepath)),
            }
            for r in ctx["records"]
        ],
    }
    path = out / f"config-{cohort}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        assert (
            old["records"] == data["records"]
            and old["protocol_sha256"] == data["protocol_sha256"]
        )
        return
    path.write_text(
        json.dumps(_clean(data), indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )


def measure(out: Path, cohort: str, ctx: Row, index: int) -> None:
    import pybaselines
    from scripts.band_v2_identifiability import DESCRIPTORS, FollowupTraceProvider
    from sers_core.band_observables import evaluate_record
    from sers_core.pipeline import _build_staged_region_input
    from sers_core.preprocess import (
        _positive_first_difference_noise,
        first_difference_mad_sigma,
    )

    started = perf_counter()
    record = ctx["records"][index]
    rid = record.filepath
    subset = replace(
        ctx["plan"], candidates=replace(ctx["plan"].candidates, record_ids=(rid,))
    )
    provider = FollowupTraceProvider(
        ctx["plan"].acquisition_profile.discovery.maximum_spacing_ratio, cap=TRACE_CAP
    )
    traced = _build_staged_region_input(
        ctx["working"], ctx["region"], subset, provider, cancel_check=None
    )
    base = {
        "cohort": cohort,
        "index": index,
        "record_id": rid,
        "raw_sha256": _sha(Path(rid)),
        "spot": Path(rid).parent.name,
        "potential_V": float(record.voltage),
        "protocol_sha256": _sha(PROTOCOL),
    }
    x, mask = traced.x_values[0], traced.fit_masks[0]
    trace = provider.trace
    if x.size < 2 or not np.any(mask) or "baselines" not in trace:
        result = base | {
            "label_200": "not_applicable",
            "label_100": "not_applicable",
            "reason": "insufficient_context_or_fit_support",
            "endpoint_200": {
                "status": "not_applicable",
                "observed_counterexample": False,
            },
        }
        (out / f"{cohort}-{index:03d}.json").write_text(
            json.dumps(_clean(result), indent=2), encoding="utf-8"
        )
        return
    early = bool(trace["early_degenerate"])
    n_base = len(trace["baselines"])
    if not early and n_base != TRACE_CAP + 1:
        raise RuntimeError(f"capture failure: {n_base} baselines for {rid}")
    degenerate_index = n_base - 1 if early else None
    native = (
        np.asarray([np.interp(x, trace["provider_x"], b) for b in trace["baselines"]])
        if trace["irregular"]
        else trace["baselines"].copy()
    )
    corrected = trace["y"][None, :] - native
    fitter = pybaselines.Baseline(x_data=trace["provider_x"])
    eff = {k: trace["effective_parameters"][k] for k in ("lam", "diff_order")}
    unwrapped, params = fitter.arpls(
        trace["provider_y"], tol=0, max_iter=TRACE_CAP, **eff
    )
    capture_ok = (
        trace["baselines"][-1].tobytes() == unwrapped.tobytes()
        and trace["tol_history"].tobytes() == params["tol_history"].tobytes()
    )
    if not capture_ok:
        raise RuntimeError(f"capture mismatch for {rid}")
    tol_history = trace["tol_history"]
    k_hit = first_hit(tol_history)
    cap_checks = {}
    for m in CHECK_CAPS:
        if degenerate_index is not None and m > degenerate_index:
            cap_checks[m] = "not_checked_degenerate"
            continue
        b, p = fitter.arpls(trace["provider_y"], tol=TOL, max_iter=m, **eff)
        km = cap_index(k_hit, m)
        cap_checks[m] = bool(
            b.tobytes() == trace["baselines"][km].tobytes()
            and p["tol_history"].tobytes() == tol_history[: km + 1].tobytes()
        )
    if not all(v is True or v == "not_checked_degenerate" for v in cap_checks.values()):
        raise RuntimeError(f"cap reconstruction mismatch for {rid}: {cap_checks}")
    full = np.sort(np.asarray(record.wavenumbers, dtype=float))
    values, ses = [], []
    for yy in corrected:
        sigma = np.full(
            yy.shape, first_difference_mad_sigma(yy[mask]), dtype=np.float64
        )
        rows = evaluate_record(
            x,
            yy,
            sigma,
            mask,
            protocol_version="v2.1",
            native_indices=np.searchsorted(full, x),
            acquisition_grid=full,
        )
        indexed = {(r["window"], r["background"]): r for r in rows}
        values.append(
            [
                np.nan if indexed[w, bg].get(n) is None else indexed[w, bg][n]
                for w, bg, n in DESCRIPTORS
            ]
        )
        ses.append(
            [
                np.nan
                if indexed[w, bg].get(f"{n}_se") is None
                else indexed[w, bg][f"{n}_se"]
                for w, bg, n in DESCRIPTORS
            ]
        )
    values, ses = (
        np.asarray(values, dtype=np.float64),
        np.asarray(ses, dtype=np.float64),
    )
    names = [f"{n}/{w}/{bg}" for w, bg, n in DESCRIPTORS]
    jp = [names.index(n) for n in PRIMARY]
    result = dict(base)
    result.update(
        k_hit=k_hit,
        early_degenerate=early,
        degenerate_index=degenerate_index,
        capture_checks="bit_for_bit",
        cap_checks=cap_checks,
        trace_count=n_base,
    )
    for m in (SECONDARY_CAP, PRIMARY_CAP):
        km = cap_index(k_hit, m)
        sigma_w = (
            _positive_first_difference_noise(corrected[km]) if km < n_base else None
        )
        label = label_from_prefix(
            tol_history[: m + 1], native[: m + 1], sigma_w, m, degenerate_index
        )
        late_lo, late_hi = LATE
        if label["label"] == "provider_degenerate" or km >= n_base:
            endpoint = {
                "status": "endpoint_unevaluable",
                "r_env": [None, None],
                "observed_counterexample": False,
                "reason": "degenerate_before_or_at_cap",
            }
            all_r = None
        else:
            late = (
                values[late_lo : late_hi + 1]
                if n_base == TRACE_CAP + 1
                else values[late_lo:n_base]
            )
            endpoint = late_endpoint(values[km, jp], ses[km, jp], late[:, jp])
            if n_base != TRACE_CAP + 1 and endpoint["status"] == "agree":
                endpoint.update(
                    status="endpoint_unevaluable", reason="post_cap_degenerate_exit"
                )
            all_r = [
                None
                if not (np.isfinite(ses[km, j]) and ses[km, j] > 0)
                or not np.all(np.isfinite(late[:, j]))
                else float(np.max(np.abs(late[:, j] - values[km, j])) / ses[km, j])
                for j in range(len(names))
            ]
        result[f"label_{m}"] = label["label"]
        result[f"window_{m}"] = label | {
            "sigma_window": sigma_w,
            "k_m": km,
            "sigma_window_function": "_positive_first_difference_noise(corrected_context_native)",
            "se_function": "evaluate_record v2.1 conditional SE (fit-mask first_difference_mad_sigma)",
        }
        result[f"endpoint_{m}"] = endpoint
        result[f"r_env_all_{m}"] = (
            dict(zip(names, all_r)) if all_r is not None else None
        )
        result[f"d_cap_{m}"] = dict(zip(names, values[km])) if km < n_base else None
        result[f"se_cap_{m}"] = dict(zip(names, ses[km])) if km < n_base else None
    result["d_ref_2000"] = (
        dict(zip(names, values[-1])) if n_base == TRACE_CAP + 1 else None
    )
    k200, k400 = cap_index(k_hit, 200), cap_index(k_hit, 400)
    if k400 < n_base:
        neg400 = int(np.count_nonzero(trace["provider_y"] < trace["baselines"][k400]))
        result["v1"] = v1_compare(
            k_hit is None or k_hit > 200,
            native[k200],
            native[k400],
            neg400,
            _positive_first_difference_noise(corrected[k200]),
        )
    else:
        result["v1"] = {
            "v1_applicable": k_hit is None or k_hit > 200,
            "v1_ratio": None,
            "v1_pass": None,
            "v1_reason": "comparison_provider_degenerate",
        }
    result["exact_cycle_lag_late"] = (
        exact_cycle_lag(trace["weights"])
        if (k_hit is None or k_hit > 200) and n_base == TRACE_CAP + 1
        else None
    )
    result["elapsed_seconds"] = perf_counter() - started
    np.savez_compressed(
        out / f"{cohort}-{index:03d}.npz",
        x=x,
        fit_mask=mask,
        y=trace["y"],
        provider_x=trace["provider_x"],
        provider_y=trace["provider_y"],
        provider_baselines=trace["baselines"],
        tol_history=tol_history,
        values=values,
        ses=ses,
    )
    (out / f"{cohort}-{index:03d}.json").write_text(
        json.dumps(_clean(result), indent=2, allow_nan=False), encoding="utf-8"
    )
    print("RECORD_DONE", cohort, index, round(result["elapsed_seconds"], 2), flush=True)


def summarize(out: Path) -> None:
    rows = []
    for cohort in COHORTS:
        cfg = json.loads((out / f"config-{cohort}.json").read_text(encoding="utf-8"))
        for i in range(len(cfg["records"])):
            rows.append(
                json.loads((out / f"{cohort}-{i:03d}.json").read_text(encoding="utf-8"))
            )
    groups = {c: [r for r in rows if r["cohort"] == c] for c in COHORTS} | {
        "pooled": rows
    }
    summary: Row = {"protocol_sha256": _sha(PROTOCOL), "primary": {}, "secondary": {}}
    for name, group in groups.items():
        summary["primary"][name] = primary_result(group)
        sec: Row = {}
        for m in (SECONDARY_CAP, PRIMARY_CAP):
            labels: Row = {}
            for r in group:
                labels[r[f"label_{m}"]] = labels.get(r[f"label_{m}"], 0) + 1
            agree: Row = {}
            for lab in (
                "weight_criterion_met",
                "pseudo_converged_window",
                "not_window_stable",
            ):
                sel = [r for r in group if r[f"label_{m}"] == lab]
                agree[lab] = {
                    s: sum(r[f"endpoint_{m}"]["status"] == s for r in sel)
                    for s in ("agree", "disagree", "endpoint_unevaluable")
                }
            sec[str(m)] = {"labels": labels, "endpoint_by_label": agree}
        cross: Row = {}
        for r in group:
            key = f"v1={r.get('v1', {}).get('v1_reason')}|window={r['label_200']}|endpoint={r['endpoint_200']['status']}"
            cross[key] = cross.get(key, 0) + 1
        sec["v1_window_endpoint_crosstab"] = cross
        sec["exact_cycle_lags"] = sorted(
            [
                (r["cohort"], r["index"], r["exact_cycle_lag_late"])
                for r in group
                if r.get("exact_cycle_lag_late")
            ],
            key=str,
        )
        summary["secondary"][name] = sec
    slopes = []
    for cohort in COHORTS:
        for spot in sorted({r["spot"] for r in groups[cohort]}):
            sel = [
                r for r in groups[cohort] if r["spot"] == spot and r.get("d_ref_2000")
            ]
            for m in (SECONDARY_CAP, PRIMARY_CAP):
                for name in PRIMARY:
                    ok = [
                        r
                        for r in sel
                        if r[f"se_cap_{m}"]
                        and r[f"se_cap_{m}"][name]
                        and r[f"se_cap_{m}"][name] > 0
                        and r[f"d_cap_{m}"][name] is not None
                        and r["d_ref_2000"][name] is not None
                    ]
                    if len(ok) < 3:
                        slopes.append(
                            {
                                "cohort": cohort,
                                "spot": spot,
                                "cap": m,
                                "descriptor": name,
                                "n": len(ok),
                                "status": "unevaluable",
                            }
                        )
                        continue
                    s = slope_ratio(
                        np.array([r["potential_V"] for r in ok]),
                        np.array([r[f"d_cap_{m}"][name] for r in ok]),
                        np.array([r["d_ref_2000"][name] for r in ok]),
                        np.array([r[f"se_cap_{m}"][name] for r in ok]),
                    )
                    slopes.append(
                        {
                            "cohort": cohort,
                            "spot": spot,
                            "cap": m,
                            "descriptor": name,
                            "n": len(ok),
                            "status": "ok",
                        }
                        | s
                    )
    with open(out / "slopes.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for s in slopes for k in s})
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(slopes)
    flat = []
    for r in rows:
        flat.append(
            {
                "cohort": r["cohort"],
                "index": r["index"],
                "spot": r["spot"],
                "potential_V": r["potential_V"],
                "k_hit": r.get("k_hit"),
                "label_100": r["label_100"],
                "label_200": r["label_200"],
                "W_200": (r.get("window_200") or {}).get("W"),
                "D_200": (r.get("window_200") or {}).get("D"),
                "sigma_window_200": (r.get("window_200") or {}).get("sigma_window"),
                "endpoint_200": r["endpoint_200"]["status"],
                "r_env_C_200": (r["endpoint_200"].get("r_env") or [None, None])[0],
                "r_env_A_200": (r["endpoint_200"].get("r_env") or [None, None])[1],
                "endpoint_100": r["endpoint_100"]["status"]
                if isinstance(r.get("endpoint_100"), dict)
                else None,
                "v1_reason": (r.get("v1") or {}).get("v1_reason"),
                "v1_ratio": (r.get("v1") or {}).get("v1_ratio"),
                "exact_cycle_lag_late": r.get("exact_cycle_lag_late"),
                "record_id": r["record_id"],
            }
        )
    with open(out / "records.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    summary["slope_max_r"] = {
        f"{c}/{m}/{n}": max(
            [
                s["r_slope"]
                for s in slopes
                if s["status"] == "ok"
                and s["cohort"] == c
                and s["cap"] == m
                and s["descriptor"] == n
            ]
            or [None],
            key=lambda v: -1 if v is None else v,
        )
        for c in COHORTS
        for m in (SECONDARY_CAP, PRIMARY_CAP)
        for n in PRIMARY
    }
    (out / "summary.json").write_text(
        json.dumps(_clean(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        "SUMMARY_DONE",
        json.dumps({k: v["state"] for k, v in summary["primary"].items()}),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--cohort", choices=sorted(COHORTS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    assert FORBIDDEN not in str(out).replace("\\", "/")
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(out)
        return
    started = perf_counter()
    ctx = build_context(args.cohort)
    snapshot(out, args.cohort, ctx)
    stop = (
        len(ctx["records"])
        if args.count <= 0
        else min(len(ctx["records"]), args.start + args.count)
    )
    for index in range(args.start, stop):
        if (out / f"{args.cohort}-{index:03d}.json").exists():
            print("SKIP_DONE", args.cohort, index, flush=True)
            continue
        measure(out, args.cohort, ctx, index)
    print(
        "BATCH_DONE",
        json.dumps(
            {
                "cohort": args.cohort,
                "start": args.start,
                "stop": stop,
                "elapsed_seconds": perf_counter() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
