#!/usr/bin/env python3
"""Frozen v2.1 deterministic local response, with empirical base-noise weighting."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts import band_v2_extension1 as extension
from sers_core.background_sensitivity import (
    SensitivityInputs, assert_parent_plan_unchanged, file_sha256, load_sensitivity_inputs,
)
from sers_core.band_observables import WINDOWS, endpoint_background, evaluate_record
from sers_core.fitters import _component_fwhm_cm1
from sers_core.models import composite_pseudo_voigt
from sers_core.pipeline import _build_staged_region_input, _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.types import SpectralRecord, canonical_json_bytes

PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2.1-identifiability-1.md"
EXT_MANIFEST = ROOT / ".omc/state/band-v2-20261013/extension1/manifest.json"
REPLICATES = 200
BOOTSTRAPS = 500
STEPS = (0.25, 0.5, 1.0)
PARAMETERS = ("delta", "width", "asym", "intensity", "bg_offset", "bg_tilt")
SCALES = {"delta": 1.0, "width": 0.05, "asym": 0.10, "intensity": 0.10,
          "ratio": 0.10, "bg_offset": 50.0, "bg_tilt": 50.0}
DESCRIPTORS = tuple(
    (window, background, name)
    for window, background, names in (
        ("W_full", "B_none",
         ("A", "C", "C_half", "P", "C_f_0_25", "C_f_0_75", "M2_signed", "R_core")),
        ("W_full", "B_endpoint",
         ("A", "C", "C_half", "P", "C_f_0_25", "C_f_0_75", "M2_signed")),
        ("W_inner", "B_none", ("A", "C", "P")),
        ("W_inner", "B_endpoint", ("A", "C", "P")),
    )
    for name in names
)
Row = dict[str, Any]
Setup = tuple[SpectralRecord, np.ndarray, np.ndarray, float]


def parameter_names(model: int) -> tuple[str, ...]:
    return PARAMETERS if model == 1 else (*PARAMETERS[:4], "ratio", *PARAMETERS[4:])


def synthetic_signal(x: np.ndarray, model: int, theta: Row) -> np.ndarray:
    """Actual component FWHM, not sigma, is independent of asymmetry."""
    asym = theta.get("asym", 0.0)
    fwhm = 15.0 * (1.0 + theta.get("width", 0.0))
    sigma = fwhm / _component_fwhm_cm1(1.0, 0.3, asym)
    height = 1000.0 * (1.0 + theta.get("intensity", 0.0))
    delta = theta.get("delta", 0.0)
    if model == 1:
        components = [height, 2225.5 + delta, sigma, 0.3, asym]
    else:
        ratio = 0.5 + theta.get("ratio", 0.0)
        components = [
            height * (1.0 - ratio), 2222.5 + delta, sigma, 0.3, asym,
            height * ratio, 2228.5 + delta, sigma, 0.3, asym,
        ]
    return composite_pseudo_voigt(
        x, np.asarray(components), family="asymmetric_pseudo_voigt", component_count=model,
    )


def pipeline_state(
    context: SensitivityInputs, setup: Setup, provider: ProjectBaselineProvider,
    model: int, spot: str, theta: Row, label: str, seed: int | None = None,
) -> Row:
    source, grid, background, sigma = setup
    low, high = WINDOWS["W_full"]
    ramp = theta.get("bg_offset", 0.0) + theta.get("bg_tilt", 0.0) * (
        grid - (low + high) / 2.0
    ) / (high - low)
    noise = np.random.default_rng(seed).normal(0.0, sigma, grid.size) if seed is not None else 0.0
    condition = extension.Condition(model, "identifiability", 1, spot, "B1", 1, "independent")
    raw = extension.construct_raw_record(
        source, grid, background + synthetic_signal(grid, model, theta) + ramp + noise,
        condition, 0, label,
    )
    plan = context.plan
    assert plan.candidates is not None
    synthetic_plan = replace(plan, candidates=replace(
        plan.candidates, record_ids=(raw.filepath,), record_digests=(),
    ))
    working = _prepare_staged_working_records(
        [raw], context.config, plan.acquisition_profile, cancel_check=None,
    )
    inputs = _build_staged_region_input(
        working, context.region, synthetic_plan, provider, cancel_check=None,
    )
    x, mask = inputs.x_values[0], inputs.fit_masks[0]
    source_mask = context.inputs.fit_masks[context.inputs.record_ids.index(source.filepath)]
    if not np.array_equal(x, grid) or not np.array_equal(mask, source_mask):
        raise ValueError("Synthetic pipeline must preserve source native context and fit mask.")
    full_grid = np.sort(np.asarray(source.wavenumbers, dtype=float))
    rows = evaluate_record(
        x, inputs.corrected_y_values[0], inputs.sigma_values[0], mask,
        protocol_version="v2.1", native_indices=np.searchsorted(full_grid, x),
        acquisition_grid=full_grid,
    )
    indexed = {(r["window"], r["background"]): r for r in rows}
    values, reasons, selections, maxima = [], [], [], []
    for window, background_mode, name in DESCRIPTORS:
        row = indexed[window, background_mode]
        value = row.get(name)
        values.append(float(value) if value is not None else float("nan"))
        reasons.append(row.get(f"{name}_reason"))
        selection: Any = None
        maximum: Any = None
        if name.startswith("C_f") or name == "C_half":
            selection = [row[f"{name}_first_native_index"], row[f"{name}_last_native_index"]]
            maximum = row[f"{name}_maximum_native_index"]
        elif name == "P":
            yy = np.asarray(row["native_corrected_intensity"], dtype=float)
            xx = np.asarray(row["native_x_cm1"], dtype=float)
            if yy.size and background_mode == "B_endpoint":
                yy, _ = endpoint_background(xx, yy)
            if yy.size:
                index = int(np.argmax(yy))
                native = row["native_indices"]
                maximum = native[index]
                selection = native[index - 2:index + 3] if 2 <= index < yy.size - 2 else []
        selections.append(selection)
        maxima.append(maximum)
    baseline = json.loads(canonical_json_bytes(inputs.baseline_provenance))["records"][0]
    return {
        "label": label, "theta": theta, "seed": seed, "values": np.asarray(values),
        "reasons": reasons, "selections": selections, "maxima": maxima,
        "preprocessing": baseline,
        # A non-converged deterministic state has no registered descriptor-level
        # termination-error bound. Conservatively flag it rather than invent one.
        "pipeline_derivative_unresolved": baseline["termination"] != "converged",
    }


def whitening(covariance: np.ndarray, response_scaled: np.ndarray) -> tuple[np.ndarray, Row]:
    """Whiten through the correlation eigensystem, never through raw-unit cutoffs."""
    variance = np.diag(covariance)
    positive = variance > 0
    indices = np.flatnonzero(positive)
    std = np.sqrt(variance[positive])
    standardized = response_scaled[positive] / std[:, None]
    h = covariance[np.ix_(positive, positive)] / std[:, None] / std[None, :]
    eigenvalues, u = np.linalg.eigh(h)
    maximum = float(eigenvalues[-1]) if eigenvalues.size else 0.0
    keep = eigenvalues > 1e-10 * maximum
    local_l = (u[:, keep] / np.sqrt(eigenvalues[keep])).T / std[None, :]
    l = np.zeros((int(np.count_nonzero(keep)), covariance.shape[0]))
    l[:, indices] = local_l
    discarded = u[:, ~keep].T @ standardized
    discarded_norm = float(np.linalg.norm(discarded))
    zero_signal = bool(np.any(response_scaled[~positive] != 0))
    signal_flag = discarded_norm > 1e-8 * max(1.0, float(np.linalg.norm(standardized)))
    near_pairs = [
        {"i": int(indices[i]), "j": int(indices[j]), "rho": float(h[i, j]),
         "flag": "near_correlated_descriptor_pair"}
        for i in range(len(indices)) for j in range(i + 1, len(indices))
        if abs(h[i, j]) > 0.999
    ]
    return l, {
        "Sigma_d": covariance, "standard_deviations": np.sqrt(np.maximum(variance, 0)),
        "H": h, "positive_variance_indices": indices,
        "zero_variance_indices": np.flatnonzero(~positive),
        "negative_variance_indices": np.flatnonzero(variance < 0),
        "eigenvalues": eigenvalues, "eigenvectors": u,
        "retained_covariance_modes": np.flatnonzero(keep), "L": l,
        "significant_negative_eigenvalues": eigenvalues[eigenvalues < -1e-10 * maximum],
        "discarded_covariance_dimension": int(np.count_nonzero(~keep)),
        "discarded_standardized_response": discarded,
        "discarded_standardized_response_norm": discarded_norm,
        "signal_in_discarded_covariance_subspace": signal_flag,
        "signal_in_zero_variance_descriptor": zero_signal,
        "precision_scope": "retained_covariance_subspace",
        "near_correlated_descriptor_pairs": near_pairs,
    }


def precision(matrix: np.ndarray, scales: np.ndarray) -> Row:
    """SVD null-space estimability and explicit nuisance projection."""
    _, s, vh = np.linalg.svd(matrix, full_matrices=True)
    maximum = float(s[0]) if s.size else 0.0
    ranks = {
        str(cut): int(np.count_nonzero(s > cut * maximum)) if maximum else 0
        for cut in (1e-6, 1e-8, 1e-10)
    }
    rank = ranks[str(1e-8)]
    null = vh[rank:].T
    parameters = []
    for j, scale in enumerate(scales):
        null_projection = float(np.linalg.norm(null[j]))
        estimable = null_projection <= 1e-8
        row: Row = {
            "index": j, "null_space_projection": null_projection,
            "estimability": "estimable_at_registered_tolerance" if estimable else
            "not_estimable_at_registered_tolerance",
            "sd_conditional": None, "sd_nuisance_free": None, "VIF": None,
            "reason": None if estimable else "unbounded_in_linear_surrogate",
        }
        if estimable:
            column = matrix[:, j]
            rest = np.delete(matrix, j, axis=1)
            ur, sr, _ = np.linalg.svd(rest, full_matrices=False)
            retained = sr > (1e-8 * sr[0] if sr.size else 0.0)
            basis = ur[:, retained]
            perpendicular = column - basis @ (basis.T @ column)
            norm = float(np.linalg.norm(column))
            perp_norm = float(np.linalg.norm(perpendicular))
            if norm > 0 and perp_norm > 0:
                conditional = float(scale / norm)
                nuisance_free = float(scale / perp_norm)
                row.update(
                    sd_conditional=conditional, sd_nuisance_free=nuisance_free,
                    VIF=(nuisance_free / conditional) ** 2,
                    iid_seven_potential_slope_sd_proxy_conditional=conditional / np.sqrt(0.28),
                    iid_seven_potential_slope_sd_proxy_nuisance_free=nuisance_free / np.sqrt(0.28),
                )
        parameters.append(row)
    extended_s = np.pad(s, (0, matrix.shape[1] - s.size))
    return {
        "singular_values": s, "right_singular_vectors": vh,
        "local_numerical_ranks": ranks, "local_numerical_rank": rank,
        "condition_number": float(s[0] / s[-1]) if rank == matrix.shape[1] and s[-1] > 0 else None,
        "condition_number_reason": None if rank == matrix.shape[1] else "rank_deficient",
        "weak_at_registered_scales": [
            {"singular_value": float(value), "right_singular_vector": vh[i]}
            for i, value in enumerate(extended_s) if value < 1.0
        ],
        "parameters": parameters,
    }


LARGER_FINITE = "finite -> larger finite (numerical cutoff artifact)"
LOST_ESTIMABILITY = "estimable -> nonestimable when fixed (numerical cutoff artifact)"


def leave_one_out_state(full_sd: float | None, reduced_sd: float | None) -> str:
    """Label the delta transition from the actual SDs; None means non-estimable.

    In exact arithmetic fixing a nuisance cannot raise the nuisance-free SD or remove
    estimability, so the two artifact labels only arise from the frozen 1e-8 cutoff.
    """
    if full_sd is None:
        return "still_nonestimable" if reduced_sd is None else "estimability_restored_when_fixed"
    if reduced_sd is None:
        return LOST_ESTIMABILITY
    return "finite -> smaller finite" if reduced_sd <= full_sd else LARGER_FINITE


def leave_one_nuisance_out(
    matrix: np.ndarray, scales: np.ndarray, names: tuple[str, ...],
    full_sd: float | None, withheld_reason: str | None,
) -> list[Row]:
    rows = []
    for j, name in enumerate(names[1:], 1):
        reduced = precision(np.delete(matrix, j, axis=1), np.delete(scales, j))
        reduced_sd = reduced["parameters"][0]["sd_nuisance_free"]
        s = reduced["singular_values"]
        s_min = float(s[-1]) if s.size == matrix.shape[1] - 1 else 0.0
        rows.append({
            "nuisance_fixed": name, "state": leave_one_out_state(full_sd, reduced_sd),
            "sd_delta_nuisance_free_full": full_sd if not withheld_reason else None,
            "sd_delta_nuisance_free": reduced_sd if not withheld_reason else None,
            "reduced_s_min_over_s_max": s_min / float(s[0]) if s.size and s[0] > 0 else None,
            "precision_withheld_reason": withheld_reason,
            "reading": "precision if this nuisance were known",
        })
    return rows


def readme_findings(cases: list[Row]) -> str:
    """Run-wide findings computed from the case results, never typed in."""
    analysed = [c for c in cases if "precision" in c]
    total = len(analysed)
    unresolved = sum("pipeline_derivative_unresolved" in c["flags"] for c in analysed)
    deterministic = Counter(
        s["preprocessing"]["termination"] for c in analysed for s in c["states"])
    noisy = Counter(
        s["preprocessing"]["termination"] for c in analysed for s in c["noise_states"])
    converged = [sum(s["preprocessing"]["termination"] == "converged" for s in c["noise_states"])
                 for c in analysed]
    singular = [c["precision"]["singular_values"] for c in analysed]
    ratios = [float(s[-1] / s[0]) for s in singular if s[0] > 0]
    differing = sum(len(set(c["precision"]["local_numerical_ranks"].values())) > 1
                    for c in analysed)
    not_estimable = [f"{c['model']}/SPOT{c['spot']}" for c in analysed
                     if c["precision"]["parameters"][0]["estimability"].startswith("not_")]
    states = Counter(r["state"] for c in analysed for r in c["leave_one_nuisance_out"])
    return (
        f"pipeline_derivative_unresolved applies to {unresolved} of {total} cases. Deterministic "
        f"states by arPLS termination: {dict(deterministic)}. Noisy states by arPLS termination: "
        f"{dict(noisy)}; per case {min(converged)}-{max(converged)} of {REPLICATES} noisy states "
        "converged. The deterministic response and the noise-weighted covariance therefore come "
        "from partly different preprocessing terminations.\n\n"
        f"The smallest singular value over the largest (s_min/s_max) is {min(ratios):.1e} to "
        f"{max(ratios):.1e} across the {total} cases, a cluster around the frozen 1e-8 primary "
        f"cutoff. Local numerical ranks at 1e-6, 1e-8 and 1e-10 differ in {differing} of {total} "
        f"cases. Rank, the delta non-estimable result (cases: {not_estimable}) and the "
        "leave-one-nuisance-out states depend on where the frozen 1e-8 cutoff falls; the "
        "cutoff stays frozen.\n\n"
        "Leave-one-nuisance-out states are derived from the actual full and reduced "
        "nuisance-free delta SDs; the two '(numerical cutoff artifact)' labels cover what the "
        "three protocol states cannot describe, since in exact arithmetic fixing a nuisance "
        f"cannot raise the SD or remove estimability. State counts: {dict(states)}.\n"
    )


def finite_changes(q: dict[float, np.ndarray]) -> Row:
    gradients = {a: (q[a] - q[-a]) / (2.0 * a) for a in STEPS}
    g = gradients[0.5]
    norm = float(np.linalg.norm(g))
    step_error = max(float(np.linalg.norm(gradients[1.0] - g)),
                     float(np.linalg.norm(g - gradients[0.25])))
    predictions = prediction_checks(q, g, STEPS)
    return {
        "g_primary": g, "g_by_step": gradients,
        "E_step": step_error, "T_step": 0.20 * max(norm, 1.0),
        "step_dependence_flag": step_error > 0.20 * max(norm, 1.0),
        "nonlinear_flag": any(r["nonlinear_flag"] for r in predictions),
        "predictions": predictions,
    }


def prediction_checks(q: dict[float, np.ndarray], g: np.ndarray, steps: tuple[float, ...]) -> list[Row]:
    rows = []
    for a in steps:
        errors = [float(np.linalg.norm(q[a] - a * g)),
                  float(np.linalg.norm(q[-a] + a * g))]
        norms = [float(np.linalg.norm(q[a])), float(np.linalg.norm(q[-a]))]
        error = max(errors)
        threshold = 0.20 * max(a * float(np.linalg.norm(g)), 1.0)
        rows.append({
            "a": a, "E_pred": error, "T_pred": threshold,
            "positive_error": errors[0], "negative_error": errors[1],
            "raw_relative_error_positive": errors[0] / norms[0] if norms[0] else None,
            "raw_relative_error_negative": errors[1] / norms[1] if norms[1] else None,
            "nonlinear_flag": error > threshold,
        })
    return rows


def serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(serializable(data), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_table(path: Path, rows: list[Row]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            converted = serializable(row)
            writer.writerow({
                key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list)) else value
                for key, value in converted.items()
            })


def analyze_case(context: SensitivityInputs, setup: Setup, model: int, spot: str, spot_index: int) -> Row:
    names = parameter_names(model)
    scales = np.asarray([SCALES[name] for name in names])
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=context.plan.acquisition_profile.discovery.maximum_spacing_ratio,
    )
    base = pipeline_state(context, setup, provider, model, spot, {}, "base")
    states = [base]
    axis: dict[tuple[int, float], Row] = {}
    for j, name in enumerate(names):
        for a in STEPS:
            for signed in (a, -a):
                state = pipeline_state(
                    context, setup, provider, model, spot, {name: signed * scales[j]},
                    f"{name}/{signed}",
                )
                axis[j, signed] = state
                states.append(state)
    noisy = []
    for replicate in range(REPLICATES):
        seed = 20261015 + 100000 * model + 1000 * spot_index + replicate
        noisy.append(pipeline_state(
            context, setup, provider, model, spot, {}, f"noise/{replicate}", seed,
        ))
    noise_values = np.asarray([state["values"] for state in noisy])
    retained = np.all(np.isfinite([state["values"] for state in states]), axis=0)
    weakest_states: list[Row] = []
    # If a weakest-direction state refuses a coordinate, remove it as registered
    # and recompute the same complete-case covariance and local matrix.
    while True:
        indices = np.flatnonzero(retained)
        values = noise_values[:, indices]
        complete = np.all(np.isfinite(values), axis=1)
        vectors = values[complete]
        response_scaled = np.column_stack([
            axis[j, 0.5]["values"][indices] - axis[j, -0.5]["values"][indices]
            for j in range(len(names))
        ])
        if len(vectors) < 2:
            return {"model": f"K{model}", "spot": spot, "status": "covariance_unavailable",
                    "reason": "fewer_than_two_complete_vectors", "states": states, "noise_states": noisy}
        covariance = np.atleast_2d(np.cov(vectors, rowvar=False, ddof=1)) if indices.size else np.zeros((0, 0))
        l, whitening_info = whitening(covariance, response_scaled)
        matrix = l @ response_scaled
        summary = precision(matrix, scales)
        direction = summary["right_singular_vectors"][-1]
        weak_q = {}
        new_states = []
        for a in (0.5, -0.5, 1.0, -1.0):
            state = pipeline_state(
                context, setup, provider, model, spot,
                dict(zip(names, a * scales * direction)), f"weakest/{len(weakest_states)}/{a}",
            )
            new_states.append(state)
            weak_q[a] = l @ (state["values"][indices] - base["values"][indices])
        weakest_states.extend(new_states)
        updated = retained & np.all(np.isfinite([s["values"] for s in new_states]), axis=0)
        if np.array_equal(updated, retained):
            break
        retained = updated
    states.extend(weakest_states)
    finite = []
    for j, name in enumerate(names):
        q = {
            a: l @ (axis[j, a]["values"][indices] - base["values"][indices])
            for a in (*STEPS, *(-a for a in STEPS))
        }
        finite.append({"parameter": name, **finite_changes(q)})
    weakest_prediction = prediction_checks(weak_q, matrix @ direction, (0.5, 1.0))
    removed = [
        {"descriptor": DESCRIPTORS[i], "refusals": [
            {"state": s["label"], "reason": s["reasons"][i] or "nonfinite_value"}
            for s in states if not np.isfinite(s["values"][i])
        ]} for i in range(len(DESCRIPTORS)) if not retained[i]
    ]
    n_complete = len(vectors)
    withheld_reason = (
        "n_complete_le_m_plus_2" if n_complete <= len(indices) + 2 else
        "signal_in_discarded_covariance_subspace"
        if whitening_info["signal_in_discarded_covariance_subspace"] else
        "signal_in_zero_variance_descriptor"
        if whitening_info["signal_in_zero_variance_descriptor"] else
        "significant_negative_covariance_eigenvalues"
        if len(whitening_info["significant_negative_eigenvalues"]) else None
    )
    full_delta_sd = summary["parameters"][0]["sd_nuisance_free"]
    for j, row in enumerate(summary["parameters"]):
        row["parameter"] = names[j]
        if withheld_reason:
            for key in ("sd_conditional", "sd_nuisance_free", "VIF",
                        "iid_seven_potential_slope_sd_proxy_conditional",
                        "iid_seven_potential_slope_sd_proxy_nuisance_free"):
                row[key] = None
            row["precision_withheld_reason"] = withheld_reason
    leave_out = leave_one_nuisance_out(matrix, scales, names, full_delta_sd, withheld_reason)
    bootstrap = []
    rng = np.random.default_rng(20261016)
    for b in range(BOOTSTRAPS):
        draws = vectors[rng.integers(0, n_complete, size=n_complete)]
        cov = np.atleast_2d(np.cov(draws, rowvar=False, ddof=1)) if indices.size else np.zeros((0, 0))
        bl, info = whitening(cov, response_scaled)
        result = precision(bl @ response_scaled, scales)
        invalid = (n_complete <= len(indices) + 2 or info["signal_in_discarded_covariance_subspace"]
                   or info["signal_in_zero_variance_descriptor"]
                   or len(info["significant_negative_eigenvalues"]) > 0)
        bootstrap.append({
            "bootstrap": b, "singular_values": result["singular_values"],
            "local_numerical_ranks": result["local_numerical_ranks"],
            "local_numerical_rank": result["local_numerical_rank"],
            "sd_delta_conditional": result["parameters"][0]["sd_conditional"] if not invalid else None,
            "sd_delta_nuisance_free": result["parameters"][0]["sd_nuisance_free"] if not invalid else None,
            "delta_estimability": result["parameters"][0]["estimability"],
            "precision_withheld": invalid,
        })
    branch_rows = []
    for i, descriptor in enumerate(DESCRIPTORS):
        good = np.isfinite(noise_values[:, i])
        selection_changes = sum(s["selections"][i] != base["selections"][i] for s in noisy)
        maximum_changes = sum(s["maxima"][i] != base["maxima"][i] for s in noisy)
        termination_changes = sum(
            s["preprocessing"]["termination"] != base["preprocessing"]["termination"] for s in noisy
        )
        iteration_changes = sum(
            s["preprocessing"]["iterations"] != base["preprocessing"]["iterations"] for s in noisy
        )
        branch_rows.append({
            "descriptor": descriptor, "retained": bool(retained[i]),
            "noise_free_base": base["values"][i],
            "replicate_mean": float(np.mean(noise_values[good, i])) if np.any(good) else None,
            "n_evaluable": int(np.count_nonzero(good)),
            "joint_complete_mean": float(np.mean(vectors[:, int(np.searchsorted(indices, i))]))
            if retained[i] else None,
            "selection_change_count": selection_changes,
            "selection_change_frequency": selection_changes / REPLICATES,
            "maximum_change_count": maximum_changes, "maximum_change_frequency": maximum_changes / REPLICATES,
            "preprocessing_termination_change_count": termination_changes,
            "preprocessing_termination_change_frequency": termination_changes / REPLICATES,
            "preprocessing_iteration_change_count": iteration_changes,
            "preprocessing_iteration_change_frequency": iteration_changes / REPLICATES,
        })
    flags = []
    if summary["local_numerical_rank"] < len(names):
        flags.append("local_numerical_rank_deficient")
    if any(r["nonlinear_flag"] for r in finite) or any(r["nonlinear_flag"] for r in weakest_prediction):
        flags.append("nonlinear_flagged")
    if any(r["step_dependence_flag"] for r in finite):
        flags.append("step_dependent")
    if n_complete < 100 or withheld_reason:
        flags.append("covariance_limited")
    applicability = flags.copy() or ["linear_local"]
    if whitening_info["signal_in_discarded_covariance_subspace"]:
        flags.append("signal_in_discarded_covariance_subspace")
    if whitening_info["signal_in_zero_variance_descriptor"]:
        flags.append("signal_in_zero_variance_descriptor")
    if any(s["pipeline_derivative_unresolved"] for s in states):
        flags.append("pipeline_derivative_unresolved")
    if any(s["selections"] != base["selections"] for s in states):
        flags.append("adaptive_selection_changes")
    if n_complete < REPLICATES:
        flags.append("conditional_on_joint_evaluability")
    if n_complete < 100:
        flags.append("covariance_mc_limited")
    stability: Row = {
        "reading": "stability of the covariance estimate only, not a confidence interval",
        "rank_counts": dict(Counter(r["local_numerical_rank"] for r in bootstrap)),
        "singular_value_quantiles_0_025_0_5_0_975": np.quantile(
            [r["singular_values"] for r in bootstrap], [0.025, 0.5, 0.975], axis=0,
        ),
    }
    for key in ("sd_delta_conditional", "sd_delta_nuisance_free"):
        good_sd = [r[key] for r in bootstrap if r[key] is not None]
        stability[key] = {
            "n_finite": len(good_sd),
            "quantiles_0_025_0_5_0_975": np.quantile(good_sd, [0.025, 0.5, 0.975]) if good_sd else None,
        }
    return {
        "model": f"K{model}", "spot": spot, "source_record_id": setup[0].filepath,
        "parameter_order": names, "scales": scales,
        "descriptor_order": [DESCRIPTORS[i] for i in indices], "removed_descriptors": removed,
        "n_complete": n_complete, "complete_replicate_indices": np.flatnonzero(complete),
        "covariance_mc_limited": n_complete < 100, "precision_withheld_reason": withheld_reason,
        "R_det": response_scaled / scales[None, :], "R_det_S_theta": response_scaled,
        "A": matrix, "whitening": whitening_info, "precision": summary,
        "finite_changes": finite, "weakest_direction": direction,
        "weakest_direction_predictions": weakest_prediction,
        "bootstrap": bootstrap, "bootstrap_stability": stability,
        "leave_one_nuisance_out": leave_out, "descriptor_noise_summary": branch_rows,
        "states": states, "noise_states": noisy, "flags": flags,
        "applicability_status": applicability,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        parser.error("--output must be NEW; existing destinations are never replaced.")
    started = perf_counter()
    reference = json.loads(EXT_MANIFEST.read_text(encoding="utf-8"))
    command = reference["command"]
    plan_path = command[command.index("--analysis-plan") + 1]
    base_dir = command[command.index("--base-dir") + 1]
    region_id = command[command.index("--region-id") + 1]
    context = load_sensitivity_inputs(str(ROOT / plan_path), base_dir, "nir", region_id)
    setups = {spot: extension.source_setup(context, spot) for spot in "ABCDEFG"}
    code_paths = [
        Path(__file__), ROOT / "tests/test_band_v2_identifiability.py",
        *[ROOT / p for p in reference["code_sha256"]],
    ]
    hashes = {str(p): file_sha256(p) for p in dict.fromkeys(code_paths)}
    protocol_paths = (
        PROTOCOL, extension.PROTOCOL, extension.DESCRIPTOR_PROTOCOL,
    )
    protocol_hashes = {str(p): file_sha256(p) for p in protocol_paths}
    source_hashes = {setup[0].filepath: file_sha256(setup[0].filepath) for setup in setups.values()}
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    headline, response_rows, finite_rows, sd_rows, bootstrap_rows, noise_rows, leave_rows = (
        [], [], [], [], [], [], [],
    )
    for model in (1, 2):
        for spot_index, spot in enumerate("ABCDEFG", 1):
            print(f"START K{model} SPOT {spot}", flush=True)
            case = analyze_case(context, setups[spot], model, spot, spot_index)
            write_json(output / f"K{model}-SPOT{spot}.json", case)
            cases.append(case)
            if "precision" not in case:
                headline.append({"model": f"K{model}", "spot": spot, "flags": [case["reason"]]})
                continue
            tags = {"model": f"K{model}", "spot": spot}
            summary = case["precision"]
            delta = summary["parameters"][0]
            headline.append({
                **tags, "local_numerical_rank": summary["local_numerical_rank"],
                "singular_values": summary["singular_values"],
                "smallest_singular_values": summary["singular_values"][-3:],
                "delta_estimability": delta["estimability"],
                "sd_delta_conditional": delta["sd_conditional"],
                "sd_delta_nuisance_free": delta["sd_nuisance_free"], "VIF_delta": delta["VIF"],
                "flags": case["flags"], "applicability_status": case["applicability_status"],
                "n_complete": case["n_complete"], "m": len(case["descriptor_order"]),
            })
            for i, descriptor in enumerate(case["descriptor_order"]):
                for j, parameter in enumerate(case["parameter_order"]):
                    response_rows.append({
                        **tags, "descriptor": descriptor, "parameter": parameter,
                        "R_det": case["R_det"][i, j], "R_det_S_theta": case["R_det_S_theta"][i, j],
                    })
            for row in case["finite_changes"]:
                for prediction in row["predictions"]:
                    finite_rows.append({**tags, **{k: v for k, v in row.items()
                                                  if k not in ("predictions", "g_by_step")},
                                        **prediction})
            for prediction in case["weakest_direction_predictions"]:
                finite_rows.append({**tags, "parameter": "weakest_right_singular_vector", **prediction})
            sd_rows.extend({**tags, **row} for row in summary["parameters"])
            bootstrap_rows.extend({**tags, **row} for row in case["bootstrap"])
            noise_rows.extend({**tags, **row} for row in case["descriptor_noise_summary"])
            leave_rows.extend({**tags, **row} for row in case["leave_one_nuisance_out"])
            print(f"DONE K{model} SPOT {spot} rank={summary['local_numerical_rank']} "
                  f"n_complete={case['n_complete']} flags={case['flags']}", flush=True)
    retained_sets = {c["model"] + "/" + c["spot"]: c.get("descriptor_order") for c in cases}
    comparable = len({json.dumps(v) for v in retained_sets.values()}) == 1
    for filename, rows in (
        ("headline.csv", headline), ("response.csv", response_rows),
        ("finite_change.csv", finite_rows), ("estimability_sd.csv", sd_rows),
        ("bootstrap.csv", bootstrap_rows), ("noise_summary.csv", noise_rows),
        ("leave_one_nuisance_out.csv", leave_rows),
    ):
        write_table(output / filename, rows)
    write_json(output / "headline.json", headline)
    write_json(output / "covariance_whitening.json", [
        {"model": c["model"], "spot": c["spot"], "descriptor_order": c.get("descriptor_order"),
         "diagnostics": c.get("whitening")} for c in cases
    ])
    write_json(output / "svd.json", [
        {"model": c["model"], "spot": c["spot"], "A": c.get("A"), "precision": c.get("precision")}
        for c in cases
    ])
    write_json(output / "bootstrap_stability.json", [
        {"model": c["model"], "spot": c["spot"], "stability": c.get("bootstrap_stability")}
        for c in cases
    ])
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    for path, digest in {**hashes, **protocol_hashes, **source_hashes}.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen code/protocol/source changed during study: {path}")
    git_head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stdin=subprocess.DEVNULL,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=30,
    ).strip()
    manifest = {
        "analysis_target": "deterministic local descriptor response with base-state empirical noise weighting",
        "reported_precision": "local_linear_precision_proxy", "protocol_sha256": protocol_hashes,
        "code_sha256": hashes, "source_sha256": source_hashes, "git_HEAD": git_head,
        "parent_plan": {"path": str(context.parent_plan_path), "sha256": context.parent_plan_file_sha256,
                        "base_dir": base_dir, "analysis_type": "nir", "region_id": region_id},
        "extension1_manifest_sha256": file_sha256(EXT_MANIFEST),
        "source_record_ids": {spot: setup[0].filepath for spot, setup in setups.items()},
        "source_noise_sigmas": {spot: setup[3] for spot, setup in setups.items()},
        "covariance_replicates": REPLICATES, "bootstrap_resamples": BOOTSTRAPS,
        "steps": STEPS, "parameter_scales": SCALES, "descriptor_order": DESCRIPTORS,
        "seeds": {
            "covariance_formula": "20261015 + 100000*model_index + 1000*spot_index + replicate",
            "replicate_indices": list(range(REPLICATES)), "bootstrap": 20261016,
            "bootstrap_rng_policy": "reset default_rng(20261016) for each model x SPOT",
            "draw_order": "sorted native context grid",
            "covariance": {
                f"K{model}/SPOT{spot}": [20261015 + 100000 * model + 1000 * i + r
                                       for r in range(REPLICATES)]
                for model in (1, 2) for i, spot in enumerate("ABCDEFG", 1)
            },
        },
        "package_versions": {name: version(name) for name in ("numpy", "scipy", "pybaselines")},
        "python_version": platform.python_version(), "retained_descriptor_sets": retained_sets,
        "same_dimension_singular_values_comparable": comparable,
        "elapsed_seconds": perf_counter() - started,
        "command": [sys.executable, str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
        "not_established": ["global structural identifiability", "nonlinear estimator uncertainty",
                            "identifiability of the full descriptor probability distribution"],
        "slope_proxy_assumptions": [
            "all 7 potentials", "independent noise between potentials",
            "same R and Sigma_d at every potential", "intercept", "linear potential response",
            "same nuisance freedom", "no drift or temporal correlation",
        ],
        "preprocessing_resolution_policy": (
            "nonconverged deterministic state flagged pipeline_derivative_unresolved; "
            "unchanged staged path supplies no descriptor-level termination-error bound"
        ),
        "outputs_sha256": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()},
    }
    write_json(output / "manifest.json", manifest)
    counts = Counter(flag for case in cases for flag in case.get("applicability_status", []))
    readme = (
        "# Frozen local response-matrix precision proxy 1\n\n"
        "software_status: RUN_COMPLETE (manifest.json; software checks in NODE_REPORT.md).\n"
        "scientific_status: SYNTHETIC_EXPLORATORY (headline.csv, svd.json, finite_change.csv).\n"
        "native_gui_status: NOT_APPLICABLE.\n\n"
        "analysis_target: deterministic local descriptor response with base-state empirical noise weighting.\n"
        "reported_precision: local_linear_precision_proxy.\n\n"
        f"K1 and K2 are separate models; SPOT A is primary and B-G are background sensitivity. "
        f"All 14 model x SPOT cases use 200 noise replicates and 500 covariance bootstrap resamples. "
        f"Applicability statuses: {dict(counts)}.\n\n"
        "Every SD is a local linear surrogate value, not an estimator SD or a Cramer-Rao bound. "
        "Results are conditional on known eta, component spacing and shared component shape. "
        "Weak at registered scales is not a detection or identification criterion. "
        "Leave-one-nuisance-out means precision if this nuisance were known, not the cause. "
        "Bootstrap spreads describe stability of the covariance estimate only, not a confidence interval.\n\n"
        f"Same-dimension singular-value comparison available: {comparable}. "
        "If retained descriptor sets differ, singular values are not compared as same-dimension results.\n\n"
        "The iid seven-potential slope SD proxy assumes all 7 potentials, independent noise between "
        "potentials, the same R and Sigma_d at every potential, an intercept, linear potential response, "
        "the same nuisance freedom, and no drift or temporal correlation.\n\n"
        "Not established: global structural identifiability; nonlinear estimator uncertainty; "
        "identifiability of the full descriptor probability distribution. "
        "No 4AB inversion, 4AB-guided search, correction of any 4AB number, or holdout access. "
        "Paired-noise mean response, spacing/ratio families, free eta/per-component shape, "
        "nonlinear profile likelihood and 4AB projection are not done here.\n\n"
        "Nonconverged deterministic states are flagged pipeline_derivative_unresolved because the "
        "unchanged preprocessing path has no registered descriptor-level termination-error bound. "
        "No flagged descriptor is removed. Refused descriptors and complete-case exclusions are recorded "
        "in each K*-SPOT*.json, including all state selections and preprocessing receipts. "
        "No graph refresh or shared session_handoff update is made under the two-file write scope.\n\n"
        f"{readme_findings(cases)}"
    )
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(f"COMPLETE output={output} cases={len(cases)} elapsed_seconds={perf_counter() - started:.3f}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
