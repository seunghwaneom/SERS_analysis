#!/usr/bin/env python3
"""Frozen v2.1 deterministic local response, with empirical base-noise weighting."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.metadata import version
from hashlib import sha256
import csv
import json
from io import StringIO
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any
import warnings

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
from sers_core.types import SpectralRecord, canonical_json_bytes, freeze_json_mapping

PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2.1-identifiability-1.md"
VARIANT_PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2.1-identifiability-1-arpls-convergence.md"
AUDIT_PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2.1-identifiability-1-accuracy-audit.md"
AUDIT_REFERENCE = ROOT / ".omc/state/band-v2.1-identifiability-arpls500-20261014"
AUDIT_TOLERANCES = (1e-6, 1e-8, 1e-10)
PARENT_RESULTS = ROOT / ".omc/state/band-v2.1-identifiability-20261014-r2"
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


def array_sha256(*arrays: np.ndarray) -> str:
    digest = sha256()
    for array in arrays:
        value = np.ascontiguousarray(array, dtype="<f8")
        digest.update(canonical_json_bytes(list(value.shape)))
        digest.update(value.tobytes())
    return digest.hexdigest()


def termination_class(termination: str, finite: bool, history: list[float], tol: float) -> str:
    if not finite or termination == "provider_failed":
        return "provider_failed"
    if termination == "insufficient_negative_residuals":
        return "degenerate_early_exit"
    if history and history[-1] < tol:
        return "converged"
    return "iteration_limit" if termination == "iteration_limit" else "degenerate_early_exit"


class AuditedProvider(ProjectBaselineProvider):
    """Override only synthetic processing; source_setup never receives this provider."""

    def __init__(self, maximum_spacing_ratio: float, max_iter: int) -> None:
        super().__init__(maximum_spacing_ratio=maximum_spacing_ratio)
        self.max_iter = max_iter
        self.audit: Row = {}

    def estimate(self, x, y, spec, *, cancel_check=None):
        parent = dict(spec.parameters)
        effective = {**parent, "max_iter": self.max_iter}
        if any(key.startswith("stability_") for key in effective):
            raise ValueError("The registered variant excludes output-stability policy.")
        spec = replace(spec, parameters=freeze_json_mapping(effective.items()))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = super().estimate(x, y, spec, cancel_check=cancel_check)
        diagnostics = json.loads(canonical_json_bytes(result.diagnostics))
        history = diagnostics.get("tol_history", [])
        finite = bool(np.all(np.isfinite(result.baseline)) and np.all(np.isfinite(result.corrected)))
        # Reconstruct exactly the provider grid used before baseline interpolation.
        if diagnostics["irregular_grid_interpolated"]:
            from sers_core.preprocess import _uniform_grid
            px, py, _ = _uniform_grid(x, y, float(np.median(np.diff(x))))
            import pybaselines
            pb, _ = pybaselines.Baseline(x_data=px).arpls(py, **effective)
            residual = py - pb
        else:
            residual = result.corrected
        negative = residual[residual < 0]
        self.audit = {
            "parent_preprocessing_parameters": parent,
            "effective_preprocessing_parameters": effective,
            "max_iter_argument": self.max_iter, "n_tol_evaluations": len(history),
            "tol_history": history, "last_weight_relative_change": history[-1] if history else None,
            "termination": termination_class(result.termination, finite, history, effective["tol"]),
            "provider_converged": result.converged,
            "negative_residual_count": int(negative.size),
            "negative_residual_mean": float(np.mean(negative)) if negative.size else None,
            "negative_residual_sd": float(np.std(negative)) if negative.size else None,
            "warnings": [{"type": type(w.message).__name__, "message": str(w.message)} for w in caught],
            "baseline_finite": bool(np.all(np.isfinite(result.baseline))),
            "corrected_finite": bool(np.all(np.isfinite(result.corrected))),
        }
        return result


class AccuracyAuditProvider(AuditedProvider):
    """Independent registered termination level; the generator is never changed."""

    def __init__(self, maximum_spacing_ratio: float, tol: float) -> None:
        if tol not in AUDIT_TOLERANCES:
            raise ValueError("Only the registered accuracy-audit ladder is accepted.")
        super().__init__(maximum_spacing_ratio, 2000)
        self.tol = tol

    def estimate(self, x, y, spec, *, cancel_check=None):
        parent = dict(spec.parameters)
        spec = replace(spec, parameters=freeze_json_mapping({**parent, "tol": self.tol}.items()))
        result = super().estimate(x, y, spec, cancel_check=cancel_check)
        diagnostics = json.loads(canonical_json_bytes(result.diagnostics))
        auxiliary = bool(diagnostics["irregular_grid_interpolated"])
        self.audit.update(
            parent_preprocessing_parameters=parent, negative_residual_sd_ddof=0,
            negative_residual_statistics_source=(
                "auxiliary_provider_grid_rerun" if auxiliary else "descriptor_producing_run"),
            auxiliary_provider_grid_rerun={
                "executed": auxiliary, "separate_from_descriptor_producing_run": True,
                "effective_preprocessing_parameters": self.audit["effective_preprocessing_parameters"],
                "negative_residual_count": self.audit["negative_residual_count"] if auxiliary else None,
                "negative_residual_mean": self.audit["negative_residual_mean"] if auxiliary else None,
                "negative_residual_sd": self.audit["negative_residual_sd"] if auxiliary else None,
                "negative_residual_sd_ddof": 0,
            },
        )
        return result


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


def raw_record(setup: Setup, model: int, spot: str, theta: Row, label: str, seed: int | None):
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
    return raw


def raw_identity(raw: SpectralRecord) -> str:
    return array_sha256(raw.wavenumbers, raw.intensities)


def pipeline_state(
    context: SensitivityInputs, setup: Setup, provider: ProjectBaselineProvider,
    model: int, spot: str, theta: Row, label: str, seed: int | None = None,
) -> Row:
    raw = raw_record(setup, model, spot, theta, label, seed)
    source, grid, _, _ = setup
    plan = context.plan
    assert plan.candidates is not None
    synthetic_plan = replace(plan, candidates=replace(
        plan.candidates, record_ids=(raw.filepath,), record_digests=(),
    ))
    working = _prepare_staged_working_records(
        [raw], context.config, plan.acquisition_profile, cancel_check=None,
    )
    try:
        inputs = _build_staged_region_input(
            working, context.region, synthetic_plan, provider, cancel_check=None,
        )
    except Exception as error:
        if not isinstance(provider, AuditedProvider):
            raise
        parent_parameters = dict(plan.acquisition_profile.discovery.baseline.parameters)
        failure = {
            "label": label, "theta": theta, "seed": seed,
            "values": np.full(len(DESCRIPTORS), np.nan),
            "reasons": ["provider_failed"] * len(DESCRIPTORS),
            "selections": [None] * len(DESCRIPTORS), "maxima": [None] * len(DESCRIPTORS),
            "preprocessing": {"termination": "provider_failed", "iterations": None},
            "pipeline_derivative_unresolved": True, "raw_input_sha256": raw_identity(raw),
            "reestimated_sigma": None,
            "termination_audit": {
                "termination": "provider_failed", "max_iter_argument": provider.max_iter,
                "n_tol_evaluations": 0, "tol_history": [], "last_weight_relative_change": None,
                "provider_converged": False, "negative_residual_count": None,
                "negative_residual_mean": None, "negative_residual_sd": None,
                "warnings": [], "exception_type": type(error).__name__, "exception_message": str(error),
                "baseline_finite": False, "corrected_finite": False,
                "parent_preprocessing_parameters": parent_parameters,
                "effective_preprocessing_parameters": {**parent_parameters, "max_iter": provider.max_iter},
            },
        }
        if isinstance(provider, AccuracyAuditProvider):
            failure["termination_audit"].update(
                negative_residual_sd_ddof=0, negative_residual_statistics_source="unavailable",
                auxiliary_provider_grid_rerun={"executed": None,
                                              "separate_from_descriptor_producing_run": True},
                effective_preprocessing_parameters={
                    **parent_parameters, "max_iter": 2000, "tol": provider.tol},
            )
        return failure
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
    result = {
        "label": label, "theta": theta, "seed": seed, "values": np.asarray(values),
        "reasons": reasons, "selections": selections, "maxima": maxima,
        "preprocessing": baseline,
        # A non-converged deterministic state has no registered descriptor-level
        # termination-error bound. Conservatively flag it rather than invent one.
        "pipeline_derivative_unresolved": baseline["termination"] != "converged",
    }
    if isinstance(provider, AuditedProvider):
        parent_equivalent = raw_record(setup, model, spot, theta, label, seed)
        if raw_identity(raw) != raw_identity(parent_equivalent):
            raise ValueError("Synthetic raw input differs from parent-equivalent construction.")
        result.update(
            raw_input_sha256=raw_identity(raw), termination_audit=provider.audit.copy(),
            parent_equivalent_raw_input_sha256=raw_identity(parent_equivalent),
            reestimated_sigma=inputs.sigma_values[0],
        )
    if isinstance(provider, AccuracyAuditProvider):
        result.update(native_grid_sha256=array_sha256(x),
                      native_mask_sha256=array_sha256(mask))
    return result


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


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2)) if matrix.size else 0.0


def audit_environment() -> Row:
    stream = StringIO()
    with redirect_stdout(stream):
        np.show_config()
    return {
        "numpy": version("numpy"), "scipy": version("scipy"),
        "pybaselines": version("pybaselines"), "python": platform.python_version(),
        "platform": platform.platform(), "numpy_blas_lapack_configuration": stream.getvalue(),
        "thread_settings": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }


def audit_cutoff_geometry(
    G: np.ndarray, c: float, delta_null_projection_threshold: float = 1e-8,
) -> Row:
    """Separate cutoff-specific null space; never relabel parent precision()."""
    result: Row = {
        "svd_relative_cutoff": c,
        "delta_null_projection_threshold": delta_null_projection_threshold,
        "dtype": str(G.dtype), "environment": audit_environment(),
        "status": "matrix_not_comparable", "rank_c": None, "delta_label": None,
    }
    if G.ndim != 2 or not np.all(np.isfinite(G)) or G.shape[1] == 0:
        return result
    u, s, vh = np.linalg.svd(G, full_matrices=True)
    maximum = float(s[0]) if s.size else 0.0
    rank = int(np.count_nonzero(s > c * maximum)) if maximum else 0
    null = vh[rank:].T
    projector = null @ null.T
    projection = float(np.linalg.norm(projector[:, 0]))
    extended = np.pad(s, (0, G.shape[1] - s.size))
    cut_gap = float(extended[rank - 1] - extended[rank]) if 0 < rank < len(extended) else None
    k = s.size
    result.update(
        status="available", singular_values=s, rank_c=rank, V0_c=null, P_c=projector,
        p_c=projection,
        delta_label="not_estimable" if projection > delta_null_projection_threshold else "estimable",
        singular_value_gap_at_cut=cut_gap,
        singular_value_gap_at_cut_reason=(
            None if cut_gap is not None else "full_column_rank" if rank == G.shape[1]
            else "no_retained_singular_value"),
        svd_reconstruction_residual=spectral_norm(G - (u[:, :k] * s) @ vh[:k]),
        U_orthogonality_error=spectral_norm(u.T @ u - np.eye(u.shape[1])),
        V_orthogonality_error=spectral_norm(vh @ vh.T - np.eye(vh.shape[0])),
        reference_scale=maximum, gap_c=float(np.min(np.abs(extended - c * maximum))),
    )
    return result


def audit_scope_margins(
    G0: np.ndarray, matrices: list[np.ndarray | None], c: float, eta: float | None,
    *, finalized: bool = True,
) -> Row:
    reference = audit_cutoff_geometry(G0, c)
    comparable = all(g is not None and g.shape == G0.shape and np.all(np.isfinite(g))
                     for g in matrices) and reference["status"] == "available"
    geometries = [audit_cutoff_geometry(g, c) for g in matrices if g is not None] if comparable else []
    ranks = [g["rank_c"] for g in geometries]
    labels = [g["delta_label"] for g in geometries]
    result: Row = {
        "observed_rank_consistency": ("unchanged" if len(set(ranks)) == 1 else "changed")
        if comparable else "unavailable",
        "observed_delta_label_consistency": ("unchanged" if len(set(labels)) == 1 else "changed")
        if comparable else "unavailable",
        "observed_ranks": ranks, "observed_delta_labels": labels,
        # Informational only (not a protocol status): None unless the scope has one common rank.
        "reference_rank_differs_from_scope": (
            ranks[0] != reference["rank_c"] if comparable and len(set(ranks)) == 1 else None),
        "p_c": [g["p_c"] for g in geometries], "p_c_reference": reference.get("p_c"),
        "eta": eta, "gap_c": reference.get("gap_c"), "weyl_margin_ratio_c": None,
        "rank_margin_diagnostic": "not_evaluable",
        "m_delta_c": None, "Delta_p_obs": None, "Delta_P_obs": None, "xi_delta_obs": None,
        "delta_projection_margin_diagnostic": "not_evaluable",
        "margins_finalized": False, "reason": None,
    }
    if not comparable or eta is None or not np.isfinite(eta):
        result["reason"] = "matrix_not_comparable"
        return result
    if not finalized:
        result["reason"] = "provider_nonconverged_provisional"
        return result
    result["margins_finalized"] = True
    gap = reference["gap_c"]
    if reference["reference_scale"] == 0:
        result["rank_margin_diagnostic"] = "zero_reference_scale"
    elif gap == 0:
        result["rank_margin_diagnostic"] = "on_rank_cutoff"
    else:
        ratio = (1 + c) * eta / gap
        result.update(weyl_margin_ratio_c=ratio, rank_margin_diagnostic=(
            "outside_observed_variation_envelope" if ratio < 1 else
            "overlaps_observed_variation_envelope"))
    if len(set(ranks)) > 1:
        result["delta_projection_margin_diagnostic"] = "nullspace_dimension_changed"
        return result
    margin = abs(reference["p_c"] - 1e-8)
    differences = [g["P_c"] - reference["P_c"] for g in geometries]
    xi = max(float(np.linalg.norm(p[:, 0])) for p in differences)
    result.update(
        m_delta_c=margin, Delta_p_obs=max(abs(g["p_c"] - reference["p_c"]) for g in geometries),
        Delta_P_obs=max(spectral_norm(p) for p in differences), xi_delta_obs=xi,
        delta_projection_margin_diagnostic=(
            "on_estimability_threshold" if margin == 0 else
            "outside_observed_projection_variation" if xi < margin else
            "overlaps_observed_projection_variation"),
    )
    return result


def audit_variations(
    G0: np.ndarray, grid: Mapping[tuple[float, float], np.ndarray | None],
    provisional: set[tuple[float, float]],
) -> Row:
    def distance(first, second):
        if first is None or second is None or first.shape != second.shape:
            return None
        return spectral_norm(first - second) if np.all(np.isfinite(first - second)) else None

    def radius(values):
        return max(values) if values and all(v is not None for v in values) else None

    primary = {tau: grid[tau, 0.5] for tau in AUDIT_TOLERANCES}
    eta_tol = radius([distance(primary[tau], G0) for tau in AUDIT_TOLERANCES[1:]])
    eta_grid = radius([distance(g, G0) for g in grid.values()])
    step = {str(tau): {str(a): distance(grid[tau, a], primary[tau]) for a in (0.25, 1.0)}
            for tau in AUDIT_TOLERANCES}
    interaction = {}
    for tau in AUDIT_TOLERANCES:
        for a in (0.25, 1.0):
            first, second, third, fourth = grid[tau, a], primary[tau], grid[1e-6, a], primary[1e-6]
            interaction[f"{tau}/{a}"] = (
                spectral_norm((first - second) - (third - fourth))
                if first is not None and second is not None and third is not None and fourth is not None
                else None)
    column_rows = []
    for j in range(G0.shape[1]):
        values = []
        for tau in AUDIT_TOLERANCES[1:]:
            matrix = primary[tau]
            values.append(float(np.linalg.norm(matrix[:, j] - G0[:, j])) if matrix is not None else None)
        error = radius(values)
        threshold = 0.01 * max(1, float(np.linalg.norm(G0[:, j])))
        column_rows.append({"index": j, "E_col_j": error, "threshold": threshold,
                            "tolerance_sensitive_column": error > threshold if error is not None else None})
    scopes = {
        "tolerance_at_primary_step": ([(tau, 0.5) for tau in AUDIT_TOLERANCES], eta_tol),
        "joint_registered_grid": (list(grid), eta_grid),
    }
    for tau in AUDIT_TOLERANCES:
        scopes[f"step_at_each_tolerance/{tau}"] = (
            [(tau, a) for a in STEPS], radius(list(step[str(tau)].values())))
    cutoffs = {}
    for c in AUDIT_TOLERANCES:
        rows = {}
        for scope, (keys, eta) in scopes.items():
            rows[scope] = audit_scope_margins(
                G0, [grid[key] for key in keys], c, eta,
                finalized=not any(key in provisional for key in keys))
        rows["step_at_each_tolerance"] = {
            str(tau): rows.pop(f"step_at_each_tolerance/{tau}") for tau in AUDIT_TOLERANCES}
        cutoffs[str(c)] = rows
    return {
        "eta_6_8": distance(primary[1e-6], primary[1e-8]),
        "eta_8_10": distance(primary[1e-8], primary[1e-10]),
        "eta_6_10": distance(primary[1e-6], primary[1e-10]),
        "eta_tol": eta_tol, "eta_grid": eta_grid, "registered_grid_variation": eta_grid,
        "step_variation": step, "interaction_norms": interaction,
        "column_diagnostics": column_rows, "cutoff_results": cutoffs,
    }


def audit_response(states: list[Row], reference: Row, a: float) -> Row:
    """Subtract retained descriptor values first; no dropping or zero filling."""
    indices = [DESCRIPTORS.index(tuple(d)) for d in reference["descriptor_order"]]
    names = reference["parameter_order"]
    axis = {s["label"]: s for s in states}
    required = [axis["base"]]
    for name in names:
        required.extend(axis[f"{name}/{signed}"] for signed in (a, -a))
    if not all(np.all(np.isfinite(np.asarray(s["values"], float)[indices])) for s in required):
        return {"status": "unavailable", "reason": "incomplete_descriptor_refusal",
                "R_det_S_theta": None, "R_det": None, "G": None}
    response = np.column_stack([
        (axis[f"{name}/{a}"]["values"][indices] - axis[f"{name}/{-a}"]["values"][indices]) / (2 * a)
        for name in names])
    l = np.asarray(reference["whitening"]["L"], float)
    status = ("available" if all(s["termination_audit"]["termination"] == "converged" for s in required)
              else "provider_nonconverged_provisional")
    return {"status": status, "reason": None, "R_det_S_theta": response,
            "R_det": response / np.asarray(reference["scales"])[None, :], "G": l @ response}


def audit_reference_replay(states: list[Row], reference: Row, response: Row) -> Row:
    expected = [s for s in reference["states"] if not s["label"].startswith("weakest/")]
    stages = []
    for field in ("raw_input_sha256",):
        if [s[field] for s in states] != [s[field] for s in expected]:
            return {"status": "input_mismatch", "stage": field, "checked": stages}
        stages.append(field)
    # pipeline_state checks x and mask against the same immutable source context.
    stages.extend(("native_grid", "native_mask"))
    if len(states) != len(expected):
        return {"status": "reference_replay_mismatch", "stage": "state_order", "checked": stages}
    for actual, frozen in zip(states, expected):
        if actual["label"] != frozen["label"] or actual["theta"] != frozen["theta"]:
            return {"status": "reference_replay_mismatch", "stage": "state_order", "checked": stages}
        first, second = np.asarray(actual["values"], float), np.asarray(frozen["values"], float)
        finite = np.isfinite(second)
        if (not np.array_equal(np.isfinite(first), finite) or
                first[finite].tobytes() != second[finite].tobytes()):
            return {"status": "reference_replay_mismatch", "stage": "descriptor_values",
                    "state_label": actual["label"], "actual_values": first,
                    "reference_values": second, "checked": stages}
        for field in ("selections", "maxima", "reasons"):
            if actual[field] != frozen[field]:
                return {"status": "reference_replay_mismatch", "stage": field, "checked": stages}
    stages.extend(("descriptor_values", "selections", "maxima", "reasons"))
    for field, other in (("R_det_S_theta", "R_det_S_theta"), ("R_det", "R_det"), ("G", "A")):
        actual = response[field]
        frozen = np.asarray(reference[other], float)
        if actual is None or actual.shape != frozen.shape or actual.tobytes() != frozen.tobytes():
            return {"status": "reference_replay_mismatch", "stage": field, "checked": stages}
        stages.append(field)
    return {"status": "bit_for_bit", "checked": stages}


def accuracy_audit_case(
    context: SensitivityInputs, setup: Setup, model: int, spot: str, reference: Row,
) -> Row:
    started = perf_counter()
    names = parameter_names(model)
    case: Row = {
        "model": f"K{model}", "spot": spot, "descriptor_order": reference["descriptor_order"],
        "parameter_order": reference["parameter_order"], "scales": reference["scales"],
        "L_star": reference["whitening"]["L"], "G0": reference["A"],
        "whitening_source": "cap500 reference", "whitening_reestimated": False,
        "precision_scope": "reference retained covariance subspace",
        "reference_covariance_uncertainty_assessed_here": False,
        "descriptor_derivative_accuracy_status": "not_certified_by_finite_grid_audit",
        "audit_completeness": "complete", "levels": {},
    }
    grid: dict[tuple[float, float], np.ndarray | None] = {}
    provisional: set[tuple[float, float]] = set()
    expected = {s["label"]: s for s in reference["states"] if not s["label"].startswith("weakest/")}
    expected_grid = array_sha256(setup[1])
    expected_mask = array_sha256(context.inputs.fit_masks[
        context.inputs.record_ids.index(setup[0].filepath)])
    case.update(native_grid_sha256=expected_grid, native_mask_sha256=expected_mask,
                native_mask_reference_source="immutable reference source and analysis plan")
    for tau in AUDIT_TOLERANCES:
        provider = AccuracyAuditProvider(
            context.plan.acquisition_profile.discovery.maximum_spacing_ratio, tau)
        states = [pipeline_state(context, setup, provider, model, spot, {}, "base")]
        for name in names:
            for a in STEPS:
                for signed in (a, -a):
                    states.append(pipeline_state(
                        context, setup, provider, model, spot,
                        {name: signed * SCALES[name]}, f"{name}/{signed}"))
        for state in states:
            if state["raw_input_sha256"] != expected[state["label"]]["raw_input_sha256"]:
                case.update(audit_completeness="input_mismatch",
                            input_mismatch_state=state["label"])
                return case
            if state["termination_audit"]["termination"] != "provider_failed" and (
                    state["native_grid_sha256"] != expected_grid or
                    state["native_mask_sha256"] != expected_mask):
                case.update(audit_completeness="input_mismatch",
                            input_mismatch_state=state["label"], input_mismatch_stage="native_grid_or_mask")
                return case
        level: Row = {"states": states, "matrices": {}}
        case["levels"][str(tau)] = level
        for a in STEPS:
            result = audit_response(states, reference, a)
            level["matrices"][str(a)] = result
            grid[tau, a] = result["G"]
            if result["status"] == "unavailable":
                case["audit_completeness"] = "incomplete_descriptor_refusal"
            elif result["status"] == "provider_nonconverged_provisional":
                provisional.add((tau, a))
                if case["audit_completeness"] == "complete":
                    case["audit_completeness"] = "incomplete_nonconvergence"
        if tau == 1e-6:
            replay = audit_reference_replay(states, reference, level["matrices"]["0.5"])
            case["reference_replay"] = replay
            if replay["status"] != "bit_for_bit":
                case["audit_completeness"] = replay["status"]
                return case
        l = np.asarray(reference["whitening"]["L"], float)
        indices = [DESCRIPTORS.index(tuple(d)) for d in reference["descriptor_order"]]
        axis = {s["label"]: s for s in states}
        finite = []
        for j, name in enumerate(names):
            q = {a: l @ (axis[f"{name}/{a}"]["values"][indices] - states[0]["values"][indices])
                 for a in (*STEPS, *(-a for a in STEPS))}
            finite.append({"parameter": name, **finite_changes(q)} if all(
                np.all(np.isfinite(value)) for value in q.values()) else {
                    "parameter": name, "status": "unavailable", "reason": "incomplete_descriptor_refusal"})
        level["finite_changes"] = finite
        for a in STEPS:
            result = level["matrices"][str(a)]
            matrix = result["G"]
            if matrix is None:
                result.update(cutoff_geometry=None, precision_proxies=None)
                continue
            result["cutoff_geometry"] = {str(c): audit_cutoff_geometry(matrix, c) for c in AUDIT_TOLERANCES}
            summary = precision(matrix, np.asarray(reference["scales"]))
            nuisance = np.linalg.svd(matrix[:, 1:], compute_uv=False)
            delta = summary["parameters"][0]
            result["precision_proxies"] = {
                "policy": "parent precision() at 1e-8", "precision": summary,
                "sd_delta_conditional": delta["sd_conditional"],
                "sd_delta_nuisance_free": delta["sd_nuisance_free"], "VIF_delta": delta["VIF"],
                "nuisance_submatrix_singular_values": nuisance,
                "nuisance_submatrix_rank": int(np.count_nonzero(nuisance > 1e-8 * nuisance[0]))
                if nuisance.size else 0,
            }
    case.update(audit_variations(np.asarray(reference["A"]), grid, provisional))
    case["elapsed_seconds"] = perf_counter() - started
    return case


def run_accuracy_audit(output: Path, argv: list[str]) -> int:
    started = perf_counter()
    reference_manifest = json.loads((AUDIT_REFERENCE / "manifest.json").read_text(encoding="utf-8"))
    immutable = {}
    for directory in (PARENT_RESULTS, AUDIT_REFERENCE):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        immutable.update({str(directory / name): digest for name, digest in manifest["outputs_sha256"].items()})
        immutable[str(directory / "manifest.json")] = file_sha256(directory / "manifest.json")
    for path, digest in immutable.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Immutable parent/reference evidence mismatch: {path}")
    protocols = {str(p): file_sha256(p) for p in (PROTOCOL, VARIANT_PROTOCOL, AUDIT_PROTOCOL)}
    code = {str(p): file_sha256(p) for p in (
        Path(__file__), ROOT / "tests/test_band_v2_identifiability.py",
        *(Path(p) for p in reference_manifest["code_sha256"]))}
    parent = reference_manifest["parent_plan"]
    context = load_sensitivity_inputs(parent["path"], parent["base_dir"], "nir", parent["region_id"])
    if context.parent_plan_file_sha256 != parent["sha256"]:
        raise ValueError("Immutable reference analysis plan mismatch.")
    setups = {spot: extension.source_setup(context, spot) for spot in "ABCDEFG"}
    for path, digest in reference_manifest["source_sha256"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Reference source input mismatch: {path}")
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    tables: dict[str, list[Row]] = {name: [] for name in (
        "variation_measures", "column_diagnostics", "cutoff_geometry", "margins",
        "precision_proxies", "termination", "finite_changes")}
    mismatch = False
    for model in (1, 2):
        for spot in "ABCDEFG":
            print(f"AUDIT START K{model} SPOT{spot}", flush=True)
            setup = setups[spot]
            generator = reference_manifest["generator"][spot]
            frozen = json.loads((AUDIT_REFERENCE / f"K{model}-SPOT{spot}.json").read_text(encoding="utf-8"))
            case: Row
            if (array_sha256(setup[1]) != generator["native_grid_sha256"] or
                    array_sha256(setup[2]) != generator["source_background_sha256"] or
                    setup[3] != generator["injected_noise_sigma"]):
                case = {"model": f"K{model}", "spot": spot, "audit_completeness": "input_mismatch",
                        "descriptor_derivative_accuracy_status": "not_certified_by_finite_grid_audit"}
            else:
                case = accuracy_audit_case(context, setup, model, spot, frozen)
            write_json(output / f"K{model}-SPOT{spot}.json", case)
            cases.append(case)
            tags = {"model": f"K{model}", "spot": spot}
            print(f"AUDIT DONE K{model} SPOT{spot} {case['audit_completeness']}", flush=True)
            if case["audit_completeness"] in ("input_mismatch", "reference_replay_mismatch"):
                mismatch = True
                break
            tables["variation_measures"].append({**tags, **{key: case[key] for key in (
                "audit_completeness", "eta_6_8", "eta_8_10", "eta_6_10", "eta_tol", "eta_grid",
                "registered_grid_variation", "step_variation", "interaction_norms")}})
            tables["column_diagnostics"].extend({**tags, **row} for row in case["column_diagnostics"])
            for cutoff, scopes in case["cutoff_results"].items():
                for scope, row in scopes.items():
                    entries = row.items() if scope == "step_at_each_tolerance" else [(None, row)]
                    for tau, entry in entries:
                        tables["margins"].append({**tags, "cutoff": cutoff, "scope": scope,
                                                  "tau": tau, **entry})
            for tau, level in case["levels"].items():
                tables["termination"].extend({**tags, "tau": tau, "label": s["label"],
                                               **s["termination_audit"]} for s in level["states"])
                tables["finite_changes"].extend({**tags, "tau": tau, **row}
                                                 for row in level["finite_changes"])
                for a, matrix in level["matrices"].items():
                    if matrix["cutoff_geometry"] is not None:
                        tables["cutoff_geometry"].extend(
                            {**tags, "tau": tau, "a": a, "cutoff": c, **g}
                            for c, g in matrix["cutoff_geometry"].items())
                    tables["precision_proxies"].append(
                        {**tags, "tau": tau, "a": a, "matrix_status": matrix["status"],
                         **(matrix["precision_proxies"] or {})})
        if mismatch:
            break
    for name, rows in tables.items():
        write_table(output / f"{name}.csv", rows)
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    for path, digest in {**immutable, **protocols, **code}.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen evidence/code changed during audit: {path}")
    manifest = {
        "protocol_sha256": protocols, "code_sha256": code,
        "reference_manifest_sha256": file_sha256(AUDIT_REFERENCE / "manifest.json"),
        "immutable_parent_reference_sha256": immutable,
        "raw_input_sha256": {
            f"{c['model']}/SPOT{c['spot']}": {
                tau: {s["label"]: s["raw_input_sha256"] for s in level["states"]}
                for tau, level in c.get("levels", {}).items()} for c in cases},
        "source_sha256": {s[0].filepath: file_sha256(s[0].filepath) for s in setups.values()},
        "native_grid_sha256": {spot: array_sha256(s[1]) for spot, s in setups.items()},
        "native_mask_sha256": {spot: array_sha256(context.inputs.fit_masks[
            context.inputs.record_ids.index(s[0].filepath)]) for spot, s in setups.items()},
        "environment": audit_environment(), "tolerances": AUDIT_TOLERANCES, "steps": STEPS,
        "max_iter": 2000, "whitening_source": "cap500 reference", "whitening_reestimated": False,
        "reference_replay_status": "mismatch_stopped" if mismatch else "bit_for_bit",
        "elapsed_seconds": perf_counter() - started,
        "command": [sys.executable, str(Path(__file__)), *argv],
        "outputs_sha256": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()},
    }
    wording = AUDIT_PROTOCOL.read_text(encoding="utf-8").split('## Reporting wording (fixed)\n\n"')[1]
    wording = wording.split('"\nWhen citing')[0].replace("\n", " ")
    (output / "README.md").write_text(
        "software_status: " + ("REFERENCE_REPLAY_STOPPED" if mismatch else "RUN_COMPLETE") +
        " (manifest.json; NODE_REPORT.md).\n"
        "scientific_status: SYNTHETIC_DETERMINISTIC_NUMERICAL_SENSITIVITY_AUDIT "
        "(K*-SPOT*.json; margins.csv).\n"
        "native_gui_status: NOT_APPLICABLE.\n\n" + wording + "\n", encoding="utf-8")
    manifest["outputs_sha256"]["README.md"] = file_sha256(output / "README.md")
    write_json(output / "manifest.json", manifest)
    print(f"AUDIT COMPLETE output={output} elapsed_seconds={perf_counter() - started:.3f}", flush=True)
    return 1 if mismatch else 0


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


def state_key(state: Row) -> tuple[bytes, str]:
    return canonical_json_bytes(state["theta"]), state["raw_input_sha256"]


def variant_status(case: Row) -> Row:
    deterministic = Counter(s["termination_audit"]["termination"] for s in case["states"])
    noise = Counter(s["termination_audit"]["termination"] for s in case["noise_states"])
    status = "all_deterministic_states_converged"
    for termination, label in (
        ("iteration_limit", "deterministic_iteration_limit_present"),
        ("degenerate_early_exit", "deterministic_degenerate_exit_present"),
        ("provider_failed", "provider_failure_present"),
    ):
        if deterministic[termination] or (termination == "provider_failed" and noise[termination]):
            status = label
    unresolved = any(s["preprocessing"]["termination"] != "converged" for s in case["states"])
    return {
        "arpls_termination_status": status, "deterministic_termination_counts": dict(deterministic),
        "legacy_pipeline_derivative_unresolved": unresolved,
        "legacy_flag_scope": "arpls_termination_only",
        "descriptor_derivative_accuracy_status": "not_assessed_by_iteration_cap_variant",
        "noise_counts": {
            "requested": len(case["noise_states"]), "converged": noise["converged"],
            "iteration_limited": noise["iteration_limit"],
            "degenerate_exit": noise["degenerate_early_exit"], "provider_failed": noise["provider_failed"],
            "descriptor_evaluable": sum(np.all(np.isfinite(s["values"])) for s in case["noise_states"]),
            "used_in_covariance": case.get("n_complete", 0),
        },
    }


def paired_comparison(parent: Row, variant: Row, setup: Setup) -> Row:
    """Compare identical inputs, never adaptive directions by their labels."""
    model, spot = int(parent["model"][1:]), parent["spot"]
    for state in parent["states"] + parent["noise_states"]:
        raw = raw_record(setup, model, spot, state["theta"], state["label"], state["seed"])
        state["raw_input_sha256"] = raw_identity(raw)
    parent_states = {state_key(s): s for s in parent["states"] + parent["noise_states"]
                     if not s["label"].startswith("weakest/")}
    paired, unmatched = [], []
    for state in variant["states"] + variant["noise_states"]:
        other = parent_states.get(state_key(state))
        if state["label"].startswith("weakest/"):
            unmatched.append({"label": state["label"], "theta": state["theta"],
                              "raw_input_sha256": state["raw_input_sha256"],
                              "status": "unpaired_adaptive_direction"})
        elif other is None:
            raise ValueError("Fixed generator raw input differs from parent-equivalent construction.")
        else:
            paired.append({
                "theta": state["theta"], "raw_input_sha256": state["raw_input_sha256"],
                "parent_label": other["label"], "variant_label": state["label"],
                "descriptor_difference": np.asarray(state["values"]) - np.asarray(other["values"], float),
                "selection_changed": state["selections"] != other["selections"],
                "refusal_status_changed": state["reasons"] != other["reasons"],
            })
    common = [d for d in parent["descriptor_order"] if d in serializable(variant["descriptor_order"])]
    pi = [parent["descriptor_order"].index(d) for d in common]
    vi = [serializable(variant["descriptor_order"]).index(d) for d in common]
    di = [DESCRIPTORS.index(tuple(d)) for d in common]
    r30 = np.asarray(parent["R_det_S_theta"])[pi]
    r500 = np.asarray(variant["R_det_S_theta"])[vi]
    cov30 = np.asarray(parent["whitening"]["Sigma_d"])[np.ix_(pi, pi)]
    cov500 = np.asarray(variant["whitening"]["Sigma_d"])[np.ix_(vi, vi)]
    l30, _ = whitening(cov30, r30)
    l500, _ = whitening(cov500, r500)
    pn = np.asarray([s["values"] for s in parent["noise_states"]], float)[:, di]
    vn = np.asarray([s["values"] for s in variant["noise_states"]], float)[:, di]
    complete = np.all(np.isfinite(pn), axis=1) & np.all(np.isfinite(vn), axis=1)
    ids = np.flatnonzero(complete)
    p, v = pn[complete], vn[complete]
    difference = v - p
    scales = np.asarray(variant["scales"])
    products = {}
    for name, l, r in (("L30_R30_S", l30, r30), ("L30_R500_S", l30, r500),
                       ("L500_R30_S", l500, r30), ("L500_R500_S", l500, r500)):
        matrix = l @ r
        products[name] = {"matrix": matrix, "precision": precision(matrix, scales),
                          "reading": "cross_metric_diagnostic" if name in
                          ("L30_R500_S", "L500_R30_S") else "local_linear_precision_proxy"}
    weak = []
    a30, a500 = l30 @ r30, l500 @ r500
    _, s30, vh30 = np.linalg.svd(a30, full_matrices=True)
    _, s500, vh500 = np.linalg.svd(a500, full_matrices=True)
    for cutoff in (1e-6, 1e-8, 1e-10, "registered_scale_1"):
        rank30 = int(np.count_nonzero(s30 >= 1)) if isinstance(cutoff, str) else int(
            np.count_nonzero(s30 > cutoff * s30[0]))
        rank500 = int(np.count_nonzero(s500 >= 1)) if isinstance(cutoff, str) else int(
            np.count_nonzero(s500 > cutoff * s500[0]))
        b30, b500 = vh30[rank30:].T, vh500[rank500:].T
        cosine = np.linalg.svd(b30.T @ b500, compute_uv=False)
        weak.append({"cutoff": cutoff, "parent_dimension": b30.shape[1],
                     "variant_dimension": b500.shape[1],
                     "principal_angles_radians": np.arccos(np.clip(cosine, 0, 1)),
                     "parent_basis": b30, "variant_basis": b500})
    bootstrap = []
    rng = np.random.default_rng(20261016)
    for b in range(BOOTSTRAPS):
        draw = rng.integers(0, len(ids), size=len(ids))
        entry: Row = {"bootstrap": b, "common_replicate_ids_drawn": ids[draw]}
        for label, values, response in (("parent", p, r30), ("variant", v, r500)):
            cov = np.atleast_2d(np.cov(values[draw], rowvar=False, ddof=1))
            l, _ = whitening(cov, response)
            entry[label] = precision(l @ response, scales)
        bootstrap.append(entry)
    return {
        "model": parent["model"], "spot": spot, "paired_states": paired,
        "unpaired_states": unmatched,
        "state_counts": {"parent": len(parent["states"]), "variant": len(variant["states"]),
                         "difference_attribution": "adaptive branch/refusal-driven direction recomputation",
                         "parent_adaptive": sum(s["label"].startswith("weakest/") for s in parent["states"]),
                         "variant_adaptive": len(unmatched)},
        "common_descriptor_order": common, "common_complete_replicate_ids": ids,
        "n_common_complete": len(ids), "paired_difference_mean": np.mean(difference, axis=0),
        "paired_difference_sd": np.std(difference, axis=0, ddof=1),
        "covariance_difference_common_complete": np.cov(v, rowvar=False) - np.cov(p, rowvar=False),
        "parent_own_complete_covariance_common_descriptors": cov30,
        "variant_own_complete_covariance_common_descriptors": cov500,
        "selection_changed_count": sum(row["selection_changed"] for row in paired),
        "refusal_status_changed_count": sum(row["refusal_status_changed"] for row in paired),
        "R30": np.asarray(parent["R_det"])[pi], "R500": np.asarray(variant["R_det"])[vi],
        "R30_S": r30, "R500_S": r500, "Delta_g": l30 @ (r500 - r30),
        "standardized_response_difference": (r500 - r30) / np.sqrt(np.diag(cov30))[:, None],
        "cross_metric_decomposition": products, "weak_subspace": weak,
        "paired_bootstrap": bootstrap,
    }


def analyze_case(
    context: SensitivityInputs, setup: Setup, model: int, spot: str, spot_index: int,
    arpls_max_iter: int | None = None,
) -> Row:
    names = parameter_names(model)
    scales = np.asarray([SCALES[name] for name in names])
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=context.plan.acquisition_profile.discovery.maximum_spacing_ratio,
    ) if arpls_max_iter is None else AuditedProvider(
        context.plan.acquisition_profile.discovery.maximum_spacing_ratio, arpls_max_iter,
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
    parser.add_argument("--arpls-max-iter", type=int, choices=(500,))
    parser.add_argument("--accuracy-audit", action="store_true")
    args = parser.parse_args(argv)
    if args.accuracy_audit and args.arpls_max_iter is not None:
        parser.error("--accuracy-audit accepts only tol {1e-6,1e-8,1e-10} and max_iter 2000.")
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        parser.error("--output must be NEW; existing destinations are never replaced.")
    if args.accuracy_audit:
        return run_accuracy_audit(output, argv if argv is not None else sys.argv[1:])
    started = perf_counter()
    reference = json.loads(EXT_MANIFEST.read_text(encoding="utf-8"))
    command = reference["command"]
    plan_path = command[command.index("--analysis-plan") + 1]
    base_dir = command[command.index("--base-dir") + 1]
    region_id = command[command.index("--region-id") + 1]
    context = load_sensitivity_inputs(str(ROOT / plan_path), base_dir, "nir", region_id)
    setups = {spot: extension.source_setup(context, spot) for spot in "ABCDEFG"}
    parent_manifest = json.loads((PARENT_RESULTS / "manifest.json").read_text(encoding="utf-8"))
    immutable = {
        str(PARENT_RESULTS / name): digest
        for name, digest in parent_manifest["outputs_sha256"].items()
    }
    immutable[str(context.parent_plan_path)] = context.parent_plan_file_sha256
    immutable[str(PROTOCOL)] = file_sha256(PROTOCOL)
    for path, digest in immutable.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Immutable parent evidence mismatch: {path}")
    code_paths = [
        Path(__file__), ROOT / "tests/test_band_v2_identifiability.py",
        *[ROOT / p for p in reference["code_sha256"]],
    ]
    hashes = {str(p): file_sha256(p) for p in dict.fromkeys(code_paths)}
    protocol_paths = (
        PROTOCOL, extension.PROTOCOL, extension.DESCRIPTOR_PROTOCOL,
        *((VARIANT_PROTOCOL,) if args.arpls_max_iter else ()),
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
            case = analyze_case(context, setups[spot], model, spot, spot_index, args.arpls_max_iter)
            if args.arpls_max_iter:
                case.update(variant_status(case))
                parent_case = json.loads(
                    (PARENT_RESULTS / f"K{model}-SPOT{spot}.json").read_text(encoding="utf-8"))
                comparison = paired_comparison(parent_case, case, setups[spot])
                write_json(output / f"comparison-K{model}-SPOT{spot}.json", comparison)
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
                **({key: case[key] for key in (
                    "arpls_termination_status", "legacy_pipeline_derivative_unresolved",
                    "legacy_flag_scope", "descriptor_derivative_accuracy_status",
                    "deterministic_termination_counts", "noise_counts",
                )} if args.arpls_max_iter else {}),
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
    for path, digest in {**hashes, **protocol_hashes, **source_hashes, **immutable}.items():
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
    if args.arpls_max_iter:
        parent_parameters = dict(context.plan.acquisition_profile.discovery.baseline.parameters)
        manifest.update({
            "arpls_max_iter": args.arpls_max_iter,
            "parent_preprocessing_parameters": parent_parameters,
            "effective_preprocessing_parameters": {**parent_parameters, "max_iter": 500},
            "immutable_parent_sha256": immutable,
            "generator": {
                spot: {
                    "generator_spec_sha256": sha256(canonical_json_bytes({
                        "grid_sha256": array_sha256(setup[1]),
                        "source_background_sha256": array_sha256(setup[2]),
                        "injected_noise_sigma": setup[3], "parent_parameters": parent_parameters,
                        "source_record_id": setup[0].filepath,
                        "source_raw_sha256": raw_identity(setup[0]),
                    })).hexdigest(),
                    "source_background_sha256": array_sha256(setup[2]),
                    "native_grid_sha256": array_sha256(setup[1]),
                    "injected_noise_sigma": setup[3],
                } for spot, setup in setups.items()
            },
        })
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
    if args.arpls_max_iter:
        nonconverged = any(
            s["termination_audit"]["termination"] != "converged"
            for c in cases for s in c["states"] + c["noise_states"])
        other_limits = any(
            any(flag in c["flags"] for flag in ("step_dependent", "nonlinear_flagged")) or
            len(set(c["precision"]["local_numerical_ranks"].values())) > 1 for c in cases)
        outcome = (
            "raising the fixed cap alone did not secure normal termination" if nonconverged else
            "termination issues decreased, other limits of the local linear interpretation remain"
            if other_limits else "the precision proxy was sensitive to the iteration-cap choice"
        )
        readme = (
            "# Synthetic sensitivity analysis of the arPLS iteration cap\n\n"
            "software_status: RUN_COMPLETE (manifest.json; NODE_REPORT.md).\n"
            "scientific_status: SYNTHETIC_EXPLORATORY (headline.csv; comparison-K*-SPOT*.json).\n"
            "native_gui_status: NOT_APPLICABLE.\n\n"
            "A synthetic sensitivity analysis of the arPLS iteration cap; convergence means the "
            "pybaselines 1.2.1 weight-change criterion was met, not that the baseline is correct "
            "or that the response matrix is accurate enough; differences are reported as "
            "sensitivity to the cap; other limitations are assessed separately.\n\n"
            f"{outcome}.\n\n"
            "descriptor_derivative_accuracy_status: not_assessed_by_iteration_cap_variant.\n"
        )
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(f"COMPLETE output={output} cases={len(cases)} elapsed_seconds={perf_counter() - started:.3f}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
