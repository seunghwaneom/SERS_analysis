"""Frozen K=1 center/asymmetry injection recovery on native SPOT observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .background_sensitivity import SensitivityInputs
from .background_sensitivity_cli import build_manifest as build_input_manifest
from .background_sensitivity_reporting import _finite_json
from .background_sensitivity_types import SensitivitySpec
from .fitters import StagedRegionFitter, _validated_voltage_matrix_input_indices
from .models import composite_pseudo_voigt
from .shape_sensitivity import _ShapeObjective, _fit_relaxed, shape_parameter_count
from .shape_sensitivity_reporting import delta_category
from .shape_sensitivity_types import SHAPE_SENSITIVITY_SCHEMA, ShapeChoice
from .types import ModelChoice

DEFAULT_REPLICATES = 20
IDENTIFIABILITY_SCHEMA = "sers-shape-identifiability/v1"
TRUTHS = {"H_shift": "shared", "H_asym": "asymmetry_free"}
MODELS = {"M_shared": "shared", "M_asym": "asymmetry_free"}
Row = dict[str, Any]


def read_shape_sidecar(directory: str | Path) -> tuple[Row, Row]:
    """Read the immutable shape payload and its native-input manifest."""
    root = Path(directory)
    with (root / "shape_sensitivity.json").open(encoding="utf-8") as stream:
        payload = json.load(stream)
    with (root / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(payload, dict) or not isinstance(manifest, dict):
        raise ValueError("Shape sidecar payload and manifest must be JSON objects.")
    if manifest.get("schema") != SHAPE_SENSITIVITY_SCHEMA:
        raise ValueError("Input is not a shape sensitivity sidecar.")
    json.dumps((payload, manifest), allow_nan=False)
    return payload, manifest


def replicate_seed(spot_id: str, truth: str, replicate: int) -> int:
    """Stable SHA-256 seed, independent of Python hash randomization and ordering."""
    key = json.dumps([spot_id, truth, replicate], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "little")


def _slope(voltages: np.ndarray, centers: np.ndarray) -> float | None:
    centered = voltages - np.mean(voltages)
    denominator = float(centered @ centered)
    return float(centered @ centers / denominator) if denominator > 0.0 else None


def _truth_parameters(trial: Row, record_ids: Sequence[str], n_points: int, variant: str) -> np.ndarray:
    if trial["status"] != "ok":
        raise ValueError(f"Generating {variant} truth failed: {trial.get('reason')}")
    records = trial["records"]
    if (
        len(records) != len(record_ids)
        or {record["record_id"] for record in records} != set(record_ids)
        or trial["n_points"] != n_points
        or sum(record["n_points"] for record in records) != n_points
        or trial["k_total"] != shape_parameter_count(
            len(record_ids), ShapeChoice("asymmetric_pseudo_voigt", 1, variant),
        )
    ):
        raise ValueError("Sidecar truth record ids, native point count or parameter count mismatch.")
    audit = json.loads(dict(trial["optimization"])["record_parameters"])
    indexed = {record["record_id"]: record["parameters"] for record in audit}
    if len(indexed) != len(audit) or set(indexed) != set(record_ids):
        raise ValueError("Sidecar physical parameter record ids mismatch.")
    physical = np.asarray([indexed[record_id] for record_id in record_ids], dtype=float)
    if physical.shape != (len(record_ids), 1, 5) or not np.all(np.isfinite(physical)):
        raise ValueError("Truth must have finite asymmetric K=1 parameters per record.")
    physical = physical[:, 0, :]
    shared_offsets = (2, 3, 4) if variant == "shared" else (2, 3)
    if any(not np.all(physical[:, offset] == physical[0, offset]) for offset in shared_offsets):
        raise ValueError("Sidecar truth violates its shared physical parameter layout.")
    return physical


def _objective(
    x_values: Sequence[np.ndarray],
    y_values: Sequence[np.ndarray],
    sigma_values: Sequence[np.ndarray],
    truth: np.ndarray,
    variant: str,
    bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
) -> _ShapeObjective:
    # The shared-layout projection keeps h, center, sigma and eta; shared a is
    # the arithmetic mean of the generating truth's record-local asymmetries.
    projection = np.concatenate((truth[:, :2].ravel(), truth[0, 2:4], [np.mean(truth[:, 4])]))
    objective = _ShapeObjective(
        x_values, y_values, sigma_values,
        ShapeChoice("asymmetric_pseudo_voigt", 1, variant), projection, bounds, sigma_bounds,
    )
    if variant == "asymmetry_free":
        for row, physical in enumerate(truth):
            objective.initial[objective.indices[row, 0]] = physical
    if np.any(objective.initial < objective.lower) or np.any(objective.initial > objective.upper):
        raise ValueError("Generating truth is outside the sidecar physical bounds.")
    return objective


def _local_identifiability(objective: _ShapeObjective, record_ids: Sequence[str]) -> Row:
    jacobian = objective.jacobian(objective.initial)
    rows = []
    start = 0
    for index, (record_id, x) in enumerate(zip(record_ids, objective.x_values, strict=True)):
        stop = start + x.size
        columns = objective.indices[index, 0, [1, 4]]
        center, asymmetry = jacobian[start:stop, columns].T
        center = center - np.mean(center)
        asymmetry = asymmetry - np.mean(asymmetry)
        denominator = float(np.linalg.norm(center) * np.linalg.norm(asymmetry))
        rows.append({
            "record_id": record_id,
            "abs_center_asymmetry_correlation": (
                abs(float(center @ asymmetry / denominator)) if denominator > 0.0 else None
            ),
            "reason": None if denominator > 0.0 else "constant_jacobian_column",
        })
        start = stop
    norms = np.linalg.norm(jacobian, axis=0)
    condition = float(np.linalg.cond(jacobian / norms)) if np.all(norms > 0.0) else None
    return {
        "records": rows,
        "column_scaled_condition_number": condition if condition is not None and math.isfinite(condition) else None,
        "condition_reason": (
            "zero_jacobian_column" if condition is None
            else "non_finite_condition_number" if not math.isfinite(condition) else None
        ),
    }


def _fit_model(
    objective: _ShapeObjective, voltages: np.ndarray, truth: np.ndarray,
    execution: Mapping[str, Any], spot_id: str,
) -> Row:
    k = shape_parameter_count(len(voltages), objective.choice)
    result: Row = {
        "status": "failed", "reason": None, "n_points": objective.n_points, "k_total": k,
        "chi2": None, "neg2_log_likelihood": None, "aicc": None, "aicc_reason": None,
        "slope_cm1_per_v": None, "slope_reason": None, "max_center_error_cm1": None,
        "record_parameters": None, "optimization": None, "winner_source": None,
    }
    try:
        parameters, winner, _, optimization = _fit_relaxed(
            objective, fit_attempts=execution["fit_attempts"], fit_maxfev=execution["fit_maxfev"],
            fit_tolerance=execution["fit_tolerance"], random_seed=execution["random_seed"],
            spot_id=spot_id,
        )
        residual = objective.residuals(parameters)
        chi2 = float(residual @ residual)
        likelihood = chi2 + sum(
            float(np.sum(np.log(2.0 * np.pi * sigma**2))) for sigma in objective.sigma_values
        )
        physical = parameters[objective.indices][:, 0, :]
        slope = _slope(voltages, physical[:, 1])
        result.update(
            status="ok", chi2=chi2, neg2_log_likelihood=likelihood,
            aicc=(
                likelihood + 2.0 * k + 2.0 * k * (k + 1) / (objective.n_points - k - 1)
                if objective.n_points > k + 1 else None
            ),
            aicc_reason=None if objective.n_points > k + 1 else "n_not_greater_than_k_plus_one",
            slope_cm1_per_v=slope, slope_reason=None if slope is not None else "constant_voltage",
            max_center_error_cm1=float(np.max(np.abs(physical[:, 1] - truth[:, 1]))),
            record_parameters=physical.tolist(), optimization=dict(optimization), winner_source=winner,
        )
        json.dumps(result, allow_nan=False)
    except Exception as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        for name in (
            "chi2", "neg2_log_likelihood", "aicc", "slope_cm1_per_v",
            "max_center_error_cm1", "record_parameters",
        ):
            result[name] = None
    return _finite_json(result)


def summarize_replicates(rows: Sequence[Row]) -> list[Row]:
    """Aggregate noisy replicates only, with explicit eligible denominators."""
    summaries = []
    for spot_id, truth in sorted({(row["spot_id"], row["truth"]) for row in rows}):
        noisy = [row for row in rows if row["spot_id"] == spot_id and row["truth"] == truth and row["replicate"] > 0]
        if not noisy:
            continue
        eligible = [row for row in noisy if row["status"] == "ok"]
        generating = "M_shared" if truth == "H_shift" else "M_asym"
        selected = sum(row["selected_model"] == generating for row in eligible)
        real_delta = noisy[0]["real_delta_aicc"]
        at_least_real = sum(row["delta_aicc"] >= real_delta for row in eligible)
        summary: Row = {
            "spot_id": spot_id, "truth": truth, "generating_model": generating,
            "replicates": len(noisy), "eligible_count": len(eligible),
            "failed_count": sum(row["status"] == "failed" for row in noisy),
            "not_evaluable_count": sum(row["status"] == "not_evaluable" for row in noisy),
            "selection_count": selected, "selection_rate": selected / len(eligible) if eligible else None,
            "delta_category_counts": {
                category: sum(row["delta_category"] == category for row in eligible)
                for category in ("strong_M_shared", "favor_M_shared", "unresolved", "favor_M_asym", "strong_M_asym")
            },
            "truth_slope_cm1_per_v": noisy[0]["truth_slope_cm1_per_v"],
            "real_delta_aicc": real_delta,
            "simulated_delta_at_least_real_count": at_least_real,
            "simulated_delta_at_least_real_fraction": at_least_real / len(eligible) if eligible else None,
        }
        for model in MODELS:
            slopes = np.asarray([
                row[f"{model}_slope_cm1_per_v"] for row in noisy
                if row[f"{model}_status"] == "ok" and row[f"{model}_slope_cm1_per_v"] is not None
            ], dtype=float)
            truth_slope = summary["truth_slope_cm1_per_v"]
            summary.update({
                f"{model}_slope_count": int(slopes.size),
                f"{model}_slope_mean": float(np.mean(slopes)) if slopes.size else None,
                f"{model}_slope_sd": float(np.std(slopes, ddof=1)) if slopes.size > 1 else None,
                f"{model}_slope_rmse": (
                    float(np.sqrt(np.mean((slopes - truth_slope)**2)))
                    if slopes.size and truth_slope is not None else None
                ),
            })
        summaries.append(summary)
    return summaries


def run_shape_identifiability(
    context: SensitivityInputs, payload: Row, manifest: Row, *,
    replicates: int = DEFAULT_REPLICATES,
) -> Row:
    """Fit both K=1 models on each generating truth and retain failed replicates."""
    if type(replicates) is not int or replicates < 1:
        raise ValueError("Replicates must be a positive integer; protocol default is 20.")
    if manifest["parent_plan_file_sha256"] != context.parent_plan_file_sha256:
        raise ValueError("Sidecar parent plan SHA-256 mismatch.")
    rebuilt = build_input_manifest(context, SensitivitySpec())
    if rebuilt["base_input_sha256"] != manifest["base_input_sha256"]:
        raise ValueError("Sidecar native input fingerprint mismatch.")
    if payload["provenance"] != manifest:
        raise ValueError("Shape payload provenance does not match its manifest.")
    if set(manifest["record_ids"]) != set(context.inputs.record_ids):
        raise ValueError("Sidecar and reconstructed record ids mismatch.")
    execution = manifest["execution"]
    fitter = StagedRegionFitter(
        context.region, context.plan.acquisition_profile,
        **{name: execution[name] for name in (
            "fit_attempts", "fit_maxfev", "fit_tolerance", "random_seed", "policy",
            "voltage_solver", "covariance_conditioning", "width_parametrization",
        )},
        assessment_max_rounds=1, residual_background="none",
    )
    sigma_bounds = fitter._sigma_bounds(ModelChoice("asymmetric_pseudo_voigt", 1))
    indexed = {}
    for trial in payload["trials"]:
        choice = trial["choice"]
        if trial["region_id"] != context.region.region_id or (
            choice["family"] != "asymmetric_pseudo_voigt" or choice["component_count"] != 1
            or choice["variant"] not in TRUTHS.values()
        ):
            continue
        key = (trial["spot_id"], choice["variant"])
        if key in indexed:
            raise ValueError("Duplicate generating SPOT/variant trial.")
        indexed[key] = trial
    scores = {
        (score["spot_id"], score["variant"]): score
        for score in payload["spot_scores"]
        if score["region_id"] == context.region.region_id
        and score["family"] == "asymmetric_pseudo_voigt" and score["component_count"] == 1
        and score["variant"] in TRUTHS.values()
    }
    spots = {matrix.rows[0].spot_id for matrix in context.matrices}
    expected = {(spot, variant) for spot in spots for variant in TRUTHS.values()}
    if set(indexed) != expected or set(scores) != expected:
        raise ValueError("Sidecar does not have both K=1 generating truths and scores for every SPOT.")
    rows, local, truths = [], [], []
    for matrix in context.matrices:
        spot_id = matrix.rows[0].spot_id
        records = tuple(row for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate"))
        record_ids = tuple(row.record_id for row in records)
        indices = _validated_voltage_matrix_input_indices(matrix, context.region, context.inputs)
        x_values, sigma_values = [
            [np.asarray(values[index])[context.inputs.fit_masks[index]] for index in indices]
            for values in (context.inputs.x_values, context.inputs.sigma_values)
        ]
        voltages = np.asarray([row.voltage for row in records], dtype=float)
        n_points = sum(x.size for x in x_values)
        for variant in TRUTHS.values():
            score = scores[(spot_id, variant)]
            if score["status"] != "ok" or score["aicc"] is None or not math.isfinite(score["aicc"]):
                raise ValueError("Real-data AICc is not evaluable for both models.")
        real_delta = scores[(spot_id, "shared")]["aicc"] - scores[(spot_id, "asymmetry_free")]["aicc"]
        for truth_name, variant in TRUTHS.items():
            physical = _truth_parameters(indexed[(spot_id, variant)], record_ids, n_points, variant)
            truth_slope = _slope(voltages, physical[:, 1])
            noiseless = [
                composite_pseudo_voigt(x, values, family="asymmetric_pseudo_voigt", component_count=1)
                for x, values in zip(x_values, physical, strict=True)
            ]
            asym_objective = _objective(
                x_values, noiseless, sigma_values, physical, "asymmetry_free",
                context.region.bounds_cm1, sigma_bounds,
            )
            local.append({
                "spot_id": spot_id, "truth": truth_name,
                **_local_identifiability(asym_objective, record_ids),
            })
            truths.append({
                "spot_id": spot_id, "truth": truth_name, "record_ids": record_ids,
                "voltages": voltages.tolist(), "record_parameters": physical.tolist(),
                "truth_slope_cm1_per_v": truth_slope, "real_delta_aicc": real_delta,
            })
            for replicate in range(replicates + 1):
                seed = replicate_seed(spot_id, truth_name, replicate)
                rng = np.random.default_rng(seed)
                simulated = [
                    y.copy() if replicate == 0 else y + rng.normal(0.0, sigma, y.size)
                    for y, sigma in zip(noiseless, sigma_values, strict=True)
                ]
                row: Row = {
                    "spot_id": spot_id, "truth": truth_name, "replicate": replicate, "seed": seed,
                    "truth_slope_cm1_per_v": truth_slope, "real_delta_aicc": real_delta,
                    "record_ids": record_ids,
                }
                fits = {}
                for model, fitted_variant in MODELS.items():
                    objective = _objective(
                        x_values, simulated, sigma_values, physical, fitted_variant,
                        context.region.bounds_cm1, sigma_bounds,
                    )
                    fits[model] = _fit_model(objective, voltages, physical, execution, spot_id)
                    row.update({f"{model}_{key}": value for key, value in fits[model].items()})
                failed = [f"{model}: {fit['reason']}" for model, fit in fits.items() if fit["status"] != "ok"]
                aiccs = [fits[model]["aicc"] for model in MODELS]
                delta = aiccs[0] - aiccs[1] if not failed and all(value is not None for value in aiccs) else None
                row.update(
                    status="failed" if failed else "ok" if delta is not None else "not_evaluable",
                    reason="; ".join(failed) if failed else "aicc_not_evaluable" if delta is None else None,
                    delta_aicc=delta,
                    delta_category=delta_category(delta, negative="M_shared", positive="M_asym"),
                    selected_model=(
                        None if delta is None or delta == 0.0
                        else "M_shared" if delta < 0.0 else "M_asym"
                    ),
                )
                rows.append(row)
    return _finite_json({
        "schema": IDENTIFIABILITY_SCHEMA, "replicates": replicates,
        "protocol_default_replicates": DEFAULT_REPLICATES,
        "replicates_explicitly_changed": replicates != DEFAULT_REPLICATES,
        "inference_allowed": False, "truths": truths, "local_identifiability": local,
        "replicate_rows": rows, "summary_rows": summarize_replicates(rows),
    })
