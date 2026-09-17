#!/usr/bin/env python3
"""Opt-in deterministic validation runner for the potential-response fitter.

The runner creates a fresh output root, writes immutable per-case receipts, and
never reads an old corpus or a holdout. ``smoke`` is intentionally short and
only checks execution/receipt plumbing; ``pilot`` and ``full`` are explicit
numerical-validation runs whose output remains conditional and unvalidated.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy

from sers_core.models import observed_pseudo_voigt_unit_area
from sers_core.potential_response import fit_group
from sers_core.potential_response_observables import enrich_result
from sers_core.potential_response_types import BandRole, PotentialResponseSettings
import sers_core.potential_response_validation as _validation


def _canonical_score_case(*args: Any, **kwargs: Any) -> Any:
    """Resolve the canonical scorer dynamically for testable delegation."""
    return _validation.score_case(*args, **kwargs)


def _canonical_receipt(*args: Any, **kwargs: Any) -> Any:
    """Resolve the canonical receipt implementation dynamically."""
    return _validation.receipt(*args, **kwargs)


SCENARIO_IDS = (
    "redistribution",
    "shift",
    "both",
    "width",
    "asymmetric_background_misspecification",
    "missing_weak2176",
    "ar_noise",
    "overlap",
)


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _hash(value: Any) -> str:
    return sha256(_canonical(value)).hexdigest()


def _code_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = (
        Path(__file__).resolve(),
        root / "sers_core" / "models.py",
        root / "sers_core" / "spectral_projection.py",
        root / "sers_core" / "potential_response.py",
        root / "sers_core" / "potential_response_types.py",
        root / "sers_core" / "potential_response_inputs.py",
        root / "sers_core" / "potential_response_observables.py",
        root / "sers_core" / "potential_response_uncertainty.py",
        root / "sers_core" / "potential_response_validation.py",
        root / "sers_core" / "types.py",
    )
    return {
        str(path.relative_to(root)) if path.is_relative_to(root) else str(path): sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }


def _safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        if not np.isfinite(item):
            raise ValueError("validation payload cannot contain non-finite numbers")
        return item
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _environment_provenance() -> dict[str, str]:
    return {
        "python": sys.version,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
    }


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive non-boolean integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive non-boolean integer")
    return result


def _resolve_budgets(
    mode: str,
    *,
    max_nfev: int | None = None,
    starts: int | None = None,
    noise_max_iterations: int | None = None,
) -> dict[str, int]:
    defaults = {
        "smoke": {"max_nfev": 35, "starts": 1, "noise_max_iterations": 2},
        "pilot": {"max_nfev": 1200, "starts": 2, "noise_max_iterations": 6},
        "full": {"max_nfev": 2400, "starts": 3, "noise_max_iterations": 8},
    }
    if mode not in defaults:
        raise ValueError("mode must be smoke, pilot, or full")
    values = dict(defaults[mode])
    overrides = {
        "max_nfev": max_nfev,
        "starts": starts,
        "noise_max_iterations": noise_max_iterations,
    }
    for name, value in overrides.items():
        if value is not None:
            values[name] = _positive_int(value, name)
    return values


def _settings(
    *,
    seed: int,
    mode: str = "pilot",
    smoke: bool | None = None,
    model_id: str = "RS",
    max_nfev: int | None = None,
    starts: int | None = None,
    noise_max_iterations: int | None = None,
) -> PotentialResponseSettings:
    if smoke is not None:
        mode = "smoke" if smoke else mode
    budgets = _resolve_budgets(
        mode,
        max_nfev=max_nfev,
        starts=starts,
        noise_max_iterations=noise_max_iterations,
    )
    rationale = (
        "Synthetic-protocol coordinate selected manually; no chemical assignment."
    )
    bands = (
        BandRole(
            "CC_low",
            "synthetic-cc-low",
            (1995.0, 2035.0),
            "synthetic_validation_protocol",
            origin="manual",
            rationale=rationale,
        ),
        BandRole(
            "CC_mid",
            "synthetic-cc-mid",
            (2015.0, 2055.0),
            "synthetic_validation_protocol",
            origin="manual",
            rationale=rationale,
        ),
        BandRole(
            "CC_high",
            "synthetic-cc-high",
            (2040.0, 2080.0),
            "synthetic_validation_protocol",
            origin="manual",
            rationale=rationale,
        ),
        BandRole(
            "CN",
            "synthetic-cn",
            (2210.0, 2260.0),
            "synthetic_validation_protocol",
            origin="manual",
            rationale=rationale,
        ),
        BandRole(
            "band_2176",
            "synthetic-weak-2176",
            (2140.0, 2210.0),
            "synthetic_validation_protocol",
            origin="manual",
            rationale=rationale,
        ),
    )
    return PotentialResponseSettings(
        bands=bands,
        window_cm1=(1700.0, 2400.0),
        cc_window_cm1=(1900.0, 2080.0),
        models=(model_id,),
        background="spline",
        knot_spacing_cm1=150.0,
        baseline_penalty=1.0,
        noise_model="ar1",
        starts=budgets["starts"],
        max_nfev=budgets["max_nfev"],
        seed=int(seed),
        noise_max_iterations=budgets["noise_max_iterations"],
        minimum_points=5,
    )


def _scenario_truth(scenario: str, voltage: float) -> dict[str, Any]:
    if scenario not in SCENARIO_IDS:
        raise ValueError(f"unknown scenario: {scenario}")
    u = float(voltage)
    center_shifts = np.zeros(3, dtype=float)
    width_scale = 1.0
    width_add = 0.0
    q = 0.5
    if scenario in {"shift", "both"}:
        center_shifts = np.asarray((1.2 * u, 1.2 * u, -0.8 * u), dtype=float)
    if scenario == "width":
        width_scale = float(np.exp(0.04 * u))
    if scenario in {"redistribution", "both"}:
        p = 1.0 / (1.0 + np.exp(-(np.log(2.0) + 0.7 * u)))
    else:
        p = 2.0 / 3.0
    fractions = np.asarray((p * (1.0 - q), p * q, 1.0 - p), dtype=float)
    if scenario == "overlap":
        width_add = 2.2
    asymmetry = 0.0
    background_kind = "linear"
    if scenario == "asymmetric_background_misspecification":
        asymmetry = 0.28
        background_kind = "quadratic"
    return {
        "center_shift": float(np.mean(center_shifts)),
        "cc_center_shifts": center_shifts.tolist(),
        "width_scale": width_scale,
        "width_add": width_add,
        "fractions": fractions.tolist(),
        "q": q,
        "p": p,
        "asymmetry": asymmetry,
        "background_kind": background_kind,
        "rationale": {
            "redistribution": "fitter fractions p*(1-q), p*q, 1-p with q=0.5",
            "shift": "CC_low/mid +1.2*U and CC_high -0.8*U",
            "width": "CC widths multiplied by exp(0.04*U); CN and 2176 widths fixed",
            "overlap": "CC widths increased by 2.2 cm^-1 without a center shift",
            "asymmetric_background_misspecification": "intentional asymmetric peak and quadratic background",
            "missing_weak2176": "intentional alternating weak-2176 absence",
            "ar_noise": "intentional stationary AR(1) noise",
            "both": "redistribution and CC center shift; no width perturbation",
        }[scenario],
    }


def _synthetic_case(
    scenario: str,
    *,
    seed: int,
    mode: str = "pilot",
    smoke: bool | None = None,
    max_nfev: int | None = None,
    starts: int | None = None,
    noise_max_iterations: int | None = None,
) -> tuple[dict[str, Any], PotentialResponseSettings, dict[str, Any]]:
    if smoke is not None:
        mode = "smoke" if smoke else mode
    budgets = _resolve_budgets(
        mode,
        max_nfev=max_nfev,
        starts=starts,
        noise_max_iterations=noise_max_iterations,
    )
    model_id = "RS_W" if scenario == "width" else "RS"
    rng = np.random.default_rng(int(seed))
    settings = _settings(
        seed=seed,
        mode=mode,
        model_id=model_id,
        max_nfev=budgets["max_nfev"],
        starts=budgets["starts"],
        noise_max_iterations=budgets["noise_max_iterations"],
    )
    grid_size = 220 if mode == "smoke" else 360
    full_grid = np.linspace(1700.0, 2400.0, grid_size)
    voltages = np.asarray(
        (-0.8, 0.0, 0.8) if mode == "smoke" else (-1.0, -0.5, 0.0, 0.5, 1.0),
        dtype=float,
    )
    records: list[dict[str, Any]] = []
    truths: list[dict[str, Any]] = []
    base_centers = np.asarray((2020.0, 2042.0, 2064.0, 2235.0, 2176.0))
    base_widths = np.asarray((18.0, 18.0, 18.0, 24.0, 28.0))
    base_areas = np.asarray((1.0, 1.0, 1.0, 0.35, 0.12))
    rho = 0.72
    innovation_sigma = 0.002
    gap_count = 1 if mode == "smoke" else 2
    for index, voltage in enumerate(voltages):
        record_id = f"synthetic-{scenario}-{index}"
        truth = _scenario_truth(scenario, float(voltage))
        centers = base_centers.copy()
        centers[:3] += np.asarray(truth["cc_center_shifts"], dtype=float)
        areas = base_areas.copy()
        if scenario == "missing_weak2176" and index % 2:
            areas[4] = 0.0
        areas[:3] *= np.asarray(truth["fractions"], dtype=float)
        widths = base_widths.copy()
        if scenario == "width":
            widths[:3] *= float(truth["width_scale"])
        elif scenario == "overlap":
            widths[:3] += float(truth["width_add"])
        x_full = full_grid.copy()
        if x_full.size > 2:
            x_full[1:-1] += rng.uniform(-0.08, 0.08, size=x_full.size - 2)
        signal = np.zeros_like(x_full)
        for center, width, area in zip(centers, widths, areas):
            signal += area * observed_pseudo_voigt_unit_area(
                x_full, center, width, 0.48, asymmetry=truth["asymmetry"]
            )
        if truth["background_kind"] == "quadratic":
            baseline = (
                0.000003 * (x_full - 2050.0) ** 2 + 0.001 * (x_full - 2050.0) + 0.2
            )
        else:
            baseline = 0.001 * (x_full - 2050.0) + 0.2
        if scenario == "ar_noise":
            innovation = rng.normal(0.0, innovation_sigma, x_full.size)
            noise = np.empty_like(innovation)
            noise[0] = rng.normal(0.0, innovation_sigma / np.sqrt(1.0 - rho * rho))
            for j in range(1, noise.size):
                noise[j] = rho * noise[j - 1] + innovation[j]
        else:
            # Noise is generated on the complete native grid before gaps are
            # removed, preserving the intended native-index provenance.
            noise = rng.normal(0.0, innovation_sigma, x_full.size)
        y_full = signal + baseline + noise
        interior = np.arange(1, x_full.size - 1, dtype=int)
        gaps = np.sort(rng.choice(interior, size=gap_count, replace=False))
        keep = np.ones(x_full.size, dtype=bool)
        keep[gaps] = False
        x = x_full[keep]
        y = y_full[keep]
        native_indices = np.arange(x_full.size, dtype=int)[keep]
        records.append(
            {
                "record_id": record_id,
                "voltage": float(voltage),
                "x": x.tolist(),
                "y": y.tolist(),
                "native_indices": native_indices.tolist(),
                "metadata": {
                    "source_kind": "synthetic",
                    "scenario": scenario,
                    "validation_protocol": "manual_synthetic_no_chemical_assignment",
                    "interior_grid_jitter_cm1": "deterministic_small_jitter",
                    "interior_native_index_gaps": gaps.tolist(),
                },
                "timestamp": None,
            }
        )
        truths.append(
            {
                "record_id": record_id,
                "voltage": float(voltage),
                "centers_cm1": centers.tolist(),
                "fwhm_cm1": widths.tolist(),
                "areas": areas.tolist(),
            }
        )
    group = {
        "group_id": f"validation-{scenario}",
        "identity": {
            "metal": "synthetic",
            "electrode_id": "synthetic",
            "cohort": "validation",
            "source_spot_id": "synthetic-spot-1",
        },
        "records": records,
    }
    truth_payload = {
        "scenario": scenario,
        "source_kind": "synthetic",
        "truth": truths,
        "model_id": model_id,
        "budgets": budgets,
        "data_generation": "deterministic_seeded_synthetic_only",
        "holdout_access": "none",
        "measured_holdout_access": "none",
        "synthetic_disjoint_from_measured_corpus": True,
    }
    return group, settings, truth_payload


def _score_case(
    scenario: str,
    truth: Mapping[str, Any],
    fitted: Mapping[str, Any],
    *,
    model_id: str,
) -> dict[str, Any]:
    """Delegate all matching/scoring to the canonical validation module."""
    truth_records = truth.get("truth", ())
    return _canonical_score_case(
        scenario,
        truth_records,
        fitted,
        model_id=model_id,
    )


def _run_case(
    scenario: str,
    *,
    seed: int,
    mode: str = "pilot",
    smoke: bool | None = None,
    include_sensitivity: bool = False,
    max_nfev: int | None = None,
    starts: int | None = None,
    noise_max_iterations: int | None = None,
) -> dict[str, Any]:
    if smoke is not None:
        mode = "smoke" if smoke else mode
    budgets = _resolve_budgets(
        mode,
        max_nfev=max_nfev,
        starts=starts,
        noise_max_iterations=noise_max_iterations,
    )
    group, settings, truth = _synthetic_case(
        scenario,
        seed=seed,
        mode=mode,
        max_nfev=budgets["max_nfev"],
        starts=budgets["starts"],
        noise_max_iterations=budgets["noise_max_iterations"],
    )
    model_id = settings.models[0]
    try:
        fitted_group = fit_group(group, settings)
    except Exception as exc:
        fitted_group = {
            "group_id": group.get("group_id"),
            "identity": group.get("identity", {}),
            "models": {},
            "status": "failed",
            "failures": [{"error": f"{type(exc).__name__}: {exc}"}],
            "records": group.get("records", []),
        }
    payload = {
        "schema_version": "sers-potential-response-validation/v1",
        "groups": [fitted_group],
        "settings": settings.to_dict(),
        "truth_scope": "synthetic_case_only",
    }
    enriched = enrich_result(payload, settings)
    if include_sensitivity:
        from sers_core.potential_response_uncertainty import sensitivity_helper

        sensitivity = sensitivity_helper(group, settings, model_id=model_id)
    else:
        sensitivity = {
            "status": "not_run",
            "reason": "smoke_or_pilot_does_not_expand_fit_budget",
            "protocol": "available_via_potential_response_uncertainty.sensitivity_helper",
        }
    return {
        "case_id": f"{scenario}-{seed}",
        "scenario": scenario,
        "seed": int(seed),
        "source_kind": "synthetic",
        "model_id": model_id,
        "settings": settings.to_dict(),
        "settings_sha256": _hash(settings.to_dict()),
        "budgets": budgets,
        "truth": truth,
        "fit": fitted_group,
        "diagnostics": enriched.get("diagnostics", {}),
        "score": _score_case(
            scenario,
            truth,
            {"models": fitted_group.get("models", {})},
            model_id=model_id,
        ),
        "sensitivity": sensitivity,
        "scope": {
            "potential_holdout": "not_accessed",
            "measured_holdout_access": "none",
            "synthetic_disjoint_from_measured_corpus": True,
            "potential_holdout_conditional_area_background_refit": "not_run",
            "spectral_block_holdout": "not_accessed",
            "spectral_block_holdout_protocol": "not_run",
            "endpoint_extrapolation": "not_estimated",
            "spot_influence": "single_synthetic_spot",
        },
        "execution_status": "executed",
    }


def _case_status(case: Mapping[str, Any]) -> dict[str, Any]:
    model_id = case.get("model_id")
    fit = case.get("fit", {})
    models = fit.get("models", {}) if isinstance(fit, Mapping) else {}
    model = models.get(model_id) if isinstance(models, Mapping) else None
    optimizer = model.get("optimizer", {}) if isinstance(model, Mapping) else {}
    noise = model.get("noise", {}) if isinstance(model, Mapping) else {}
    optimizer_converged = (
        isinstance(optimizer, Mapping) and optimizer.get("converged") is True
    )
    noise_converged = isinstance(noise, Mapping) and noise.get("converged") is True
    numerically_converged = optimizer_converged and noise_converged
    return {
        "optimizer_converged": optimizer_converged,
        "noise_converged": noise_converged,
        "numerical_status": (
            "optimizer_and_noise_converged"
            if numerically_converged
            else "optimizer_or_noise_not_converged"
        ),
        "qualification_status": "qualified" if numerically_converged else "failed",
    }


def _receipt(
    case: Mapping[str, Any], code_hash: str, settings_hash: str
) -> dict[str, Any]:
    """Use the canonical receipt body/hash implementation."""
    return _canonical_receipt(
        _safe(case),
        code_sha256=code_hash,
        settings_sha256=settings_hash,
    )


def _publish_atomic(destination: Path, payload: bytes) -> None:
    """Publish bytes with exclusive same-directory temp + hard-link commit."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=str(destination.parent)
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_path, destination)
        if os.name != "nt":
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _verify_receipt(
    value: Mapping[str, Any],
    *,
    code_hash: str,
    settings_hash: str,
    case_id: str,
    scenario: str,
    seed: int,
    case_settings_hash: str,
    model_id: str,
) -> None:
    if (
        value.get("code_sha256") != code_hash
        or value.get("settings_sha256") != settings_hash
    ):
        raise ValueError("resume guard failed: receipt code/settings hash differs")
    body = {key: item for key, item in value.items() if key != "receipt_sha256"}
    if value.get("receipt_sha256") != _hash(body):
        raise ValueError("immutable receipt hash mismatch")
    case = value.get("case")
    if not isinstance(case, Mapping):
        raise ValueError("resume guard failed: receipt case is not a mapping")
    expected = {
        "case_id": case_id,
        "scenario": scenario,
        "seed": int(seed),
        "model_id": model_id,
        "settings_sha256": case_settings_hash,
    }
    for key, expected_value in expected.items():
        if case.get(key) != expected_value:
            raise ValueError(f"resume guard failed: receipt case {key} binding differs")


def _purpose(mode: str) -> str:
    return (
        "execution_and_receipt_check_only"
        if mode == "smoke"
        else "conditional_numerical_validation_not_paper_ready"
    )


def _validation_label(mode: str) -> str:
    return (
        "execution/receipt check"
        if mode == "smoke"
        else "conditional numerical validation"
    )


def run_potential_response_validation(
    output_dir: str | Path,
    *,
    mode: str = "smoke",
    seed: int = 20260917,
    resume: bool = False,
    scenarios: Sequence[str] | None = None,
    max_nfev: int | None = None,
    starts: int | None = None,
    noise_max_iterations: int | None = None,
) -> dict[str, Any]:
    """Run a smoke/pilot/full synthetic validation with resumable receipts."""
    if mode not in {"smoke", "pilot", "full"}:
        raise ValueError("mode must be smoke, pilot, or full")
    budgets = _resolve_budgets(
        mode,
        max_nfev=max_nfev,
        starts=starts,
        noise_max_iterations=noise_max_iterations,
    )
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-negative integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    root = Path(output_dir)
    if root.exists() and not resume and any(root.iterdir()):
        raise FileExistsError(
            "validation output must be fresh; pass resume=True for an existing run"
        )
    root.mkdir(parents=True, exist_ok=True)
    receipt_dir = root / "receipts"
    receipt_dir.mkdir(exist_ok=True)
    requested = list(SCENARIO_IDS if scenarios is None else scenarios)
    unknown = sorted(set(requested) - set(SCENARIO_IDS))
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}")
    if mode == "smoke":
        selected = requested[:1]
    elif mode == "pilot":
        selected = requested[:4]
    else:
        selected = requested
    code_hashes = _code_hashes()
    code_hash = _hash(code_hashes)
    environment = _environment_provenance()
    settings_hash = _hash(
        {
            "mode": mode,
            "seed": seed,
            "scenarios": selected,
            "budgets": budgets,
            "environment": environment,
        }
    )
    manifest_path = root / "run-manifest.json"
    manifest = {
        "schema_version": "sers-potential-response-validation-run/v1",
        "mode": mode,
        "validation_purpose": _purpose(mode),
        "validation_label": _validation_label(mode),
        "seed": seed,
        "scenarios": selected,
        "budgets": budgets,
        "code_sha256": code_hash,
        "code_hashes": code_hashes,
        "settings_sha256": settings_hash,
        "environment": environment,
        "fresh_output_only": True,
        "holdout_access": "none",
        "measured_holdout_access": "none",
        "synthetic_disjoint_from_measured_corpus": True,
        "acceptance": (
            "execution_receipt_check_only"
            if mode == "smoke"
            else "descriptive_validation_scope_not_universal_acceptance"
        ),
    }
    if resume:
        if not manifest_path.exists():
            raise FileNotFoundError("resume requested but run-manifest.json is missing")
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("resume guard failed: run manifest is unreadable") from exc
        if previous != manifest:
            raise ValueError("resume guard failed: full manifest differs")
    else:
        _publish_atomic(manifest_path, _canonical(manifest))

    completed: list[dict[str, Any]] = []
    for index, scenario in enumerate(selected):
        case_seed = seed + index
        case_id = f"{scenario}-{case_seed}"
        model_id = "RS_W" if scenario == "width" else "RS"
        expected_settings = _settings(
            seed=case_seed,
            mode=mode,
            model_id=model_id,
            max_nfev=budgets["max_nfev"],
            starts=budgets["starts"],
            noise_max_iterations=budgets["noise_max_iterations"],
        )
        case_settings_hash = _hash(expected_settings.to_dict())
        path = receipt_dir / f"{index:03d}-{scenario}.json"
        resumed_case = False
        if path.exists():
            if not resume:
                raise FileExistsError(f"receipt already exists: {path}")
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"resume guard failed: unreadable receipt {path.name}"
                ) from exc
            if not isinstance(existing, Mapping):
                raise ValueError(
                    f"resume guard failed: receipt {path.name} is not a mapping"
                )
            _verify_receipt(
                existing,
                code_hash=code_hash,
                settings_hash=settings_hash,
                case_id=case_id,
                scenario=scenario,
                seed=case_seed,
                case_settings_hash=case_settings_hash,
                model_id=model_id,
            )
            receipt_value = dict(existing)
            resumed_case = True
        else:
            case = _run_case(
                scenario,
                seed=case_seed,
                mode=mode,
                include_sensitivity=mode == "full",
                max_nfev=budgets["max_nfev"],
                starts=budgets["starts"],
                noise_max_iterations=budgets["noise_max_iterations"],
            )
            case.update(_case_status(case))
            receipt_value = _receipt(case, code_hash, settings_hash)
            _publish_atomic(path, _canonical(receipt_value))
        completed.append(receipt_value)
        case_for_status = receipt_value.get("case", {})
        status = (
            _case_status(case_for_status)
            if isinstance(case_for_status, Mapping)
            else {}
        )
        print(
            f"[potential-validation] {index + 1}/{len(selected)} {scenario}: "
            f"{'resumed' if resumed_case else 'executed'}; "
            f"numerical={status.get('numerical_status', 'unknown')}; "
            f"qualification={status.get('qualification_status', 'failed')}",
            file=sys.stderr,
        )

    case_summaries = []
    for row in completed:
        case = row.get("case", {})
        status = _case_status(case) if isinstance(case, Mapping) else {}
        case_summaries.append(
            {
                "case_id": case.get("case_id"),
                "scenario": case.get("scenario"),
                "seed": case.get("seed"),
                "model_id": case.get("model_id"),
                "execution_status": case.get("execution_status", "executed"),
                **status,
                "receipt_sha256": row.get("receipt_sha256"),
            }
        )
    n_converged = sum(
        item.get("numerical_status") == "optimizer_and_noise_converged"
        for item in case_summaries
    )
    n_qualified = sum(
        item.get("qualification_status") == "qualified" for item in case_summaries
    )
    summary = {
        "schema_version": "sers-potential-response-validation-summary/v1",
        "scientific_status": (
            "execution_receipt_check_not_numerical_validation"
            if mode == "smoke"
            else "conditional_unvalidated_not_paper_ready"
        ),
        "validation_purpose": _purpose(mode),
        "validation_label": _validation_label(mode),
        "manifest": manifest,
        "n_cases": len(completed),
        "n_executed_cases": len(completed),
        "n_numerically_converged_cases": int(n_converged),
        "n_optimizer_and_noise_converged_cases": int(n_converged),
        "n_qualified_cases": int(n_qualified),
        "n_failed_cases": int(len(completed) - n_qualified),
        "interpretation": (
            "Execution and receipt integrity only; convergence is not slope identification, calibration, or mechanism identity."
            if mode == "smoke"
            else "Optimizer and noise convergence is a numerical status only; it is not slope identification, calibration, or mechanism identity."
        ),
        "cases": case_summaries,
        "receipts": [
            {
                "case_id": row["case"].get("case_id"),
                "receipt_sha256": row["receipt_sha256"],
            }
            for row in completed
        ],
    }
    summary["summary_sha256"] = _hash(summary)
    summary_path = root / "summary.json"
    summary_bytes = _canonical(summary)
    if resume and summary_path.exists():
        try:
            existing_summary_bytes = summary_path.read_bytes()
            existing_summary = json.loads(existing_summary_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("resume guard failed: summary is unreadable") from exc
        if not isinstance(existing_summary, Mapping):
            raise ValueError("resume guard failed: summary is not a mapping")
        summary_body = {
            key: item
            for key, item in existing_summary.items()
            if key != "summary_sha256"
        }
        if existing_summary.get("summary_sha256") != _hash(summary_body):
            raise ValueError("resume guard failed: summary hash mismatch")
        if existing_summary_bytes != summary_bytes:
            raise ValueError("resume guard failed: final summary differs")
    else:
        _publish_atomic(summary_path, summary_bytes)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scenario", action="append", dest="scenarios")
    parser.add_argument("--max-nfev", type=int)
    parser.add_argument("--starts", type=int)
    parser.add_argument("--noise-max-iterations", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_potential_response_validation(
        args.output_dir,
        mode=args.mode,
        seed=args.seed,
        resume=args.resume,
        scenarios=args.scenarios,
        max_nfev=args.max_nfev,
        starts=args.starts,
        noise_max_iterations=args.noise_max_iterations,
    )
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
