"""Closed adapters for CC settings and model fits."""
from __future__ import annotations

from collections.abc import Sequence

from ._cpa_evidence_schema import (
    JsonValue,
    _bool, _closed, _decode_relaxed, _encode_relaxed, _fail, _finite, _int,
    _required_relaxed,
    _sequence, _string,
)
from ._cpa_evidence_values import _decode_array, _encode_array
from .cpa_band import BandModelFit, CPABandSettings
from .types import ModelChoice

def _settings_payload(settings: CPABandSettings) -> dict[str, JsonValue]:
    return {
        "asymmetric_starts": settings.asymmetric_starts,
        "bounds_cm1": list(settings.bounds_cm1),
        "center_drift_limit_cm1": settings.center_drift_limit_cm1,
        "check_sensitivity": settings.check_sensitivity,
        "max_nfev": settings.max_nfev,
        "max_optimization_rounds": settings.max_optimization_rounds,
        "maximum_fwhm_cm1": settings.maximum_fwhm_cm1,
        "random_seed": settings.random_seed,
        "starts": settings.starts,
    }

def _settings_from_payload(value: JsonValue, location: str) -> CPABandSettings:
    names = {
        "asymmetric_starts", "bounds_cm1", "center_drift_limit_cm1",
        "check_sensitivity", "max_nfev", "max_optimization_rounds",
        "maximum_fwhm_cm1", "random_seed", "starts",
    }
    data = _closed(value, location, names)
    bounds = _sequence(data["bounds_cm1"], f"{location}.bounds_cm1")
    if len(bounds) != 2:
        _fail(f"{location}.bounds_cm1", "must contain two values")
    return CPABandSettings(
        bounds_cm1=(_finite(bounds[0], f"{location}.bounds_cm1[0]"),
                    _finite(bounds[1], f"{location}.bounds_cm1[1]")),
        maximum_fwhm_cm1=_finite(data["maximum_fwhm_cm1"], f"{location}.maximum_fwhm_cm1"),
        starts=_int(data["starts"], f"{location}.starts"),
        asymmetric_starts=_int(data["asymmetric_starts"], f"{location}.asymmetric_starts"),
        max_nfev=_int(data["max_nfev"], f"{location}.max_nfev"),
        random_seed=_int(data["random_seed"], f"{location}.random_seed"),
        check_sensitivity=_bool(data["check_sensitivity"], f"{location}.check_sensitivity"),
        center_drift_limit_cm1=_finite(data["center_drift_limit_cm1"], f"{location}.center_drift_limit_cm1"),
        max_optimization_rounds=_int(data["max_optimization_rounds"], f"{location}.max_optimization_rounds"),
    )

def _relaxed_items(values: Sequence[float | None]) -> list[dict[str, JsonValue]]:
    return [_encode_relaxed(value) for value in values]

def _decode_relaxed_items(value: JsonValue, location: str) -> tuple[float | None, ...]:
    return tuple(
        _decode_relaxed(item, f"{location}[{index}]")
        for index, item in enumerate(_sequence(value, location))
    )

def _fit_payload(fit: BandModelFit) -> dict[str, JsonValue]:
    if (
        fit.component_labels
        or fit.component_identity_status != "not_assessed"
        or fit.component_identity_note
        or fit.assignment_rms_cm1 is not None
        or fit.assignment_runner_up_rms_cm1 is not None
    ):
        _fail("CC fit", "must be pre-assignment numerical evidence")
    return {
        "arrays": {
            "baseline": _encode_array(fit.baseline),
            "baseline_coefficients": _encode_array(fit.baseline_coefficients),
            "components": _encode_array(fit.components),
            "fitted_y": _encode_array(fit.fitted_y),
            "parameters": _encode_array(fit.parameters),
            "raw_y": _encode_array(fit.raw_y),
            "x": _encode_array(fit.x),
        },
        "baseline_degree": fit.baseline_degree,
        "bounds_cm1": list(fit.bounds_cm1),
        "choice": {"component_count": fit.choice.component_count, "family": fit.choice.family},
        "diagnostics": {
            "aicc": _encode_relaxed(fit.aicc),
            "bic": _encode_relaxed(fit.bic),
            "jacobian_condition": _encode_relaxed(fit.jacobian_condition),
            "noise_sigma_counts": _encode_relaxed(fit.noise_sigma_counts),
            "residual_lag1": _encode_relaxed(fit.residual_lag1),
            "rmse_counts": _encode_relaxed(fit.rmse_counts),
        },
        "flags": list(fit.flags),
        "n_parameters": fit.n_parameters,
        "n_points": fit.n_points,
        "near_best_starts": fit.near_best_starts,
        "optimization_rounds": fit.optimization_rounds,
        "optimization_termination": fit.optimization_termination,
        "scalars": {
            "assignment_rms_cm1": _encode_relaxed(None),
            "assignment_runner_up_rms_cm1": _encode_relaxed(None),
            "band_area": _encode_relaxed(fit.band_area),
            "band_centroid_cm1": _encode_relaxed(fit.band_centroid_cm1),
            "center_standard_errors_cm1": _relaxed_items(fit.center_standard_errors_cm1),
            "center_start_spans_cm1": _relaxed_items(fit.center_start_spans_cm1),
            "centers_cm1": _relaxed_items(fit.centers_cm1),
            "component_area_standard_errors": _relaxed_items(fit.component_area_standard_errors),
            "component_areas": _relaxed_items(fit.component_areas),
            "fwhm_cm1": _relaxed_items(fit.fwhm_cm1),
            "fwhm_standard_errors_cm1": _relaxed_items(fit.fwhm_standard_errors_cm1),
            "heights_counts": _relaxed_items(fit.heights_counts),
        },
        "success": fit.success,
        "successful_starts": fit.successful_starts,
        "tracking": {
            "component_identity_note": "",
            "component_identity_status": "not_assessed",
            "component_labels": [],
        },
    }

def _fit_from_payload(value: JsonValue, location: str) -> BandModelFit:
    names = {
        "arrays", "baseline_degree", "bounds_cm1", "choice", "diagnostics", "flags",
        "n_parameters", "n_points", "near_best_starts", "optimization_rounds",
        "optimization_termination", "scalars", "success", "successful_starts", "tracking",
    }
    data = _closed(value, location, names)
    choice_data = _closed(data["choice"], f"{location}.choice", {"component_count", "family"})
    family = _string(choice_data["family"], f"{location}.choice.family")
    assert family is not None
    choice = ModelChoice(family, _int(choice_data["component_count"], f"{location}.choice.component_count"))
    bounds = _sequence(data["bounds_cm1"], f"{location}.bounds_cm1")
    if len(bounds) != 2:
        _fail(f"{location}.bounds_cm1", "must contain two values")
    diagnostics = _closed(data["diagnostics"], f"{location}.diagnostics", {
        "aicc", "bic", "jacobian_condition", "noise_sigma_counts", "residual_lag1", "rmse_counts",
    })
    scalar_names = {
        "assignment_rms_cm1", "assignment_runner_up_rms_cm1", "band_area",
        "band_centroid_cm1", "center_standard_errors_cm1", "center_start_spans_cm1",
        "centers_cm1", "component_area_standard_errors", "component_areas", "fwhm_cm1",
        "fwhm_standard_errors_cm1", "heights_counts",
    }
    scalars = _closed(data["scalars"], f"{location}.scalars", scalar_names)
    for name in ("assignment_rms_cm1", "assignment_runner_up_rms_cm1"):
        scalar_location = f"{location}.scalars.{name}"
        if _decode_relaxed(scalars[name], scalar_location) is not None:
            _fail(scalar_location, "must be unavailable in pre-assignment evidence")
    arrays = _closed(data["arrays"], f"{location}.arrays", {
        "baseline", "baseline_coefficients", "components", "fitted_y", "parameters", "raw_y", "x",
    })
    tracking = _closed(data["tracking"], f"{location}.tracking", {
        "component_identity_note", "component_identity_status", "component_labels",
    })
    if tracking != {
        "component_identity_note": "",
        "component_identity_status": "not_assessed",
        "component_labels": [],
    }:
        _fail(f"{location}.tracking", "must contain pre-assignment evidence")
    decoded_arrays = {name: _decode_array(arrays[name], f"{location}.arrays.{name}") for name in arrays}
    count = choice.component_count
    block = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
    n_points = _int(data["n_points"], f"{location}.n_points", minimum=0)
    if decoded_arrays["x"].shape != (n_points,) or any(
        decoded_arrays[name].shape != (n_points,)
        for name in ("raw_y", "baseline", "fitted_y")
    ):
        _fail(f"{location}.arrays", "x/raw_y/baseline/fitted_y shape must match n_points")
    if decoded_arrays["components"].shape != (count, n_points):
        _fail(f"{location}.arrays.components", "shape must match component_count and n_points")
    if decoded_arrays["parameters"].shape != (count, block):
        _fail(f"{location}.arrays.parameters", "shape must match model family and component_count")
    baseline_degree = _int(data["baseline_degree"], f"{location}.baseline_degree", minimum=0)
    if decoded_arrays["baseline_coefficients"].shape != (baseline_degree + 1,):
        _fail(f"{location}.arrays.baseline_coefficients", "shape must match baseline_degree")
    vector_names = (
        "centers_cm1", "fwhm_cm1", "heights_counts", "center_standard_errors_cm1",
        "center_start_spans_cm1", "component_areas",
    )
    decoded_scalars = {
        name: _decode_relaxed_items(scalars[name], f"{location}.scalars.{name}")
        for name in vector_names
    }
    for name in vector_names:
        if len(decoded_scalars[name]) != count:
            _fail(f"{location}.scalars.{name}", "length must match component_count")
    for name in ("fwhm_standard_errors_cm1", "component_area_standard_errors"):
        values = _decode_relaxed_items(scalars[name], f"{location}.scalars.{name}")
        if len(values) not in (0, count):
            _fail(f"{location}.scalars.{name}", "length must be zero or component_count")
        decoded_scalars[name] = values
    flags = tuple(
        _string(item, f"{location}.flags[{index}]") or ""
        for index, item in enumerate(_sequence(data["flags"], f"{location}.flags"))
    )
    return BandModelFit(
        choice=choice,
        bounds_cm1=(_finite(bounds[0], f"{location}.bounds_cm1[0]"),
                    _finite(bounds[1], f"{location}.bounds_cm1[1]")),
        baseline_degree=baseline_degree,
        success=_bool(data["success"], f"{location}.success"),
        flags=flags,
        n_points=n_points,
        n_parameters=_int(data["n_parameters"], f"{location}.n_parameters", minimum=0),
        successful_starts=_int(data["successful_starts"], f"{location}.successful_starts", minimum=0),
        near_best_starts=_int(data["near_best_starts"], f"{location}.near_best_starts", minimum=0),
        rmse_counts=_required_relaxed(diagnostics["rmse_counts"], f"{location}.diagnostics.rmse_counts"),
        aicc=_required_relaxed(diagnostics["aicc"], f"{location}.diagnostics.aicc"),
        bic=_required_relaxed(diagnostics["bic"], f"{location}.diagnostics.bic"),
        residual_lag1=_decode_relaxed(diagnostics["residual_lag1"], f"{location}.diagnostics.residual_lag1"),
        noise_sigma_counts=_required_relaxed(diagnostics["noise_sigma_counts"], f"{location}.diagnostics.noise_sigma_counts"),
        jacobian_condition=_required_relaxed(diagnostics["jacobian_condition"], f"{location}.diagnostics.jacobian_condition"),
        centers_cm1=_required_relaxed_tuple(decoded_scalars["centers_cm1"], f"{location}.scalars.centers_cm1"),
        fwhm_cm1=_required_relaxed_tuple(decoded_scalars["fwhm_cm1"], f"{location}.scalars.fwhm_cm1"),
        heights_counts=_required_relaxed_tuple(decoded_scalars["heights_counts"], f"{location}.scalars.heights_counts"),
        center_standard_errors_cm1=decoded_scalars["center_standard_errors_cm1"],
        center_start_spans_cm1=_required_relaxed_tuple(decoded_scalars["center_start_spans_cm1"], f"{location}.scalars.center_start_spans_cm1"),
        component_areas=_required_relaxed_tuple(decoded_scalars["component_areas"], f"{location}.scalars.component_areas"),
        band_area=_required_relaxed(scalars["band_area"], f"{location}.scalars.band_area"),
        band_centroid_cm1=_decode_relaxed(scalars["band_centroid_cm1"], f"{location}.scalars.band_centroid_cm1"),
        parameters=decoded_arrays["parameters"],
        baseline_coefficients=decoded_arrays["baseline_coefficients"],
        x=decoded_arrays["x"],
        raw_y=decoded_arrays["raw_y"],
        baseline=decoded_arrays["baseline"],
        components=decoded_arrays["components"],
        fitted_y=decoded_arrays["fitted_y"],
        optimization_rounds=_int(data["optimization_rounds"], f"{location}.optimization_rounds", minimum=1),
        optimization_termination=_string(data["optimization_termination"], f"{location}.optimization_termination") or "",
        fwhm_standard_errors_cm1=decoded_scalars["fwhm_standard_errors_cm1"],
        component_area_standard_errors=decoded_scalars["component_area_standard_errors"],
    )

def _required_relaxed_tuple(values: tuple[float | None, ...], location: str) -> tuple[float, ...]:
    if any(value is None for value in values):
        _fail(location, "cannot contain unavailable values")
    return tuple(value for value in values if value is not None)
