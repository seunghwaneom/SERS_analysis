"""Closed adapters for CN records, components, and fits."""
from __future__ import annotations

from datetime import datetime

from ._cpa_evidence_schema import (
    JsonValue,
    _bool, _closed, _decode_relaxed, _encode_relaxed, _fail, _finite, _frozen_map,
    _int, _plain_frozen, _required_relaxed, _sequence, _sha, _string,
)
from ._cpa_evidence_values import (
    _decode_array, _decode_optional_array, _decode_value, _encode_array,
    _encode_optional_array, _encode_value,
)
from .types import FitResult, ModelFamily, ParameterUncertainty, PeakComponentFit, SpectralRecord
from .models import FWHM_MODEL_FAMILIES, MODEL_FAMILIES

def _record_payload(record: SpectralRecord) -> dict[str, JsonValue]:
    if not isinstance(record, SpectralRecord):
        _fail("CN record", "must be a SpectralRecord")
    return {
        "datetime": None if record.datetime is None else record.datetime.isoformat(),
        "filepath": record.filepath,
        "intensities": _encode_array(record.intensities),
        "metadata": _encode_value(record.metadata),
        "spot_folder": record.spot_folder,
        "spot_letter": record.spot_letter,
        "suffix": record.suffix,
        "voltage": _encode_relaxed(record.voltage),
        "wavenumbers": _encode_array(record.wavenumbers),
    }

def _record_from_payload(value: JsonValue, location: str) -> SpectralRecord:
    names = {
        "datetime", "filepath", "intensities", "metadata", "spot_folder", "spot_letter",
        "suffix", "voltage", "wavenumbers",
    }
    data = _closed(value, location, names)
    timestamp_raw = data["datetime"]
    if timestamp_raw is None:
        timestamp = None
    else:
        timestamp_text = _string(timestamp_raw, f"{location}.datetime")
        assert timestamp_text is not None
        try:
            timestamp = datetime.fromisoformat(timestamp_text)
        except ValueError as exc:
            _fail(f"{location}.datetime", f"is not ISO-8601: {exc}")
    x = _decode_array(data["wavenumbers"], f"{location}.wavenumbers")
    y = _decode_array(data["intensities"], f"{location}.intensities")
    if x.ndim != 1 or y.shape != x.shape:
        _fail(location, "wavenumbers and intensities must share one-dimensional shape")
    metadata = _decode_value(data["metadata"], f"{location}.metadata")
    if not isinstance(metadata, dict):
        _fail(f"{location}.metadata", "must decode to a mapping")
    return SpectralRecord(
        filepath=_string(data["filepath"], f"{location}.filepath") or "",
        datetime=timestamp,
        voltage=_required_relaxed(data["voltage"], f"{location}.voltage"),
        suffix=_int(data["suffix"], f"{location}.suffix", minimum=0),
        spot_folder=_string(data["spot_folder"], f"{location}.spot_folder") or "",
        spot_letter=_string(data["spot_letter"], f"{location}.spot_letter", optional=True),
        wavenumbers=x,
        intensities=y,
        metadata=metadata,
    )

def _component_payload(component: PeakComponentFit) -> dict[str, JsonValue]:
    return {
        "asymmetry": _encode_relaxed(component.asymmetry),
        "candidate_id": component.candidate_id,
        "center_cm1": _encode_relaxed(component.center_cm1),
        "component_id": component.component_id,
        "eta": _encode_relaxed(component.eta),
        "fwhm_cm1": _encode_relaxed(component.fwhm_cm1),
        "height": _encode_relaxed(component.height),
        "sigma_cm1": _encode_relaxed(component.sigma_cm1),
        **({"power": _encode_relaxed(component.power)} if component.power is not None else {}),
        **({"ratio": _encode_relaxed(component.ratio)} if component.ratio is not None else {}),
        "standard_errors": [
            {"name": item.name, "standard_error": _encode_relaxed(item.standard_error)}
            for item in component.standard_errors
        ],
    }

def _component_from_payload(
    value: JsonValue, location: str, family: ModelFamily = "pseudo_voigt",
) -> PeakComponentFit:
    shape_key = {"generalized_gaussian": "power", "uniform_lorentzian": "ratio"}.get(family)
    data = _closed(value, location, {
        "asymmetry", "candidate_id", "center_cm1", "component_id", "eta", "fwhm_cm1",
        "height", "sigma_cm1", "standard_errors",
    } | ({shape_key} if shape_key else set()))
    if family in FWHM_MODEL_FAMILIES and any(
        _decode_relaxed(data[name], f"{location}.{name}") is not None
        for name in ("sigma_cm1", "eta", "asymmetry")
    ):
        _fail(location, "FWHM families cannot carry pseudo-Voigt sigma, eta or asymmetry")
    errors: list[ParameterUncertainty] = []
    for index, item in enumerate(_sequence(data["standard_errors"], f"{location}.standard_errors")):
        error = _closed(item, f"{location}.standard_errors[{index}]", {"name", "standard_error"})
        errors.append(ParameterUncertainty(
            _string(error["name"], f"{location}.standard_errors[{index}].name") or "",
            _required_relaxed(error["standard_error"], f"{location}.standard_errors[{index}].standard_error"),
        ))
    return PeakComponentFit(
        component_id=_string(data["component_id"], f"{location}.component_id") or "",
        candidate_id=_string(data["candidate_id"], f"{location}.candidate_id", optional=True),
        height=_required_relaxed(data["height"], f"{location}.height"),
        center_cm1=_required_relaxed(data["center_cm1"], f"{location}.center_cm1"),
        sigma_cm1=(_decode_relaxed if shape_key else _required_relaxed)(data["sigma_cm1"], f"{location}.sigma_cm1"),
        eta=(_decode_relaxed if shape_key else _required_relaxed)(data["eta"], f"{location}.eta"),
        asymmetry=_decode_relaxed(data["asymmetry"], f"{location}.asymmetry"),
        fwhm_cm1=_required_relaxed(data["fwhm_cm1"], f"{location}.fwhm_cm1"),
        standard_errors=tuple(errors),
        power=_required_relaxed(data["power"], f"{location}.power") if shape_key == "power" else None,
        ratio=_required_relaxed(data["ratio"], f"{location}.ratio") if shape_key == "ratio" else None,
    )

def _fit_result_payload(fit: FitResult) -> dict[str, JsonValue]:
    metrics = {
        name: _encode_relaxed(getattr(fit, name))
        for name in (
            "aic", "aicc", "background_score", "bic", "neg2_log_likelihood", "r2_like",
            "reduced_chi2", "rmse",
        )
    }
    return {
        "arrays": {
            "baseline": _encode_optional_array(fit.baseline),
            "covariance": _encode_optional_array(fit.covariance),
            "fit_mask": _encode_optional_array(fit.fit_mask, "bool"),
            "fitted_y": _encode_optional_array(fit.fitted_y),
            "sigma": _encode_optional_array(fit.sigma),
            "x_corrected": _encode_optional_array(fit.x_corrected),
            "x_roi": _encode_optional_array(fit.x_roi),
            "y_corrected": _encode_optional_array(fit.y_corrected),
            "y_roi": _encode_optional_array(fit.y_roi),
        },
        "background_method": fit.background_method,
        "baseline_provenance": _encode_value(_plain_frozen(fit.baseline_provenance)),
        "components": [_component_payload(item) for item in fit.components],
        "compound": fit.compound,
        "error": fit.error,
        "filepath": fit.filepath,
        "fit_strategy": fit.fit_strategy,
        "global_fit_id": fit.global_fit_id,
        "global_shared_parameters": _encode_value(_plain_frozen(fit.global_shared_parameters)),
        "is_voltage_applied": fit.is_voltage_applied,
        "likelihood": fit.likelihood,
        "metal_group": fit.metal_group,
        "metrics": metrics,
        "model_family": fit.model_family,
        "parameter_order": list(fit.parameter_order),
        "region_bounds_cm1": list(fit.region_bounds_cm1),
        "region_id": fit.region_id,
        "spot_folder": fit.spot_folder,
        "spot_letter": fit.spot_letter,
        "success": fit.success,
        "voltage": _encode_relaxed(fit.voltage),
        "voltage_label": fit.voltage_label,
    }

def _fit_result_from_payload(value: JsonValue, location: str) -> FitResult:
    names = {
        "arrays", "background_method", "baseline_provenance", "components", "compound",
        "error", "filepath", "fit_strategy", "global_fit_id", "global_shared_parameters",
        "is_voltage_applied", "likelihood", "metal_group", "metrics", "model_family",
        "parameter_order", "region_bounds_cm1", "region_id", "spot_folder", "spot_letter",
        "success", "voltage", "voltage_label",
    }
    data = _closed(value, location, names)
    array_names = {
        "baseline", "covariance", "fit_mask", "fitted_y", "sigma", "x_corrected",
        "x_roi", "y_corrected", "y_roi",
    }
    arrays_data = _closed(data["arrays"], f"{location}.arrays", array_names)
    arrays = {
        name: _decode_optional_array(
            arrays_data[name], f"{location}.arrays.{name}", "bool" if name == "fit_mask" else "float64",
        )
        for name in array_names
    }
    covariance = arrays["covariance"]
    if covariance is not None and (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]):
        _fail(f"{location}.arrays.covariance", "must be a square matrix")
    for name in array_names - {"covariance"}:
        if arrays[name] is not None and arrays[name].ndim != 1:
            _fail(f"{location}.arrays.{name}", "must be one-dimensional")
    if arrays["x_corrected"] is not None and arrays["y_corrected"] is not None and arrays["x_corrected"].shape != arrays["y_corrected"].shape:
        _fail(f"{location}.arrays", "x_corrected/y_corrected shape mismatch")
    metrics_data = _closed(data["metrics"], f"{location}.metrics", {
        "aic", "aicc", "background_score", "bic", "neg2_log_likelihood", "r2_like",
        "reduced_chi2", "rmse",
    })
    metrics = {
        name: _decode_relaxed(metrics_data[name], f"{location}.metrics.{name}")
        for name in metrics_data
    }
    bounds = _sequence(data["region_bounds_cm1"], f"{location}.region_bounds_cm1")
    if len(bounds) != 2:
        _fail(f"{location}.region_bounds_cm1", "must contain two values")
    baseline = _decode_value(data["baseline_provenance"], f"{location}.baseline_provenance")
    shared = _decode_value(data["global_shared_parameters"], f"{location}.global_shared_parameters")
    if not isinstance(baseline, dict) or not isinstance(shared, dict):
        _fail(location, "baseline/global parameter provenance must be mappings")
    family = _string(data["model_family"], f"{location}.model_family")
    if family not in MODEL_FAMILIES:
        _fail(f"{location}.model_family", "is outside the closed model domain")
    strategy = _string(data["fit_strategy"], f"{location}.fit_strategy")
    if strategy not in ("individual", "global_voltage_set"):
        _fail(f"{location}.fit_strategy", "is outside the closed strategy domain")
    global_fit_id = _string(data["global_fit_id"], f"{location}.global_fit_id", optional=True)
    if global_fit_id is not None:
        _sha(global_fit_id, f"{location}.global_fit_id")
    return FitResult(
        filepath=_string(data["filepath"], f"{location}.filepath") or "",
        region_id=_string(data["region_id"], f"{location}.region_id") or "",
        region_bounds_cm1=(_finite(bounds[0], f"{location}.region_bounds_cm1[0]"),
                           _finite(bounds[1], f"{location}.region_bounds_cm1[1]")),
        model_family=family,
        components=tuple(
            _component_from_payload(item, f"{location}.components[{index}]", family)
            for index, item in enumerate(_sequence(data["components"], f"{location}.components"))
        ),
        parameter_order=tuple(
            _string(item, f"{location}.parameter_order[{index}]") or ""
            for index, item in enumerate(_sequence(data["parameter_order"], f"{location}.parameter_order"))
        ),
        covariance=covariance,
        success=_bool(data["success"], f"{location}.success"),
        error=_string(data["error"], f"{location}.error", optional=True),
        voltage=_required_relaxed(data["voltage"], f"{location}.voltage"),
        voltage_label=_string(data["voltage_label"], f"{location}.voltage_label") or "",
        is_voltage_applied=_bool(data["is_voltage_applied"], f"{location}.is_voltage_applied"),
        spot_folder=_string(data["spot_folder"], f"{location}.spot_folder") or "",
        spot_letter=_string(data["spot_letter"], f"{location}.spot_letter", optional=True),
        metal_group=_string(data["metal_group"], f"{location}.metal_group", optional=True),
        compound=_string(data["compound"], f"{location}.compound", optional=True),
        rmse=metrics["rmse"],
        r2_like=metrics["r2_like"],
        reduced_chi2=metrics["reduced_chi2"],
        neg2_log_likelihood=metrics["neg2_log_likelihood"],
        aic=metrics["aic"],
        aicc=metrics["aicc"],
        bic=metrics["bic"],
        background_method=_string(data["background_method"], f"{location}.background_method", optional=True),
        background_score=metrics["background_score"],
        baseline_provenance=_frozen_map(baseline, f"{location}.baseline_provenance"),
        likelihood=_string(data["likelihood"], f"{location}.likelihood") or "",
        x_roi=arrays["x_roi"],
        y_roi=arrays["y_roi"],
        fitted_y=arrays["fitted_y"],
        x_corrected=arrays["x_corrected"],
        y_corrected=arrays["y_corrected"],
        sigma=arrays["sigma"],
        fit_mask=arrays["fit_mask"],
        baseline=arrays["baseline"],
        fit_strategy=strategy,
        global_fit_id=global_fit_id,
        global_shared_parameters=_frozen_map(shared, f"{location}.global_shared_parameters"),
    )
