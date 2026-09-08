"""Independent deterministic general Raman SERS validation corpus."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import wofz

from .general_sers_corpus_types import GeneralSersCase, GeneralSersCorpusManifest
from .nir_publication_types import JsonObject


_DEVELOPMENT = (
    ("centered-strong", (("position", "centered"), ("shape", "estimator_control_pseudo_voigt"))),
    ("mid-domain", (("position", "mid_domain"), ("baseline", "linear"))),
    ("flat", (("signal", "flat"), ("components", "zero"))),
    ("doublet", (("components", "two"), ("overlap", "resolved"))),
    ("triplet", (("components", "three"), ("overlap", "resolved"))),
    ("left-boundary", (("position", "left_boundary"), ("edge", "left"))),
    ("right-boundary", (("position", "right_boundary"), ("edge", "right"))),
    ("quadratic", (("baseline", "quadratic"), ("sampling", "uniform"))),
    ("exponential", (("baseline", "exponential"), ("sampling", "uniform"))),
    ("fluorescence", (("baseline", "broad_fluorescence"), ("sampling", "mildly_nonuniform"))),
    ("shot", (("noise", "poisson_shot"), ("snr", "strong"))),
    ("correlated", (("noise", "ar1_correlated"), ("snr", "strong"))),
    ("mild-nonuniform", (("sampling", "mildly_nonuniform"), ("baseline", "linear"))),
    ("severe-nonuniform", (("sampling", "severely_nonuniform"), ("baseline", "quadratic"))),
    ("shifted-domain", (("domain", "shifted_equal_span"), ("sampling", "uniform"))),
    ("left-truncated", (("position", "left_boundary"), ("truncation", "left_truncation"))),
    ("right-truncated", (("position", "right_boundary"), ("truncation", "right_truncation"))),
    ("sub-resolution", (("components", "two"), ("unsupported", "sub_resolution"))),
    ("clipping", (("unsupported", "clipping"), ("snr", "strong"))),
    ("duplicate-x", (("unsupported", "duplicate_x"), ("sampling", "uniform"))),
    ("nonfinite", (("unsupported", "nonfinite_xy"), ("noise", "iid_gaussian"))),
    ("no-common-domain", (("unsupported", "no_common_domain"), ("domain", "disjoint"))),
    ("negative-band", (("unsupported", "negative_going"), ("components", "one"))),
    ("step-baseline", (("unsupported", "step_baseline"), ("baseline", "discontinuous"))),
    ("positive-spike", (("spikes", "positive"), ("peak_proximity", "near"))),
    ("negative-spike", (("spikes", "negative"), ("peak_proximity", "near"))),
    ("overlap-weak", (("components", "two"), ("overlap", "severe"), ("snr", "weak"))),
    ("overlap-strong", (("components", "two"), ("overlap", "severe"), ("snr", "strong"))),
    ("count-overlap", (("components", "three"), ("overlap", "severe"), ("snr", "strong"))),
)

_CONFIRMATORY = {
    "calibration": (
        ("estimator-control", (("shape", "estimator_control_pseudo_voigt"), ("noise", "iid_gaussian"))),
        ("realistic-core", (("shape", "realistic_exact_voigt"), ("noise", "iid_gaussian"))),
        ("flat-null", (("shape", "realistic_exact_voigt"), ("signal", "flat"))),
        ("shot-point-stress", (("shape", "realistic_exact_voigt"), ("noise", "poisson_shot"))),
        ("ar1-point-stress", (("shape", "realistic_exact_voigt"), ("noise", "ar1_correlated"))),
        ("width-drift-stress", (("shape", "realistic_exact_voigt"), ("width", "within_cohort_drift"))),
    ),
    "candidate": (
        ("realistic-core", (("shape", "realistic_exact_voigt"), ("noise", "iid_gaussian"))),
        ("flat-null", (("shape", "realistic_exact_voigt"), ("signal", "flat"))),
    ),
    "holdout": (
        ("estimator-control", (("shape", "estimator_control_pseudo_voigt"), ("noise", "iid_gaussian"))),
        ("realistic-core", (("shape", "realistic_exact_voigt"), ("noise", "iid_gaussian"))),
        ("flat-null", (("shape", "realistic_exact_voigt"), ("signal", "flat"))),
    ),
}

_SEED_BASE = {
    "development": 100_000,
    "calibration": 200_000,
    "candidate": 300_000,
    "holdout": 400_000,
}


def _canonical_bytes(value: JsonObject) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _case_designs() -> tuple[tuple[str, str, tuple[tuple[str, str], ...], int], ...]:
    rows = [("development", name, factors, 3) for name, factors in _DEVELOPMENT]
    rows.extend(
        (stratum, name, factors, 180)
        for stratum, designs in _CONFIRMATORY.items()
        for name, factors in designs
    )
    return tuple(rows)


def _cases() -> tuple[GeneralSersCase, ...]:
    counters = {stratum: 0 for stratum in _SEED_BASE}
    cases: list[GeneralSersCase] = []
    for stratum, name, factors, record_count in _case_designs():
        case_index = counters[stratum]
        counters[stratum] += 1
        case_id = f"{stratum}-{name}"
        first_seed = _SEED_BASE[stratum] + case_index * 1_000
        confirmatory = stratum != "development"
        cohort_ids = tuple(f"C{index:02d}" for index in range(60)) if confirmatory else ()
        if confirmatory:
            record_ids = tuple(
                f"cases/{stratum}/{case_id}/{cohort_id}/SPOTA1/"
                f"{case_id}_c{cohort_index:02d}_{potential:+.2f}V.asc"
                for cohort_index, cohort_id in enumerate(cohort_ids)
                for potential in (-0.10, 0.00, 0.10)
            )
            designated_record_ids = tuple(
                record_ids[3 * cohort_index + cohort_index % 3]
                for cohort_index in range(60)
            )
        else:
            record_ids = tuple(
                f"cases/{stratum}/{case_id}/SPOTA1/{case_id}_{replicate:02d}_"
                f"{(-0.1, 0.0, 0.1)[replicate % 3]:+.2f}V{replicate}.asc"
                for replicate in range(record_count)
            )
            designated_record_ids = ()
        cases.append(
            GeneralSersCase(
                case_id=case_id,
                stratum=stratum,
                seed=first_seed,
                factors=factors,
                record_ids=record_ids,
                cohort_ids=cohort_ids,
                designated_record_ids=designated_record_ids,
            )
        )
    return tuple(cases)


def _pseudo_voigt(
    x: np.ndarray, height: float, center: float, sigma: float, eta: float
) -> np.ndarray:
    distance = (x - center) / sigma
    return height * (
        eta / (1.0 + distance**2)
        + (1.0 - eta) * np.exp(-0.5 * distance**2)
    )


def _exact_voigt(
    x: np.ndarray,
    height: float,
    center: float,
    gaussian_sigma: float,
    lorentz_gamma: float,
) -> np.ndarray:
    z = ((x - center) + 1j * lorentz_gamma) / (gaussian_sigma * np.sqrt(2.0))
    profile = np.real(wofz(z)) / (gaussian_sigma * np.sqrt(2.0 * np.pi))
    center_z = 1j * lorentz_gamma / (gaussian_sigma * np.sqrt(2.0))
    center_value = float(np.real(wofz(center_z)) / (gaussian_sigma * np.sqrt(2.0 * np.pi)))
    return height * profile / center_value


def _shape_values(x: np.ndarray, parameters: JsonObject) -> np.ndarray:
    shape = parameters["shape"]
    if shape == "realistic_exact_voigt":
        return _exact_voigt(
            x,
            float(parameters["height"]),
            float(parameters["center_cm1"]),
            float(parameters["gaussian_sigma_cm1"]),
            float(parameters["lorentz_gamma_cm1"]),
        )
    return _pseudo_voigt(
        x,
        float(parameters["height"]),
        float(parameters["center_cm1"]),
        float(parameters["width_parameter_cm1"]),
        float(parameters["eta"]),
    )


def _grid(
    factors: dict[str, str], replicate: int, *, confirmatory: bool
) -> tuple[np.ndarray, tuple[float, float]]:
    latent_lower, latent_upper = 2180.0, 2280.0
    if factors.get("domain") == "shifted_equal_span":
        latent_lower, latent_upper = 2260.0, 2360.0
    if factors.get("domain") == "disjoint":
        latent_lower = 2060.0 + 120.0 * replicate
        latent_upper = latent_lower + 70.0
    count = 301
    if confirmatory and factors.get("domain") != "disjoint":
        latent_lower, latent_upper = 2190.0, 2270.0
        count = 181
    sampling = factors.get("sampling", "uniform")
    if (
        confirmatory
        and factors.get("shape") == "realistic_exact_voigt"
        and factors.get("noise", "iid_gaussian") == "iid_gaussian"
        and replicate % 2 == 1
    ):
        sampling = "mildly_nonuniform"
    if sampling == "uniform":
        x = np.linspace(latent_lower, latent_upper, count)
    else:
        amplitude = 0.015 if sampling == "mildly_nonuniform" else 0.30
        phases = np.linspace(0.0, 2.0 * np.pi, count - 1, endpoint=False)
        steps = 1.0 + amplitude * np.sin(phases + 0.37 * replicate)
        x = latent_lower + np.concatenate(([0.0], np.cumsum(steps)))
        x = latent_lower + (x - x[0]) * (latent_upper - latent_lower) / (x[-1] - x[0])
    if factors.get("truncation") == "left_truncation":
        x = x[x >= latent_lower + 12.0]
    elif factors.get("truncation") == "right_truncation":
        x = x[x <= latent_upper - 12.0]
    return x, (latent_lower, latent_upper)


def _baseline(x: np.ndarray, kind: str) -> np.ndarray:
    centered = x - float(np.mean(x))
    if kind == "quadratic":
        return 40.0 + 0.003 * centered**2
    if kind == "exponential":
        return 30.0 + 18.0 * np.exp((x - x[0]) / max(float(np.ptp(x)), 1.0))
    if kind == "broad_fluorescence":
        return 35.0 + 70.0 * np.exp(-0.5 * (centered / 32.0) ** 2)
    if kind == "discontinuous":
        return 35.0 + np.where(x < float(np.mean(x)), 0.0, 75.0)
    return 35.0 + 0.04 * (x - x[0])


def _component_truth(
    parameters: JsonObject,
    latent_domain: tuple[float, float],
    support_bounds: tuple[float, float],
) -> JsonObject:
    center = float(parameters["center_cm1"])
    height = float(parameters["height"])

    def half_height(distance: float) -> float:
        values = _shape_values(np.asarray([center + distance]), parameters)
        return float(values[0] - height / 2.0)

    left = brentq(half_height, -80.0, -np.finfo(float).eps, xtol=1e-12)
    right = brentq(half_height, np.finfo(float).eps, 80.0, xtol=1e-12)
    def profile(location: float) -> float:
        return float(_shape_values(np.asarray([location]), parameters)[0])

    fixed_area, fixed_error = quad(
        profile, support_bounds[0], support_bounds[1], epsabs=1e-10, epsrel=1e-10
    )
    full_area, full_error = quad(
        profile, latent_domain[0], latent_domain[1], epsabs=1e-10, epsrel=1e-10
    )
    if (
        fixed_error > max(1e-10, abs(fixed_area) * 1e-8)
        or full_error > max(1e-10, abs(full_area) * 1e-8)
    ):
        raise RuntimeError("Generating-function quadrature self-check failed.")
    result: JsonObject = {
        **parameters,
        "fwhm_cm1": right - left,
        "actual_profile_height": profile(center),
        "fixed_support_area": fixed_area,
        "full_domain_area": full_area,
    }
    check_height = profile(center)
    if abs(check_height - height) > max(1e-10, abs(height) * 1e-8):
        raise RuntimeError("Generating-function height self-check failed.")
    return result



def _record_parameters(
    case: GeneralSersCase,
    factors: dict[str, str],
    replicate: int,
    latent_domain: tuple[float, float],
    minimum_step: float,
) -> tuple[list[JsonObject], tuple[float, float]]:
    shape = factors.get("shape", "estimator_control_pseudo_voigt")
    cohort_index = replicate // 3 if case.cohort_ids else replicate
    slot = replicate % 3
    schedule = cohort_index / 59.0 if case.cohort_ids else replicate / 2.0
    stratum_phase = {
        "development": 0.0,
        "calibration": 0.0,
        "candidate": 0.1,
        "holdout": 0.2,
    }[case.stratum]
    width = 2.0 + 1.2 * schedule + 0.08 * (case.seed % 5)
    eta = 0.20 + 0.55 * schedule
    if shape == "realistic_exact_voigt":
        gaussian_fraction = 0.15 + 0.70 * schedule
        lorentz_fraction = 1.0 - gaussian_fraction
    else:
        gaussian_fraction = 0.5
        lorentz_fraction = 0.5
    provisional: JsonObject = {
        "shape": shape,
        "height": 190.0 + 35.0 * schedule + stratum_phase,
        "center_cm1": sum(latent_domain) / 2.0 + stratum_phase,
        "width_parameter_cm1": width,
        "eta": eta,
        "gaussian_sigma_cm1": max(0.15, width * gaussian_fraction),
        "lorentz_gamma_cm1": max(0.15, width * lorentz_fraction),
    }
    provisional_truth = _component_truth(provisional, latent_domain, latent_domain)
    fwhm = float(provisional_truth["fwhm_cm1"])
    if case.cohort_ids:
        target_fwhm = 5.0 + 2.9 * schedule + 0.05 * stratum_phase
        if factors.get("width") == "within_cohort_drift":
            target_fwhm *= (0.90, 1.00, 1.10)[slot]
        width_scale = target_fwhm / fwhm
        provisional["width_parameter_cm1"] = (
            float(provisional["width_parameter_cm1"]) * width_scale
        )
        provisional["gaussian_sigma_cm1"] = (
            float(provisional["gaussian_sigma_cm1"]) * width_scale
        )
        provisional["lorentz_gamma_cm1"] = (
            float(provisional["lorentz_gamma_cm1"]) * width_scale
        )
        fwhm = float(
            _component_truth(provisional, latent_domain, latent_domain)["fwhm_cm1"]
        )
    position = factors.get("position", "centered")
    if position == "left_boundary":
        center = latent_domain[0] + 0.65 * fwhm
    elif position == "right_boundary":
        center = latent_domain[1] - 0.65 * fwhm
    elif position == "mid_domain":
        center = latent_domain[0] + 0.62 * (latent_domain[1] - latent_domain[0])
    elif factors.get("truncation") == "left_truncation":
        center = latent_domain[0] + 12.0 + 0.65 * fwhm
    elif factors.get("truncation") == "right_truncation":
        center = latent_domain[1] - 12.0 - 0.65 * fwhm
    elif case.cohort_ids:
        center = sum(latent_domain) / 2.0 + stratum_phase + (-0.5, 0.0, 0.5)[slot]
    else:
        center = sum(latent_domain) / 2.0 + 0.3 * replicate
    component_count = {"zero": 0, "two": 2, "three": 3}.get(
        factors.get("components", "one"), 1
    )
    if factors.get("signal") == "flat":
        component_count = 0
    if factors.get("unsupported") == "sub_resolution":
        separation = 0.45 * minimum_step
    elif factors.get("overlap") == "severe":
        separation = 0.70 * fwhm
    else:
        separation = 2.2 * fwhm
    support_half_width = 30.0 if case.cohort_ids else 20.0
    support_bounds = (
        max(latent_domain[0], center - support_half_width),
        min(latent_domain[1], center + support_half_width),
    )
    parameters: list[JsonObject] = []
    for index in range(component_count):
        parameters.append(
            {
                **provisional,
                "component_id": f"component-{index + 1}",
                "center_cm1": center + (index - (component_count - 1) / 2.0) * separation,
                "height": float(provisional["height"])
                * ((1.00, 0.95, 1.05)[slot] if case.cohort_ids else 1.0)
                * (1.0 - 0.12 * index),
            }
        )
    return parameters, support_bounds


def _truth_area_on_support(
    component: JsonObject,
    support_bounds: tuple[float, float],
) -> float:
    """Integrate an independent generating curve on an actual scored support."""
    def profile(location: float) -> float:
        latent = component.get("latent_components")
        if isinstance(latent, list):
            return sum(
                float(_shape_values(np.asarray([location]), item)[0])
                for item in latent
            )
        return float(_shape_values(np.asarray([location]), component)[0])

    area, error = quad(
        profile, support_bounds[0], support_bounds[1], epsabs=1e-10, epsrel=1e-10
    )
    if error > max(1e-10, abs(area) * 1e-8):
        raise RuntimeError("Scored-support truth quadrature self-check failed.")
    return area


def _truth_envelope_area_on_support(
    components: list[JsonObject], support_bounds: tuple[float, float]
) -> float:
    def profile(location: float) -> float:
        return sum(
            float(_shape_values(np.asarray([location]), component)[0])
            for component in components
        )

    area, error = quad(
        profile, support_bounds[0], support_bounds[1], epsabs=1e-10, epsrel=1e-10
    )
    if error > max(1e-10, abs(area) * 1e-8):
        raise RuntimeError("Observable-envelope support quadrature self-check failed.")
    return area


def _observable_envelope_truth(
    components: list[JsonObject],
    latent_domain: tuple[float, float],
    support_bounds: tuple[float, float],
) -> JsonObject:
    """Calculate whole-band descriptors independently from latent terms."""
    def profile(location: float) -> float:
        return sum(
            float(_shape_values(np.asarray([location]), component)[0])
            for component in components
        )

    maximum = minimize_scalar(
        lambda location: -profile(float(location)),
        bounds=latent_domain,
        method="bounded",
        options={"xatol": 1e-12},
    )
    if not maximum.success:
        raise RuntimeError("Observable-envelope maximum calculation failed.")
    center = float(maximum.x)
    height = profile(center)
    half = height / 2.0
    left = brentq(lambda value: profile(value) - half, latent_domain[0], center)
    right = brentq(lambda value: profile(value) - half, center, latent_domain[1])
    area, error = quad(profile, support_bounds[0], support_bounds[1], epsabs=1e-10, epsrel=1e-10)
    if error > max(1e-10, abs(area) * 1e-8):
        raise RuntimeError("Observable-envelope quadrature self-check failed.")
    return {
        "component_id": "observable-envelope-1",
        "center_cm1": center,
        "fwhm_cm1": right - left,
        "actual_profile_height": height,
        "fixed_support_area": area,
        "estimand_kind": "observable_band_envelope",
    }


def _observation(
    rng: np.random.Generator,
    clean: np.ndarray,
    noise_identity: str,
    target_snr: float,
    reference_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, JsonObject]:
    standard_normals = rng.standard_normal(clean.size)
    sigma = reference_scale / target_snr
    if noise_identity == "poisson_shot":
        gain = max(1.0, target_snr**2 / reference_scale)
        counts = rng.poisson(gain * np.maximum(clean, 0.0))
        observed = counts.astype(float) / gain
        noise = observed - clean
        parameters: JsonObject = {"gain": gain, "target_snr": target_snr}
    elif noise_identity == "ar1_correlated":
        rho = 0.65
        noise = np.empty_like(clean)
        noise[0] = sigma * standard_normals[0]
        innovation_scale = sigma * np.sqrt(1.0 - rho**2)
        for index in range(1, clean.size):
            noise[index] = rho * noise[index - 1] + innovation_scale * standard_normals[index]
        observed = clean + noise
        parameters = {
            "rho": rho,
            "stationary_sigma": sigma,
            "target_snr": target_snr,
        }
    else:
        noise = sigma * standard_normals
        observed = clean + noise
        parameters = {"sigma": sigma, "target_snr": target_snr}
    return observed, noise, standard_normals, parameters


def _record_payload(
    case: GeneralSersCase,
    record_id: str,
    replicate: int,
) -> tuple[bytes, JsonObject]:
    factors = dict(case.factors)
    record_seed = case.seed + replicate
    cohort_index = replicate // 3 if case.cohort_ids else replicate
    slot = replicate % 3
    rng = np.random.default_rng(record_seed)
    x, latent_domain = _grid(
        factors, cohort_index, confirmatory=bool(case.cohort_ids)
    )
    finite_steps = np.diff(x[np.isfinite(x)])
    parameters, support_bounds = _record_parameters(
        case, factors, replicate, latent_domain, float(np.min(finite_steps))
    )
    components = [
        _component_truth(component, latent_domain, support_bounds)
        for component in parameters
    ]
    subresolution = factors.get("unsupported") == "sub_resolution"
    observable_components = (
        [_observable_envelope_truth(components, latent_domain, support_bounds)]
        if subresolution
        else components
    )
    baseline_kind = factors.get("baseline", "linear")
    if (
        case.cohort_ids
        and factors.get("shape") == "realistic_exact_voigt"
        and factors.get("noise", "iid_gaussian") == "iid_gaussian"
    ):
        baseline_kind = ("linear", "quadratic", "broad_fluorescence")[
            cohort_index % 3
        ]
    baseline = _baseline(x, baseline_kind)
    signal = sum(
        (_shape_values(x, component) for component in parameters),
        start=np.zeros_like(x),
    )
    direction = -1.0 if factors.get("unsupported") == "negative_going" else 1.0
    clean = baseline + direction * signal
    noise_identity = factors.get("noise", "iid_gaussian")
    schedule = cohort_index / 59.0 if case.cohort_ids else replicate / 2.0
    stratum_phase = {
        "development": 0.0,
        "calibration": 0.0,
        "candidate": 0.1,
        "holdout": 0.2,
    }[case.stratum]
    target_snr = 16.0 + 18.0 * schedule + stratum_phase
    if factors.get("snr") == "weak":
        target_snr = 6.0
    observed, noise, standard_normals, noise_parameters = _observation(
        rng,
        clean,
        noise_identity,
        target_snr,
        reference_scale=190.0 + 35.0 * schedule + stratum_phase,
    )
    spike = factors.get("spikes")
    if spike in {"positive", "negative"} and parameters:
        center = float(parameters[0]["center_cm1"])
        candidates = np.argsort(np.abs(x - (center + 0.8)))[:2]
        observed[candidates] += (
            1.0 if spike == "positive" else -1.0
        ) * float(parameters[0]["height"]) * np.asarray((2.5, 1.8))
    unsupported = factors.get("unsupported")
    if unsupported == "clipping":
        center_index = int(np.argmax(observed))
        start = max(0, min(center_index - 3, observed.size - 7))
        ceiling = float(np.min(observed[start : start + 7]))
        observed[start : start + 7] = ceiling
    elif unsupported == "duplicate_x":
        x[20] = x[19]
    elif unsupported == "nonfinite_xy":
        if replicate == 0:
            x[20] = np.nan
        else:
            observed[20] = np.nan
    parameter_projection: JsonObject = {
        "case_id": case.case_id,
        "replicate": replicate,
        "components": parameters,
        "support_bounds_cm1": list(support_bounds),
        "baseline": baseline_kind,
        "noise_identity": noise_identity,
        "target_snr": target_snr,
    }
    truth: JsonObject = {
        "schema_version": "general-sers-truth/v3",
        "case_id": case.case_id,
        "record_id": record_id,
        "record_seed": record_seed,
        "cohort_id": (case.cohort_ids[cohort_index] if case.cohort_ids else None),
        "cohort_index": (cohort_index if case.cohort_ids else None),
        "potential_slot": (slot if case.cohort_ids else None),
        "estimand_kind": (
            "observable_band_envelope" if subresolution else "latent_components"
        ),
        "estimand_metadata": {
            "claim_kind": (
                "observable_band_envelope" if subresolution else "latent_components"
            ),
            "latent_resolution_claim": not subresolution,
        },
        "parameter_identity": sha256(_canonical_bytes(parameter_projection)).hexdigest(),
        "shape_identity": factors.get("shape", "estimator_control_pseudo_voigt"),
        "noise_identity": noise_identity,
        "noise_parameters": noise_parameters,
        "noise_vector": noise.tolist(),
        "standard_normal_draws": standard_normals.tolist(),
        "noise_realization_sha256": sha256(
            np.asarray(noise, dtype="<f8").tobytes()
        ).hexdigest(),
        "fixed_support_bounds_cm1": list(support_bounds),
        "latent_domain_cm1": list(latent_domain),
        "observed_domain_cm1": [float(np.nanmin(x)), float(np.nanmax(x))],
        "sampling_step_cm1": float(np.median(finite_steps)),
        "sampling_identity": (
            "severely_nonuniform"
            if np.max(finite_steps) / np.min(finite_steps) >= 1.20
            else (
                "mildly_nonuniform"
                if np.max(finite_steps) / np.min(finite_steps) >= 1.02
                else "uniform"
            )
        ),
        "target_snr": target_snr,
        "baseline_identity": baseline_kind,
        "components": components,
        "latent_components": components,
        "observable_envelope_components": observable_components,
        "unsupported_reason": unsupported,
        "baseline_at_center": float(np.median(baseline)),
        "baseline_left_limit": float(baseline[0]),
        "baseline_right_limit": float(baseline[-1]),
    }
    lines = [
        "General SERS validation synthetic record v2",
        *(f"{x_value:.12g} {y_value:.12g}" for x_value, y_value in zip(x, observed, strict=True)),
    ]
    return ("\n".join(lines) + "\n").encode("utf-8"), truth


def generate_general_sers_corpus(
    output: Path,
    *,
    manifest_only: bool = False,
) -> GeneralSersCorpusManifest:
    """Generate a bounded immutable corpus with exact independent truth."""
    root = Path(output)
    if root.exists():
        raise FileExistsError(f"General SERS corpus output already exists: {root}")
    root.mkdir(parents=True)
    cases = _cases()
    assets: list[tuple[str, str]] = []
    case_payloads: list[JsonObject] = []
    for case in cases:
        record_seeds = [case.seed + index for index in range(len(case.record_ids))]
        case_payload: JsonObject = {**asdict(case), "record_seeds": record_seeds}
        case_payloads.append(case_payload)
        if manifest_only:
            continue
        for replicate, record_id in enumerate(case.record_ids):
            record_bytes, truth = _record_payload(case, record_id, replicate)
            record_path = root / record_id
            truth_path = record_path.with_suffix(".truth.json")
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_bytes(record_bytes)
            truth_path.write_bytes(_canonical_bytes(truth) + b"\n")
            for asset in (record_path, truth_path):
                relative = asset.relative_to(root).as_posix()
                assets.append((relative, sha256(asset.read_bytes()).hexdigest()))
    generator_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
    body: JsonObject = {
        "schema_version": "general-sers-corpus/v2",
        "generator_sha256": generator_sha256,
        "cases": case_payloads,
        "asset_sha256s": sorted(assets),
    }
    content_sha256 = sha256(_canonical_bytes(body)).hexdigest()
    payload: JsonObject = {**body, "content_sha256": content_sha256}
    (root / "corpus-manifest.json").write_bytes(_canonical_bytes(payload) + b"\n")
    return GeneralSersCorpusManifest(
        schema_version="general-sers-corpus/v2",
        generator_sha256=generator_sha256,
        cases=cases,
        asset_sha256s=tuple(sorted(assets)),
        content_sha256=content_sha256,
    )
