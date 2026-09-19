"""Native-point CC comparison under a caller-declared Gaussian noise model.

Areas are full-axis integrated counts*cm^-1. Lorentz widths are HWHM in cm^-1;
Gaussian sigma is fixed. F-dark is conditional on one bright bare state, a dark
partner, constant coupling and constant relative response kappa. No mechanism
identification or calibrated confidence intervals are returned.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import brentq, minimize, nnls
from scipy.signal import find_peaks
from scipy.special import expit, voigt_profile, wofz

from .spectral_projection import project_sign_free_background_nnls
from .types import CancelCheck, SpectralRecord

# Computational tolerances, not empirically validated scientific cutoffs.
NUMERICS = {
    "optimizer_ftol_mean_chi2": 1e-9,
    "center_constraint_tolerance_cm1": 1e-6,
    "active_bound_relative_tolerance": 1e-5,
    "profile_lower_objective_tolerance_chi2": 1e-5,
    "weak_branch_area_fraction": 1e-3,
    "degenerate_gap_cm1": 1e-5,
    "degenerate_slope_difference_cm1_per_v": 1e-5,
    "log_ratio_intercept_bounds": [-20.0, 20.0],
    "log_ratio_slope_times_voltage_span_bounds": [-20.0, 20.0],
    "minimum_points_per_window": 5,
    "minimum_agreeing_starts": 2,
}


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    lo, hi = (_number(v, name) for v in value)
    if lo >= hi:
        raise ValueError(f"{name} must have strictly increasing endpoints")
    return lo, hi


@dataclass(frozen=True)
class CCFitSettings:
    """The first two components form the model pair; later components are nuisances.

    Additional components have free affine centers and independent nonnegative
    areas in every model. The ordered policy constrains the declared CC index
    sequence at each observed voltage without narrowing any center interval.
    """
    windows_cm1: tuple[tuple[float, float], ...]
    center_bounds_cm1: tuple[tuple[float, float], ...]
    instrument_sigma_cm1: float
    noise_sigma_counts: float
    starts: int = 6
    max_nfev: int = 600
    random_seed: int = 1337
    voltage_reference: float | None = None
    slope_bounds_cm1_per_v: tuple[float, float] = (-30.0, 30.0)
    lorentz_width_bounds_cm1: tuple[float, float] = (0.5, 20.0)
    g_bounds_cm1: tuple[float, float] = (0.0, 100.0)
    kappa_bounds: tuple[float, float] = (0.25, 4.0)
    profile_points: int = 5
    profile_starts: int = 2
    profile_delta_chi2: float = 5.991464547107979
    basin_delta_chi2: float = 1.0
    selection_delta_ic: float = 2.0
    cc_center_constraint_policy: str = "disjoint"
    component_labels: tuple[str, ...] | None = None
    cc_ordered_component_indices: tuple[int, ...] | None = None
    noise_sigma_basis: str = "known"

    def __post_init__(self) -> None:
        if self.noise_sigma_basis not in ("known", "estimated"):
            raise ValueError("Noise sigma basis must be known or estimated")
        for name in ("starts", "max_nfev", "random_seed", "profile_points", "profile_starts"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an exact integer, not a boolean")
            if value < (0 if name in ("random_seed", "profile_points") else 1):
                raise ValueError(f"{name} is out of range")
        if self.profile_points in (1, 2):
            raise ValueError("profile_points must be zero or at least three")
        for name in ("instrument_sigma_cm1", "noise_sigma_counts", "profile_delta_chi2", "basin_delta_chi2", "selection_delta_ic"):
            value = _number(getattr(self, name), name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.voltage_reference is not None:
            object.__setattr__(self, "voltage_reference", _number(self.voltage_reference, "voltage_reference"))
        for name in ("slope_bounds_cm1_per_v", "lorentz_width_bounds_cm1", "g_bounds_cm1", "kappa_bounds"):
            object.__setattr__(self, name, _pair(getattr(self, name), name))
        if self.lorentz_width_bounds_cm1[0] <= 0 or self.kappa_bounds[0] <= 0 or self.g_bounds_cm1[0] < 0:
            raise ValueError("Widths and kappa must be positive; g must be nonnegative")
        windows = tuple(sorted(_pair(w, "window") for w in self.windows_cm1))
        if not windows or any(a[1] >= b[0] for a, b in zip(windows, windows[1:])):
            raise ValueError("Windows must be nonempty, disjoint and non-touching")
        centers = tuple(_pair(b, "center bound") for b in self.center_bounds_cm1)
        if len(centers) < 2:
            raise ValueError("Provide at least the lower and upper CC center bounds")
        labels = self.component_labels
        if labels is None:
            if len(centers) > 3:
                raise ValueError("Explicit component labels are required for additional CC peaks")
            labels = ("CC low", "CC high", "CN nuisance")[:len(centers)]
        if (not isinstance(labels, (tuple, list)) or len(labels) != len(centers)
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Component labels must be distinct nonempty names, one per center bound")
        labels = tuple(labels)
        if "CN nuisance" in labels and (len(labels) < 3 or labels[-1] != "CN nuisance"):
            raise ValueError("The optional CN nuisance must follow all selected CC components")
        ordered = self.cc_ordered_component_indices
        if ordered is None:
            ordered = (0, 1)
        if (not isinstance(ordered, (tuple, list)) or len(ordered) < 2
                or any(type(index) is not int or index < 0 or index >= len(centers) for index in ordered)
                or len(set(ordered)) != len(ordered) or 0 not in ordered or 1 not in ordered
                or ordered.index(0) > ordered.index(1)
                or any(labels[index] == "CN nuisance" for index in ordered)):
            raise ValueError("CC ordering requires distinct CC indices including lower then upper model-pair indices")
        ordered = tuple(ordered)
        object.__setattr__(self, "component_labels", labels)
        object.__setattr__(self, "cc_ordered_component_indices", ordered)
        if self.cc_center_constraint_policy not in ("disjoint", "ordered"):
            raise ValueError("CC center constraint policy must be disjoint or ordered")
        if self.cc_center_constraint_policy == "disjoint" and centers[0][1] > centers[1][0]:
            raise ValueError("Lower and upper CC center bounds must be ordered and nonoverlapping")
        order = ordered if self.cc_center_constraint_policy == "ordered" else (0, 1)
        lowest_feasible = -np.inf
        for index in order:
            lowest_feasible = max(lowest_feasible, centers[index][0])
            if lowest_feasible > centers[index][1]:
                raise ValueError("CC center bounds cannot satisfy lower-to-upper ordering")
        for lo, hi in centers:
            if not any(wlo <= lo < hi <= whi for wlo, whi in windows):
                raise ValueError("Every center bound must be contained in one observed window")
        object.__setattr__(self, "windows_cm1", windows)
        object.__setattr__(self, "center_bounds_cm1", centers)


@dataclass(frozen=True)
class CCComparisonResult:
    """Result snapshot; to_payload returns a detached, strict-JSON-safe copy."""
    payload: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return _safe(self.payload)


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"Unsupported payload value: {type(value).__name__}")


@dataclass
class _Observation:
    record_id: str
    voltage: float
    x: np.ndarray
    y: np.ndarray
    indices: np.ndarray
    background: np.ndarray
    q_background: np.ndarray


def _admit(records: Sequence[SpectralRecord], settings: CCFitSettings, cancel: CancelCheck) -> tuple[list[_Observation], dict[str, Any]]:
    if not records:
        raise ValueError("At least three distinct applied voltages are required")
    observations = []
    identities: set[str] = set()
    metals: set[str] = set()
    spots: set[str] = set()
    source_spots: set[str] = set()
    compounds: set[str] = set()
    fingerprint = []
    for record in records:
        cancel()
        identity = record.filepath
        if not isinstance(identity, str) or not identity.strip() or identity in identities:
            raise ValueError("Record filepath IDs must be nonempty and unique")
        identities.add(identity)
        voltage = _number(record.voltage, "applied voltage")
        try:
            meta = json.loads(json.dumps(record.metadata, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("Input metadata must be finite JSON values for provenance") from exc
        if not isinstance(meta, dict):
            raise ValueError("Input metadata must be a mapping of finite JSON values for provenance")
        # Admission follows io.parse_metadata, rather than interpreting OCV as 0 V.
        if meta.get("voltage_kind") != "applied" or meta.get("is_voltage_applied") is not True:
            raise ValueError(f"{identity}: explicit applied voltage metadata required")
        if meta.get("voltage_type", "V") != "V":
            raise ValueError(f"{identity}: conflicting voltage metadata")
        metal = meta.get("metal_group_path")
        if not isinstance(metal, str) or not metal.strip() or metal.strip().lower() in ("unknown", "none", "other"):
            raise ValueError(f"{identity}: known metal_group_path is required")
        alias = meta.get("metal")
        if alias is not None and str(alias).strip().casefold() != metal.strip().casefold():
            raise ValueError(f"{identity}: conflicting metal metadata")
        spot = record.spot_folder
        if not isinstance(spot, str) or not spot.strip():
            raise ValueError(f"{identity}: spot_folder is required")
        for key in ("spot", "spot_folder"):
            if key in meta and meta[key] != spot:
                raise ValueError(f"{identity}: conflicting spot metadata")
        if "spot_letter" in meta and meta["spot_letter"] != record.spot_letter:
            raise ValueError(f"{identity}: conflicting spot letter metadata")
        metals.add(metal.strip().casefold())
        spots.add(spot)
        source_spot = Path(os.path.normcase(str(Path(identity).resolve(strict=False).parent))).as_posix()
        source_spots.add(source_spot)
        for key in ("sam_compound", "compound"):
            compound = meta.get(key)
            if compound is not None:
                if not isinstance(compound, str):
                    raise ValueError(f"{identity}: compound metadata must be a string or null")
                compound = compound.strip().casefold()
                if compound and compound not in ("unknown", "none", "other"):
                    compounds.add(compound)
        if record.datetime is not None and not isinstance(record.datetime, datetime):
            raise ValueError(f"{identity}: datetime must be a datetime or null")
        x = np.asarray(record.wavenumbers, dtype=float)
        y = np.asarray(record.intensities, dtype=float)
        if x.ndim != 1 or y.shape != x.shape or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{identity}: finite one-dimensional matching native arrays required")
        if not np.all(np.diff(x) > 0):
            raise ValueError(f"{identity}: wavenumbers must be strictly increasing, without duplicates")
        masks = [(x >= lo) & (x <= hi) for lo, hi in settings.windows_cm1]
        for (lo, hi), mask in zip(settings.windows_cm1, masks):
            if x[0] > lo or x[-1] < hi or mask.sum() < NUMERICS["minimum_points_per_window"]:
                raise ValueError(f"{identity}: window {lo, hi} not sufficiently covered")
            # Require native samples bracketing the whole allowed center interval.
            for clo, chi in settings.center_bounds_cm1:
                if lo <= clo and chi <= hi and (x[mask][0] > clo or x[mask][-1] < chi):
                    raise ValueError(f"{identity}: native samples do not bracket center bounds")
        indices = np.flatnonzero(np.logical_or.reduce(masks))
        selected_x, selected_y = x[indices].copy(), y[indices].copy()
        background = np.zeros((len(indices), 2 * len(masks)))
        for j, ((lo, hi), mask) in enumerate(zip(settings.windows_cm1, masks)):
            included = mask[indices]
            background[included, 2 * j] = 1.0
            background[included, 2 * j + 1] = (selected_x[included] - (lo + hi) / 2) / (hi - lo)
        q_background, _ = np.linalg.qr(background, mode="reduced")
        observations.append(_Observation(identity, voltage, selected_x, selected_y, indices, background, q_background))
        fingerprint.append({"record_id": identity, "voltage": voltage, "metal": metal,
                            "datetime": record.datetime.isoformat() if record.datetime is not None else None,
                            "suffix": record.suffix, "spot_folder": spot, "spot_letter": record.spot_letter,
                            "source_spot_id": source_spot, "x": x.tolist(), "y": y.tolist(), "metadata": meta})
    if len(metals) != 1 or len(spots) != 1 or len(source_spots) != 1 or len({r.spot_letter for r in records}) != 1:
        raise ValueError("Exactly one metal and source spot with consistent spot letters is required")
    if len(compounds) > 1:
        raise ValueError("Conflicting compound metadata in source spot series")
    if len({o.voltage for o in observations}) < 3:
        raise ValueError("At least three distinct applied voltages are required")
    try:
        encoded = json.dumps(fingerprint, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Input metadata must be finite JSON values for provenance") from exc
    return observations, {"input_sha256": sha256(encoded).hexdigest(), "records": fingerprint,
                          "metal": fingerprint[0]["metal"], "spot": fingerprint[0]["spot_folder"],
                          "source_spot_id": fingerprint[0]["source_spot_id"],
                          "noise_model": (
                              "independent known homoscedastic Gaussian counts"
                              if settings.noise_sigma_basis == "known" else
                              "independent homoscedastic Gaussian counts with fixed plug-in noise estimate"
                          ),
                          "noise_sigma_counts": settings.noise_sigma_counts,
                          "noise_sigma_basis": settings.noise_sigma_basis,
                          "instrument_sigma_cm1": settings.instrument_sigma_cm1,
                          "assumptions": [
                              "One metal/spot; finite applied voltages; native points only, no interpolation.",
                              "Instrument Gaussian sigma is a caller-declared known calibration.",
                              ("Independent Gaussian noise sigma is a caller-declared known calibration."
                               if settings.noise_sigma_basis == "known" else
                               "Noise sigma is estimated from selected original counts and held fixed across models. Likelihood and information criteria are conditional on this plug-in value; noise-estimation uncertainty is not propagated."),
                              "Unit-area full-axis Voigt profiles have tails evaluated in every observed window.",
                              f"{len(settings.center_bounds_cm1)} Lorentz HWHM values shared across voltage are a declared phenomenological assumption.",
                              ("Only the two selected CC branches are fitted; per-window affine background is the common nuisance."
                               if len(settings.center_bounds_cm1) == 2 else
                               "Components after the chosen CC pair have affine centers, independent nonnegative areas, and shared widths as common nuisances; each window has an affine background."),
                              "S-free, E-ratio and the two-state F-dark relationship apply only to the chosen first two components; additional CC components do not form a multi-state coupling model.",
                              ("The chosen CC pair has disjoint center intervals."
                               if settings.cc_center_constraint_policy == "disjoint" else
                               "Individual CC center intervals may overlap; lower-to-upper center ordering is constrained at every observed voltage."),
                              "S-free has two independent nonnegative areas for the chosen CC pair per record.",
                              "E-ratio has R=exp(a+b*u) and one nonnegative total area for the chosen CC pair per record.",
                              "F-dark assumes constant g, affine bright f/dark b bare centers and constant unknown kappa.",
                              "F-dark scale C is not the total observed area of its CC pair unless kappa=1; no extra response parameter is counted.",
                              "Bounds are computational restrictions, not physical prior evidence; profile contours are nominal, not calibrated.",
                              "Model preference is descriptive and cannot identify a molecular mechanism.",
                          ]}


class _BudgetExceeded(Exception):
    pass


class _Cancelled(BaseException):
    def __init__(self, original: Exception):
        self.original = original


class _Problem:
    def __init__(self, model: str, observations: list[_Observation], settings: CCFitSettings, reference: float, cancel: CancelCheck):
        self.model, self.obs, self.s, self.reference, self.cancel = model, observations, settings, reference, cancel
        self.u = np.array([o.voltage - reference for o in observations])
        self.n = sum(len(o.x) for o in observations)
        self.span = float(np.ptp(self.u))
        centers = settings.center_bounds_cm1
        self.n_components = len(centers)
        self.n_nuisances = self.n_components-2
        # Intercepts are at the declared reference; expand for references outside U.
        excursion = max(abs(self.u)) * max(abs(v) for v in settings.slope_bounds_cm1_per_v)
        if model == "F-dark":
            cc_bounds = (centers[0][0] - excursion, centers[1][1] + excursion)
            bounds = [cc_bounds, settings.slope_bounds_cm1_per_v] * 2
            names = ["f_center_ref_cm1", "f_slope_cm1_per_v", "b_center_ref_cm1", "b_slope_cm1_per_v"]
        else:
            bounds = [(lo - excursion, hi + excursion) if i % 2 == 0 else settings.slope_bounds_cm1_per_v
                      for i, (lo, hi) in enumerate([centers[0], centers[0], centers[1], centers[1]])]
            names = ["lower_center_ref_cm1", "lower_slope_cm1_per_v", "upper_center_ref_cm1", "upper_slope_cm1_per_v"]
        if model == "E-ratio":
            bounds += [(-20.0, 20.0), (-20.0 / self.span, 20.0 / self.span)]
            names += ["log_ratio_ref", "log_ratio_slope_per_v"]
        elif model == "F-dark":
            bounds += [settings.g_bounds_cm1, tuple(np.log(settings.kappa_bounds))]
            names += ["g_cm1", "log_kappa"]
        self.nuisance_index = len(names)
        assert settings.component_labels is not None
        nuisance_names = ["cn" if label == "CN nuisance" else f"component_{index+3}"
                          for index, label in enumerate(settings.component_labels[2:])]
        for (lo, hi), name in zip(centers[2:], nuisance_names):
            bounds += [(lo-excursion, hi+excursion), settings.slope_bounds_cm1_per_v]
            names += [f"{name}_center_ref_cm1", f"{name}_slope_cm1_per_v"]
        bounds += [settings.lorentz_width_bounds_cm1] * self.n_components
        names += ["lower_lorentz_hwhm_cm1", "upper_lorentz_hwhm_cm1"]
        names += [f"{name}_lorentz_hwhm_cm1" for name in nuisance_names]
        self.bounds = np.array(bounds, dtype=float)
        self.names = names
        self.scale = self.bounds[:, 1] - self.bounds[:, 0]
        q, w = len(observations), len(settings.windows_cm1)
        self.k = (4 + 2*q if model == "S-free" else 6 + q) + self.n_components + 2*w*q
        self.k += self.n_nuisances*(2+q)

    def centers_weights(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first, second = p[0] + p[1]*self.u, p[2] + p[3]*self.u
        if self.model == "F-dark":
            detuning = first - second
            gap = np.hypot(detuning, 2*p[4])
            # At exact degeneracy choose equal weights solely to evaluate a curve;
            # the result is explicitly nonregular and identification is withheld.
            ratio = np.divide(detuning, gap, out=np.zeros_like(gap), where=gap > 0)
            low = (first + second - gap) / 2
            high = (first + second + gap) / 2
            weights = np.column_stack(((1-ratio)/2, np.exp(p[5])*(1+ratio)/2))
        elif self.model == "E-ratio":
            low, high = first, second
            fraction = expit(p[4] + p[5]*self.u)
            weights = np.column_stack((1-fraction, fraction))
        else:
            low, high = first, second
            weights = np.ones((len(self.obs), 2))
        centers = np.column_stack((low, high))
        if self.n_nuisances:
            affine = p[self.nuisance_index:self.nuisance_index+2*self.n_nuisances].reshape(-1, 2)
            nuisance_centers = affine[:, 0]+self.u[:, None]*affine[:, 1]
            centers = np.column_stack((centers, nuisance_centers))
        return centers, weights

    def constraints(self, p: np.ndarray) -> np.ndarray:
        centers, _ = self.centers_weights(p)
        bounds = np.array(self.s.center_bounds_cm1)
        values = np.concatenate(((centers-bounds[:, 0]).ravel(), (bounds[:, 1]-centers).ravel()))
        if self.s.cc_center_constraint_policy == "ordered":
            values = np.r_[values, np.diff(centers[:, self.s.cc_ordered_component_indices], axis=1).ravel()]
        return values

    def constraint_jacobian(self, p: np.ndarray) -> np.ndarray:
        center_jacobian = np.zeros((len(self.obs), self.n_components, len(p)))
        if self.model == "F-dark":
            first = p[0] + p[1]*self.u
            second = p[2] + p[3]*self.u
            detuning = first-second
            gap = np.hypot(detuning, 2*p[4])
            ratio = np.divide(detuning, gap, out=np.zeros_like(gap), where=gap > 0)
            # g is nonnegative, so its derivative at exact degeneracy is the
            # right-hand derivative of the ordered eigenvalues.
            mixing = np.divide(2*p[4], gap, out=np.ones_like(gap), where=gap > 0)
            lower_first = (1-ratio)/2
            lower_second = (1+ratio)/2
            center_jacobian[:, 0, 0] = lower_first
            center_jacobian[:, 0, 1] = self.u*lower_first
            center_jacobian[:, 0, 2] = lower_second
            center_jacobian[:, 0, 3] = self.u*lower_second
            center_jacobian[:, 0, 4] = -mixing
            center_jacobian[:, 1, 0] = lower_second
            center_jacobian[:, 1, 1] = self.u*lower_second
            center_jacobian[:, 1, 2] = lower_first
            center_jacobian[:, 1, 3] = self.u*lower_first
            center_jacobian[:, 1, 4] = mixing
        else:
            center_jacobian[:, 0, 0] = 1
            center_jacobian[:, 0, 1] = self.u
            center_jacobian[:, 1, 2] = 1
            center_jacobian[:, 1, 3] = self.u
        for component in range(2, self.n_components):
            index = self.nuisance_index+2*(component-2)
            center_jacobian[:, component, index] = 1
            center_jacobian[:, component, index+1] = self.u
        lower = center_jacobian.reshape(-1, len(p))
        jacobian = np.vstack((lower, -lower))
        if self.s.cc_center_constraint_policy == "ordered":
            jacobian = np.vstack((jacobian, np.diff(center_jacobian[:, self.s.cc_ordered_component_indices], axis=1).reshape(-1, len(p))))
        return jacobian

    def evaluate(
        self,
        p: np.ndarray,
        curves: bool = False,
        *,
        gradient: np.ndarray | None = None,
        _projected_responses: Sequence[np.ndarray] | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        self.cancel()
        centers, weights = self.centers_weights(p)
        total, outputs = 0.0, []
        widths = p[-self.n_components:]
        if gradient is not None:
            gradient.fill(0)
        sigma = self.s.instrument_sigma_cm1
        residual_scale = -2/self.s.noise_sigma_counts**2
        for j, observation in enumerate(self.obs):
            self.cancel()
            if gradient is None:
                phi = voigt_profile(observation.x[:, None]-centers[j], sigma, widths)
            else:
                z = (observation.x[:, None]-centers[j]+1j*widths)/(sigma*np.sqrt(2))
                w = wofz(z)
                phi = w.real/(sigma*np.sqrt(2*np.pi))
                derivative = (-2*z*w+2j/np.sqrt(np.pi))/(2*sigma**2*np.sqrt(np.pi))
            columns = phi if self.model == "S-free" else np.column_stack((phi[:, :2] @ weights[j], phi[:, 2:]))
            q = observation.q_background
            response = (
                observation.y
                if _projected_responses is None else _projected_responses[j]
            )
            projection = project_sign_free_background_nnls(
                columns, response, q_background=q, maxiter=300,
            )
            coefficients = projection.coefficients
            # Q spans the unconstrained background columns, so this is exactly
            # the residual after refitting that background. Avoid its repeated
            # least-squares solve on objective-only evaluations.
            residual = projection.projected_residual
            total += float(residual @ residual / self.s.noise_sigma_counts**2)
            areas = coefficients if self.model == "S-free" else np.r_[coefficients[0]*weights[j], coefficients[1:]]
            if gradient is not None:
                # Envelope theorem: optimized linear coefficients need no derivative.
                center_gradient = residual_scale*(residual @ (-derivative.real))*areas
                gradient[-self.n_components:] += residual_scale*(residual @ (-derivative.imag))*areas
                u = self.u[j]
                first, second = center_gradient[:2]
                if self.model != "S-free":
                    weight_gradient = residual_scale*coefficients[0]*(residual @ phi[:, :2])
                    if self.model == "E-ratio":
                        ratio_gradient = (weight_gradient[1]-weight_gradient[0])*weights[j, 0]*weights[j, 1]
                        gradient[4] += ratio_gradient
                        gradient[5] += u*ratio_gradient
                    else:
                        detuning = p[0]+p[1]*u-p[2]-p[3]*u
                        gap = np.hypot(detuning, 2*p[4])
                        alpha, mixing = (detuning/gap, 2*p[4]/gap) if gap > 0 else (0.0, 0.0)
                        alpha_gradient = (np.exp(p[5])*weight_gradient[1]-weight_gradient[0])/2
                        detuning_gradient = alpha_gradient*mixing**2/gap if gap > 0 else 0.0
                        first = (1-alpha)*center_gradient[0]/2+(1+alpha)*center_gradient[1]/2+detuning_gradient
                        second = (1+alpha)*center_gradient[0]/2+(1-alpha)*center_gradient[1]/2-detuning_gradient
                        gradient[4] += mixing*(center_gradient[1]-center_gradient[0])
                        if gap > 0:
                            gradient[4] -= alpha_gradient*2*mixing*alpha/gap
                        gradient[5] += weight_gradient[1]*weights[j, 1]
                gradient[0] += first
                gradient[1] += u*first
                gradient[2] += second
                gradient[3] += u*second
                for component in range(2, self.n_components):
                    index = self.nuisance_index+2*(component-2)
                    gradient[index] += center_gradient[component]
                    gradient[index+1] += u*center_gradient[component]
            if curves:
                baseline_coefficients = np.linalg.lstsq(
                    observation.background, observation.y - columns @ coefficients, rcond=None,
                )[0]
                baseline = observation.background @ baseline_coefficients
                fitted = baseline + columns @ coefficients
                curve_residual = observation.y - fitted
                components = (phi * areas).T
                outputs.append({"record_id": observation.record_id, "voltage": observation.voltage,
                                "x": observation.x, "y": observation.y,
                                "noise_sigma": np.full(len(observation.x), self.s.noise_sigma_counts),
                                "baseline": baseline, "components": components, "fitted": fitted, "residual": curve_residual,
                                "centers_cm1": centers[j], "areas": areas,
                                "fwhm_cm1": [_voigt_fwhm(self.s.instrument_sigma_cm1, width) for width in widths],
                                "native_indices": observation.indices,
                                "projected_scale": float(coefficients[0]) if self.model != "S-free" else None,
                                "baseline_coefficients": baseline_coefficients,
                                "upper_to_lower_area_ratio": float(areas[1]/areas[0]) if areas[0] > 0 else None})
        if not np.isfinite(total):
            raise FloatingPointError("Nonfinite variable-projection objective")
        return total, outputs

    def parameter_dict(self, p: np.ndarray) -> dict[str, float]:
        result = dict(zip(self.names, map(float, p)))
        if self.model == "F-dark":
            result["kappa"] = float(np.exp(p[5]))
        return result

    def bound_flags(self, p: np.ndarray, fixed: dict[int, float] | None = None) -> list[str]:
        flags = [f"active_bound:{name}" for i, name in enumerate(self.names)
                 if i not in (fixed or {}) and min(p[i]-self.bounds[i, 0], self.bounds[i, 1]-p[i]) <= NUMERICS["active_bound_relative_tolerance"]*self.scale[i]]
        constraints = self.constraints(p)
        center_count = 2*self.n_components*len(self.obs)
        if np.min(constraints[:center_count]) <= NUMERICS["center_constraint_tolerance_cm1"]:
            flags.append("active_observed_center_bound")
        if self.s.cc_center_constraint_policy == "ordered" and np.min(constraints[center_count:]) <= NUMERICS["center_constraint_tolerance_cm1"]:
            flags.append("active_cc_order_constraint")
        return flags

    def seeds(self, count: int, rng: np.random.Generator, warm: np.ndarray | None = None) -> list[np.ndarray]:
        base = warm
        if base is None:
            estimates = []
            for observation in self.obs:
                centers = []
                for lo, hi in self.s.center_bounds_cm1:
                    mask = (observation.x >= lo) & (observation.x <= hi)
                    if np.any(mask):
                        values = observation.y[mask]
                        peaks, properties = find_peaks(values, prominence=0.0)
                        index = peaks[np.argmax(properties["prominences"])] if peaks.size else np.argmax(values)
                        centers.append(float(observation.x[mask][index]))
                    else:
                        # Admission guarantees bracketing samples. A continuous
                        # sub-bin interval needs a bounded seed, not new samples.
                        centers.append((lo + hi) / 2)
                estimates.append(centers)
            estimates = np.asarray(estimates)
            design = np.column_stack((np.ones(len(self.u)), self.u))
            affine = np.linalg.lstsq(design, estimates, rcond=None)[0]
            base = np.mean(self.bounds, axis=1)
            base[:4] = affine[:, :2].T.ravel()
            if self.n_nuisances:
                base[self.nuisance_index:self.nuisance_index+2*self.n_nuisances] = affine[:, 2:].T.ravel()
            base[-self.n_components:] = np.sqrt(np.prod(self.s.lorentz_width_bounds_cm1))
            if self.model != "S-free":
                # Preliminary independent UNIT-AREA fits seed the nonlinear model;
                # the actual likelihood still projects its single constrained column.
                areas = []
                for observation, centers in zip(self.obs, estimates):
                    phi = voigt_profile(observation.x[:, None]-centers, self.s.instrument_sigma_cm1, base[-self.n_components:])
                    q = observation.q_background
                    area, _ = nnls(phi-q @ (q.T @ phi), observation.y-q @ (q.T @ observation.y), maxiter=300)
                    areas.append(area[:2])
                areas = np.asarray(areas)
                if self.model == "E-ratio":
                    logs = np.log(np.maximum(areas, np.finfo(float).tiny))
                    base[4:6] = np.linalg.lstsq(design, np.clip(logs[:, 1]-logs[:, 0], -20, 20), rcond=None)[0]
                else:
                    base[5] = np.mean(np.log(self.s.kappa_bounds))
                    total = np.exp(base[5])*areas[:, 0]+areas[:, 1]
                    bright_high = np.divide(areas[:, 1], total, out=np.full(len(total), 0.5), where=total > 0)
                    gap = estimates[:, 1]-estimates[:, 0]
                    detuning = gap*(2*bright_high-1)
                    midpoint = (estimates[:, 0]+estimates[:, 1])/2
                    bare = np.column_stack((midpoint+detuning/2, midpoint-detuning/2))
                    base[:4] = np.linalg.lstsq(design, bare, rcond=None)[0].T.ravel()
                    base[4] = np.median(gap*np.sqrt(bright_high*(1-bright_high)))
        seeds = []
        for i in range(count):
            p = base.copy()
            if i > 0:
                # Deterministic mix of local peak-informed and broad computational starts.
                if i % 3 == 0:
                    p = rng.uniform(self.bounds[:, 0], self.bounds[:, 1])
                else:
                    p += rng.normal(0, 0.08, len(p)) * self.scale
                if self.model == "F-dark" and i % 2:
                    p[:4] = p[[2, 3, 0, 1]]
            seeds.append(np.clip(p, self.bounds[:, 0], self.bounds[:, 1]))
        return seeds

    def solve(self, seed: np.ndarray, fixed: dict[int, float] | None = None) -> tuple[dict[str, Any], np.ndarray | None]:
        fixed = fixed or {}
        free = np.array([i for i in range(len(seed)) if i not in fixed], dtype=int)
        start = seed.copy()
        for i, value in fixed.items():
            start[i] = value
        def unpack(z: np.ndarray) -> np.ndarray:
            p = start.copy()
            p[free] = self.bounds[free, 0] + z*self.scale[free]
            return p
        evaluations = 0
        last_p = start.copy()
        last_chi2: float | None = None
        gradient = np.empty_like(seed)
        # The shared projection seam receives raw responses and applies the
        # supplied Q contrast exactly once. Do not cache preprojected vectors:
        # doing so would project twice when q_background is supplied.
        def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal evaluations, last_p, last_chi2
            self.cancel()
            if evaluations >= self.s.max_nfev:
                raise _BudgetExceeded()
            evaluations += 1
            last_p = unpack(z)
            last_chi2 = None
            last_chi2 = self.evaluate(last_p, gradient=gradient)[0]
            return last_chi2/self.n, gradient[free]*self.scale[free]/self.n
        z0 = (start[free]-self.bounds[free, 0])/self.scale[free]
        try:
            # Observed F-dark eigenvalue bounds couple bare centers and g.
            # Keep them as exact SLSQP inequalities; a box-only minimizer
            # cannot represent this feasible set without changing the model.
            result = minimize(objective, z0, method="SLSQP", jac=True, bounds=[(0.0, 1.0)]*len(free),
                              constraints={"type": "ineq", "fun": lambda z: self.constraints(unpack(z)),
                                           "jac": lambda z: self.constraint_jacobian(unpack(z))[:, free]*self.scale[free]},
                              options={"maxiter": self.s.max_nfev, "ftol": NUMERICS["optimizer_ftol_mean_chi2"]})
            last_p = unpack(result.x)
            last_chi2 = None
            last_chi2 = self.evaluate(last_p)[0]
            p, chi2 = last_p, last_chi2
            feasible = np.min(self.constraints(p)) >= -NUMERICS["center_constraint_tolerance_cm1"]
            success = bool(result.success and feasible and np.isfinite(chi2))
            message = str(result.message)
        except (_BudgetExceeded, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            p, chi2, success = last_p, last_chi2, False
            message = "objective evaluation budget exhausted" if isinstance(exc, _BudgetExceeded) else str(exc)
        evidence = {"success": success, "chi2": chi2, "parameters": self.parameter_dict(p),
                    "bound_flags": self.bound_flags(p, fixed), "nfev": evaluations,
                    "message": message, "minimum_center_constraint_cm1": float(np.min(self.constraints(p))),
                    "initial_parameters": self.parameter_dict(start)}
        return evidence, p if success else None


def _voigt_fwhm(sigma: float, gamma: float) -> float:
    half = voigt_profile(0.0, sigma, gamma)/2
    upper = 2*(sigma+gamma)
    while voigt_profile(upper, sigma, gamma) > half:
        upper *= 2
    return 2*brentq(lambda x: voigt_profile(x, sigma, gamma)-half, 0.0, upper)


def _fit(problem: _Problem, rng: np.random.Generator) -> tuple[dict[str, Any], np.ndarray | None]:
    attempts, candidates = [], []
    for seed in problem.seeds(problem.s.starts, rng):
        evidence, p = problem.solve(seed)
        attempts.append(evidence)
        if p is not None:
            candidates.append((float(evidence["chi2"]), p))
    common = {"model_id": problem.model, "status": "failed", "flags": [], "parameters": {},
              "n_points": problem.n, "n_parameters": problem.k,
              "chi2": None, "neg2_log_likelihood": None, "aicc": None, "bic": None,
              "starts": attempts, "records": []}
    if not candidates:
        common["flags"] = ["no_converged_feasible_start"]
        return common, None
    candidates.sort(key=lambda item: item[0])
    chi2, winner = candidates[0]
    agreeing = sum(value-chi2 <= problem.s.basin_delta_chi2 for value, _ in candidates)
    flags = problem.bound_flags(winner)
    if agreeing < NUMERICS["minimum_agreeing_starts"]:
        flags.append("insufficient_multistart_agreement")
    if any(value-chi2 > problem.s.basin_delta_chi2 for value, _ in candidates):
        flags.append("multiple_found_basins")
    if len(candidates) != len(attempts):
        flags.append("failed_starts")
    if problem.n <= problem.k+1:
        flags.append("aicc_undefined")
    loglik = chi2 + problem.n*np.log(2*np.pi*problem.s.noise_sigma_counts**2)
    _, curves = problem.evaluate(winner, curves=True)
    flags.extend(_projected_flags(curves))
    common.update(status="converged" if not flags else "qualified", flags=flags,
                  parameters=problem.parameter_dict(winner), chi2=chi2, neg2_log_likelihood=loglik,
                  aicc=loglik+2*problem.k+2*problem.k*(problem.k+1)/(problem.n-problem.k-1) if problem.n > problem.k+1 else None,
                  bic=loglik+problem.k*np.log(problem.n), records=curves)
    return common, winner


def _conditional_fit(
    problem: _Problem, fixed: dict[int, float], rng: np.random.Generator,
    warm: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    attempts, candidates = [], []
    for seed in problem.seeds(problem.s.profile_starts, rng, warm=warm):
        evidence, parameters = problem.solve(seed, fixed)
        attempts.append(evidence)
        if parameters is not None:
            candidates.append((float(evidence["chi2"]), parameters))
    node: dict[str, Any] = {
        "g_cm1": fixed[4], "log_kappa": fixed[5], "success": bool(candidates),
        "convergence": "failed", "chi2": None, "parameters": {}, "starts": attempts,
        "flags": [], "nuisance_reoptimized": True,
    }
    if not candidates:
        node["flags"].append("no_converged_conditional_start")
        return node, None
    candidates.sort(key=lambda item: item[0])
    chi2, winner = candidates[0]
    node.update(chi2=chi2, parameters=problem.parameter_dict(winner), convergence="converged")
    _, curves = problem.evaluate(winner, curves=True)
    node["projected_parameters"] = [
        {key: record[key] for key in ("record_id", "areas", "projected_scale", "baseline_coefficients")}
        for record in curves
    ]
    node["flags"].extend(problem.bound_flags(winner, fixed))
    node["flags"].extend(_projected_flags(curves))
    if winner[4] <= NUMERICS["degenerate_gap_cm1"] or abs(winner[1]-winner[3]) <= NUMERICS["degenerate_slope_difference_cm1_per_v"]:
        node["flags"].append("degeneracy")
    if any(value-chi2 > problem.s.basin_delta_chi2 for value, _ in candidates):
        node["flags"].append("multiple_found_conditional_basins")
    if len(candidates) != len(attempts):
        node["flags"].append("failed_conditional_starts")
    if sum(value-chi2 <= problem.s.basin_delta_chi2 for value, _ in candidates) < NUMERICS["minimum_agreeing_starts"]:
        node["flags"].append("conditional_agreement_unverified")
    return node, winner


def _profile(problem: _Problem, winner: np.ndarray | None, model: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    profile: dict[str, Any] = {"g_grid": [], "log_kappa_grid": [], "delta_chi2": [], "success": [],
                               "status": "profile_not_run", "flags": ["profile_not_run"],
                               "reference_delta_chi2": problem.s.profile_delta_chi2,
                               "reference_interpretation": "nominal two-parameter likelihood contour, not calibrated coverage",
                               "nodes": [], "g_identification": "unknown", "intervals": None}
    if problem.s.profile_points == 0:
        return profile
    if winner is None:
        profile.update(status="global_fit_failed", flags=["global_fit_failed"])
        return profile
    # An inserted MLE can increase a dimension by one; never replace a bound.
    grids = [np.unique(np.r_[np.linspace(*problem.bounds[i], problem.s.profile_points), winner[i]]) for i in (4, 5)]
    delta = np.full((len(grids[0]), len(grids[1])), np.nan)
    success = np.zeros(delta.shape, dtype=bool)
    flags: set[str] = set()
    for i, j in product(range(len(grids[0])), range(len(grids[1]))):
        problem.cancel()
        fixed = {4: float(grids[0][i]), 5: float(grids[1][j])}
        node, p = _conditional_fit(problem, fixed, rng, warm=winner)
        if p is None:
            flags.add("failed_nodes")
        else:
            delta[i, j] = node["chi2"]-model["chi2"]
            success[i, j] = True
            if delta[i, j] < -NUMERICS["profile_lower_objective_tolerance_chi2"]:
                flags.add("profile_improves_global_fit")
            if "multiple_found_conditional_basins" in node["flags"]:
                flags.add("multimodal")
            if "failed_conditional_starts" in node["flags"]:
                flags.add("failed_nodes")
            if "conditional_agreement_unverified" in node["flags"]:
                flags.add("conditional_agreement_unverified")
            if delta[i, j] <= problem.s.profile_delta_chi2:
                if any(flag.startswith("active_") for flag in node["flags"]):
                    flags.add("active_constraints")
                flags.update(flag for flag in node["flags"] if flag in ("degeneracy", "weakbranch"))
                if i in (0, len(grids[0])-1) or j in (0, len(grids[1])-1):
                    flags.add("open_boundaries")
        profile["nodes"].append(node)
    accepted = set(map(tuple, np.argwhere(success & (delta <= problem.s.profile_delta_chi2))))
    connected_regions = 0
    while accepted:
        connected_regions += 1
        frontier = [accepted.pop()]
        while frontier:
            i, j = frontier.pop()
            for neighbor in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if neighbor in accepted:
                    accepted.remove(neighbor)
                    frontier.append(neighbor)
    if connected_regions > 1:
        flags.add("multimodal")
    profile["accepted_grid_connected_regions"] = connected_regions
    if model["flags"]:
        flags.add("global_fit_qualified")
    if "multiple_found_basins" in model["flags"]:
        flags.add("multimodal")
    if "profile_improves_global_fit" in flags:
        if "profile_improves_global_fit" not in model["flags"]:
            model["flags"].append("profile_improves_global_fit")
        model["status"] = "global_convergence_invalidated"
    profile.update(g_grid=grids[0], log_kappa_grid=grids[1], delta_chi2=delta, success=success,
                   status="identification_withheld" if flags else "bounded_nominal_profile", flags=sorted(flags))
    profile["g_identification"] = "unknown" if flags else "bounded_on_declared_grid_only"
    profile["intervals"] = None
    return profile


def _projected_flags(curves: list[dict[str, Any]]) -> list[str]:
    flags = []
    if any(np.any(record["areas"] == 0) for record in curves):
        flags.append("active_nonnegative_area_constraint")
    if _weak_branch(curves):
        flags.append("weakbranch")
    return flags


def _weak_branch(curves: list[dict[str, Any]]) -> bool:
    areas = np.array([record["areas"][:2] for record in curves])
    totals = areas.sum(axis=0)
    return bool(totals.sum() <= 0 or totals.min() / totals.sum() < NUMERICS["weak_branch_area_fraction"])


def compare_cc_models(records: Sequence[SpectralRecord], settings: CCFitSettings, *, cancel_check: CancelCheck | None = None) -> CCComparisonResult:
    """Fit S-free, E-ratio and F-dark on identical native observations.

    Cancellation callbacks follow the project convention: raise to cancel.
    max_nfev limits objective calls per start (SLSQP's final evidence evaluation
    is additional). A profile node runs profile_starts fresh conditional solves.
    Failed starts and failed conditional attempts are retained, never curves.
    """
    if not isinstance(settings, CCFitSettings):
        raise TypeError("settings must be CCFitSettings")
    def cancel() -> None:
        if cancel_check is not None:
            try:
                cancel_check()
            except Exception as exc:
                # Do not convert cancellation into a numerical failed start.
                raise _Cancelled(exc) from exc
    try:
        return _compare(records, settings, cancel)
    except _Cancelled as exc:
        raise exc.original


def profile_cc_point(
    records: Sequence[SpectralRecord], settings: CCFitSettings, *,
    g: float, log_kappa: float, initial_parameters: dict[str, float] | None = None,
    cancel_check: CancelCheck | None = None,
) -> dict[str, Any]:
    """Refit all nuisances at an exact declared profile point.

    This supports off-grid checks and synthetic truth-point contour membership;
    it does not convert a nominal contour into a calibrated confidence interval.
    """
    if not isinstance(settings, CCFitSettings):
        raise TypeError("settings must be CCFitSettings")
    g = _number(g, "profile g")
    log_kappa = _number(log_kappa, "profile log_kappa")
    if not settings.g_bounds_cm1[0] <= g <= settings.g_bounds_cm1[1]:
        raise ValueError("Profile g must lie within the declared computational bounds")
    if not np.log(settings.kappa_bounds[0]) <= log_kappa <= np.log(settings.kappa_bounds[1]):
        raise ValueError("Profile log_kappa must lie within the declared computational bounds")

    def cancel() -> None:
        if cancel_check is not None:
            try:
                cancel_check()
            except Exception as exc:
                raise _Cancelled(exc) from exc

    try:
        observations, provenance = _admit(records, settings, cancel)
        reference = settings.voltage_reference
        if reference is None:
            reference = float(np.mean([o.voltage for o in observations]))
        problem = _Problem("F-dark", observations, settings, reference, cancel)
        warm = None
        if initial_parameters is not None:
            warm = np.array([_number(initial_parameters[name], name) for name in problem.names])
            if np.any(warm < problem.bounds[:, 0]) or np.any(warm > problem.bounds[:, 1]):
                raise ValueError("Initial profile parameters exceed computational bounds")
        seed = np.random.SeedSequence(settings.random_seed).spawn(5)[4]
        node, _ = _conditional_fit(
            problem, {4: g, 5: log_kappa}, np.random.default_rng(seed), warm,
        )
        node["input_sha256"] = provenance["input_sha256"]
        node["reference_interpretation"] = "nominal two-parameter likelihood contour, not calibrated coverage"
        return _safe(node)
    except _Cancelled as exc:
        raise exc.original


def _compare(records: Sequence[SpectralRecord], settings: CCFitSettings, cancel: CancelCheck) -> CCComparisonResult:
    cancel()
    observations, provenance = _admit(records, settings, cancel)
    reference = settings.voltage_reference
    if reference is None:
        reference = float(np.mean([o.voltage for o in observations]))
    sequences = np.random.SeedSequence(settings.random_seed).spawn(4)
    models, problems, winners = [], [], []
    for i, name in enumerate(("S-free", "E-ratio", "F-dark")):
        problem = _Problem(name, observations, settings, reference, cancel)
        model, winner = _fit(problem, np.random.default_rng(sequences[i]))
        models.append(model)
        problems.append(problem)
        winners.append(winner)
    profile = _profile(problems[2], winners[2], models[2], np.random.default_rng(sequences[3]))
    preferred = None
    notes = ["Scores compare found optima, not certified global optima or mechanisms.",
             "Selection delta IC is a declared numerical policy, not scientifically calibrated discrimination.",
             "No physical confidence interval or mechanism label is reported."]
    # Require all candidates to qualify; excluding a failed rival would bias selection.
    eligible = all(m["status"] == "converged" and m["aicc"] is not None for m in models)
    if eligible:
        aic_order = sorted(models, key=lambda m: m["aicc"])
        bic_order = sorted(models, key=lambda m: m["bic"])
        margin = max(settings.selection_delta_ic, 2*settings.basin_delta_chi2)
        if (aic_order[0]["model_id"] == bic_order[0]["model_id"]
                and aic_order[1]["aicc"]-aic_order[0]["aicc"] > margin
                and bic_order[1]["bic"]-bic_order[0]["bic"] > margin):
            preferred = aic_order[0]["model_id"]
        else:
            notes.append("AICc/BIC do not agree beyond declared selection and numerical basin margins.")
    else:
        notes.append("Official score preference withheld: at least one candidate lacks unqualified multistart evidence.")
    if profile["status"] != "bounded_nominal_profile":
        notes.append("g is unknown/not identified under the declared profile evidence, including computational boundaries.")
    status = "fit_failed" if all(p is None for p in winners) else "identification_withheld"
    if profile["status"] == "bounded_nominal_profile":
        status = "descriptive_comparison_only"
    payload = {"schema_version": "sers-cc-mechanism/v1", "settings": asdict(settings), "provenance": provenance,
               "component_labels": settings.component_labels, "model_pair_component_indices": [0, 1],
               "voltage_reference": reference, "status": status, "preferred_model": preferred, "notes": notes,
               "models": models, "profile": profile, "numerical_thresholds": NUMERICS,
               "parameter_accounting": {"S-free": "4 + 2*q + common", "E-ratio": "6 + q + common",
                                         "F-dark": "6 + q + common",
                                         "common": "2*r + c + r*q + baseline2*w*q",
                                         "c": len(settings.center_bounds_cm1), "r": len(settings.center_bounds_cm1)-2,
                                         "q": len(observations), "w": len(settings.windows_cm1), "estimated_noise_parameters": 0},
               "units": {"x": "cm^-1", "y": "counts", "voltage": "V", "areas": "counts*cm^-1",
                         "lorentz_width": "HWHM cm^-1", "instrument_sigma": "Gaussian standard deviation cm^-1"},
               "input_records": [{**source, "x": o.x, "y": o.y, "native_indices": o.indices,
                                  "noise_sigma": np.full(len(o.x), settings.noise_sigma_counts)}
                                 for o, source in zip(observations, provenance["records"])]}
    return CCComparisonResult(_safe(payload))
