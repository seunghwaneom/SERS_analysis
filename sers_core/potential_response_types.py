"""Immutable contracts for the opt-in potential-response workflow."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from typing import Any, Mapping

import numpy as np

from .types import canonical_json_bytes, canonical_sha256

_MODEL_IDS = ("R", "S", "RS", "R_W", "RS_W", "E3")
_CENTER_MODES = ("linear", "quadratic", "free")
_WIDTH_MODES = ("constant", "loglinear", "split_constant", "split_loglinear")


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _bounds(
    value: Any, name: str, *, strictly_positive: bool = False
) -> tuple[float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain two finite numbers")
    try:
        result = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain two finite numbers") from exc
    if len(result) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    low, high = (_finite_number(item, name) for item in result)
    if not low < high:
        raise ValueError(f"{name} must have strictly increasing endpoints")
    if strictly_positive and low <= 0.0:
        raise ValueError(f"{name} lower bound must be positive")
    return low, high


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError(
                "Potential-response payload cannot contain non-finite numbers"
            )
        return result
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def canonical_role(role: str) -> str:
    """Return a stable role token while retaining the original role in output."""
    if not isinstance(role, str) or not role.strip():
        raise ValueError("Band role must be a non-empty string")
    token = role.strip().casefold().replace("-", "_").replace(" ", "_")
    aliases = {
        "cc_low": "CC_low",
        "cc_mid": "CC_mid",
        "cc_high": "CC_high",
        "cc_lower": "CC_low",
        "cc_middle": "CC_mid",
        "cc_upper": "CC_high",
        "low": "CC_low",
        "mid": "CC_mid",
        "high": "CC_high",
        "cn": "CN",
        "band_2176": "band_2176",
        "2176": "band_2176",
        "band2176": "band_2176",
        "band_2090": "band_2090",
        "2090": "band_2090",
        "band2090": "band_2090",
        "auxiliary": "auxiliary",
    }
    return aliases.get(token, role.strip())


@dataclass(frozen=True, slots=True)
class BandRole:
    """A confirmed component identity and its computational bounds."""

    role: str
    candidate_id: str
    bounds_cm1: tuple[float, float]
    confirmed_by: str
    center_mode: str = "linear"
    width_mode: str = "constant"
    origin: str = "automatic"
    rationale: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(self.confirmed_by, str) or not self.confirmed_by.strip():
            raise ValueError("confirmed_by must be a non-empty string")
        if not isinstance(self.origin, str) or not self.origin.strip():
            raise ValueError("origin must be a non-empty string")
        if not isinstance(self.rationale, str):
            raise TypeError("rationale must be a string")
        if self.origin.strip().casefold() == "manual" and not self.rationale.strip():
            raise ValueError("manual BandRole origin requires a non-empty rationale")
        bounds = _bounds(self.bounds_cm1, "bounds_cm1")
        if self.center_mode not in _CENTER_MODES:
            raise ValueError(f"center_mode must be one of {_CENTER_MODES}")
        if self.width_mode not in _WIDTH_MODES:
            raise ValueError(f"width_mode must be one of {_WIDTH_MODES}")
        object.__setattr__(self, "role", self.role.strip())
        object.__setattr__(self, "candidate_id", self.candidate_id.strip())
        object.__setattr__(self, "confirmed_by", self.confirmed_by.strip())
        object.__setattr__(self, "origin", self.origin.strip())
        object.__setattr__(self, "rationale", self.rationale.strip())
        object.__setattr__(self, "bounds_cm1", bounds)

    @property
    def role_id(self) -> str:
        return canonical_role(self.role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "candidate_id": self.candidate_id,
            "bounds_cm1": list(self.bounds_cm1),
            "confirmed_by": self.confirmed_by,
            "center_mode": self.center_mode,
            "width_mode": self.width_mode,
            "origin": self.origin,
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BandRole":
        if not isinstance(value, Mapping):
            raise TypeError("BandRole must be constructed from a mapping")
        allowed = {item.name for item in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown BandRole fields: {sorted(unknown)}")
        missing = {"role", "candidate_id", "bounds_cm1", "confirmed_by"} - set(value)
        if missing:
            raise ValueError(f"Missing BandRole fields: {sorted(missing)}")
        return cls(**dict(value))


@dataclass(frozen=True, slots=True)
class PotentialResponseSettings:
    """Validated settings for joint native-grid potential fitting."""

    bands: tuple[BandRole, ...]
    window_cm1: tuple[float, float] = (1700.0, 2400.0)
    cc_window_cm1: tuple[float, float] = (1900.0, 2080.0)
    models: tuple[str, ...] = _MODEL_IDS
    background: str = "spline"
    knot_spacing_cm1: float = 150.0
    baseline_penalty: float = 1.0
    noise_model: str = "ar1"
    starts: int = 3
    max_nfev: int = 1200
    seed: int = 1337
    noise_max_iterations: int = 5
    noise_tolerance: float = 1e-4
    u0: float | None = None
    reference_record_id: str | None = None
    review_input_sha256: str | None = None
    fwhm_bounds_cm1: tuple[float, float] = (2.0, 160.0)
    slope_bounds_cm1_per_v: tuple[float, float] = (-100.0, 100.0)
    curvature_bounds_cm1_per_v2: tuple[float, float] = (-100.0, 100.0)
    width_slope_bounds_per_v: tuple[float, float] = (-2.0, 2.0)
    q_bounds: tuple[float, float] = (-12.0, 12.0)
    eta: float = 0.5
    eta_bounds: tuple[float, float] = (0.0, 1.0)
    fit_eta: bool = True
    asymmetry: float = 0.0
    asymmetry_bounds: tuple[float, float] = (-0.95, 0.95)
    fit_asymmetry: bool = False
    minimum_points: int = 5

    def __post_init__(self) -> None:
        if isinstance(self.bands, (str, bytes)):
            raise TypeError("bands must be a tuple of BandRole values")
        bands = tuple(self.bands)
        if not bands or any(not isinstance(item, BandRole) for item in bands):
            raise TypeError("bands must be a non-empty tuple of BandRole values")
        candidate_ids = [item.candidate_id for item in bands]
        role_ids = [item.role_id for item in bands]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_id values must be unique")
        if len(set(role_ids)) != len(role_ids):
            raise ValueError("band role values must be unique")
        cc_roles = {
            item for item in role_ids if item in {"CC_low", "CC_mid", "CC_high"}
        }
        if cc_roles and cc_roles != {"CC_low", "CC_mid", "CC_high"}:
            raise ValueError("CC_low, CC_mid, and CC_high must be selected together")
        window = _bounds(self.window_cm1, "window_cm1")
        cc_window = _bounds(self.cc_window_cm1, "cc_window_cm1")
        if not (window[0] <= cc_window[0] < cc_window[1] <= window[1]):
            raise ValueError("cc_window_cm1 must be contained within window_cm1")
        for band in bands:
            if band.role_id in {"CC_low", "CC_mid", "CC_high"}:
                if band.center_mode != "linear" or band.width_mode != "constant":
                    raise ValueError(
                        "CC trajectory modes are controlled by R/S/RS/R_W/RS_W/E3; per-role center/width overrides are nuisance-only"
                    )
            if not (window[0] <= band.bounds_cm1[0] < band.bounds_cm1[1] <= window[1]):
                raise ValueError(f"{band.role}: bounds_cm1 must lie within window_cm1")
            if band.role_id in {"CC_low", "CC_mid", "CC_high"} and not (
                cc_window[0] <= band.bounds_cm1[0] < band.bounds_cm1[1] <= cc_window[1]
            ):
                raise ValueError(
                    f"{band.role}: CC bounds_cm1 must lie within cc_window_cm1"
                )
        models = tuple(self.models)
        if not models or any(
            not isinstance(item, str) or item not in _MODEL_IDS for item in models
        ):
            raise ValueError(f"models must contain only {_MODEL_IDS}")
        if len(set(models)) != len(models):
            raise ValueError("models must not contain duplicates")
        if self.background not in {"spline", "polynomial", "polynomial_cubic"}:
            raise ValueError(
                "background must be 'spline', 'polynomial', or 'polynomial_cubic'"
            )
        knot_spacing = _finite_number(self.knot_spacing_cm1, "knot_spacing_cm1")
        penalty = _finite_number(self.baseline_penalty, "baseline_penalty")
        if knot_spacing <= 0.0 or penalty < 0.0:
            raise ValueError(
                "knot_spacing_cm1 must be positive and baseline_penalty non-negative"
            )
        if self.noise_model not in {"white", "ar1"}:
            raise ValueError("noise_model must be 'white' or 'ar1'")
        for name in ("starts", "max_nfev", "noise_max_iterations", "minimum_points"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        tolerance = _finite_number(self.noise_tolerance, "noise_tolerance")
        if tolerance <= 0.0:
            raise ValueError("noise_tolerance must be positive")
        if self.u0 is not None:
            object.__setattr__(self, "u0", _finite_number(self.u0, "u0"))
        if self.reference_record_id is not None and (
            not isinstance(self.reference_record_id, str)
            or not self.reference_record_id.strip()
        ):
            raise ValueError("reference_record_id must be a non-empty string or None")
        if self.review_input_sha256 is not None:
            if (
                not isinstance(self.review_input_sha256, str)
                or len(self.review_input_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in self.review_input_sha256
                )
            ):
                raise ValueError(
                    "review_input_sha256 must be a lowercase SHA-256 digest or None"
                )
        object.__setattr__(self, "window_cm1", window)
        object.__setattr__(self, "cc_window_cm1", cc_window)
        object.__setattr__(self, "bands", bands)
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "knot_spacing_cm1", knot_spacing)
        object.__setattr__(self, "baseline_penalty", penalty)
        object.__setattr__(
            self,
            "fwhm_bounds_cm1",
            _bounds(self.fwhm_bounds_cm1, "fwhm_bounds_cm1", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "slope_bounds_cm1_per_v",
            _bounds(self.slope_bounds_cm1_per_v, "slope_bounds_cm1_per_v"),
        )
        object.__setattr__(
            self,
            "curvature_bounds_cm1_per_v2",
            _bounds(self.curvature_bounds_cm1_per_v2, "curvature_bounds_cm1_per_v2"),
        )
        object.__setattr__(
            self,
            "width_slope_bounds_per_v",
            _bounds(self.width_slope_bounds_per_v, "width_slope_bounds_per_v"),
        )
        object.__setattr__(self, "q_bounds", _bounds(self.q_bounds, "q_bounds"))
        eta_bounds = _bounds(self.eta_bounds, "eta_bounds")
        if eta_bounds[0] < 0.0 or eta_bounds[1] > 1.0:
            raise ValueError("eta_bounds must lie within [0, 1]")
        object.__setattr__(self, "eta_bounds", eta_bounds)
        if type(self.fit_eta) is not bool:
            raise TypeError("fit_eta must be a boolean")
        asym_bounds = _bounds(self.asymmetry_bounds, "asymmetry_bounds")
        if asym_bounds[0] < -0.95 or asym_bounds[1] > 0.95:
            raise ValueError("asymmetry_bounds must lie within [-0.95, 0.95]")
        object.__setattr__(self, "asymmetry_bounds", asym_bounds)
        eta = _finite_number(self.eta, "eta")
        asymmetry = _finite_number(self.asymmetry, "asymmetry")
        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta must lie in [0, 1]")
        if not asym_bounds[0] <= asymmetry <= asym_bounds[1]:
            raise ValueError("asymmetry must lie within asymmetry_bounds")
        if type(self.fit_asymmetry) is not bool:
            raise TypeError("fit_asymmetry must be a boolean")
        if not eta_bounds[0] <= eta <= eta_bounds[1]:
            raise ValueError("eta must lie within eta_bounds")
        object.__setattr__(self, "eta", eta)
        object.__setattr__(self, "asymmetry", asymmetry)
        object.__setattr__(self, "noise_tolerance", tolerance)
        if self.reference_record_id is not None:
            object.__setattr__(
                self, "reference_record_id", self.reference_record_id.strip()
            )

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "bands": [item.to_dict() for item in self.bands],
                "window_cm1": self.window_cm1,
                "cc_window_cm1": self.cc_window_cm1,
                "models": self.models,
                "background": self.background,
                "knot_spacing_cm1": self.knot_spacing_cm1,
                "baseline_penalty": self.baseline_penalty,
                "noise_model": self.noise_model,
                "starts": self.starts,
                "max_nfev": self.max_nfev,
                "seed": self.seed,
                "noise_max_iterations": self.noise_max_iterations,
                "noise_tolerance": self.noise_tolerance,
                "u0": self.u0,
                "reference_record_id": self.reference_record_id,
                "review_input_sha256": self.review_input_sha256,
                "fwhm_bounds_cm1": self.fwhm_bounds_cm1,
                "slope_bounds_cm1_per_v": self.slope_bounds_cm1_per_v,
                "curvature_bounds_cm1_per_v2": self.curvature_bounds_cm1_per_v2,
                "width_slope_bounds_per_v": self.width_slope_bounds_per_v,
                "q_bounds": self.q_bounds,
                "eta": self.eta,
                "eta_bounds": self.eta_bounds,
                "fit_eta": self.fit_eta,
                "asymmetry": self.asymmetry,
                "asymmetry_bounds": self.asymmetry_bounds,
                "fit_asymmetry": self.fit_asymmetry,
                "minimum_points": self.minimum_points,
            }
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PotentialResponseSettings":
        if not isinstance(value, Mapping):
            raise TypeError(
                "PotentialResponseSettings must be constructed from a mapping"
            )
        allowed = {item.name for item in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(
                f"Unknown PotentialResponseSettings fields: {sorted(unknown)}"
            )
        if "bands" not in value:
            raise ValueError("PotentialResponseSettings requires bands")
        raw = dict(value)
        raw["bands"] = tuple(
            item if isinstance(item, BandRole) else BandRole.from_dict(item)
            for item in raw["bands"]
        )
        for name in (
            "window_cm1",
            "cc_window_cm1",
            "models",
            "fwhm_bounds_cm1",
            "slope_bounds_cm1_per_v",
            "curvature_bounds_cm1_per_v2",
            "width_slope_bounds_per_v",
            "q_bounds",
            "asymmetry_bounds",
        ):
            if name in raw and isinstance(raw[name], list):
                raw[name] = tuple(raw[name])
        if "models" in raw:
            raw["models"] = tuple(raw["models"])
        return cls(**raw)

    @property
    def settings_hash(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True, init=False)
class PotentialResponseResult:
    """One immutable canonical snapshot; every public payload is detached."""

    _canonical: str = field(repr=False)

    def __init__(self, payload: Mapping[str, Any]) -> None:
        if not isinstance(payload, Mapping):
            raise TypeError("PotentialResponseResult requires a mapping payload")
        object.__setattr__(
            self,
            "_canonical",
            canonical_json_bytes(_json_safe(payload)).decode("utf-8"),
        )

    @property
    def payload(self) -> dict[str, Any]:
        return self.to_payload()

    @property
    def canonical_json(self) -> str:
        return self._canonical

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(json.loads(self._canonical))

    def to_payload(self) -> dict[str, Any]:
        return json.loads(self._canonical)


__all__ = [
    "BandRole",
    "PotentialResponseSettings",
    "PotentialResponseResult",
    "canonical_role",
]
