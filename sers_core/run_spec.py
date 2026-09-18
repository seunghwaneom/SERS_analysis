"""Immutable, UI-independent inputs for one SERS analysis execution.

This module is deliberately a boundary: it normalizes and validates explicit
active inputs, then translates them only toward the legacy runner/config APIs.
It does not choose profiles or defaults, access the filesystem, or run science.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from .types import AcquisitionProfile, AcquisitionProfileSourceKind


_MODALITY_ALIASES = {
    "nir": "nir",
    "sers": "nir",
    "raman": "nir",
    "uvvis": "uvvis",
    "uvvisible": "uvvis",
    "uvvisspectra": "uvvis",
    "uv": "uvvis",
}
_NORMALIZATIONS = frozenset(("none", "minmax", "background_match"))
_PLOT_SCOPES = frozenset(("dashboard", "core", "extended", "none"))
_SPEED_PROFILES = frozenset(("accurate", "balanced", "fast"))


@dataclass(frozen=True, slots=True)
class UVVisRunInputs:
    source_paths: tuple[str, ...] | list[str]
    wavelength_range: tuple[float, float] | list[float]
    normalize: bool
    plot_scope: str


@dataclass(frozen=True, slots=True)
class UVVisRunSpec:
    source_paths: tuple[str, ...]
    wavelength_range: tuple[float, float]
    normalize: bool
    plot_scope: Literal["dashboard", "core", "extended", "none"]
    analysis_type: Literal["uvvis"] = "uvvis"

    @property
    def modality(self) -> Literal["uvvis"]:
        return self.analysis_type


@dataclass(frozen=True, slots=True)
class FieldError:
    field: str
    message: str


class RunSpecValidationError(ValueError):
    """Validation failure with field errors in deterministic field order."""

    def __init__(self, errors: tuple[FieldError, ...] | list[FieldError]) -> None:
        grouped: dict[str, list[str]] = {}
        for error in errors:
            grouped.setdefault(error.field, []).append(error.message)
        self.field_errors: dict[str, tuple[str, ...]] = {
            field: tuple(messages) for field, messages in grouped.items()
        }
        super().__init__(
            "; ".join(
                f"{field}: {message}"
                for field, messages in self.field_errors.items()
                for message in messages
            )
        )


def _canonical_text(value: Any) -> str:
    return str(value).strip().lower().replace("-", "").replace("_", "").replace("/", "")


def normalize_analysis_modality(value: str | None) -> Literal["nir", "uvvis"]:
    normalized = _MODALITY_ALIASES.get(_canonical_text(value or "nir"))
    if normalized is None:
        raise ValueError("analysis modality must be 'nir' or 'uvvis'.")
    return normalized  # type: ignore[return-value]


def _sources(value: Any, errors: list[FieldError]) -> tuple[str, ...]:
    if isinstance(value, str):
        errors.append(FieldError("source_paths", "must be an ordered collection of paths."))
        return ()
    try:
        candidates = tuple(value)
    except TypeError:
        errors.append(FieldError("source_paths", "must be an ordered collection of paths."))
        return ()
    ordered: list[str] = []
    seen: set[str] = set()
    for source in candidates:
        if not isinstance(source, str) or not source.strip():
            errors.append(FieldError("source_paths", "must not contain empty paths."))
            continue
        normalized = source.strip()
        key = normalized.casefold()
        if key not in seen:
            seen.add(key)
            ordered.append(normalized)
    if not ordered and not any(error.field == "source_paths" for error in errors):
        errors.append(FieldError("source_paths", "must not be empty."))
    return tuple(ordered)


def _finite_number(field: str, value: Any, errors: list[FieldError]) -> float | None:
    if isinstance(value, bool):
        errors.append(FieldError(field, "must be a finite number."))
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        errors.append(FieldError(field, "must be a finite number."))
        return None
    if not math.isfinite(number):
        errors.append(FieldError(field, "must be finite."))
        return None
    return number


def _range(field: str, value: Any, errors: list[FieldError]) -> tuple[float, float] | None:
    if isinstance(value, (str, bytes)):
        errors.append(FieldError(field, "must contain exactly two finite values."))
        return None
    try:
        start, end = value
    except (TypeError, ValueError):
        errors.append(FieldError(field, "must contain exactly two finite values."))
        return None
    start_number = _finite_number(field, start, errors)
    end_number = _finite_number(field, end, errors)
    if start_number is None or end_number is None:
        return None
    if start_number >= end_number:
        errors.append(FieldError(field, "must be ordered with start < end."))
        return None
    return (start_number, end_number)


def _positive(field: str, value: Any, errors: list[FieldError], *, integer: bool = False) -> int | float | None:
    number = _finite_number(field, value, errors)
    if number is None:
        return None
    if integer and not number.is_integer():
        errors.append(FieldError(field, "must be a positive integer."))
        return None
    if number <= 0:
        errors.append(FieldError(field, "must be positive."))
        return None
    return int(number) if integer else number

def _nonnegative_integer(
    field: str,
    value: Any,
    errors: list[FieldError],
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        errors.append(FieldError(field, "must be a non-negative integer."))
        return None
    return value


def _enum(field: str, value: Any, allowed: frozenset[str], errors: list[FieldError]) -> str | None:
    normalized = str(value).strip().lower()
    if normalized not in allowed:
        errors.append(FieldError(field, f"must be one of: {'/'.join(sorted(allowed))}."))
        return None
    return normalized


def _bool(field: str, value: Any, errors: list[FieldError]) -> bool | None:
    if not isinstance(value, bool):
        errors.append(FieldError(field, "must be bool."))
        return None
    return value


def _build_uvvis(inputs: UVVisRunInputs) -> UVVisRunSpec:
    errors: list[FieldError] = []
    source_paths = _sources(inputs.source_paths, errors)
    wavelength_range = _range("wavelength_range", inputs.wavelength_range, errors)
    normalize = _bool("normalize", inputs.normalize, errors)
    plot_scope = _enum("plot_scope", inputs.plot_scope, _PLOT_SCOPES, errors)
    if errors:
        raise RunSpecValidationError(errors)
    return UVVisRunSpec(source_paths, wavelength_range, normalize, plot_scope)


def build_run_spec(modality: str | None, inputs: NIRRunInputs | UVVisRunInputs) -> RunSpec:
    """Build one normalized spec, parsing only the selected modality's inputs."""
    normalized_modality = normalize_analysis_modality(modality)
    if normalized_modality == "nir":
        if not isinstance(inputs, NIRRunInputs):
            raise TypeError("NIR modality requires NIRRunInputs.")
        return _build_nir(inputs)
    if not isinstance(inputs, UVVisRunInputs):
        raise TypeError("UV/Vis modality requires UVVisRunInputs.")
    return _build_uvvis(inputs)


def summarize_active_settings(spec: RunSpec, *, setting_source: str | None = None) -> dict[str, Any]:
    """Return display-ready active settings without reconstructing mutable defaults."""
    summary: dict[str, Any] = {
        "analysis_type": spec.analysis_type,
        "modality": spec.modality,
        "source_paths": spec.source_paths,
        "source_count": len(spec.source_paths),
    }
    if setting_source is not None:
        summary["setting_source"] = setting_source
    if isinstance(spec, NIRRunSpec):
        summary.update({
            "profile_id": spec.profile_id,
            "profile_sha256": spec.acquisition_profile_sha256,
            "profile_source_kind": spec.profile_source_kind,
            "profile_base_id": spec.profile_base_id,
            "speed_profile": spec.speed_profile,
            "fit_maxfev": spec.fit_maxfev,
            "fit_attempts": spec.fit_attempts,
            "refinement_iterations": spec.refinement_iterations,
            "random_seed": spec.random_seed,
            "normalization": spec.normalization,
            "io_workers": spec.io_workers,
            "plot_scope": spec.plot_scope,
            "despike_enabled": spec.despike_enabled,
            "despike_threshold": spec.despike_threshold,
            "despike_max_passes": spec.despike_max_passes,
            "despike_max_width_cm1": spec.despike_max_width_cm1,
            "endpoint_leveling_enabled": spec.endpoint_leveling_enabled,
            "endpoint_leveling_fraction": spec.endpoint_leveling_fraction,
        })
    else:
        summary.update({
            "wavelength_range": spec.wavelength_range,
            "normalize": spec.normalize,
            "plot_scope": spec.plot_scope,
        })
    return summary


@dataclass(frozen=True, slots=True)
class NIRRunInputs:
    source_paths: tuple[str, ...] | list[str]
    profile_id: str
    acquisition_profile: AcquisitionProfile | None
    profile_source_kind: AcquisitionProfileSourceKind = "built_in"
    profile_base_id: str | None = None
    speed_profile: str = "balanced"
    fit_maxfev: int = 6000
    fit_attempts: int = 6
    refinement_iterations: int = 3
    random_seed: int = 0
    normalization: str = "none"
    io_workers: int = 1
    plot_scope: str = "core"
    despike_enabled: bool = True
    despike_threshold: float = 8.0
    despike_max_passes: int = 3
    despike_max_width_cm1: float = 2.0
    endpoint_leveling_enabled: bool = True
    endpoint_leveling_fraction: float = 0.02


@dataclass(frozen=True, slots=True)
class NIRRunSpec:
    source_paths: tuple[str, ...]
    profile_id: str
    acquisition_profile: AcquisitionProfile
    acquisition_profile_sha256: str
    profile_source_kind: AcquisitionProfileSourceKind
    profile_base_id: str
    speed_profile: Literal["accurate", "balanced", "fast"]
    fit_maxfev: int
    fit_attempts: int
    refinement_iterations: int
    random_seed: int
    normalization: Literal["none", "minmax", "background_match"]
    io_workers: int
    plot_scope: Literal["dashboard", "core", "extended", "none"]
    despike_enabled: bool = True
    despike_threshold: float = 8.0
    despike_max_passes: int = 3
    despike_max_width_cm1: float = 2.0
    endpoint_leveling_enabled: bool = True
    endpoint_leveling_fraction: float = 0.02
    analysis_type: Literal["nir"] = "nir"

    @property
    def modality(self) -> Literal["nir"]:
        return self.analysis_type


RunSpec: TypeAlias = NIRRunSpec | UVVisRunSpec


def _build_nir(inputs: NIRRunInputs) -> NIRRunSpec:
    from .config import acquisition_profile_sha256, validate_acquisition_profile

    errors: list[FieldError] = []
    source_paths = _sources(inputs.source_paths, errors)
    profile_id = str(inputs.profile_id).strip()
    if not profile_id:
        errors.append(FieldError("profile_id", "must be a non-empty string"))

    profile = inputs.acquisition_profile
    if profile is None:
        errors.append(FieldError("acquisition_profile", "missing_acquisition_profile"))
    else:
        if profile.profile_id != profile_id:
            errors.append(
                FieldError(
                    "profile_id",
                    "must match the embedded acquisition profile snapshot",
                )
            )
        try:
            validate_acquisition_profile(profile)
        except ValueError as exc:
            errors.append(FieldError("acquisition_profile", str(exc)))

    profile_source_kind = _enum(
        "profile_source_kind",
        inputs.profile_source_kind,
        frozenset(("built_in", "file", "workspace", "cli_override", "ui_override")),
        errors,
    )
    profile_base_id = (
        str(inputs.profile_base_id).strip()
        if inputs.profile_base_id is not None
        else profile_id.split("@", 1)[0]
    )
    if not profile_base_id:
        errors.append(FieldError("profile_base_id", "must be a non-empty string"))
    speed_profile = _enum(
        "speed_profile", inputs.speed_profile, _SPEED_PROFILES, errors
    )
    fit_maxfev = _positive(
        "fit_maxfev",
        inputs.fit_maxfev,
        errors,
        integer=True,
    )
    fit_attempts = _positive(
        "fit_attempts", inputs.fit_attempts, errors, integer=True
    )
    refinement_iterations = _positive(
        "refinement_iterations",
        inputs.refinement_iterations,
        errors,
        integer=True,
    )
    random_seed = _nonnegative_integer(
        "random_seed",
        inputs.random_seed,
        errors,
    )
    normalization = _enum(
        "normalization", inputs.normalization, _NORMALIZATIONS, errors
    )
    io_workers = _positive("io_workers", inputs.io_workers, errors, integer=True)
    plot_scope = _enum("plot_scope", inputs.plot_scope, _PLOT_SCOPES, errors)
    despike_enabled = _bool("despike_enabled", inputs.despike_enabled, errors)
    despike_threshold = _positive(
        "despike_threshold", inputs.despike_threshold, errors
    )
    despike_max_passes = _positive(
        "despike_max_passes",
        inputs.despike_max_passes,
        errors,
        integer=True,
    )
    despike_max_width_cm1 = _positive(
        "despike_max_width_cm1",
        inputs.despike_max_width_cm1,
        errors,
    )
    endpoint_leveling_enabled = _bool(
        "endpoint_leveling_enabled", inputs.endpoint_leveling_enabled, errors
    )
    endpoint_leveling_fraction = _positive(
        "endpoint_leveling_fraction", inputs.endpoint_leveling_fraction, errors
    )
    if endpoint_leveling_fraction is not None and endpoint_leveling_fraction > 0.25:
        errors.append(FieldError("endpoint_leveling_fraction", "must be at most 0.25."))
    if errors:
        raise RunSpecValidationError(errors)
    assert profile is not None
    return NIRRunSpec(
        source_paths=source_paths,
        profile_id=profile_id,
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind=profile_source_kind,
        profile_base_id=profile_base_id,
        speed_profile=speed_profile,
        fit_maxfev=fit_maxfev,
        fit_attempts=fit_attempts,
        refinement_iterations=refinement_iterations,
        random_seed=random_seed,
        normalization=normalization,
        io_workers=io_workers,
        plot_scope=plot_scope,
        despike_enabled=despike_enabled,
        despike_threshold=despike_threshold,
        despike_max_passes=despike_max_passes,
        despike_max_width_cm1=despike_max_width_cm1,
        endpoint_leveling_enabled=endpoint_leveling_enabled,
        endpoint_leveling_fraction=endpoint_leveling_fraction,
    )


def nir_run_spec_to_analysis_config(
    spec: NIRRunSpec,
    *,
    base_dir: str | None = None,
) -> Any:
    from .config import AnalysisConfig

    if base_dir is None and len(spec.source_paths) != 1:
        raise RunSpecValidationError([
            FieldError("source_paths", f"An explicit base_dir is required for {len(spec.source_paths)} sources.")
        ])
    return AnalysisConfig(
        base_dir=base_dir if base_dir is not None else spec.source_paths[0],
        acquisition_profile=spec.acquisition_profile,
        acquisition_profile_sha256=spec.acquisition_profile_sha256,
        profile_source_kind=spec.profile_source_kind,
        profile_base_id=spec.profile_base_id,
        fit_maxfev=spec.fit_maxfev,
        fit_attempts=spec.fit_attempts,
        refinement_iterations=spec.refinement_iterations,
        random_seed=spec.random_seed,
        spectrum_normalization=spec.normalization,
        io_workers=spec.io_workers,
        plot_scope="core" if spec.plot_scope == "none" else spec.plot_scope,
        despike_enabled=spec.despike_enabled,
        despike_threshold=spec.despike_threshold,
        despike_max_passes=spec.despike_max_passes,
        despike_max_width_cm1=spec.despike_max_width_cm1,
        endpoint_leveling_enabled=spec.endpoint_leveling_enabled,
        endpoint_leveling_fraction=spec.endpoint_leveling_fraction,
    )
