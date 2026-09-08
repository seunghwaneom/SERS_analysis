"""Recover frozen acquisition and numerical settings from diagnostic evidence."""
from __future__ import annotations

import math
from .config import AnalysisConfig, acquisition_profile_sha256
from .nir_publication_archive_types import PublicationArchiveError, PublicationArchiveFitRequest
from .nir_publication_protocol_fields import array, integer, mapping, required, text
from .nir_publication_types import JsonObject, JsonValue
from .scenarios import _profile_from_dict
from .types import AcquisitionProfile


def _number(value: JsonValue, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublicationArchiveError(
            "invalid_diagnostic",
            f"{field} must be numeric.",
        )
    result = float(value)
    if not math.isfinite(result):
        raise PublicationArchiveError(
            "invalid_diagnostic",
            f"{field} must be finite.",
        )
    return result


def _boolean(value: JsonValue, field: str) -> bool:
    if not isinstance(value, bool):
        raise PublicationArchiveError(
            "invalid_diagnostic",
            f"{field} must be boolean.",
        )
    return value


def _profile_from_fit_evidence(
    rows: tuple[JsonObject, ...],
    expected_sha256: str,
) -> AcquisitionProfile:
    profile_value: JsonValue | None = None
    for record_index, row in enumerate(rows):
        fits = array(
            required(row, "fits", f"records.items[{record_index}]"),
            f"records.items[{record_index}].fits",
        )
        for fit_index, fit_value in enumerate(fits):
            fit = mapping(
                fit_value,
                f"records.items[{record_index}].fits[{fit_index}]",
            )
            provenance = mapping(
                required(fit, "profile_provenance", "diagnostic fit"),
                "diagnostic fit.profile_provenance",
            )
            evidence_sha256 = text(
                required(provenance, "profile_sha256", "profile provenance"),
                "profile provenance.profile_sha256",
            )
            if evidence_sha256 != expected_sha256:
                raise PublicationArchiveError(
                    "diagnostic_configuration_mismatch",
                    "Fit profile evidence differs from the diagnostic configuration.",
                )
            if profile_value is None:
                profile_value = required(
                    provenance,
                    "profile",
                    "profile provenance",
                )
    if profile_value is None:
        raise PublicationArchiveError(
            "invalid_diagnostic",
            "No fit carries the frozen acquisition profile.",
        )
    try:
        profile = _profile_from_dict(profile_value)
    except (TypeError, ValueError) as exc:
        raise PublicationArchiveError(
            "invalid_diagnostic",
            f"Frozen acquisition profile is invalid: {exc}",
        ) from exc
    if acquisition_profile_sha256(profile) != expected_sha256:
        raise PublicationArchiveError(
            "diagnostic_configuration_mismatch",
            "Frozen acquisition profile content does not match profile_sha256.",
        )
    return profile


def _analysis_config(
    request: PublicationArchiveFitRequest,
    configuration: JsonObject,
    profile: AcquisitionProfile,
) -> AnalysisConfig:
    despike = mapping(
        required(configuration, "despike", "configuration"),
        "configuration.despike",
    )
    fitting = mapping(
        required(configuration, "fitting", "configuration"),
        "configuration.fitting",
    )
    return AnalysisConfig(
        base_dir=str(request.source_root.expanduser().resolve()),
        acquisition_profile=profile,
        acquisition_profile_sha256=text(
            required(configuration, "profile_sha256", "configuration"),
            "configuration.profile_sha256",
        ),
        profile_source_kind=text(
            required(configuration, "profile_source_kind", "configuration"),
            "configuration.profile_source_kind",
        ),
        profile_base_id=text(
            required(configuration, "profile_base_id", "configuration"),
            "configuration.profile_base_id",
        ),
        assessment_fit_attempts=integer(
            required(fitting, "assessment_fit_attempts", "configuration.fitting"),
            "configuration.fitting.assessment_fit_attempts",
        ),
        assessment_fit_maxfev=integer(
            required(fitting, "assessment_fit_maxfev", "configuration.fitting"),
            "configuration.fitting.assessment_fit_maxfev",
        ),
        assessment_fit_tolerance=_number(
            required(
                fitting,
                "assessment_fit_tolerance",
                "configuration.fitting",
            ),
            "configuration.fitting.assessment_fit_tolerance",
        ),
        fit_attempts=integer(
            required(fitting, "fit_attempts", "configuration.fitting"),
            "configuration.fitting.fit_attempts",
        ),
        fit_maxfev=integer(
            required(fitting, "fit_maxfev", "configuration.fitting"),
            "configuration.fitting.fit_maxfev",
        ),
        random_seed=integer(
            required(fitting, "random_seed", "configuration.fitting"),
            "configuration.fitting.random_seed",
        ),
        spectrum_normalization=text(
            required(configuration, "normalization", "configuration"),
            "configuration.normalization",
        ),
        despike_enabled=_boolean(
            required(despike, "enabled", "configuration.despike"),
            "configuration.despike.enabled",
        ),
        despike_threshold=_number(
            required(despike, "threshold", "configuration.despike"),
            "configuration.despike.threshold",
        ),
        despike_max_passes=integer(
            required(despike, "max_passes", "configuration.despike"),
            "configuration.despike.max_passes",
        ),
        despike_max_width_cm1=_number(
            required(despike, "max_width_cm1", "configuration.despike"),
            "configuration.despike.max_width_cm1",
        ),
        verbose=False,
    )
