"""Closed registry of reviewed uncertainty source tokens (SPEC-UPDATE-001).

Every typed uncertainty label on a reviewed A or C row is a lookup in this one
frozen registry.  Nothing is inferred from field names, no statistic is
computed here, and no normal or Student-t critical value is applied: values
are copies of stored results, and a confidence level is accepted only for a
stored interval.  Standard errors and standard deviations never carry a
confidence level, interval endpoints, or a display scale factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Literal

REVIEWED_UNCERTAINTY_REGISTRY_VERSION = "sers-reviewed-uncertainty-registry/v1"

UncertaintyKind = Literal[
    "standard_error",
    "standard_deviation",
    "confidence_interval",
    "unavailable",
    "not_applicable",
]
UNCERTAINTY_KINDS = frozenset(
    {
        "standard_error",
        "standard_deviation",
        "confidence_interval",
        "unavailable",
        "not_applicable",
    }
)
UNCERTAINTY_STATUSES = frozenset({"available", "unavailable", "not_applicable"})
_SCALAR_KINDS = frozenset({"standard_error", "standard_deviation"})

# Reason for a C SPOT-summary SD/SEM that is null because no SPOT was used.
REASON_NO_USED_SPOTS = "no_used_spots"
# Reason for reviewed C family observables that carry no stored uncertainty.
REASON_NO_STORED_UNCERTAINTY = "no_stored_uncertainty_for_observable"
# SPOT-summary scope-binding tokens.  The producer never verifies that source
# SPOTs are physically independent, so the reviewed row states it explicitly.
SPOT_INDEPENDENCE_NOT_ESTABLISHED = "not_established_by_producer"
# Stratum rule used to bind summaries: every present identity value is
# stringified with ``str()`` (so a stored null becomes "None") and a missing
# field becomes "unknown", exactly as potential_response_observables does.
SPOT_STRATUM_RULE = "producer_str_identity_missing_as_unknown"


@dataclass(frozen=True, slots=True)
class UncertaintySource:
    """Registered meaning of one stored uncertainty source."""

    kind: str
    method: str | None
    scope: str | None
    shape: Literal["scalar", "interval", "none", "not_applicable"]
    fixed_reason: str | None = None


REVIEWED_UNCERTAINTY_SOURCES: MappingProxyType[str, UncertaintySource] = (
    MappingProxyType(
        {
            # C: stored SPOT-summary statistics over source-SPOT means.
            "c.spot_summary.sd_ddof1": UncertaintySource(
                "standard_deviation", "sample_sd_ddof1", "between_source_spot", "scalar"
            ),
            "c.spot_summary.sem": UncertaintySource(
                "standard_error", "sample_sem_ddof1", "between_source_spot", "scalar"
            ),
            "c.spot_summary.t_ci": UncertaintySource(
                "confidence_interval",
                "student_t_interval",
                "between_source_spot",
                "interval",
            ),
            # C: reviewed family observables have no stored uncertainty.
            "c.family_observable": UncertaintySource(
                "unavailable", None, None, "none", REASON_NO_STORED_UNCERTAINTY
            ),
            # A: 1 SE conditional on the local fit model.
            "a.fit_parameter_se": UncertaintySource(
                "standard_error",
                "conditional_fit_covariance_diagonal_se",
                "conditional_local",
                "scalar",
            ),
            "a.propagated_quantity_se": UncertaintySource(
                "standard_error",
                "conditional_fit_covariance_jacobian_propagation",
                "conditional_local",
                "scalar",
            ),
            "a.curve_point": UncertaintySource(
                "not_applicable", None, None, "not_applicable"
            ),
        }
    )
)

# A reviewed row series -> registered source.
A_SERIES_SOURCES: MappingProxyType[str, str] = MappingProxyType(
    {
        "center_cm1": "a.fit_parameter_se",
        "height": "a.fit_parameter_se",
        "area": "a.propagated_quantity_se",
        "fwhm_cm1": "a.propagated_quantity_se",
        "observed": "a.curve_point",
        "model": "a.curve_point",
        "residual": "a.curve_point",
        "component": "a.curve_point",
    }
)
A_UNCERTAINTY_STATUSES = frozenset(
    {"conditional_local_1se", "unavailable", "not_applicable"}
)


@dataclass(frozen=True, slots=True)
class TypedUncertainty:
    """One validated typed uncertainty; invariants hold for every instance."""

    source: str
    method: str | None
    kind: str
    scope: str | None
    confidence_level: float | None
    scale_factor: float | None
    value: float | None
    lower: float | None
    upper: float | None
    status: str
    reason: str | None

    def __post_init__(self) -> None:
        registered = REVIEWED_UNCERTAINTY_SOURCES.get(self.source)
        if registered is None:
            raise ValueError(
                f"Unregistered reviewed uncertainty source: {self.source!r}."
            )
        if (self.method, self.scope) != (registered.method, registered.scope):
            raise ValueError(
                "Reviewed uncertainty method/scope differ from the registry."
            )
        if (
            self.kind not in UNCERTAINTY_KINDS
            or self.status not in UNCERTAINTY_STATUSES
        ):
            raise ValueError("Reviewed uncertainty kind or status is unsupported.")
        allowed_kinds = {
            "scalar": {registered.kind, "unavailable"},
            "interval": {registered.kind, "unavailable"},
            "none": {"unavailable"},
            "not_applicable": {"not_applicable"},
        }[registered.shape]
        if self.kind not in allowed_kinds:
            raise ValueError("Reviewed uncertainty kind differs from its registered source.")
        if self.scale_factor is not None:
            raise ValueError("Reviewed stored-value rows never carry a scale factor.")
        for name in ("confidence_level", "value", "lower", "upper"):
            _require_optional_finite(getattr(self, name), name)
        if self.kind in _SCALAR_KINDS:
            if (
                self.value is None
                or self.status != "available"
                or self.reason is not None
            ):
                raise ValueError("A stored SE/SD requires a value and no reason.")
            if (self.confidence_level, self.lower, self.upper) != (None, None, None):
                raise ValueError(
                    "SE/SD rows never carry a confidence level or endpoints."
                )
        elif self.kind == "confidence_interval":
            if (
                self.lower is None
                or self.upper is None
                or self.confidence_level is None
            ):
                raise ValueError(
                    "A stored interval requires endpoints and its stored level."
                )
            if (
                self.value is not None
                or self.status != "available"
                or self.reason is not None
            ):
                raise ValueError("A stored interval carries endpoints only.")
            if not 0.0 < self.confidence_level < 1.0 or self.lower > self.upper:
                raise ValueError(
                    "A stored interval has an invalid level or endpoint order."
                )
        else:
            if (self.confidence_level, self.value, self.lower, self.upper) != (
                None,
                None,
                None,
                None,
            ):
                raise ValueError(
                    "Unavailable or inapplicable uncertainty has no numbers."
                )
            if self.kind == "unavailable":
                if self.status != "unavailable" or not _nonblank(self.reason):
                    raise ValueError(
                        "Unavailable uncertainty requires a stored reason."
                    )
            elif self.status != "not_applicable" or self.reason is not None:
                raise ValueError("Inapplicable uncertainty has no status reason.")


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_optional_finite(value: object, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Reviewed uncertainty {name} must be a finite number or null."
        )
    if not math.isfinite(value):
        raise ValueError(f"Reviewed uncertainty {name} must be finite.")


def _number(value: object, name: str) -> float | None:
    _require_optional_finite(value, name)
    return None if value is None else float(value)


def typed_uncertainty(
    source: str,
    *,
    value: object = None,
    lower: object = None,
    upper: object = None,
    confidence_level: object = None,
    reason: str | None = None,
) -> TypedUncertainty:
    """Label one stored uncertainty value through the registry.

    Presence is tested with ``is None`` only, so a stored ``0.0`` stays a
    zero-valued SE/SD and a zero-width interval stays an interval.
    """

    registered = REVIEWED_UNCERTAINTY_SOURCES.get(source)
    if registered is None:
        raise ValueError(f"Unregistered reviewed uncertainty source: {source!r}.")
    value_n = _number(value, "value")
    lower_n = _number(lower, "lower")
    upper_n = _number(upper, "upper")
    level_n = _number(confidence_level, "confidence_level")

    def build(
        kind: str,
        status: str,
        *,
        value: float | None = None,
        lower: float | None = None,
        upper: float | None = None,
        confidence_level: float | None = None,
        reason: str | None = None,
    ) -> TypedUncertainty:
        return TypedUncertainty(
            source=source,
            method=registered.method,
            kind=kind,
            scope=registered.scope,
            confidence_level=confidence_level,
            scale_factor=None,
            value=value,
            lower=lower,
            upper=upper,
            status=status,
            reason=reason,
        )

    if registered.shape == "not_applicable":
        if any(
            item is not None for item in (value_n, lower_n, upper_n, level_n, reason)
        ):
            raise ValueError("Inapplicable uncertainty accepts no values or reason.")
        return build("not_applicable", "not_applicable")
    if registered.shape == "none":
        if any(item is not None for item in (value_n, lower_n, upper_n, level_n)):
            raise ValueError(f"Source {source!r} has no stored uncertainty value.")
        if reason is not None and reason != registered.fixed_reason:
            raise ValueError(f"Source {source!r} has a fixed unavailable reason.")
        return build("unavailable", "unavailable", reason=registered.fixed_reason)
    if registered.shape == "scalar":
        if any(item is not None for item in (lower_n, upper_n, level_n)):
            raise ValueError(
                "SE/SD sources never carry a confidence level or endpoints."
            )
        if value_n is not None:
            if reason is not None:
                raise ValueError("A stored SE/SD value has no unavailable reason.")
            if value_n < 0.0:
                raise ValueError("A stored SE/SD value cannot be negative.")
            return build(registered.kind, "available", value=value_n)
        if not _nonblank(reason):
            raise ValueError("A missing SE/SD requires a stored reason.")
        return build("unavailable", "unavailable", reason=reason)
    # Interval source.
    if value_n is not None:
        raise ValueError("A stored interval has no scalar uncertainty value.")
    if lower_n is None and upper_n is None:
        # The requested level of an unavailable interval is not a claim.
        if not _nonblank(reason):
            raise ValueError("An unavailable interval requires a stored reason.")
        return build("unavailable", "unavailable", reason=reason)
    if lower_n is None or upper_n is None:
        raise ValueError("A stored interval requires both endpoints.")
    if reason is not None:
        raise ValueError("An available interval has no unavailable reason.")
    if level_n is None:
        raise ValueError("A stored interval requires its stored confidence level.")
    return build(
        registered.kind,
        "available",
        lower=lower_n,
        upper=upper_n,
        confidence_level=level_n,
    )


def a_row_uncertainty(
    series: str,
    uncertainty_status: str,
    standard_error: float | None,
    unavailable_reason: str | None,
) -> TypedUncertainty:
    """Type one reviewed A row from its series and legacy uncertainty status."""

    source = A_SERIES_SOURCES.get(series)
    if source is None:
        raise ValueError(
            f"Reviewed A row series {series!r} has no registered uncertainty."
        )
    if uncertainty_status not in A_UNCERTAINTY_STATUSES:
        raise ValueError(
            f"Reviewed A uncertainty_status {uncertainty_status!r} is not registered."
        )
    shape = REVIEWED_UNCERTAINTY_SOURCES[source].shape
    if uncertainty_status == "not_applicable":
        if shape != "not_applicable":
            raise ValueError(f"Reviewed A series {series!r} is not a curve point.")
        if standard_error is not None or unavailable_reason is not None:
            raise ValueError("Reviewed A curve points carry no uncertainty.")
        return typed_uncertainty(source)
    if shape != "scalar":
        raise ValueError(f"Reviewed A curve series {series!r} has no standard error.")
    if uncertainty_status == "conditional_local_1se":
        if standard_error is None or unavailable_reason is not None:
            raise ValueError("Reviewed A 1 SE rows require a stored SE and no reason.")
        return typed_uncertainty(source, value=standard_error)
    if standard_error is not None:
        raise ValueError("Reviewed A unavailable rows cannot carry a standard error.")
    return typed_uncertainty(source, reason=unavailable_reason)
