"""Scientific meaning attached explicitly to a produced slope result.

An absent contract on an older result remains unspecified.  Constructing this
contract never creates an uncertainty estimate or validates a scientific claim.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping


SLOPE_UNITS = "cm^-1 V^-1"
CONDITIONAL_INTERVAL_TYPE = "local-linear correlated-covariance 95% interval"
CONDITIONAL_GLS_PRODUCER = "correlated_center_covariance_gls/v1"
CONDITIONAL_AGGREGATE_PRODUCER = "correlated_spot_covariance_gls/v1"
DESCRIPTIVE_OLS_PRODUCER = "descriptive_ols/v1"
ARITHMETIC_AGGREGATE_PRODUCER = "arithmetic_observed_spot_mean/v1"
CONDITIONAL_GLS_ASSUMPTIONS = (
    "selected_spectral_model",
    "selected_voltage_rows",
    "estimated_center_covariance",
    "plug_in_weights",
)
_PRODUCERS = MappingProxyType({
    CONDITIONAL_GLS_PRODUCER: (
        "native_weight_gls", "conditional_fit_covariance", ("correlated_gls",),
    ),
    CONDITIONAL_AGGREGATE_PRODUCER: (
        "native_weight_gls", "conditional_fit_covariance",
        ("correlated_gls_spot_slopes", "single_spot"),
    ),
    DESCRIPTIVE_OLS_PRODUCER: (
        "descriptive_ols", "none", ("descriptive_ols", "single_spot"),
    ),
    ARITHMETIC_AGGREGATE_PRODUCER: (
        "equal_observed_mean", "none", ("arithmetic_mean_spot_slopes",),
    ),
})


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Unsupported {name}: {value!r}.")


def _text(name: str, value: Any, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")


@dataclass(frozen=True, slots=True)
class SlopeInference:
    quantity_kind: str
    estimator_kind: str
    uncertainty_kind: str
    voltage_range_v: tuple[float, float] | None
    center_definition: str
    target_population: str | None
    units: str = SLOPE_UNITS
    producer_id: str | None = None
    interval_status: str = "unavailable"
    confidence_level: float | None = None
    conditioning: tuple[str, ...] = ()
    uncertainty_unavailable_reason: str | None = None
    independent_unit_count: int | None = None
    plug_in_covariance: bool = False
    linear_trend_adequacy: str = "not_assessed"
    potential_effect_attribution: str = "unresolved"
    alignment_state: str = "unresolved"
    target_id: str | None = None
    estimator_id: str | None = None
    estimate_id: str | None = None

    def __post_init__(self) -> None:
        _choice("quantity_kind", self.quantity_kind, ("design_projection", "local_derivative"))
        _choice("estimator_kind", self.estimator_kind, (
            "none", "native_weight_gls", "descriptive_ols",
            "fixed_target_projection", "equal_observed_mean",
        ))
        _choice("uncertainty_kind", self.uncertainty_kind, (
            "none", "conditional_fit_covariance", "full_pipeline_bootstrap",
            "profile", "hierarchical",
        ))
        _choice("units", self.units, (SLOPE_UNITS,))
        _choice("interval_status", self.interval_status, ("available", "unavailable", "unsupported"))
        _choice("linear_trend_adequacy", self.linear_trend_adequacy,
                ("not_assessed", "adequate", "inadequate", "unsupported"))
        _choice("potential_effect_attribution", self.potential_effect_attribution,
                ("unresolved", "unsupported"))
        _choice("alignment_state", self.alignment_state, ("unresolved",))
        _text("center_definition", self.center_definition)
        for name in ("target_population", "producer_id", "uncertainty_unavailable_reason"):
            _text(name, getattr(self, name), optional=True)
        if type(self.plug_in_covariance) is not bool:
            raise ValueError("plug_in_covariance must be a boolean.")
        if self.voltage_range_v is not None:
            if not isinstance(self.voltage_range_v, (tuple, list)) or len(self.voltage_range_v) != 2:
                raise ValueError("voltage_range_v must contain two finite ordered endpoints.")
            for endpoint in self.voltage_range_v:
                _number("voltage_range_v endpoint", endpoint)
            if self.voltage_range_v[0] > self.voltage_range_v[1]:
                raise ValueError("voltage_range_v must have ordered endpoints.")
            object.__setattr__(self, "voltage_range_v", tuple(self.voltage_range_v))
        if not isinstance(self.conditioning, (tuple, list)):
            raise ValueError("conditioning must be an ordered list of assumptions.")
        for assumption in self.conditioning:
            _text("conditioning assumption", assumption)
        if len(set(self.conditioning)) != len(self.conditioning):
            raise ValueError("conditioning must not contain duplicate assumptions.")
        object.__setattr__(self, "conditioning", tuple(self.conditioning))
        if self.confidence_level is not None:
            _number("confidence_level", self.confidence_level)
            if not 0.0 < self.confidence_level < 1.0:
                raise ValueError("confidence_level must lie strictly between zero and one.")
        if self.independent_unit_count is not None:
            raise ValueError(
                "independent_unit_count must remain None: this contract has no verified experimental unit basis."
            )
        for name in ("target_id", "estimator_id", "estimate_id"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError(f"{name} must be a lowercase full SHA256 reference or None.")

        producer = _PRODUCERS.get(self.producer_id)
        if self.interval_status == "available":
            if producer is None or producer[1] != "conditional_fit_covariance":
                raise ValueError("An available interval requires an implemented interval producer.")
            if (self.estimator_kind, self.uncertainty_kind) != producer[:2]:
                raise ValueError("Estimator and uncertainty kinds do not match the interval producer.")
            if self.quantity_kind != "design_projection":
                raise ValueError("The implemented GLS producer estimates a design projection, not a local derivative.")
            population = (
                "observed_spot_slopes" if self.producer_id == CONDITIONAL_AGGREGATE_PRODUCER
                else "observed_spot_slope"
            )
            if self.target_population != population:
                raise ValueError("Conditional covariance cannot certify an experimental population interval.")
            if self.confidence_level != 0.95 or not self.plug_in_covariance:
                raise ValueError("The conditional producer requires level 0.95 and plug-in covariance disclosure.")
            if not set(CONDITIONAL_GLS_ASSUMPTIONS).issubset(self.conditioning):
                raise ValueError("The conditional producer requires its model, design, covariance and weight assumptions.")
            if self.uncertainty_unavailable_reason is not None:
                raise ValueError("An available interval cannot carry an unavailable reason.")
            if self.voltage_range_v is None:
                if self.producer_id != CONDITIONAL_AGGREGATE_PRODUCER:
                    raise ValueError("An available spot interval requires its voltage range.")
            elif self.voltage_range_v[0] == self.voltage_range_v[1]:
                raise ValueError("An available interval cannot have a zero-span voltage range.")
        else:
            if self.confidence_level is not None or self.uncertainty_unavailable_reason is None:
                raise ValueError("Unavailable intervals require a reason and no confidence level.")
            if self.interval_status == "unavailable":
                if self.uncertainty_kind not in ("none", "conditional_fit_covariance"):
                    raise ValueError("Unimplemented interval methods must be labelled unsupported.")
                if self.estimator_kind == "none":
                    if self.producer_id is not None or self.uncertainty_kind != "none":
                        raise ValueError("An absent estimator cannot claim an uncertainty producer.")
                elif producer is None or self.estimator_kind != producer[0]:
                    raise ValueError("An unavailable result must identify its implemented point producer.")
                elif self.uncertainty_kind not in ("none", producer[1]):
                    raise ValueError("Uncertainty kind does not match the recorded producer.")
                if self.quantity_kind != "design_projection":
                    raise ValueError("A local derivative has no implemented producer and must be unsupported.")
            elif self.uncertainty_kind == "none" and self.estimator_kind in ("none", "descriptive_ols"):
                raise ValueError("A supported no-interval result is unavailable, not unsupported.")

    def to_dict(self) -> dict[str, Any]:
        return {
            field.name: (
                list(value) if isinstance(value := getattr(self, field.name), tuple)
                else value
            )
            for field in fields(self)
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SlopeInference:
        names = {field.name for field in fields(cls)}
        if not isinstance(payload, Mapping) or set(payload) != names:
            raise ValueError("SlopeInference JSON must contain exactly its defined fields.")
        return cls(**payload)

    def validate_result(
        self,
        method: str,
        interval_type: str | None,
        has_interval: bool,
        voltage_count: int | None,
    ) -> None:
        """Check this meaning against its result, without recomputing the result."""
        _text("method", method)
        if type(has_interval) is not bool:
            raise ValueError("has_interval must be a boolean.")
        if voltage_count is not None and (type(voltage_count) is not int or voltage_count < 0):
            raise ValueError("voltage_count must be a nonnegative integer or None for an aggregate.")
        if has_interval != (self.interval_status == "available"):
            raise ValueError("Result interval availability disagrees with its inference contract.")
        if has_interval:
            if interval_type != CONDITIONAL_INTERVAL_TYPE:
                raise ValueError("Result interval type does not match its implemented producer.")
        elif interval_type is not None:
            raise ValueError("A result without an interval cannot retain an interval label.")
        if self.interval_status == "unsupported":
            return
        if self.estimator_kind == "none":
            if method != "none":
                raise ValueError("An absent estimator requires result method none.")
            return
        producer = _PRODUCERS[self.producer_id]
        if method not in producer[2]:
            raise ValueError("Result method does not match its recorded producer.")
        aggregate = method in ("correlated_gls_spot_slopes", "single_spot", "arithmetic_mean_spot_slopes")
        if aggregate != (voltage_count is None):
            raise ValueError("voltage_count must be None only for aggregate results.")
        if not aggregate and voltage_count < 3:
            raise ValueError("The current product requires at least three distinct voltages for a slope.")
