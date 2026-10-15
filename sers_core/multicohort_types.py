"""Frozen contracts for the descriptive multi-cohort comparison (phase 2).

The unit is one experiment cohort: date x literal metal-folder label x literal
compound label.  These contracts carry per-cohort and per-SPOT descriptive
values only; nothing here can represent a pooled, weighted or aggregate
estimate across SPOTs, cohorts, metals or molecules.  Folder metal labels are
unconfirmed ("metal from folder name").  Reference spectra (OCV or no potential
recorded) never carry a potential: ``ReferenceRow.potential_v`` is always
``None``.

C and A are "region-window" descriptors computed over each cohort's own
selected-region bounds, never the frozen band-descriptor v2.1 windows.
Every contract is frozen and slotted, validates on construction, rejects
non-finite numbers, and round-trips through canonical JSON with
``to_dict``/``from_dict``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Literal, Mapping, Self, SupportsFloat, SupportsInt, cast, get_args

from .types import SlopeStatus, canonical_json_bytes, canonical_sha256

COMPARISON_REQUEST_SCHEMA_VERSION = 1
COHORT_PROJECTION_SCHEMA_VERSION = 1

CWindowRule = Literal["region"]
RelAConvention = Literal["replicate_first", "record_mean"]
AutoPolicy = Literal["none", "cli_auto_unambiguous"]
PlanSourceKind = Literal["decided_file", "automatic"]
ItemState = Literal[
    "pending",
    "resolved",
    "needs_analyst_decision",
    "failed",
    "cancelled",
    "membership_mismatch",
]
ItemKind = Literal["cohort", "reference"]
ReferenceKind = Literal["ocv", "none"]
ReferenceFitStatus = Literal["fit_success", "fit_failed"]
SummaryQuantity = Literal["c_slope_ols", "c_slope_wls", "centre_slope"]
# ``types.SlopeStatus`` copied from ``spot_slopes``, plus an explicit n/a when
# a component has no slope row for the SPOT (never a zero slope).
CentreSlopeStatus = SlopeStatus | Literal["no_slope_result"]

REFERENCE_LABELS: Mapping[str, str] = MappingProxyType({"ocv": "OCV", "none": "no potential recorded"})
METAL_SOURCE_NOTE = "metal from folder name"
NO_METAL_FOLDER_GROUP = "no metal folder"
DESCRIPTIVE_NOTE = "descriptive, no pooling"
C_LABEL = "region-window C"
A_LABEL = "region-window A"

_CENTRE_SLOPE_STATUSES = (*get_args(SlopeStatus), "no_slope_result")
_STATES_REQUIRING_REASON = frozenset({"needs_analyst_decision", "failed", "cancelled", "membership_mismatch"})


def metal_group(label: str | None) -> str:
    """Grouping key for a literal folder label; ``Au2`` and a missing folder stay their own groups."""
    return NO_METAL_FOLDER_GROUP if label is None else label


# --------------------------------------------------------------------------- validators


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _optional_text(name: str, value: object) -> str | None:
    return None if value is None else _text(name, value)


def _is_numpy_number(value: object, kinds: str) -> bool:
    dtype = getattr(value, "dtype", None)
    return (
        type(value).__module__ == "numpy"
        and getattr(value, "shape", None) == ()
        and getattr(dtype, "kind", "") in kinds
    )


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not (isinstance(value, (int, float)) or _is_numpy_number(value, "iuf")):
        raise ValueError(f"{name} must be a finite real number.")
    result = float(cast(SupportsFloat, value))
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _optional_real(name: str, value: object) -> float | None:
    return None if value is None else _real(name, value)


def _count(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not (isinstance(value, int) or _is_numpy_number(value, "iu")):
        raise ValueError(f"{name} must be an integer.")
    result = int(cast(SupportsInt, value))
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return result


def _flag(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean.")
    return value


def _choice(name: str, value: object, allowed: tuple[Any, ...]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}; received {value!r}.")


def _sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{name} must be a full lowercase SHA-256 digest.")
    return value


def _sequence(name: str, value: object) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence.")
    try:
        return tuple(cast(Any, value))
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence.") from exc


def _texts(name: str, value: object, *, unique: bool = False) -> tuple[str, ...]:
    items = tuple(_text(f"{name}[{index}]", item) for index, item in enumerate(_sequence(name, value)))
    if unique and len(set(items)) != len(items):
        raise ValueError(f"{name} must not contain duplicates.")
    return items


def _reals(name: str, value: object) -> tuple[float, ...]:
    return tuple(_real(f"{name}[{index}]", item) for index, item in enumerate(_sequence(name, value)))


def _contracts(name: str, value: object, kind: type) -> tuple[Any, ...]:
    items = _sequence(name, value)
    if any(not isinstance(item, kind) for item in items):
        raise ValueError(f"{name} must contain only {kind.__name__} values.")
    return items


def _date(name: str, value: object) -> None:
    if not isinstance(value, str) or len(value) != 8 or not value.isdigit():
        raise ValueError(f"{name} must be a YYYYMMDD folder date.")


def _standard_error(name: str, value: float | None, estimate: float | None) -> None:
    if value is None:
        return
    if estimate is None:
        raise ValueError(f"{name} requires its estimate.")
    if value < 0.0:
        raise ValueError(f"{name} cannot be negative.")


def _set(instance: object, name: str, value: object) -> None:
    object.__setattr__(instance, name, value)


def _set_optional_reals(instance: object, names: tuple[str, ...]) -> None:
    for name in names:
        _set(instance, name, _optional_real(name, getattr(instance, name)))


# --------------------------------------------------------------------------- serialisation


class _Contract:
    """Shared canonical-JSON behaviour; subclasses are frozen slotted dataclasses."""

    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return {item.name: _plain(getattr(self, item.name)) for item in fields(cast(Any, self))}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{cls.__name__} payload must be a JSON object.")
        names = [item.name for item in fields(cast(Any, cls))]
        missing = sorted(set(names) - set(payload))
        unknown = sorted(set(payload) - set(names))
        if missing or unknown:
            raise ValueError(f"{cls.__name__} payload keys differ: missing={missing}, unknown={unknown}.")
        nested = _NESTED.get(cls, {})
        values: dict[str, Any] = {}
        for name in names:
            raw = payload[name]
            if name in nested:
                values[name] = tuple(nested[name].from_dict(item) for item in _sequence(name, raw))
            else:
                values[name] = _frozen(raw)
        return cls(**values)

    @classmethod
    def from_json(cls, text: str | bytes) -> Self:
        return cls.from_dict(json.loads(text))

    def canonical_json(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def content_sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def _plain(value: Any) -> Any:
    if isinstance(value, _Contract):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _frozen(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_frozen(item) for item in value)
    return value


# --------------------------------------------------------------------------- request


@dataclass(frozen=True, slots=True)
class CohortEntry(_Contract):
    """One experiment cohort with its exact member list and plan source."""

    cohort_id: str
    molecule: str
    metal_folder_label: str | None
    date: str
    source_dir: str
    member_paths: tuple[str, ...]
    plan_source: PlanSourceKind
    plan_path: str | None = None
    plan_sha256: str | None = None
    metal_confirmed: bool = False

    def __post_init__(self) -> None:
        _text("cohort_id", self.cohort_id)
        _text("molecule", self.molecule)
        _optional_text("metal_folder_label", self.metal_folder_label)
        _date("date", self.date)
        _text("source_dir", self.source_dir)
        members = _texts("member_paths", self.member_paths, unique=True)
        if not members:
            raise ValueError("member_paths must not be empty.")
        _set(self, "member_paths", members)
        _choice("plan_source", self.plan_source, get_args(PlanSourceKind))
        if self.plan_source == "decided_file":
            _text("plan_path", self.plan_path)
            _sha256("plan_sha256", self.plan_sha256)
        elif self.plan_path is not None or self.plan_sha256 is not None:
            raise ValueError("An automatic cohort cannot name a plan file.")
        _flag("metal_confirmed", self.metal_confirmed)

    @property
    def metal_group(self) -> str:
        return metal_group(self.metal_folder_label)


@dataclass(frozen=True, slots=True)
class ReferenceEntry(_Contract):
    """Reference spectra (OCV / no potential recorded); never a potential series."""

    reference_id: str
    molecule: str
    metal_folder_label: str | None
    date: str
    source_dir: str
    member_paths: tuple[str, ...]
    voltage_kinds: tuple[ReferenceKind, ...]
    in_cohort_id: str | None = None
    metal_confirmed: bool = False

    def __post_init__(self) -> None:
        _text("reference_id", self.reference_id)
        _text("molecule", self.molecule)
        _optional_text("metal_folder_label", self.metal_folder_label)
        _date("date", self.date)
        _text("source_dir", self.source_dir)
        members = _texts("member_paths", self.member_paths, unique=True)
        if not members:
            raise ValueError("member_paths must not be empty.")
        kinds = _sequence("voltage_kinds", self.voltage_kinds)
        for index, kind in enumerate(kinds):
            _choice(f"voltage_kinds[{index}]", kind, get_args(ReferenceKind))
        if len(kinds) != len(members):
            raise ValueError("voltage_kinds must give one kind per member path.")
        _set(self, "member_paths", members)
        _set(self, "voltage_kinds", kinds)
        _optional_text("in_cohort_id", self.in_cohort_id)
        _flag("metal_confirmed", self.metal_confirmed)

    @property
    def metal_group(self) -> str:
        return metal_group(self.metal_folder_label)


@dataclass(frozen=True, slots=True)
class ComparisonRequest(_Contract):
    """Ordered, independent cohorts and references for one descriptive comparison."""

    comparison_id: str
    profile_id: str
    cohorts: tuple[CohortEntry, ...]
    references: tuple[ReferenceEntry, ...] = ()
    c_window: CWindowRule = "region"
    rel_a_convention: RelAConvention = "replicate_first"
    auto_policy: AutoPolicy = "none"
    workers: int = 1
    schema_version: int = COMPARISON_REQUEST_SCHEMA_VERSION
    reviewed_per_cohort_profiles: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = _Contract.to_dict(self)
        if not self.reviewed_per_cohort_profiles:
            del payload["reviewed_per_cohort_profiles"]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        if not isinstance(payload, Mapping):
            raise ValueError("ComparisonRequest payload must be a JSON object.")
        return super(ComparisonRequest, cls).from_dict({
            "reviewed_per_cohort_profiles": False, **payload,
        })

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != COMPARISON_REQUEST_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPARISON_REQUEST_SCHEMA_VERSION}.")
        _text("comparison_id", self.comparison_id)
        _text("profile_id", self.profile_id)
        _choice("c_window", self.c_window, get_args(CWindowRule))
        _choice("rel_a_convention", self.rel_a_convention, get_args(RelAConvention))
        _choice("auto_policy", self.auto_policy, get_args(AutoPolicy))
        _set(self, "workers", _count("workers", self.workers, minimum=1))
        cohorts = _contracts("cohorts", self.cohorts, CohortEntry)
        references = _contracts("references", self.references, ReferenceEntry)
        _flag("reviewed_per_cohort_profiles", self.reviewed_per_cohort_profiles)
        if self.reviewed_per_cohort_profiles and any(
            cohort.plan_source != "decided_file" for cohort in cohorts
        ):
            raise ValueError("Per-cohort profiles require decided plans for every cohort.")
        if not cohorts:
            raise ValueError("A comparison requires at least one cohort.")
        _set(self, "cohorts", cohorts)
        _set(self, "references", references)
        by_id: dict[str, CohortEntry] = {}
        cohort_member: dict[str, str] = {}
        for cohort in cohorts:
            if cohort.cohort_id in by_id:
                raise ValueError(f"Duplicate cohort_id {cohort.cohort_id!r}.")
            by_id[cohort.cohort_id] = cohort
            for path in cohort.member_paths:
                if path in cohort_member:
                    raise ValueError(f"Member {path!r} belongs to more than one cohort.")
                cohort_member[path] = cohort.cohort_id
        reference_ids: set[str] = set()
        reference_member: set[str] = set()
        for reference in references:
            if reference.reference_id in reference_ids or reference.reference_id in by_id:
                raise ValueError(f"Duplicate item id {reference.reference_id!r}.")
            reference_ids.add(reference.reference_id)
            if reference_member & set(reference.member_paths):
                raise ValueError("A member belongs to more than one reference entry.")
            reference_member.update(reference.member_paths)
            if reference.in_cohort_id is None:
                if any(path in cohort_member for path in reference.member_paths):
                    raise ValueError("A standalone reference member is already a cohort member.")
                continue
            cohort = by_id.get(reference.in_cohort_id)
            if cohort is None:
                raise ValueError(f"Reference {reference.reference_id!r} names an unknown cohort.")
            if (reference.molecule, reference.metal_folder_label, reference.date) != (
                cohort.molecule, cohort.metal_folder_label, cohort.date,
            ):
                raise ValueError("An in-cohort reference must share its cohort's molecule, metal label and date.")
            if not set(reference.member_paths) <= set(cohort.member_paths):
                raise ValueError("In-cohort reference members must be members of that cohort.")


@dataclass(frozen=True, slots=True)
class ItemStatus(_Contract):
    """Per-item lifecycle state; every non-pending, non-resolved state carries a reason."""

    item_id: str
    kind: ItemKind
    state: ItemState
    reasons: tuple[str, ...] = ()
    draft_path: str | None = None

    def __post_init__(self) -> None:
        _text("item_id", self.item_id)
        _choice("kind", self.kind, get_args(ItemKind))
        _choice("state", self.state, get_args(ItemState))
        reasons = _texts("reasons", self.reasons)
        _set(self, "reasons", reasons)
        if self.state == "pending" and reasons:
            raise ValueError("A pending item has no reasons yet.")
        if self.state in _STATES_REQUIRING_REASON and not reasons:
            raise ValueError(f"State {self.state!r} requires at least one reason.")
        _optional_text("draft_path", self.draft_path)
        if self.draft_path is not None and self.state != "needs_analyst_decision":
            raise ValueError("draft_path is only recorded for needs_analyst_decision items.")


# --------------------------------------------------------------------------- projection


@dataclass(frozen=True, slots=True)
class RecordObservable(_Contract):
    """Region-window C/A and relative A for one applied record (absolute A is audit only)."""

    record_id: str
    potential_v: float
    c_cm1: float | None
    c_se_cm1: float | None
    a: float | None
    a_se: float | None
    a_rel: float | None
    a_rel_se: float | None
    reason: str | None = None

    def __post_init__(self) -> None:
        _text("record_id", self.record_id)
        _set(self, "potential_v", _real("potential_v", self.potential_v))
        _set_optional_reals(self, ("c_cm1", "c_se_cm1", "a", "a_se", "a_rel", "a_rel_se"))
        _standard_error("c_se_cm1", self.c_se_cm1, self.c_cm1)
        _standard_error("a_se", self.a_se, self.a)
        _standard_error("a_rel_se", self.a_rel_se, self.a_rel)
        _optional_text("reason", self.reason)
        if self.a_rel is not None and self.a is None:
            raise ValueError("a_rel requires the record's A.")
        if None in (self.c_cm1, self.a, self.a_rel) and self.reason is None:
            raise ValueError("An unavailable C, A or relative A requires a reason.")


@dataclass(frozen=True, slots=True)
class ComponentSlope(_Contract):
    """Model-centre slope of one component, labelled by rank of median fitted centre."""

    rank: int
    median_center_cm1: float | None
    candidate_id: str
    component_id: str
    status: CentreSlopeStatus
    voltage_count: int
    slope_cm1_per_v: float | None
    standard_error: float | None
    reason: str | None = None

    def __post_init__(self) -> None:
        _set(self, "rank", _count("rank", self.rank, minimum=1))
        _set_optional_reals(self, ("median_center_cm1", "slope_cm1_per_v", "standard_error"))
        _text("candidate_id", self.candidate_id)
        _text("component_id", self.component_id)
        _choice("status", self.status, _CENTRE_SLOPE_STATUSES)
        _set(self, "voltage_count", _count("voltage_count", self.voltage_count))
        _standard_error("standard_error", self.standard_error, self.slope_cm1_per_v)
        _optional_text("reason", self.reason)
        if self.status == "slope_included":
            if self.slope_cm1_per_v is None or self.standard_error is None:
                raise ValueError("slope_included requires a slope and its standard error.")
        elif self.standard_error is not None or self.reason is None:
            raise ValueError("A slope without inference has no standard error and requires a reason.")


@dataclass(frozen=True, slots=True)
class SpotQuantities(_Contract):
    """The four descriptive quantities of one SPOT inside one cohort region."""

    spot_id: str
    record_count: int
    observables: tuple[RecordObservable, ...]
    c_slope_ols: float | None
    c_slope_ols_se: float | None
    c_slope_wls: float | None
    c_slope_wls_se: float | None
    c_slope_n: int
    c_slope_reason: str | None
    centre_slopes: tuple[ComponentSlope, ...]
    rel_a_denominator: float | None
    rel_a_denominator_members: tuple[str, ...]
    rel_a_n_valid: int
    rel_a_reason: str | None
    shape_x_cm1: tuple[float, ...]
    shape_y: tuple[float, ...]
    shape_scale: float | None
    shape_n_potentials: int
    shape_reason: str | None

    def __post_init__(self) -> None:
        _text("spot_id", self.spot_id)
        _set(self, "record_count", _count("record_count", self.record_count))
        observables = _contracts("observables", self.observables, RecordObservable)
        if len(observables) != self.record_count:
            raise ValueError("observables must list every applied record of the SPOT.")
        ids = [item.record_id for item in observables]
        if len(set(ids)) != len(ids):
            raise ValueError("observables must not repeat a record.")
        _set(self, "observables", observables)
        _set_optional_reals(self, ("c_slope_ols", "c_slope_ols_se", "c_slope_wls", "c_slope_wls_se"))
        _standard_error("c_slope_ols_se", self.c_slope_ols_se, self.c_slope_ols)
        _standard_error("c_slope_wls_se", self.c_slope_wls_se, self.c_slope_wls)
        _set(self, "c_slope_n", _count("c_slope_n", self.c_slope_n))
        _optional_text("c_slope_reason", self.c_slope_reason)
        if (self.c_slope_ols is None or self.c_slope_ols_se is None) != (self.c_slope_reason is not None):
            raise ValueError("c_slope_reason is required exactly when the OLS slope or its SE is unavailable.")
        slopes = _contracts("centre_slopes", self.centre_slopes, ComponentSlope)
        if len({item.rank for item in slopes}) != len(slopes):
            raise ValueError("centre_slopes must have one row per component rank.")
        _set(self, "centre_slopes", slopes)
        _set(self, "rel_a_denominator", _optional_real("rel_a_denominator", self.rel_a_denominator))
        members = _texts("rel_a_denominator_members", self.rel_a_denominator_members, unique=True)
        _set(self, "rel_a_denominator_members", members)
        _set(self, "rel_a_n_valid", _count("rel_a_n_valid", self.rel_a_n_valid))
        _optional_text("rel_a_reason", self.rel_a_reason)
        if (self.rel_a_denominator is None) != (self.rel_a_reason is not None):
            raise ValueError("rel_a_reason is required exactly when the denominator is unavailable.")
        if self.rel_a_denominator is not None and self.rel_a_denominator <= 0.0:
            raise ValueError("A zero or negative denominator is unavailable, not a value.")
        if self.rel_a_n_valid > len(members):
            raise ValueError("rel_a_n_valid cannot exceed the denominator membership.")
        if self.rel_a_denominator is None and any(item.a_rel is not None for item in observables):
            raise ValueError("Relative A values require an available denominator.")
        x = _reals("shape_x_cm1", self.shape_x_cm1)
        y = _reals("shape_y", self.shape_y)
        if len(x) != len(y):
            raise ValueError("shape_x_cm1 and shape_y must have equal length.")
        _set(self, "shape_x_cm1", x)
        _set(self, "shape_y", y)
        _set(self, "shape_scale", _optional_real("shape_scale", self.shape_scale))
        _set(self, "shape_n_potentials", _count("shape_n_potentials", self.shape_n_potentials))
        _optional_text("shape_reason", self.shape_reason)
        available = bool(x) and self.shape_scale is not None
        if available == (self.shape_reason is not None):
            raise ValueError("shape_reason is required exactly when the shape curve is unavailable.")
        if self.shape_scale is not None and self.shape_scale <= 0.0:
            raise ValueError("shape_scale must be positive.")


@dataclass(frozen=True, slots=True)
class QuantitySummary(_Contract):
    """Cohort median and min-max of valid per-SPOT values; no SE, weighting or test."""

    quantity: SummaryQuantity
    component_rank: int | None
    median: float | None
    minimum: float | None
    maximum: float | None
    n_valid: int
    n_total: int

    def __post_init__(self) -> None:
        _choice("quantity", self.quantity, get_args(SummaryQuantity))
        if self.quantity == "centre_slope":
            _set(self, "component_rank", _count("component_rank", self.component_rank, minimum=1))
        elif self.component_rank is not None:
            raise ValueError("component_rank applies to centre_slope only.")
        _set_optional_reals(self, ("median", "minimum", "maximum"))
        _set(self, "n_valid", _count("n_valid", self.n_valid))
        _set(self, "n_total", _count("n_total", self.n_total))
        if self.n_valid > self.n_total:
            raise ValueError("n_valid cannot exceed n_total.")
        if self.n_valid == 0:
            if (self.median, self.minimum, self.maximum) != (None, None, None):
                raise ValueError("A summary with no valid SPOT has no values.")
            return
        if self.median is None or self.minimum is None or self.maximum is None:
            raise ValueError("A summary with valid SPOTs requires median, minimum and maximum.")
        if not self.minimum <= self.median <= self.maximum:
            raise ValueError("Summary must satisfy minimum <= median <= maximum.")


@dataclass(frozen=True, slots=True)
class RegionProjection(_Contract):
    """One selected region of one cohort; its bounds are the region-window C/A window."""

    region_id: str
    window_cm1: tuple[float, float]
    component_count: int
    spots: tuple[SpotQuantities, ...]
    summaries: tuple[QuantitySummary, ...]

    def __post_init__(self) -> None:
        _text("region_id", self.region_id)
        window = _reals("window_cm1", self.window_cm1)
        if len(window) != 2 or not window[0] < window[1]:
            raise ValueError("window_cm1 must be two increasing finite bounds.")
        _set(self, "window_cm1", window)
        _set(self, "component_count", _count("component_count", self.component_count, minimum=1))
        spots = _contracts("spots", self.spots, SpotQuantities)
        if len({item.spot_id for item in spots}) != len(spots):
            raise ValueError("spots must not repeat a SPOT.")
        if any(slope.rank > self.component_count for spot in spots for slope in spot.centre_slopes):
            raise ValueError("A centre-slope rank exceeds component_count.")
        _set(self, "spots", spots)
        summaries = _contracts("summaries", self.summaries, QuantitySummary)
        keys = [(item.quantity, item.component_rank) for item in summaries]
        if len(set(keys)) != len(keys):
            raise ValueError("summaries must have one row per quantity and component rank.")
        _set(self, "summaries", summaries)


@dataclass(frozen=True, slots=True)
class CohortProjection(_Contract):
    """Read-only descriptive projection of one resolved cohort result."""

    cohort_id: str
    molecule: str
    metal_folder_label: str | None
    date: str
    regions: tuple[RegionProjection, ...]
    plan_sha256: str
    profile_sha256: str
    source_record_ids: tuple[str, ...]
    source_raw_sha256: tuple[str, ...]
    rel_a_convention: RelAConvention
    c_window: CWindowRule = "region"
    c_label: str = C_LABEL
    a_label: str = A_LABEL
    metal_confirmed: bool = False
    schema_version: int = COHORT_PROJECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != COHORT_PROJECTION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COHORT_PROJECTION_SCHEMA_VERSION}.")
        _text("cohort_id", self.cohort_id)
        _text("molecule", self.molecule)
        _optional_text("metal_folder_label", self.metal_folder_label)
        _date("date", self.date)
        regions = _contracts("regions", self.regions, RegionProjection)
        if not regions or len({item.region_id for item in regions}) != len(regions):
            raise ValueError("regions must be non-empty with unique region ids.")
        _set(self, "regions", regions)
        _sha256("plan_sha256", self.plan_sha256)
        _sha256("profile_sha256", self.profile_sha256)
        ids = _texts("source_record_ids", self.source_record_ids, unique=True)
        digests = tuple(
            _sha256(f"source_raw_sha256[{index}]", digest)
            for index, digest in enumerate(_sequence("source_raw_sha256", self.source_raw_sha256))
        )
        if not ids or len(ids) != len(digests):
            raise ValueError("Every source record needs exactly one raw-byte digest.")
        _set(self, "source_record_ids", ids)
        _set(self, "source_raw_sha256", digests)
        _choice("rel_a_convention", self.rel_a_convention, get_args(RelAConvention))
        _choice("c_window", self.c_window, get_args(CWindowRule))
        if self.c_label != C_LABEL or self.a_label != A_LABEL:
            raise ValueError(f"C/A labels must be {C_LABEL!r} and {A_LABEL!r}.")
        _flag("metal_confirmed", self.metal_confirmed)

    @property
    def metal_group(self) -> str:
        return metal_group(self.metal_folder_label)


@dataclass(frozen=True, slots=True)
class ReferenceRow(_Contract):
    """One reference record's descriptors; it is never placed on a potential axis."""

    owner_id: str
    record_id: str
    raw_sha256: str
    kind: ReferenceKind
    label: str
    spot_id: str
    region_id: str
    fit_status: ReferenceFitStatus
    centre_cm1: float | None
    centre_se_cm1: float | None
    c_cm1: float | None
    c_se_cm1: float | None
    a: float | None
    a_se: float | None
    a_rel: float | None
    a_rel_reason: str | None
    native_x_cm1: tuple[float, ...]
    normalised_y: tuple[float, ...]
    reason: str | None = None
    potential_v: None = None

    def __post_init__(self) -> None:
        if self.potential_v is not None:
            raise ValueError("A reference row never carries a potential; potential_v must be None.")
        _text("owner_id", self.owner_id)
        _text("record_id", self.record_id)
        _sha256("raw_sha256", self.raw_sha256)
        _choice("kind", self.kind, get_args(ReferenceKind))
        if self.label != REFERENCE_LABELS[self.kind]:
            raise ValueError(f"Reference kind {self.kind!r} is labelled {REFERENCE_LABELS[self.kind]!r}.")
        _text("spot_id", self.spot_id)
        _text("region_id", self.region_id)
        _choice("fit_status", self.fit_status, get_args(ReferenceFitStatus))
        _set_optional_reals(self, ("centre_cm1", "centre_se_cm1", "c_cm1", "c_se_cm1", "a", "a_se", "a_rel"))
        _standard_error("centre_se_cm1", self.centre_se_cm1, self.centre_cm1)
        _standard_error("c_se_cm1", self.c_se_cm1, self.c_cm1)
        _standard_error("a_se", self.a_se, self.a)
        _optional_text("a_rel_reason", self.a_rel_reason)
        if (self.a_rel is None) != (self.a_rel_reason is not None):
            raise ValueError("a_rel_reason is required exactly when a_rel is unavailable.")
        if self.a_rel is not None and self.a is None:
            raise ValueError("a_rel requires the record's A.")
        _optional_text("reason", self.reason)
        if self.fit_status == "fit_failed" and self.centre_cm1 is not None:
            raise ValueError("A failed reference fit has no centre.")
        if None in (self.centre_cm1, self.c_cm1, self.a) and self.reason is None:
            raise ValueError("An unavailable centre, C or A requires a reason.")
        x = _reals("native_x_cm1", self.native_x_cm1)
        y = _reals("normalised_y", self.normalised_y)
        if len(x) != len(y):
            raise ValueError("native_x_cm1 and normalised_y must have equal length.")
        _set(self, "native_x_cm1", x)
        _set(self, "normalised_y", y)


_NESTED: dict[type, dict[str, type[_Contract]]] = {
    ComparisonRequest: {"cohorts": CohortEntry, "references": ReferenceEntry},
    SpotQuantities: {"observables": RecordObservable, "centre_slopes": ComponentSlope},
    RegionProjection: {"spots": SpotQuantities, "summaries": QuantitySummary},
    CohortProjection: {"regions": RegionProjection},
}


__all__ = [
    "A_LABEL",
    "C_LABEL",
    "COHORT_PROJECTION_SCHEMA_VERSION",
    "COMPARISON_REQUEST_SCHEMA_VERSION",
    "DESCRIPTIVE_NOTE",
    "METAL_SOURCE_NOTE",
    "NO_METAL_FOLDER_GROUP",
    "REFERENCE_LABELS",
    "CohortEntry",
    "CohortProjection",
    "ComparisonRequest",
    "ComponentSlope",
    "ItemStatus",
    "QuantitySummary",
    "RecordObservable",
    "ReferenceEntry",
    "ReferenceRow",
    "RegionProjection",
    "SpotQuantities",
    "metal_group",
]
