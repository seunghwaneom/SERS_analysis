from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import inf
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Protocol, Tuple, TypeAlias, get_args, runtime_checkable

import numpy as np

from .publication_aggregation import AggregateProvenance
from .publication_inference import SlopeInference

if TYPE_CHECKING:
    from .cpa_band import CPABandResult

CancelCheck: TypeAlias = Callable[[], None]

ANALYSIS_PLAN_SCHEMA_VERSION = 2

JsonScalar: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = (
    JsonScalar
    | tuple["FrozenJsonValue", ...]
    | tuple[tuple[str, "FrozenJsonValue"], ...]
)
FrozenJsonMap: TypeAlias = tuple[tuple[str, FrozenJsonValue], ...]

CandidateFlag = Literal[
    "edge",
    "plateau",
    "broad_unresolved",
    "suspected_overlap",
    "possible_saturation",
    "baseline_sensitive",
    "width_unavailable",
    "irregular_grid",
]
DecisionStatus = Literal[
    "recommended", "review_required_no_finite_aicc", "fit_failed",
    "ambiguous", "no_eligible_model",  # archived v1 only
]
VoltageMatrixRowStatus = Literal[
    "included_global",
    "duplicate_replicate",
    "individual_only_non_applied",
    "individual_only_nonfinite_voltage",
]
MatrixExclusionStatus = Literal["excluded_missing_record"]
VoltageMatrixStatus = Literal[
    "global_eligible",
    "global_ineligible_insufficient_voltage",
    "input_integrity_error",
]
QCCellStatus = Literal["observed", "duplicate_replicate", "missing_expected_voltage"]
FitStatus = Literal["fit_success", "fit_failed"]
AssessmentOperationStatus = Literal[
    "ready",
    "peak_selection_required",
    "unsupported_selection",
    "running",
    "failed",
    "cancelled",
    "stale_discarded",
]
SlopeStatus = Literal[
    "slope_included",
    "slope_ineligible_insufficient_voltage",
    "slope_ineligible_candidate_identity",
    "slope_ci_unavailable",
]
AggregateSlopeStatus = Literal[
    "aggregate_slope_available",
    "aggregate_slope_single_spot",
    "aggregate_slope_ci_unavailable",
    "aggregate_slope_unavailable_no_valid_spots",
    "aggregate_slope_unavailable_incompatible_targets",
]
GalleryStatus = Literal[
    "complete",
    "gallery_budget_insufficient",
    "empty",
    "cancelled",
    "failed",
]
ModelFamily = Literal[
    "pseudo_voigt", "asymmetric_pseudo_voigt",
    "generalized_gaussian", "uniform_lorentzian",
]
DraftLifecycle = Literal[
    "needs_baseline_review",
    "needs_discovery",
    "discovered",
    "regions_selected",
    "assessed",
    "awaiting_decisions",
]
AcquisitionProfileSourceKind = Literal[
    "built_in",
    "file",
    "workspace",
    "cli_override",
    "ui_override",
]


class _FrozenJsonObject(tuple):
    """Internal tag distinguishing frozen JSON objects from arrays."""


class _FrozenJsonArray(tuple):
    """Internal tag distinguishing frozen JSON arrays from objects."""


def _json_key(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("JSON mapping keys must be finite.")
        return str(value)
    raise TypeError("JSON mapping keys must be strings or JSON scalar values.")


def _freeze_json_value(value: object) -> FrozenJsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("JSON numeric values must be finite.")
        return value
    if isinstance(value, Mapping):
        return freeze_json_mapping(value)
    if isinstance(value, (list, tuple)):
        return _FrozenJsonArray(_freeze_json_value(item) for item in value)
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}.")


def freeze_json_mapping(
    mapping: Mapping[object, object] | Iterable[tuple[object, object]],
) -> FrozenJsonMap:
    """Recursively freeze a JSON object with deterministic key ordering."""
    entries = mapping.items() if isinstance(mapping, Mapping) else mapping
    frozen: list[tuple[str, FrozenJsonValue]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise TypeError("JSON mapping entries must be key/value pairs.")
        key = _json_key(entry[0])
        if key in seen:
            raise ValueError(f"JSON mapping contains duplicate key after normalization: {key!r}.")
        seen.add(key)
        frozen.append((key, _freeze_json_value(entry[1])))
    frozen.sort(key=lambda item: item[0])
    return _FrozenJsonObject(frozen)

def _is_frozen_json_mapping(value: object) -> bool:
    return isinstance(value, _FrozenJsonObject)


def _canonical_json_value(value: object) -> object:
    if isinstance(value, _FrozenJsonObject):
        return {key: _canonical_json_value(item) for key, item in value}
    if isinstance(value, _FrozenJsonArray):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return _canonical_json_value(freeze_json_mapping(value))
    if isinstance(value, tuple):
        if bool(value) and all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in value
        ):
            return {item[0]: _canonical_json_value(item[1]) for item in value}
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("JSON numeric values must be finite.")
        return value
    raise TypeError(f"Unsupported canonical JSON value type: {type(value).__name__}.")


def canonical_json_bytes(value: object) -> bytes:
    import json

    return json.dumps(
        _canonical_json_value(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    import hashlib

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _require_literal(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}; received {value!r}.")


def _require_sha256(name: str, value: str | None, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a full lowercase SHA-256 digest.")


def _finite_float(name: str, value: float | None, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if value is None or not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def _owned_readonly_array(value: object, dtype: np.dtype[Any]) -> np.ndarray:
    array = np.array(value, dtype=dtype, order="C", copy=True)
    array.flags.writeable = False
    return array


def _typed_tuple(name: str, value: object, item_type: type[Any]) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of {item_type.__name__} values.")
    try:
        items = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of {item_type.__name__} values.") from exc
    if any(not isinstance(item, item_type) for item in items):
        raise TypeError(f"{name} must contain only {item_type.__name__} values.")
    return items


def _string_key_mapping_snapshot(name: str, value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping with string keys.")
    snapshot = dict(value)
    if any(not isinstance(key, str) for key in snapshot):
        raise TypeError(f"{name} must contain only string keys.")
    return MappingProxyType(snapshot)


def _validate_covariance(name: str, values: np.ndarray, size: int) -> None:
    if values.ndim != 2 or values.shape != (size, size):
        raise ValueError(f"{name} shape must be ({size}, {size}).")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    if not np.allclose(values, values.T, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{name} must be symmetric.")
    diagonal = np.diag(values)
    if np.any(diagonal < 0.0):
        raise ValueError(f"{name} must have non-negative diagonal values.")
    eigenvalues = np.linalg.eigvalsh((values + values.T) / 2.0)
    tolerance = -1e-10 * max(1.0, float(np.max(np.abs(eigenvalues), initial=0.0)))
    if np.any(eigenvalues < tolerance):
        raise ValueError(f"{name} must be positive semidefinite within tolerance.")


@dataclass(frozen=True, slots=True)
class BaselineSpec:
    method: Literal["arpls", "endpoint", "asls", "iarpls", "rolling_ball", "snip"]
    parameters: FrozenJsonMap
    context_pad_cm1: float
    provider: Literal["pybaselines", "project_endpoint"]
    provider_version: str
    irregular_grid_policy: Literal["uniform_baseline_interpolation"]


@dataclass(frozen=True, slots=True)
class BaselineChallengeSpec:
    enabled: bool
    methods: tuple[Literal["iarpls", "rolling_ball", "snip"], ...]
    center_drift_cm1: float
    width_relative_drift: float
    count_mismatch_is_sensitive: bool


@dataclass(frozen=True, slots=True)
class BaselineResult:
    x: np.ndarray
    baseline: np.ndarray
    corrected: np.ndarray
    diagnostics: FrozenJsonMap
    converged: bool | None
    iterations: int | None
    termination: str

    def __post_init__(self) -> None:
        for name in ("x", "baseline", "corrected"):
            array = np.ascontiguousarray(np.asarray(getattr(self, name), dtype=np.float64).copy())
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        diagnostics = self.diagnostics
        if isinstance(diagnostics, Mapping):
            diagnostics = freeze_json_mapping(diagnostics)
        elif not _is_frozen_json_mapping(diagnostics):
            raise ValueError(
                "BaselineResult.diagnostics must be a canonical FrozenJsonMap or mapping."
            )
        object.__setattr__(self, "diagnostics", diagnostics)


@runtime_checkable
class BaselineProvider(Protocol):
    def estimate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        spec: BaselineSpec,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> BaselineResult: ...


@dataclass(frozen=True, slots=True)
class RegionSearchConfig:
    search_range_cm1: tuple[float, float]
    fallback_region_cm1: tuple[float, float]
    suggested_region_width_cm1: float
    step_cm1: float
    minimum_region_points: int
    optimization_iterations: int
    minimum_points_for_score: int
    selection_policy: Literal["automatic", "explicit"]
    candidate_filter_cm1: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class CandidateDiscoveryConfig:
    """Configuration for peak candidate discovery.

    ``smoothing_window_cm1`` is deprecated and unused by primary native-grid
    peak detection; it is retained only for schema-v1 plan compatibility and
    legacy ``rolling_ball``/``snip`` challenger fallback defaults.
    """

    minimum_prominence_noise_ratio: float
    minimum_relative_prominence: float
    minimum_separation_cm1: float
    minimum_width_cm1: float
    maximum_width_cm1: float | None
    maximum_candidates: int
    baseline: BaselineSpec
    challengers: BaselineChallengeSpec
    # Deprecated/unused in primary native-grid peak detection; kept for schema-v1 replay.
    smoothing_window_cm1: float | None
    aggregation_tolerance_cm1: float
    minimum_support_fraction: float
    minimum_support_records: int
    maximum_spacing_ratio: float
    plateau_minimum_samples: int
    saturation_relative_tolerance: float
    instrument_ceiling_fraction: float


@dataclass(frozen=True, slots=True)
class AcquisitionProfile:
    schema_version: Literal[1]
    profile_id: str
    region_search: RegionSearchConfig
    discovery: CandidateDiscoveryConfig


@dataclass(frozen=True, slots=True)
class PeakObservation:
    record_id: str
    sample_index: int
    center_cm1: float
    prominence: float
    width_cm1: float | None
    left_base_cm1: float | None
    right_base_cm1: float | None
    plateau_width_cm1: float | None
    flags: tuple[CandidateFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class PeakCandidate:
    candidate_id: str
    center_cm1: float
    prominence: float
    width_cm1: float | None
    support_record_count: int
    total_record_count: int
    support_fraction: float
    observations: tuple[PeakObservation, ...]
    flags: tuple[CandidateFlag, ...] = ()


PeakCandidateContentKey: TypeAlias = tuple[
    float, float, float, tuple[tuple[float, int, float, float], ...]
]


def peak_candidate_content_key(candidate: PeakCandidate) -> PeakCandidateContentKey:
    """Path-free candidate evidence that breaks ties before ``candidate_id``.

    ``candidate_id`` hashes observation record ids, which are file paths, so on
    an exact tie it would let a moved or renamed data folder decide order. This
    key holds only measured evidence; record ids are deliberately left out. A
    missing width sorts last, so every element stays comparable. It is never a
    primary sort key: callers insert it immediately before ``candidate_id``.
    """
    return (
        -candidate.prominence,
        -candidate.support_fraction,
        inf if candidate.width_cm1 is None else candidate.width_cm1,
        tuple(sorted(
            (
                observation.center_cm1,
                observation.sample_index,
                observation.prominence,
                inf if observation.width_cm1 is None else observation.width_cm1,
            )
            for observation in candidate.observations
        )),
    )


@dataclass(frozen=True, slots=True)
class RecordContentDigest:
    """Immutable identity evidence for one acquired spectrum."""

    record_id: str
    sha256: str


SPECTRAL_RECORD_CONTENT_SCHEMA = "spectral-record-content/v1"
NATIVE_CONTENT_METADATA_FIELDS: tuple[str, ...] = (
    "instrument_ceiling",
    "is_voltage_applied",
    "metal_group_path",
    "sam_compound",
    "voltage_label",
)


@dataclass(frozen=True, slots=True)
class ProducerAdmissionBinding:
    """Exact-byte and parsed-native identity captured by the ASC producer."""

    record_id: str
    raw_bytes_sha256: str
    raw_byte_length: int
    native_content_schema: str
    native_content_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("Producer admission binding record_id must be non-blank.")
        _require_sha256("raw_bytes_sha256", self.raw_bytes_sha256)
        if type(self.raw_byte_length) is not int or self.raw_byte_length < 0:
            raise ValueError(
                "Producer admission binding raw_byte_length must be a non-negative integer."
            )
        if self.native_content_schema != SPECTRAL_RECORD_CONTENT_SCHEMA:
            raise ValueError(
                "Producer admission binding native_content_schema is unknown."
            )
        _require_sha256("native_content_sha256", self.native_content_sha256)


@dataclass(frozen=True, slots=True)
class AdmissionLedgerRecord:
    """One admitted source and its producer binding in intake order."""

    record_id: str
    binding: ProducerAdmissionBinding

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("Admission ledger record_id must be non-blank.")
        if not isinstance(self.binding, ProducerAdmissionBinding):
            raise TypeError("Admission ledger binding must be a ProducerAdmissionBinding.")
        if self.binding.record_id != self.record_id:
            raise ValueError("Admission ledger binding record_id does not match its record.")


@dataclass(frozen=True, slots=True)
class AdmissionLedgerExclusion:
    """One discovered source excluded from admitted analysis."""

    record_id: str
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("Admission exclusion record_id must be non-blank.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("Admission exclusion reason must be non-blank.")


@dataclass(frozen=True, slots=True)
class AdmissionLedgerSnapshot:
    """Complete immutable intake ledger carried into a staged result."""

    schema_version: Literal["sers-a-admission-ledger/v1"]
    discovered_record_ids: tuple[str, ...]
    admitted: tuple[AdmissionLedgerRecord, ...]
    excluded: tuple[AdmissionLedgerExclusion, ...]
    selected_record_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "sers-a-admission-ledger/v1":
            raise ValueError("Unsupported admission ledger schema.")
        discovered = tuple(self.discovered_record_ids)
        if not discovered or any(
            not isinstance(item, str) or not item.strip() for item in discovered
        ):
            raise ValueError("Admission ledger discovered IDs must be non-empty strings.")
        if len(set(discovered)) != len(discovered):
            raise ValueError("Admission ledger discovered IDs must be unique.")
        admitted = _typed_tuple("admitted", self.admitted, AdmissionLedgerRecord)
        excluded = _typed_tuple("excluded", self.excluded, AdmissionLedgerExclusion)
        selected = tuple(self.selected_record_ids)
        if any(not isinstance(item, str) or not item.strip() for item in selected):
            raise ValueError("Admission ledger selected IDs must be non-empty strings.")
        if len(set(selected)) != len(selected):
            raise ValueError("Admission ledger selected IDs must be unique.")
        admitted_ids = tuple(item.record_id for item in admitted)
        excluded_ids = tuple(item.record_id for item in excluded)
        if len(set(admitted_ids)) != len(admitted_ids):
            raise ValueError("Admission ledger admitted IDs must be unique.")
        if len(set(excluded_ids)) != len(excluded_ids):
            raise ValueError("Admission ledger excluded IDs must be unique.")
        if set(admitted_ids) & set(excluded_ids):
            raise ValueError("Admission ledger admitted and excluded IDs overlap.")
        if set(admitted_ids) | set(excluded_ids) != set(discovered):
            raise ValueError("Admission ledger must cover every discovered source exactly once.")
        order = {record_id: index for index, record_id in enumerate(discovered)}
        if tuple(sorted(admitted_ids, key=order.__getitem__)) != admitted_ids:
            raise ValueError("Admission ledger admitted order differs from discovery order.")
        if tuple(sorted(excluded_ids, key=order.__getitem__)) != excluded_ids:
            raise ValueError("Admission ledger excluded order differs from discovery order.")
        if any(item not in set(admitted_ids) for item in selected):
            raise ValueError("Admission ledger selected IDs must be admitted IDs.")
        object.__setattr__(self, "discovered_record_ids", discovered)
        object.__setattr__(self, "admitted", admitted)
        object.__setattr__(self, "excluded", excluded)
        object.__setattr__(self, "selected_record_ids", selected)

    @property
    def admitted_record_ids(self) -> tuple[str, ...]:
        return tuple(item.record_id for item in self.admitted)


@dataclass(frozen=True, slots=True)
class CandidateSet:
    search_range_cm1: tuple[float, float]
    candidates: tuple[PeakCandidate, ...]
    config: CandidateDiscoveryConfig
    record_ids: tuple[str, ...]
    record_digests: tuple[RecordContentDigest, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SelectedRegion:
    region_id: str
    bounds_cm1: tuple[float, float]
    candidate_ids: tuple[str, ...]
    selection_origin: Literal["automatic", "manual", "cli_plan", "migrated"]
    rationale: str


@dataclass(frozen=True, slots=True)
class ModelChoice:
    family: ModelFamily
    component_count: int

    def __post_init__(self) -> None:
        _require_literal("family", self.family, get_args(ModelFamily))
        if type(self.component_count) is not int or self.component_count < 1:
            raise ValueError("component_count must be a positive integer.")


@dataclass(frozen=True, slots=True)
class ResidualDiagnostics:
    mean_standardized: float
    std_standardized: float
    lag1_autocorrelation: float | None
    max_abs_standardized: float
    unresolved_peak_count: int
    flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VoltageMatrixRow:
    matrix_id: str
    spot_id: str
    voltage: float
    record_id: str
    canonical_filepath: str
    row_status: VoltageMatrixRowStatus

    def __post_init__(self) -> None:
        _require_sha256("matrix_id", self.matrix_id)
        _require_literal("row_status", self.row_status, get_args(VoltageMatrixRowStatus))
        if not self.spot_id or not self.record_id or not self.canonical_filepath:
            raise ValueError("Matrix rows require non-empty spot, record, and filepath identities.")

    @property
    def voltage_hex(self) -> str:
        value = np.float64(self.voltage)
        if value == 0.0:
            value = np.float64(0.0)
        return float(value).hex()

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return (self.matrix_id, self.spot_id, self.voltage_hex, self.record_id)


@dataclass(frozen=True, slots=True)
class VoltageMatrixExclusion:
    region_id: str
    canonical_parent: str
    reference_id: str
    status: MatrixExclusionStatus
    reason: str

    def __post_init__(self) -> None:
        _require_literal("status", self.status, get_args(MatrixExclusionStatus))
        if not all((self.region_id, self.canonical_parent, self.reference_id, self.reason)):
            raise ValueError("Matrix exclusions require complete scalar provenance.")


@dataclass(frozen=True, slots=True)
class VoltageMatrixQCCell:
    matrix_id: str
    spot_id: str
    voltage: float
    status: QCCellStatus
    record_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        record_ids = _typed_tuple("record_ids", self.record_ids, str)
        if any(not record_id for record_id in record_ids):
            raise ValueError("QC cell record IDs must be non-empty.")
        object.__setattr__(self, "record_ids", record_ids)
        _require_sha256("matrix_id", self.matrix_id)
        _finite_float("voltage", self.voltage)
        _require_literal("status", self.status, get_args(QCCellStatus))
        if not self.spot_id:
            raise ValueError("QC cells require a spot_id.")
        if self.status == "missing_expected_voltage" and self.record_ids:
            raise ValueError("A missing QC cell cannot contain record IDs.")
        if self.status == "observed" and len(self.record_ids) != 1:
            raise ValueError("An observed QC cell requires exactly one record ID.")
        if self.status == "duplicate_replicate" and len(self.record_ids) < 2:
            raise ValueError("A duplicate QC cell requires at least two record IDs.")


@dataclass(frozen=True, slots=True)
class VoltageMatrixInputError:
    canonical_parent: str
    record_id: str
    field: str
    reason: str

    def __post_init__(self) -> None:
        if not all((self.canonical_parent, self.record_id, self.field, self.reason)):
            raise ValueError("Matrix input errors require complete scalar provenance.")


@dataclass(frozen=True, slots=True, eq=False)
class VoltageSetMatrix:
    matrix_id: str
    matrix_input_sha256: str | None
    region_id: str
    region_bounds_cm1: tuple[float, float]
    canonical_parent: str
    selected_candidate_ids: tuple[str, ...]
    rows: tuple[VoltageMatrixRow, ...]
    exclusions: tuple[VoltageMatrixExclusion, ...]
    qc_cells: tuple[VoltageMatrixQCCell, ...]
    status: VoltageMatrixStatus
    input_errors: tuple[VoltageMatrixInputError, ...]
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    active_mask: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.region_bounds_cm1, (str, bytes)):
            raise TypeError("region_bounds_cm1 must be an iterable of numeric values.")
        try:
            region_bounds = tuple(self.region_bounds_cm1)
        except TypeError as exc:
            raise TypeError("region_bounds_cm1 must be an iterable of numeric values.") from exc
        if len(region_bounds) != 2:
            raise ValueError("region_bounds_cm1 must contain exactly two values.")
        selected_candidate_ids = _typed_tuple("selected_candidate_ids", self.selected_candidate_ids, str)
        if any(not candidate_id for candidate_id in selected_candidate_ids):
            raise ValueError("selected_candidate_ids must contain only non-empty values.")
        collections = {
            "rows": _typed_tuple("rows", self.rows, VoltageMatrixRow),
            "exclusions": _typed_tuple("exclusions", self.exclusions, VoltageMatrixExclusion),
            "qc_cells": _typed_tuple("qc_cells", self.qc_cells, VoltageMatrixQCCell),
            "input_errors": _typed_tuple("input_errors", self.input_errors, VoltageMatrixInputError),
        }
        object.__setattr__(self, "region_bounds_cm1", region_bounds)
        object.__setattr__(self, "selected_candidate_ids", selected_candidate_ids)
        for name, items in collections.items():
            object.__setattr__(self, name, items)

        _require_sha256("matrix_id", self.matrix_id)
        _require_literal("status", self.status, get_args(VoltageMatrixStatus))
        lower, upper = self.region_bounds_cm1
        if not np.isfinite(lower) or not np.isfinite(upper) or not lower < upper:
            raise ValueError("region_bounds_cm1 must contain finite increasing bounds.")
        if not self.region_id or not self.canonical_parent:
            raise ValueError("Voltage matrices require region and parent identities.")
        if any(row.matrix_id != self.matrix_id for row in self.rows):
            raise ValueError("Every numerical row must reference its containing matrix_id.")
        def row_sort_key(row: VoltageMatrixRow) -> tuple[int, float, str, str]:
            if row.row_status == "individual_only_nonfinite_voltage":
                return (2, 0.0, row.canonical_filepath, row.record_id)
            row_class = 1 if row.row_status == "individual_only_non_applied" else 0
            voltage = float(np.float64(0.0 if row.voltage == 0.0 else row.voltage))
            return (row_class, voltage, row.canonical_filepath, row.record_id)
        if tuple(sorted(self.rows, key=row_sort_key)) != self.rows:
            raise ValueError("Matrix rows must use canonical actual-record order.")
        if any(cell.matrix_id != self.matrix_id for cell in self.qc_cells):
            raise ValueError("Every QC cell must reference its containing matrix_id.")
        if self.status == "input_integrity_error":
            if self.matrix_input_sha256 is not None or not self.input_errors:
                raise ValueError("An input_integrity_error requires errors and no input digest.")
        else:
            _require_sha256("matrix_input_sha256", self.matrix_input_sha256)
            if self.input_errors:
                raise ValueError("A valid matrix cannot contain input errors.")

        arrays = {
            "x": _owned_readonly_array(self.x, np.dtype(np.float64)),
            "y": _owned_readonly_array(self.y, np.dtype(np.float64)),
            "sigma": _owned_readonly_array(self.sigma, np.dtype(np.float64)),
            "active_mask": _owned_readonly_array(self.active_mask, np.dtype(np.bool_)),
        }
        shape = arrays["x"].shape
        if len(shape) != 2 or shape[0] != len(self.rows) or any(
            array.shape != shape for array in arrays.values()
        ):
            raise ValueError("x, y, sigma, and active_mask must share a two-dimensional row shape.")
        if shape[1] == 0 or (shape[0] and np.any(~np.any(arrays["active_mask"], axis=1))):
            raise ValueError("Every actual row requires at least one active point.")
        active = arrays["active_mask"]
        if any(not np.all(np.isfinite(arrays[name][active])) for name in ("x", "y", "sigma")):
            raise ValueError("Active x, y, and sigma values must be finite.")
        if np.any(arrays["sigma"][active] <= 0.0):
            raise ValueError("Active sigma values must be strictly positive.")
        inactive = ~active
        if any(not np.all(np.isnan(arrays[name][inactive])) for name in ("x", "y", "sigma")):
            raise ValueError("Inactive numerical padding must contain only NaN.")
        for name, array in arrays.items():
            object.__setattr__(self, name, array)

    @property
    def scalar_identity(self) -> tuple[str, str | None]:
        return (self.matrix_id, self.matrix_input_sha256)


@dataclass(frozen=True, slots=True, order=True)
class CenterCovarianceOrderEntry:
    matrix_id: str
    spot_id: str
    voltage_hex: str
    record_id: str
    candidate_id: str
    component_id: str

    def __post_init__(self) -> None:
        _require_sha256("matrix_id", self.matrix_id)
        if not all((self.spot_id, self.voltage_hex, self.record_id, self.candidate_id, self.component_id)):
            raise ValueError("Center covariance order entries require complete identities.")

    @property
    def identity(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.matrix_id,
            self.spot_id,
            self.voltage_hex,
            self.record_id,
            self.candidate_id,
            self.component_id,
        )


@dataclass(frozen=True, slots=True, eq=False)
class CenterCovariance:
    values: np.ndarray
    order: tuple[CenterCovarianceOrderEntry, ...]
    source: str
    method: str
    condition_number: float

    def __post_init__(self) -> None:
        order = _typed_tuple("order", self.order, CenterCovarianceOrderEntry)
        values = _owned_readonly_array(self.values, np.dtype(np.float64))
        _validate_covariance("center covariance", values, len(order))
        identities = tuple(entry.identity for entry in order)
        if len(set(identities)) != len(identities):
            raise ValueError("Center covariance canonical order cannot contain duplicate identities.")
        if self.source != "winning_full_native_grid_weighted_jacobian":
            raise ValueError("Center covariance source must identify the winning full native-grid Jacobian.")
        if not self.method:
            raise ValueError("Center covariance requires a method.")
        _finite_float("condition_number", self.condition_number)
        if self.condition_number < 0.0:
            raise ValueError("condition_number cannot be negative.")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "values", values)

    @property
    def scalar_identity(self) -> tuple[tuple[str, str, str, str, str, str], ...]:
        return tuple(entry.identity for entry in self.order)


@dataclass(frozen=True, slots=True)
class MatrixFitProvenance:
    matrix_id: str
    matrix_input_sha256: str
    assessment_input_sha256: str
    choice_id: str
    fit_status: FitStatus
    decision_status: DecisionStatus
    objective_row_ids: tuple[tuple[str, str, str, str], ...]
    center_covariance: CenterCovariance | None
    covariance_method: str | None
    covariance_source: str | None
    used_all_active_native_points: bool
    center_covariance_axis_ids: tuple[tuple[str, str, str, str, str, str], ...] = ()

    def __post_init__(self) -> None:
        try:
            objective_row_ids = tuple(tuple(row_id) for row_id in self.objective_row_ids)
        except TypeError as exc:
            raise TypeError("objective_row_ids must be an iterable of row identity tuples.") from exc
        if any(
            len(row_id) != 4
            or any(not isinstance(value, str) or not value for value in row_id)
            for row_id in objective_row_ids
        ):
            raise TypeError("objective_row_ids must contain complete four-string row identities.")
        if len(set(objective_row_ids)) != len(objective_row_ids):
            raise ValueError("objective_row_ids cannot contain duplicate identities.")
        if any(row_id[0] != self.matrix_id for row_id in objective_row_ids):
            raise ValueError("objective_row_ids must reference the fitted matrix_id.")
        object.__setattr__(self, "objective_row_ids", objective_row_ids)
        try:
            center_covariance_axis_ids = tuple(
                tuple(axis_id) for axis_id in self.center_covariance_axis_ids
            )
        except TypeError as exc:
            raise TypeError(
                "center_covariance_axis_ids must be an iterable of axis identity tuples."
            ) from exc
        if any(
            len(axis_id) != 6
            or any(not isinstance(value, str) or not value for value in axis_id)
            for axis_id in center_covariance_axis_ids
        ):
            raise TypeError(
                "center_covariance_axis_ids must contain complete six-string axis identities."
            )
        if len(set(center_covariance_axis_ids)) != len(center_covariance_axis_ids):
            raise ValueError("center_covariance_axis_ids cannot contain duplicate identities.")
        object.__setattr__(
            self, "center_covariance_axis_ids", center_covariance_axis_ids
        )

        _require_sha256("matrix_id", self.matrix_id)
        _require_sha256("matrix_input_sha256", self.matrix_input_sha256)
        _require_sha256("assessment_input_sha256", self.assessment_input_sha256)
        _require_literal("fit_status", self.fit_status, get_args(FitStatus))
        _require_literal("decision_status", self.decision_status, get_args(DecisionStatus))
        if not self.choice_id:
            raise ValueError("Matrix fit provenance requires a choice_id.")
        if self.fit_status == "fit_success" and not self.used_all_active_native_points:
            raise ValueError("Successful global fits must use all active native points.")
        if self.center_covariance is not None:
            if self.covariance_method != self.center_covariance.method:
                raise ValueError("Covariance method provenance does not match the center covariance.")
            if self.covariance_source != self.center_covariance.source:
                raise ValueError("Covariance source provenance does not match the center covariance.")
            if not center_covariance_axis_ids:
                raise ValueError(
                    "Center covariance requires explicit full axis provenance."
                )
            if center_covariance_axis_ids != self.center_covariance.scalar_identity:
                raise ValueError(
                    "Center covariance axis provenance must equal its scalar identity exactly."
                )
            if any(axis_id[0] != self.matrix_id for axis_id in center_covariance_axis_ids):
                raise ValueError("Center covariance axes must reference the fitted matrix_id.")
            first_row = objective_row_ids[0] if objective_row_ids else None
            first_suffixes: tuple[tuple[str, str], ...] = ()
            if first_row is not None:
                first_suffixes = tuple(
                    axis_id[4:]
                    for axis_id in center_covariance_axis_ids
                    if axis_id[:4] == first_row
                )
            expected_axis_ids = tuple(
                row_id + suffix
                for row_id in objective_row_ids
                for suffix in first_suffixes
            )
            if (
                not first_suffixes
                or len(set(first_suffixes)) != len(first_suffixes)
                or center_covariance_axis_ids != expected_axis_ids
            ):
                raise ValueError(
                    "Center covariance candidate/component axes must be grouped in "
                    "objective_row_ids order with one consistent suffix sequence."
                )
        elif self.covariance_method is not None or self.covariance_source is not None:
            raise ValueError("Unavailable covariance cannot claim method or source provenance.")
        elif center_covariance_axis_ids:
            raise ValueError("Unavailable covariance cannot claim axis provenance.")


@dataclass(frozen=True, slots=True)
class AssessmentOperationResult:
    region_id: str
    status: AssessmentOperationStatus
    generation: int
    assessment_input_sha256: str | None
    message: str

    def __post_init__(self) -> None:
        _require_literal("status", self.status, get_args(AssessmentOperationStatus))
        if not self.region_id or not self.message:
            raise ValueError("Assessment operations require a region_id and status message.")
        if self.generation < 0:
            raise ValueError("Assessment operation generation cannot be negative.")
        _require_sha256(
            "assessment_input_sha256",
            self.assessment_input_sha256,
            optional=True,
        )


@dataclass(frozen=True, slots=True, order=True)
class SlopeCovarianceOrderEntry:
    region_id: str
    matrix_id: str
    selected_choice_id: str
    candidate_id: str
    component_id: str
    spot_id: str

    def __post_init__(self) -> None:
        _require_sha256("matrix_id", self.matrix_id)
        if not all((self.region_id, self.selected_choice_id, self.candidate_id, self.component_id, self.spot_id)):
            raise ValueError("Slope covariance order entries require complete identities.")

    @property
    def identity(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.region_id,
            self.matrix_id,
            self.selected_choice_id,
            self.candidate_id,
            self.component_id,
            self.spot_id,
        )


@dataclass(frozen=True, slots=True, eq=False)
class SlopeCovariance:
    values: np.ndarray
    order: tuple[SlopeCovarianceOrderEntry, ...]
    source: str
    interval_type: str

    def __post_init__(self) -> None:
        order = _typed_tuple("order", self.order, SlopeCovarianceOrderEntry)
        values = _owned_readonly_array(self.values, np.dtype(np.float64))
        _validate_covariance("slope covariance", values, len(order))
        identities = tuple(entry.identity for entry in order)
        if len(set(identities)) != len(identities):
            raise ValueError("Slope covariance canonical order cannot contain duplicate identities.")
        if self.source != "center_covariance_gls_propagation":
            raise ValueError("Slope covariance source must be center_covariance_gls_propagation.")
        if self.interval_type != "local-linear correlated-covariance 95% interval":
            raise ValueError("Slope covariance interval type must disclose its local-linear approximation.")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "values", values)

    @property
    def scalar_identity(self) -> tuple[tuple[str, str, str, str, str, str], ...]:
        return tuple(entry.identity for entry in self.order)


@dataclass(frozen=True, slots=True)
class SpotSlopeResult:
    region_id: str
    matrix_id: str
    selected_choice_id: str
    candidate_id: str
    component_id: str
    spot_id: str
    status: SlopeStatus
    method: str
    voltage_count: int
    slope: float | None = None
    standard_error: float | None = None
    interval_95: tuple[float, float] | None = None
    interval_type: str | None = None
    uncertainty_unavailable_reason: str | None = None
    inference: SlopeInference | None = None

    def __post_init__(self) -> None:
        if self.interval_95 is not None:
            object.__setattr__(self, "interval_95", tuple(self.interval_95))
        _require_sha256("matrix_id", self.matrix_id)
        _require_literal("status", self.status, get_args(SlopeStatus))
        if not all((self.region_id, self.selected_choice_id, self.candidate_id, self.component_id, self.spot_id, self.method)):
            raise ValueError("Slope results require complete scalar identity and method.")
        if self.voltage_count < 0:
            raise ValueError("voltage_count cannot be negative.")
        _finite_float("slope", self.slope, optional=True)
        _finite_float("standard_error", self.standard_error, optional=True)
        if self.standard_error is not None and self.standard_error < 0.0:
            raise ValueError("standard_error cannot be negative.")
        if self.interval_95 is not None:
            if len(self.interval_95) != 2 or not all(np.isfinite(self.interval_95)) or self.interval_95[0] > self.interval_95[1]:
                raise ValueError("interval_95 must contain finite ordered bounds.")
        if self.status == "slope_included":
            if self.voltage_count < 3 or self.slope is None or self.standard_error is None or self.interval_95 is None:
                raise ValueError("slope_included requires three voltages, a finite estimate, standard_error, and interval.")
            if self.method != "correlated_gls" or self.interval_type != "local-linear correlated-covariance 95% interval":
                raise ValueError("slope_included requires correlated GLS and the disclosed interval type.")
        else:
            if self.standard_error is not None or self.interval_95 is not None or self.interval_type is not None:
                raise ValueError("Ineligible or unavailable slopes cannot expose standard_error or an interval.")
            if not self.uncertainty_unavailable_reason:
                raise ValueError("Ineligible or unavailable slopes require an uncertainty reason.")
        if self.inference is not None:
            if not isinstance(self.inference, SlopeInference):
                raise TypeError("inference must be a SlopeInference contract.")
            self.inference.validate_result(
                self.method, self.interval_type, self.interval_95 is not None, self.voltage_count
            )

    @property
    def identity(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.region_id,
            self.matrix_id,
            self.selected_choice_id,
            self.candidate_id,
            self.component_id,
            self.spot_id,
        )


@dataclass(frozen=True, slots=True)
class AggregateSlopeResult:
    region_id: str
    candidate_id: str
    component_id: str
    status: AggregateSlopeStatus
    method: str
    valid_spot_count: int
    total_spot_count: int
    mean_slope: float | None = None
    standard_error: float | None = None
    interval_95: tuple[float, float] | None = None
    interval_type: str | None = None
    uncertainty_unavailable_reason: str | None = None
    between_spot_sd: float | None = None
    inference: SlopeInference | None = None
    aggregation: AggregateProvenance | None = None

    def __post_init__(self) -> None:
        if self.interval_95 is not None:
            object.__setattr__(self, "interval_95", tuple(self.interval_95))
        _require_literal("status", self.status, get_args(AggregateSlopeStatus))
        if not all((self.region_id, self.candidate_id, self.component_id, self.method)):
            raise ValueError("Aggregate slopes require complete scalar identity and method.")
        if self.valid_spot_count < 0 or self.total_spot_count < self.valid_spot_count:
            raise ValueError("Spot counts must satisfy 0 <= valid <= total.")
        for name in ("mean_slope", "standard_error", "between_spot_sd"):
            _finite_float(name, getattr(self, name), optional=True)
        if self.standard_error is not None and self.standard_error < 0.0:
            raise ValueError("standard_error cannot be negative.")
        if self.between_spot_sd is not None and self.between_spot_sd < 0.0:
            raise ValueError("between_spot_sd cannot be negative.")
        if self.interval_95 is not None:
            if len(self.interval_95) != 2 or not all(np.isfinite(self.interval_95)) or self.interval_95[0] > self.interval_95[1]:
                raise ValueError("interval_95 must contain finite ordered bounds.")
        if self.status == "aggregate_slope_unavailable_no_valid_spots":
            if self.valid_spot_count != 0 or any(value is not None for value in (self.mean_slope, self.standard_error, self.interval_95, self.between_spot_sd)):
                raise ValueError("No-valid-spots aggregates cannot expose estimates or intervals.")
            if self.uncertainty_unavailable_reason != "no_valid_spot_slopes":
                raise ValueError("No-valid-spots aggregates require reason no_valid_spot_slopes.")
        elif self.status == "aggregate_slope_unavailable_incompatible_targets":
            if self.valid_spot_count < 1 or self.method != "none" or any(
                value is not None for value in (
                    self.mean_slope, self.standard_error, self.interval_95,
                    self.interval_type, self.between_spot_sd, self.inference, self.aggregation,
                )
            ):
                raise ValueError("Incompatible-target aggregates cannot expose estimates, intervals, or aggregation annotations.")
            if self.uncertainty_unavailable_reason != "incompatible_target_mappings":
                raise ValueError("Incompatible-target aggregates require reason incompatible_target_mappings.")
        elif self.status == "aggregate_slope_available":
            if self.valid_spot_count < 2 or self.mean_slope is None or self.standard_error is None or self.interval_95 is None:
                raise ValueError("An available aggregate interval requires at least two valid spots and complete interval values.")
            if self.interval_type != "local-linear correlated-covariance 95% interval":
                raise ValueError("Available aggregate slope requires the disclosed interval type.")
        elif self.status == "aggregate_slope_single_spot":
            if self.valid_spot_count != 1 or self.mean_slope is None or self.between_spot_sd is not None:
                raise ValueError("A single-spot aggregate requires one point estimate and no between-spot SD.")
            if self.standard_error is None and self.uncertainty_unavailable_reason != "single_spot_uncertainty_unavailable":
                raise ValueError("Unavailable single-spot uncertainty requires its precise reason.")
        else:
            if self.valid_spot_count < 1 or self.mean_slope is None or self.standard_error is not None or self.interval_95 is not None:
                raise ValueError("CI-unavailable aggregates retain only a finite point estimate.")
            if self.uncertainty_unavailable_reason != "correlated_covariance_unavailable":
                raise ValueError("CI-unavailable aggregates require reason correlated_covariance_unavailable.")
        if self.inference is not None:
            if not isinstance(self.inference, SlopeInference):
                raise TypeError("inference must be a SlopeInference contract.")
            self.inference.validate_result(
                self.method, self.interval_type, self.interval_95 is not None, None
            )
        if self.aggregation is not None:
            if not isinstance(self.aggregation, AggregateProvenance):
                raise TypeError("aggregation must be an AggregateProvenance contract.")
            if len(self.aggregation.ordered_member_ids) != self.valid_spot_count:
                raise ValueError("Aggregate provenance member count must match valid_spot_count.")


MANDATORY_GALLERY_FIGURE_NAMES = (
    "voltage-matrix-qc",
    "global-model-evidence",
    "spot-slope-small-multiples",
    "aggregate-slope-forest",
)
OPTIONAL_GALLERY_FIGURE_NAMES = (
    "representative-fit-residual",
    "global-fit-voltage-set",
    "joint-component-overlay",
    "joint-center-voltage",
)


@dataclass(frozen=True, slots=True)
class GalleryManifestEntry:
    region_id: str
    figure_name: str
    mandatory: bool
    rendered: bool

    def __post_init__(self) -> None:
        allowed = MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
        _require_literal("figure_name", self.figure_name, allowed)
        if not self.region_id:
            raise ValueError("Gallery manifest entries require a region_id.")
        if self.mandatory != (self.figure_name in MANDATORY_GALLERY_FIGURE_NAMES):
            raise ValueError("Gallery manifest mandatory flag must match the stable figure-key domain.")


@dataclass(frozen=True, slots=True)
class GalleryOmission:
    region_id: str
    figure_name: str
    reason: str
    mandatory: bool

    def __post_init__(self) -> None:
        allowed = MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
        _require_literal("figure_name", self.figure_name, allowed)
        if not self.region_id or not self.reason:
            raise ValueError("Gallery omissions require region and reason values.")
        if self.mandatory != (self.figure_name in MANDATORY_GALLERY_FIGURE_NAMES):
            raise ValueError("Gallery omission mandatory flag must match the stable figure-key domain.")


@dataclass(frozen=True, slots=True)
class GalleryBuildResult:
    status: GalleryStatus
    figures: Mapping[tuple[str, str], Any]
    ordered_manifest: tuple[GalleryManifestEntry, ...]
    omissions: tuple[GalleryOmission, ...]

    def __post_init__(self) -> None:
        ordered_manifest = _typed_tuple(
            "ordered_manifest", self.ordered_manifest, GalleryManifestEntry
        )
        omissions = _typed_tuple("omissions", self.omissions, GalleryOmission)
        _require_literal("status", self.status, get_args(GalleryStatus))
        figures = dict(self.figures)
        allowed = MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
        for key in figures:
            if not isinstance(key, tuple) or len(key) != 2 or not key[0] or key[1] not in allowed:
                raise ValueError("Gallery figures must use stable (region_id, figure_name) keys.")
        object.__setattr__(self, "figures", MappingProxyType(figures))
        object.__setattr__(self, "ordered_manifest", ordered_manifest)
        object.__setattr__(self, "omissions", omissions)


NUMERICAL_RECOVERY_REASONS = frozenset(
    {
        "multi_start_no_common_basin",
        "multi_start_excess_center_spread",
        "multi_start_excess_fwhm_spread",
        "matrix_fit_failed",
    }
)
FAILED_FIT_DOWNSTREAM_REASONS = frozenset(
    {
        "chi_square_undefined",
        "aicc_undefined",
        "nonfinite_information_criterion",
        "ill_conditioned_covariance",
    }
)


WarningEvidenceStatus = Literal["measured", "not_computed", "covariance_unavailable"]


@dataclass(frozen=True, slots=True)
class WarningEvidence:
    """The observation behind one fit warning, with the rule it was judged by.

    ``subject`` names where it occurred (a fit row and/or component, or the
    whole model). ``lower``/``upper`` give the admissible range of
    ``observed``; either may be ``None`` when the rule is one-sided. A value
    that could not be computed carries ``observed=None`` and a non-measured
    ``status`` instead of a placeholder number.
    """

    code: str
    subject: str
    quantity: str
    observed: float | None
    lower: float | None = None
    upper: float | None = None
    status: WarningEvidenceStatus = "measured"

    def __post_init__(self) -> None:
        if not self.code or not self.subject or not self.quantity:
            raise ValueError("WarningEvidence requires a code, subject and quantity.")
        _require_literal("status", self.status, get_args(WarningEvidenceStatus))
        for name in ("observed", "lower", "upper"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"WarningEvidence.{name} must be a number or None.")
            if not np.isfinite(value):
                raise ValueError(f"WarningEvidence.{name} must be finite or None.")
            object.__setattr__(self, name, float(value))
        if (self.observed is None) == (self.status == "measured"):
            raise ValueError("Only a measured WarningEvidence carries an observed value.")


@dataclass(frozen=True, slots=True)
class ModelAssessment:
    choice: ModelChoice
    record_count: int
    n_points: int
    n_parameters: int
    neg2_log_likelihood: float | None
    aic: float | None
    aicc: float | None
    bic: float | None
    covariance_condition: float | None
    eligible: bool
    rejection_reasons: tuple[str, ...]
    residuals: tuple[ResidualDiagnostics, ...]
    chi2: float | None = None
    chi2_dof: int | None = None
    reduced_chi2: float | None = None
    chi2_p_value: float | None = None
    fit_status: FitStatus | None = None
    matrix_fit_provenance: tuple[MatrixFitProvenance, ...] = ()
    warning_codes: tuple[str, ...] = ()
    warning_evidence: tuple[WarningEvidence, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "warning_codes", _typed_tuple("warning_codes", self.warning_codes, str))
        object.__setattr__(
            self, "warning_evidence",
            _typed_tuple("warning_evidence", self.warning_evidence, WarningEvidence),
        )
        rejection_reasons = _typed_tuple(
            "rejection_reasons", self.rejection_reasons, str
        )
        residuals = _typed_tuple("residuals", self.residuals, ResidualDiagnostics)
        matrix_fit_provenance = _typed_tuple(
            "matrix_fit_provenance", self.matrix_fit_provenance, MatrixFitProvenance
        )
        object.__setattr__(self, "rejection_reasons", rejection_reasons)
        object.__setattr__(self, "residuals", residuals)
        object.__setattr__(self, "matrix_fit_provenance", matrix_fit_provenance)
        if self.fit_status is not None:
            _require_literal("fit_status", self.fit_status, get_args(FitStatus))


def is_numerically_recoverable(assessment: ModelAssessment) -> bool:
    """Return whether more unchanged optimizer rounds can address a rejection."""
    reasons = frozenset(assessment.rejection_reasons)
    if not assessment.matrix_fit_provenance or not reasons:
        return False
    allowed = NUMERICAL_RECOVERY_REASONS
    if reasons & NUMERICAL_RECOVERY_REASONS:
        # Unstable fits can also violate parameter-quality gates. Retrying does
        # not waive those gates; they must still pass on the resulting fit.
        allowed = allowed | {
            "width_out_of_bounds",
            "insufficient_component_separation",
            "below_minimum_prominence",
            "center_at_or_outside_bound",
            "active_parameter_bound",
            "component_identity_ambiguous",
            "ill_conditioned_covariance",
        }
    if assessment.fit_status == "fit_failed":
        allowed = allowed | FAILED_FIT_DOWNSTREAM_REASONS
    return reasons <= allowed


@dataclass(frozen=True, slots=True)
class ComponentRecommendation:
    region_id: str
    status: DecisionStatus
    recommendation: ModelChoice | None
    assessments: tuple[ModelAssessment, ...]
    rationale: str
    assessment_operation: AssessmentOperationStatus = "ready"
    assessment_input_sha256: str | None = None
    warning_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "warning_codes", _typed_tuple("warning_codes", self.warning_codes, str))
        assessments = _typed_tuple("assessments", self.assessments, ModelAssessment)
        object.__setattr__(self, "assessments", assessments)
        _require_literal(
            "assessment_operation",
            self.assessment_operation,
            get_args(AssessmentOperationStatus),
        )
        _require_literal("status", self.status, get_args(DecisionStatus))
        _require_sha256(
            "assessment_input_sha256",
            self.assessment_input_sha256,
            optional=True,
        )


@dataclass(frozen=True, slots=True)
class FinalRegionDecision:
    region_id: str
    choice: ModelChoice
    origin: Literal[
        "analyst_accept",
        "analyst_override",
        "cli_auto_unambiguous",
        "cli_plan",
        "migrated",
    ]
    override_reason: str | None
    decided_by: str | None
    decided_at: str | None
    peak_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = _typed_tuple("peak_names", self.peak_names, str)
        if names and len(names) != self.choice.component_count:
            raise ValueError("peak_names must contain one name per fitted component.")
        names = tuple(name.strip() for name in names)
        object.__setattr__(self, "peak_names", names if any(names) else ())

    def peak_name(self, component_id: str) -> str:
        """Look up a display annotation by fixed fitted slot, not chemical identity."""
        for index, name in enumerate(self.peak_names):
            if component_id.startswith(f"component-{index}-"):
                return name
        return ""


@dataclass(frozen=True, slots=True)
class AnalysisPlanDraft:
    schema_version: Literal[1, 2]
    lifecycle: DraftLifecycle
    acquisition_profile: AcquisitionProfile
    candidates: CandidateSet | None
    suggested_regions: tuple[SelectedRegion, ...]
    selected_regions: tuple[SelectedRegion, ...]
    recommendations: tuple[ComponentRecommendation, ...]
    partial_decisions: tuple[FinalRegionDecision, ...]
    preprocessing_provenance: FrozenJsonMap
    content_sha256: str


@dataclass(frozen=True, slots=True)
class ResolvedAnalysisPlan:
    schema_version: Literal[1, 2]
    acquisition_profile: AcquisitionProfile
    candidates: CandidateSet
    selected_regions: tuple[SelectedRegion, ...]
    recommendations: tuple[ComponentRecommendation, ...]
    final_decisions: tuple[FinalRegionDecision, ...]
    preprocessing_provenance: FrozenJsonMap
    content_sha256: str

    @property
    def lifecycle(self) -> Literal["resolved"]:
        return "resolved"


@dataclass(frozen=True, slots=True)
class ParameterUncertainty:
    name: str
    standard_error: float


@dataclass(slots=True)
class PeakComponentFit:
    component_id: str
    candidate_id: str | None
    height: float
    center_cm1: float
    sigma_cm1: float | None
    eta: float | None
    asymmetry: float | None
    fwhm_cm1: float
    standard_errors: tuple[ParameterUncertainty, ...]
    power: float | None = None
    ratio: float | None = None


@dataclass(slots=True)
class FitResult:
    filepath: str
    region_id: str
    region_bounds_cm1: tuple[float, float]
    model_family: ModelFamily
    components: tuple[PeakComponentFit, ...]
    parameter_order: tuple[str, ...]
    covariance: np.ndarray | None
    success: bool
    error: str | None
    voltage: float = 0.0
    voltage_label: str = ""
    is_voltage_applied: bool = True
    spot_folder: str = ""
    spot_letter: str | None = None
    metal_group: str | None = None
    compound: str | None = None
    rmse: float | None = None
    r2_like: float | None = None
    reduced_chi2: float | None = None
    neg2_log_likelihood: float | None = None
    aic: float | None = None
    aicc: float | None = None
    bic: float | None = None
    background_method: str | None = None
    background_score: float | None = None
    baseline_provenance: FrozenJsonMap = ()
    likelihood: str = "estimated_noise_gaussian"
    x_roi: np.ndarray | None = None
    y_roi: np.ndarray | None = None
    fitted_y: np.ndarray | None = None
    x_corrected: np.ndarray | None = None
    y_corrected: np.ndarray | None = None
    sigma: np.ndarray | None = None
    fit_mask: np.ndarray | None = None
    baseline: np.ndarray | None = None
    fit_strategy: Literal["individual", "global_voltage_set"] = "individual"
    global_fit_id: str | None = None
    global_shared_parameters: FrozenJsonMap = ()
    warnings: tuple[str, ...] = ()
    diagnostics: FrozenJsonMap = ()
    peak_prediction: np.ndarray | None = None
    background_prediction: np.ndarray | None = None


@dataclass(slots=True)
class SpectralRecord:
    filepath: str
    datetime: Optional[datetime]
    voltage: float
    suffix: int
    spot_folder: str
    spot_letter: Optional[str]
    wavenumbers: np.ndarray
    intensities: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    admission_binding: ProducerAdmissionBinding | None = None

    def __post_init__(self) -> None:
        if self.admission_binding is not None and not isinstance(
            self.admission_binding, ProducerAdmissionBinding
        ):
            raise TypeError(
                "SpectralRecord admission_binding must be a ProducerAdmissionBinding."
            )


def native_record_content_sha256(record: SpectralRecord) -> str:
    """Hash the established parsed-native ``spectral-record-content/v1`` projection."""
    x = np.ascontiguousarray(np.asarray(record.wavenumbers, dtype=np.float64))
    y = np.ascontiguousarray(np.asarray(record.intensities, dtype=np.float64))
    metadata = {
        key: record.metadata[key]
        for key in NATIVE_CONTENT_METADATA_FIELDS
        if key in record.metadata
    }
    payload = {
        "schema": SPECTRAL_RECORD_CONTENT_SCHEMA,
        "record_id": record.filepath,
        "datetime": record.datetime.isoformat() if record.datetime else None,
        "voltage": float(record.voltage),
        "suffix": int(record.suffix),
        "spot_folder": record.spot_folder,
        "spot_letter": record.spot_letter,
        "metadata": metadata,
        "x_float64_le_hex": x.astype("<f8", copy=False).tobytes().hex(),
        "y_float64_le_hex": y.astype("<f8", copy=False).tobytes().hex(),
    }
    return canonical_sha256(payload)


def verify_record_admission_binding(record: SpectralRecord) -> None:
    """Verify a loaded record's binding without consulting its source path."""
    binding = record.admission_binding
    if binding is None:
        raise ValueError("SpectralRecord admission binding is required.")
    if not isinstance(binding, ProducerAdmissionBinding):
        raise TypeError(
            "SpectralRecord admission_binding must be a ProducerAdmissionBinding."
        )
    if binding.record_id != record.filepath:
        raise ValueError("SpectralRecord filepath differs from its admission binding.")
    native_sha256 = native_record_content_sha256(record)
    if native_sha256 != binding.native_content_sha256:
        raise ValueError("SpectralRecord native content differs from its admission binding.")


@dataclass(slots=True)
class RegionAnalysisResult:
    region: SelectedRegion
    recommendation: ComponentRecommendation
    final_decision: FinalRegionDecision
    fits: tuple[FitResult, ...]
    summaries: Mapping[str, Any]
    voltage_matrices: tuple[VoltageSetMatrix, ...] = ()
    spot_slopes: tuple[SpotSlopeResult, ...] = ()
    slope_covariance: SlopeCovariance | None = None
    aggregate_slopes: tuple[AggregateSlopeResult, ...] = ()
    final_fit_provenance: tuple[MatrixFitProvenance, ...] = ()

    def __post_init__(self) -> None:
        fits = _typed_tuple("fits", self.fits, FitResult)
        summaries = _string_key_mapping_snapshot("summaries", self.summaries)
        voltage_matrices = _typed_tuple(
            "voltage_matrices", self.voltage_matrices, VoltageSetMatrix
        )
        spot_slopes = _typed_tuple("spot_slopes", self.spot_slopes, SpotSlopeResult)
        aggregate_slopes = _typed_tuple(
            "aggregate_slopes", self.aggregate_slopes, AggregateSlopeResult
        )
        self.fits = fits
        self.summaries = summaries
        self.voltage_matrices = voltage_matrices
        self.spot_slopes = spot_slopes
        self.aggregate_slopes = aggregate_slopes
        self.final_fit_provenance = _typed_tuple(
            "final_fit_provenance", self.final_fit_provenance, MatrixFitProvenance
        )
        region_id = self.region.region_id
        if self.recommendation.region_id != region_id:
            raise ValueError("Staged region recommendation does not match the region.")
        if self.final_decision.region_id != region_id:
            raise ValueError("Staged region decision does not match the region.")
        if any(fit.region_id != region_id for fit in self.fits):
            raise ValueError("Staged region fits must all match the region.")


@dataclass(frozen=True, slots=True)
class VoltageIndependentRegionResult:
    region: SelectedRegion
    global_assessment_input_sha256: str
    global_rejection_reasons: tuple[str, ...]
    records: tuple[CPABandResult, ...]
    record_errors: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        # cpa_band imports the shared spectral types; validate only after import.
        from .cpa_band import CPABandResult, supports_voltage_independent_bounds, voltage_independent_models

        if not isinstance(self.region, SelectedRegion):
            raise TypeError("Independent analysis region must be a SelectedRegion.")
        if not supports_voltage_independent_bounds(self.region.bounds_cm1):
            raise ValueError("Independent analysis requires a selected 2000 cm⁻¹ band.")
        _require_sha256("global_assessment_input_sha256", self.global_assessment_input_sha256)
        reasons = _typed_tuple("global_rejection_reasons", self.global_rejection_reasons, str)
        records = _typed_tuple("records", self.records, CPABandResult)
        errors = tuple(self.record_errors)
        if any(
            not isinstance(item, tuple) or len(item) != 2
            or any(not isinstance(value, str) or not value for value in item)
            for item in errors
        ):
            raise ValueError("Independent record errors require non-empty filepath/reason pairs.")
        paths = tuple(record.filepath for record in records) + tuple(path for path, _ in errors)
        if len(paths) != len(set(paths)) or any(not isinstance(path, str) or not path for path in paths):
            raise ValueError("Independent results and errors must have unique source filepaths.")
        models = voltage_independent_models(len(self.region.candidate_ids))
        for record in records:
            _require_sha256("input_sha256", record.input_sha256)
            if tuple(fit.choice for fit in record.fits) != models:
                raise ValueError("Independent analysis must compare both families for every selected count.")
            if record.settings.bounds_cm1 != self.region.bounds_cm1:
                raise ValueError("Independent analysis must retain the exact selected region bounds.")
        object.__setattr__(self, "global_rejection_reasons", reasons)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "record_errors", errors)


@dataclass(frozen=True, slots=True)
class OptimizerIterationTrace:
    """One solver call's SciPy per-iteration callback samples (session-only evidence).

    ``objective`` is twice SciPy's ``cost`` (weighted residual sum of squares) on the
    grid named by ``objective_context``. Warm and full phases may use different grids,
    so their objectives are not comparable. Samples come only from SciPy's
    ``callback`` invocations; no initial point or evaluation count is synthesised.
    """

    region_id: str
    matrix_id: str
    round_number: int
    attempt_index: int
    phase: str
    objective_context: str
    iterations: tuple[int, ...]
    objectives: tuple[float, ...]
    elapsed_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.phase not in {"warm", "full"}:
            raise ValueError("Optimizer trace phase must be 'warm' or 'full'.")
        if not (len(self.iterations) == len(self.objectives) == len(self.elapsed_seconds)):
            raise ValueError("Optimizer trace columns must have equal length.")


@dataclass(slots=True)
class AnalysisResult:
    records: tuple[SpectralRecord, ...]
    raw_records: tuple[SpectralRecord, ...]
    draft: AnalysisPlanDraft | None
    plan: ResolvedAnalysisPlan | None
    region_results: tuple[RegionAnalysisResult, ...]
    diagnostics: Mapping[str, Any]
    gallery_result: GalleryBuildResult | None = None
    voltage_independent_results: tuple[VoltageIndependentRegionResult, ...] = ()
    voltage_independent_finalized: bool = False
    source_records: tuple[SpectralRecord, ...] = ()
    producer_context: FrozenJsonMap = ()
    input_admission: AdmissionLedgerSnapshot | None = None
    #: ``None`` means the producer recorded no traces (historical or loaded result).
    optimizer_traces: tuple[OptimizerIterationTrace, ...] | None = None

    def __post_init__(self) -> None:
        self.source_records = _typed_tuple("source_records", self.source_records, SpectralRecord)
        self.records = _typed_tuple("records", self.records, SpectralRecord)
        self.raw_records = _typed_tuple("raw_records", self.raw_records, SpectralRecord)
        self.region_results = _typed_tuple(
            "region_results", self.region_results, RegionAnalysisResult
        )
        self.voltage_independent_results = _typed_tuple(
            "voltage_independent_results", self.voltage_independent_results, VoltageIndependentRegionResult
        )
        self.diagnostics = _string_key_mapping_snapshot(
            "diagnostics", self.diagnostics
        )
        context = self.producer_context
        if isinstance(context, Mapping):
            context = freeze_json_mapping(context)
        elif context != () and not _is_frozen_json_mapping(context):
            raise TypeError("producer_context must be a frozen JSON object or empty.")
        self.producer_context = context
        if self.input_admission is not None and not isinstance(
            self.input_admission,
            AdmissionLedgerSnapshot,
        ):
            raise TypeError("input_admission must be an AdmissionLedgerSnapshot.")
        if (self.draft is None) == (self.plan is None):
            raise ValueError("A staged result requires exactly one draft or resolved plan.")
        if self.draft is not None and self.region_results:
            raise ValueError("A draft staged result cannot contain final region results.")
        if self.plan is not None:
            region_ids = tuple(item.region.region_id for item in self.region_results)
            expected_ids = tuple(item.region_id for item in self.plan.selected_regions)
            if region_ids != expected_ids:
                raise ValueError(
                    "Resolved staged region results must match selected-region order."
                )
        if type(self.voltage_independent_finalized) is not bool:
            raise TypeError("voltage_independent_finalized must be a boolean.")
        if self.voltage_independent_finalized and not any(
            item.records for item in self.voltage_independent_results
        ):
            raise ValueError(
                "Independent final analysis requires completed native fits; "
                "record-error ledgers alone remain unresolved."
            )
        if self.voltage_independent_results:
            self._validate_voltage_independent_results()

    def _validate_voltage_independent_results(self) -> None:
        from .cpa_band import _record_identity, native_band_input_sha256, supports_voltage_independent_bounds

        if not isinstance(self.draft, AnalysisPlanDraft) or self.draft.lifecycle not in {
            "assessed", "awaiting_decisions",
        } or self.plan is not None:
            raise ValueError("Independent fallback requires an assessed unresolved global draft.")
        recommendations = {item.region_id: item for item in self.draft.recommendations}
        expected_regions = tuple(
            region for region in self.draft.selected_regions
            if region.region_id in recommendations
            and recommendations[region.region_id].status == "no_eligible_model"
            and recommendations[region.region_id].assessment_operation == "ready"
            and recommendations[region.region_id].assessment_input_sha256 is not None
            and region.candidate_ids
            and supports_voltage_independent_bounds(region.bounds_cm1)
        )
        if tuple(item.region for item in self.voltage_independent_results) != expected_regions:
            raise ValueError("Independent fallback regions must match rejected selected-region order.")
        from .pipeline import _validate_staged_working_evidence

        _validate_staged_working_evidence(list(self.raw_records), list(self.records), self.draft)
        working_by_path = {record.filepath: record for record in self.records}
        raw_by_path = {record.filepath: record for record in self.raw_records}
        raw_paths = tuple(record.filepath for record in self.raw_records)
        if not raw_paths or len(raw_by_path) != len(raw_paths):
            raise ValueError("Independent analysis requires a unique non-empty raw-record ledger.")
        for fallback in self.voltage_independent_results:
            recommendation = recommendations[fallback.region.region_id]
            if (
                recommendation.recommendation is not None
                or any(item.eligible for item in recommendation.assessments)
                or fallback.global_assessment_input_sha256 != recommendation.assessment_input_sha256
                or fallback.global_rejection_reasons != tuple(sorted({
                    reason for item in recommendation.assessments for reason in item.rejection_reasons
                }))
            ):
                raise ValueError("Independent fallback must retain the rejected global assessment and scope hash.")
            fit_paths = tuple(record.filepath for record in fallback.records)
            error_paths = tuple(path for path, _ in fallback.record_errors)
            fit_path_set, error_path_set = set(fit_paths), set(error_paths)
            if (
                fit_path_set & error_path_set
                or fit_path_set | error_path_set != set(raw_paths)
                or fit_paths != tuple(path for path in raw_paths if path in fit_path_set)
                or error_paths != tuple(path for path in raw_paths if path in error_path_set)
            ):
                raise ValueError("Independent results/errors must cover every raw record in source order.")
            for fitted in fallback.records:
                raw = raw_by_path[fitted.filepath]
                working = working_by_path[fitted.filepath]
                if fitted.input_sha256 != native_band_input_sha256(working.wavenumbers, working.intensities):
                    raise ValueError("Independent analysis preprocessed native source hash mismatch.")
                for fit in (*fitted.fits, *fitted.sensitivity_fits):
                    mask = (working.wavenumbers >= fit.bounds_cm1[0]) & (working.wavenumbers <= fit.bounds_cm1[1])
                    if not (
                        np.array_equal(fit.x, working.wavenumbers[mask])
                        and np.array_equal(fit.raw_y, working.intensities[mask])
                    ):
                        raise ValueError("Independent fit arrays do not match preprocessed native source.")
                if (
                    (fitted.metal, fitted.spot) != _record_identity(raw, require_cpa=False)
                    or fitted.is_voltage_applied != bool(raw.metadata.get("is_voltage_applied", True))
                    or not (
                        fitted.voltage == raw.voltage
                        or (np.isnan(fitted.voltage) and np.isnan(raw.voltage))
                    )
                ):
                    raise ValueError("Independent analysis acquisition metadata does not match the raw record.")
