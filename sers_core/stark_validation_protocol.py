from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .nir_publication_corpus import _deterministic_npz, _publish_corpus
from .nir_publication_corpus_shapes import component_curve
from .nir_publication_corpus_types import Component
from .nir_publication_protocol import read_protocol_json
from .publication_estimands import SlopeEstimator, SlopeTarget


_SCOPES = ("development", "spectrum_interval_final", "hierarchy_final")
_GENERATOR_VERSION = "stark-native-truth/v1"


def _digest(domain: str, payload: object) -> str:
    return sha256(json.dumps([domain, payload], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} requires a nonempty string.")


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} requires a finite number.")
    return float(value)


def _closed(cls: type, value: object, extra: tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)} | set(extra):
        raise ValueError(f"{cls.__name__} fields must match its schema exactly.")
    return dict(value)


@dataclass(frozen=True, slots=True)
class NativeGrid:
    record_id: str
    x_cm1: tuple[float, ...]
    raw_sha256: str

    def __post_init__(self) -> None:
        _text(self.record_id, "record_id")
        if not isinstance(self.raw_sha256, str) or len(self.raw_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.raw_sha256
        ):
            raise ValueError("raw_sha256 requires a lowercase SHA256.")
        x = tuple(_finite(value, "native x") for value in self.x_cm1)
        if len(x) < 3 or any(right <= left for left, right in zip(x, x[1:])):
            raise ValueError("Native grid requires at least three strictly increasing points.")
        object.__setattr__(self, "x_cm1", x)

    @property
    def grid_sha256(self) -> str:
        return sha256(np.asarray(self.x_cm1, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidationCriteria:
    delta_min_cm1_per_v: float | None = None
    target_half_width_cm1_per_v: float | None = None
    calibration_bias_bound_cm1_per_v: float | None = None
    nominal_coverage: float | None = None
    coverage_tolerance: float | None = None
    maximum_mcse: float | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None:
                continue
            value = _finite(value, item.name)
            if value <= 0.0 or (item.name in {"nominal_coverage", "coverage_tolerance", "maximum_mcse"} and value >= 1.0):
                raise ValueError(f"{item.name} is outside its valid range.")
            object.__setattr__(self, item.name, value)
        if self.nominal_coverage is not None and self.coverage_tolerance is not None:
            if self.coverage_tolerance >= self.nominal_coverage:
                raise ValueError("coverage_tolerance must be below nominal_coverage.")


@dataclass(frozen=True, slots=True)
class ValidationSplit:
    scope: str
    seed: int
    trials_per_scenario: int
    producer_id: str | None

    def __post_init__(self) -> None:
        if self.scope not in _SCOPES:
            raise ValueError("Unsupported validation scope.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if type(self.trials_per_scenario) is not int or self.trials_per_scenario <= 0:
            raise ValueError("trials_per_scenario must be a positive integer.")
        if self.producer_id is not None:
            _text(self.producer_id, "producer_id")


@dataclass(frozen=True, slots=True)
class TruthScenario:
    scenario_id: str
    role: str
    center_cm1: float
    slope_cm1_per_v: float
    curvature_cm1_per_v2: float
    fwhm_cm1: float
    height: float
    shape: str
    noise_std: float
    width_drift_per_v: float = 0.0
    asymmetry: float = 0.0
    asymmetry_drift_per_v: float = 0.0
    lorentzian_fraction: float = 0.5
    fraction_drift_per_v: float = 0.0
    secondary_separation_cm1: float | None = None
    secondary_height_ratio: float = 0.0
    baseline_kind: str = "polynomial"
    baseline_coefficients: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise_kind: str = "gaussian"
    noise_rho: float = 0.0
    outlier_probability: float = 0.0
    outlier_scale: float = 0.0
    electrode_slope_sd: float = 0.0
    spot_slope_sd: float = 0.0
    truth_reference_potential_v: float = 0.0

    def __post_init__(self) -> None:
        _text(self.scenario_id, "scenario_id")
        if self.role not in {"isolated_symmetric_null", "null_shape_drift", "recovery"}:
            raise ValueError("Unsupported truth scenario role.")
        if self.shape not in {"gaussian", "lorentzian", "exact_voigt", "pearson_vii_m2", "pseudo_voigt"}:
            raise ValueError("Unsupported independent truth shape.")
        if self.baseline_kind not in {"polynomial", "exponential", "broad_hump"}:
            raise ValueError("Unsupported baseline truth.")
        if self.noise_kind not in {"gaussian", "heteroscedastic", "ar1", "outliers"}:
            raise ValueError("Unsupported noise truth.")
        labels = {"scenario_id", "role", "shape", "baseline_kind", "noise_kind", "baseline_coefficients"}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name not in labels and value is not None:
                object.__setattr__(self, item.name, _finite(value, item.name))
        coefficients = tuple(_finite(value, "baseline coefficient") for value in self.baseline_coefficients)
        if len(coefficients) != 3:
            raise ValueError("baseline_coefficients requires offset, linear and curvature coefficients.")
        object.__setattr__(self, "baseline_coefficients", coefficients)
        if self.fwhm_cm1 <= 0 or self.height <= 0 or self.noise_std < 0:
            raise ValueError("Width and height must be positive; noise cannot be negative.")
        if any(getattr(self, name) < 0 for name in ("secondary_height_ratio", "outlier_scale", "electrode_slope_sd", "spot_slope_sd")):
            raise ValueError("Ratios and standard deviations cannot be negative.")
        if not -1.0 < self.noise_rho < 1.0 or not 0.0 <= self.outlier_probability <= 1.0:
            raise ValueError("Noise correlation or outlier probability is invalid.")
        if (self.secondary_separation_cm1 is None) != (self.secondary_height_ratio == 0.0):
            raise ValueError("An overlap component requires both separation and positive height ratio.")
        if self.secondary_separation_cm1 is not None and self.secondary_separation_cm1 <= 0:
            raise ValueError("Secondary separation must be positive.")
        if self.fraction_drift_per_v != 0 and self.shape != "pseudo_voigt":
            raise ValueError("Fraction drift requires independent pseudo-Voigt truth.")
        if self.role != "recovery" and any(getattr(self, name) != 0 for name in (
            "slope_cm1_per_v", "curvature_cm1_per_v2", "electrode_slope_sd", "spot_slope_sd"
        )):
            raise ValueError("Null controls require zero component center change.")
        if self.role == "isolated_symmetric_null" and (self.secondary_separation_cm1 is not None or any(
            getattr(self, name) != 0 for name in ("asymmetry", "asymmetry_drift_per_v", "fraction_drift_per_v")
        )):
            raise ValueError("Isolated symmetric control permits width change only; no asymmetry, fraction drift or overlap.")
        if self.role == "null_shape_drift" and (self.secondary_separation_cm1 is None or any(
            getattr(self, name) == 0 for name in ("width_drift_per_v", "asymmetry_drift_per_v", "fraction_drift_per_v")
        )):
            raise ValueError("Null shape challenge requires width, asymmetry, fraction drift and overlap.")


@dataclass(frozen=True, slots=True)
class FrozenStarkProtocol:
    target: SlopeTarget
    grids: tuple[NativeGrid, ...]
    scenarios: tuple[TruthScenario, ...]
    splits: tuple[ValidationSplit, ...]
    criteria: ValidationCriteria = field(default_factory=ValidationCriteria)
    electrode_ids: tuple[str | None, ...] = ()
    spot_ids: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.target, SlopeTarget) or not isinstance(self.criteria, ValidationCriteria):
            raise TypeError("Protocol requires a typed target and criteria.")
        for name, cls in (("grids", NativeGrid), ("scenarios", TruthScenario), ("splits", ValidationSplit)):
            items = tuple(getattr(self, name))
            if not items or any(not isinstance(item, cls) for item in items):
                raise TypeError(f"{name} requires nonempty typed values.")
            object.__setattr__(self, name, items)
        if tuple(grid.record_id for grid in self.grids) != self.target.design.record_ids:
            raise ValueError("Native grid record order must match target design exactly.")
        if len({item.scenario_id for item in self.scenarios}) != len(self.scenarios):
            raise ValueError("Duplicate truth scenario identifiers are forbidden.")
        if not {"isolated_symmetric_null", "null_shape_drift"} <= {item.role for item in self.scenarios}:
            raise ValueError("Both isolated symmetric and null shape drift controls are required.")
        if tuple(item.scope for item in self.splits) != _SCOPES or len({item.seed for item in self.splits}) != 3:
            raise ValueError("Three ordered scopes require distinct development and final seeds.")
        if self.splits[2].producer_id is not None and self.splits[2].producer_id == self.splits[1].producer_id:
            raise ValueError("Hierarchy and spectrum interval producers must be distinct.")
        for name in ("electrode_ids", "spot_ids"):
            items = tuple(getattr(self, name)) or (None,) * len(self.grids)
            if len(items) != len(self.grids):
                raise ValueError(f"{name} must preserve record order.")
            for value in items:
                if value is not None:
                    _text(value, name)
            object.__setattr__(self, name, items)
        for scenario in self.scenarios:
            if scenario.electrode_slope_sd > 0 and None in self.electrode_ids:
                raise ValueError("Electrode truth variation requires explicit synthetic electrode IDs.")
            if scenario.spot_slope_sd > 0 and (None in self.spot_ids or None in self.electrode_ids):
                raise ValueError("Spot truth variation requires scoped synthetic spot and electrode IDs.")
            for potential in self.target.design.potentials_v:
                delta = potential - scenario.truth_reference_potential_v
                if scenario.fwhm_cm1 * (1 + scenario.width_drift_per_v * delta) <= 0:
                    raise ValueError("Width drift produces a nonpositive width on the measured design.")
                if abs(scenario.asymmetry + scenario.asymmetry_drift_per_v * delta) >= 1:
                    raise ValueError("Asymmetry produces a nonpositive side width.")
                if not 0 <= scenario.lorentzian_fraction + scenario.fraction_drift_per_v * delta <= 1:
                    raise ValueError("Fraction drift lies outside [0, 1] on the measured design.")
        if self.target.fixed_weight is not None:
            _fixed_map(self.target)

    @property
    def unset_criteria(self) -> tuple[str, ...]:
        missing = tuple(item.name for item in fields(self.criteria) if getattr(self.criteria, item.name) is None)
        return missing + tuple(name for name in ("fixed_weight", "reference_potential_v", "potential_range_v") if getattr(self.target, name) is None)

    @property
    def mode(self) -> str:
        return "characterize" if self.unset_criteria else "validate"

    def split(self, scope: str) -> ValidationSplit:
        for item in self.splits:
            if item.scope == scope:
                return item
        raise ValueError(f"Unknown validation scope: {scope}.")

    def scope_mode(self, scope: str) -> str:
        split = self.split(scope)
        return "characterize" if scope == "development" or split.producer_id is None else self.mode

    def _payload(self) -> dict:
        return {"target": self.target.to_dict(), "grids": [asdict(item) for item in self.grids],
            "scenarios": [asdict(item) for item in self.scenarios], "splits": [asdict(item) for item in self.splits],
            "criteria": asdict(self.criteria), "electrode_ids": list(self.electrode_ids), "spot_ids": list(self.spot_ids)}

    @property
    def protocol_id(self) -> str:
        return _digest("stark-validation-protocol/v1", self._payload())

    def corpus_id(self, scope: str) -> str:
        return _digest(_GENERATOR_VERSION, {"protocol_id": self.protocol_id, "split": asdict(self.split(scope))})

    def validation_id(self, scope: str) -> str:
        split = self.split(scope)
        if scope == "development" or split.producer_id is None:
            raise ValueError("Final validation requires a separately declared producer.")
        return _digest("stark-validation/v1", {"corpus_id": self.corpus_id(scope), "producer_id": split.producer_id,
            "target_id": self.target.target_id, "criteria": asdict(self.criteria)})

    def to_dict(self) -> dict:
        return {**self._payload(), "protocol_id": self.protocol_id, "mode": self.mode}

    @classmethod
    def from_dict(cls, value: object) -> FrozenStarkProtocol:
        data = _closed(cls, value, ("protocol_id", "mode"))
        supplied, mode = data.pop("protocol_id"), data.pop("mode")
        data["target"] = SlopeTarget.from_dict(data["target"])
        data["criteria"] = ValidationCriteria(**_closed(ValidationCriteria, data["criteria"]))
        for name, contract in (("grids", NativeGrid), ("scenarios", TruthScenario), ("splits", ValidationSplit)):
            data[name] = tuple(contract(**_closed(contract, item)) for item in data[name])
        result = cls(**data)
        if supplied != result.protocol_id or mode != result.mode:
            raise ValueError("Protocol hash or mode does not match its content.")
        return result


def load_stark_protocol(path: Path) -> FrozenStarkProtocol:
    payload, _ = read_protocol_json(path, "Stark protocol")
    return FrozenStarkProtocol.from_dict(payload)


def assert_fresh_final_validation(previous: FrozenStarkProtocol, revised: FrozenStarkProtocol, scope: str) -> None:
    if scope == "development":
        raise ValueError("Development is not final validation.")
    before, after = previous.split(scope), revised.split(scope)
    if previous.protocol_id != revised.protocol_id and before.seed == after.seed:
        raise ValueError("A revised protocol after final exposure requires a new held-out seed.")


def _fixed_map(target: SlopeTarget) -> np.ndarray | None:
    if target.fixed_weight is None or target.reference_potential_v is None or target.potential_range_v is None:
        return None
    estimator = SlopeEstimator("fixed_target_projection", target, target.fixed_weight,
        "Truth uses the exact fixed W* declared in this protocol before trials.")
    return np.asarray(estimator.fixed_projection_map(), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class StarkTruthTrial:
    trial_id: str
    scenario_id: str
    x: tuple[np.ndarray, ...]
    y: tuple[np.ndarray, ...]
    baseline: tuple[np.ndarray, ...]
    noiseless: tuple[np.ndarray, ...]
    centers_cm1: np.ndarray
    widths_cm1: np.ndarray
    fixed_target_slope: float | None

    def __post_init__(self) -> None:
        for name in ("x", "y", "baseline", "noiseless"):
            frozen = []
            for values in getattr(self, name):
                values = np.array(values, dtype=np.float64, copy=True)
                values.setflags(write=False)
                frozen.append(values)
            object.__setattr__(self, name, tuple(frozen))
        for name in ("centers_cm1", "widths_cm1"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def _component(x: np.ndarray, center: float, width: float, height: float, shape: str, asymmetry: float, fraction: float) -> np.ndarray:
    warped = center + (x - center) / np.where(x < center, 1.0 - asymmetry, 1.0 + asymmetry)
    if shape == "pseudo_voigt":
        gaussian = component_curve(warped, Component(center, width, height, "gaussian"))
        lorentzian = component_curve(warped, Component(center, width, height, "lorentzian"))
        return (1 - fraction) * gaussian + fraction * lorentzian
    return component_curve(warped, Component(center, width, height, shape))


def _noise(rng: np.random.Generator, scenario: TruthScenario, signal: np.ndarray) -> np.ndarray:
    values = rng.normal(size=len(signal))
    if scenario.noise_kind == "heteroscedastic":
        values *= np.sqrt(1 + np.maximum(signal, 0) / scenario.height)
    elif scenario.noise_kind == "ar1":
        for index in range(1, len(values)):
            values[index] = scenario.noise_rho * values[index - 1] + math.sqrt(1 - scenario.noise_rho**2) * values[index]
    elif scenario.noise_kind == "outliers":
        hits = rng.random(len(signal)) < scenario.outlier_probability
        values += hits * rng.choice((-1.0, 1.0), len(signal)) * scenario.outlier_scale
    return scenario.noise_std * values


def generate_stark_trials(protocol: FrozenStarkProtocol, scope: str) -> tuple[StarkTruthTrial, ...]:
    split = protocol.split(scope)
    projection = _fixed_map(protocol.target)
    trials = []
    for scenario in protocol.scenarios:
        delta = np.asarray(protocol.target.design.potentials_v) - scenario.truth_reference_potential_v
        for repetition in range(split.trials_per_scenario):
            seed = int(_digest("stark-trial-seed/v1", [split.seed, scenario.scenario_id, repetition]), 16)
            rng = np.random.Generator(np.random.PCG64(seed))
            electrodes = {key: rng.normal(0, scenario.electrode_slope_sd) for key in dict.fromkeys(protocol.electrode_ids)}
            spot_keys = tuple(zip(protocol.electrode_ids, protocol.spot_ids, strict=True))
            spots = {key: rng.normal(0, scenario.spot_slope_sd) for key in dict.fromkeys(spot_keys)}
            slopes = np.asarray([scenario.slope_cm1_per_v + electrodes[e] + spots[s]
                for e, s in zip(protocol.electrode_ids, spot_keys, strict=True)])
            centers = scenario.center_cm1 + slopes * delta + scenario.curvature_cm1_per_v2 * delta**2
            widths = scenario.fwhm_cm1 * (1 + scenario.width_drift_per_v * delta)
            xx, yy, baselines, noiseless = [], [], [], []
            for index, grid in enumerate(protocol.grids):
                x = np.asarray(grid.x_cm1)
                z = (x - scenario.center_cm1) / ((x[-1] - x[0]) / 2)
                offset, linear, curved = scenario.baseline_coefficients
                baseline = offset + linear * z
                if scenario.baseline_kind == "polynomial":
                    baseline = baseline + curved * z**2
                elif scenario.baseline_kind == "exponential":
                    baseline = baseline + curved * np.expm1(z)
                else:
                    baseline = baseline + curved * np.exp(-0.5 * (z - 0.5)**2)
                asymmetry = scenario.asymmetry + scenario.asymmetry_drift_per_v * delta[index]
                fraction = scenario.lorentzian_fraction + scenario.fraction_drift_per_v * delta[index]
                signal = _component(x, centers[index], widths[index], scenario.height, scenario.shape, asymmetry, fraction)
                if scenario.secondary_separation_cm1 is not None:
                    signal += _component(x, centers[index] + scenario.secondary_separation_cm1, widths[index],
                        scenario.height * scenario.secondary_height_ratio, scenario.shape, asymmetry, fraction)
                observed_mean = baseline + signal
                y = observed_mean + _noise(rng, scenario, signal)
                if not np.isfinite(y).all():
                    raise ValueError("Truth scenario produced non-finite observations on the native grid.")
                xx.append(x)
                yy.append(y)
                baselines.append(baseline)
                noiseless.append(observed_mean)
            trial_id = _digest("stark-truth-trial/v1", [protocol.corpus_id(scope), scenario.scenario_id, repetition])
            trials.append(StarkTruthTrial(trial_id, scenario.scenario_id, tuple(xx), tuple(yy), tuple(baselines),
                tuple(noiseless), centers, widths, None if projection is None else float(projection @ centers)))
    return tuple(trials)


@dataclass(frozen=True, slots=True)
class TrialOutcome:
    trial_id: str
    fit_success: bool
    estimate: float | None
    interval: tuple[float, float] | None
    truth: float

    def __post_init__(self) -> None:
        _text(self.trial_id, "trial_id")
        if type(self.fit_success) is not bool:
            raise ValueError("fit_success requires a boolean.")
        object.__setattr__(self, "truth", _finite(self.truth, "truth"))
        if self.estimate is not None:
            object.__setattr__(self, "estimate", _finite(self.estimate, "estimate"))
            if not self.fit_success:
                raise ValueError("Failed fits cannot supply an estimate.")
        if self.interval is not None:
            interval = tuple(_finite(value, "interval") for value in self.interval)
            if len(interval) != 2 or interval[0] > interval[1] or self.estimate is None:
                raise ValueError("An interval requires an estimate and ordered finite bounds.")
            object.__setattr__(self, "interval", interval)


def _rate(numerator: int, denominator: int, maximum_mcse: float | None = None) -> dict:
    value = numerator / denominator if denominator else None
    mcse = None if value is None else math.sqrt(value * (1 - value) / denominator)
    return {"numerator": numerator, "denominator": denominator, "value": value,
        "mcse": mcse, "precision_status": "unavailable" if mcse is None else (
            "criterion_unset" if maximum_mcse is None else ("met" if mcse <= maximum_mcse else "not_met"))}


def summarize_trial_outcomes(planned_trial_ids: tuple[str, ...], outcomes: tuple[TrialOutcome, ...], *, maximum_mcse: float | None = None) -> dict:
    if maximum_mcse is not None and not 0 < _finite(maximum_mcse, "maximum_mcse") < 1:
        raise ValueError("maximum_mcse must lie strictly between zero and one.")
    planned = tuple(planned_trial_ids)
    if not planned or len(set(planned)) != len(planned):
        raise ValueError("Planned truth IDs must be nonempty and unique.")
    for trial_id in planned:
        _text(trial_id, "planned trial_id")
    ids = tuple(outcome.trial_id for outcome in outcomes)
    if len(set(ids)) != len(ids) or not set(ids) <= set(planned):
        raise ValueError("Predictions contain duplicate or unknown truth IDs.")
    estimates = tuple(outcome for outcome in outcomes if outcome.estimate is not None)
    intervals = tuple(outcome for outcome in outcomes if outcome.interval is not None)
    covered = sum(outcome.interval[0] <= outcome.truth <= outcome.interval[1] for outcome in intervals)
    errors = np.asarray([outcome.estimate - outcome.truth for outcome in estimates])
    return {"n_trials": len(planned), "n_fit_success": sum(item.fit_success for item in outcomes),
        "n_estimate": len(estimates), "n_interval": len(intervals), "n_covered": covered,
        "n_missing_prediction": len(planned) - len(outcomes),
        "fit_failure_fraction": _rate(len(planned) - sum(item.fit_success for item in outcomes), len(planned), maximum_mcse),
        "interval_availability": _rate(len(intervals), len(planned), maximum_mcse),
        "conditional_coverage": _rate(covered, len(intervals), maximum_mcse),
        "success_and_coverage": _rate(covered, len(planned), maximum_mcse),
        "bias": None if not len(errors) else float(errors.mean()),
        "rmse": None if not len(errors) else float(np.sqrt(np.mean(errors**2))), "error_denominator": len(estimates)}


def compare_paired_outcomes(planned_trial_ids: tuple[str, ...], left: tuple[TrialOutcome, ...], right: tuple[TrialOutcome, ...]) -> dict:
    left_summary = summarize_trial_outcomes(planned_trial_ids, left)
    right_summary = summarize_trial_outcomes(planned_trial_ids, right)
    left_by_id = {item.trial_id: item for item in left}
    right_by_id = {item.trial_id: item for item in right}
    shared = set(left_by_id) & set(right_by_id)
    if any(left_by_id[key].truth != right_by_id[key].truth for key in shared):
        raise ValueError("Paired methods must use identical fixed-target truth.")
    common = tuple(key for key in planned_trial_ids if key in shared
        and left_by_id[key].estimate is not None and right_by_id[key].estimate is not None)
    differences = tuple(right_by_id[key].estimate - left_by_id[key].estimate for key in common)
    return {"left": left_summary, "right": right_summary, "common_estimate_trial_ids": list(common),
        "n_common_estimate": len(common), "mean_paired_difference": None if not differences else float(np.mean(differences)),
        "paired_difference_denominator": len(common)}


def prepare_stark_validation_corpus(output_dir: Path, protocol: FrozenStarkProtocol, scope: str) -> Path:
    destination = output_dir.expanduser().resolve()
    target = destination / f"stark-validation-corpus-{scope}"
    if os.path.lexists(target):
        raise ValueError(f"Stark validation corpus already exists: {target}")
    trials = generate_stark_trials(protocol, scope)
    x = tuple(values for trial in trials for values in trial.x)
    offsets = np.concatenate(([0], np.cumsum([len(values) for values in x]))).astype(np.int64)
    observations = {"x": np.concatenate(x), "y": np.concatenate([values for trial in trials for values in trial.y]), "offsets": offsets}
    truth = {"center_cm1": np.stack([trial.centers_cm1 for trial in trials]),
        "fwhm_cm1": np.stack([trial.widths_cm1 for trial in trials]),
        "baseline": np.concatenate([values for trial in trials for values in trial.baseline]),
        "noiseless": np.concatenate([values for trial in trials for values in trial.noiseless]),
        "fixed_target_slope": np.asarray([np.nan if trial.fixed_target_slope is None else trial.fixed_target_slope for trial in trials])}
    records = [{"trial_id": trial.trial_id, "scenario_id": trial.scenario_id, "record_id": grid.record_id,
        "potential_v": potential, "native_grid_sha256": grid.grid_sha256}
        for trial in trials for grid, potential in zip(protocol.grids, protocol.target.design.potentials_v, strict=True)]
    def encoded(value: object) -> bytes:
        return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    assets = {"observations.npz": _deterministic_npz(observations), "truth.npz": _deterministic_npz(truth),
        "records.json": encoded(records), "design.json": encoded(protocol.to_dict())}
    manifest = {"schema_version": "stark-validation-corpus/v1", "generator_version": _GENERATOR_VERSION,
        "protocol_id": protocol.protocol_id, "corpus_id": protocol.corpus_id(scope), "scope": scope, "mode": protocol.scope_mode(scope),
        "producer_id": protocol.split(scope).producer_id, "target_id": protocol.target.target_id,
        "n_trials": len(trials), "record_count": len(records), "trial_ids": [trial.trial_id for trial in trials],
        "unset_criteria": list(protocol.unset_criteria), "fixed_target_available": protocol.target.fixed_weight is not None
            and protocol.target.reference_potential_v is not None and protocol.target.potential_range_v is not None,
        "asset_sha256": {name: sha256(data).hexdigest() for name, data in assets.items()}}
    destination.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".stark-corpus-", dir=destination))
    try:
        for name, data in assets.items():
            (temporary / name).write_bytes(data)
        (temporary / "manifest.json").write_bytes(encoded(manifest))
        _publish_corpus(temporary, target)
    finally:
        shutil.rmtree(temporary)
    return target
