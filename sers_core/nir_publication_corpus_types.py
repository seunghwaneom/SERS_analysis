"""Typed protocol and generated-record values for validation corpora."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from .nir_publication_protocol import _validate_candidate, read_protocol_json
from .nir_publication_protocol_fields import (
    PublicationProtocolError,
    array,
    integer,
    mapping,
    required,
    text,
)
from .nir_publication_types import JsonObject

ShapeKind = Literal["gaussian", "lorentzian", "exact_voigt", "pearson_vii_m2", "split_exact_voigt"]
BaselineKind = Literal["linear", "quadratic", "exponential", "broad_hump"]
NoiseKind = Literal["gaussian", "shot_plus_read", "ar1_rho_0.4", "sparse_outliers"]
ComponentLayout = Literal["isolated", "resolved_pair", "overlapping_pair"]


GENERATOR_VERSION: Final = "nir-validation-corpus/v1"
CORPUS_SCHEMA_VERSION: Final = 1
CASE_KINDS: Final = {
    "synthetic-spectrum-grid-v1": "synthetic_recovery_and_intervals",
    "null-voltage-cohorts-v1": "null_voltage_effect",
    "known-changing-cohorts-v1": "known_voltage_change_recovery",
    "paired-full-archive-v1": "real_data_comparison",
    "deterministic-replay-v1": "repeatability",
    "model-baseline-hierarchy-sensitivity-v1": "model_and_baseline_sensitivity",
}


class PublicationCorpusError(PublicationProtocolError):
    """Invalid frozen corpus input or publication failure."""


@dataclass(frozen=True, slots=True)
class FactorRow:
    axis_center_cm1: float
    baseline: BaselineKind
    components: ComponentLayout
    fwhm_cm1: float
    height_to_noise_snr: float
    noise: NoiseKind
    sampling_step_cm1: float
    secondary_height_ratio: float
    shape: ShapeKind

    def to_json(self) -> JsonObject:
        return {
            "axis_center_cm1": self.axis_center_cm1,
            "baseline": self.baseline,
            "components": self.components,
            "fwhm_cm1": self.fwhm_cm1,
            "height_to_noise_snr": self.height_to_noise_snr,
            "noise": self.noise,
            "sampling_step_cm1": self.sampling_step_cm1,
            "secondary_height_ratio": self.secondary_height_ratio,
            "shape": self.shape,
        }


@dataclass(frozen=True, slots=True)
class FactorLevels:
    axis_centers: tuple[float, ...]
    baselines: tuple[BaselineKind, ...]
    components: tuple[ComponentLayout, ...]
    widths: tuple[float, ...]
    snrs: tuple[float, ...]
    noises: tuple[NoiseKind, ...]
    sampling_steps: tuple[float, ...]
    secondary_ratios: tuple[float, ...]
    shapes: tuple[ShapeKind, ...]

    def lengths(self) -> tuple[int, ...]:
        return tuple(len(items) for items in (
            self.axis_centers,
            self.baselines,
            self.components,
            self.widths,
            self.snrs,
            self.noises,
            self.sampling_steps,
            self.secondary_ratios,
            self.shapes,
        ))


@dataclass(frozen=True, slots=True)
class Component:
    center_cm1: float
    fwhm_cm1: float
    height: float
    shape: ShapeKind


@dataclass(frozen=True, slots=True)
class GeneratedRecord:
    identity: JsonObject
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    components: tuple[Component, ...]
    areas: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FrozenCorpusProtocol:
    payload: JsonObject
    protocol_sha256: str
    cases: tuple[JsonObject, ...]

    def case(self, case_id: str) -> JsonObject:
        for case in self.cases:
            if case["case_id"] == case_id:
                return case
        raise PublicationCorpusError(
            f"Frozen protocol is missing validation case {case_id!r}."
        )


def _canonical_sha256(payload: JsonObject) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def load_frozen_corpus_protocol(path: Path) -> FrozenCorpusProtocol:
    """Parse a frozen protocol without requiring current numerical-source equality."""
    try:
        payload, _ = read_protocol_json(
            path.expanduser().resolve(),
            "frozen protocol",
        )
        frozen_at = text(
            required(payload, "frozen_at", "frozen protocol"),
            "frozen_at",
        )
        protocol_hash = text(
            required(payload, "protocol_sha256", "frozen protocol"),
            "protocol_sha256",
        )
        candidate: JsonObject = {
            key: value
            for key, value in payload.items()
            if key not in {"frozen_at", "protocol_sha256"}
        }
        diagnostic_hash = text(
            required(candidate, "diagnostic_sha256", "frozen protocol"),
            "diagnostic_sha256",
        )
        _validate_candidate(candidate, diagnostic_hash)
        projection: JsonObject = {**candidate, "frozen_at": frozen_at}
        if _canonical_sha256(projection) != protocol_hash:
            raise PublicationCorpusError(
                "Frozen protocol self-hash does not match its content."
            )
        case_values = array(
            required(payload, "validation_cases", "frozen protocol"),
            "validation_cases",
        )
        cases = tuple(
            mapping(value, f"validation_cases[{index}]")
            for index, value in enumerate(case_values)
        )
        seen: set[str] = set()
        for case in cases:
            case_id = text(
                required(case, "case_id", "validation case"),
                "case_id",
            )
            kind = text(required(case, "kind", "validation case"), "kind")
            if CASE_KINDS.get(case_id) != kind or case_id in seen:
                raise PublicationCorpusError(
                    f"Unsupported validation case schema: {case_id!r}."
                )
            seen.add(case_id)
            rng_value = case.get("rng")
            if rng_value is not None:
                rng = mapping(rng_value, f"{case_id}.rng")
                if required(rng, "algorithm", "rng") != "PCG64":
                    raise PublicationCorpusError(
                        f"{case_id} requires the PCG64 algorithm."
                    )
                integer(
                    required(rng, "seed", "rng"),
                    f"{case_id}.rng.seed",
                )
        if seen != set(CASE_KINDS):
            raise PublicationCorpusError(
                "Frozen protocol does not contain the complete case schema."
            )
    except PublicationCorpusError:
        raise
    except PublicationProtocolError as exc:
        raise PublicationCorpusError(str(exc)) from exc
    return FrozenCorpusProtocol(payload, protocol_hash, cases)


def positive_integer(case: JsonObject, key: str) -> int:
    value = integer(
        required(case, key, str(case["case_id"])),
        f"{case['case_id']}.{key}",
    )
    if value == 0:
        raise PublicationCorpusError(
            f"{case['case_id']}.{key} must be positive."
        )
    return value


def finite_numbers(case: JsonObject, key: str) -> tuple[float, ...]:
    values = array(
        required(case, key, str(case["case_id"])),
        f"{case['case_id']}.{key}",
    )
    parsed: list[float] = []
    for index, value in enumerate(values):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise PublicationCorpusError(
                f"{case['case_id']}.{key}[{index}] must be finite."
            )
        parsed.append(float(value))
    if not parsed:
        raise PublicationCorpusError(
            f"{case['case_id']}.{key} must be nonempty."
        )
    return tuple(parsed)


def case_seed(case: JsonObject) -> int:
    rng = mapping(
        required(case, "rng", str(case["case_id"])),
        f"{case['case_id']}.rng",
    )
    return integer(
        required(rng, "seed", "rng"),
        f"{case['case_id']}.rng.seed",
    )
