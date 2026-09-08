"""Balanced frozen factor design for validation spectra."""
from __future__ import annotations

import math
from typing import Final, TypeVar

import numpy as np
from numpy.typing import NDArray

from .nir_publication_corpus_types import (BaselineKind, ComponentLayout, FactorLevels, FactorRow, NoiseKind, PublicationCorpusError, ShapeKind, case_seed, positive_integer)
from .nir_publication_protocol_fields import array, mapping, required
from .nir_publication_types import JsonObject

_Label = TypeVar("_Label", bound=str)

FACTOR_NAMES: Final = (
    "axis_center_cm1",
    "baseline",
    "components",
    "fwhm_cm1",
    "height_to_noise_snr",
    "noise",
    "sampling_step_cm1",
    "secondary_height_ratio",
    "shape",
)
BASELINES: Final[frozenset[BaselineKind]] = frozenset({"linear", "quadratic", "exponential", "broad_hump"})
COMPONENT_LAYOUTS: Final[frozenset[ComponentLayout]] = frozenset(
    {"isolated", "resolved_pair", "overlapping_pair"}
)
SHAPES: Final[tuple[ShapeKind, ...]] = (
    "gaussian",
    "lorentzian",
    "exact_voigt",
    "pearson_vii_m2",
    "split_exact_voigt",
)
NOISES: Final[tuple[NoiseKind, ...]] = (
    "gaussian",
    "shot_plus_read",
    "ar1_rho_0.4",
    "sparse_outliers",
)
NULL_WIDTHS: Final = (8.0, 16.0, 32.0)
NULL_SNRS: Final = (12.0, 25.0)


def _string_levels(
    factors: JsonObject,
    name: str,
    allowed: frozenset[_Label],
) -> tuple[_Label, ...]:
    values = array(
        required(factors, name, "synthetic factors"),
        f"synthetic factors.{name}",
    )
    parsed: list[_Label] = []
    for index, value in enumerate(values):
        selected = next((option for option in allowed if option == value), None)
        if selected is None:
            raise PublicationCorpusError(
                f"synthetic factors.{name}[{index}] is unsupported."
            )
        parsed.append(selected)
    if not parsed:
        raise PublicationCorpusError(
            f"synthetic factors.{name} must be nonempty."
        )
    return tuple(parsed)


def _positive_levels(factors: JsonObject, name: str) -> tuple[float, ...]:
    values = array(
        required(factors, name, "synthetic factors"),
        f"synthetic factors.{name}",
    )
    parsed: list[float] = []
    for index, value in enumerate(values):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise PublicationCorpusError(
                f"synthetic factors.{name}[{index}] must be finite and positive."
            )
        parsed.append(float(value))
    if not parsed:
        raise PublicationCorpusError(
            f"synthetic factors.{name} must be nonempty."
        )
    return tuple(parsed)


def _factor_levels(case: JsonObject) -> FactorLevels:
    factors = mapping(
        required(case, "factors", "synthetic case"),
        "synthetic factors",
    )
    shape_set = frozenset(SHAPES)
    noise_set = frozenset(NOISES)
    return FactorLevels(
        _positive_levels(factors, "axis_center_cm1"),
        _string_levels(factors, "baseline", BASELINES),
        _string_levels(factors, "components", COMPONENT_LAYOUTS),
        _positive_levels(factors, "fwhm_cm1"),
        _positive_levels(factors, "height_to_noise_snr"),
        _string_levels(factors, "noise", noise_set),
        _positive_levels(factors, "sampling_step_cm1"),
        _positive_levels(factors, "secondary_height_ratio"),
        _string_levels(factors, "shape", shape_set),
    )


def _balanced_column(
    rng: np.random.Generator,
    cells: int,
    levels: int,
) -> NDArray[np.int64]:
    if cells % levels:
        raise PublicationCorpusError(
            "Every factor level count must divide the frozen cell count."
        )
    source = np.tile(
        np.arange(levels, dtype=np.int64),
        cells // levels,
    )
    return rng.permutation(source)


def _design_score(
    candidate: NDArray[np.int64],
    level_counts: tuple[int, ...],
) -> tuple[float, float, tuple[int, ...]]:
    if candidate.shape[0] == 1:
        return math.inf, 0.0, tuple(-int(item) for item in candidate.flat)
    denominators = np.maximum(
        np.asarray(level_counts, dtype=np.float64) - 1.0,
        1.0,
    )
    differences = np.abs(
        candidate[:, np.newaxis, :] - candidate[np.newaxis, :, :]
    )
    distances = np.sum(differences / denominators, axis=2)
    upper = distances[np.triu_indices(candidate.shape[0], k=1)]
    return (
        float(np.min(upper)),
        float(np.sum(upper)),
        tuple(-int(item) for item in candidate.flat),
    )


def _candidate_designs(
    rng: np.random.Generator,
    cells: int,
    level_counts: tuple[int, ...],
) -> tuple[NDArray[np.int64], ...]:
    product = math.prod(level_counts)
    if cells > product:
        raise PublicationCorpusError(
            "Synthetic cell count exceeds the factor-product design space."
        )
    candidates: list[NDArray[np.int64]] = []
    maximum_draws = 32 * product
    for _ in range(maximum_draws):
        candidate = np.column_stack([
            _balanced_column(rng, cells, levels)
            for levels in level_counts
        ])
        unique_rows = np.unique(candidate, axis=0).shape[0]
        if unique_rows == cells:
            candidates.append(candidate)
            if len(candidates) == 32:
                return tuple(candidates)
    raise PublicationCorpusError(
        "Could not construct 32 unique-row balanced factor designs."
    )


def selected_design(
    case: JsonObject,
) -> tuple[tuple[FactorRow, ...], JsonObject]:
    cells = positive_integer(case, "cells")
    levels = _factor_levels(case)
    level_counts = levels.lengths()
    rng = np.random.Generator(np.random.PCG64(case_seed(case)))
    candidates = _candidate_designs(rng, cells, level_counts)
    selected = max(
        candidates,
        key=lambda candidate: _design_score(candidate, level_counts),
    )
    rows = tuple(
        FactorRow(
            levels.axis_centers[row[0]],
            levels.baselines[row[1]],
            levels.components[row[2]],
            levels.widths[row[3]],
            levels.snrs[row[4]],
            levels.noises[row[5]],
            levels.sampling_steps[row[6]],
            levels.secondary_ratios[row[7]],
            levels.shapes[row[8]],
        )
        for row in selected
    )
    design: JsonObject = {
        "algorithm": "balanced-column-permutation-maximin-v1",
        "candidate_count": 32,
        "factor_order": list(FACTOR_NAMES),
        "factor_index_rows": [
            [int(item) for item in row]
            for row in selected
        ],
        "factor_rows": [row.to_json() for row in rows],
    }
    return rows, design
