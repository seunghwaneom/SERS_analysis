"""Independent noisy observations and truth for individual validation spectra."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import assert_never

import numpy as np

from .nir_publication_corpus_shapes import (BaselineTruth, NoiseRequest, SpectrumSupport, component_curve, continuous_area, noise_curve)
from .nir_publication_corpus_types import (Component, FactorRow, GeneratedRecord, PublicationCorpusError, case_seed, positive_integer)
from .nir_publication_types import JsonObject

@dataclass(frozen=True, slots=True)
class SpectrumRecipe:
    factor: FactorRow
    components: tuple[Component, ...]
    support: SpectrumSupport
    baseline: BaselineTruth


def _components(
    factor: FactorRow,
    replicate: int,
) -> tuple[Component, ...]:
    primary = Component(
        factor.axis_center_cm1,
        factor.fwhm_cm1,
        factor.height_to_noise_snr,
        factor.shape,
    )
    match factor.components:
        case "isolated":
            return (primary,)
        case "resolved_pair":
            separation_factor = 1.5
        case "overlapping_pair":
            separation_factor = 0.8
        case unreachable:
            assert_never(unreachable)
    width_ratio = 0.75 if replicate % 2 == 0 else 1.25
    secondary_width = factor.fwhm_cm1 * width_ratio
    largest_width = max(factor.fwhm_cm1, secondary_width)
    secondary = Component(
        factor.axis_center_cm1 + separation_factor * largest_width,
        secondary_width,
        factor.height_to_noise_snr * factor.secondary_height_ratio,
        factor.shape,
    )
    return primary, secondary


def _record(
    rng: np.random.Generator,
    identity: JsonObject,
    recipe: SpectrumRecipe,
) -> GeneratedRecord:
    x = recipe.support.grid()
    baseline = recipe.baseline.values(x)
    curves = tuple(
        component_curve(x, component)
        for component in recipe.components
    )
    noiseless = baseline + np.sum(np.vstack(curves), axis=0)
    primary_center = recipe.components[0].center_cm1
    signal_at_primary = recipe.baseline.at(primary_center) + sum(
        float(component_curve(
            np.array([primary_center], dtype=np.float64),
            component,
        )[0])
        for component in recipe.components
    )
    if not math.isfinite(signal_at_primary) or signal_at_primary <= 0.0:
        raise PublicationCorpusError(
            "Primary noiseless signal must be finite and positive."
        )
    y = noiseless + noise_curve(
        rng,
        NoiseRequest(
            recipe.factor.noise,
            noiseless,
            signal_at_primary,
        ),
    )
    areas = tuple(
        continuous_area(component, float(x[0]), float(x[-1]))
        for component in recipe.components
    )
    return GeneratedRecord(identity, x, y, recipe.components, areas)


def synthetic_records(
    case: JsonObject,
    design: tuple[FactorRow, ...],
) -> list[GeneratedRecord]:
    rng = np.random.Generator(np.random.PCG64(case_seed(case)))
    replicates = positive_integer(case, "replicates_per_cell")
    records: list[GeneratedRecord] = []
    for cell_index, factor in enumerate(design):
        for replicate in range(replicates):
            components = _components(factor, replicate)
            separation = (
                components[-1].center_cm1 - components[0].center_cm1
            )
            half_span = max(
                80.0,
                4.0 * max(item.fwhm_cm1 for item in components)
                + separation / 2.0,
            )
            support = SpectrumSupport(
                factor.axis_center_cm1,
                factor.sampling_step_cm1,
                half_span,
                rng.uniform(
                    -factor.sampling_step_cm1 / 2.0,
                    factor.sampling_step_cm1 / 2.0,
                ),
            )
            recipe = SpectrumRecipe(
                factor,
                components,
                support,
                BaselineTruth(components[0], factor.baseline, half_span),
            )
            identity: JsonObject = {
                "record_id": (
                    f"synthetic-{cell_index:04d}-{replicate:02d}"
                ),
                "case_id": str(case["case_id"]),
                "kind": str(case["kind"]),
                "cell_index": cell_index,
                "replicate_index": replicate,
            }
            records.append(_record(rng, identity, recipe))
    return records
