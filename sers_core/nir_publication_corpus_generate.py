"""Hierarchical null and known-change validation cohort generation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .nir_publication_corpus_design import NOISES, NULL_SNRS, NULL_WIDTHS, SHAPES, selected_design
from .nir_publication_corpus_shapes import BaselineTruth, SpectrumSupport
from .nir_publication_corpus_spectra import SpectrumRecipe, _record, synthetic_records
from .nir_publication_corpus_types import (Component, FactorRow, FrozenCorpusProtocol, GeneratedRecord, case_seed, finite_numbers, positive_integer)
from .nir_publication_types import JsonObject

@dataclass(frozen=True, slots=True)
class CohortPlan:
    case_id: str
    kind: str
    cohort_index: int
    factor: FactorRow
    physical_spots: int
    scans_per_spot: int
    voltages: tuple[float, ...]
    change_type: str | None
    change_sign: float


def _cohort_records(
    rng: np.random.Generator,
    plan: CohortPlan,
) -> list[GeneratedRecord]:
    width_changes = plan.change_type in {"width", "mixed"}
    maximum_width = plan.factor.fwhm_cm1 * (
        1.3 if width_changes else 1.0
    )
    half_span = max(
        80.0,
        4.0 * maximum_width + 0.2 * plan.factor.fwhm_cm1,
    )
    support = SpectrumSupport(
        plan.factor.axis_center_cm1,
        plan.factor.sampling_step_cm1,
        half_span,
        rng.uniform(
            -plan.factor.sampling_step_cm1 / 2.0,
            plan.factor.sampling_step_cm1 / 2.0,
        ),
    )
    records: list[GeneratedRecord] = []
    for spot in range(plan.physical_spots):
        spot_scale = math.exp(rng.normal(0.0, 0.25))
        base_height = plan.factor.height_to_noise_snr * spot_scale
        base_component = Component(
            plan.factor.axis_center_cm1,
            plan.factor.fwhm_cm1,
            base_height,
            plan.factor.shape,
        )
        for scan in range(plan.scans_per_spot):
            coefficients = rng.normal(0.0, 0.2 * base_height, 2)
            for voltage in plan.voltages:
                z_voltage = voltage / 0.4
                center = plan.factor.axis_center_cm1
                width = plan.factor.fwhm_cm1
                height = base_height
                if plan.change_type in {"center", "mixed"}:
                    center += (
                        plan.change_sign
                        * 0.2
                        * plan.factor.fwhm_cm1
                        * z_voltage
                    )
                if plan.change_type in {"width", "mixed"}:
                    width *= 1.0 + plan.change_sign * 0.3 * z_voltage
                if plan.change_type in {"height", "mixed"}:
                    height *= 1.0 + plan.change_sign * 0.3 * z_voltage
                component = Component(
                    center,
                    width,
                    height,
                    plan.factor.shape,
                )
                baseline = BaselineTruth(
                    base_component,
                    "linear",
                    half_span,
                    voltage,
                    float(coefficients[0]),
                    float(coefficients[1]),
                )
                identity: JsonObject = {
                    "record_id": (
                        f"{plan.case_id}-{plan.cohort_index:04d}-"
                        f"{spot:02d}-{scan:02d}-{voltage:+.1f}"
                    ),
                    "case_id": plan.case_id,
                    "kind": plan.kind,
                    "cohort_index": plan.cohort_index,
                    "physical_spot_index": spot,
                    "scan_index": scan,
                    "voltage_v": voltage,
                }
                recipe = SpectrumRecipe(
                    plan.factor,
                    (component,),
                    support,
                    baseline,
                )
                records.append(_record(rng, identity, recipe))
    return records


def cohort_records(
    case: JsonObject,
    design: tuple[FactorRow, ...],
    known: bool,
) -> list[GeneratedRecord]:
    rng = np.random.Generator(np.random.PCG64(case_seed(case)))
    cohorts = positive_integer(case, "cohorts")
    spots = positive_integer(case, "physical_spots")
    scans = positive_integer(case, "scans_per_spot")
    voltages = finite_numbers(case, "voltage_grid_v")
    records: list[GeneratedRecord] = []
    for cohort in range(cohorts):
        source = design[cohort % len(design)]
        factor = FactorRow(
            source.axis_center_cm1,
            "linear",
            "isolated",
            NULL_WIDTHS[cohort % len(NULL_WIDTHS)],
            25.0 if known else NULL_SNRS[cohort % len(NULL_SNRS)],
            NOISES[cohort % len(NOISES)],
            source.sampling_step_cm1,
            source.secondary_height_ratio,
            SHAPES[cohort % len(SHAPES)],
        )
        change_type = (
            ("center", "width", "height", "mixed")[cohort % 4]
            if known
            else None
        )
        sign = -1.0 if (cohort // 4) % 2 == 0 else 1.0
        plan = CohortPlan(
            str(case["case_id"]),
            str(case["kind"]),
            cohort,
            factor,
            spots,
            scans,
            voltages,
            change_type,
            sign,
        )
        records.extend(_cohort_records(rng, plan))
    return records


def generate_records(
    protocol: FrozenCorpusProtocol,
) -> tuple[list[GeneratedRecord], JsonObject]:
    synthetic = protocol.case("synthetic-spectrum-grid-v1")
    design, design_json = selected_design(synthetic)
    records = synthetic_records(synthetic, design)
    records.extend(
        cohort_records(
            protocol.case("null-voltage-cohorts-v1"),
            design,
            False,
        )
    )
    records.extend(
        cohort_records(
            protocol.case("known-changing-cohorts-v1"),
            design,
            True,
        )
    )
    return records, design_json
