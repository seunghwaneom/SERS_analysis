"""Small real core objects for publication adapter tests."""
from __future__ import annotations

import numpy as np

from sers_core.config import built_in_acquisition_profile
from sers_core.models import pseudo_voigt, publication_quantities
from sers_core.nir_publication_conditions import AcquisitionSettings
from sers_core.nir_publication_identity import AcquisitionIdentity
from sers_core.nir_publication_result import (
    OperationalValidity, PublicationComponentResult, PublicationFitVariant,
    PublicationRecordRegionResult, PublicationValidity,
)
from sers_core.types import (
    CandidateSet, ComponentRecommendation, FitResult, ModelAssessment,
    ModelChoice, PeakComponentFit, SelectedRegion, SpectralRecord,
)


def record_result(
    *, spot: str = "A", scan: str = "1", potential: float = 0.0,
    cohort: str = "cohort-fixture",
) -> PublicationRecordRegionResult:
    record_id = f"{spot}/{scan}/{potential:g}.asc"
    filepath = f"/synthetic/{record_id}"
    x = np.linspace(91.0, 111.0, 81)
    height, center, sigma = 7.0 * (1.0 + potential), 101.5 + 0.3 * potential, 2.3
    fitted = pseudo_voigt(x, height, center, sigma, 0.4)
    baseline = np.ones_like(x)
    record = SpectralRecord(
        filepath, None, potential, 0, f"SPOT{spot}{scan}", spot, x,
        fitted + baseline, {"intensity_units": "counts"},
    )
    identity = AcquisitionIdentity(
        record_id, "experiment", f"experiment/SPOT{spot}{scan}", "condition",
        "molecule", "2026-09-07", spot, scan, 0, "applied", potential,
        f"{potential:g} V", (91.0, 111.0, 81),
        AcquisitionSettings(
            "1 s", 1, "10 mW", "50x", "1200", "785 nm", "100 um", (), (), (),
        ),
    )
    region = SelectedRegion("band-1", (91.0, 111.0), (), "automatic", "Fixture")
    component = PeakComponentFit("component-0", None, height, center, sigma, 0.4, None, -1.0, ())
    fit = FitResult(
        filepath, region.region_id, region.bounds_cm1, "pseudo_voigt", (component,),
        tuple(f"component_0.{name}" for name in ("height", "center_cm1", "sigma_cm1", "eta")),
        np.eye(4) * 1e-3, True, None,
        x_roi=x, y_roi=fitted, fitted_y=fitted, baseline=baseline,
        x_corrected=x, y_corrected=fitted,
    )
    choice = ModelChoice("pseudo_voigt", 1)
    assessment = ModelAssessment(
        choice, 1, len(x), 4, 1.0, 9.0, 10.0, 11.0, 1.0, True, (), (),
    )
    variant = PublicationFitVariant(
        "iarpls-pv1-independent-fixture", "selected_candidate", "iarpls",
        "independent", "a" * 64, choice, fit,
        publication_quantities(fit, region.bounds_cm1), assessment,
        OperationalValidity("fit_succeeded", ()),
        (PublicationComponentResult("component-0", None, 0, PublicationValidity("supported", ())),),
    )
    return PublicationRecordRegionResult(
        record_id, cohort, record, identity, region,
        CandidateSet(region.bounds_cm1, (), built_in_acquisition_profile().discovery, (record_id,)),
        ComponentRecommendation(region.region_id, "recommended", choice, (assessment,), "Fixture"),
        (variant,), variant.variant_id,
    )
