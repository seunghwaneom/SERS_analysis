"""Read-only per-record and applied-potential projections of a resolved A result.

Rows retain record identity; no fitter, spectrum transformation or voltage
aggregation is performed by this module.
"""
from __future__ import annotations

from dataclasses import dataclass

from .nir_publication_quantities import publication_quantities
from .nir_publication_quantity_types import PublicationQuantityError
from .types import AnalysisResult


@dataclass(frozen=True, slots=True)
class StagedResultRow:
    region_id: str
    region_label: str
    filepath: str
    spot: str
    potential_v: float | None
    model_family: str
    component_count: int
    component_id: str
    center_cm1: float
    height: float
    area: float | None
    fwhm_cm1: float
    reduced_chi2: float | None
    warnings: tuple[str, ...]
    standard_errors: tuple[tuple[str, float], ...] | None


@dataclass(frozen=True, slots=True)
class FailedFitRow:
    region_id: str
    region_label: str
    filepath: str
    spot: str
    potential_v: float | None
    model_family: str
    component_count: int
    reason: str
    warnings: tuple[str, ...]


def _resolved(result: AnalysisResult) -> None:
    if not isinstance(result, AnalysisResult) or result.plan is None or result.draft is not None:
        raise ValueError("A resolved A result is required for staged result projection.")


def staged_result_rows(result: AnalysisResult) -> tuple[StagedResultRow, ...]:
    """One row per successful region/record/component, including OCV records."""
    _resolved(result)
    rows = []
    for region in result.region_results:
        for fit in region.fits:
            if not fit.success or not fit.components:
                continue
            try:
                quantities = publication_quantities(fit, fit.region_bounds_cm1).components
            except PublicationQuantityError:
                quantities = ()
            for index, component in enumerate(fit.components):
                quantity = quantities[index] if index < len(quantities) else None
                errors = (
                    tuple((error.name, error.standard_error) for error in component.standard_errors)
                    if fit.covariance is not None and component.standard_errors else None
                )
                if quantity is not None and quantity.standard_errors is not None:
                    errors_by_name = dict(errors or ())
                    errors_by_name.update(
                        fwhm_cm1=quantity.standard_errors[1],
                        area=quantity.standard_errors[3],
                    )
                    errors = tuple(errors_by_name.items())
                rows.append(StagedResultRow(
                    region_id=region.region.region_id,
                    region_label=region.region.region_id,
                    filepath=fit.filepath,
                    spot=fit.spot_folder or fit.spot_letter or "",
                    potential_v=fit.voltage if fit.is_voltage_applied else None,
                    model_family=fit.model_family,
                    component_count=len(fit.components),
                    component_id=component.component_id,
                    center_cm1=component.center_cm1,
                    height=component.height,
                    area=quantity.area if quantity is not None else None,
                    fwhm_cm1=component.fwhm_cm1,
                    reduced_chi2=fit.reduced_chi2,
                    warnings=tuple(fit.warnings),
                    standard_errors=errors,
                ))
    return tuple(rows)


def failed_fit_rows(result: AnalysisResult) -> tuple[FailedFitRow, ...]:
    """A separate ledger; failed fits never masquerade as zero-valued rows."""
    _resolved(result)
    return tuple(
        FailedFitRow(
            region.region.region_id, region.region.region_id,
            fit.filepath, fit.spot_folder or fit.spot_letter or "",
            fit.voltage if fit.is_voltage_applied else None,
            fit.model_family, len(fit.components), fit.error or "fit_failed",
            tuple(fit.warnings),
        )
        for region in result.region_results for fit in region.fits
        if not fit.success or not fit.components
    )


def potential_summary_rows(result: AnalysisResult) -> tuple[StagedResultRow, ...]:
    """Group by region/component/applied potential, retaining duplicate records."""
    return tuple(sorted(
        (row for row in staged_result_rows(result) if row.potential_v is not None),
        key=lambda row: (row.region_id, row.component_id, row.potential_v, row.filepath),
    ))
