from __future__ import annotations

import numpy as np

from .nir_publication_covariance import propagate_covariance
from .nir_publication_geometry import project_component
from .nir_publication_quantity_types import (
    PublicationComponent,
    PublicationQuantities,
    PublicationQuantityError,
)
from .types import FitResult


def publication_quantities(
    fit_result: FitResult,
    support_bounds: tuple[float, float],
) -> PublicationQuantities:
    """Project a successful fit onto fixed-support publication quantities."""
    lower, upper = support_bounds
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise PublicationQuantityError(
            "invalid_support_bounds",
            "Support bounds must be finite and increasing.",
        )
    if not fit_result.success:
        return PublicationQuantities((), None, "unavailable", "fit_failed")
    if not fit_result.components:
        return PublicationQuantities((), None, "unavailable", "no_components")

    bounds = (float(lower), float(upper))
    projections = tuple(
        project_component(component, fit_result.model_family, bounds)
        for component in fit_result.components
    )
    covariance, standard_errors, reason = propagate_covariance(
        fit_result,
        projections,
    )
    if reason is not None:
        return PublicationQuantities(
            components=tuple(
                PublicationComponent(*projection.values, standard_errors=None)
                for projection in projections
            ),
            derived_covariance=None,
            uncertainty_kind="unavailable",
            uncertainty_unavailable_reason=reason,
        )

    assert standard_errors is not None
    return PublicationQuantities(
        components=tuple(
            PublicationComponent(
                *projection.values,
                standard_errors=standard_errors[index],
            )
            for index, projection in enumerate(projections)
        ),
        derived_covariance=covariance,
        uncertainty_kind="conditional_local",
        uncertainty_unavailable_reason=None,
    )
