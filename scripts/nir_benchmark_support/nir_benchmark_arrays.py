"""Ragged numerical projections for benchmark prediction and fit variants."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nir_candidate_inputs import CandidateDriverError
from sers_core.nir_publication_benchmark_types import PublicationBenchmarkResult
from sers_core.types import FitResult


@dataclass(frozen=True, slots=True)
class RaggedNumerics:
    prediction_component_offsets: np.ndarray
    prediction_values: np.ndarray
    prediction_standard_errors: np.ndarray
    prediction_covariance_offsets: np.ndarray
    prediction_covariance_shapes: np.ndarray
    prediction_covariance_values: np.ndarray
    variant_parameter_offsets: np.ndarray
    variant_parameter_values: np.ndarray
    variant_fit_covariance_offsets: np.ndarray
    variant_fit_covariance_shapes: np.ndarray
    variant_fit_covariance_values: np.ndarray
    variant_quantity_covariance_offsets: np.ndarray
    variant_quantity_covariance_shapes: np.ndarray
    variant_quantity_covariance_values: np.ndarray


def fit_parameter_values(fit: FitResult) -> tuple[float, ...]:
    """Project component fields in the fit's exact declared parameter order."""
    if not fit.success and not fit.components:
        return ()
    values: list[float] = []
    for name in fit.parameter_order:
        prefix, field = name.rsplit(".", 1)
        component = fit.components[int(prefix.removeprefix("component_"))]
        component_values = {
            "height": component.height,
            "center_cm1": component.center_cm1,
            "sigma_cm1": component.sigma_cm1,
            "eta": component.eta,
            "asymmetry": component.asymmetry,
        }
        value = component_values.get(field)
        if value is None:
            raise CandidateDriverError(f"Unsupported or unavailable fit parameter {name!r}.")
        values.append(value)
    return tuple(values)


class MatrixAccumulator:
    """Accumulate variable-size matrices for one ragged NPZ field."""

    __slots__ = ("offsets", "shapes", "values")

    def __init__(self) -> None:
        self.offsets: list[int] = [0]
        self.shapes: list[tuple[int, int]] = []
        self.values: list[float] = []

    def append(self, matrix: np.ndarray | None) -> None:
        if matrix is None:
            self.shapes.append((0, 0))
        else:
            self.shapes.append((matrix.shape[0], matrix.shape[1]))
            self.values.extend(float(item) for item in matrix.ravel(order="C"))
        self.offsets.append(len(self.values))


def numerical_projection(result: PublicationBenchmarkResult) -> RaggedNumerics:
    """Flatten all prediction and variant matrices with explicit ragged offsets."""
    prediction_components = [0]
    prediction_values: list[tuple[float, float, float, float]] = []
    prediction_errors: list[tuple[float, float, float, float]] = []
    prediction_covariances = MatrixAccumulator()
    variant_parameter_offsets = [0]
    variant_parameters: list[float] = []
    fit_covariances = MatrixAccumulator()
    quantity_covariances = MatrixAccumulator()
    for item in result.observations:
        prediction = item.prediction
        if prediction is not None:
            for claim in prediction.components:
                quantity = prediction.quantities.components[claim.quantity_index]
                prediction_values.append((quantity.center_cm1, quantity.fwhm_cm1, quantity.height, quantity.area))
                prediction_errors.append((np.nan, np.nan, np.nan, np.nan) if quantity.standard_errors is None else quantity.standard_errors)
        prediction_components.append(len(prediction_values))
        prediction_covariances.append(
            None if prediction is None else prediction.quantities.derived_covariance
        )
        for region in item.region_results:
            for variant in region.variants:
                fit = variant.fit
                if fit is not None:
                    variant_parameters.extend(fit_parameter_values(fit))
                variant_parameter_offsets.append(len(variant_parameters))
                fit_covariances.append(None if fit is None else fit.covariance)
                quantity_covariances.append(
                    None if variant.quantities is None else variant.quantities.derived_covariance
                )
    return RaggedNumerics(
        np.asarray(prediction_components, dtype=np.int64),
        np.asarray(prediction_values, dtype=np.float64).reshape((-1, 4)),
        np.asarray(prediction_errors, dtype=np.float64).reshape((-1, 4)),
        np.asarray(prediction_covariances.offsets, dtype=np.int64),
        np.asarray(prediction_covariances.shapes, dtype=np.int64).reshape((-1, 2)),
        np.asarray(prediction_covariances.values, dtype=np.float64),
        np.asarray(variant_parameter_offsets, dtype=np.int64),
        np.asarray(variant_parameters, dtype=np.float64),
        np.asarray(fit_covariances.offsets, dtype=np.int64),
        np.asarray(fit_covariances.shapes, dtype=np.int64).reshape((-1, 2)),
        np.asarray(fit_covariances.values, dtype=np.float64),
        np.asarray(quantity_covariances.offsets, dtype=np.int64),
        np.asarray(quantity_covariances.shapes, dtype=np.int64).reshape((-1, 2)),
        np.asarray(quantity_covariances.values, dtype=np.float64),
    )
