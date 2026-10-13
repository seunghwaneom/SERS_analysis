from __future__ import annotations

import numpy as np

from sers_core.background_projection import build_background_basis
from sers_core.background_sensitivity import _coupling_diagnostics
from sers_core.types import ModelChoice

BOUNDS = (2200.0, 2251.2)
X = np.linspace(*BOUNDS, 81)
SIGMA = np.ones_like(X)


def _diagnostics(height: float, center: float, width: float):
    choice = ModelChoice("pseudo_voigt", 1)
    parameters = np.array([height, center, width, 0.3])
    y = np.zeros_like(X)
    basis = build_background_basis(X, SIGMA, BOUNDS, "linear")
    return _coupling_diagnostics(
        [X],
        [y],
        [SIGMA],
        (basis,),
        choice,
        parameters,
        "sigma",
    )


def test_narrow_peak_is_not_coupled_to_linear_background() -> None:
    diagnostics = _diagnostics(50.0, 2225.6, 2.5)

    assert diagnostics.rank_deficient is False
    assert diagnostics.scaled_condition is not None
    assert diagnostics.scaled_condition <= 1e6
    assert diagnostics.minimum_retained_sensitivity is not None
    assert diagnostics.minimum_retained_sensitivity >= 0.1


def test_very_broad_peak_is_flagged_as_background_coupled() -> None:
    diagnostics = _diagnostics(50.0, 2225.6, 400.0)

    assert diagnostics.minimum_retained_sensitivity is not None
    assert (
        diagnostics.rank_deficient
        or (diagnostics.scaled_condition or 0.0) > 1e6
        or diagnostics.minimum_retained_sensitivity < 0.1
    )


def test_zero_height_component_has_no_center_sensitivity() -> None:
    diagnostics = _diagnostics(0.0, 2225.6, 2.5)

    assert diagnostics.rank_deficient is True
    assert diagnostics.scaled_condition is None
