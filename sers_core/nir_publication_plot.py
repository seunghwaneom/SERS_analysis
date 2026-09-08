"""Orchestration for all five publication figure groups."""
from __future__ import annotations

from .nir_publication_plot_common import record_groups
from .nir_publication_plot_comparisons import (
    build_relative_comparison,
    comparison_scopes,
)
from .nir_publication_plot_quantities import build_quantities
from .nir_publication_plot_sensitivity import (
    build_failure_asset,
    build_sensitivity,
)
from .nir_publication_plot_spectra import (
    build_fit_diagnostics,
    build_overlay_heatmap,
)
from .nir_publication_plot_types import PublicationFigureAsset
from .nir_publication_result import PublicationQuantificationResult
from .visuals import VisualStyle


def build_nir_publication_figures(
    result: PublicationQuantificationResult,
    style: VisualStyle,
) -> tuple[PublicationFigureAsset, ...]:
    """Build exact-table-backed figures without changing numerical results."""
    assets: list[PublicationFigureAsset] = []
    for group in record_groups(result):
        for asset in (
            build_overlay_heatmap(result, group, style),
            build_fit_diagnostics(result, group, style),
            build_quantities(result, group, style),
        ):
            if asset is not None:
                assets.append(asset)
        assets.append(build_sensitivity(result, group, style))
    assets.extend(
        build_relative_comparison(result, scope, style)
        for scope in comparison_scopes(result)
    )
    failure_asset = build_failure_asset(result, style)
    if failure_asset is not None:
        assets.append(failure_asset)
    return tuple(assets)
