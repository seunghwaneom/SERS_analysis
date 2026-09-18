from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from .marimo_ux import token
from .plotting import MATPLOTLIB_LOCK
from .types import AnalysisPlanDraft, SpectralRecord


def _png(figure: Figure) -> bytes:
    stream = BytesIO()
    FigureCanvasAgg(figure).print_png(stream)
    figure.clear()
    return stream.getvalue()


def raw_preview(record: SpectralRecord, draft: AnalysisPlanDraft | None,
                selected_centers: Sequence[float] = ()) -> bytes:
    """Raw spectrum with discovered candidates and the analyst's selection.

    ``selected_centers`` marks the rows currently checked in the candidate
    table; it changes presentation only and never touches the native arrays.
    """
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        axis.plot(record.wavenumbers, record.intensities, color=token("accent"), lw=1)
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel="Raw intensity (counts, a.u.)",
                 title=Path(record.filepath).name)
        if draft is not None:
            axis.set_xlim(*draft.acquisition_profile.region_search.search_range_cm1)
            if draft.candidates is not None:
                for candidate in draft.candidates.candidates:
                    axis.axvline(candidate.center_cm1, color=token("signal"), alpha=.65, ls=":")
            for region in draft.selected_regions:
                axis.axvspan(*region.bounds_cm1, color=token("accent_soft"), alpha=.55)
        for center in selected_centers:
            axis.axvline(float(center), color=token("accent_dark"), lw=1.4, alpha=.9)
            axis.plot([float(center)], [1.0], marker="v", markersize=7,
                      color=token("accent_dark"), transform=axis.get_xaxis_transform(),
                      clip_on=False)
        axis.grid(alpha=.16, color=token("border"))
        return _png(figure)


def potential_raw_preview(record: SpectralRecord, window_cm1: Sequence[float],
                          role_bounds: Sequence[tuple[str, Sequence[float]]] = ()) -> bytes:
    """Observed native counts for the C review, before any role assignment.

    The observed profile is uncalibrated: the axes show native Raman shift and
    raw counts, and role bounds are drawn only as the analyst's proposed
    computational windows.
    """
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        axis.plot(record.wavenumbers, record.intensities, color=token("accent"), lw=1)
        low, high = (float(value) for value in window_cm1)
        axis.axvspan(low, high, color=token("accent_soft"), alpha=.35)
        axis.set_xlim(low - 0.05 * (high - low), high + 0.05 * (high - low))
        for label, bounds in role_bounds:
            left, right = (float(value) for value in bounds)
            axis.axvspan(left, right, color=token("signal"), alpha=.28)
            axis.annotate(str(label), xy=((left + right) / 2.0, 1.0),
                          xycoords=axis.get_xaxis_transform(),
                          ha="center", va="bottom", fontsize=8, color=token("ink"))
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel="Observed native counts",
                 title=f"{Path(record.filepath).name} · observed_profile_uncalibrated")
        axis.grid(alpha=.16, color=token("border"))
        return _png(figure)


def gallery_preview(registry: AnalysisGalleryRegistry, selection: GallerySelection) -> tuple[bytes, str]:
    import matplotlib.pyplot as plt

    with MATPLOTLIB_LOCK:
        figure = registry.build(selection)
        try:
            stream = BytesIO()
            FigureCanvasAgg(figure).print_png(stream)
            return stream.getvalue(), registry.caption(selection)
        finally:
            plt.close(figure)
            figure.clear()
