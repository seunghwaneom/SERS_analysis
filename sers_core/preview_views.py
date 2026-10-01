from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from .plotting import MATPLOTLIB_LOCK
from .discovery_background import DiscoveryBackgroundTrace
from .spot_summary import SpotSummary, build_spot_mean_figure
from .types import AnalysisPlanDraft, PeakCandidate, SpectralRecord
from .workspace_ux import result_intensity_unit

#: DESIGN.md section 2 tokens. This is a preview figure, so it follows the
#: console palette; publication figures keep their own scientific colour sets.
ACCENT = "#087F78"
ACCENT_DARK = "#075F5B"
ACCENT_SOFT = "#D6EAE6"
SIGNAL = "#E4A13A"
BORDER = "#C8D0C8"
INK = "#173034"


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
    units = result_intensity_unit((record,), (record.filepath,))
    if units == "단위 미상":
        units = "units unknown"
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        axis.plot(record.wavenumbers, record.intensities, color=ACCENT, lw=1)
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel=f"Raw intensity ({units})",
                 title=Path(record.filepath).name)
        if draft is not None:
            axis.set_xlim(*draft.acquisition_profile.region_search.search_range_cm1)
            if draft.candidates is not None:
                for candidate in draft.candidates.candidates:
                    axis.axvline(candidate.center_cm1, color=SIGNAL, alpha=.65, ls=":")
            for region in draft.selected_regions:
                axis.axvspan(*region.bounds_cm1, color=ACCENT_SOFT, alpha=.55)
        for center in selected_centers:
            axis.axvline(float(center), color=ACCENT_DARK, lw=1.4, alpha=.9)
            axis.plot([float(center)], [1.0], marker="v", markersize=7,
                      color=ACCENT_DARK, transform=axis.get_xaxis_transform(),
                      clip_on=False)
        axis.grid(alpha=.16, color=BORDER)
        return _png(figure)


def background_record_preview(
    trace: DiscoveryBackgroundTrace, *, search_range_cm1: tuple[float, float],
    candidates: Sequence[PeakCandidate] = (),
    selected_regions: Sequence[tuple[float, float]] = (),
    intensity_units: str = "units unknown",
) -> bytes:
    """Show exactly the corrected native search samples used for detection."""
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        if trace.reason is None:
            axis.plot(trace.x_context[trace.search_mask],
                      trace.corrected_context[trace.search_mask], color=ACCENT, lw=1)
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel=f"Corrected intensity ({intensity_units})",
                 title=Path(trace.filepath).name)
        axis.set_xlim(*search_range_cm1)
        for candidate in candidates:
            axis.axvline(candidate.center_cm1, color=SIGNAL, alpha=.65, ls=":")
        for low, high in selected_regions:
            axis.axvspan(low, high, color=ACCENT_SOFT, alpha=.55)
        axis.grid(alpha=.16, color=BORDER)
        return _png(figure)


def background_spot_mean_preview(
    summary: SpotSummary, *, candidates: Sequence[PeakCandidate] = (),
) -> bytes:
    """Display the corrected selected-SPOT mean with discovery markers."""
    with MATPLOTLIB_LOCK:
        figure = build_spot_mean_figure(summary)
        for axis in figure.axes:
            for candidate in candidates:
                axis.axvline(candidate.center_cm1, color=SIGNAL, alpha=.65, ls=":")
        return _png(figure)


def potential_raw_preview(record: SpectralRecord, window_cm1: Sequence[float],
                          role_bounds: Sequence[tuple[str, Sequence[float]]] = ()) -> bytes:
    """Observed native intensities for the C review, before any role assignment.

    The observed profile is uncalibrated: the axes show native Raman shift and
    recorded intensity units, and role bounds are drawn only as the analyst's
    proposed computational windows.
    """
    units = result_intensity_unit((record,), (record.filepath,))
    if units == "단위 미상":
        units = "units unknown"
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        axis.plot(record.wavenumbers, record.intensities, color=ACCENT, lw=1)
        low, high = (float(value) for value in window_cm1)
        axis.axvspan(low, high, color=ACCENT_SOFT, alpha=.35)
        axis.set_xlim(low - 0.05 * (high - low), high + 0.05 * (high - low))
        for label, bounds in role_bounds:
            left, right = (float(value) for value in bounds)
            axis.axvspan(left, right, color=SIGNAL, alpha=.28)
            axis.annotate(str(label), xy=((left + right) / 2.0, 1.0),
                          xycoords=axis.get_xaxis_transform(),
                          ha="center", va="bottom", fontsize=8, color=INK)
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel=f"Observed native intensity ({units})",
                 title=f"{Path(record.filepath).name} · observed_profile_uncalibrated")
        axis.grid(alpha=.16, color=BORDER)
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
