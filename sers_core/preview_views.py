from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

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
# Candidate markers: a neutral slate, so they never read as a yellow potential trace.
CANDIDATE = "#647477"
BORDER = "#C8D0C8"
INK = "#173034"
#: Previews are shown stretched to the console column (about 1100 CSS px), so
#: render them above that width to stay sharp instead of being upscaled.
PREVIEW_DPI = 200


def _png(figure: Figure) -> bytes:
    # Preview labels and source filenames may contain Hangul. Preserve each
    # artist's configured font, adding installed glyph fallbacks locally.
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fallback = [name for name in (
        "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR",
        "Apple SD Gothic Neo", "AppleGothic",
    ) if name in installed]
    for text in figure.findobj(match=Text):
        families = text.get_fontfamily()
        text.set_fontfamily(families + [name for name in fallback if name not in families])
    stream = BytesIO()
    FigureCanvasAgg(figure)
    figure.savefig(stream, format="png", dpi=PREVIEW_DPI)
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
                    axis.axvline(candidate.center_cm1, color=CANDIDATE, alpha=.65, ls=":")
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
            axis.axvline(candidate.center_cm1, color=CANDIDATE, alpha=.65, ls=":")
        for low, high in selected_regions:
            axis.axvspan(low, high, color=ACCENT_SOFT, alpha=.55)
        axis.grid(alpha=.16, color=BORDER)
        return _png(figure)


def _label_groups(candidates: Sequence[PeakCandidate],
                  search_range_cm1: tuple[float, float]) -> list[list[PeakCandidate]]:
    """Group candidates whose rotated labels would overlap (closer than 1.2 % of the axis)."""
    gap = 0.012 * abs(float(search_range_cm1[1]) - float(search_range_cm1[0]))
    groups: list[list[PeakCandidate]] = []
    for candidate in sorted(candidates, key=lambda item: item.center_cm1):
        if groups and candidate.center_cm1 - groups[-1][-1].center_cm1 < gap:
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    return groups


def _group_label(labels: Sequence[str]) -> str:
    """Join labels sharing a word prefix: ``Candidate 1``, ``Candidate 2`` -> ``Candidate 1, 2``."""
    if len(labels) == 1:
        return labels[0]
    prefix = labels[0].rsplit(" ", 1)[0] + " " if " " in labels[0] else ""
    if prefix and all(label.startswith(prefix) for label in labels):
        return prefix + ", ".join(label[len(prefix):] for label in labels)
    return ", ".join(labels)


def candidate_decision_preview(
    traces: Sequence[DiscoveryBackgroundTrace], *, search_range_cm1: tuple[float, float],
    candidates: Sequence[PeakCandidate], names: Mapping[str, str],
    selected_ids: Sequence[str] = (),
    regions: Sequence[tuple[str, tuple[float, float]]] = (),
    proposed: Sequence[tuple[float, float]] = (), proposed_refused: bool = False,
    intensity_units: str = "units unknown",
) -> bytes:
    """Background-removed records and their display mean with candidates and regions."""
    usable = [trace for trace in traces if trace.reason is None and np.any(trace.search_mask)]
    selected = set(selected_ids)
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 4.2), layout="constrained")
        axis = figure.subplots()
        for trace in usable:
            axis.plot(trace.x_context[trace.search_mask], trace.corrected_context[trace.search_mask],
                      color=BORDER, lw=0.6, alpha=0.7)
        if usable:
            grid = usable[0].x_context[usable[0].search_mask]
            mean = np.mean([np.interp(grid, trace.x_context[trace.search_mask],
                                      trace.corrected_context[trace.search_mask]) for trace in usable], axis=0)
            axis.plot(grid, mean, color=ACCENT, lw=1.6, label=f"display mean of {len(usable)} records")
        for label, (low, high) in regions:
            axis.axvspan(low, high, color=ACCENT_SOFT, alpha=0.55)
            axis.text((low + high) / 2, 0.98, label, transform=axis.get_xaxis_transform(), ha="center",
                      va="top", fontsize=8, color=ACCENT_DARK, weight="bold")
        for index, (low, high) in enumerate(proposed):
            axis.axvspan(low, high, fill=False, hatch="//", edgecolor=SIGNAL, lw=1.2,
                         label=("proposed region (refused)" if proposed_refused else "proposed region")
                         if index == 0 else None)
        for candidate in candidates:
            chosen = candidate.candidate_id in selected
            axis.axvline(candidate.center_cm1, color=ACCENT_DARK if chosen else CANDIDATE,
                         lw=1.6 if chosen else 1.0, alpha=0.95 if chosen else 0.7, ls="-" if chosen else ":")
        axis.set_xlim(*search_range_cm1)
        for group in _label_groups(candidates, search_range_cm1):
            chosen = any(candidate.candidate_id in selected for candidate in group)
            axis.text(float(np.mean([candidate.center_cm1 for candidate in group])), 1.01,
                      _group_label([names.get(candidate.candidate_id, candidate.candidate_id)
                                    for candidate in group]),
                      transform=axis.get_xaxis_transform(), rotation=90, ha="center", va="bottom", fontsize=7,
                      color=ACCENT_DARK if chosen else INK, weight="bold" if chosen else "normal")
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel=f"Corrected intensity ({intensity_units})")
        axis.set_xlim(*search_range_cm1)
        axis.grid(alpha=.16, color=BORDER)
        if axis.get_legend_handles_labels()[0]:
            figure.legend(*axis.get_legend_handles_labels(), fontsize=8,
                          loc="outside lower center", ncol=2, frameon=False)
        return _png(figure)


def background_spot_mean_preview(
    summary: SpotSummary, *, candidates: Sequence[PeakCandidate] = (),
) -> bytes:
    """Display the corrected selected-SPOT mean with discovery markers."""
    with MATPLOTLIB_LOCK:
        figure = build_spot_mean_figure(summary)
        for axis in figure.axes:
            for candidate in candidates:
                axis.axvline(candidate.center_cm1, color=CANDIDATE, alpha=.65, ls=":")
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
            FigureCanvasAgg(figure)
            figure.savefig(stream, format="png", dpi=PREVIEW_DPI)
            return stream.getvalue(), registry.caption(selection)
        finally:
            plt.close(figure)
            figure.clear()
