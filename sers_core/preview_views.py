from __future__ import annotations

from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from .plotting import MATPLOTLIB_LOCK
from .types import AnalysisPlanDraft, SpectralRecord

#: DESIGN.md section 2 tokens. This is a preview figure, so it follows the
#: console palette; publication figures keep their own scientific colour sets.
ACCENT = "#087F78"
SIGNAL = "#E4A13A"


def raw_preview(record: SpectralRecord, draft: AnalysisPlanDraft | None) -> bytes:
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axis = figure.subplots()
        axis.plot(record.wavenumbers, record.intensities, color=ACCENT, lw=1)
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel="Raw intensity (a.u.)",
                 title=Path(record.filepath).name)
        if draft is not None:
            axis.set_xlim(*draft.acquisition_profile.region_search.search_range_cm1)
            if draft.candidates is not None:
                for candidate in draft.candidates.candidates:
                    axis.axvline(candidate.center_cm1, color=SIGNAL, alpha=.65, ls=":")
            for region in draft.selected_regions:
                axis.axvspan(*region.bounds_cm1, color=ACCENT, alpha=.10)
        axis.grid(alpha=.16)
        stream = BytesIO()
        FigureCanvasAgg(figure).print_png(stream)
        figure.clear()
        return stream.getvalue()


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
