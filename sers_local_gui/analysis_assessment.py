"""Model-assessment chart rendering for the staged desktop workflow."""

from __future__ import annotations

from matplotlib.figure import Figure

from .analysis_rendering import (
    AnalysisView,
    GlobalPresentationPayload,
    build_global_presentation_payload,
)
from .frames import COLORS


def render_assessment(
    figure: Figure,
    presentation: GlobalPresentationPayload,
    active_region_id: str | None = None,
) -> AnalysisView:
    axis = figure.add_subplot(111)
    region = next(
        (
            item
            for item in presentation.regions
            if item.region_id == active_region_id
        ),
        presentation.regions[0],
    )
    evidence_section = next(
        section
        for section in presentation.sections
        if section.key == "global-model-evidence"
    )
    items = tuple(
        item
        for item in evidence_section.items
        if item.key.startswith(f"{region.region_id}/")
    )
    values = tuple(dict(item.values) for item in items)
    labels = tuple(item.label for item in items)
    colors = [
        COLORS["signal"]
        if item.status == "recommended"
        else COLORS["accent"]
        if item.status == "eligible"
        else COLORS["disabled"]
        for item in items
    ]
    bars = axis.barh(
        range(len(labels)),
        [item["delta_aicc"] for item in values],
        color=colors,
        height=0.62,
    )
    axis.axvline(2.0, color=COLORS["muted"], linestyle=":", linewidth=1.0)
    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    axis.set_xlabel("ΔAICc from best model (0 is best; Δ < 2 is ambiguous)")
    axis.grid(axis="x", color=COLORS["border"], alpha=0.55, linewidth=0.7)
    for spine in axis.spines.values():
        spine.set_color(COLORS["border"])
    for item, value, bar in zip(items, values, bars):
        if not value["aicc_available"]:
            bar.set_hatch("//")
            bar.set_alpha(0.55)
        axis.text(
            max(bar.get_width() + 0.18, 0.42),
            bar.get_y() + bar.get_height() / 2.0,
            f"{item.status}\n{item.summary}",
            va="center",
            color=COLORS["ink"],
            fontsize=7,
        )
    axis.tick_params(colors=COLORS["ink"], labelsize=8)
    axis.set_xlim(0.0, region.assessment_axis_max)
    axis.set_facecolor(COLORS["surface"])
    figure.subplots_adjust(left=0.39, right=0.985, bottom=0.28, top=0.96)
    return AnalysisView(
        mode="assessed",
        title=f"Model comparison · {region.region_id}",
        summary=region.decision_summary,
        presentation=presentation,
    )
