"""Joint diagnostic figures for the screen, preserving report order and content."""
from __future__ import annotations

import base64
import io
from collections.abc import Iterable
from html import escape
from typing import Any

from sers_core.ui_text import tr

FIGURE_ORDER = (
    "native_fit_residual", "voltage_trajectories",
    "area_widths", "component_slopes", "counterfactual_shapley",
    "injection_recovery",
)
# Built by the report but never shown in step 5: the Panel has no CC inputs.
# The saved report and package still contain it.
PANEL_HIDDEN_FIGURES = frozenset({"envelope_shift"})


def result_figure_titles() -> dict[str, str]:
    """Readable names for the joint result's figure families; ids stay visible."""
    return {
        "spot_mean": tr("Mean over SPOTs by potential · observed and fit",
                        "전위별 SPOT 평균 · 관측과 피팅"),
        "residual_map": tr("Residual map · every record", "잔차 지도 · 모든 기록"),
        # The report builder draws the first record of the first group only.
        "native_fit_residual": tr("First record: native fit and residual",
                                  "첫 기록: 원자료 피팅과 잔차"),
        "voltage_trajectories": tr("Center trajectories by potential", "전위별 중심 궤적"),
        "area_widths": tr("Area ratios and widths", "면적 비와 폭"),
        # The same family when the model holds every width over potential.
        "area_widths_fixed": tr("Area ratios · width fixed by the model",
                                "면적 비 · 모형이 고정한 폭"),
        "width_fixed": tr("Width fixed by the model · one value per SPOT",
                          "모형이 고정한 폭 · SPOT별 한 값"),
        "component_slopes": tr("Component slopes", "성분 기울기"),
        "counterfactual_shapley": tr("Shapley decomposition", "Shapley 분해"),
        "injection_recovery": tr("Injection recovery", "주입 회복"),
    }


def _notes_html(lines: Iterable[str]) -> str:
    items = "".join(f"<li>{escape(line)}</li>" for line in lines)
    return f'<ul class="sers-muted-note">{items}</ul>'


def result_figures_html(payload: dict[str, Any]) -> str:
    from sers_core.plotting import MATPLOTLIB_LOCK
    from sers_core.potential_response_reporting import (
        build_potential_response_figures,
    )

    from .. import potential_views as views

    parts: list[str] = []
    empty: list[str] = []
    titles = result_figure_titles()

    def fold(title: str, tag: str, figure: Any, note: str = "") -> str:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        figure.clear()
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        # One figure per fold, the first open: the rest stay one click
        # away instead of one long scroll.
        return (
            f'<details class="sers-figure-fold"{" open" if not parts else ""}>'
            f'<summary><b>{escape(title)}</b> · '
            f'<span class="sers-role-card__id">{escape(tag)}</span></summary>'
            f'<img src="data:image/png;base64,{encoded}" alt="{escape(tag)}" '
            f'style="width:100%;height:auto;">{note}</details>'
        )

    display_only = tr("display only", "표시 전용")
    model_id = views.display_model(payload)
    with MATPLOTLIB_LOCK:
        # Display-only views of every record come first; the report's
        # own families follow unchanged.
        if model_id is not None:
            view = views.spot_mean_view(payload, model_id)
            notes = _notes_html(views.spot_mean_notes(view))
            parts.append(fold(titles["spot_mean"], display_only,
                              views.spot_mean_figure(view), notes))
            parts.append(fold(titles["residual_map"], display_only,
                              views.residual_map_figure(payload, model_id)))
        built = build_potential_response_figures(payload)
        fixed_widths = views.fixed_width_view(payload)

        for name in dict.fromkeys((*FIGURE_ORDER, *built)):
            if name not in built:
                continue
            figure = built[name]
            # The center axis alone: the registration axis is a CC
            # quantity the Panel never fits. The saved report keeps it.
            if name == "voltage_trajectories":
                figure.clear()
                figure = views.center_trajectory_figure(payload)
                if figure is None:
                    empty.append(f"{titles.get(name, name)} ({name})")
                else:
                    parts.append(fold(titles[name], f"{name} · {display_only}", figure,
                                      _notes_html(views.center_trajectory_notes())))
                continue
            # A family whose every panel is the producer's own
            # "Unavailable" note says nothing for these roles: list it
            # once below instead of drawing it.
            if name in PANEL_HIDDEN_FIGURES or not views.figure_has_data(figure):
                figure.clear()
                if name not in PANEL_HIDDEN_FIGURES:
                    empty.append(f"{titles.get(name, name)} ({name})")
                continue
            # Widths the model holds over potential are flat by
            # construction: one value per SPOT instead of flat lines.
            if name == "area_widths" and fixed_widths is not None:
                figure.clear()
                parts.append(fold(
                    titles["area_widths_fixed" if fixed_widths["ratios"] else "width_fixed"],
                    f"{name} · {display_only}", views.fixed_width_figure(fixed_widths),
                    _notes_html(views.fixed_width_notes(fixed_widths))))
                continue
            parts.append(fold(titles.get(name, name), name, figure))
    if empty:
        parts.append(
            '<p class="sers-muted-note">'
            + escape(tr("Nothing recorded for these roles, so not drawn here "
                        "(the saved report keeps them): ",
                        "이 역할에는 기록된 값이 없어 여기서는 그리지 않습니다 "
                        "(저장 보고서에는 남습니다): "))
            + escape(", ".join(empty)) + "</p>")
    return "".join(parts)
