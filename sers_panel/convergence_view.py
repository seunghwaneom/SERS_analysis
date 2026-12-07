"""Optimizer iteration convergence view for the Panel result surface.

Reads only the completed ``AnalysisResult.optimizer_traces`` recorded from SciPy's
own per-iteration callback. It never refits and never invents samples: a result
without recorded traces (``None``) says so explicitly, and a result whose solver
calls produced no callbacks shows an empty state.

Traces are grouped region -> voltage matrix -> start -> phase. Warm and full
phases may optimise different grids, so each (phase, grid) pair gets its own
chart and objectives from different grids are never drawn on one axis.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape

from sers_core.types import OptimizerIterationTrace
from sers_core.ui_text import tr

_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#7f7f7f")
_WIDTH, _HEIGHT = 320.0, 190.0
_LEFT, _RIGHT, _TOP, _BOTTOM = 52.0, 10.0, 10.0, 34.0


def _grid_label(context: str) -> str:
    return {
        "bounded_grid": tr("bounded warm grid", "경계 제한 워밍 격자"),
        "full_native_grid": tr("full native grid", "전체 원 격자"),
    }.get(context, context)


def _tick(value: float) -> str:
    if value == 0.0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-2:
        return f"{value:.1e}"
    return f"{value:.3g}"


def _chart(
    series: Sequence[tuple[str, str, Sequence[float], Sequence[float]]],
    *,
    x_label: str,
    y_label: str,
    title: str,
) -> str:
    """One inline SVG line chart; ``series`` is ``(label, colour, xs, ys)``."""
    points = [(x, y) for _, _, xs, ys in series for x, y in zip(xs, ys, strict=True)]
    if not points:
        return ""
    x_min, x_max = min(p[0] for p in points), max(p[0] for p in points)
    y_min, y_max = min(p[1] for p in points), max(p[1] for p in points)
    log_y = y_min > 0.0 and y_max / y_min > 20.0
    if log_y:
        y_min, y_max = math.log10(y_min), math.log10(y_max)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    plot_w, plot_h = _WIDTH - _LEFT - _RIGHT, _HEIGHT - _TOP - _BOTTOM

    def sx(x: float) -> float:
        return _LEFT + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        value = math.log10(y) if log_y else y
        return _TOP + (1.0 - (value - y_min) / (y_max - y_min)) * plot_h

    def y_text(value: float) -> str:
        return _tick(10.0 ** value if log_y else value)

    parts = [
        f'<svg viewBox="0 0 {_WIDTH:g} {_HEIGHT:g}" width="100%" role="img" '
        f'aria-label="{escape(title)}" style="max-width:100%;height:auto;display:block">',
        f'<title>{escape(title)}</title>',
        f'<rect x="{_LEFT}" y="{_TOP}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#c9ced6"/>',
    ]
    for fraction in (0.0, 0.5, 1.0):
        gx = x_min + fraction * (x_max - x_min)
        gy = y_min + fraction * (y_max - y_min)
        parts.append(
            f'<text x="{sx(gx):.1f}" y="{_HEIGHT - _BOTTOM + 13}" font-size="9" '
            f'text-anchor="{"end" if fraction == 1.0 else "middle"}" fill="#444">'
            f'{escape(_tick(gx))}</text>'
        )
        parts.append(
            f'<text x="{_LEFT - 4}" y="{_TOP + (1 - fraction) * plot_h + 3:.1f}" font-size="9" '
            f'text-anchor="end" fill="#444">{escape(y_text(gy))}</text>'
        )
    parts.append(
        f'<text x="{_LEFT + plot_w / 2:.1f}" y="{_HEIGHT - 4}" font-size="10" '
        f'text-anchor="middle" fill="#222">{escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="10" y="{_TOP + plot_h / 2:.1f}" font-size="10" text-anchor="middle" '
        f'fill="#222" transform="rotate(-90 10 {_TOP + plot_h / 2:.1f})">{escape(y_label)}</text>'
    )
    for label, colour, xs, ys in series:
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}"
            for index, (x, y) in enumerate(zip(xs, ys, strict=True))
        )
        parts.append(
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.6">'
            f'<title>{escape(label)}</title></path>'
        )
        for x, y in zip(xs, ys, strict=True):
            parts.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2" fill="{colour}">'
                f'<title>{escape(label)}: {escape(_tick(x))}, {escape(_tick(y))}'
                '</title></circle>'
            )
    parts.append("</svg>")
    return "".join(parts)


def unavailable_html() -> str:
    return (
        '<div class="sers-muted-note" role="status" data-convergence="unavailable">'
        + escape(tr(
            "Optimizer convergence is unavailable: this result carries no recorded "
            "iteration traces (it was loaded from a saved or earlier result). Nothing "
            "is reconstructed; rerun the final analysis to record them.",
            "최적화 수렴 곡선을 사용할 수 없습니다: 이 결과에는 기록된 반복 추적이 "
            "없습니다(저장했거나 이전에 만든 결과입니다). 추정해서 채우지 않으며, "
            "최종 분석을 다시 실행하면 기록됩니다."))
        + "</div>"
    )


def convergence_html(
    traces: Sequence[OptimizerIterationTrace] | None,
    region_labels: Mapping[str, str] | None = None,
) -> str:
    """Return the convergence section for one completed result."""
    if traces is None:
        return unavailable_html()
    traces = tuple(trace for trace in traces if trace.iterations)
    if not traces:
        return (
            '<div class="sers-muted-note" role="status" data-convergence="empty">'
            + escape(tr(
                "No optimizer iterations were recorded for this result (for example, "
                "every solve was reused or ended before its first iteration).",
                "이 결과에는 기록된 최적화 반복이 없습니다(예: 모든 풀이를 재사용했거나 "
                "첫 반복 전에 끝났습니다)."))
            + "</div>"
        )
    labels = dict(region_labels or {})
    by_region: dict[str, dict[str, list[OptimizerIterationTrace]]] = {}
    for trace in traces:
        by_region.setdefault(trace.region_id, {}).setdefault(trace.matrix_id, []).append(trace)
    out = [
        '<div data-convergence="available">',
        '<p class="sers-muted-note">' + escape(tr(
            "Objective = weighted residual sum of squares at each actual SciPy iteration "
            "callback. Warm-start and full-grid solves may use different grids, so each gets "
            "its own chart. Objectives from different grids are not comparable. Function-evaluation "
            "counts and retry rounds are not iterations.",
            "목적함수 = SciPy 반복 콜백마다 기록한 가중 잔차제곱합입니다. 워밍 풀이와 "
            "전체 격자 풀이는 격자가 다를 수 있어 차트를 따로 둡니다. 서로 다른 격자의 "
            "목적함수는 비교할 수 없습니다. 함수 평가 횟수와 재시도 라운드는 반복이 아닙니다.")) + "</p>",
    ]
    for region_id, matrices in by_region.items():
        region_name = labels.get(region_id, region_id)
        out.append(f'<h5 class="sers-heading" data-region="{escape(region_id)}">'
                   f'{escape(tr("Region", "영역"))} {escape(region_name)}</h5>')
        for matrix_id, items in matrices.items():
            out.append(
                f'<details open data-matrix="{escape(matrix_id)}"><summary>'
                f'{escape(tr("Voltage matrix", "전압 행렬"))} '
                f'<code>{escape(matrix_id[:12])}</code></summary>'
            )
            groups: dict[tuple[str, str], list[OptimizerIterationTrace]] = {}
            for trace in items:
                groups.setdefault((trace.phase, trace.objective_context), []).append(trace)
            starts = sorted({(t.round_number, t.attempt_index) for t in items})
            colour_of = {start: _PALETTE[i % len(_PALETTE)] for i, start in enumerate(starts)}
            out.append(
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
                'gap:12px">'
            )
            for (phase, context), group in sorted(groups.items()):
                phase_text = tr("Warm", "워밍") if phase == "warm" else tr("Full", "전체")
                heading = f"{phase_text} · {_grid_label(context)}"
                series_it = []
                series_t = []
                for trace in sorted(group, key=lambda t: (t.round_number, t.attempt_index)):
                    label = (
                        f"{tr('start', '시작')} r{trace.round_number}·a{trace.attempt_index}"
                    )
                    colour = colour_of[(trace.round_number, trace.attempt_index)]
                    series_it.append((label, colour, trace.iterations, trace.objectives))
                    series_t.append((label, colour, trace.elapsed_seconds, trace.objectives))
                for x_label, series, kind in (
                    (tr("iteration", "반복"), series_it, "iteration"),
                    (tr("elapsed (s)", "경과 시간 (s)"), series_t, "elapsed"),
                ):
                    title = f"{heading} — {tr('objective', '목적함수')} / {x_label}"
                    out.append(
                        f'<figure style="margin:0" data-phase="{phase}" data-grid="{escape(context)}" '
                        f'data-axis="{kind}"><figcaption style="font-size:12px">{escape(title)}'
                        f'</figcaption>'
                        + _chart(series, x_label=x_label, y_label=tr("objective", "목적함수"),
                                 title=title)
                        + "</figure>"
                    )
            out.append("</div>")
            out.append(
                '<div style="max-width:100%;overflow-x:auto">'
                '<table style="font-size:12px;border-spacing:8px 4px;margin-top:6px;white-space:nowrap">'
                f'<thead><tr><th>{escape(tr("Start", "시작"))}</th>'
                f'<th>{escape(tr("Phase", "단계"))}</th>'
                f'<th>{escape(tr("Grid", "격자"))}</th>'
                f'<th>{escape(tr("Iterations", "반복"))}</th>'
                f'<th>{escape(tr("First objective", "처음 목적함수"))}</th>'
                f'<th>{escape(tr("Last objective", "마지막 목적함수"))}</th>'
                f'<th>{escape(tr("Elapsed (s)", "경과 시간 (s)"))}</th></tr></thead><tbody>'
            )
            for trace in sorted(
                items, key=lambda t: (t.round_number, t.attempt_index, t.phase)
            ):
                out.append(
                    '<tr>'
                    f'<td style="color:{colour_of[(trace.round_number, trace.attempt_index)]}">'
                    f'r{trace.round_number}·a{trace.attempt_index}</td>'
                    f'<td>{escape(trace.phase)}</td>'
                    f'<td>{escape(_grid_label(trace.objective_context))}</td>'
                    f'<td>{trace.iterations[-1]}</td>'
                    f'<td>{escape(_tick(trace.objectives[0]))}</td>'
                    f'<td>{escape(_tick(trace.objectives[-1]))}</td>'
                    f'<td>{escape(f"{trace.elapsed_seconds[-1]:.3f}")}</td></tr>'
                )
            out.append("</tbody></table></div></details>")
    out.append("</div>")
    return "".join(out)
