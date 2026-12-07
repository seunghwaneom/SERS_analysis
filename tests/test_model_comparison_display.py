"""Display contracts for the pooled model comparison figure (chart + detail table).

Fixtures are synthetic assessments: no fitting, no holdout access. Scores are
arbitrary finite/non-finite values chosen to exercise the display states.
"""

from __future__ import annotations

from io import BytesIO
import math
import warnings

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle

matplotlib.use("Agg", force=True)

from sers_core.plotting import (
    MATPLOTLIB_LOCK,
    _model_evidence_layout,
    _scientific_style,
    build_global_model_evidence_figure,
    headless_figures,
)
from sers_core.types import (
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    RegionAnalysisResult,
    SelectedRegion,
)


REGION_ID = "region-one"
PV1 = ModelChoice("pseudo_voigt", 1)
APV1 = ModelChoice("asymmetric_pseudo_voigt", 1)
PV2 = ModelChoice("pseudo_voigt", 2)
APV2 = ModelChoice("asymmetric_pseudo_voigt", 2)
LONG_REASON = "optimizer_did_not_converge_after_maximum_iterations_with_supplied_initial_guesses"
SCORE_CELLS_PER_ROW = 5
DETAIL_CELLS_PER_ROW = 2


def _assessment(
    choice: ModelChoice,
    *,
    aicc: float | None,
    bic: float | None,
    eligible: bool = True,
    fit_status: str | None = "fit_success",
    rejection_reasons: tuple[str, ...] = (),
) -> ModelAssessment:
    return ModelAssessment(
        choice=choice,
        record_count=3,
        n_points=400,
        n_parameters=4 * choice.component_count,
        neg2_log_likelihood=None,
        aic=None,
        aicc=aicc,
        bic=bic,
        covariance_condition=None,
        eligible=eligible,
        rejection_reasons=rejection_reasons,
        residuals=(),
        fit_status=fit_status,
    )


def _decision(choice: ModelChoice, origin: str = "analyst_accept") -> FinalRegionDecision:
    return FinalRegionDecision(
        region_id=REGION_ID, choice=choice, origin=origin, override_reason=None,
        decided_by="analyst", decided_at="2026-11-06T00:00:00Z",
    )


def _region_result(
    assessments: tuple[ModelAssessment, ...],
    *,
    decision: FinalRegionDecision,
    recommendation: ModelChoice | None = None,
    status: str = "recommended",
    rationale: str = "fixture rationale",
) -> RegionAnalysisResult:
    region = SelectedRegion(
        region_id=REGION_ID, bounds_cm1=(2200.0, 2280.0), candidate_ids=("candidate-a",),
        selection_origin="manual", rationale="fixture region",
    )
    return RegionAnalysisResult(
        region=region,
        recommendation=ComponentRecommendation(
            region_id=REGION_ID, status=status, recommendation=recommendation,
            assessments=assessments, rationale=rationale,
        ),
        final_decision=decision,
        fits=(),
        summaries={},
    )


def _finite_fixture() -> RegionAnalysisResult:
    """Minimum AICc on an ineligible model, minimum BIC on the selected model."""
    return _region_result(
        (
            _assessment(PV1, aicc=120.5, bic=118.0),
            _assessment(APV1, aicc=94.0, bic=100.0, eligible=False,
                        rejection_reasons=("width_out_of_bounds", "insufficient_component_separation")),
            _assessment(PV2, aicc=96.125, bic=97.5),
        ),
        decision=_decision(PV2),
        recommendation=PV2,
    )


def _layout(result: RegionAnalysisResult):
    return _model_evidence_layout(result, _scientific_style(None))


def _row_cells(layout, index: int):
    """Score cells and detail cells of the index-th model block, in document order."""
    per_row = SCORE_CELLS_PER_ROW + DETAIL_CELLS_PER_ROW
    start = SCORE_CELLS_PER_ROW + index * per_row
    block = layout.cells[start:start + per_row]
    return block[:SCORE_CELLS_PER_ROW], block[SCORE_CELLS_PER_ROW:]


def _build(result: RegionAnalysisResult):
    with MATPLOTLIB_LOCK, headless_figures():
        return build_global_model_evidence_figure(result)


def _visible_text(figure) -> str:
    return "\n".join(
        [axis.get_title() for axis in figure.axes]
        + [axis.get_xlabel() for axis in figure.axes]
        + [item.get_text() for axis in figure.axes for item in axis.texts]
        + [item.get_text() for axis in figure.axes for item in (axis.get_legend().get_texts() if axis.get_legend() else ())]
    )


def test_deltas_reference_each_metric_minimum_not_the_selected_model() -> None:
    layout = _layout(_finite_fixture())
    assert [(row.delta_aicc, row.delta_bic) for row in layout.rows] == [(26.5, 20.5), (0.0, 2.5), (2.125, 0.0)]
    header = layout.header.splitlines()
    assert header[0] == "Minimum finite AICc: 94.0 · asymmetric pseudo voigt · 1 component"
    assert header[1] == "Minimum finite BIC: 97.5 · pseudo voigt · 2 components"
    assert header[2] == "Selected for analysis: pseudo voigt · 2 components (analyst accept)"
    assert [row.selected for row in layout.rows] == [False, False, True]
    assert layout.rows[2].status == "selected for analysis · eligible"
    assert layout.rows[1].status == "ineligible"
    assert len(layout.cells) == SCORE_CELLS_PER_ROW + (SCORE_CELLS_PER_ROW + DETAIL_CELLS_PER_ROW) * 3
    assert [cell.text for cell in layout.cells[:SCORE_CELLS_PER_ROW]] == ["Model", "AICc", "ΔAICc", "BIC", "ΔBIC"]
    minimum_scores, _details = _row_cells(layout, 1)
    assert [cell.text for cell in minimum_scores] == ["asymmetric pseudo voigt\n1 component", "94.0", "0 (min)", "100.0", "+2.5"]
    assert {cell.emphasis for cell in minimum_scores} == {"ineligible"}
    selected_scores, _details = _row_cells(layout, 2)
    assert [cell.text for cell in selected_scores] == ["pseudo voigt\n2 components", "96.125", "+2.125", "97.5", "0 (min)"]
    assert {cell.emphasis for cell in selected_scores} == {"selected"}


def test_exact_ties_are_reported_without_tolerance() -> None:
    layout = _layout(_region_result(
        (
            _assessment(PV1, aicc=94.0, bic=100.0),
            _assessment(APV1, aicc=94.0, bic=100.0 + 1e-9),
            _assessment(PV2, aicc=94.0 + 1e-9, bic=100.0),
        ),
        decision=_decision(PV1),
    ))
    # Long header lines wrap at whitespace; unwrapping restores the logical line.
    header = layout.header.replace("\n", " ")
    assert "Minimum finite AICc: 94.0 · pseudo voigt · 1 component, asymmetric pseudo voigt · 1 component (exact tie)" in header
    assert "Minimum finite BIC: 100.0 · pseudo voigt · 1 component, pseudo voigt · 2 components (exact tie)" in header
    assert [_row_cells(layout, index)[0][2].text.replace("\n", "") for index in range(3)] == [
        "0 (min)", "0 (min)", f"+{(94.0 + 1e-9) - 94.0!r}",
    ]
    assert [_row_cells(layout, index)[0][4].text.replace("\n", "") for index in range(3)] == [
        "0 (min)", f"+{(100.0 + 1e-9) - 100.0!r}", "0 (min)",
    ]


def test_pooled_recommendation_and_selection_are_labelled_separately() -> None:
    layout = _layout(_region_result(
        (
            _assessment(APV1, aicc=94.0, bic=100.0, eligible=False, rejection_reasons=("width_out_of_bounds",)),
            _assessment(PV2, aicc=96.125, bic=97.5),
        ),
        decision=_decision(PV2, origin="analyst_override"),
        recommendation=APV1,
    ))
    _scores, recommended_details = _row_cells(layout, 0)
    _scores, selected_details = _row_cells(layout, 1)
    assert recommended_details[0].text == "Eligibility: ineligible · Selection: pooled recommendation · Fit status: fit_success"
    assert recommended_details[1].text == "Rejection reasons: width_out_of_bounds"
    assert selected_details[0].text == "Eligibility: eligible · Selection: selected for analysis (analyst override) · Fit status: fit_success"
    assert selected_details[1].text == "Rejection reasons: none"
    assert layout.header.splitlines()[2] == "Selected for analysis: pseudo voigt · 2 components (analyst override)"


def test_unavailable_scores_are_never_drawn_as_zero() -> None:
    result = _region_result(
        (
            _assessment(PV1, aicc=120.5, bic=None),
            _assessment(APV1, aicc=None, bic=math.inf, eligible=False, fit_status=None, rejection_reasons=("no_finite_solution",)),
            _assessment(PV2, aicc=math.nan, bic=None),
        ),
        decision=_decision(PV1),
    )
    layout = _layout(result)
    assert [(row.delta_aicc, row.delta_bic) for row in layout.rows] == [(0.0, None), (None, None), (None, None)]
    assert layout.header.splitlines()[1] == "Minimum finite BIC: unavailable"
    scores, details = _row_cells(layout, 1)
    assert [cell.text for cell in scores[1:]] == ["Unavailable"] * 4
    assert details[0].text == "Eligibility: ineligible · Selection: not selected · Fit status: unavailable"
    figure = _build(result)
    try:
        chart = figure.axes[0]
        bars = [patch for patch in chart.patches if isinstance(patch, Rectangle)]
        assert len(bars) == 1
        assert sorted(text.get_text() for text in chart.texts) == sorted(["0 (min)"] + ["unavailable"] * 5)
        assert len(chart.collections) == 0  # no status markers at x=0
    finally:
        plt.close(figure)


def test_failed_candidates_keep_supplied_scores_and_verbatim_reasons() -> None:
    layout = _layout(_region_result(
        (
            _assessment(PV1, aicc=96.0, bic=98.0),
            _assessment(APV2, aicc=94.0, bic=None, eligible=False, fit_status="fit_failed",
                        rejection_reasons=("fit_failed", LONG_REASON)),
        ),
        decision=_decision(PV1),
    ))
    assert layout.header.splitlines()[0] == "Minimum finite AICc: 94.0 · asymmetric pseudo voigt · 2 components"
    scores, details = _row_cells(layout, 1)
    assert [cell.text for cell in scores[1:]] == ["94.0", "0 (min)", "Unavailable", "Unavailable"]
    assert details[0].text == "Eligibility: ineligible · Selection: not selected · Fit status: fit_failed"
    assert details[1].text.startswith("Rejection reasons: fit_failed;")
    assert LONG_REASON in details[1].text.replace("\n", " ")
    assert LONG_REASON in details[1].text.splitlines()[-1]
    assert layout.rows[1].delta_aicc == 0.0 and layout.rows[0].delta_aicc == 2.0


def test_empty_assessments_keep_the_status_message() -> None:
    result = _region_result((), decision=_decision(PV1, origin="cli_plan"), recommendation=None, status="fit_failed",
                            rationale="Every candidate model failed to fit the pooled matrix.")
    figure = _build(result)
    try:
        assert len(figure.axes) == 1
        assert [text.get_text() for text in figure.axes[0].texts] == [
            "No pooled model evidence available",
            "Every candidate model failed to fit the pooled matrix.",
        ]
        assert tuple(figure.get_size_inches()) == (9.4, 4.8)
    finally:
        plt.close(figure)


def test_long_scores_and_reasons_remain_complete_without_cell_overlap() -> None:
    long_score = -1.2345678901234567e-05
    long_reason = "optimizer_" * 30
    result = _region_result(
        (
            _assessment(PV1, aicc=1233.5678901234567, bic=97523.308643211),
            _assessment(APV1, aicc=long_score, bic=long_score,
                        rejection_reasons=(long_reason,)),
        ),
        decision=_decision(APV1),
    )
    figure = _build(result)
    try:
        canvas = FigureCanvasAgg(figure)
        with MATPLOTLIB_LOCK:
            canvas.draw()
        table = figure.axes[1]
        visible = "\n".join(text.get_text() for text in table.texts).replace("\n", "")
        assert long_reason in visible
        assert repr(long_score) in visible
        assert repr(1233.5678901234567 - long_score) in visible
        assert repr(97523.308643211 - long_score) in visible
        renderer = canvas.get_renderer()
        bounds = [text.get_window_extent(renderer) for text in table.texts]
        for index, bound in enumerate(bounds):
            assert figure.bbox.contains(bound.x0, bound.y0)
            assert figure.bbox.contains(bound.x1, bound.y1)
            assert not any(bound.overlaps(other) for other in bounds[index + 1:])
    finally:
        plt.close(figure)


def test_rendered_figure_exposes_states_as_axis_text_and_draws_cleanly() -> None:
    result = _region_result(
        (
            _assessment(PV1, aicc=120.5, bic=118.0),
            _assessment(APV1, aicc=94.0, bic=100.0, eligible=False, rejection_reasons=("width_out_of_bounds",)),
            _assessment(PV2, aicc=96.125, bic=97.5),
            _assessment(APV2, aicc=94.0, bic=None, eligible=False, fit_status="fit_failed",
                        rejection_reasons=("fit_failed", LONG_REASON)),
        ),
        decision=_decision(PV2),
        recommendation=PV2,
    )
    figure = _build(result)
    try:
        assert len(figure.axes) == 2
        assert figure.get_size_inches()[0] == 9.4
        chart, table = figure.axes
        assert [text.get_text() for text in chart.get_legend().get_texts()] == ["ΔAICc", "ΔBIC"]
        assert sorted(text.get_text() for text in chart.texts) == sorted(
            ["+26.5", "0 (min)", "+2.125", "0 (min)", "+20.5", "+2.5", "0 (min)", "unavailable"]
        )
        assert len(chart.collections) == 0  # no status markers at x=0
        assert len([patch for patch in chart.patches if isinstance(patch, Rectangle)]) == 7
        assert [label.get_fontweight() for label in chart.get_yticklabels()] == ["normal", "normal", "bold", "normal"]
        assert not table.axison
        visible = _visible_text(figure)
        for token in ("ΔAICc", "ΔBIC", "eligible", "ineligible", "selected for analysis", "fit_failed",
                      "Unavailable", "pooled recommendation", LONG_REASON):
            assert token in visible
        assert "Lowest finite AICc" not in visible
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with MATPLOTLIB_LOCK:
                FigureCanvasAgg(figure).print_png(BytesIO())
    finally:
        plt.close(figure)
