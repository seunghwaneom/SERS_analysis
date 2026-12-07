from __future__ import annotations

import numpy as np
import pytest

from sers_core.analysis import (
    RemlSpotSlopeSummary,
    aggregate_spot_slopes,
    summarize_spot_slopes_reml,
)
from sers_core.types import (
    SlopeCovariance,
    SlopeCovarianceOrderEntry,
    SpotSlopeResult,
)


_MATRIX_ID = "a" * 64


def _spot_slope(
    spot_id: str,
    slope: float | None,
    se: float | None,
    *,
    region_id: str = "region-1",
    candidate_id: str = "cand-1",
    component_id: str = "comp-1",
) -> SpotSlopeResult:
    return SpotSlopeResult(
        region_id=region_id,
        matrix_id=_MATRIX_ID,
        selected_choice_id="pseudo_voigt_1",
        candidate_id=candidate_id,
        component_id=component_id,
        spot_id=spot_id,
        status="slope_included" if se is not None else "slope_ci_unavailable",
        method="correlated_gls" if se is not None else "ols",
        voltage_count=5,
        slope=slope,
        standard_error=se,
        interval_95=(
            None if slope is None or se is None else (slope - 1.96 * se, slope + 1.96 * se)
        ),
        interval_type=None if se is None else "local-linear correlated-covariance 95% interval",
        uncertainty_unavailable_reason=None if se is not None else "covariance_unavailable",
    )


def _diagonal_covariance(items: list[SpotSlopeResult]) -> SlopeCovariance:
    order = tuple(
        SlopeCovarianceOrderEntry(
            region_id=item.region_id,
            matrix_id=item.matrix_id,
            selected_choice_id=item.selected_choice_id,
            candidate_id=item.candidate_id,
            component_id=item.component_id,
            spot_id=item.spot_id,
        )
        for item in items
    )
    variances = np.asarray([float(item.standard_error) ** 2 for item in items], dtype=float)
    return SlopeCovariance(
        values=np.diag(variances),
        order=order,
        source="center_covariance_gls_propagation",
        interval_type="local-linear correlated-covariance 95% interval",
    )


def test_reml_summary_is_unavailable_for_single_spot_or_missing_covariance() -> None:
    single = [_spot_slope("SPOT A1", 10.0, 0.5)]
    single_summary = summarize_spot_slopes_reml(single, _diagonal_covariance(single))
    assert len(single_summary) == 1
    assert single_summary[0] == RemlSpotSlopeSummary(
        region_id="region-1",
        candidate_id="cand-1",
        component_id="comp-1",
        status="unavailable_single_spot",
        valid_spot_count=1,
        total_spot_count=1,
        reason="fewer_than_two_valid_spots",
    )

    no_cov = [_spot_slope("SPOT A1", 10.0, None), _spot_slope("SPOT B1", 12.0, None)]
    no_cov_summary = summarize_spot_slopes_reml(no_cov, None)
    assert len(no_cov_summary) == 1
    assert no_cov_summary[0].status == "unavailable_no_covariance"
    assert no_cov_summary[0].valid_spot_count == 2


def test_reml_summary_matches_gls_when_homogeneous_and_captures_tau_when_heterogeneous() -> None:
    # Homogeneous SPOTs: identical slopes with SE=1.0 -> tau^2 ~ 0, REML SE ~ GLS SE = 0.5.
    homogeneous = [_spot_slope(f"SPOT {i}", 10.0, 1.0) for i in range(4)]
    homo_cov = _diagonal_covariance(homogeneous)
    gls_homo = aggregate_spot_slopes(homogeneous, homo_cov)[0]
    reml_homo = summarize_spot_slopes_reml(homogeneous, homo_cov)[0]
    assert reml_homo.status == "available"
    assert reml_homo.reml_mean_slope == pytest.approx(gls_homo.mean_slope, abs=1e-6)
    assert reml_homo.between_spot_tau == pytest.approx(0.0, abs=1e-4)
    assert reml_homo.reml_standard_error == pytest.approx(gls_homo.standard_error, rel=1e-3)

    # Heterogeneous SPOTs: wide spread relative to within-spot SE=0.5 -> tau > 0 and REML SE > GLS SE.
    heterogeneous = [
        _spot_slope("SPOT A1", 5.0, 0.5),
        _spot_slope("SPOT B1", 10.0, 0.5),
        _spot_slope("SPOT C1", 15.0, 0.5),
        _spot_slope("SPOT D1", 20.0, 0.5),
    ]
    het_cov = _diagonal_covariance(heterogeneous)
    gls_het_before = aggregate_spot_slopes(heterogeneous, het_cov)[0]
    reml_het = summarize_spot_slopes_reml(heterogeneous, het_cov)[0]
    gls_het_after = aggregate_spot_slopes(heterogeneous, het_cov)[0]

    assert gls_het_before == gls_het_after
    assert reml_het.status == "available"
    assert reml_het.between_spot_tau is not None and reml_het.between_spot_tau > 4.0
    assert reml_het.reml_standard_error is not None
    assert gls_het_before.standard_error is not None
    assert reml_het.reml_standard_error > gls_het_before.standard_error * 5.0
    assert reml_het.reml_interval_95 is not None
    assert reml_het.reml_interval_95[0] < reml_het.reml_mean_slope < reml_het.reml_interval_95[1]


def test_panel_results_status_strip_renders_reml_only_for_multiple_valid_spots() -> None:
    from dataclasses import replace as dc_replace
    from sers_core.session_workflow import SessionWorkflow
    from sers_panel.sections.results import ResultSection
    from sers_panel.state import SessionState
    from test_plot_quality_rendering import scientific_result

    session = SessionState(SessionWorkflow())
    try:
        base_result = scientific_result()
        base_region = base_result.region_results[0]
        region_id = base_region.region.region_id
        choice_id = f"{base_region.final_decision.choice.family}_{base_region.final_decision.choice.component_count}"
        first_component = base_region.fits[0].components[0]
        cand_id = first_component.candidate_id or base_region.region.candidate_ids[0]
        comp_id = first_component.component_id

        def _make_spot(spot_id: str, slope: float, se: float) -> SpotSlopeResult:
            return SpotSlopeResult(
                region_id=region_id,
                matrix_id=_MATRIX_ID,
                selected_choice_id=choice_id,
                candidate_id=cand_id,
                component_id=comp_id,
                spot_id=spot_id,
                status="slope_included",
                method="correlated_gls",
                voltage_count=5,
                slope=slope,
                standard_error=se,
                interval_95=(slope - 1.96 * se, slope + 1.96 * se),
                interval_type="local-linear correlated-covariance 95% interval",
            )

        # 1 SPOT only -> no REML block rendered.
        one_spot = [_make_spot("SPOT A1", 10.0, 0.5)]
        one_cov = _diagonal_covariance(one_spot)
        one_agg = aggregate_spot_slopes(one_spot, one_cov)
        res_one = dc_replace(
            base_result,
            region_results=[
                dc_replace(base_region, spot_slopes=tuple(one_spot), slope_covariance=one_cov, aggregate_slopes=one_agg),
                *base_result.region_results[1:],
            ],
        )
        session.workflow._state.result = res_one
        section = ResultSection(session)
        section._refresh_registry()
        assert "data-reml-slope-summary" not in section.status_strip.object

        # 3 heterogeneous SPOTs -> renders REML block beside conditional GLS.
        multi_spot = [
            _make_spot("SPOT A1", 5.0, 0.5),
            _make_spot("SPOT B1", 10.0, 0.5),
            _make_spot("SPOT C1", 15.0, 0.5),
        ]
        multi_cov = _diagonal_covariance(multi_spot)
        multi_agg = aggregate_spot_slopes(multi_spot, multi_cov)
        res_multi = dc_replace(
            base_result,
            region_results=[
                dc_replace(base_region, spot_slopes=tuple(multi_spot), slope_covariance=multi_cov, aggregate_slopes=multi_agg),
                *base_result.region_results[1:],
            ],
        )
        session.workflow._state.result = res_multi
        section._refresh_registry()
        html = section.status_strip.object
        assert 'data-reml-slope-summary="1"' in html
        assert "REML" in html
        assert "GLS" in html
        assert "3/3 SPOTs" in html
    finally:
        session.workflow.close()
