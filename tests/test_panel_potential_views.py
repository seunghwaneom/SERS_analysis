"""Display-only step-5 views of a joint-fit payload: weighting, spread and refusals."""
from __future__ import annotations

import numpy as np
import pytest

from sers_panel import potential_views as views

X = [2200.0, 2201.0, 2202.0]


def _record(record_id, voltage, y, fitted, x=X, sigma=1.0):
    y, fitted = np.asarray(y, float), np.asarray(fitted, float)
    return {"record_id": record_id, "voltage": voltage, "x": list(x), "y": y.tolist(),
            "fitted": fitted.tolist(), "residual": (y - fitted).tolist(),
            "noise_sigma": [sigma] * len(x)}


def _group(spot, records, **identity):
    return {"group_id": f"g-{spot}", "identity": {"metal": "Ag", "source_spot_id": spot,
                                                    "spot_label": spot, **identity},
            "models": {"R": {"records": records}}}


def _row(view, voltage):
    return next(row for row in view["rows"] if row["voltage"] == voltage)


def test_spots_weigh_equally_whatever_their_replicate_count():
    payload = {"groups": [
        # SPOT A has three replicates at 0 V, SPOT B one: B must still weigh half.
        _group("A", [_record("a1", 0.0, [1, 1, 1], [1, 1, 1]),
                     _record("a2", 0.0, [1, 1, 1], [1, 1, 1]),
                     _record("a3", 0.0, [1, 1, 1], [1, 1, 1])]),
        _group("B", [_record("b1", 0.0, [3, 3, 3], [2, 2, 2])]),
    ]}
    view = views.spot_mean_view(payload, "R")
    row = _row(view, 0.0)
    # Each SPOT is first divided by its own mean fitted peak (A: 1, B: 2).
    assert view["spot_scales"] == pytest.approx({"A": 1.0, "B": 2.0})
    assert np.allclose(row["mean_observed"], (1.0 + 3.0 / 2.0) / 2)
    assert np.allclose(row["mean_fitted"], 1.0)
    assert np.allclose(row["mean_residual"], row["mean_observed"] - row["mean_fitted"])
    assert np.allclose(row["spot_sd"], np.std([1.0, 1.5], ddof=1))
    assert (row["spot_count"], row["record_count"]) == (2, 4)


def test_one_spot_has_no_spread_and_a_spot_missing_a_potential_is_excluded():
    payload = {"groups": [
        _group("A", [_record("a0", 0.0, [1, 2, 1], [1, 2, 1]),
                     _record("a1", 0.5, [1, 3, 1], [1, 2, 1])]),
        _group("B", [_record("b0", 0.0, [5, 5, 5], [5, 5, 5])]),
    ]}
    view = views.spot_mean_view(payload, "R")
    assert view["common_spots"] == ["A"]
    assert view["excluded_spots"] == {"B": "no fitted curve at every potential"}
    assert all(row["spot_sd"] is None for row in view["rows"])


def test_differing_native_grids_are_refused_not_interpolated():
    payload = {"groups": [
        _group("A", [_record("a0", 0.0, [1, 1, 1], [1, 1, 1])]),
        _group("B", [_record("b0", 0.0, [1, 1, 1], [1, 1, 1], x=[2200.0, 2201.0, 2202.5])]),
    ]}
    row = _row(views.spot_mean_view(payload, "R"), 0.0)
    assert row["reason"] == "native grids differ between SPOTs (no interpolation)"
    assert "mean_observed" not in row


@pytest.mark.parametrize("second", [
    _group("B", [_record("b0", 0.0, [1, 1, 1], [1, 1, 1])], metal="Au"),
    _group("A", [_record("a9", 0.0, [1, 1, 1], [1, 1, 1])]),
])
def test_other_strata_and_repeated_spots_are_never_pooled(second):
    payload = {"groups": [_group("A", [_record("a0", 0.0, [1, 1, 1], [1, 1, 1])]), second]}
    view = views.spot_mean_view(payload, "R")
    assert view["unavailable"] is not None
    assert view["rows"] == []


def test_display_model_follows_report_order_and_needs_every_group():
    payload = {"groups": [
        {"group_id": "g1", "identity": {}, "models": {
            "S": {"records": [_record("r", 0.0, [1, 1, 1], [1, 1, 1])]},
            "RS": {"records": [_record("r", 0.0, [1, 1, 1], [1, 1, 1])]}}},
        {"group_id": "g2", "identity": {}, "models": {
            "RS": {"records": [_record("q", 0.0, [1, 1, 1], [1, 1, 1])]}}},
    ]}
    assert views.display_model(payload) == "RS"


def test_on_screen_json_drops_cc_named_entries_only():
    diagnostics = {
        "cc_envelope": {"continuous_envelope": 1.0},
        "total_envelope": {"continuous_envelope": 2.0},
        "slopes": [{"role": "CC_envelope", "value": 1.0}, {"role": "CN", "value": 2.0},
                   {"quantity": "cc_envelope_rigid_shift_slope_cm1_per_v"}],
        "g|R|apex_cm1|CC_envelope|-0.1": {"value": 3.0},
        "accuracy": 4.0,
    }
    assert views.without_cc(diagnostics) == {
        "total_envelope": {"continuous_envelope": 2.0},
        "slopes": [{"role": "CN", "value": 2.0}],
        "accuracy": 4.0,
    }


def test_recorded_background_is_subtracted_from_observed_and_fit_alike():
    record = _record("a0", 0.0, [5, 7, 5], [5, 6, 5])
    record["baseline"] = [4.0, 4.0, 4.0]
    view = views.spot_mean_view({"groups": [_group("A", [record])]}, "R")
    row = _row(view, 0.0)
    assert view["background_subtracted"] is True
    # Background removed first, then divided by the SPOT's fitted peak (2).
    assert np.allclose(row["mean_observed"], [0.5, 1.5, 0.5])
    assert np.allclose(row["mean_residual"], [0, 0.5, 0])


def test_step_five_draws_display_views_first_and_never_the_cc_envelope(tmp_path):
    import re

    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from tests.test_session_workflow import _approved_potential_workflow, _review_result

    workflow = _approved_potential_workflow(tmp_path)
    try:
        section = PotentialResponseSection(SessionState(workflow))
        workflow._state.potential_result = _review_result(workflow)
        section._render_result()
        markup = section.result_figures.object
        tags = re.findall(r'<summary><b>[^<]*</b> · <span class="sers-role-card__id">([^<]*)</span>',
                          markup)
        assert tags[:2] == ["display only", "display only"]
        assert markup.startswith('<details class="sers-figure-fold" open>')
        assert "envelope_shift" not in markup
        # Families with nothing recorded are listed once, never drawn.
        assert "component_slopes" not in tags
        assert "(component_slopes)" in markup
    finally:
        workflow.close()


def _width_payload(mode="constant", band_mode=None, fwhm=(20.0, 22.5)):
    groups = []
    for spot, value in zip(("A", "B"), fwhm):
        group = _group(spot, [_record(f"{spot}{v}", v, [1, 1, 1], [1, 1, 1]) for v in (0.0, 0.1)])
        # A loglinear width with a zero fitted slope looks as flat as a constant one.
        group["models"]["R"]["parameter_map"] = {"widths": {"c1": {
            "width_mode": mode, "fwhm_ref_cm1": value, "log_slope_per_v": 0.0}}}
        groups.append(group)
    return {"settings": {"bands": [{"role": "r1", "candidate_id": "c1",
                                    "width_mode": band_mode or mode}]}, "groups": groups}


def test_model_fixed_width_is_decided_from_declared_modes_not_flat_values():
    view = views.fixed_width_view(_width_payload())
    assert view is not None
    assert [(row["spot"], row["fwhm_cm1"]) for row in view["rows"]] == [("A", 20.0), ("B", 22.5)]
    assert view["role"] == "r1" and view["ratios"] == []
    assert views.fixed_width_view(_width_payload("loglinear")) is None
    assert views.fixed_width_view(_width_payload("constant", band_mode="loglinear")) is None


def test_model_fixed_width_figure_draws_one_point_per_spot_not_a_line_over_potential():
    view = views.fixed_width_view(_width_payload())
    assert view is not None
    (axis,) = views.fixed_width_figure(view).axes
    assert [np.asarray(line.get_xdata()).tolist() for line in axis.lines] == [[20.0], [22.5]]
    assert [label.get_text() for label in axis.get_yticklabels()] == ["A", "B"]


def _trajectory_payload():
    group = _group("A", [_record("a0", 0.0, [1, 1, 1], [1, 1, 1])])
    group["models"]["R"].update({
        "parameter_map": {"centers": {
            "c1": {"free_center_cm1": [2200.0, 2201.0]}, "c2": {"free_center_cm1": None}}},
        "observables": {
            "trajectories": {
                "status": "available", "voltage": [0.1, 0.0],
                "free_trajectories": {"centers_cm1": {"r1": [2201.0, 2200.0], "r2": [2300.0, 2301.0]}},
                "imposed_linear_predictions": {"centers_cm1": {"r1": [2201.2, 2200.1]}},
                "imposed_quadratic_predictions": {"centers_cm1": {}},
            },
            "registration": {"status": "available", "reference_voltage": 0.0,
                             "series": [{"voltage": 0.1, "shift_cm1": 0.4}]},
        },
    })
    return {"settings": {"bands": [{"role": "r1", "candidate_id": "c1"},
                                   {"role": "r2", "candidate_id": "c2"}]}, "groups": [group]}


def test_center_trajectories_keep_the_report_labels_and_drop_the_registration_axis():
    from sers_core.potential_response_plotting import _plot_voltage_trajectories

    payload = _trajectory_payload()
    figure = views.center_trajectory_figure(payload)
    assert figure is not None
    labels = [axis.get_legend_handles_labels()[1] for axis in figure.axes]
    assert labels == [["A · R · free center r1", "A · R · imposed linear r1"],
                      ["A · R · constrained fitted center r2"]]
    assert [axis.get_ylabel() for axis in figure.axes] == ["Center (cm⁻¹)"] * 2
    # Same series and labels as the report's own center axis.
    report_center_axis = _plot_voltage_trajectories(payload).axes[0]
    assert sorted(sum(labels, [])) == sorted(report_center_axis.get_legend_handles_labels()[1])
    assert views.center_trajectory_figure({"groups": []}) is None


def test_a_summary_adds_the_spot_mean_view_only_when_the_result_supports_it(tmp_path):
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from sers_core.session_workflow import SessionWorkflow
    from tests.test_plot_quality_rendering import scientific_result
    from tests.test_reporting import _staged_reporting_result

    session = SessionState(SessionWorkflow())
    try:
        section = PotentialResponseSection(session)
        session.workflow._state.result = scientific_result()
        section._render_summary()
        assert section.summary_region.value == "region-one"
        assert "data:image/png;base64," in section.summary_plot.object
        assert "data:image/png;base64," in section.summary_spot_mean.object
        # Records fitted one by one have no SPOT potential set: a reason, no figure.
        session.workflow._state.result = _staged_reporting_result(str(tmp_path / "source.asc"))
        section._render_summary()
        assert "data:image/png;base64," in section.summary_plot.object
        assert "<img" not in section.summary_spot_mean.object
        assert "sers-muted-note" in section.summary_spot_mean.object
    finally:
        session.workflow.close()
