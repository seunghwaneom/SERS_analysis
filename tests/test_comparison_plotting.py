"""Comparison figure contracts: no pooling, separate metals and reference axes."""

from dataclasses import replace
from types import MappingProxyType

import matplotlib
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import (
    build_relative_a_figure,
    build_shape_figure,
    build_side_by_side_figure,
    build_slope_figure,
    render_multicohort_figures,
)
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from test_multicohort_types import _cohort, _projection, _reference_row, _request_fixture


def _comparison():
    first = _projection()
    projections = [replace(first, cohort_id=f"cohort-{label}", metal_folder_label=label,
                           source_record_ids=tuple(f"{label}-{r}" for r in first.source_record_ids))
                   for label in ("Ag", "Au", "Au2", None)]
    entries = tuple(_cohort(cohort_id=p.cohort_id, metal_folder_label=p.metal_folder_label,
                            member_paths=p.source_record_ids) for p in projections)
    unresolved = _cohort(cohort_id="undecided", metal_folder_label="Au", molecule="CPA EG",
                         member_paths=("unresolved-record",))
    ref = _request_fixture().references[0]
    ref = replace(ref, in_cohort_id=None, member_paths=(_reference_row().record_id,))
    request = ComparisonRequest("figures", "profile", entries + (unresolved,), references=(ref,))
    return StoredComparison(
        request,
        tuple(ItemStatus(e.cohort_id, "cohort", "resolved") for e in entries)
        + (ItemStatus("undecided", "cohort", "needs_analyst_decision", ("ambiguous",)),),
        MappingProxyType({p.cohort_id: p for p in projections}),
        MappingProxyType({ref.reference_id: (_reference_row(),)}),
    )


@pytest.mark.parametrize("quantity", ["Q1", "Q2"])
def test_forests_retain_every_cohort_and_component(quantity):
    comparison = _comparison()
    fig, series = build_slope_figure(comparison, "Au", quantity)
    FigureCanvasAgg(fig).draw()
    assert [s["cohort"] for s in series if s["kind"] == "cohort"] == ["cohort-Au", "undecided"]
    assert all(s["metal"] == "Au" for s in series)
    assert any(s["reason"] == "ambiguous" for s in series if s["kind"] == "unavailable")
    if quantity == "Q2":
        assert {s["component_rank"] for s in series if s["kind"] == "spot"} == {1, 2}
        assert any(s["se"] is None for s in series if s["kind"] == "spot")
        assert not any(s["kind"] == "reference" for s in series)
    else:
        refs = [s for s in series if s["kind"] == "reference"]
        assert refs[0]["axes_role"] == "reference"
        assert refs[0]["potential_v"] is None
        assert refs[0]["x"] == [_reference_row().c_cm1]


def test_references_never_on_potential_axes_even_with_applied_zero():
    comparison = _comparison()
    for builder in (build_relative_a_figure, build_shape_figure):
        fig, series = builder(comparison, "Au")
        FigureCanvasAgg(fig).draw()
        refs = [s for s in series if s["kind"] == "reference"]
        assert all(s["axes_role"] == "wavenumber" for s in refs)
        assert all(s["potential_v"] is None for s in refs)
        if builder == build_relative_a_figure:
            assert not refs
            assert any(0.0 in s["x"] for s in series if s["kind"] == "spot")
        else:
            assert refs[0]["y"] == list(_reference_row().normalised_y)


def test_three_spot_threshold_replicate_first_and_native_shape_spread():
    comparison = _comparison()
    projection = comparison.cohorts["cohort-Au"]
    spot = projection.regions[0].spots[0]
    # Replicates must not count as independent SPOTs for the median threshold.
    duplicate = replace(spot.observables[0], record_id="replicate", a_rel=1.15)
    spot = replace(spot, observables=spot.observables + (duplicate,), record_count=4)
    for count in (2, 3):
        region = replace(projection.regions[0], spots=tuple(replace(spot, spot_id=f"S{i}") for i in range(count)))
        saved = replace(comparison, cohorts={**comparison.cohorts, "cohort-Au": replace(projection, regions=(region,))})
        _, series = build_relative_a_figure(saved, "Au")
        medians = [s for s in series if s["kind"] == "median"]
        assert bool(medians) == (count >= 3)
        points = next(s for s in series if s["kind"] == "spot")
        assert points["y"][0] == np.mean([0.95, 1.15])
        _, series = build_shape_figure(saved, "Au")
        assert bool([s for s in series if s["kind"] == "spread_not_se"]) == (count >= 3)


def test_native_grid_mismatch_refused_without_interpolation():
    comparison = _comparison()
    projection = comparison.cohorts["cohort-Au"]
    region = projection.regions[0]
    second = replace(region.spots[0], spot_id="S2", shape_x_cm1=(2200, 2201, 2202))
    region = replace(region, spots=region.spots + (second,))
    comparison = replace(comparison, cohorts={**comparison.cohorts, "cohort-Au": replace(projection, regions=(region,))})
    _, series = build_shape_figure(comparison, "Au")
    assert any(s.get("reason") == "native_grid_mismatch" for s in series)
    assert not any(s["kind"] == "mean" for s in series)


def test_window_conflict_withholds_only_c_and_relative_a():
    comparison = _comparison()
    projection = comparison.cohorts["cohort-Au"]
    region = replace(projection.regions[0], window_cm1=(2201, 2249))
    other = replace(projection, cohort_id="other-Au", regions=(region,))
    entry = replace(comparison.request.cohorts[1], cohort_id=other.cohort_id, member_paths=("other-record",))
    comparison = replace(comparison, request=replace(comparison.request, cohorts=comparison.request.cohorts + (entry,)),
                         cohorts={**comparison.cohorts, other.cohort_id: other})
    for q in ("Q1", "Q2"):
        _, series = build_slope_figure(comparison, "Au", q)
        assert bool([s for s in series if s["kind"] == "spot"]) == (q == "Q2")
    _, series = build_relative_a_figure(comparison, "Au")
    assert not any(s["kind"] == "spot" for s in series)
    _, series = build_shape_figure(comparison, "Au")
    assert any(s["kind"] == "spot" for s in series)


def test_side_by_side_has_cohort_columns_and_four_quantity_rows():
    comparison = _comparison()
    fig, series = build_side_by_side_figure(comparison, "BN EG", "Au")
    FigureCanvasAgg(fig).draw()
    assert len(fig.axes) == 4
    assert {s["metal"] for s in series} == {"Au"}
    assert {"slope", "potential", "wavenumber"} <= {s["axes_role"] for s in series}


@pytest.mark.parametrize("quantity", ["Q1", "Q2", "side"])
def test_forest_annotations_fit_inside_png_canvas(quantity):
    comparison = _comparison()
    fig, _ = (build_side_by_side_figure(comparison, "BN EG", "Au") if quantity == "side"
              else build_slope_figure(comparison, "Au", quantity))
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    for ax in fig.axes:
        for text in ax.texts:
            bounds = text.get_window_extent(renderer)
            assert 0 <= bounds.x0 <= bounds.x1 <= fig.bbox.width
            assert 0 <= bounds.y0 <= bounds.y1 <= fig.bbox.height


def test_reference_strip_ticks_do_not_overlap_and_points_have_margins():
    comparison = _comparison()
    owner = comparison.request.references[0].reference_id
    references = tuple(replace(_reference_row(), record_id=f"ref-{i}", c_cm1=c)
                       for i, c in enumerate((2223.2, 2224.0, 2225.3)))
    comparison = replace(comparison, references={owner: references})
    fig, series = build_slope_figure(comparison, "Au", "Q1")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    ax = fig.axes[1]
    renderer = canvas.get_renderer()
    labels = [t.get_window_extent(renderer) for t in ax.get_xticklabels()
              if ax.get_xlim()[0] <= t.get_position()[0] <= ax.get_xlim()[1]]
    assert all(first.x1 < second.x0 for first, second in zip(labels, labels[1:]))
    for line in ax.lines:
        for x, y in zip(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())):
            screen_x, screen_y = ax.transData.transform((x, y))
            assert ax.bbox.x0 + 5 < screen_x < ax.bbox.x1 - 5
            assert ax.bbox.y0 + 5 < screen_y < ax.bbox.y1 - 5
    assert [s["x"] for s in series if s["kind"] == "reference"] == [[2223.2], [2224.0], [2225.3]]


def test_render_agg_series_ledger_and_no_replace(tmp_path, monkeypatch):
    comparison = _comparison()
    assert matplotlib.get_backend().lower() == "agg"
    import sers_core.comparison_plotting as plotting

    lock = plotting.MATPLOTLIB_LOCK

    class CheckedLock:
        depth = 0

        def __enter__(self):
            self.depth += 1
            lock.acquire()

        def __exit__(self, *args):
            lock.release()
            self.depth -= 1

    checked = CheckedLock()
    monkeypatch.setattr(plotting, "MATPLOTLIB_LOCK", checked)
    original = plotting.Figure.savefig

    def save(self, *args, **kwargs):
        assert checked.depth > 0
        return original(self, *args, **kwargs)

    monkeypatch.setattr(plotting.Figure, "savefig", save)
    ledger = render_multicohort_figures(comparison, tmp_path / "figures")
    assert {f["metal"] for f in ledger["figures"]} == {"Ag", "Au", "Au2", "no metal folder"}
    for figure in ledger["figures"]:
        assert (tmp_path / "figures" / figure["figure"]).is_file()
        assert {s["metal"] for s in ledger["series"] if s["figure"] == figure["figure"]} <= {figure["metal"]}
    with pytest.raises(FileExistsError):
        render_multicohort_figures(comparison, tmp_path / "figures")
