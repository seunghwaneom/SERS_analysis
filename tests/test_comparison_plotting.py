"""Comparison figure contracts: no pooling, separate metals and reference axes."""

from dataclasses import replace
import io
from types import MappingProxyType
import warnings

import matplotlib
import matplotlib.text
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


def test_side_by_side_aligns_quantity_scales_without_clipping_or_rounding():
    comparison = _comparison()
    first = comparison.cohorts["cohort-Au"]
    region = first.regions[0]
    spot = region.spots[0]
    changed_spot = replace(
        spot, c_slope_ols=-24.12345, c_slope_ols_se=8.0, c_slope_reason=None,
        centre_slopes=tuple(replace(c, slope_cm1_per_v=-8 * c.slope_cm1_per_v)
                            for c in spot.centre_slopes),
        observables=tuple(replace(o, a_rel=5 * o.a_rel if o.a_rel is not None else None)
                          for o in spot.observables),
        shape_y=tuple(3 * value for value in spot.shape_y),
    )
    second = replace(first, cohort_id="contrast",
                     regions=(replace(region, spots=(changed_spot,)),))
    entry = replace(comparison.request.cohorts[1], cohort_id="contrast",
                    member_paths=("contrast-record",))
    empty = replace(entry, cohort_id="empty", member_paths=("empty-record",))
    comparison = replace(
        comparison,
        request=replace(comparison.request, cohorts=comparison.request.cohorts + (entry, empty),
                        references=()),
        references={},
        cohorts={**comparison.cohorts, second.cohort_id: second},
        statuses=comparison.statuses + (
            ItemStatus("contrast", "cohort", "resolved"),
            ItemStatus("empty", "cohort", "failed", ("missing_data",)),
        ),
    )
    fig, series = build_side_by_side_figure(comparison, "BN EG", "Au")
    FigureCanvasAgg(fig).draw()
    for row in range(4):
        axes = [ax for ax in fig.axes if ax.get_subplotspec().rowspan.start == row]
        populated = [ax for ax in axes if ax.has_data()]
        assert len(populated) == 2
        assert populated[0].get_xlim() == populated[1].get_xlim()
        if row >= 2:
            assert populated[0].get_ylim() == populated[1].get_ylim()
        assert not axes[-1].get_xticks().size
    slope_axes = [ax for ax in fig.axes if ax.get_subplotspec().rowspan.start == 0]
    lo, hi = slope_axes[0].get_xlim()
    assert lo < -32.12345 < 4.0 < hi
    q1 = next(s for s in series if s["kind"] == "spot" and s["cohort"] == "contrast"
              and s["axes_role"] == "slope" and s["component_rank"] is None)
    assert q1["x"] == [-24.12345]
    assert q1["se"] == 8.0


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


def _membership_mismatch_comparison():
    """One Ag cohort refused because ten OCV files under it were 'unexpected'."""
    root = "G:\\공유 드라이브\\KAIST\\NIR\\20261027\\Ag\\PhCN"
    name = "PhCN SAM 633nm 5mW 20Xlense 100um grating2 5sx7 cell 2000"
    members = tuple(f"{root}\\{name} {v}V {s}.asc" for v in (-0.2, 0, 0.2) for s in range(1, 8))
    ocv = sorted(f"{root}\\OCV\\{name} OCV {i}.asc" for i in range(1, 11))
    cohort = _cohort(cohort_id="ag-phcn", molecule="PhCN SAM", metal_folder_label="Ag", date="20261027",
                     source_dir=root, member_paths=members, plan_source="automatic",
                     plan_path=None, plan_sha256=None)
    ref = replace(_request_fixture().references[1], reference_id="ag-phcn-ocv", molecule="PhCN SAM",
                  metal_folder_label="Ag", date="20261027", source_dir=root + "\\OCV",
                  member_paths=tuple(ocv), voltage_kinds=("ocv",) * len(ocv))
    reason = f"missing=[]; unexpected={ocv!r}"
    return StoredComparison(
        ComparisonRequest("shot", "profile", (cohort,), references=(ref,)),
        (ItemStatus("ag-phcn", "cohort", "membership_mismatch", (reason,)),
         ItemStatus("ag-phcn-ocv", "reference", "needs_analyst_decision",
                    ("lifecycle=assessed", "region-1:ambiguous"))),
        MappingProxyType({}), MappingProxyType({}),
    ), reason


def _builders(comparison, metal, molecule):
    return {
        "Q1": lambda: build_slope_figure(comparison, metal, "Q1"),
        "Q2": lambda: build_slope_figure(comparison, metal, "Q2"),
        "Q3": lambda: build_relative_a_figure(comparison, metal),
        "Q4": lambda: build_shape_figure(comparison, metal),
        "side": lambda: build_side_by_side_figure(comparison, molecule, metal),
    }


@pytest.mark.parametrize("quantity", ["Q1", "Q2", "Q3", "Q4", "side"])
def test_unresolved_reason_is_summarised_inside_its_axes(quantity):
    comparison, reason = _membership_mismatch_comparison()
    fig, series = _builders(comparison, "Ag", "PhCN SAM")[quantity]()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    shown = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    # Counts, not ten raw Windows paths, and no list repr in any drawn text.
    assert any("source files changed: 10 unexpected" in " ".join(text.split()) for text in shown)
    assert not any(":\\" in text or "unexpected=[" in text for text in shown)
    for ax in fig.axes:
        for text in ax.texts:
            bounds = text.get_window_extent(renderer)
            assert ax.bbox.y0 - 1 <= bounds.y0 <= bounds.y1 <= ax.bbox.y1 + 1, text.get_text()
    # The ledger keeps the full reason for audit.
    assert any(s.get("reason") == reason for s in series if s["kind"] == "unavailable")
    assert "1 cohort (0 resolved)" in fig.texts[-1].get_text()
    if quantity == "Q1":
        strip = fig.axes[1]
        assert len(strip.get_xticks()) == 0
        assert "needs analyst decision" in " ".join(strip.texts[0].get_text().split())
        assert any(s["axes_role"] == "reference" and s["kind"] == "unavailable" for s in series)
    if quantity in ("Q3", "Q4"):
        assert fig.axes[0].get_title() == "PhCN SAM | no resolved SPOT"


def _crowded_comparison():
    """Seven cohorts: long names, five SPOTs over two regions, failures with paths."""
    base = _projection()
    region = base.regions[0]
    spots = tuple(replace(region.spots[0], spot_id=f"SPOT{c}1") for c in "ABCDE")
    two = replace(base, regions=(replace(region, spots=spots), replace(region, region_id="r2", spots=spots[:3])))
    cohorts, projections, statuses = [], {}, []
    for i in range(7):
        molecule = "4-aminobenzenethiol EG long compound label" if i % 2 else "BN EG"
        projection = replace(two if i < 4 else base, cohort_id=f"c{i}", molecule=molecule,
                             source_record_ids=tuple(f"c{i}-{r}" for r in base.source_record_ids))
        cohorts.append(_cohort(cohort_id=f"c{i}", molecule=molecule, date=f"2026080{i}",
                               member_paths=projection.source_record_ids))
        if i < 5:
            projections[f"c{i}"] = projection
            statuses.append(ItemStatus(f"c{i}", "cohort", "resolved"))
        else:
            statuses.append(ItemStatus(f"c{i}", "cohort", "failed",
                                       ("FileNotFoundError: [Errno 2] No such file: '/data/NIR/x.asc'",)))
    return StoredComparison(ComparisonRequest("crowded", "profile", tuple(cohorts)), tuple(statuses),
                            MappingProxyType(projections), MappingProxyType({}))


def _drawn_texts(fig):
    items = [t for t in fig.texts if t.get_text()] + list(fig.legends)
    for ax in fig.axes:
        items += [t for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label)
                  if t.get_text()] + list(ax.texts) + ([ax.get_legend()] if ax.get_legend() else [])
        for axis, (low, high) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            index = 0 if axis is ax.xaxis else 1
            items += [t for t in axis.get_ticklabels()
                      if t.get_text() and low - 1e-9 <= t.get_position()[index] <= high + 1e-9]
    return items


@pytest.mark.parametrize("scenario", ["fixture", "crowded", "mismatch"])
@pytest.mark.parametrize("quantity", ["Q1", "Q2", "Q3", "Q4", "side"])
def test_figure_texts_neither_overlap_nor_leave_the_canvas(scenario, quantity):
    comparison, metal = {
        "fixture": (_comparison(), "Au"), "crowded": (_crowded_comparison(), "Au"),
        "mismatch": (_membership_mismatch_comparison()[0], "Ag"),
    }[scenario]
    molecule = "PhCN SAM" if scenario == "mismatch" else "BN EG"
    fig, _ = _builders(comparison, metal, molecule)[quantity]()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    boxes = [(item, item.get_window_extent(renderer)) for item in _drawn_texts(fig)]
    for item, box in boxes:
        assert -1 <= box.x0 <= box.x1 <= fig.bbox.width + 1, item
        assert -1 <= box.y0 <= box.y1 <= fig.bbox.height + 1, item
    for index, (first, a) in enumerate(boxes):
        for second, b in boxes[index + 1:]:
            if a.overlaps(b):
                shared = a.intersection(a, b)
                assert shared.width <= 1 or shared.height <= 1, (first, second)


def test_spot_legend_does_not_repeat_spot_and_explains_open_markers():
    fig, _ = build_slope_figure(_comparison(), "Au", "Q1")
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels == ["SPOT A", "open: no SE"]


def test_hangul_labels_draw_with_an_installed_fallback_font():
    import sers_core.comparison_plotting as plotting

    if not plotting._installed_fallback_fonts():
        pytest.skip("No CJK fallback font installed here.")
    comparison = _comparison()
    projection = comparison.cohorts["cohort-Au"]
    korean = replace(projection, molecule="벤조니트릴 EG")
    entries = tuple(replace(e, molecule="벤조니트릴 EG") if e.cohort_id == "cohort-Au" else e
                    for e in comparison.request.cohorts)
    comparison = replace(comparison, request=replace(comparison.request, cohorts=entries),
                         cohorts={**comparison.cohorts, "cohort-Au": korean})
    fig, _ = build_slope_figure(comparison, "Au", "Q1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(io.BytesIO(), format="png")
    assert not [w for w in caught if "missing from font" in str(w.message)]
