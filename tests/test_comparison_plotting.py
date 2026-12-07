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
    build_dataset_comparison_figure,
    build_dataset_comparison_panel,
    build_relative_a_figure,
    build_shape_figure,
    build_side_by_side_figure,
    build_slope_figure,
    comparison_peak_options,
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


def _overview_fixture(count=3):
    """Synthetic stored fits/projections only; no runner or optimizer."""
    from test_multicohort_summary import comparison_fixture

    entries, projections, results = [], {}, {}
    for index in range(count):
        cohort_id = f"dataset-{index}"
        result, entry = comparison_fixture(cohort_id, metal=("Ag", "Au", None)[index % 3])
        base = _projection()
        region = replace(base.regions[0], region_id="region")
        projections[cohort_id] = replace(
            base, cohort_id=cohort_id, metal_folder_label=entry.metal_folder_label,
            regions=(region,), source_record_ids=entry.member_paths,
            source_raw_sha256=("a" * 64,) * len(entry.member_paths),
        )
        entries.append(entry)
        results[cohort_id] = result
    comparison = StoredComparison(
        ComparisonRequest("overview", "profile", tuple(entries)),
        tuple(ItemStatus(e.cohort_id, "cohort", "resolved") for e in entries),
        projections, {}, folder_results=results,
    )
    return comparison, results


def _overview_snapshot(value):
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass

    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if is_dataclass(value):
        return tuple((field.name, _overview_snapshot(getattr(value, field.name))) for field in fields(value))
    if isinstance(value, Mapping):
        return tuple((key, _overview_snapshot(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_overview_snapshot(item) for item in value)
    return value


def _selected_overview(comparison, results):
    options = comparison_peak_options(comparison, results)
    selected = {cohort: choices[0][0] for cohort, choices in options.items() if choices}
    au = next((e.cohort_id for e in comparison.request.cohorts if e.metal_group == "Au"), None)
    return dict(selected_peaks=selected, baseline_cohort_id=au, baseline_peak=selected.get(au))


def _panel(comparison, results, panel="shift", **kwargs):
    return build_dataset_comparison_panel(comparison, results, panel,
                                          width_in=7, height_in=4, caption="brief", **kwargs)


def _facets(fig, panel):
    return [ax for ax in fig.axes if ax.get_label() == panel]


def _two_component_overview(count=3):
    comparison, results = _overview_fixture(count)
    region = results["dataset-1"].region_results[0]
    region.fits = tuple(replace(fit, components=(fit.components[0], replace(
        fit.components[0], candidate_id="other", component_id="component-0-other",
        center_cm1=fit.components[0].center_cm1 + 10,
    ))) for fit in region.fits)
    return comparison, results


def _line_identities(axes):
    return {(str(line.get_color()), line.get_marker(), str(line.get_linestyle()),
             str(line.get_markerfacecolor()), None if line.get_label().startswith("_") else line.get_label())
            for ax in axes for line in ax.lines}


def _assert_texts_inside_and_apart(fig):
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


def test_overview_n_mixed_metals_stored_records_no_computation_or_mutation(monkeypatch):
    from sers_core import plotting

    comparison, results = _overview_fixture()
    before = _overview_snapshot(results)
    projections = {key: value.canonical_json() for key, value in comparison.cohorts.items()}

    def forbidden(*args, **kwargs):
        pytest.fail("Overview must not reload, fit, start a worker, or infer slopes")

    for name in ("peak_vs_potential_summary", "spot_mean_refit_centres", "_slope_fit"):
        if hasattr(plotting, name):
            monkeypatch.setattr(plotting, name, forbidden)
    for name in ("sers_core.io.load_spectral_record", "sers_core.io.load_spectral_data",
                 "sers_core.pipeline.run_analysis", "sers_core.pipeline.run_analysis_on_records",
                 "sers_core.fitters.least_squares", "sers_core.fitters.curve_fit",
                 "sers_core.session_workflow.SessionWorkflow.start"):
        monkeypatch.setattr(name, forbidden)
    fig, rows = build_dataset_comparison_figure(comparison, results, **_selected_overview(comparison, results))
    FigureCanvasAgg(fig).draw()
    assert [ax.get_label() for ax in fig.axes] == ["position", "shift", "spectrum", "spectrum", "spectrum", "voltage_colorbar"]
    assert {r["panel"] for r in rows} == {"position", "shift", "spectrum"}
    assert {r["metal"] for r in rows} == {"Ag", "Au", "no metal folder"}
    position = [r for r in rows if r["panel"] == "position" and r["cohort"] == "dataset-0"]
    assert len(position) == 4
    assert [r["x"] for r in position].count([0.0]) == 2
    assert [r["record"] for r in position] == [f"dataset-0/{i}.asc" for i in range(4)]
    assert [r["y"][0] for r in position] == [2240, 2240, 2241, 2242]
    assert _overview_snapshot(results) == before
    assert {key: value.canonical_json() for key, value in comparison.cohorts.items()} == projections


def test_overview_stable_request_styles_and_order_after_visibility_filtering():
    from sers_core.plotting import voltage_colour

    comparison, results = _overview_fixture(8)
    kwargs = _selected_overview(comparison, results)
    _, full = build_dataset_comparison_figure(comparison, results, **kwargs)
    fig, filtered = build_dataset_comparison_figure(
        comparison, results, visible_cohort_ids=("dataset-7", "dataset-0"), **kwargs,
    )
    assert list(dict.fromkeys(r["cohort"] for r in filtered)) == ["dataset-0", "dataset-7"]
    for row in filtered:
        assert row in full
        if row["panel"] == "position":
            np.testing.assert_array_equal(row["color"], voltage_colour(row["x"][0]))
    assert _facets(fig, "spectrum")[0].get_gid() == "dataset-0"
    records = [r for r in filtered if r["panel"] == "position"]
    assert records[0]["marker"] != records[4]["marker"]
    np.testing.assert_array_equal(records[0]["color"], records[4]["color"])


def test_overview_dataset_shapes_and_dataset_local_component_fills():
    """Unequal component counts require full local selections; no automatic pairing."""
    comparison, results = _two_component_overview(2)
    _, unpaired = _panel(comparison, results)
    assert all(r["kind"] == "unavailable" and "unpaired" in r["reason"] for r in unpaired)
    kwargs = _selected_overview(comparison, results)
    kwargs["selected_peaks"] = {"dataset-0": kwargs["selected_peaks"]["dataset-0"]}
    _, rows = _panel(comparison, results, **kwargs)
    assert any(r["kind"] == "mean" and r["cohort"] == "dataset-0" for r in rows)
    assert all("unpaired" in r["reason"] for r in rows if r["cohort"] == "dataset-1")


def test_overview_summary_first_hides_only_spot_layers():
    comparison, results = _overview_fixture()
    kwargs = _selected_overview(comparison, results)
    full, full_rows = _panel(comparison, results, **kwargs)
    hidden, hidden_rows = _panel(comparison, results, show_spots=False, **kwargs)
    assert full_rows == hidden_rows
    for a, b in zip(_facets(full, "shift"), _facets(hidden, "shift")):
        assert len(a.lines) > len(b.lines)
        assert a.get_xlim() == b.get_xlim()
        assert a.get_ylim() == b.get_ylim()


@pytest.mark.parametrize("show_spots", [True, False])
def test_overview_notes_and_captions_stay_outside_the_data_rectangle(show_spots):
    comparison, results = _overview_fixture(3)
    fig, _ = build_dataset_comparison_figure(comparison, results, show_spots=show_spots,
                                              **_selected_overview(comparison, results))
    _assert_texts_inside_and_apart(fig)
    for ax in _facets(fig, "position") + _facets(fig, "shift"):
        data = ax.get_window_extent()
        assert all(not text.get_window_extent().overlaps(data) for text in ax.texts)


def test_overview_full_local_keys_same_names_and_peak_only_filtering():
    comparison, results = _overview_fixture(2)
    source = results["dataset-0"].region_results[0]
    second = replace(source, region=replace(source.region, region_id="second"),
                     recommendation=replace(source.recommendation, region_id="second"),
                     final_decision=replace(source.final_decision, region_id="second"),
                     fits=tuple(replace(f, region_id="second", x_roi=f.x_roi + 0.25) for f in source.fits))
    results["dataset-0"].region_results = (source, second)
    before = _overview_snapshot(source)
    options = comparison_peak_options(comparison, results)["dataset-0"]
    assert len(options) == 2 and options[0][0][1:] == options[1][0][1:]
    component = source.fits[0].components[0]
    assert [key for key, _label in options] == [
        (region_id, component.candidate_id, component.component_id) for region_id in ("region", "second")]
    assert [label for _key, label in options] == ["Region 1 · Peak 1", "Region 2 · Peak 1"]
    assert len({label for _key, label in options}) == len(options)
    kwargs = _selected_overview(comparison, results)
    kwargs["selected_peaks"]["dataset-0"] = options[1][0]
    fig, rows = _panel(comparison, results, "spectrum", **kwargs)
    assert {r["region"] for r in rows if r["cohort"] == "dataset-0"} == {"second"}
    native = next(r["x"] for r in rows if r["cohort"] == "dataset-0" and r["kind"] == "observed")
    np.testing.assert_array_equal(native, second.fits[0].x_roi)
    assert all(ax.get_ylim() == (0, 1) for ax in _facets(fig, "spectrum"))
    assert _overview_snapshot(source) == before


def test_overview_missing_gallery_withholds_native_evidence_and_preserves_projections():
    """Native per-potential Shape needs gallery evidence; projections remain untouched."""
    comparison, results = _overview_fixture(2)
    before = {k: v.canonical_json() for k, v in comparison.cohorts.items()}
    kwargs = _selected_overview(comparison, results)
    _, rows = build_dataset_comparison_figure(comparison, {}, **kwargs)
    assert all(r["kind"] == "unavailable" for r in rows)
    assert "missing_gallery_evidence" in {r["reason"] for r in rows}
    assert {k: v.canonical_json() for k, v in comparison.cohorts.items()} == before


@pytest.mark.parametrize("defect,reason", [
    ("ocv", "baseline_missing_measured_exact_zero"),
    ("near_zero", "baseline_missing_measured_exact_zero"),
    ("withheld", "centres_withheld"),
    ("unfit", "baseline_missing_measured_exact_zero"),
    ("duplicate", "baseline_ambiguous_or_nonfinite_component"),
])
def test_overview_missing_applied_zero_and_withheld_centres_are_distinct(defect, reason):
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    region = results["dataset-1"].region_results[0]
    changed = []
    for fit in region.fits:
        if defect == "withheld":
            fit = replace(fit, warnings=("input_integrity_mismatch",))
        elif fit.voltage == 0.0:
            fit = (replace(fit, is_voltage_applied=False) if defect == "ocv" else
                   replace(fit, voltage=1e-12) if defect == "near_zero" else
                   replace(fit, success=False) if defect == "unfit" else
                   replace(fit, components=(fit.components[0], fit.components[0])))
        changed.append(fit)
    region.fits = tuple(changed)
    _, rows = _panel(comparison, results, **kwargs)
    au = [r for r in rows if r["cohort"] == "dataset-1"]
    assert au and all(r["kind"] == "unavailable" for r in au)
    assert any(r["reason"].startswith(reason) for r in au)
    assert any(r["kind"] == "mean" and r["cohort"] == "dataset-0" for r in rows)


@pytest.mark.parametrize("panel", ["position", "shift"])
@pytest.mark.parametrize("warning_source", ["fit", "assessment"])
def test_comparison_displays_identity_warn_values_without_changing_status(panel, warning_source):
    from sers_core.fit_status import descriptive_final_fit_status, final_fit_status

    comparison, results = _overview_fixture(2)
    choices = _selected_overview(comparison, results)
    _, expected = _panel(comparison, results, panel, **choices)
    region = results["dataset-0"].region_results[0]
    if warning_source == "fit":
        region.fits = tuple(replace(fit, warnings=("component_identity_ambiguous",)) for fit in region.fits)
    else:
        region.recommendation = replace(region.recommendation, assessments=tuple(
            replace(a, warning_codes=("component_identity_ambiguous",))
            if a.choice == region.final_decision.choice else a for a in region.recommendation.assessments))
    assessment = next(a for a in region.recommendation.assessments if a.choice == region.final_decision.choice)
    before = _overview_snapshot(results)
    fig, rows = _panel(comparison, results, panel, **choices)
    assert [row for row in rows if row["kind"] != "warning"] == expected
    warning, = [row for row in rows if row["kind"] == "warning"]
    assert warning["cohort"] == "dataset-0"
    assert warning["warning_codes"] == ("component_identity_ambiguous",)
    assert any("WARN" in text.get_text() for ax in fig.axes for text in ax.texts)
    for classify in (descriptive_final_fit_status, final_fit_status):
        assert classify(region.fits, assessment).center_quantification == "withheld"
    assert _overview_snapshot(results) == before


def test_comparison_excludes_failed_fit_while_showing_warn_fits():
    comparison, results = _overview_fixture(2)
    choices = _selected_overview(comparison, results)
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(fit, success=index != 0, warnings=("component_identity_ambiguous",))
                        for index, fit in enumerate(region.fits))
    _, rows = _panel(comparison, results, "position", **choices)
    records = [row["record"] for row in rows if row["kind"] == "record" and row["cohort"] == "dataset-0"]
    assert records == [fit.filepath for fit in region.fits[1:] if fit.is_voltage_applied]


def test_overview_reports_ambiguous_spot_excluded_by_shift_summary():
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    region = results["dataset-0"].region_results[0]
    # Duplicate matches are ambiguous; a sole component with a different candidate
    # label is covered separately by the one-component display regression.
    region.fits = (replace(region.fits[0], components=(
        region.fits[0].components[0], region.fits[0].components[0],
    )),) + region.fits[1:]
    _, rows = _panel(comparison, results, **kwargs)
    assert any(r.get("reason") == "ambiguous_or_missing_component_in_record" for r in rows)
    assert all(r.get("record") != region.fits[0].filepath for r in rows if r["kind"] == "record")


def test_overview_shift_reuses_equal_spot_pairing_common_potentials_and_sample_sd():
    """Each dataset uses equal-SPOT own-zero means, even with unequal repeats."""
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    au = results["dataset-1"].region_results[0]
    template = au.fits[0]
    au.fits = tuple(replace(template, filepath=f"au/{i}", spot_letter=spot,
                           components=(replace(template.components[0], center_cm1=center),))
                    for i, (spot, center) in enumerate((("A", 2200), ("A", 2204), ("B", 2210), ("C", 2220))))
    ag = results["dataset-0"].region_results[0]
    ag.fits = tuple(replace(template, filepath=f"ag/{i}", spot_letter=spot, voltage=voltage,
                           components=(replace(ag.fits[0].components[0], center_cm1=center),))
                    for i, (spot, voltage, center) in enumerate((
                        ("X", 0, 2220), ("X", 0, 2224), ("Y", 0, 2230),
                        ("X", 0.1, 2230), ("X", 0.1, 2234), ("Y", 0.1, 2240))))
    _, rows = _panel(comparison, results, **kwargs)
    mean = next(r for r in rows if r["cohort"] == "dataset-0" and r["kind"] == "mean" and r["x"] == [0.1])
    expected = (2222 + 2230) / 2
    assert mean["baseline"]["value_cm1"] == expected
    assert mean["baseline"]["repeat_counts"] == {"X": 2, "Y": 1}
    assert mean["baseline"]["cohort_id"] == "dataset-0"
    assert mean["baseline"]["reference_kind"] == "spectral"
    assert mean["baseline"]["electrode_reference"] == "not_recorded"
    assert mean["x"] == [0.1]
    assert mean["y"] == pytest.approx([2236 - expected])
    assert mean["sd"] == pytest.approx([np.std([2232, 2240], ddof=1)])
    _, hidden = _panel(comparison, results, visible_cohort_ids=("dataset-0",), **kwargs)
    assert hidden == [r for r in rows if r["cohort"] == "dataset-0"]


@pytest.mark.parametrize("defect", ["duplicate", "nonfinite", "empty_identity"])
def test_overview_peak_options_reject_invalid_component_evidence(defect):
    comparison, results = _overview_fixture(1)
    region = results["dataset-0"].region_results[0]
    component = region.fits[0].components[0]
    components = ((component, component) if defect == "duplicate" else
                  (replace(component, center_cm1=float("nan")),) if defect == "nonfinite" else
                  (replace(component, candidate_id=None),))
    region.fits = tuple(replace(fit, components=components) for fit in region.fits)
    assert comparison_peak_options(comparison, results)["dataset-0"] == ()
    _, rows = _panel(comparison, results)
    assert all(r["kind"] == "unavailable" for r in rows)


def test_overview_area_shape_preserve_thresholds_windows_and_missing_uncertainty():
    """Area leaves the overview only; native curves share full-range affine evidence."""
    from sers_core.comparison_plotting import OVERVIEW_PANELS
    from sers_core.plotting import spot_mean_voltage_view

    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    assert OVERVIEW_PANELS == ("position", "shift", "spectrum")
    with pytest.raises(ValueError, match="Unknown overview panel"):
        _panel(comparison, results, "area")
    fig, rows = _panel(comparison, results, "spectrum", **kwargs)
    assert all(ax.get_ylim() == (0, 1) for ax in _facets(fig, "spectrum"))
    for cohort_id, result in results.items():
        source_rows = spot_mean_voltage_view(result, "region")["rows"]
        curves = [r for r in rows if r["cohort"] == cohort_id and r["kind"] in ("observed", "fitted")]
        assert len(curves) == 2 * len(source_rows)
        values = [source[key] for source in source_rows for key in ("mean_observed", "mean_fitted")]
        low, high = min(y.min() for y in values), max(y.max() for y in values)
        for curve in curves:
            source = next(r for r in source_rows if r["voltage"] == curve["potential_v"])
            y = source["mean_" + curve["kind"]]
            np.testing.assert_array_equal(curve["x"], source["x"])
            np.testing.assert_allclose(curve["y"], (y - low) / (high - low), atol=1e-12)
            assert curve["minimum"] == low and curve["maximum"] == high
            assert curve["scale"] == 1 / (high - low)
            assert curve["linestyle"] == ("-" if curve["kind"] == "observed" else "--")
    assert not any(r["kind"] == "spread_not_se" for r in rows)  # one SPOT: missing SD stays unavailable
    assert build_relative_a_figure(_comparison(), "Au")[1]  # legacy API still exists


def test_overview_references_across_metals_owner_kinds_and_independent_visibility():
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    record_id = comparison.request.cohorts[0].member_paths[0]
    ref = replace(_request_fixture().references[0], in_cohort_id="dataset-0",
                  molecule=comparison.request.cohorts[0].molecule, member_paths=(record_id,),
                  metal_folder_label=comparison.request.cohorts[0].metal_folder_label,
                  date=comparison.request.cohorts[0].date)
    row = _reference_row(owner_id="dataset-0", record_id=record_id, region_id="region")
    comparison = replace(comparison, request=replace(comparison.request, references=(ref,)),
                         references={ref.reference_id: (row,)})
    _, rows = _panel(comparison, results, "spectrum", **kwargs)
    refs = [r for r in rows if r["kind"] == "reference"]
    assert len(refs) == 1 and refs[0]["potential_v"] is None
    assert min(refs[0]["y"]) == 0 and max(refs[0]["y"]) == 1
    _, hidden = _panel(comparison, results, "spectrum", visible_reference_ids=(), **kwargs)
    assert hidden == [r for r in rows if r["kind"] != "reference"]
    _, shifts = _panel(comparison, results, visible_reference_ids=(), **kwargs)
    assert any(r["kind"] == "mean" for r in shifts)
    # A visible reference remains available when its owner dataset is hidden.
    only_refs, ref_rows = _panel(comparison, results, "spectrum", visible_cohort_ids=(), **kwargs)
    assert len(_facets(only_refs, "spectrum")) == 1
    assert any(r["kind"] == "reference" and r["reference_id"] == ref.reference_id for r in ref_rows)
    assert all(r["potential_v"] is None for r in ref_rows)
    standalone = replace(_request_fixture().references[1], in_cohort_id=None,
                         member_paths=("standalone-reference",), metal_folder_label="Au")
    missing = replace(standalone, reference_id="missing-reference", member_paths=("missing-reference",))
    standalone_row = _reference_row(
        owner_id=standalone.reference_id, record_id="standalone-reference", region_id="region",
        kind="none", label="no potential recorded",
    )
    comparison = replace(
        comparison, request=replace(comparison.request, references=(ref, standalone, missing)),
        references={ref.reference_id: (row,), standalone.reference_id: (standalone_row,)},
    )
    _, independent = _panel(comparison, results, "spectrum", visible_cohort_ids=(), **kwargs)
    reference_rows = [item for item in independent if item["kind"] == "reference"]
    assert {item["reference_id"]: (item["owner"], item["reference_kind"]) for item in reference_rows} == {
        ref.reference_id: ("dataset-0", "ocv"),
        standalone.reference_id: (standalone.reference_id, "none"),
    }
    assert all(item["potential_v"] is None and item["panel"] == "spectrum" for item in reference_rows)
    assert any(item["kind"] == "unavailable" and item["reference_id"] == missing.reference_id
               for item in independent)
    _, selected = _panel(comparison, results, "spectrum", visible_cohort_ids=(),
                         visible_reference_ids=(standalone.reference_id,), **kwargs)
    assert selected == [item for item in independent if item.get("reference_id") == standalone.reference_id]


@pytest.mark.parametrize("state", ["failed", "pending", "cancelled"])
def test_overview_unresolved_cohorts_never_become_successful_zero_points(state):
    comparison, results = _overview_fixture(1)
    comparison = replace(comparison, statuses=(
        ItemStatus("dataset-0", "cohort", state, () if state == "pending" else (state,)),
    ))
    _, rows = build_dataset_comparison_figure(comparison, results)
    assert len(rows) == 3
    assert all(r["kind"] == "unavailable" and r["x"] == r["y"] == [] and r["reason"] == state for r in rows)


@pytest.mark.parametrize("show_spots", [True, False])
def test_overview_panel_shares_artists_and_rows_with_the_composed_figure(show_spots):
    comparison, results = _two_component_overview()
    kwargs = _selected_overview(comparison, results)
    fig, rows = build_dataset_comparison_figure(comparison, results, show_spots=show_spots, **kwargs)
    for panel in ("position", "shift", "spectrum"):
        panel_fig, panel_rows = _panel(comparison, results, panel, show_spots=show_spots, **kwargs)
        assert panel_rows == [r for r in rows if r["panel"] == panel]
        assert _line_identities(_facets(panel_fig, panel)) == _line_identities(_facets(fig, panel))


def test_overview_shift_panel_one_facet_per_dataset_on_shared_limits():
    comparison, results = _two_component_overview()
    region = results["dataset-0"].region_results[0]
    region.fits += tuple(replace(
        fit, filepath=fit.filepath + "-b", spot_letter="B",
        components=tuple(replace(component, center_cm1=component.center_cm1 + 5)
                         for component in fit.components),
    ) for fit in region.fits)
    kwargs = _selected_overview(comparison, results)
    partial = {k: v for k, v in results.items() if k != "dataset-2"}
    detail, detail_rows = _panel(comparison, partial, **kwargs)
    fig, rows = _panel(comparison, partial, show_spots=False, **kwargs)
    assert rows == detail_rows
    facets = _facets(fig, "shift")
    assert [ax.get_gid() for ax in facets] == ["dataset-0", "dataset-1", "dataset-2"]
    assert len({ax.get_ylim() for ax in facets}) == len({ax.get_xlim() for ax in facets}) == 1
    assert len({tuple(ax.get_yticks()) for ax in facets}) == 1
    for hidden, shown in zip(facets, _facets(detail, "shift"), strict=True):
        assert hidden.get_xlim() == pytest.approx(shown.get_xlim())
        assert hidden.get_ylim() == pytest.approx(shown.get_ylim())
    low, high = facets[0].get_ylim()
    assert low <= 0 <= high
    means = [row for row in rows if row["kind"] == "mean"]
    assert any(sd is not None and sd > 0 for row in means for sd in row["sd"])
    assert any(sd is None for row in means for sd in row["sd"])
    for row in means:
        for y, sd in zip(row["y"], row["sd"], strict=True):
            if sd is None:
                assert low <= y <= high
            else:
                assert low <= y - sd <= y + sd <= high
    assert {r["reason"] for r in rows if r["cohort"] == "dataset-2"} == {"missing_gallery_evidence"}
    assert all(c.lines[0].get_linestyle() == "None" for ax in facets for c in ax.containers)


@pytest.mark.parametrize("panel", ["position", "spectrum"])
def test_overview_panel_has_the_requested_size_and_a_compact_key(panel):
    comparison, results = _overview_fixture(3)
    fig, rows = build_dataset_comparison_panel(
        comparison, results, panel, width_in=6.5, height_in=4.8, caption="brief",
        visible_cohort_ids=("dataset-0",), **_selected_overview(comparison, results),
    )
    _assert_texts_inside_and_apart(fig)
    assert fig.get_figwidth() == 6.5
    assert fig.get_figheight() >= 4.8
    assert {r["cohort"] for r in rows} == {"dataset-0"}
    assert _facets(fig, panel)[0].get_legend() is not None


@pytest.mark.parametrize("confirmed", [False, True])
def test_unconfirmed_metal_disclosure_follows_metadata_in_keys_headings_and_footer(confirmed):
    from sers_core.comparison_plotting import UNCONFIRMED_METAL_FOOTNOTE

    comparison, results = _overview_fixture(2)
    comparison = replace(comparison, request=replace(
        comparison.request, cohorts=tuple(replace(entry, metal_confirmed=confirmed)
                                          for entry in comparison.request.cohorts),
    ))
    kwargs = _selected_overview(comparison, results)
    position, _ = _panel(comparison, results, "position", **kwargs)
    axis = _facets(position, "position")[0]
    labels = [text.get_text() for text in axis.get_legend().get_texts()]
    assert labels and all(("\u2020" in label) == (not confirmed) for label in labels)
    notes = [text for text in axis.texts if UNCONFIRMED_METAL_FOOTNOTE in text.get_text()]
    assert len(notes) == (0 if confirmed else 1)
    if notes:
        FigureCanvasAgg(position).draw()
        assert notes[0].get_window_extent().y1 <= axis.get_window_extent().y0
    shift, _ = _panel(comparison, results, **kwargs)
    composed, _ = build_dataset_comparison_figure(comparison, results, **kwargs)
    assert all(("\u2020" in ax.get_title(loc="left")) == (not confirmed)
               for ax in _facets(shift, "shift"))
    for figure in (shift, composed):
        assert any(UNCONFIRMED_METAL_FOOTNOTE in text.get_text()
                   for text in figure.texts) == (not confirmed)


def test_overview_panel_defaults_keep_the_original_layout_path(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Default position cards must retain the original text-fitting path")
    monkeypatch.setattr("sers_core.comparison_plotting._fit_card_text", forbidden)
    comparison, results = _overview_fixture(1)
    for kwargs in ({}, {"caption": "full", "tick_pt": 10}):
        build_dataset_comparison_panel(comparison, results, "position", width_in=7, height_in=5, **kwargs)


@pytest.mark.parametrize("panel", ["position", "shift", "spectrum"])
def test_overview_caption_mode_changes_method_text_without_changing_evidence(panel):
    from sers_core.comparison_plotting import UNCONFIRMED_METAL_FOOTNOTE

    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    full, full_rows = build_dataset_comparison_panel(comparison, results, panel, width_in=7, height_in=5, **kwargs)
    brief, brief_rows = build_dataset_comparison_panel(
        comparison, results, panel, width_in=7, height_in=5, caption="brief", **kwargs,
    )
    assert full_rows == brief_rows
    assert _line_identities(_facets(full, panel)) == _line_identities(_facets(brief, panel))
    assert [ax.get_gid() for ax in _facets(full, panel)] == [ax.get_gid() for ax in _facets(brief, panel)]
    for full_ax, brief_ax in zip(_facets(full, panel), _facets(brief, panel), strict=True):
        assert full_ax.get_xlabel() == brief_ax.get_xlabel()
        assert full_ax.get_ylabel() == brief_ax.get_ylabel()
        full_key, brief_key = full_ax.get_legend(), brief_ax.get_legend()
        assert (full_key is None) == (brief_key is None)
        if full_key is not None:
            assert [t.get_text() for t in full_key.get_texts()] == [
                t.get_text() for t in brief_key.get_texts()]
        if panel == "position":
            captions = [t for t in full_ax.texts if getattr(t, "xy", None) == (0, 1)]
            assert len(captions) == 1 and captions[0].get_text()
            assert not any(getattr(t, "xy", None) == (0, 1) for t in brief_ax.texts)
            assert full_ax.get_title(loc="left") == brief_ax.get_title(loc="left")
            assert [t.get_text() for t in brief_ax.texts] == [
                t.get_text() for t in full_ax.texts if t is not captions[0]]
        else:
            assert [t.get_text() for t in full_ax.texts] == [t.get_text() for t in brief_ax.texts]
            if panel == "spectrum":
                full_title, brief_title = full_ax.get_title(loc="left"), brief_ax.get_title(loc="left")
                assert full_title.startswith(brief_title + "\n") and full_title != brief_title
            else:
                assert full_ax.get_title(loc="left") == brief_ax.get_title(loc="left")
    if panel == "shift":
        assert full.texts[0].get_text() == brief.texts[0].get_text()
        full_header = [t.get_text() for t in full.texts if UNCONFIRMED_METAL_FOOTNOTE in t.get_text()]
        brief_header = [t.get_text() for t in brief.texts if UNCONFIRMED_METAL_FOOTNOTE in t.get_text()]
        assert brief_header == [UNCONFIRMED_METAL_FOOTNOTE]
        assert len(full_header) == 1 and full_header[0].endswith(brief_header[0])
        assert len(full_header[0]) > len(brief_header[0])


def test_overview_panel_tick_size_scales_the_text_hierarchy_and_defaults_are_the_constants():
    from sers_core.comparison_plotting import (
        PANEL_CAPTION_PT, PANEL_LABEL_PT, PANEL_TICK_PT, PANEL_TITLE_PT, PanelTypography,
    )

    comparison, results = _overview_fixture(1)
    kwargs = _selected_overview(comparison, results)
    default, default_rows = build_dataset_comparison_panel(
        comparison, results, "position", width_in=7, height_in=5, **kwargs,
    )
    explicit, explicit_rows = build_dataset_comparison_panel(
        comparison, results, "position", width_in=7, height_in=5,
        caption="full", tick_pt=PANEL_TICK_PT, **kwargs,
    )
    def text_sizes(figure):
        return [(text.get_text(), text.get_fontsize()) for item in _drawn_texts(figure)
                for text in ([item] if hasattr(item, "get_fontsize") else item.get_texts())]
    assert explicit_rows == default_rows
    assert text_sizes(explicit) == text_sizes(default)
    fig, rows = build_dataset_comparison_panel(
        comparison, results, "position", width_in=7, height_in=5, tick_pt=10.8, **kwargs,
    )
    ax = _facets(fig, "position")[0]
    base = _facets(default, "position")[0]
    assert rows == default_rows
    ticks = ax.get_xticklabels() + ax.get_yticklabels()
    assert ticks and all(t.get_fontsize() == pytest.approx(10.8) for t in ticks)
    scale = 10.8 / PANEL_TICK_PT
    assert ax.xaxis.label.get_fontsize() == pytest.approx(PANEL_LABEL_PT * scale)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(PANEL_LABEL_PT * scale)
    assert ax._left_title.get_fontsize() == pytest.approx(PANEL_TITLE_PT * scale)
    assert ax.get_legend().get_texts()
    assert all(t.get_fontsize() == pytest.approx(10.8) for t in ax.get_legend().get_texts())
    assert ax.texts and all(t.get_fontsize() == pytest.approx(PANEL_CAPTION_PT * scale) for t in ax.texts)
    assert [" ".join(t.get_text().split()) for t in ax.texts] == [
        " ".join(t.get_text().split()) for t in base.texts]
    assert ax.get_title(loc="left") == base.get_title(loc="left")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        t.get_text() for t in base.get_legend().get_texts()]
    assert PANEL_CAPTION_PT * scale < 10.8 < PANEL_LABEL_PT * scale < PANEL_TITLE_PT * scale
    assert PanelTypography.for_ticks(PANEL_TICK_PT) == PanelTypography()


@pytest.mark.parametrize("width_in", [3.75, 12.025])
@pytest.mark.parametrize("visible", [None, ("dataset-0",)])
def test_overview_shift_brief_card_text_fits_at_the_ladder_extremes(width_in, visible):
    comparison, results = _two_component_overview(3)
    fig, rows = build_dataset_comparison_panel(comparison, results, "shift", width_in=width_in,
                                             height_in=4.5, caption="brief", tick_pt=10.8,
                                             visible_cohort_ids=visible, **_selected_overview(comparison, results))
    _assert_texts_inside_and_apart(fig)
    assert fig.get_figwidth() == width_in
    assert [ax.get_gid() for ax in _facets(fig, "shift")] == list(visible or results)
    assert {r["cohort"] for r in rows} == set(visible or results)


@pytest.mark.parametrize("panel", ["position", "spectrum"])
def test_overview_panel_brief_card_text_fits_at_the_narrow_ladder_extreme(panel):
    comparison, results = _overview_fixture(3)
    fig, rows = build_dataset_comparison_panel(comparison, results, panel, width_in=3.75,
                                             height_in=4.5, caption="brief", tick_pt=10.8,
                                             **_selected_overview(comparison, results))
    _assert_texts_inside_and_apart(fig)
    assert {r["cohort"] for r in rows if r["kind"] != "unavailable"} == set(results)


@pytest.mark.parametrize("kwargs", [{"caption": "short"}, {"tick_pt": 0}, {"tick_pt": float("nan")}])
def test_overview_panel_rejects_unknown_caption_modes_and_non_positive_tick_sizes(kwargs):
    comparison, results = _overview_fixture(1)
    with pytest.raises(ValueError):
        build_dataset_comparison_panel(comparison, results, "position", width_in=6.5, height_in=4.8, **kwargs)


@pytest.mark.parametrize("choice", [None, "dataset-0", "missing"])
def test_own_baselines_ignore_legacy_shared_Au_choice(choice):
    comparison, results = _overview_fixture(5)
    kwargs = _selected_overview(comparison, results)
    kwargs["baseline_cohort_id"] = choice
    _, rows = _panel(comparison, results, **kwargs)
    means = [r for r in rows if r["kind"] == "mean"]
    assert {r["cohort"] for r in means} == set(results)
    assert all(r["baseline"]["cohort_id"] == r["cohort"] for r in means)
    assert all(r["y"] == [0.0] for r in means if r["x"] == [0.0])


def test_own_baseline_does_not_require_legacy_shared_peak_choice():
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    kwargs["baseline_peak"] = None
    _, rows = _panel(comparison, results, **kwargs)
    assert any(r["kind"] == "mean" for r in rows)
    assert all(r["y"] == [0.0] for r in rows if r["kind"] == "mean" and r["x"] == [0.0])


def test_baseline_uses_displayed_peak_instead_of_legacy_shared_peak():
    comparison, results = _two_component_overview(2)
    kwargs = _selected_overview(comparison, results)
    options = comparison_peak_options(comparison, results)["dataset-1"]
    kwargs["baseline_peak"] = next(key for key, _ in options if key[1] == "z")
    kwargs["selected_peaks"]["dataset-1"] = next(key for key, _ in options if key[1] == "other")
    _, rows = _panel(comparison, results, **kwargs)
    zero = next(r for r in rows if r["cohort"] == "dataset-1" and r["kind"] == "mean" and r["x"] == [0])
    assert zero["baseline"]["value_cm1"] == 2250
    assert zero["baseline"]["peak"] == kwargs["selected_peaks"]["dataset-1"]
    assert zero["y"] == [0]


def test_shape_sd_uses_observed_affine_and_preserves_unclipped_bounds():
    from sers_core.plotting import spot_mean_voltage_view

    comparison, results = _overview_fixture(2)
    region = results["dataset-0"].region_results[0]
    other = tuple(replace(fit, filepath=fit.filepath + "-b", spot_letter="B",
                          y_roi=fit.y_roi + np.linspace(0, 1, fit.y_roi.size))
                  for fit in region.fits)
    region.fits += other
    kwargs = _selected_overview(comparison, results)
    fig, rows = _panel(comparison, results, "spectrum", **kwargs)
    source = spot_mean_voltage_view(results["dataset-0"], "region")["rows"]
    bands = [r for r in rows if r["cohort"] == "dataset-0" and r["kind"] == "spread_not_se"]
    assert bands and any(r["clipped"] for r in bands)
    for band in bands:
        assert band["displayed"] is False
        raw = next(r for r in source if r["voltage"] == band["potential_v"])
        np.testing.assert_allclose(band["sd"], raw["spot_sd"] * band["scale"])
        np.testing.assert_allclose(band["lower"], np.asarray(band["y"]) - band["sd"])
        np.testing.assert_allclose(band["upper"], np.asarray(band["y"]) + band["sd"])
    ax = _facets(fig, "spectrum")[0]
    assert not ax.collections
    assert not any("clipped" in t.get_text() for t in ax.texts)


@pytest.mark.parametrize("defect", ["constant", "nonfinite", "native_grid_mismatch"])
def test_shape_unavailable_curves_are_explicit_and_never_flat_zero(defect):
    comparison, results = _overview_fixture(2)
    region = results["dataset-0"].region_results[0]
    changed = []
    for fit in region.fits:
        if defect == "constant":
            fit = replace(fit, y_roi=np.ones_like(fit.y_roi), fitted_y=np.ones_like(fit.fitted_y))
        elif defect == "nonfinite":
            fit = replace(fit, y_roi=np.full_like(fit.y_roi, np.nan))
        elif fit.filepath.endswith("1.asc"):
            fit = replace(fit, x_roi=fit.x_roi + 0.01)
        changed.append(fit)
    region.fits = tuple(changed)
    fig, rows = _panel(comparison, results, "spectrum", **_selected_overview(comparison, results))
    own = [r for r in rows if r["cohort"] == "dataset-0"]
    assert any(r["kind"] == "unavailable" for r in own)
    if defect == "constant":
        assert {r["reason"] for r in own} == {"constant_shape"}
        assert not _facets(fig, "spectrum")[0].lines


def test_full_voltage_domain_before_visibility_and_explicit_override():
    from sers_core.plotting import voltage_colour

    comparison, results = _overview_fixture(2)
    region = results["dataset-1"].region_results[0]
    region.fits = tuple(replace(f, voltage=-0.6 if f.voltage == 2 else f.voltage) for f in region.fits)
    kwargs = _selected_overview(comparison, results)
    _, full = _panel(comparison, results, "spectrum", **kwargs)
    _, hidden = _panel(comparison, results, "spectrum", visible_cohort_ids=("dataset-0",), **kwargs)
    assert hidden == [r for r in full if r["cohort"] == "dataset-0"]
    for row in full:
        if row["kind"] in ("observed", "fitted"):
            assert row["voltage_domain"] == (-0.6, 2.0)
            np.testing.assert_array_equal(row["color"], voltage_colour(row["potential_v"]))
    _, changed = _panel(comparison, results, "spectrum", voltage_domain=(-1, 3), **kwargs)
    assert next(r for r in changed if r["kind"] == "observed")["color"] == next(
        r for r in full if r["kind"] == "observed")["color"]
    with pytest.raises(ValueError, match="outside"):
        _panel(comparison, results, "spectrum", voltage_domain=(0, 1), **kwargs)


@pytest.mark.parametrize("singleton", [False, True])
def test_negative_and_singleton_comparison_domains_use_voltage_values(singleton):
    from sers_core.plotting import voltage_colour

    comparison, results = _overview_fixture(2)
    for result in results.values():
        region = result.region_results[0]
        region.fits = tuple(replace(fit, voltage=0.0 if singleton else fit.voltage * 0.3 - 0.6)
                            for fit in region.fits)
    fig, rows = _panel(comparison, results, "spectrum", **_selected_overview(comparison, results))
    domain = (0.0, 0.0) if singleton else (-0.6, 0.0)
    for row in rows:
        if row["kind"] in ("observed", "fitted"):
            assert row["voltage_domain"] == domain
            np.testing.assert_array_equal(row["color"], voltage_colour(row["potential_v"]))
    assert all(ax.get_ylim() == (0, 1) for ax in _facets(fig, "spectrum"))


def test_wavenumber_ticks_one_decimal_unique_and_potential_ticks_mV():
    import re

    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    fig, _ = _panel(comparison, results, "spectrum", **kwargs)
    ax = _facets(fig, "spectrum")[0]
    ax.set_xlim(2226.2, 2226.5)
    # Reapply the frame after narrowing: the locator must respect one-decimal display resolution.
    from sers_core.comparison_plotting import _overview_context, _overview_frame
    ctx = _overview_context(comparison, results, None, kwargs["selected_peaks"], None, True)
    _overview_frame(ax, "spectrum", ctx)
    FigureCanvasAgg(fig).draw()
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert len(ticks) == len(set(ticks))
    assert all(re.fullmatch(r"-?\d+\.\d", text) for text in ticks)
    potential, rows = _panel(comparison, results, "position", **kwargs)
    FigureCanvasAgg(potential).draw()
    xaxis = _facets(potential, "position")[0]
    assert xaxis.get_xlabel() == "Applied potential (mV)"
    assert xaxis.xaxis.get_major_formatter()(1.0, 0) == "1000"
    assert any(r["x"] == [1.0] for r in rows)


def test_stale_full_key_is_explicitly_unavailable_for_every_panel():
    comparison, results = _overview_fixture(2)
    kwargs = _selected_overview(comparison, results)
    kwargs["selected_peaks"]["dataset-0"] = ("region", "missing", "missing")
    _, rows = build_dataset_comparison_figure(comparison, results, **kwargs)
    own = [r for r in rows if r["cohort"] == "dataset-0"]
    assert {r["panel"] for r in own} == {"position", "shift", "spectrum"}
    assert all(r["kind"] == "unavailable" and r["reason"] == "selected_peak_unavailable" for r in own)


def test_coincident_position_records_keep_coordinates_and_visible_open_marker_sizes():
    comparison, results = _overview_fixture(3)
    figure, rows = _panel(comparison, results, "position",
                          **_selected_overview(comparison, results))
    axis = _facets(figure, "position")[0]
    lines = [line for line in axis.lines if line.get_label().startswith("D")]
    records = [row for row in rows if row["kind"] == "record"]
    assert len(lines) == len(records)
    sizes = {}
    for line, record in zip(lines, records, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), record["x"])
        np.testing.assert_array_equal(line.get_ydata(), record["y"])
        assert line.get_markerfacecolor() == "none"
        sizes.setdefault(record["cohort"], line.get_markersize())
        assert sizes[record["cohort"]] == line.get_markersize()
    assert len(set(sizes.values())) == len(sizes) == 3
