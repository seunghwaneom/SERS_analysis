"""Per-folder single-analysis plot selector inside a comparison."""

from dataclasses import replace

import pytest

from sers_core.multicohort import ComparisonRun, ItemOutcome
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.sections.folder_gallery import FolderPlotGallery
from sers_panel.sections.results import RESULT_TAB_FIGURES
from test_multicohort_types import _cohort
from test_plot_quality_rendering import scientific_result


@pytest.fixture(scope="module")
def results():
    return {"first": scientific_result(), "second": scientific_result()}


def test_each_folder_gets_its_own_registry_and_full_figure_set(results):
    gallery = FolderPlotGallery()
    gallery.update(results, {"first": "Folder A", "second": "Folder B"}, saved=False)

    assert list(gallery.folder_select.options) == ["Folder A", "Folder B"]
    assert gallery._controls.visible is True
    first = gallery.registry("first")
    assert first is gallery.registry("first")
    assert first is not gallery.registry("second")
    assert first.result is results["first"]
    assert list(gallery.category_select.options.values())[0] == "overview"
    assert set(gallery.category_select.options.values()) <= set(RESULT_TAB_FIGURES)
    assert gallery.figure_select.value == "voltage|spot-mean-voltage-fit"
    assert gallery.preview.object.startswith("<div") and "data-folder-figure" in gallery.preview.object

    # Every offered group and figure draws, for the folder shown.
    for category in list(gallery.category_select.options.values()):
        gallery.category_select.value = category
        for value in list(gallery.figure_select.options.values()):
            gallery.figure_select.value = value
            if value.startswith("publication|"):
                # The synthetic fixture has no raw spectra: a refused panel is reported, not raised.
                assert gallery.preview.object
            else:
                assert "data-folder-figure" in gallery.preview.object, value


def test_changing_folder_redraws_for_that_folder_only(results):
    gallery = FolderPlotGallery()
    gallery.update(results, {"first": "A", "second": "B"}, saved=False)
    before = gallery.preview.object
    gallery.folder_select.value = "second"
    assert 'data-folder-id="second"' in gallery.preview.object
    assert gallery.preview.object != before


def test_checked_spot_and_low_r2_controls_follow_the_figure(results):
    gallery = FolderPlotGallery()
    gallery.update(results, {"first": "A", "second": "B"}, saved=False)
    assert gallery.spot_checks.visible is False
    gallery.figure_select.value = "voltage|spot-mean-selection"
    assert gallery.spot_checks.visible is True
    before = gallery.preview.object
    gallery.spot_checks.value = gallery.spot_checks.options[:1]
    assert gallery.preview.object != before
    gallery.category_select.value = "dependence"
    gallery.figure_select.value = "voltage|spot-mean-slope"
    assert gallery.exclude_low_r2.visible is True and gallery.spot_checks.visible is False


def test_no_results_explains_saved_busy_and_pending_without_refitting():
    gallery = FolderPlotGallery()
    gallery.update({}, {}, saved=True)
    assert gallery._controls.visible is False and "refit" in gallery.empty.object
    gallery.update({}, {}, saved=False, busy=True)
    assert "Running" in gallery.empty.object or "실행 중" in gallery.empty.object
    gallery.update({}, {}, saved=False)
    assert gallery.empty.object and gallery.preview.object == ""


def _run_with(request, outcomes):
    statuses = tuple(outcome.status for outcome in outcomes)
    return ComparisonRun(StoredComparison(request, statuses, {}, {}), tuple(outcomes))


def test_state_exposes_live_results_of_resolved_items_only(results):
    state = ComparisonState()
    try:
        request = ComparisonRequest("test", "profile", (_cohort(),))
        cohort_id = request.cohorts[0].cohort_id
        run = _run_with(request, [ItemOutcome(ItemStatus(cohort_id, "cohort", "resolved"), result=results["first"])])
        state.workflow._snapshot = replace(state.workflow.snapshot, result=run)
        state.request, state.stored = request, run.stored
        assert state.folder_results == {cohort_id: results["first"]}

        failed = _run_with(request, [ItemOutcome(ItemStatus(cohort_id, "cohort", "failed", ("x",)),
                                                 result=results["first"])])
        state.workflow._snapshot = replace(state.workflow.snapshot, result=failed)
        state.stored = failed.stored
        assert state.folder_results == {}

        state.workflow._snapshot = replace(state.workflow.snapshot, result=run)
        state.stored, state.saved = run.stored, True
        assert state.folder_results == {}
    finally:
        state.close()


def test_comparison_section_shows_the_folder_selector_for_a_finished_run(results):
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        request = ComparisonRequest("test", "profile", (_cohort(),))
        cohort_id = request.cohorts[0].cohort_id
        run = _run_with(request, [ItemOutcome(ItemStatus(cohort_id, "cohort", "resolved"), result=results["first"])])
        state.workflow._snapshot = replace(state.workflow.snapshot, result=run)
        state.request, state.stored = request, run.stored
        section.render()
        gallery = section.folder_gallery
        assert section.folder_plots in section.results_layout().objects
        assert list(gallery.folder_select.options.values()) == [cohort_id]
        assert gallery.preview.object == "" and gallery._registries == {}
        section.folder_plots.collapsed = False
        assert "data-folder-figure" in gallery.preview.object
    finally:
        state.close()


def test_run_without_live_results_says_so_instead_of_refitting():
    gallery = FolderPlotGallery()
    gallery.update({}, {}, saved=False, finished=True)
    assert gallery._controls.visible is False and "one worker" in gallery.empty.object


def test_saved_comparison_shows_reason_in_section_and_never_refits(results, monkeypatch):
    import sers_core.multicohort as multicohort

    def _refit(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("a saved comparison must not be refitted to draw folder plots")

    for name in ("run_comparison", "run_cohort"):
        if hasattr(multicohort, name):
            monkeypatch.setattr(multicohort, name, _refit)
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        request = ComparisonRequest("test", "profile", (_cohort(),))
        cohort_id = request.cohorts[0].cohort_id
        run = _run_with(request, [ItemOutcome(ItemStatus(cohort_id, "cohort", "resolved"), result=results["first"])])
        state.workflow._snapshot = replace(state.workflow.snapshot, result=run)
        state.request, state.stored, state.saved = request, run.stored, True
        section.render()
        gallery = section.folder_gallery
        assert state.folder_results == {}
        assert gallery._controls.visible is False
        assert 'data-folder-plots="unavailable"' in gallery.empty.object
        assert "refit" in gallery.empty.object or "다시 피팅" in gallery.empty.object
        assert gallery.preview.object == ""
        assert gallery.registry() is None
    finally:
        state.close()


def test_folders_stay_separate_when_one_has_no_live_result(results):
    gallery = FolderPlotGallery()
    gallery.update({"first": results["first"]}, {"first": "A", "second": "B"}, saved=False)
    assert list(gallery.folder_select.options.values()) == ["first"]
    assert gallery.registry("second") is None
    assert 'data-folder-id="first"' in gallery.preview.object


def test_same_metadata_folders_remain_selectable_in_saved_comparison(results):
    state = ComparisonState()
    try:
        entries = tuple(_cohort(cohort_id=key, source_dir=f"/source/{key}",
                               member_paths=(f"/source/{key}/a.asc",))
                        for key in results)
        request = ComparisonRequest("same-metadata", "profile", entries)
        state.request = request
        state.stored = StoredComparison(
            request, tuple(ItemStatus(key, "cohort", "resolved") for key in results),
            {}, {}, folder_results=results,
        )
        state.saved = True
        section = ComparisonSection(state)
        options = section.folder_gallery.folder_select.options
        assert set(options.values()) == {"first", "second"}
        assert len(options) == 2
        section.folder_gallery.folder_select.value = "second"
        assert 'data-folder-id="second"' in section.folder_gallery.preview.object
    finally:
        state.close()
