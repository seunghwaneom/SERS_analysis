"""Step-1 exact membership and independent reviews without analyst-authored JSON."""

from dataclasses import replace
from html import escape
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import panel as pn
import pytest

from sers_core.io import AdmissionEntry, AdmissionResult, InputAdmissionError
from sers_core.multicohort_types import CohortEntry, ReferenceEntry
from sers_core.scenarios import load_analysis_plan
from sers_panel.app import build_app
from sers_panel.comparison_state import ComparisonState
from sers_panel.display import format_refusal_text, format_status_text
from sers_panel.sections.comparison_intake import (
    SHARED_SETTINGS, ComparisonIntake, comparison_items, display_label,
)
from sers_panel.state import SessionState
from test_explorer_staged import _recommendation
from test_multicohort_summary import comparison_fixture
from test_panel_qa_source import write_spot
from test_session_workflow import _selection_workflow


@pytest.fixture
def intake():
    state = ComparisonState()
    section = ComparisonIntake(state)
    yield section
    section.close()
    state.close()


def _publish(state):
    worker = state.workflow._worker
    if worker is not None:
        worker.join(20)
        assert not worker.is_alive()
    state.refresh(force=True)


def _add(intake, path):
    intake.folder.value = str(path)
    intake.add_button.clicks += 1
    _publish(intake.loader)


def _admission(root):
    result, _entry = comparison_fixture()
    records = []
    for index, record in enumerate(result.source_records):
        molecule = "BN EG" if index < 4 else "CPA EG"
        path = str(root / "SPOT A1" / f"{index}.asc")
        records.append(replace(
            record, filepath=path,
            metadata={
                **record.metadata, "sam_compound": molecule, "date_dir": "20260804",
                "metal_group_path": "Au",
            },
        ))
    return AdmissionResult(
        tuple(record.filepath for record in records),
        tuple(AdmissionEntry(record.filepath, record) for record in records), (),
    )


def test_exact_grouping_uses_literal_molecule_and_keeps_reference_separate(tmp_path):
    items = comparison_items(_admission(tmp_path))
    assert len(items) == 2
    cohort = next(item.entry for item in items if isinstance(item.entry, CohortEntry))
    reference = next(item.entry for item in items if isinstance(item.entry, ReferenceEntry))
    assert cohort.molecule == "BN EG"
    assert len(cohort.member_paths) == 4
    assert reference.molecule == "CPA EG"
    assert reference.voltage_kinds == ("ocv",)
    assert reference.in_cohort_id is None
    assert not cohort.metal_confirmed
    assert not reference.metal_confirmed


def test_excluded_members_are_not_silently_dropped(tmp_path):
    admission = _admission(tmp_path)
    with pytest.raises(InputAdmissionError):
        comparison_items(AdmissionResult(
            (*admission.discovered, "broken.asc"), admission.loaded,
            (AdmissionEntry("broken.asc", reason="bad ASC"),),
        ))


def test_add_rejects_invalid_duplicate_and_overlapping_folders(intake, tmp_path):
    intake.folder.value = str(tmp_path / "missing")
    intake.add_button.clicks += 1
    assert 'role="alert"' in intake.notice.object
    assert intake.items == {}
    root = tmp_path / "20260804" / "Au"
    write_spot(root)
    _add(intake, root)
    assert len(intake.items) == 1
    assert intake.confirmed == ()
    initial = tuple(intake.items)
    _add(intake, root)
    assert tuple(intake.items) == initial
    assert "overlap" in intake.notice.object
    _add(intake, root / "SPOT A1")
    assert tuple(intake.items) == initial
    assert "overlap" in intake.notice.object


def test_add_folder_shows_exclusion_reasons_without_accepting_partial_membership(intake, tmp_path):
    root = tmp_path / "20260804" / "Au"
    write_spot(root)
    (root / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    _add(intake, root)
    assert intake.items == {}
    assert intake.confirmed == ()
    assert 'role="alert"' in intake.notice.object
    assert "broken.asc" in intake.notice.object


def test_confirmation_preserves_independent_review_states(intake, tmp_path):
    for date in ("20260804", "20260805"):
        root = tmp_path / date / "Au"
        write_spot(root)
        _add(intake, root)
    intake.confirm_button.clicks += 1
    assert len(intake.reviews) == 2
    for review in intake.reviews.values():
        _publish(review.state)
        assert review.state.workflow.error is None
        assert set(record.filepath for record in review.state.workflow.records) == set(
            review.item.entry.member_paths
        )
        assert review.state.workflow.background is not None
        assert review.state.workflow.draft is not None
        assert review.state.workflow.draft.candidates is None
    first, second = tuple(intake.reviews.values())
    assert intake.background_tabs.objects == [first.background, second.background]
    assert intake.discovery_tabs.objects == [first.discovery, second.discovery]
    assert intake.model_tabs.objects == [first.model_review, second.model_review]
    assert intake.model_tabs in intake.models.objects
    first.source.form.widgets["baseline"].value = "endpoint"
    first.source.form.submit()
    _publish(first.state)
    assert first.state.workflow.draft.acquisition_profile.discovery.baseline.method == "endpoint"
    assert second.state.workflow.draft.acquisition_profile.discovery.baseline.method == "arpls"
    assert intake.blocked_reason() is not None
    preserved = dict(intake.reviews)
    intake.confirm_button.clicks += 1
    assert intake.reviews == preserved
    intake.selection.value = [first.item.item_id]
    assert not intake.membership_current
    assert intake.blocked_reason() is not None
    intake.confirm_button.clicks += 1
    assert intake.reviews == {first.item.item_id: first}


def test_auto_built_request_snapshots_decisions_and_in_cohort_reference(intake, tmp_path):
    result, entry = comparison_fixture()
    item = comparison_items(_admission(tmp_path))[0]
    assert isinstance(item.entry, CohortEntry)
    item = replace(item, entry=replace(
        entry, source_dir=str(tmp_path), member_paths=tuple(record.filepath for record in result.source_records),
    ))
    intake.items = {item.item_id: item}
    intake.selection.value = [item.item_id]
    intake.confirmed = (item.item_id,)
    intake.reviews[item.item_id] = SimpleNamespace(
        resolved_plan=lambda: result.plan,
        state=SimpleNamespace(workflow=SimpleNamespace(records=result.source_records)),
        close=lambda: None,
    )
    request = intake.build_request()
    assert request.cohorts[0].member_paths == entry.member_paths
    assert request.cohorts[0].plan_source == "decided_file"
    plan_path = Path(request.cohorts[0].plan_path)
    assert load_analysis_plan(plan_path) == result.plan
    assert request.references[0].in_cohort_id == item.item_id
    assert request.references[0].voltage_kinds == ("ocv",)
    assert request.auto_policy == "cli_auto_unambiguous"
    assert request.reviewed_per_cohort_profiles
    assert not request.cohorts[0].metal_confirmed


def test_undecided_review_cannot_build_request(intake, tmp_path):
    write_spot(tmp_path / "20260804" / "Au")
    _add(intake, tmp_path / "20260804" / "Au")
    intake.confirm_button.clicks += 1
    for review in intake.reviews.values():
        _publish(review.state)
    with pytest.raises(ValueError):
        intake.build_request()


def test_multiple_mode_places_controls_in_steps_and_preserves_single_session():
    state = SessionState()
    app = build_app(state)
    intake, comparison, steps = app.comparison_intake, app.comparison, app.steps
    try:
        assert intake.mode in steps["source"].objects
        assert not intake.layout().visible
        single_workflow = state.workflow
        intake.mode.value = "multiple"
        assert intake.layout().visible
        accordion = next(item for item in intake.layout() if isinstance(item, pn.Accordion))
        assert intake.browser in accordion.objects[0].objects
        assert not app.shell.reset_button.visible
        # The header Cancel now stops comparison and cohort-review work.
        assert app.shell.cancel_button.visible
        assert intake.background in steps["background"].objects
        assert intake.discovery in steps["discovery"].objects
        # Saved comparisons load in step 1, the run is in step 4, results in step 5.
        assert comparison.load_path in steps["source"].objects
        assert comparison.load_button in steps["source"].objects
        assert intake.models in comparison.run_layout().objects
        assert comparison.run_layout() in steps["review"].objects
        assert comparison.results_layout() in steps["potential"].objects
        assert comparison.layout().objects == []
        assert app.review_tabs.active == 1
        assert not hasattr(comparison, "request_path")
        app.navigator.show("review")
        assert not steps["review"].visible
        assert comparison.form.submit_button.disabled
        intake.mode.value = "single"
        assert app.shell.reset_button.visible
        assert app.shell.cancel_button.visible
        assert state.workflow is single_workflow
        assert app.steps["source"][1].visible
        assert not intake.layout().visible
        app.navigator.show("review")
        assert app.comparison_host.visible
    finally:
        intake.close()
        app.comparison.state.close()
        state.close()


def test_browser_adds_selected_folders_one_at_a_time_through_overlap_checks(
    intake, tmp_path, monkeypatch,
):
    first, second = tmp_path / "20260804" / "Au", tmp_path / "20260805" / "Au"
    for root in (first, second):
        write_spot(root)
    loads = []
    load_folder = intake._load_folder

    def recording(folder):
        loads.append(folder)
        load_folder(folder)

    monkeypatch.setattr(intake, "_load_folder", recording)
    child = first / "SPOT A1"
    intake.browser.value = [str(first), str(child), str(second)]
    intake.add_selected_button.clicks += 1
    assert intake.loader.busy
    assert intake.add_button.disabled and intake.add_selected_button.disabled
    _publish(intake.loader)
    # The first folder landed, its child was refused, and the second is loading.
    assert intake.loader.busy
    (first_key,) = intake.items
    box = intake.item_checks[first_key]
    _publish(intake.loader)
    assert loads == [first.resolve(), second.resolve()]
    assert intake.folders == {first.resolve(), second.resolve()}
    assert len(intake.items) == 2
    notice = intake.notice.object
    assert notice.count('<div class="sers-error" role="alert">') == 1
    assert "overlap" in notice
    assert escape(str(child)) in notice
    # A parent of an added folder is refused before anything is loaded.
    intake.browser.value = [str(tmp_path / "20260804")]
    intake.add_selected_button.clicks += 1
    assert not intake.loader.busy
    assert loads == [first.resolve(), second.resolve()]
    assert "overlap" in intake.notice.object
    # One readable, id-stable checkbox row per item; the id stays traceable.
    assert intake.item_checks[first_key] is box
    details = "".join(pane.object for pane in intake.items_list.select(pn.pane.HTML))
    for key, item in intake.items.items():
        label = intake.item_checks[key].label
        assert label == display_label(item.entry)
        assert key.rsplit("|", 1)[1] not in label
        assert "(unconfirmed)" in label
        assert escape(item.entry.source_dir) in details
        assert escape(key) in details
    second_key = next(key for key in intake.items if key != first_key)
    assert intake.selection.value == [first_key, second_key]
    intake.item_checks[second_key].value = False
    assert intake.selection.value == [first_key]
    intake.selection.value = [first_key, second_key]
    assert intake.item_checks[second_key].value


def _confirmed_reviews(intake, tmp_path, dates):
    for date in dates:
        root = tmp_path / date / "Au"
        write_spot(root)
        _add(intake, root)
    intake.confirm_button.clicks += 1
    return tuple(intake.reviews.values())


def _discover_all(intake, reviews):
    for review in reviews:
        _publish(review.state)
    intake.discover_all_button.clicks += 1
    assert {code for code, _text in intake.outcomes["discovery"].values()} == {"started"}
    for review in reviews:
        _publish(review.state)
        assert review.state.workflow.draft.lifecycle == "discovered"


def _manual_region(review, low, high):
    workflow = review.state.workflow
    review.state.execute(lambda: workflow.select_manual_region(low, high), "test", background=False)
    assert review.state.notice == ""


def test_apply_to_all_submits_identical_settings_through_every_cohort_form(intake, tmp_path):
    reviews = _confirmed_reviews(intake, tmp_path, ("20260804", "20260805"))
    shared = intake.shared_form.widgets
    for review in reviews:
        assert {name: review.source.form.value[name] for name in SHARED_SETTINGS} == {
            name: shared[name].value for name in SHARED_SETTINGS
        }
        assert review.override.collapsed
        _publish(review.state)
    values = {
        "low": 2190.0, "high": 2290.0, "baseline": "endpoint", "endpoint_leveling": True,
        "assessment_fit_attempts": 3, "assessment_fit_maxfev": 1500, "auto_range": False,
    }
    for name, value in values.items():
        shared[name].value = value
    intake.shared_form.submit_button.clicks += 1
    for review in reviews:
        form = review.source.form
        assert {name: form.value[name] for name in SHARED_SETTINGS} == values
        assert intake.outcomes["settings"][review.item.item_id][0] == "applied"
        _publish(review.state)
        assert review.state.workflow.error is None
        assert {name: form.widgets[name].value for name in SHARED_SETTINGS} == values
        draft = review.state.workflow.draft
        assert draft.acquisition_profile.region_search.search_range_cm1 == (2190.0, 2290.0)
        assert draft.acquisition_profile.discovery.baseline.method == "endpoint"
        fitting = dict(dict(draft.preprocessing_provenance)["fitting"])
        assert (fitting["assessment_fit_attempts"], fitting["assessment_fit_maxfev"]) == (3, 1500)
    # One busy cohort refuses the whole batch, so no cohort drifts from the others.
    release = Event()
    reviews[1].state.execute(lambda: release.wait(20), "hold")
    before = [review.source.form.value for review in reviews]
    shared["baseline"].value = "arpls"
    intake.shared_form.submit_button.clicks += 1
    release.set()
    _publish(reviews[1].state)
    assert [review.source.form.value for review in reviews] == before
    assert intake.outcomes["settings"] == {}


def test_copy_regions_seeds_from_target_candidates_and_never_replaces_existing_regions(
    intake, tmp_path,
):
    source, fresh, occupied = _confirmed_reviews(
        intake, tmp_path, ("20260804", "20260805", "20260806"),
    )
    _discover_all(intake, (source, fresh, occupied))
    # One bound holds this data's candidate, one holds none: the copy seeds the
    # first from the target's own candidate and does not add the second.
    peak = float(fresh.state.workflow.draft.candidates.candidates[0].center_cm1)
    seeded_bounds, empty_bounds = (peak - 15.0, peak + 15.0), (peak + 200.0, peak + 230.0)
    assert not any(
        empty_bounds[0] <= float(item.center_cm1) <= empty_bounds[1]
        for item in fresh.state.workflow.draft.candidates.candidates
    )
    for low, high in (seeded_bounds, empty_bounds):
        _manual_region(source, low, high)
    _manual_region(occupied, peak - 5.0, peak + 5.0)
    occupied_draft = occupied.state.workflow.draft
    inside = tuple(
        item.candidate_id for item in fresh.state.workflow.draft.candidates.candidates
        if seeded_bounds[0] <= float(item.center_cm1) <= seeded_bounds[1]
    )
    assert inside
    assert intake.discovery_tabs.objects[intake.discovery_tabs.active] is source.discovery
    intake.copy_regions_button.clicks += 1
    (seeded,) = fresh.state.workflow.draft.selected_regions
    assert tuple(seeded.candidate_ids) == inside
    assert seeded.selection_origin != "manual"
    code, text = intake.outcomes["copy"][fresh.item.item_id]
    assert code == "copied"
    # F-03: the rebuilt target bounds are shown next to the source bounds.
    low, high = seeded.bounds_cm1
    assert (f"R1: source {seeded_bounds[0]:g}–{seeded_bounds[1]:g} → target "
            f"{low:g}–{high:g} cm⁻¹") in text
    # F-04: a bound without a candidate is reported, never added bounds-only.
    assert (f"no candidate inside {empty_bounds[0]:g}–{empty_bounds[1]:g} cm⁻¹ in this "
            "cohort; a bounds-only region has no starting peaks") in text
    assert escape(text) in intake.discovery_status.object
    assert occupied.state.workflow.draft is occupied_draft
    assert intake.outcomes["copy"][occupied.item.item_id][0] == "skipped"
    # Copying again neither duplicates nor replaces what the first copy made.
    fresh_draft = fresh.state.workflow.draft
    intake.copy_regions_button.clicks += 1
    assert fresh.state.workflow.draft is fresh_draft
    assert occupied.state.workflow.draft is occupied_draft
    assert intake.outcomes["copy"][fresh.item.item_id][0] == "skipped"


def test_accept_unambiguous_leaves_a_blocking_recommendation_to_the_analyst(intake, tmp_path):
    clean, blocked = _confirmed_reviews(intake, tmp_path, ("20260804", "20260805"))
    _discover_all(intake, (clean, blocked))
    for review in (clean, blocked):
        workflow = review.state.workflow
        ids = (workflow.draft.candidates.candidates[0].candidate_id,)
        review.state.execute(lambda: workflow.add_candidate_regions(ids), "test", background=False)
        assert review.state.notice == ""
    # Deterministic one-candidate recommendations through the controller seam
    # test_panel_staged uses; only the blocked cohort carries a blocking code.
    clean.state.workflow.controller._assess_regions = lambda _paths, draft: tuple(
        _recommendation(region.region_id) for region in draft.selected_regions
    )
    blocked.state.workflow.controller._assess_regions = lambda _paths, draft: tuple(
        replace(_recommendation(region.region_id), warning_codes=("near_crossing",))
        for region in draft.selected_regions
    )
    intake.assess_all_button.clicks += 1
    for review in (clean, blocked):
        _publish(review.state)
        assert review.state.workflow.error is None
        assert review.state.workflow.draft.lifecycle in {"assessed", "awaiting_decisions"}
    assert 'data-reasons="near_crossing"' in intake.decision_list.object
    intake.accept_all_button.clicks += 1
    assert [item.origin for item in clean.state.workflow.draft.partial_decisions] == [
        "analyst_accept",
    ]
    assert blocked.state.workflow.draft.partial_decisions == ()
    assert intake.outcomes["accept"][clean.item.item_id][0] == "accepted"
    assert intake.outcomes["accept"][blocked.item.item_id][0] == "skipped"
    listed = intake.decision_list.object
    assert f'data-cohort="{escape(blocked.item.item_id)}"' in listed
    assert f'data-cohort="{escape(clean.item.item_id)}"' not in listed
    assert 'data-reasons="near_crossing"' in listed


def _copy_target(workflow):
    return SimpleNamespace(
        state=SessionState(workflow), settings_pending=lambda: False,
        candidates=SimpleNamespace(manual_discard_notice=SimpleNamespace(object="")),
    )


def test_copy_checks_every_region_together_before_adding_any(tmp_path):
    # Target candidates at 2220 and 2230 cm-1: each copied bound passes its own
    # preview, but the region rebuilt around 2220 also holds 2230 (F-05).
    workflow = _selection_workflow(tmp_path)
    review = _copy_target(workflow)
    try:
        code, text = ComparisonIntake._copy_into(review, ((2219.0, 2221.0), (2229.0, 2231.0)))
        assert code == "skipped"
        assert workflow.draft.selected_regions == ()
        assert "source 2219–2221 → target " in text
        assert "source 2229–2231 → target " in text
        code, text = ComparisonIntake._copy_into(review, ((2219.0, 2221.0),))
        assert code == "copied"
        (region,) = workflow.draft.selected_regions
        assert region.candidate_ids == ("candidate-a",)
        low, high = region.bounds_cm1
        assert (low, high) != (2219.0, 2221.0)
        assert f"R1: source 2219–2221 → target {low:g}–{high:g} cm⁻¹" in text
    finally:
        workflow.close()


def test_pending_cohort_settings_are_shown_and_skipped_by_every_batch_action(intake, tmp_path):
    first, second = _confirmed_reviews(intake, tmp_path, ("20260804", "20260805"))
    for review in (first, second):
        _publish(review.state)
    pending = ("skipped", "Apply the pending settings first.")
    attempts = second.source.form.widgets["assessment_fit_attempts"]
    applied = attempts.value

    def edit_second(unapplied):
        attempts.value = applied + 1 if unapplied else applied

    edit_second(True)
    assert second.settings_pending()
    # The same notice opens steps 2, 3 and 4 and names only the pending cohort.
    for pane, column in zip(intake.pending_notices,
                            (intake.background, intake.discovery, intake.models)):
        assert column.objects[0] is pane
        assert escape(intake._label(second.item.item_id)) in pane.object
        assert escape(intake._label(first.item.item_id)) not in pane.object
    intake.discover_all_button.clicks += 1
    assert intake.outcomes["discovery"][second.item.item_id] == pending
    assert intake.outcomes["discovery"][first.item.item_id][0] == "started"
    _publish(first.state)
    assert second.state.workflow.draft.candidates is None
    edit_second(False)
    assert [pane.object for pane in intake.pending_notices] == ["", "", ""]
    intake.discover_all_button.clicks += 1
    assert intake.outcomes["discovery"][second.item.item_id][0] == "started"
    _publish(second.state)
    workflow = first.state.workflow
    ids = (workflow.draft.candidates.candidates[0].candidate_id,)
    first.state.execute(lambda: workflow.add_candidate_regions(ids), "test", background=False)
    assert first.state.notice == ""
    # A pending copy source blocks the copy; a pending target is left untouched.
    source_attempts = first.source.form.widgets["assessment_fit_attempts"]
    source_attempts.value += 1
    assert intake.copy_regions_button.disabled
    assert "Apply the pending settings first." in intake.copy_source.object
    source_attempts.value -= 1
    edit_second(True)
    before = second.state.workflow.draft
    intake.copy_regions_button.clicks += 1
    assert intake.outcomes["copy"][second.item.item_id] == pending
    assert second.state.workflow.draft is before
    edit_second(False)
    intake.copy_regions_button.clicks += 1
    assert intake.outcomes["copy"][second.item.item_id][0] == "copied"
    for review in (first, second):
        review.state.workflow.controller._assess_regions = lambda _paths, draft: tuple(
            _recommendation(region.region_id) for region in draft.selected_regions
        )
    edit_second(True)
    intake.assess_all_button.clicks += 1
    assert intake.outcomes["assess"][second.item.item_id] == pending
    assert intake.outcomes["assess"][first.item.item_id][0] == "started"
    _publish(first.state)
    assert first.state.workflow.draft.lifecycle in {"assessed", "awaiting_decisions"}
    assert second.state.workflow.draft.lifecycle == "regions_selected"
    edit_second(False)
    intake.assess_all_button.clicks += 1
    _publish(second.state)
    assert second.state.workflow.draft.lifecycle in {"assessed", "awaiting_decisions"}
    edit_second(True)
    intake.accept_all_button.clicks += 1
    assert intake.outcomes["accept"][second.item.item_id] == pending
    assert intake.outcomes["accept"][first.item.item_id][0] == "accepted"
    assert second.state.workflow.draft.partial_decisions == ()


def test_browse_root_lists_the_new_root_and_a_typed_outside_folder_becomes_the_root(
    tmp_path, monkeypatch,
):
    data, other, outside = (tmp_path / name for name in ("data", "other", "outside"))
    for root, child in ((data, "20250911"), (other, "20260507"), (outside, "Au")):
        (root / child).mkdir(parents=True)
    monkeypatch.setenv("SERS_DATA_ROOT", str(data))
    monkeypatch.setenv("SERS_BROWSE_ROOTS", str(other))
    comparison = ComparisonState()
    intake = ComparisonIntake(comparison)

    def listed():
        return set(intake.browser._selector.options.values())

    try:
        assert listed() == {str(data / "20250911")}
        # F-07: the listing follows a new root at once, without a navigation press.
        intake.browse_root_select.value = str(other)
        assert intake.browser.directory == str(other)
        assert listed() == {str(other / "20260507")}
        # F-08: a typed existing folder outside the root becomes the root.
        intake.browser._directory.value = str(outside)
        assert intake.browse_root_select.value == str(outside)
        assert intake.browser.root_directory == str(outside)
        assert listed() == {str(outside / "Au")}
        assert 'role="alert"' not in intake.browse_notice.object
        assert escape(str(outside)) in intake.browse_notice.object
        missing = tmp_path / "missing"
        intake.browser._directory.value = str(missing)
        assert 'role="alert"' in intake.browse_notice.object
        assert escape(str(missing)) in intake.browse_notice.object
        browser = next(item for item in intake.layout() if isinstance(item, pn.Accordion))
        column = browser.objects[0].objects
        assert column.index(intake.browse_notice) == column.index(intake.browser) + 1
    finally:
        intake.close()
        comparison.close()


def test_korean_multi_mode_shows_statuses_refusals_and_the_path_field_in_korean(
    korean_interface, tmp_path,
):
    comparison = ComparisonState()
    intake = ComparisonIntake(comparison)
    try:
        assert intake.browser._directory.name == "폴더 경로"
        assert "현재 탐색 루트" in intake.browse_notice.object
        (review,) = _confirmed_reviews(intake, tmp_path, ("20260804",))
        _discover_all(intake, (review,))
        status = review.state.workflow.status
        assert status.startswith("Discovered candidates in ")
        korean = format_status_text(status)
        assert korean != status
        assert escape(korean) in review.statuses[1].object
        assert escape(status) not in review.statuses[1].object
        assert escape(korean) in intake.discovery_status.object
        workflow = review.state.workflow
        ids = (workflow.draft.candidates.candidates[0].candidate_id,)
        review.state.execute(lambda: workflow.add_candidate_regions(ids), "test", background=False)
        refusal = "Draft lifecycle is not eligible for promotion."
        reason = intake.blocked_reason()
        assert refusal not in reason
        assert format_refusal_text(refusal) in reason
    finally:
        intake.close()
        comparison.close()


def test_plan_digests_bind_the_request_plan_and_are_none_until_resolved(intake, tmp_path):
    result, entry = comparison_fixture()
    item = comparison_items(_admission(tmp_path))[0]
    item = replace(item, entry=replace(
        entry, source_dir=str(tmp_path),
        member_paths=tuple(record.filepath for record in result.source_records),
    ))
    intake.items = {item.item_id: item}
    intake.selection.value = [item.item_id]
    intake.confirmed = (item.item_id,)
    intake.reviews[item.item_id] = SimpleNamespace(
        resolved_plan=lambda: result.plan,
        state=SimpleNamespace(workflow=SimpleNamespace(records=result.source_records)),
        close=lambda: None,
    )
    digests = intake.plan_digests()
    assert digests == {item.item_id: intake.build_request().cohorts[0].plan_sha256}

    def unresolved():
        raise ValueError("Review candidates and models.")

    intake.reviews[item.item_id] = SimpleNamespace(resolved_plan=unresolved, close=lambda: None)
    assert intake.plan_digests() == {item.item_id: None}
    del intake.reviews[item.item_id]
    assert intake.plan_digests() == {item.item_id: None}


def test_cancel_intake_stops_the_load_and_retires_the_queue(intake, tmp_path, monkeypatch):
    first, second = tmp_path / "20260804" / "Au", tmp_path / "20260805" / "Au"
    for root in (first, second):
        write_spot(root)
    loads = []
    load_folder = intake._load_folder

    def recording(folder):
        loads.append(folder)
        load_folder(folder)

    monkeypatch.setattr(intake, "_load_folder", recording)
    assert not intake.intake_busy
    intake.browser.value = [str(first), str(second)]
    intake.add_selected_button.clicks += 1
    assert intake.intake_busy
    intake.cancel_intake()
    assert intake.loader.workflow.status.startswith("Cancellation requested")
    _publish(intake.loader)
    # Neither the cancelled folder nor the queued one was added.
    assert not intake.intake_busy
    assert loads == [first.resolve()]
    assert intake.items == {}
    assert intake.folders == set()
    assert "Folder loading cancelled; 1 queued folders were not added." in intake.notice.object
    assert intake.notice.object.count('role="alert"') == 1
    _add(intake, second)
    assert intake.folders == {second.resolve()}
