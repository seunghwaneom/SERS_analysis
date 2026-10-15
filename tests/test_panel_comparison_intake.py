"""Step-1 exact membership and independent reviews without analyst-authored JSON."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import panel as pn
import pytest

from sers_core.io import AdmissionEntry, AdmissionResult, InputAdmissionError
from sers_core.multicohort_types import CohortEntry, ReferenceEntry
from sers_core.scenarios import load_analysis_plan
from sers_panel.app import build_app
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison_intake import ComparisonIntake, comparison_items
from sers_panel.state import SessionState
from test_multicohort_summary import comparison_fixture
from test_panel_qa_source import write_spot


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
    assert intake.background.objects == [first.background, second.background]
    assert intake.discovery.objects == [first.discovery, second.discovery]
    assert intake.models.objects == [first.model_review, second.model_review]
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
    intake.selection.options = {item.item_id: item.item_id}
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
    intake = app.comparison_intake
    try:
        assert intake.mode in app.steps["source"].objects
        assert not intake.layout().visible
        single_workflow = state.workflow
        intake.mode.value = "multiple"
        assert intake.layout().visible
        assert not app.shell.reset_button.visible
        assert not app.shell.cancel_button.visible
        assert intake.background in app.steps["background"].objects
        assert intake.discovery in app.steps["discovery"].objects
        assert intake.models in app.comparison.layout().objects
        assert app.review_tabs.active == 1
        assert not hasattr(app.comparison, "request_path")
        app.navigator.show("review")
        assert app.steps["review"].visible
        assert app.comparison.form.submit_button.disabled
        assert len(app.comparison.layout().select(pn.widgets.TextInput)) == 2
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
