"""Explicit SPOT membership within independently loaded comparison cohorts."""

from dataclasses import replace
import pytest

from sers_core.io import AdmissionEntry, AdmissionResult
from sers_core.multicohort_types import ReferenceEntry
from sers_panel.sections.comparison_intake import comparison_items
from test_multicohort_summary import comparison_fixture
from test_panel_comparison_intake import _add, _admission, _publish, intake
from test_panel_qa_source import write_spot


def _two_spots(intake, root):
    write_spot(root)
    (root / "SPOT A1").rename(root / "SPOT B1")
    write_spot(root)
    _add(intake, root)
    key = next(reversed(intake.items))
    spots = intake.spot_selections[key]
    assert len(spots.checks) == 2
    assert all("-0.4 to 0.4 V" in box.label for box in spots.checks.values())
    return key, spots


def test_spot_edits_are_pending_until_confirm_and_original_admission_is_preserved(intake, tmp_path):
    key, spots = _two_spots(intake, tmp_path / "20260804" / "Au")
    original = intake.items[key]
    admission = intake.admissions[key]
    assert set(spots.value) == set(original.entry.member_paths)
    intake.confirm_button.clicks += 1
    first = intake.reviews[key]
    _publish(first.state)
    assert intake.membership_current
    membership = intake.confirmed_membership()
    assert membership == {key: first.item}

    next(iter(spots.checks.values())).value = False
    selected = spots.value
    assert len(selected) == 3
    assert not intake.membership_current
    assert intake.confirmed_membership() == membership
    assert intake.blocked_reason() is not None
    assert intake.reviews[key] is first
    assert first.item is original or first.item == original
    assert intake.items[key] is original
    assert intake.admissions[key] is admission
    assert len(admission.records) == 6
    intake.render()
    assert spots.value == selected

    intake.confirm_button.clicks += 1
    assert not intake._errors
    second = intake.reviews[key]
    assert second is not first
    assert intake.confirmed_membership() == {key: second.item}
    assert intake.confirmed_membership() != membership
    _publish(second.state)
    assert intake.membership_current
    assert second.item.entry.member_paths == tuple(sorted(selected))
    assert {record.filepath for record in second.state.workflow.records} == set(selected)
    assert len(second.state.workflow.native_admission.records) == 6
    assert intake.background_tabs.objects == [second.background]
    assert intake.discovery_tabs.objects == [second.discovery]
    assert intake.model_tabs.objects == [second.model_review]
    assert intake.items[key] is original

    # Reconfirming identical membership preserves its independent review.
    intake.confirm_button.clicks += 1
    assert intake.reviews[key] is second
    for box in spots.checks.values():
        box.value = True
    intake.confirm_button.clicks += 1
    _publish(intake.reviews[key].state)
    assert len(intake.reviews[key].state.workflow.records) == 6


def test_empty_spots_reject_confirmation_without_retiring_reviews(intake, tmp_path):
    key, spots = _two_spots(intake, tmp_path / "20260804" / "Au")
    intake.confirm_button.clicks += 1
    review = intake.reviews[key]
    _publish(review.state)
    for box in spots.checks.values():
        box.value = False
    assert spots.value == ()
    intake.confirm_button.clicks += 1
    assert "Select at least one SPOT" in intake.notice.object
    assert intake.reviews[key] is review
    assert not intake.membership_current
    with pytest.raises(ValueError, match="Confirm comparison membership"):
        intake.build_request()


def test_spot_controls_and_confirm_are_disabled_during_cohort_work(intake, tmp_path, monkeypatch):
    key, spots = _two_spots(intake, tmp_path / "20260804" / "Au")
    intake.confirm_button.clicks += 1
    review = intake.reviews[key]
    _publish(review.state)
    monkeypatch.setattr(type(review.state), "busy", property(lambda _self: True))
    intake.render()
    assert spots.disabled
    assert all(box.disabled for box in spots.checks.values())
    assert intake.item_checks[key].disabled
    assert intake.confirm_button.disabled
    next(iter(spots.checks.values())).value = False
    intake._confirm()
    assert "Finish the running operation" in intake.notice.object
    assert intake.reviews[key] is review


@pytest.mark.parametrize("remove", [False, True])
def test_membership_replacement_requires_matching_unsaved_confirmation(
    intake, tmp_path, monkeypatch, remove,
):
    key, spots = _two_spots(intake, tmp_path / "20260804" / "Au")
    if remove:
        other = tmp_path / "20260805" / "Au"
        write_spot(other)
        _add(intake, other)
    intake.confirm_button.clicks += 1
    for current in intake.reviews.values():
        _publish(current.state)
    review = intake.reviews[key]
    result = object()
    monkeypatch.setattr(review.state, "unsaved_result_warning",
                        lambda *, action_key=None: "Unsaved final result.")
    monkeypatch.setattr(review.state, "_unsaved_lane_result_objects", lambda _lanes: (result, None))
    if remove:
        intake.selection.value = [other for other in intake.selection.value if other != key]
    else:
        next(iter(spots.checks.values())).value = False
    intake.confirm_button.clicks += 1
    assert "Unsaved final result." in intake.notice.object
    assert intake.reviews[key] is review

    # A selection edit clears the first confirmation, even when changed back.
    box = next(reversed(spots.checks.values()))
    box.value = False
    box.value = True
    intake.confirm_button.clicks += 1
    assert intake.reviews[key] is review
    assert "Unsaved final result." in intake.notice.object
    intake.confirm_button.clicks += 1
    assert key not in intake.reviews or intake.reviews[key] is not review
    for current in intake.reviews.values():
        _publish(current.state)
    assert intake.membership_current


def test_reference_kinds_follow_confirmed_spots_in_request(intake, tmp_path):
    key, _spots = _two_spots(intake, tmp_path / "20260804" / "Au")
    intake.confirm_button.clicks += 1
    review = intake.reviews[key]
    _publish(review.state)
    original = _admission(tmp_path / "references").records[-1]
    records = tuple(replace(
        original, filepath=str(tmp_path / "references" / f"SPOT {index}" / "reference.asc"),
        metadata={**original.metadata, "voltage_kind": kind, "is_voltage_applied": False},
    ) for index, kind in enumerate(("ocv", "none", "ocv")))
    admission = AdmissionResult(
        tuple(record.filepath for record in records),
        tuple(AdmissionEntry(record.filepath, record) for record in records), (),
    )
    (item,) = comparison_items(admission)
    assert isinstance(item.entry, ReferenceEntry)
    intake.items[item.item_id] = item
    intake.admissions[item.item_id] = admission
    intake._add_rows((item,))
    intake.selection.value = [key, item.item_id]
    spots = intake.spot_selections[item.item_id]
    next(iter(spots.checks.values())).value = False
    intake.confirm_button.clicks += 1
    selected = spots.value
    expected = tuple(record.metadata["voltage_kind"] for record in records
                     if record.filepath in selected)
    confirmed = intake._confirmed_items[item.item_id].entry
    assert confirmed.member_paths == tuple(sorted(selected))
    assert confirmed.voltage_kinds == expected
    assert len(item.entry.member_paths) == 3
    # A static plan is sufficient here: this test exercises request membership,
    # not model assessment or fitting.
    result, _entry = comparison_fixture()
    review.resolved_plan = lambda: result.plan
    request = intake.build_request()
    reference = next(entry for entry in request.references if entry.reference_id == item.item_id)
    assert reference.member_paths == confirmed.member_paths
    assert reference.voltage_kinds == expected
    assert any("OCV: 1" in box.label for box in spots.checks.values())
    assert any("not applied: 1" in box.label for box in spots.checks.values())
