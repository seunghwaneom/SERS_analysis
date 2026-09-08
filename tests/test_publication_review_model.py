from __future__ import annotations

from sers_local_gui.app import SersGuiApp
_REVIEW_PUBLICATION_RESULT = SersGuiApp.review_publication_result

from dataclasses import replace

from nir_publication_plot_fixtures import build_plot_fixture
from sers_local_gui.publication_review_model import (
    PublicationReviewScope,
    review_entries,
    scoped_result,
)


def test_scoped_result_uses_complete_scope_when_record_ids_collide() -> None:
    # Given: an unrelated record whose record ID collides with a compatible record.
    result = build_plot_fixture()
    compatible = result.records[0]
    unrelated = next(
        record for record in result.records if record.cohort_id == "cohort-unrelated"
    )
    collision = replace(unrelated, record_id=compatible.record_id)
    records = tuple(collision if record is unrelated else record for record in result.records)
    colliding_result = replace(result, records=records)
    scope = PublicationReviewScope(
        collision.cohort_id,
        collision.region.region_id,
        collision.record_id,
    )

    # When: the colliding unrelated scope is selected.
    selected = scoped_result(colliding_result, scope)

    # Then: comparison identity comes from the exact cohort/region/record triple.
    assert {record.cohort_id for record in selected.records} == {"cohort-unrelated"}
    assert {record.region.region_id for record in selected.records} == {
        "band-unrelated"
    }


def test_group_statuses_are_derived_from_descendant_records() -> None:
    # Given: one cohort/region whose only retained record has only a failed variant.
    result = build_plot_fixture()
    source = result.records[0]
    failed_record = replace(
        source,
        variants=(source.variants[-1],),
        published_variant_id=None,
    )
    failed_result = replace(result, records=(failed_record,), failures=())

    # When: review rows are derived.
    entries = review_entries(failed_result)

    # Then: cohort and region rows carry the descendant failure state and evidence.
    groups = tuple(entry for entry in entries if entry.kind in {"cohort", "region"})
    assert {entry.status for entry in groups} == {"failed"}
    assert all(entry.reasons == ("nonconvergence",) for entry in groups)


def test_failure_only_result_has_selectable_typed_evidence() -> None:
    # Given: a result containing source failures and no successful records.
    result = build_plot_fixture()
    failure_only = replace(result, records=())

    # When: review rows are derived.
    entries = review_entries(failure_only)

    # Then: no record lookup is attempted and the source failure remains typed.
    assert len(entries) == 1
    assert entries[0].failure == result.failures[0]
    assert entries[0].scope is None
