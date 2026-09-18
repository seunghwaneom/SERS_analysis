"""The 2026-09-18 provenance rename: what it moved and what it did not.

Two strings that reach the analysis plan digest carried a retired surface's
name. Renaming them changes the digest of future runs on unchanged data, which
is the whole cost of the change, so both halves of that statement are pinned
here rather than left to memory.
"""
from __future__ import annotations

import pytest

from sers_core.config import (
    analysis_plan_content_sha256,
    validate_analysis_plan_draft,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
)
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

RETIRED_KEY = "marimo_candidate_window"
CURRENT_KEY = "candidate_window"

SCOPE = {
    "policy": "filter_full_domain_candidate_centers",
    "range_cm1": (2200.0, 2280.0),
    "source_discovery_range_cm1": (2100.0, 2400.0),
}


# Provenance is frozen into a tuple of pairs on the draft, so key checks
# convert it back to a mapping first.
def draft_with(key: str):
    return build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={key: SCOPE},
    )


def test_the_rename_does_move_the_forward_plan_digest():
    """Stated plainly: a fresh run on identical data now hashes differently."""
    before = analysis_plan_content_sha256(draft_with(RETIRED_KEY))
    after = analysis_plan_content_sha256(draft_with(CURRENT_KEY))
    assert before != after


def test_an_archived_plan_keeping_the_retired_key_still_loads():
    """Archived work is unaffected: the loader carries the stored digest."""
    archived = analysis_plan_to_dict(draft_with(RETIRED_KEY))
    stored_digest = archived["content_sha256"]

    restored = analysis_plan_from_dict(archived)

    assert RETIRED_KEY in dict(restored.preprocessing_provenance)
    assert restored.content_sha256 == stored_digest


def test_an_unknown_provenance_key_is_not_rejected_on_load():
    """The loader takes provenance as data, which is why the rename is safe."""
    archived = analysis_plan_to_dict(draft_with("some_future_key"))
    restored = analysis_plan_from_dict(archived)
    assert "some_future_key" in dict(restored.preprocessing_provenance)


@pytest.mark.parametrize("key", [RETIRED_KEY, CURRENT_KEY, "some_future_key"])
def test_an_archived_plan_still_validates_whatever_key_it_carries(key):
    """The rename changed what new runs write, not how any payload hashes.

    Validation does recompute the digest from the payload. An archived plan
    survives because its payload is carried verbatim and therefore hashes to
    the value it was stored with, not because the check is skipped.
    """
    archived = analysis_plan_to_dict(draft_with(key))
    restored = analysis_plan_from_dict(archived)

    assert analysis_plan_content_sha256(restored) == archived["content_sha256"]
    validate_analysis_plan_draft(restored)


def test_a_doctored_plan_is_rejected():
    """The corollary, and the reason a plan cannot be patched by hand.

    Adding a field to a stored plan makes the recomputed digest disagree with
    the stored one, so the plan is refused. Anything that needs a field the
    surface did not write has to re-run rather than edit the artifact.
    """
    archived = analysis_plan_to_dict(draft_with(CURRENT_KEY))
    archived["preprocessing_provenance"] = {
        **dict(archived["preprocessing_provenance"]),
        "speed_profile": "balanced",
    }

    # Refused on the way in, before anything can act on it.
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        analysis_plan_from_dict(archived)


def test_the_retired_surface_name_is_gone_from_what_new_runs_write():
    """Nothing a new run produces should carry the retired surface's name."""
    from sers_panel.refit_audit import AUDIT_SCHEMA

    written = analysis_plan_to_dict(draft_with(CURRENT_KEY))
    assert "marimo" not in repr(written).lower()
    assert "marimo" not in AUDIT_SCHEMA
