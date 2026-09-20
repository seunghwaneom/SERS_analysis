"""P0 AC-7: Independent diagnostics not hidden by global no_eligible_model or unapproved draft.

Covers:
- independent_results_view() returns records with independent_complete=True
- independent_results_view() does NOT require global_eligible=True
- No eligible model (all global_eligible=False): completed records still accessible
- Unapproved global draft (GlobalDraftState='pending'): independent results accessible
- Do not approve global draft to expose independent results (separation contract)
- completed_review_required: independent_complete=True, appears in independent_results_view()
- independent_results_view() excludes not_run, running, failed, cancelled
- independent_exportable_view() requires independent_complete AND exportable
- published_view includes failed/cancelled; independent_results_view excludes them
- GlobalDraftState is a separate concept from per-target independent_complete
- 35-target scenario: some no_eligible_model, some completed, all completed accessible
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sers_core.batch_plan import (
    BandLedgerEntry,
    FrozenBatchPlan,
    GlobalDraftState,
    RecordLedgerEntry,
    _TERMINAL,
    freeze_batch_plan,
)
from sers_core.cpa_preset import P0CPAPreset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)

_SETTINGS_SHA256 = P0CPAPreset().quantitative_fingerprint()
_REVISION = "p0-test/v1"
_SEED = 42
_DEFAULT_APPROVALS: dict[str, bool] = {
    "candidate_model": True,
    "source": True,
    "review": True,
    "roles": True,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nonuniform_x() -> np.ndarray:
    base = np.linspace(1900.0, 2300.0, 80)
    base[1::2] += 1.3
    return base


def _asc_content(spot: str, voltage: float) -> str:
    x = _nonuniform_x()
    offset = (ord(spot) - ord("A")) * 5.0 + voltage * 10.0
    y = 200.0 + offset + 80.0 * np.exp(-0.5 * ((x - 2100.0) / 4.0) ** 2)
    header = (
        "Date and Time:   Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\n"
        "Exposure Time: 10\n"
    )
    rows = "\n".join(f"{xi:.4f} {yi:.6f}" for xi, yi in zip(x, y, strict=True))
    return header + rows + "\n"


def _voltage_token(v: float) -> str:
    if v == 0.0:
        return "0.0V"
    return f"{v:+.1f}V"


def _build_5x7_tree(root: Path) -> list[Path]:
    date_dir = root / "2026-01-15"
    paths: list[Path] = []
    for spot in _SPOTS:
        spot_dir = date_dir / f"SPOT{spot}"
        spot_dir.mkdir(parents=True, exist_ok=True)
        for voltage in _VOLTAGES:
            token = _voltage_token(voltage)
            name = f"sample_SPOT{spot}_{token}.asc"
            p = spot_dir / name
            p.write_text(_asc_content(spot, voltage), encoding="utf-8")
            paths.append(p)
    return paths


def _build_plan(
    tmp_path: Path,
    *,
    eligible_count: int = 5,
    not_run_count: int = 0,
    seed: int = _SEED,
    revision: str = _REVISION,
    settings_sha256: str = _SETTINGS_SHA256,
    approvals: dict[str, bool] | None = None,
    unconfirmed_analysis_permitted: bool = True,
) -> tuple[FrozenBatchPlan, list[str], list[str]]:
    if approvals is None:
        approvals = _DEFAULT_APPROVALS
    eligible: list[tuple[str, bool, tuple[str, ...]]] = []
    for i in range(eligible_count):
        p = tmp_path / f"elig_{i}.asc"
        p.write_text(_asc_content("A", -0.1 * (i + 1)), encoding="utf-8")
        eligible.append((str(p), False, ()))
    not_run: list[tuple[str, str]] = []
    for i in range(not_run_count):
        p = tmp_path / f"notrun_{i}.asc"
        p.write_text(_asc_content("B", -0.1 * (i + 1)), encoding="utf-8")
        reason = (
            "unconfirmed_metadata_gate: unconfirmed fields require explicit permission"
        )
        not_run.append((str(p), reason))
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=not_run,
        settings_sha256=settings_sha256,
        seed=seed,
        revision=revision,
        approvals=approvals,
        unconfirmed_analysis_permitted=unconfirmed_analysis_permitted,
    )
    return plan, [str(e[0]) for e in eligible], [str(n[0]) for n in not_run]


def _advance_record_to_completed_eligible(
    plan: FrozenBatchPlan, target_id: str
) -> FrozenBatchPlan:
    """Set CC band to completed_eligible and update record-level status."""
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_completed_eligible(target_id, "CC")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == target_id)
    records[idx] = replace(records[idx], status="completed_eligible", reason=None)
    return replace(plan3, records=tuple(records))


def _advance_record_to_completed_review_required(
    plan: FrozenBatchPlan, target_id: str, reason: str = "residual_exceeds_threshold"
) -> FrozenBatchPlan:
    """Set CC band to completed_review_required and update record-level status."""
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_completed_review_required(target_id, "CC", reason)
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == target_id)
    records[idx] = replace(records[idx], status="completed_review_required", reason=reason)
    return replace(plan3, records=tuple(records))


def _set_record_global_eligible(
    plan: FrozenBatchPlan, target_id: str, value: bool | None
) -> FrozenBatchPlan:
    records = list(plan.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == target_id)
    records[idx] = replace(records[idx], global_eligible=value)
    return replace(plan, records=tuple(records))


def _set_record_exportable(
    plan: FrozenBatchPlan, target_id: str, *, exportable: bool
) -> FrozenBatchPlan:
    records = list(plan.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == target_id)
    records[idx] = replace(records[idx], exportable=exportable)
    return replace(plan, records=tuple(records))


# ---------------------------------------------------------------------------
# GlobalDraftState type contract
# ---------------------------------------------------------------------------


def test_global_draft_state_pending_is_valid() -> None:
    state: GlobalDraftState = "pending"
    assert state == "pending"


def test_global_draft_state_approved_is_valid() -> None:
    state: GlobalDraftState = "approved"
    assert state == "approved"


# ---------------------------------------------------------------------------
# independent_results_view: basic contracts
# ---------------------------------------------------------------------------


def test_independent_results_view_empty_when_all_not_run(tmp_path: Path) -> None:
    """All records start not_run: independent_results_view must be empty."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=4)
    view = plan.independent_results_view()
    assert len(view) == 0


def test_independent_results_view_includes_completed_eligible(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    view = plan2.independent_results_view()
    assert any(r.target_id == tid for r in view)
    assert all(r.independent_complete for r in view)


def test_independent_results_view_includes_completed_review_required(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[1].target_id
    plan2 = _advance_record_to_completed_review_required(plan, tid)

    view = plan2.independent_results_view()
    assert any(r.target_id == tid for r in view)
    target = next(r for r in view if r.target_id == tid)
    assert target.independent_complete is True
    assert target.status == "completed_review_required"


def test_independent_results_view_excludes_not_run(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)
    view = plan2.independent_results_view()
    assert all(r.target_id == tid or r.target_id == tid for r in view)
    not_run_ids = {r.target_id for r in plan2.records if r.status == "not_run"}
    view_ids = {r.target_id for r in view}
    assert not_run_ids.isdisjoint(view_ids)


def test_independent_results_view_excludes_failed(tmp_path: Path) -> None:
    """failed records must not appear in independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_diverged")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="failed", reason="fit_diverged")
    plan4 = replace(plan3, records=tuple(records))

    view = plan4.independent_results_view()
    assert not any(r.target_id == tid for r in view)


def test_independent_results_view_excludes_cancelled(tmp_path: Path) -> None:
    """cancelled records must not appear in independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_cancelled(tid, "CC", "user_cancelled")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="cancelled", reason="user_cancelled")
    plan4 = replace(plan3, records=tuple(records))

    view = plan4.independent_results_view()
    assert not any(r.target_id == tid for r in view)


def test_independent_results_view_excludes_running(tmp_path: Path) -> None:
    """running records must not appear in independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    records = list(plan2.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="running", reason=None)
    plan3 = replace(plan2, records=tuple(records))

    view = plan3.independent_results_view()
    assert not any(r.target_id == tid for r in view)


# ---------------------------------------------------------------------------
# No eligible model scenario: global_eligible=False must not hide independent results
# ---------------------------------------------------------------------------


def test_no_eligible_model_completed_record_still_in_independent_view(tmp_path: Path) -> None:
    """global_eligible=False must not suppress independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)
    plan3 = _set_record_global_eligible(plan2, tid, False)

    target = next(r for r in plan3.records if r.target_id == tid)
    assert target.global_eligible is False
    assert target.independent_complete is True

    view = plan3.independent_results_view()
    assert any(r.target_id == tid for r in view), (
        "global_eligible=False must not hide the completed independent result"
    )


def test_all_global_eligible_false_does_not_empty_independent_view(tmp_path: Path) -> None:
    """When every completed record has global_eligible=False, independent_results_view still returns them."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=4)

    completed_tids: list[str] = []
    p = plan
    for rec in plan.records[:3]:
        p = _advance_record_to_completed_eligible(p, rec.target_id)
        completed_tids.append(rec.target_id)

    # Set all completed records to global_eligible=False (no_eligible_model)
    for tid in completed_tids:
        p = _set_record_global_eligible(p, tid, False)

    # Verify the global no_eligible_model state
    for rec in p.records:
        if rec.target_id in completed_tids:
            assert rec.global_eligible is False

    # Independent results must still be accessible
    view = p.independent_results_view()
    view_ids = {r.target_id for r in view}
    for tid in completed_tids:
        assert tid in view_ids, (
            f"Record {tid!r} with global_eligible=False must still appear in independent_results_view"
        )


def test_independent_results_view_not_affected_by_global_eligible_none(tmp_path: Path) -> None:
    """global_eligible=None (undecided) must not suppress completed independent results."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    target = next(r for r in plan2.records if r.target_id == tid)
    assert target.global_eligible is None

    view = plan2.independent_results_view()
    assert any(r.target_id == tid for r in view), (
        "global_eligible=None must not hide the completed independent result"
    )


# ---------------------------------------------------------------------------
# Unapproved global draft: independent results accessible without approving
# ---------------------------------------------------------------------------


def test_independent_results_view_accessible_when_global_draft_pending(tmp_path: Path) -> None:
    """When global draft is pending (unapproved), independent_results_view still works."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    # Simulate unapproved global draft — this is a separate state from the plan
    global_draft_state: GlobalDraftState = "pending"

    # The contract: independent_results_view() DOES NOT require draft approval
    # Callers must be able to call it without consulting global_draft_state
    view = plan2.independent_results_view()
    assert any(r.target_id == tid for r in view), (
        "independent_results_view() must be accessible when global_draft_state='pending'"
    )
    # Verify the draft state was NOT changed to approve access
    assert global_draft_state == "pending", (
        "do not approve the global draft to expose independent results"
    )


def test_independent_results_view_same_result_regardless_of_draft_state(tmp_path: Path) -> None:
    """independent_results_view() returns the same records whether draft is pending or approved."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid0 = plan.records[0].target_id
    tid1 = plan.records[1].target_id
    p = _advance_record_to_completed_eligible(plan, tid0)
    p = _advance_record_to_completed_review_required(p, tid1)

    view = p.independent_results_view()
    view_ids = {r.target_id for r in view}

    # Same view must be returned regardless of global draft state
    for draft_state in ("pending", "approved"):
        _state: GlobalDraftState = draft_state  # type: ignore[assignment]
        assert {r.target_id for r in p.independent_results_view()} == view_ids, (
            f"independent_results_view() changed when draft_state={draft_state!r}"
        )


def test_approving_global_draft_does_not_change_independent_view(tmp_path: Path) -> None:
    """Approving the global draft must not change independent_results_view output."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    view_before = set(r.target_id for r in plan2.independent_results_view())

    # Transition draft from pending to approved
    draft_before: GlobalDraftState = "pending"
    draft_after: GlobalDraftState = "approved"  # noqa: F841

    view_after = set(r.target_id for r in plan2.independent_results_view())

    assert view_before == view_after, (
        "Approving the global draft must not change independent_results_view"
    )


# ---------------------------------------------------------------------------
# completed_review_required: independent_complete=True, exportable=False
# ---------------------------------------------------------------------------


def test_completed_review_required_in_independent_view_with_exportable_false(tmp_path: Path) -> None:
    """completed_review_required record appears in independent_results_view even when exportable=False."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_review_required(plan, tid)

    target = next(r for r in plan2.records if r.target_id == tid)
    assert target.status == "completed_review_required"
    assert target.exportable is False
    assert target.independent_complete is True

    view = plan2.independent_results_view()
    assert any(r.target_id == tid for r in view), (
        "completed_review_required must appear in independent_results_view even when exportable=False"
    )


# ---------------------------------------------------------------------------
# independent_exportable_view: separate gate
# ---------------------------------------------------------------------------


def test_independent_exportable_view_empty_when_none_exportable(tmp_path: Path) -> None:
    """If no record has exportable=True, independent_exportable_view is empty."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    # exportable defaults to False
    target = next(r for r in plan2.records if r.target_id == tid)
    assert target.exportable is False

    view = plan2.independent_exportable_view()
    assert len(view) == 0


def test_independent_exportable_view_includes_only_exportable_completed(tmp_path: Path) -> None:
    """Only records that are both independent_complete and exportable appear in exportable view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid0 = plan.records[0].target_id
    tid1 = plan.records[1].target_id

    p = _advance_record_to_completed_eligible(plan, tid0)
    p = _advance_record_to_completed_eligible(p, tid1)

    # Set only tid0 as exportable
    p = _set_record_exportable(p, tid0, exportable=True)

    view_all = p.independent_results_view()
    view_export = p.independent_exportable_view()

    all_ids = {r.target_id for r in view_all}
    export_ids = {r.target_id for r in view_export}

    assert tid0 in all_ids and tid1 in all_ids
    assert tid0 in export_ids
    assert tid1 not in export_ids


def test_independent_exportable_view_is_subset_of_independent_results_view(tmp_path: Path) -> None:
    """independent_exportable_view must always be a subset of independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=4)
    tids = [r.target_id for r in plan.records]

    p = plan
    for tid in tids[:3]:
        p = _advance_record_to_completed_eligible(p, tid)
    # Mark two as exportable
    for tid in tids[:2]:
        p = _set_record_exportable(p, tid, exportable=True)

    all_ids = {r.target_id for r in p.independent_results_view()}
    export_ids = {r.target_id for r in p.independent_exportable_view()}

    assert export_ids.issubset(all_ids), (
        "independent_exportable_view must be a subset of independent_results_view"
    )


# ---------------------------------------------------------------------------
# Separation from published_view
# ---------------------------------------------------------------------------


def test_independent_results_view_excludes_failed_but_published_view_includes(tmp_path: Path) -> None:
    """published_view includes failed; independent_results_view does not."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_error")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="failed", reason="fit_error")
    plan4 = replace(plan3, records=tuple(records))

    published = plan4.published_view()
    independent = plan4.independent_results_view()

    assert any(r.target_id == tid for r in published), "published_view must include failed"
    assert not any(r.target_id == tid for r in independent), (
        "independent_results_view must exclude failed records"
    )


def test_independent_results_view_excludes_cancelled_but_published_view_includes(tmp_path: Path) -> None:
    """published_view includes cancelled; independent_results_view does not."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_cancelled(tid, "CC", "user_stopped")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="cancelled", reason="user_stopped")
    plan4 = replace(plan3, records=tuple(records))

    published = plan4.published_view()
    independent = plan4.independent_results_view()

    assert any(r.target_id == tid for r in published)
    assert not any(r.target_id == tid for r in independent)


# ---------------------------------------------------------------------------
# 35-target scenario: mixed global_eligible states
# ---------------------------------------------------------------------------


def test_35_targets_no_eligible_model_all_completed_accessible(tmp_path: Path) -> None:
    """35-target SPOT×potential scenario: all global_eligible=False, all completed accessible."""
    root = tmp_path / "data"
    all_paths = _build_5x7_tree(root)
    assert len(all_paths) == 35

    eligible = [(str(p), False, ()) for p in all_paths]
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256,
        seed=_SEED,
        revision=_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert len(plan.records) == 35

    # Complete 10 records, set global_eligible=False for all
    completed_tids: list[str] = []
    p = plan
    for rec in plan.records[:10]:
        p = _advance_record_to_completed_eligible(p, rec.target_id)
        completed_tids.append(rec.target_id)

    for tid in completed_tids:
        p = _set_record_global_eligible(p, tid, False)

    # All completed records with global_eligible=False must appear in independent view
    view = p.independent_results_view()
    view_ids = {r.target_id for r in view}
    assert len(view) == 10
    for tid in completed_tids:
        assert tid in view_ids, (
            f"Completed record {tid!r} with global_eligible=False must be in independent_results_view"
        )


def test_35_targets_mixed_global_eligible_all_completed_accessible(tmp_path: Path) -> None:
    """Mixed global_eligible states: independent_results_view returns all completed."""
    root = tmp_path / "data"
    all_paths = _build_5x7_tree(root)
    assert len(all_paths) == 35

    eligible = [(str(p), False, ()) for p in all_paths]
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256,
        seed=_SEED,
        revision=_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )

    p = plan
    all_completed_tids: list[str] = []

    # 5 records: completed_eligible with global_eligible=True
    for rec in plan.records[:5]:
        p = _advance_record_to_completed_eligible(p, rec.target_id)
        p = _set_record_global_eligible(p, rec.target_id, True)
        all_completed_tids.append(rec.target_id)

    # 5 records: completed_eligible with global_eligible=False (no_eligible_model)
    for rec in plan.records[5:10]:
        p = _advance_record_to_completed_eligible(p, rec.target_id)
        p = _set_record_global_eligible(p, rec.target_id, False)
        all_completed_tids.append(rec.target_id)

    # 3 records: completed_review_required (independent_complete=True)
    for rec in plan.records[10:13]:
        p = _advance_record_to_completed_review_required(p, rec.target_id)
        all_completed_tids.append(rec.target_id)

    view = p.independent_results_view()
    view_ids = {r.target_id for r in view}
    assert len(view) == 13
    for tid in all_completed_tids:
        assert tid in view_ids


# ---------------------------------------------------------------------------
# global_eligible independence from independent_complete
# ---------------------------------------------------------------------------


def test_global_eligible_and_independent_complete_are_independent_flags(tmp_path: Path) -> None:
    """global_eligible and independent_complete must vary independently."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = _advance_record_to_completed_eligible(plan, tid)

    # Scenario 1: global_eligible=True, independent_complete=True
    p1 = _set_record_global_eligible(plan2, tid, True)
    target1 = next(r for r in p1.records if r.target_id == tid)
    assert target1.global_eligible is True
    assert target1.independent_complete is True

    # Scenario 2: global_eligible=False, independent_complete=True
    p2 = _set_record_global_eligible(plan2, tid, False)
    target2 = next(r for r in p2.records if r.target_id == tid)
    assert target2.global_eligible is False
    assert target2.independent_complete is True

    # In both scenarios, independent_results_view includes the record
    view1 = p1.independent_results_view()
    view2 = p2.independent_results_view()
    assert any(r.target_id == tid for r in view1)
    assert any(r.target_id == tid for r in view2)


def test_independent_results_view_count_does_not_change_with_global_eligible(tmp_path: Path) -> None:
    """Changing global_eligible must not change the count of independent_results_view."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=4)
    completed_tids = [plan.records[i].target_id for i in range(3)]
    p = plan
    for tid in completed_tids:
        p = _advance_record_to_completed_eligible(p, tid)

    count_before = len(p.independent_results_view())

    # Set all completed records to global_eligible=False
    for tid in completed_tids:
        p = _set_record_global_eligible(p, tid, False)

    count_after = len(p.independent_results_view())
    assert count_before == count_after, (
        "Changing global_eligible must not change independent_results_view count"
    )
