"""P0 AC-6: per-record/band state tracking in FrozenBatchPlan.

Covers:
- Status vocabulary is exactly the six required values
- reason required for not_run, failed, cancelled, completed_review_required
- reason not required for running and completed_eligible
- BandLedgerEntry is frozen (immutable after creation)
- RecordLedgerEntry is frozen (immutable after creation)
- FrozenBatchPlan is frozen (immutable after creation)
- Transitions return new FrozenBatchPlan; original is byte-identical
- plan_id unchanged by transitions (immutable plan identity)
- Failure isolation: CC failure on one record leaves CN and other 34 records unchanged
- plan_id changes on seed, revision, settings_sha256, and source content edit
- plan_id unchanged on display-only preset change (quantitative_fingerprint invariant)
- source_manifest_sha256 != settings_sha256 (separate hash scopes)
- result_sha256 is None until explicitly set
- Gate-blocked records: all bands not_run with gate reason
- permitted_unconfirmed=False for gate-blocked records
- completed_review_required: independent_complete=True, exportable=False
- global_eligible=False: band statuses unchanged
- published_view excludes not_run and running; includes all four terminal statuses
- Terminal status cannot be overwritten by any transition
- record-level status tracked independently of per-band statuses
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from sers_core.batch_plan import (
    BandLedgerEntry,
    FrozenBatchPlan,
    RecordLedgerEntry,
    _REASON_REQUIRED,
    _TERMINAL,
    _ALL_STATUSES,
    freeze_batch_plan,
)
from sers_core.cpa_preset import P0CPAPreset
from dataclasses import replace

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)
_BANDS: tuple[str, ...] = ("CC", "CN")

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


def _simple_eligible(tmp_path: Path, count: int = 5) -> list[tuple[str, bool, tuple[str, ...]]]:
    """Return eligible_sources entries for `count` synthetic ASC files."""
    entries = []
    for i in range(count):
        p = tmp_path / f"eligible_{i}.asc"
        p.write_text(_asc_content("A", -0.1 * (i + 1)), encoding="utf-8")
        entries.append((str(p), False, ()))
    return entries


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
    """Helper that returns (plan, eligible_paths, not_run_paths)."""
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
            "unconfirmed_metadata_gate: unconfirmed fields "
            "['metal_group_path', 'reference_electrode'] require explicit permission "
            "('미확정 metadata를 유지한 기술적 스펙트럼 분석 허용') to proceed"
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


# ---------------------------------------------------------------------------
# Status vocabulary
# ---------------------------------------------------------------------------


def test_status_vocabulary_has_exactly_six_values() -> None:
    """BatchUnitStatus must have exactly the six required values."""
    expected = {
        "not_run", "running", "completed_eligible",
        "completed_review_required", "failed", "cancelled",
    }
    assert _ALL_STATUSES == expected


def test_reason_required_set_has_four_statuses() -> None:
    """reason must be required for exactly four statuses."""
    assert _REASON_REQUIRED == {
        "not_run", "failed", "cancelled", "completed_review_required"
    }


def test_terminal_set_has_four_statuses() -> None:
    """_TERMINAL must contain exactly four completion statuses."""
    assert _TERMINAL == {
        "completed_eligible", "completed_review_required", "failed", "cancelled"
    }


# ---------------------------------------------------------------------------
# BandLedgerEntry validation
# ---------------------------------------------------------------------------


def test_band_entry_reason_required_for_not_run() -> None:
    with pytest.raises(ValueError, match="reason"):
        BandLedgerEntry(band="CC", status="not_run")


def test_band_entry_reason_required_for_failed() -> None:
    with pytest.raises(ValueError, match="reason"):
        BandLedgerEntry(band="CC", status="failed")


def test_band_entry_reason_required_for_cancelled() -> None:
    with pytest.raises(ValueError, match="reason"):
        BandLedgerEntry(band="CC", status="cancelled")


def test_band_entry_reason_required_for_completed_review_required() -> None:
    with pytest.raises(ValueError, match="reason"):
        BandLedgerEntry(band="CC", status="completed_review_required")


def test_band_entry_reason_not_required_for_running() -> None:
    entry = BandLedgerEntry(band="CC", status="running")
    assert entry.reason is None


def test_band_entry_reason_not_required_for_completed_eligible() -> None:
    entry = BandLedgerEntry(band="CC", status="completed_eligible")
    assert entry.reason is None


def test_band_entry_empty_reason_rejected_for_not_run() -> None:
    with pytest.raises(ValueError):
        BandLedgerEntry(band="CC", status="not_run", reason="   ")


def test_band_entry_valid_entries_for_all_statuses() -> None:
    entries = [
        BandLedgerEntry(band="CC", status="not_run", reason="batch_not_started"),
        BandLedgerEntry(band="CC", status="running"),
        BandLedgerEntry(band="CC", status="completed_eligible"),
        BandLedgerEntry(band="CC", status="completed_review_required", reason="needs_analyst_review"),
        BandLedgerEntry(band="CC", status="failed", reason="fit_diverged"),
        BandLedgerEntry(band="CC", status="cancelled", reason="user_cancelled"),
    ]
    assert len(entries) == 6


def test_band_entry_is_frozen() -> None:
    entry = BandLedgerEntry(band="CC", status="running")
    with pytest.raises((AttributeError, TypeError)):
        entry.status = "failed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RecordLedgerEntry validation
# ---------------------------------------------------------------------------


def test_record_entry_reason_required_for_not_run(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    with pytest.raises(ValueError, match="reason"):
        RecordLedgerEntry(
            target_id="t0", source_path=str(p), source_sha256="a" * 64,
            status="not_run", reason=None,
            bands=(), permitted_unconfirmed=False,
            unconfirmed_fields=(), global_eligible=None,
            user_reviewed=False, exportable=False,
        )


def test_record_entry_independent_complete_for_completed_eligible(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="completed_eligible", reason=None,
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=True,
        user_reviewed=True, exportable=True,
    )
    assert r.independent_complete is True


def test_record_entry_independent_complete_for_completed_review_required(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="completed_review_required", reason="review_needed",
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=None,
        user_reviewed=False, exportable=False,
    )
    assert r.independent_complete is True


def test_record_entry_independent_complete_false_for_not_run(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="not_run", reason="batch_not_started",
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=None,
        user_reviewed=False, exportable=False,
    )
    assert r.independent_complete is False


def test_record_entry_is_frozen(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="running", reason=None,
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=None,
        user_reviewed=False, exportable=False,
    )
    with pytest.raises((AttributeError, TypeError)):
        r.status = "failed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# FrozenBatchPlan immutability
# ---------------------------------------------------------------------------


def test_frozen_batch_plan_is_frozen(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=1)
    with pytest.raises((AttributeError, TypeError)):
        plan.seed = 999  # type: ignore[misc]


def test_frozen_batch_plan_records_not_assignable(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=1)
    with pytest.raises((AttributeError, TypeError)):
        plan.records = ()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Plan structure and ID
# ---------------------------------------------------------------------------


def test_plan_has_correct_record_count(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=4, not_run_count=2)
    assert len(plan.records) == 6


def test_plan_id_is_64_hex_chars(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    assert isinstance(plan.plan_id, str)
    assert len(plan.plan_id) == 64
    assert all(c in "0123456789abcdef" for c in plan.plan_id)


def test_source_manifest_sha256_differs_from_settings_sha256(tmp_path: Path) -> None:
    """Source content hash and settings fingerprint must cover different things."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    assert plan.source_manifest_sha256 != plan.settings_sha256


def test_result_sha256_is_none_initially(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    assert plan.result_sha256 is None


def test_result_sha256_does_not_change_plan_id(tmp_path: Path) -> None:
    """Setting result_sha256 must not alter the plan identity."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan_with_result = replace(plan, result_sha256="b" * 64)
    assert plan_with_result.plan_id == plan.plan_id


# ---------------------------------------------------------------------------
# plan_id sensitivity
# ---------------------------------------------------------------------------


def test_plan_id_changes_on_seed_change(tmp_path: Path) -> None:
    (tmp_path / "s1").mkdir()
    (tmp_path / "s2").mkdir()
    p1, _, _ = _build_plan(tmp_path / "s1", eligible_count=2, seed=1)
    p2, _, _ = _build_plan(tmp_path / "s2", eligible_count=2, seed=2)
    # Different seed values drive the plan_id change
    assert p1.seed != p2.seed
    assert p1.plan_id != p2.plan_id


def test_plan_id_changes_on_revision_change(tmp_path: Path) -> None:
    eligible: list[tuple[str, bool, tuple[str, ...]]] = []
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible.append((str(p), False, ()))

    plan_v1 = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256, seed=_SEED,
        revision="v1", approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    plan_v2 = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256, seed=_SEED,
        revision="v2", approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert plan_v1.plan_id != plan_v2.plan_id


def test_plan_id_changes_on_settings_sha256_change(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible = [(str(p), False, ())]

    plan_a = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256="a" * 64, seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    plan_b = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256="b" * 64, seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    assert plan_a.plan_id != plan_b.plan_id


def test_plan_id_changes_on_source_content_edit(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible = [(str(p), False, ())]

    plan_before = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256, seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    p.write_text(_asc_content("A", -0.3), encoding="utf-8")  # content changed
    plan_after = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256, seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    assert plan_before.plan_id != plan_after.plan_id


def test_plan_id_unchanged_on_display_only_preset_change(tmp_path: Path) -> None:
    """Display-only preset changes must not alter plan_id (quantitative fingerprint invariant)."""
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible = [(str(p), False, ())]

    preset_default = P0CPAPreset()
    preset_wider_display = replace(preset_default, display_range_cm1=(1600.0, 2500.0))

    # Both presets must have the same quantitative fingerprint (AC5 contract)
    assert preset_default.quantitative_fingerprint() == preset_wider_display.quantitative_fingerprint()
    assert preset_default.is_display_only_change(preset_wider_display)

    plan_default = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=preset_default.quantitative_fingerprint(),
        seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    plan_wider = freeze_batch_plan(
        eligible_sources=eligible, not_run_sources=[],
        settings_sha256=preset_wider_display.quantitative_fingerprint(),
        seed=_SEED, revision=_REVISION,
        approvals=_DEFAULT_APPROVALS, unconfirmed_analysis_permitted=True,
    )
    assert plan_default.plan_id == plan_wider.plan_id, (
        "Display-only preset change must not alter plan_id"
    )


# ---------------------------------------------------------------------------
# Gate-blocked records
# ---------------------------------------------------------------------------

_GATE_REASON = (
    "unconfirmed_metadata_gate: unconfirmed fields "
    "['metal_group_path', 'reference_electrode'] require explicit permission "
    "('미확정 metadata를 유지한 기술적 스펙트럼 분석 허용') to proceed"
)


def test_gate_blocked_records_have_not_run_status(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=0, not_run_count=3)
    for r in plan.records:
        assert r.status == "not_run"


def test_gate_blocked_records_all_bands_not_run(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=0, not_run_count=2)
    for r in plan.records:
        for b in r.bands:
            assert b.status == "not_run"
            assert b.reason and "unconfirmed_metadata_gate:" in b.reason


def test_gate_blocked_records_permitted_unconfirmed_false(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=0, not_run_count=3)
    for r in plan.records:
        assert r.permitted_unconfirmed is False


def test_gate_blocked_records_reason_starts_with_gate_prefix(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=0, not_run_count=2)
    for r in plan.records:
        assert r.reason is not None
        assert r.reason.startswith("unconfirmed_metadata_gate:")
        for b in r.bands:
            assert b.reason is not None
            assert b.reason.startswith("unconfirmed_metadata_gate:")


# ---------------------------------------------------------------------------
# CN staged approval reason
# ---------------------------------------------------------------------------


def test_eligible_records_cn_band_has_staged_approval_reason(tmp_path: Path) -> None:
    """CN bands on eligible records must start not_run with cn_staged_approval_required."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    for r in plan.records:
        if r.reason and r.reason.startswith("unconfirmed_metadata_gate:"):
            continue  # gate-blocked records use gate reason for all bands
        cn_band = next((b for b in r.bands if b.band == "CN"), None)
        if cn_band is not None:
            assert cn_band.status == "not_run"
            assert cn_band.reason == "cn_staged_approval_required", (
                f"CN band must start not_run with cn_staged_approval_required; "
                f"got {cn_band.reason!r}"
            )


def test_eligible_records_cc_band_has_batch_not_started_reason(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    for r in plan.records:
        if r.reason and r.reason.startswith("unconfirmed_metadata_gate:"):
            continue
        cc_band = next((b for b in r.bands if b.band == "CC"), None)
        if cc_band is not None:
            assert cc_band.status == "not_run"
            assert cc_band.reason == "batch_not_started"


# ---------------------------------------------------------------------------
# Transition: mark_running
# ---------------------------------------------------------------------------


def test_mark_running_changes_only_target_band(tmp_path: Path) -> None:
    plan, eligible_paths, _ = _build_plan(tmp_path, eligible_count=3)
    target_id = plan.records[-1].target_id  # last eligible record
    plan2 = plan.mark_running(target_id, "CC")

    # Only the target band changed
    target_rec = next(r for r in plan2.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "running"

    # Other records unchanged
    for r in plan2.records:
        if r.target_id == target_id:
            continue
        orig = next(x for x in plan.records if x.target_id == r.target_id)
        assert r == orig


def test_mark_running_returns_new_plan(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    assert plan2 is not plan


def test_mark_running_original_unchanged(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    original_records = plan.records
    plan.mark_running(target_id, "CC")
    assert plan.records == original_records


def test_plan_id_unchanged_by_mark_running(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    assert plan2.plan_id == plan.plan_id


# ---------------------------------------------------------------------------
# Transition: mark_completed_eligible
# ---------------------------------------------------------------------------


def test_mark_completed_eligible_changes_only_target_band(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    target_id = plan.records[1].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_completed_eligible(target_id, "CC")

    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "completed_eligible"

    for r in plan3.records:
        if r.target_id == target_id:
            continue
        orig = next(x for x in plan.records if x.target_id == r.target_id)
        assert r == orig


def test_mark_completed_eligible_reason_is_none(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_completed_eligible(target_id, "CC")
    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.reason is None


# ---------------------------------------------------------------------------
# Transition: mark_failed
# ---------------------------------------------------------------------------


def test_mark_failed_changes_only_target_band(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_failed(target_id, "CC", "fit_diverged")

    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "failed"
    assert cc_band.reason == "fit_diverged"


def test_mark_failed_leaves_cn_of_same_record_unchanged(tmp_path: Path) -> None:
    """CC failure must not affect CN band on the same record."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    target_id = plan.records[0].target_id

    cn_before = next(b for b in plan.records[0].bands if b.band == "CN")

    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_failed(target_id, "CC", "fit_error")

    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cn_after = next(b for b in target_rec.bands if b.band == "CN")
    assert cn_after == cn_before, (
        "CC failure must leave CN band byte-identical"
    )


def test_mark_failed_on_one_record_leaves_others_unchanged(tmp_path: Path) -> None:
    """CC failure on one record must leave all 34 other records byte-identical (35-target scenario)."""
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

    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_failed(target_id, "CC", "fit_diverged: residual too large")

    # Check the failed band
    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "failed"

    # Check CN of same record is untouched
    cn_band = next(b for b in target_rec.bands if b.band == "CN")
    orig_cn = next(b for b in plan.records[0].bands if b.band == "CN")
    assert cn_band == orig_cn

    # Check all other 34 records are byte-identical
    other_records_before = {r.target_id: r for r in plan.records if r.target_id != target_id}
    other_records_after = {r.target_id: r for r in plan3.records if r.target_id != target_id}
    for tid, orig in other_records_before.items():
        assert other_records_after[tid] == orig, (
            f"Record {tid!r} must be byte-identical after failing a different record"
        )


# ---------------------------------------------------------------------------
# Transition: mark_completed_review_required
# ---------------------------------------------------------------------------


def test_mark_completed_review_required_sets_status_and_reason(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_completed_review_required(target_id, "CC", "residual_exceeds_threshold")

    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "completed_review_required"
    assert cc_band.reason == "residual_exceeds_threshold"


# ---------------------------------------------------------------------------
# Transition: mark_cancelled
# ---------------------------------------------------------------------------


def test_mark_cancelled_sets_status_and_reason(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    target_id = plan.records[0].target_id
    plan2 = plan.mark_running(target_id, "CC")
    plan3 = plan2.mark_cancelled(target_id, "CC", "user_cancelled_batch")

    target_rec = next(r for r in plan3.records if r.target_id == target_id)
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "cancelled"
    assert cc_band.reason == "user_cancelled_batch"


# ---------------------------------------------------------------------------
# Terminal status: cannot be overwritten
# ---------------------------------------------------------------------------


def test_terminal_status_completed_eligible_cannot_be_overwritten(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_completed_eligible(tid, "CC")
    with pytest.raises(ValueError, match="terminal"):
        plan3.mark_failed(tid, "CC", "late_failure")


def test_terminal_status_failed_cannot_be_overwritten(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_error")
    with pytest.raises(ValueError, match="terminal"):
        plan3.mark_completed_eligible(tid, "CC")


def test_terminal_status_cancelled_cannot_be_overwritten(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_cancelled(tid, "CC", "user_stopped")
    with pytest.raises(ValueError, match="terminal"):
        plan3.mark_running(tid, "CC")


def test_terminal_status_completed_review_required_cannot_be_overwritten(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_completed_review_required(tid, "CC", "review_needed")
    with pytest.raises(ValueError, match="terminal"):
        plan3.mark_cancelled(tid, "CC", "too_late")


# ---------------------------------------------------------------------------
# published_view
# ---------------------------------------------------------------------------


def test_published_view_excludes_not_run(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    view = plan.published_view()
    assert all(r.status != "not_run" for r in view)
    # All records start as not_run → view is empty
    assert len(view) == 0


def test_published_view_excludes_running(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    # Record status is still not_run (only the band changed); view still empty
    view = plan2.published_view()
    for r in view:
        assert r.status != "running"


def test_published_view_includes_failed(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    # Directly fail the CC band; we also need the record-level status to be terminal
    # We set band to failed, then manually update record status for the view test
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_error")

    # published_view checks record.status, not band status
    # Record status is still "not_run" (not updated by band-level transition)
    # To test published_view with a terminal record, we use replace()
    records = list(plan3.records)
    target_idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[target_idx] = replace(records[target_idx], status="failed", reason="fit_error")
    plan4 = replace(plan3, records=tuple(records))

    view = plan4.published_view()
    assert any(r.target_id == tid for r in view)
    assert any(r.status == "failed" for r in view)


def test_published_view_includes_all_four_terminal_statuses(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=4)

    # Manually set record statuses to each terminal status using replace
    records = list(plan.records)
    statuses = [
        ("completed_eligible", None),
        ("completed_review_required", "analyst_review"),
        ("failed", "fit_error"),
        ("cancelled", "user_cancelled"),
    ]
    new_records = []
    for i, r in enumerate(records):
        status, reason = statuses[i]
        new_records.append(replace(r, status=status, reason=reason))  # type: ignore[arg-type]
    plan2 = replace(plan, records=tuple(new_records))

    view = plan2.published_view()
    assert len(view) == 4
    view_statuses = {r.status for r in view}
    assert view_statuses == {
        "completed_eligible", "completed_review_required", "failed", "cancelled"
    }


# ---------------------------------------------------------------------------
# global_eligible is independent of status
# ---------------------------------------------------------------------------


def test_global_eligible_false_does_not_change_band_statuses(tmp_path: Path) -> None:
    """Setting global_eligible=False must not affect any band status."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_completed_eligible(tid, "CC")

    # Set global_eligible=False on the target record
    records = list(plan3.records)
    target_idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[target_idx] = replace(records[target_idx], global_eligible=False)
    plan4 = replace(plan3, records=tuple(records))

    target_rec = next(r for r in plan4.records if r.target_id == tid)
    assert target_rec.global_eligible is False
    # Band statuses unchanged
    cc_band = next(b for b in target_rec.bands if b.band == "CC")
    assert cc_band.status == "completed_eligible"
    cn_band = next(b for b in target_rec.bands if b.band == "CN")
    assert cn_band.status == "not_run"


# ---------------------------------------------------------------------------
# completed_review_required: independent_complete=True, exportable=False
# ---------------------------------------------------------------------------


def test_completed_review_required_has_independent_complete_true(tmp_path: Path) -> None:
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="completed_review_required", reason="residual_high",
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=None,
        user_reviewed=False, exportable=False,
    )
    assert r.independent_complete is True
    assert r.exportable is False


def test_completed_review_required_exportable_is_separate_flag(tmp_path: Path) -> None:
    """exportable can be set independently of completed_review_required status."""
    p = tmp_path / "a.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    r = RecordLedgerEntry(
        target_id="t0", source_path=str(p), source_sha256="a" * 64,
        status="completed_review_required", reason="residual_high",
        bands=(), permitted_unconfirmed=False,
        unconfirmed_fields=(), global_eligible=None,
        user_reviewed=True, exportable=True,
    )
    assert r.independent_complete is True
    assert r.exportable is True  # independently settable


# ---------------------------------------------------------------------------
# Unrelated records and bands continue after failure
# ---------------------------------------------------------------------------


def test_unrelated_records_continue_after_band_failure(tmp_path: Path) -> None:
    """After one band fails on one record, unrelated records remain not_run (runnable)."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=5)
    fail_tid = plan.records[2].target_id

    plan2 = plan.mark_running(fail_tid, "CC")
    plan3 = plan2.mark_failed(fail_tid, "CC", "numerical_failure")

    # Other records should still be not_run (ready to run)
    for r in plan3.records:
        if r.target_id == fail_tid:
            continue
        # These records were never touched; they should match the original exactly
        orig = next(x for x in plan.records if x.target_id == r.target_id)
        assert r == orig, f"Record {r.target_id!r} must be unaffected by another record's failure"


def test_cn_band_continues_after_cc_band_failure(tmp_path: Path) -> None:
    """CN band must be runnable (not_run) even after CC fails on the same record."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[1].target_id

    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "model_diverged")

    target = next(r for r in plan3.records if r.target_id == tid)
    cn_band = next(b for b in target.bands if b.band == "CN")
    # CN is still not_run — failure isolation means CN can still proceed
    assert cn_band.status == "not_run"
    assert cn_band.reason == "cn_staged_approval_required"
