"""P0 AC-4: unconfirmed metadata gate for batch computation.

Covers:
- Targets with unconfirmed metal_group_path or reference_electrode are excluded
  from batch computation when the explicit permission is not granted
- Unselected targets appear in BatchGateResult.not_run with a non-empty reason
- Targets are included when permit_unconfirmed_analysis=True
- The not_run reason names the blocking fields and the permission label
- Permission does not modify record metadata: unconfirmed_fields stays unchanged
- reference_electrode stays None after permission is granted
- Metal groups remain separate; the gate never enables metal comparison
- Fully confirmed targets (empty unconfirmed_fields) are always eligible
- Mixed batch: confirmed targets pass regardless; unconfirmed targets gate correctly
- Full 5x7 batch (35 targets): all excluded without permission, all eligible with
- Partition invariant: every input record appears in exactly one partition
- BatchGateEntry.permitted_unconfirmed=True only for records that needed permission
- unconfirmed_fields_at_gate snapshot matches the record's live unconfirmed_fields
- Calling without the keyword argument raises TypeError (opt-in contract)
- The UNCONFIRMED_ANALYSIS_PERMISSION_LABEL constant matches the exact Korean label
- Approval and run-blocked state are unaffected by the gate call
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sers_core.io import (
    UNCONFIRMED_ANALYSIS_PERMISSION_LABEL,
    AdmissionResult,
    BatchGateEntry,
    BatchGateResult,
    filter_batch_for_computation,
    load_spectral_data,
    load_spectral_record,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)

assert len(_SPOTS) == 5
assert len(_VOLTAGES) == 7

_REQUIRED_UNCONFIRMED = {"metal_group_path", "reference_electrode"}
_PERMISSION_LABEL = "미확정 metadata를 유지한 기술적 스펙트럼 분석 허용"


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
    return f"{v:+.1f}V".replace("+", "").replace("-", "-")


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


def _single_record(tmp_path: Path, spot: str = "A", voltage: float = -0.2) -> Any:
    """Create and load a single spectral record with standard unconfirmed metadata."""
    spot_dir = tmp_path / f"SPOT{spot}"
    spot_dir.mkdir(parents=True, exist_ok=True)
    asc = spot_dir / f"sample_{_voltage_token(voltage)}.asc"
    asc.write_text(_asc_content(spot, voltage), encoding="utf-8")
    return load_spectral_record(str(asc))


def _confirmed_record(tmp_path: Path, spot: str = "A", voltage: float = -0.3) -> Any:
    """Build a record and manually clear unconfirmed_fields to simulate a confirmed target."""
    spot_dir = tmp_path / f"SPOT{spot}"
    spot_dir.mkdir(parents=True, exist_ok=True)
    asc = spot_dir / f"confirmed_{_voltage_token(voltage)}.asc"
    asc.write_text(_asc_content(spot, voltage), encoding="utf-8")
    record = load_spectral_record(str(asc))
    # Simulate user-confirmed state: clear unconfirmed_fields
    record.metadata["unconfirmed_fields"] = []
    return record


# ---------------------------------------------------------------------------
# Tests: permission label
# ---------------------------------------------------------------------------


def test_permission_label_exact_korean_string() -> None:
    """The exported constant must match the exact Korean permission label."""
    assert UNCONFIRMED_ANALYSIS_PERMISSION_LABEL == _PERMISSION_LABEL, (
        "UNCONFIRMED_ANALYSIS_PERMISSION_LABEL must match the exact Korean string; "
        f"got: {UNCONFIRMED_ANALYSIS_PERMISSION_LABEL!r}"
    )


# ---------------------------------------------------------------------------
# Tests: opt-in contract (keyword-only, no default)
# ---------------------------------------------------------------------------


def test_filter_batch_requires_keyword_argument(tmp_path: Path) -> None:
    """filter_batch_for_computation must raise TypeError when called without keyword."""
    record = _single_record(tmp_path)
    with pytest.raises(TypeError):
        filter_batch_for_computation([record], True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Tests: basic gate behavior
# ---------------------------------------------------------------------------


def test_unconfirmed_target_excluded_without_permission(tmp_path: Path) -> None:
    """A target with unconfirmed metal or reference electrode must be in not_run."""
    record = _single_record(tmp_path)
    assert set(record.metadata.get("unconfirmed_fields", [])) >= _REQUIRED_UNCONFIRMED

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    assert len(result.eligible) == 0, "Unconfirmed target must not be eligible without permission"
    assert len(result.not_run) == 1, "Unconfirmed target must be in not_run without permission"


def test_unconfirmed_target_included_with_permission(tmp_path: Path) -> None:
    """A target with unconfirmed fields must be eligible when permission is granted."""
    record = _single_record(tmp_path)
    assert set(record.metadata.get("unconfirmed_fields", [])) >= _REQUIRED_UNCONFIRMED

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    assert len(result.eligible) == 1, "Unconfirmed target must be eligible with permission"
    assert len(result.not_run) == 0


def test_confirmed_target_always_eligible_without_permission(tmp_path: Path) -> None:
    """A target with no unconfirmed gate fields is always eligible."""
    record = _confirmed_record(tmp_path)
    assert not set(record.metadata.get("unconfirmed_fields", [])) & _REQUIRED_UNCONFIRMED

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    assert len(result.eligible) == 1, "Confirmed target must be eligible even without permission"
    assert len(result.not_run) == 0


def test_confirmed_target_always_eligible_with_permission(tmp_path: Path) -> None:
    """A target with confirmed fields stays eligible when permission is also granted."""
    record = _confirmed_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    assert len(result.eligible) == 1
    entry = result.eligible[0]
    assert not entry.permitted_unconfirmed, (
        "permitted_unconfirmed must be False for a target that passed without needing permission"
    )


# ---------------------------------------------------------------------------
# Tests: not_run reason
# ---------------------------------------------------------------------------


def test_not_run_reason_is_nonempty(tmp_path: Path) -> None:
    """Every not_run entry must carry a non-empty reason string."""
    record = _single_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    for _, reason in result.not_run:
        assert reason and reason.strip(), f"not_run reason must not be empty; got {reason!r}"


def test_not_run_reason_mentions_gate_prefix(tmp_path: Path) -> None:
    """The not_run reason must start with 'unconfirmed_metadata_gate:'."""
    record = _single_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    _, reason = result.not_run[0]
    assert reason.startswith("unconfirmed_metadata_gate:"), (
        f"Reason must start with 'unconfirmed_metadata_gate:'; got: {reason!r}"
    )


def test_not_run_reason_names_blocking_fields(tmp_path: Path) -> None:
    """The not_run reason must name the specific blocking unconfirmed fields."""
    record = _single_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    _, reason = result.not_run[0]
    assert "metal_group_path" in reason or "reference_electrode" in reason, (
        f"Reason must name at least one blocking field; got: {reason!r}"
    )


def test_not_run_reason_references_permission_label(tmp_path: Path) -> None:
    """The not_run reason must include the exact permission label."""
    record = _single_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    _, reason = result.not_run[0]
    assert _PERMISSION_LABEL in reason, (
        f"Reason must include the exact permission label; got: {reason!r}"
    )


# ---------------------------------------------------------------------------
# Tests: metadata immutability after permission
# ---------------------------------------------------------------------------


def test_permission_does_not_modify_unconfirmed_fields(tmp_path: Path) -> None:
    """Granting permission must not remove fields from unconfirmed_fields."""
    record = _single_record(tmp_path)
    before = list(record.metadata["unconfirmed_fields"])

    filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    assert record.metadata["unconfirmed_fields"] == before, (
        "filter_batch_for_computation must not mutate unconfirmed_fields"
    )


def test_permission_does_not_change_reference_electrode(tmp_path: Path) -> None:
    """reference_electrode must remain None after permission is granted."""
    record = _single_record(tmp_path)
    assert record.metadata.get("reference_electrode") is None

    filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    assert record.metadata.get("reference_electrode") is None, (
        "filter_batch_for_computation must not set reference_electrode; it must stay None"
    )


def test_unconfirmed_fields_at_gate_matches_live_fields(tmp_path: Path) -> None:
    """BatchGateEntry.unconfirmed_fields_at_gate must equal the live record fields."""
    record = _single_record(tmp_path)
    live_unconfirmed = tuple(record.metadata.get("unconfirmed_fields") or [])

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    entry = result.eligible[0]
    assert entry.unconfirmed_fields_at_gate == live_unconfirmed, (
        "unconfirmed_fields_at_gate must snapshot the live unconfirmed_fields exactly"
    )


def test_permitted_unconfirmed_flag_set_for_gate_passed_records(tmp_path: Path) -> None:
    """BatchGateEntry.permitted_unconfirmed must be True when permission was needed."""
    record = _single_record(tmp_path)
    assert set(record.metadata.get("unconfirmed_fields", [])) >= _REQUIRED_UNCONFIRMED

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    entry = result.eligible[0]
    assert entry.permitted_unconfirmed is True, (
        "permitted_unconfirmed must be True for a target that needed the permission"
    )


# ---------------------------------------------------------------------------
# Tests: metal comparison not enabled
# ---------------------------------------------------------------------------


def test_permission_does_not_pool_metal_groups(tmp_path: Path) -> None:
    """Granting permission never merges Au and Ag into a single group."""
    from sers_core.workspace_ux import metal_groups

    au_dir = tmp_path / "Au" / "SPOTA"
    ag_dir = tmp_path / "Ag" / "SPOTB"
    au_dir.mkdir(parents=True)
    ag_dir.mkdir(parents=True)

    au_asc = au_dir / "sample_-0.2V.asc"
    ag_asc = ag_dir / "sample_-0.3V.asc"
    au_asc.write_text(_asc_content("A", -0.2), encoding="utf-8")
    ag_asc.write_text(_asc_content("B", -0.3), encoding="utf-8")

    au_record = load_spectral_record(str(au_asc))
    ag_record = load_spectral_record(str(ag_asc))

    result = filter_batch_for_computation(
        [au_record, ag_record], permit_unconfirmed_analysis=True
    )
    assert len(result.eligible) == 2

    eligible_records = [entry.record for entry in result.eligible]
    groups = metal_groups(eligible_records)

    metals = {g["metal"] for g in groups}
    assert "Au" in metals and "Ag" in metals, "Au and Ag must remain separate groups"
    assert len(groups) == 2, (
        f"Granting permission must not enable metal pooling; got groups: {groups}"
    )


# ---------------------------------------------------------------------------
# Tests: approval / run-blocked state unchanged
# ---------------------------------------------------------------------------


def test_gate_does_not_affect_workflow_approval_state(tmp_path: Path) -> None:
    """The gate call must not change SessionWorkflow potential_approved state."""
    from sers_core.session_workflow import SessionWorkflow

    _build_5x7_tree(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path), 2000.0, 2300.0, baseline="endpoint")
        admission = workflow.load_native_records()
        records = list(admission.records)

        approved_before = workflow.potential_approved

        filter_batch_for_computation(records, permit_unconfirmed_analysis=True)

        approved_after = workflow.potential_approved
        assert approved_before == approved_after, (
            "filter_batch_for_computation must not alter workflow.potential_approved"
        )
    finally:
        workflow.close()


def test_gate_does_not_affect_run_blocked_reason(tmp_path: Path) -> None:
    """The gate call must not change workspace_ux.run_blocked_reason output."""
    from sers_core.session_workflow import SessionWorkflow
    from sers_core.workspace_ux import run_blocked_reason

    _build_5x7_tree(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path), 2000.0, 2300.0, baseline="endpoint")
        admission = workflow.load_native_records()
        records = list(admission.records)

        blocked_before = run_blocked_reason(
            busy=False,
            form_blocked=False,
            review=workflow.potential_review,
            settings=workflow.potential_settings,
            approved=workflow.potential_approved,
        )

        filter_batch_for_computation(records, permit_unconfirmed_analysis=True)

        blocked_after = run_blocked_reason(
            busy=False,
            form_blocked=False,
            review=workflow.potential_review,
            settings=workflow.potential_settings,
            approved=workflow.potential_approved,
        )
        assert blocked_before == blocked_after, (
            "filter_batch_for_computation must not change run_blocked_reason; "
            "it does not substitute any approval"
        )
    finally:
        workflow.close()


# ---------------------------------------------------------------------------
# Tests: partition invariant
# ---------------------------------------------------------------------------


def test_partition_invariant_single_unconfirmed(tmp_path: Path) -> None:
    """eligible + not_run must together contain every input record exactly once."""
    record = _single_record(tmp_path)

    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    eligible_ids = {id(e.record) for e in result.eligible}
    not_run_ids = {id(r) for r, _ in result.not_run}
    input_ids = {id(record)}
    assert eligible_ids | not_run_ids == input_ids
    assert not eligible_ids & not_run_ids


def test_partition_invariant_multiple_mixed(tmp_path: Path) -> None:
    """Every record must appear in exactly one partition for a mixed batch."""
    records = []
    for i, spot in enumerate(_SPOTS[:3]):
        sub = tmp_path / f"sub_{i}"
        sub.mkdir()
        records.append(_single_record(sub, spot=spot, voltage=-0.1 * (i + 1)))

    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=False)

    eligible_ids = {id(e.record) for e in result.eligible}
    not_run_ids = {id(r) for r, _ in result.not_run}
    input_ids = {id(r) for r in records}
    assert eligible_ids | not_run_ids == input_ids
    assert not eligible_ids & not_run_ids


# ---------------------------------------------------------------------------
# Tests: mixed batch (some confirmed, some unconfirmed)
# ---------------------------------------------------------------------------


def test_mixed_batch_confirmed_pass_unconfirmed_blocked(tmp_path: Path) -> None:
    """In a mixed batch, confirmed targets pass; unconfirmed targets are blocked."""
    confirmed_dir = tmp_path / "confirmed"
    unconfirmed_dir = tmp_path / "unconfirmed"
    confirmed_dir.mkdir()
    unconfirmed_dir.mkdir()

    # 5 confirmed records (cleared unconfirmed_fields)
    confirmed_records = [
        _confirmed_record(confirmed_dir / f"c{i}", spot=spot, voltage=-0.1 * (i + 1))
        for i, spot in enumerate(_SPOTS)
    ]
    # 3 unconfirmed records
    unconfirmed_records = [
        _single_record(unconfirmed_dir / f"u{i}", spot=spot, voltage=-0.2 * (i + 1))
        for i, spot in enumerate(_SPOTS[:3])
    ]

    all_records = confirmed_records + unconfirmed_records
    result = filter_batch_for_computation(all_records, permit_unconfirmed_analysis=False)

    eligible_records = [e.record for e in result.eligible]
    not_run_records = [r for r, _ in result.not_run]

    assert set(id(r) for r in eligible_records) == set(id(r) for r in confirmed_records), (
        "Exactly the confirmed records must be eligible when permission is not granted"
    )
    assert set(id(r) for r in not_run_records) == set(id(r) for r in unconfirmed_records), (
        "Exactly the unconfirmed records must be in not_run"
    )


def test_mixed_batch_all_eligible_with_permission(tmp_path: Path) -> None:
    """With permission, all records (confirmed and unconfirmed) are eligible."""
    confirmed_dir = tmp_path / "confirmed"
    unconfirmed_dir = tmp_path / "unconfirmed"
    confirmed_dir.mkdir()
    unconfirmed_dir.mkdir()

    confirmed_records = [
        _confirmed_record(confirmed_dir / f"c{i}", spot=spot, voltage=-0.1 * (i + 1))
        for i, spot in enumerate(_SPOTS[:2])
    ]
    unconfirmed_records = [
        _single_record(unconfirmed_dir / f"u{i}", spot=spot, voltage=-0.2 * (i + 1))
        for i, spot in enumerate(_SPOTS[:3])
    ]

    all_records = confirmed_records + unconfirmed_records
    result = filter_batch_for_computation(all_records, permit_unconfirmed_analysis=True)

    assert len(result.eligible) == len(all_records)
    assert len(result.not_run) == 0


# ---------------------------------------------------------------------------
# Tests: full 5x7 batch
# ---------------------------------------------------------------------------


def test_batch_35_all_excluded_without_permission(tmp_path: Path) -> None:
    """All 35 targets in a 5x7 batch must be in not_run when permission is not granted."""
    _build_5x7_tree(tmp_path)
    admission = load_spectral_data(str(tmp_path))
    assert len(admission.loaded) == 35

    records = list(admission.records)
    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=False)

    assert len(result.eligible) == 0, (
        "All 35 unconfirmed targets must be excluded without permission"
    )
    assert len(result.not_run) == 35, (
        "All 35 targets must be in not_run without permission"
    )


def test_batch_35_all_eligible_with_permission(tmp_path: Path) -> None:
    """All 35 targets in a 5x7 batch must be eligible when permission is granted."""
    _build_5x7_tree(tmp_path)
    admission = load_spectral_data(str(tmp_path))
    assert len(admission.loaded) == 35

    records = list(admission.records)
    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=True)

    assert len(result.eligible) == 35, (
        "All 35 targets must be eligible with permission"
    )
    assert len(result.not_run) == 0


def test_batch_35_metadata_unconfirmed_after_permission(tmp_path: Path) -> None:
    """After permission, all 35 targets must still carry their original unconfirmed_fields."""
    _build_5x7_tree(tmp_path)
    admission = load_spectral_data(str(tmp_path))
    records = list(admission.records)

    before = {
        r.filepath: list(r.metadata.get("unconfirmed_fields") or [])
        for r in records
    }

    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=True)

    for entry in result.eligible:
        rec = entry.record
        after = list(rec.metadata.get("unconfirmed_fields") or [])
        assert after == before[rec.filepath], (
            f"{rec.filepath}: unconfirmed_fields must be unchanged after permission; "
            f"before={before[rec.filepath]!r}, after={after!r}"
        )


def test_batch_35_permitted_unconfirmed_flags(tmp_path: Path) -> None:
    """All 35 eligible entries must have permitted_unconfirmed=True when granted."""
    _build_5x7_tree(tmp_path)
    admission = load_spectral_data(str(tmp_path))
    records = list(admission.records)

    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=True)

    for entry in result.eligible:
        assert entry.permitted_unconfirmed is True, (
            f"{entry.record.filepath}: permitted_unconfirmed must be True "
            f"since all targets have unconfirmed gate fields"
        )


def test_batch_35_not_run_reasons_nonempty(tmp_path: Path) -> None:
    """Every not_run entry in a full batch must have a non-empty reason."""
    _build_5x7_tree(tmp_path)
    admission = load_spectral_data(str(tmp_path))
    records = list(admission.records)

    result = filter_batch_for_computation(records, permit_unconfirmed_analysis=False)

    for record, reason in result.not_run:
        assert reason and reason.strip(), (
            f"{record.filepath}: not_run reason must not be empty"
        )


# ---------------------------------------------------------------------------
# Tests: BatchGateResult type contract
# ---------------------------------------------------------------------------


def test_batch_gate_result_is_frozen_dataclass(tmp_path: Path) -> None:
    """BatchGateResult must be a frozen dataclass (immutable after creation)."""
    record = _single_record(tmp_path)
    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=False)

    assert isinstance(result, BatchGateResult)
    with pytest.raises((AttributeError, TypeError)):
        result.eligible = ()  # type: ignore[misc]


def test_batch_gate_entry_is_frozen_dataclass(tmp_path: Path) -> None:
    """BatchGateEntry must be a frozen dataclass (immutable after creation)."""
    record = _single_record(tmp_path)
    result = filter_batch_for_computation([record], permit_unconfirmed_analysis=True)

    entry = result.eligible[0]
    assert isinstance(entry, BatchGateEntry)
    with pytest.raises((AttributeError, TypeError)):
        entry.permitted_unconfirmed = False  # type: ignore[misc]


def test_empty_records_returns_empty_result() -> None:
    """An empty input produces an empty BatchGateResult without error."""
    result = filter_batch_for_computation([], permit_unconfirmed_analysis=False)

    assert result.eligible == ()
    assert result.not_run == ()
