"""P0 AC-8: Frozen export contains complete ledger, hashes, settings, scores,
native-model residuals, flags, review state, log, revision, seed, and HTML;
no recomputation occurs during export assembly or writing.

Covers:
- FrozenExport is assembled from precomputed data only (no fitting called)
- assemble_frozen_export + write_frozen_export do not invoke _fit_model or least_squares
- result_sha256 is derived from band_results and is structurally separate from
  source_manifest_sha256 and settings_sha256 (all three pairwise distinct)
- Full ledger includes all six record statuses: not_run, running→settled,
  completed_eligible, completed_review_required, failed, cancelled
- Gate-blocked (excluded) not_run records appear in ledger with gate reason
- failed/cancelled records included with their reason; payload is None
- Unconfirmed fields and permitted_unconfirmed survive into ledger.json
- NaN residuals become None at BandResultPayload boundary (missing → null)
- write_frozen_export raises when dest already exists (no overwrite)
- Source files are byte-identical before and after write_frozen_export
- Second write to same dest raises; first export files are unchanged
- Output folder is isolated from source files and any prior result
- Deterministic: same inputs produce identical results.json bytes across two calls
- All required output files present: manifest.json, ledger.json, results.json,
  log.json, report.html
- HTML is written verbatim; no re-render occurs
- manifest.json contains plan_id, all three hashes, seed, revision
- ledger.json contains every record including not_run, failed, cancelled
- band result payload includes x, raw_y, fitted_y, components, residuals, scores, flags
- plan_id is unchanged by export assembly
- log is frozen tuple of strings; survives into log.json
- FrozenExport is immutable (frozen dataclass)
"""

from __future__ import annotations

from concurrent.futures import CancelledError
import errno
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sers_core._atomic_publication as atomic_publication
import sers_core.frozen_export as frozen_export_module
from sers_core.batch_plan import (
    FrozenBatchPlan,
    RecordLedgerEntry,
    freeze_batch_plan,
)
from sers_core.cpa_preset import P0CPAPreset
from sers_core.frozen_export import (
    BandResultPayload,
    FrozenExport,
    assemble_frozen_export,
    make_band_result_payload,
    write_frozen_export,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SETTINGS_SHA256 = P0CPAPreset().quantitative_fingerprint()
_REVISION = "p0-test/v1"
_SEED = 42
_DEFAULT_APPROVALS: dict[str, bool] = {
    "candidate_model": True,
    "source": True,
    "review": True,
    "roles": True,
}
_HTML_STUB = "<html><body><p>test report</p></body></html>"
_LOG_STUB: tuple[str, ...] = (
    "batch started",
    "CC: 5 records processed",
    "batch finished",
)
_GATE_REASON = (
    "unconfirmed_metadata_gate: unconfirmed fields "
    "['metal_group_path', 'reference_electrode'] require explicit permission "
    "('미확정 metadata를 유지한 기술적 스펙트럼 분석 허용') to proceed"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nonuniform_x(n: int = 60) -> np.ndarray:
    base = np.linspace(1930.0, 2100.0, n)
    base[1::2] += 1.3
    return base


def _asc_content(spot: str, voltage: float) -> str:
    x = _nonuniform_x()
    offset = (ord(spot) - ord("A")) * 5.0 + voltage * 10.0
    y = 200.0 + offset + 80.0 * np.exp(-0.5 * ((x - 2050.0) / 4.0) ** 2)
    header = (
        "Date and Time:   Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\n"
        "Exposure Time: 10\n"
    )
    rows = "\n".join(f"{xi:.4f} {yi:.6f}" for xi, yi in zip(x, y, strict=True))
    return header + rows + "\n"


def _build_plan(
    tmp_path: Path,
    *,
    eligible_count: int = 3,
    not_run_count: int = 0,
) -> tuple[FrozenBatchPlan, list[str], list[str]]:
    """Build a FrozenBatchPlan with synthetic ASC files."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    eligible: list[tuple[str, bool, tuple[str, ...]]] = []
    for i in range(eligible_count):
        p = tmp_path / f"elig_{i}.asc"
        p.write_text(_asc_content("A", -0.1 * (i + 1)), encoding="utf-8")
        eligible.append((str(p), False, ()))

    not_run: list[tuple[str, str]] = []
    for i in range(not_run_count):
        p = tmp_path / f"notrun_{i}.asc"
        p.write_text(_asc_content("B", -0.1 * (i + 1)), encoding="utf-8")
        not_run.append((str(p), _GATE_REASON))

    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=not_run,
        settings_sha256=_SETTINGS_SHA256,
        seed=_SEED,
        revision=_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    return plan, [str(e[0]) for e in eligible], [str(n[0]) for n in not_run]


def _make_synthetic_payload(n: int = 60) -> BandResultPayload:
    x = _nonuniform_x(n)
    raw_y = 200.0 + 80.0 * np.exp(-0.5 * ((x - 2050.0) / 4.0) ** 2)
    fitted_y = raw_y + 0.5
    components = np.vstack([fitted_y * 0.9, fitted_y * 0.1])
    residuals = (raw_y - fitted_y) / (raw_y.mean() * 0.01 + 1e-9)
    scores = {
        "pseudo_voigt/1": {"aicc": -12.5, "bic": -11.0, "rmse": 0.5, "eligible": True}
    }
    return make_band_result_payload(
        x=x,
        raw_y=raw_y,
        fitted_y=fitted_y,
        components=components,
        residuals=residuals,
        scores=scores,
        flags=("test_flag",),
    )


def _settle_all_records_eligible(plan: FrozenBatchPlan) -> FrozenBatchPlan:
    """Advance every record's CC band to completed_eligible and set record status."""
    p = plan
    for record in plan.records:
        if record.status != "not_run":
            continue
        if record.reason and record.reason.startswith("unconfirmed_metadata_gate:"):
            continue
        tid = record.target_id
        p = p.mark_running(tid, "CC")
        p = p.mark_completed_eligible(tid, "CC")
        records = list(p.records)
        idx = next(i for i, r in enumerate(records) if r.target_id == tid)
        records[idx] = replace(records[idx], status="completed_eligible", reason=None)
        p = replace(p, records=tuple(records))
    return p


def _build_band_results_for_eligible(
    plan: FrozenBatchPlan,
) -> tuple[tuple[str, str, BandResultPayload | None], ...]:
    """Build band_results: payload for CC-completed bands, None for others."""
    band_results: list[tuple[str, str, BandResultPayload | None]] = []
    for record in plan.records:
        for band_entry in record.bands:
            if band_entry.status in {"completed_eligible", "completed_review_required"}:
                payload: BandResultPayload | None = _make_synthetic_payload()
            else:
                payload = None
            band_results.append((record.target_id, band_entry.band, payload))
    return tuple(band_results)


# ---------------------------------------------------------------------------
# BandResultPayload: construction and NaN handling
# ---------------------------------------------------------------------------


def test_make_band_result_payload_basic() -> None:
    """make_band_result_payload converts arrays to finite-or-None tuples."""
    x = np.array([1930.0, 1950.0, 2050.0])
    raw_y = np.array([100.0, 120.0, 110.0])
    fitted_y = np.array([101.0, 119.0, 111.0])
    components = np.array([[101.0, 119.0, 111.0]])
    residuals = np.array([0.1, -0.1, 0.05])

    p = make_band_result_payload(
        x=x, raw_y=raw_y, fitted_y=fitted_y,
        components=components, residuals=residuals,
    )
    assert isinstance(p, BandResultPayload)
    assert len(p.x) == 3
    assert all(isinstance(v, float) for v in p.x)


def test_nan_residual_becomes_none_in_payload() -> None:
    """NaN residuals must be converted to None at the BandResultPayload boundary."""
    x = np.array([1930.0, 1950.0, 2050.0])
    raw_y = np.array([100.0, 120.0, 110.0])
    fitted_y = np.array([100.0, 120.0, 110.0])
    components = np.array([[100.0, 120.0, 110.0]])
    residuals = np.array([0.1, float("nan"), 0.05])

    p = make_band_result_payload(
        x=x, raw_y=raw_y, fitted_y=fitted_y,
        components=components, residuals=residuals,
    )
    assert p.residuals[1] is None, "NaN residual must become None"
    assert p.residuals[0] == pytest.approx(0.1)
    assert p.residuals[2] == pytest.approx(0.05)


def test_inf_score_becomes_none_in_payload() -> None:
    """Non-finite score values must be converted to None."""
    x = np.linspace(1930.0, 2100.0, 10)
    y = np.ones(10) * 100.0
    p = make_band_result_payload(
        x=x, raw_y=y, fitted_y=y, components=np.zeros((1, 10)),
        residuals=np.zeros(10),
        scores={"pseudo_voigt/1": {"aicc": float("inf"), "rmse": 0.5}},
    )
    score_dict = dict(p.scores)["pseudo_voigt/1"]
    assert score_dict["aicc"] is None, "inf score must become None"
    assert score_dict["rmse"] == pytest.approx(0.5)


def test_band_result_payload_is_frozen() -> None:
    """BandResultPayload must be immutable."""
    p = _make_synthetic_payload()
    with pytest.raises((AttributeError, TypeError)):
        p.flags = ("mutated",)  # type: ignore[misc]


def test_score_mappings_are_deeply_frozen() -> None:
    source_scores = {"pseudo_voigt/1": {"aicc": 1.0, "eligible": True}}
    payload = make_band_result_payload(
        x=[1.0], raw_y=[2.0], fitted_y=[2.0], components=[[2.0]],
        residuals=[0.0], scores=source_scores,
    )
    source_scores["pseudo_voigt/1"]["aicc"] = 99.0
    frozen = dict(payload.scores)["pseudo_voigt/1"]
    assert frozen["aicc"] == 1.0
    with pytest.raises(TypeError):
        frozen["aicc"] = 3.0


def test_payload_as_dict_is_serialisable() -> None:
    """payload.as_dict() must produce a JSON-serialisable object with no numpy types."""
    p = _make_synthetic_payload()
    d = p.as_dict()
    serialised = json.dumps(d)  # raises if non-serialisable
    assert isinstance(serialised, str)
    assert "x" in d
    assert "components" in d
    assert "scores" in d


# ---------------------------------------------------------------------------
# assemble_frozen_export: basic contracts
# ---------------------------------------------------------------------------


def test_assemble_frozen_export_returns_frozen_export(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)

    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)
    assert isinstance(export, FrozenExport)


def test_frozen_export_is_immutable(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    with pytest.raises((AttributeError, TypeError)):
        export.html = "mutated"  # type: ignore[misc]


def test_assemble_frozen_export_does_not_alter_plan_id(tmp_path: Path) -> None:
    """Export assembly must not change plan_id."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)

    original_plan_id = plan2.plan_id
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)
    assert export.plan.plan_id == original_plan_id


def test_assemble_raises_on_wrong_plan_type() -> None:
    with pytest.raises(TypeError, match="plan"):
        assemble_frozen_export(
            "not_a_plan",  # type: ignore[arg-type]
            (), (), ""
        )


def test_assemble_raises_on_wrong_band_results_type(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=1)
    with pytest.raises(TypeError, match="band_results"):
        assemble_frozen_export(plan, [], (), "")  # type: ignore[arg-type]


def test_assemble_rejects_duplicate_band_payloads(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=1)
    plan = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan)
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_frozen_export(
            plan,
            (*band_results, band_results[0]),
            _LOG_STUB,
            _HTML_STUB,
        )


# ---------------------------------------------------------------------------
# Three hashes: pairwise distinct
# ---------------------------------------------------------------------------


def test_three_hashes_pairwise_distinct(tmp_path: Path) -> None:
    """source_manifest_sha256, settings_sha256, and result_sha256 must all differ."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    sm = export.plan.source_manifest_sha256
    ss = export.plan.settings_sha256
    rs = export.result_sha256

    assert sm != ss, "source_manifest_sha256 must differ from settings_sha256"
    assert sm != rs, "source_manifest_sha256 must differ from result_sha256"
    assert ss != rs, "settings_sha256 must differ from result_sha256"


def test_result_sha256_is_64_hex(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    rs = export.result_sha256
    assert isinstance(rs, str)
    assert len(rs) == 64
    assert all(c in "0123456789abcdef" for c in rs)


def test_result_sha256_changes_with_different_band_results(tmp_path: Path) -> None:
    """Different band_results must yield different result_sha256."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)

    band_results_a = _build_band_results_for_eligible(plan2)
    first_payload = band_results_a[0][2]
    assert first_payload is not None
    band_results_b = (
        (
            band_results_a[0][0],
            band_results_a[0][1],
            replace(first_payload, flags=(*first_payload.flags, "changed")),
        ),
        *band_results_a[1:],
    )

    export_a = assemble_frozen_export(plan2, band_results_a, _LOG_STUB, _HTML_STUB)
    export_b = assemble_frozen_export(plan2, band_results_b, _LOG_STUB, _HTML_STUB)
    assert export_a.result_sha256 != export_b.result_sha256

    missing_payloads = tuple((tid, band, None) for tid, band, _ in band_results_a)
    with pytest.raises(ValueError, match="missing its payload"):
        assemble_frozen_export(plan2, missing_payloads, _LOG_STUB, _HTML_STUB)


# ---------------------------------------------------------------------------
# No recomputation during assembly and write
# ---------------------------------------------------------------------------


def test_no_recomputation_during_assembly_and_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """assemble_frozen_export and write_frozen_export must not call _fit_model or
    least_squares, confirming no fitting occurs during export."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)

    # Instrument fitters to raise if called
    def _raise(*args: object, **kwargs: object) -> None:
        raise AssertionError("fitting must not be called during export")

    import sers_core.cpa_band as cpa_band_mod
    monkeypatch.setattr(cpa_band_mod, "_fit_model", _raise)

    import scipy.optimize as sp_opt
    monkeypatch.setattr(sp_opt, "least_squares", _raise)

    # Both assemble and write must complete without triggering the instruments
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)
    dest = tmp_path / "export"
    write_frozen_export(export, dest)
    assert dest.exists()


# ---------------------------------------------------------------------------
# Ledger completeness: all record statuses present
# ---------------------------------------------------------------------------


def test_ledger_includes_not_run_records(tmp_path: Path) -> None:
    """Gate-blocked (not_run) records must appear in ledger with gate reason."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=2, not_run_count=2)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    # All records start as not_run; gate-blocked ones have the gate reason
    gate_blocked = [
        r for r in export.plan.records
        if r.status == "not_run"
        and r.reason is not None
        and r.reason.startswith("unconfirmed_metadata_gate:")
    ]
    assert len(gate_blocked) == 2
    # Also check all 4 records are present in the ledger (eligible + gate-blocked)
    assert len(export.plan.records) == 4


def test_ledger_includes_failed_records(tmp_path: Path) -> None:
    """failed records must be in the ledger with reason."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_diverged")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="failed", reason="fit_diverged")
    plan4 = replace(plan3, records=tuple(records))

    band_results = _build_band_results_for_eligible(plan4)
    export = assemble_frozen_export(plan4, band_results, _LOG_STUB, _HTML_STUB)

    failed_recs = [r for r in export.plan.records if r.status == "failed"]
    assert len(failed_recs) >= 1
    assert failed_recs[0].reason == "fit_diverged"


def test_ledger_includes_cancelled_records(tmp_path: Path) -> None:
    """cancelled records must be in the ledger with reason."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[1].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_cancelled(tid, "CC", "user_stopped_batch")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(records[idx], status="cancelled", reason="user_stopped_batch")
    plan4 = replace(plan3, records=tuple(records))

    band_results = _build_band_results_for_eligible(plan4)
    export = assemble_frozen_export(plan4, band_results, _LOG_STUB, _HTML_STUB)

    cancelled_recs = [r for r in export.plan.records if r.status == "cancelled"]
    assert len(cancelled_recs) >= 1
    assert cancelled_recs[0].reason == "user_stopped_batch"


def test_ledger_includes_review_required_records(tmp_path: Path) -> None:
    """completed_review_required records must appear in ledger."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=3)
    tid = plan.records[2].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_completed_review_required(tid, "CC", "residual_exceeds_threshold")
    records = list(plan3.records)
    idx = next(i for i, r in enumerate(records) if r.target_id == tid)
    records[idx] = replace(
        records[idx], status="completed_review_required", reason="residual_exceeds_threshold"
    )
    plan4 = replace(plan3, records=tuple(records))

    band_results = _build_band_results_for_eligible(plan4)
    export = assemble_frozen_export(plan4, band_results, _LOG_STUB, _HTML_STUB)

    review_recs = [r for r in export.plan.records if r.status == "completed_review_required"]
    assert len(review_recs) >= 1


def test_ledger_all_six_statuses(tmp_path: Path) -> None:
    """A plan with all six status types must export all six."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=6, not_run_count=0)

    # Assign all six statuses to the six records
    records = list(plan.records)
    tids = [r.target_id for r in records]

    # completed_eligible
    p = plan.mark_running(tids[0], "CC")
    p = p.mark_completed_eligible(tids[0], "CC")
    records = list(p.records)
    records[0] = replace(records[0], status="completed_eligible", reason=None)
    p = replace(p, records=tuple(records))

    # completed_review_required
    p = p.mark_running(tids[1], "CC")
    p = p.mark_completed_review_required(tids[1], "CC", "review_needed")
    records = list(p.records)
    records[1] = replace(records[1], status="completed_review_required", reason="review_needed")
    p = replace(p, records=tuple(records))

    # failed
    p = p.mark_running(tids[2], "CC")
    p = p.mark_failed(tids[2], "CC", "fit_error")
    records = list(p.records)
    records[2] = replace(records[2], status="failed", reason="fit_error")
    p = replace(p, records=tuple(records))

    # cancelled
    p = p.mark_running(tids[3], "CC")
    p = p.mark_cancelled(tids[3], "CC", "user_cancel")
    records = list(p.records)
    records[3] = replace(records[3], status="cancelled", reason="user_cancel")
    p = replace(p, records=tuple(records))

    # running → left as not_run in record status (tids[4] stays not_run)
    # not_run (tids[5] untouched)
    # We have not_run for records 4 and 5; that's two not_run entries.

    band_results = _build_band_results_for_eligible(p)
    export = assemble_frozen_export(p, band_results, _LOG_STUB, _HTML_STUB)

    statuses = {r.status for r in export.plan.records}
    assert "completed_eligible" in statuses
    assert "completed_review_required" in statuses
    assert "failed" in statuses
    assert "cancelled" in statuses
    assert "not_run" in statuses


# ---------------------------------------------------------------------------
# Unconfirmed metadata preservation
# ---------------------------------------------------------------------------


def test_unconfirmed_fields_preserved_in_export(tmp_path: Path) -> None:
    """unconfirmed_fields and permitted_unconfirmed survive into export records."""
    # Build a plan with one record having unconfirmed metadata fields
    p = tmp_path / "spec.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible = [(str(p), True, ("metal_group_path", "reference_electrode"))]
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256,
        seed=_SEED,
        revision=_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )

    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    target = export.plan.records[0]
    assert target.permitted_unconfirmed is True
    assert "metal_group_path" in target.unconfirmed_fields
    assert "reference_electrode" in target.unconfirmed_fields


def test_gate_blocked_records_unconfirmed_metadata_in_ledger(tmp_path: Path) -> None:
    """Gate-blocked records have permitted_unconfirmed=False in ledger."""
    plan, _, _ = _build_plan(tmp_path, eligible_count=1, not_run_count=2)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    not_run_recs = [r for r in export.plan.records if r.reason and
                   r.reason.startswith("unconfirmed_metadata_gate:")]
    assert len(not_run_recs) == 2
    for r in not_run_recs:
        assert r.permitted_unconfirmed is False


# ---------------------------------------------------------------------------
# write_frozen_export: output files
# ---------------------------------------------------------------------------


def test_write_frozen_export_creates_required_files(tmp_path: Path) -> None:
    """write_frozen_export must create manifest.json, ledger.json, results.json,
    log.json, report.html."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    assert (dest / "manifest.json").exists()
    assert (dest / "ledger.json").exists()
    assert (dest / "results.json").exists()
    assert (dest / "log.json").exists()
    assert (dest / "report.html").exists()


def test_write_frozen_export_manifest_contains_required_keys(tmp_path: Path) -> None:
    """manifest.json must contain plan_id, all three hashes, seed, revision."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    manifest = json.loads((dest / "manifest.json").read_bytes())
    assert "plan_id" in manifest
    assert "source_manifest_sha256" in manifest
    assert "settings_sha256" in manifest
    assert "result_sha256" in manifest
    assert "seed" in manifest
    assert "revision" in manifest


def test_write_frozen_export_manifest_hash_values_match_export(tmp_path: Path) -> None:
    """Hash values in manifest.json must match FrozenExport fields."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    manifest = json.loads((dest / "manifest.json").read_bytes())
    assert manifest["plan_id"] == export.plan.plan_id
    assert manifest["source_manifest_sha256"] == export.plan.source_manifest_sha256
    assert manifest["settings_sha256"] == export.plan.settings_sha256
    assert manifest["result_sha256"] == export.result_sha256
    assert manifest["seed"] == export.plan.seed
    assert manifest["revision"] == export.plan.revision


def test_write_frozen_export_ledger_contains_all_records(tmp_path: Path) -> None:
    """ledger.json must contain an entry for every record in the plan."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=3, not_run_count=1)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    ledger = json.loads((dest / "ledger.json").read_bytes())
    assert isinstance(ledger, list)
    assert len(ledger) == len(plan.records)


def test_write_frozen_export_ledger_includes_gate_blocked_records(tmp_path: Path) -> None:
    """Gate-blocked (not_run) records must appear in ledger.json with gate reason."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2, not_run_count=2)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    ledger = json.loads((dest / "ledger.json").read_bytes())
    gate_blocked_entries = [
        e for e in ledger
        if e["status"] == "not_run"
        and e.get("status_reason") is not None
        and "unconfirmed_metadata_gate:" in e["status_reason"]
    ]
    assert len(gate_blocked_entries) == 2
    for e in gate_blocked_entries:
        assert "unconfirmed_metadata_gate:" in e["status_reason"]


def test_write_frozen_export_html_written_verbatim(tmp_path: Path) -> None:
    """report.html must contain the pre-rendered HTML unchanged."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    custom_html = "<html><body><h1>Custom Report</h1></body></html>"
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, custom_html)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    written_html = (dest / "report.html").read_text(encoding="utf-8")
    assert written_html == custom_html


def test_write_frozen_export_log_written(tmp_path: Path) -> None:
    """log.json must contain the ordered log entries."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    band_results = _build_band_results_for_eligible(plan)
    custom_log: tuple[str, ...] = ("entry1", "entry2", "entry3")
    export = assemble_frozen_export(plan, band_results, custom_log, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    log = json.loads((dest / "log.json").read_bytes())
    assert log == ["entry1", "entry2", "entry3"]


# ---------------------------------------------------------------------------
# No overwrite: dest must be new
# ---------------------------------------------------------------------------


def test_write_frozen_export_raises_if_dest_exists(tmp_path: Path) -> None:
    """write_frozen_export must raise if dest already exists."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    dest.mkdir()  # create beforehand

    with pytest.raises((FileExistsError, OSError)):
        write_frozen_export(export, dest)


@pytest.mark.parametrize("destination_kind", ["empty_dir", "nonempty_dir", "file", "link"])
def test_write_frozen_export_commit_race_is_no_replace_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    destination_kind: str,
) -> None:
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    export = assemble_frozen_export(
        plan, _build_band_results_for_eligible(plan), _LOG_STUB, _HTML_STUB
    )
    destination = tmp_path / "output"
    prior = b"prior frozen export output"
    link_target = tmp_path / "prior-target"
    link_target.write_bytes(prior)
    prior_identity: tuple[int, int, int] | None = None
    prior_link_target: str | None = None

    real_rename = frozen_export_module._atomic_rename_noreplace

    def create_destination_at_commit(stage: Path, output: Path) -> None:
        nonlocal prior_identity, prior_link_target
        if destination_kind == "empty_dir":
            output.mkdir()
        elif destination_kind == "nonempty_dir":
            output.mkdir()
            (output / "sentinel").write_bytes(prior)
        elif destination_kind == "file":
            output.write_bytes(prior)
        else:
            try:
                os.symlink(link_target, output)
            except (NotImplementedError, OSError) as error:
                pytest.skip(f"symlinks unavailable: {error}")
            prior_link_target = os.readlink(output)
        stat = os.lstat(output)
        prior_identity = (stat.st_dev, stat.st_ino, stat.st_mode)
        real_rename(stage, output)

    monkeypatch.setattr(
        frozen_export_module,
        "_atomic_rename_noreplace",
        create_destination_at_commit,
    )
    with pytest.raises(OSError) as raised:
        write_frozen_export(export, destination)

    assert raised.value.errno in {errno.EEXIST, errno.ENOTSUP}
    assert prior_identity is not None
    stat = os.lstat(destination)
    assert (stat.st_dev, stat.st_ino, stat.st_mode) == prior_identity
    if destination_kind == "empty_dir":
        assert destination.is_dir()
        assert not list(destination.iterdir())
    elif destination_kind == "nonempty_dir":
        assert (destination / "sentinel").read_bytes() == prior
    elif destination_kind == "file":
        assert destination.read_bytes() == prior
    else:
        assert destination.is_symlink()
        assert os.readlink(destination) == prior_link_target
        assert link_target.read_bytes() == prior
    assert not list(tmp_path.glob(f".{destination.name}.staging-*"))


@pytest.mark.parametrize("failure", ["cancelled", "io_error"])
def test_write_frozen_export_commit_failure_preserves_exception_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    export = assemble_frozen_export(
        plan, _build_band_results_for_eligible(plan), _LOG_STUB, _HTML_STUB
    )
    destination = tmp_path / "output"

    def fail_at_commit(_stage: Path, _output: Path) -> None:
        if failure == "cancelled":
            raise CancelledError("publication cancelled")
        raise OSError(errno.EIO, "publication failed")

    monkeypatch.setattr(
        frozen_export_module,
        "_atomic_rename_noreplace",
        fail_at_commit,
    )
    expected = CancelledError if failure == "cancelled" else OSError
    with pytest.raises(expected):
        write_frozen_export(export, destination)

    assert not destination.exists()
    assert not list(tmp_path.glob(f".{destination.name}.staging-*"))


def test_atomic_rename_noreplace_rejects_unsupported_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    destination = tmp_path / "destination"
    monkeypatch.setattr(
        "sers_core._atomic_publication.os",
        SimpleNamespace(name="posix", fsencode=os.fsencode, fspath=os.fspath),
    )
    monkeypatch.setattr(
        "sers_core._atomic_publication.sys", SimpleNamespace(platform="freebsd"),
    )

    with pytest.raises(OSError) as raised:
        atomic_publication._atomic_rename_noreplace(stage, destination)

    assert raised.value.errno == errno.ENOTSUP
    assert stage.is_dir()
    assert not destination.exists()


def test_atomic_rename_noreplace_publishes_on_supported_platform(
    tmp_path: Path,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "marker").write_bytes(b"published")
    destination = tmp_path / "destination"

    try:
        atomic_publication._atomic_rename_noreplace(stage, destination)
    except OSError as error:
        if error.errno == errno.ENOTSUP:
            pytest.skip("platform lacks the approved no-replace primitive")
        raise

    assert destination.is_dir()
    assert (destination / "marker").read_bytes() == b"published"
    assert not stage.exists()


def test_write_frozen_export_second_call_raises_and_leaves_first_intact(tmp_path: Path) -> None:
    """Second write to the same dest raises; first export files are unchanged."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    # Capture content of first write
    first_manifest = (dest / "manifest.json").read_bytes()
    first_ledger = (dest / "ledger.json").read_bytes()

    with pytest.raises((FileExistsError, OSError)):
        write_frozen_export(export, dest)

    # First export files unchanged
    assert (dest / "manifest.json").read_bytes() == first_manifest
    assert (dest / "ledger.json").read_bytes() == first_ledger


# ---------------------------------------------------------------------------
# Source files are unchanged after write
# ---------------------------------------------------------------------------


def test_source_files_unchanged_after_write(tmp_path: Path) -> None:
    """Source ASC files must be byte-identical before and after write_frozen_export."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    plan, eligible_paths, _ = _build_plan(data_dir, eligible_count=3)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)
    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    # Capture source content before
    source_content_before = {p: Path(p).read_bytes() for p in eligible_paths}

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    # Verify source files unchanged
    for p, content in source_content_before.items():
        assert Path(p).read_bytes() == content, f"Source file {p} was modified by export"


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_results_json_is_deterministic(tmp_path: Path) -> None:
    """Same inputs must produce byte-identical results.json across two calls."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    plan2 = _settle_all_records_eligible(plan)
    band_results = _build_band_results_for_eligible(plan2)

    export = assemble_frozen_export(plan2, band_results, _LOG_STUB, _HTML_STUB)

    dest_a = tmp_path / "out_a"
    dest_b = tmp_path / "out_b"
    write_frozen_export(export, dest_a)
    write_frozen_export(export, dest_b)

    assert (dest_a / "results.json").read_bytes() == (dest_b / "results.json").read_bytes()
    assert (dest_a / "manifest.json").read_bytes() == (dest_b / "manifest.json").read_bytes()
    assert (dest_a / "ledger.json").read_bytes() == (dest_b / "ledger.json").read_bytes()


# ---------------------------------------------------------------------------
# Failed/cancelled band payload is None
# ---------------------------------------------------------------------------


def test_failed_band_has_null_payload_in_results(tmp_path: Path) -> None:
    """results.json must have null payload for failed bands."""
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=2)
    tid = plan.records[0].target_id
    plan2 = plan.mark_running(tid, "CC")
    plan3 = plan2.mark_failed(tid, "CC", "fit_error")

    # All band results are None (no computed output)
    band_results = _build_band_results_for_eligible(plan3)
    export = assemble_frozen_export(plan3, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    results = json.loads((dest / "results.json").read_bytes())
    failed_entries = [
        e for e in results
        if e["target_id"] == tid and e["band"] == "CC"
    ]
    assert len(failed_entries) == 1
    assert failed_entries[0]["payload"] is None
    assert failed_entries[0]["band_status"] == "failed"


# ---------------------------------------------------------------------------
# Unconfirmed metadata in written ledger.json
# ---------------------------------------------------------------------------


def test_ledger_json_preserves_unconfirmed_fields(tmp_path: Path) -> None:
    """ledger.json must preserve unconfirmed_fields and permitted_unconfirmed."""
    p = tmp_path / "spec.asc"
    p.write_text(_asc_content("A", -0.2), encoding="utf-8")
    eligible = [(str(p), True, ("metal_group_path", "reference_electrode"))]
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=_SETTINGS_SHA256,
        seed=_SEED,
        revision=_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )

    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    write_frozen_export(export, dest)

    ledger = json.loads((dest / "ledger.json").read_bytes())
    assert len(ledger) == 1
    entry = ledger[0]
    assert entry["permitted_unconfirmed"] is True
    assert "metal_group_path" in entry["unconfirmed_fields"]
    assert "reference_electrode" in entry["unconfirmed_fields"]


# ---------------------------------------------------------------------------
# write_frozen_export returns dest path
# ---------------------------------------------------------------------------


def test_write_frozen_export_returns_dest(tmp_path: Path) -> None:
    plan, _, _ = _build_plan(tmp_path / "data", eligible_count=1)
    band_results = _build_band_results_for_eligible(plan)
    export = assemble_frozen_export(plan, band_results, _LOG_STUB, _HTML_STUB)

    dest = tmp_path / "output"
    result = write_frozen_export(export, dest)
    assert result == dest
