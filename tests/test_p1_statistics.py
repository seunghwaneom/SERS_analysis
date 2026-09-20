from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sers_core.batch_plan import BandLedgerEntry
from sers_core.types import freeze_json_mapping
from tests.p1_statistics_support import complete_plan, plain, scalar_case, statistics_plan, summaries


def test_n1_public_statistics_api_is_present() -> None:
    # Given: the approved N1 public module boundary.
    spec = importlib.util.find_spec("sers_core.cpa_statistics")

    # When / Then: collection remains valid while absence is reported explicitly.
    assert spec is not None, "sers_core.cpa_statistics public module is absent"


def test_equal_spot_mean_is_2006_and_sd_is_sqrt32(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path)
    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    row, = summaries(result, "effective_envelope_center_cm1")

    assert row["spot_means"] == [2002.0, 2010.0]
    assert row["replicate_counts"] == [2, 1]
    assert row["equal_spot_mean"] == 2006.0
    assert row["sample_sd"] == pytest.approx(np.sqrt(32.0))
    assert row["equal_spot_mean"] != pytest.approx(6014.0 / 3.0)
    assert row["sample_sd"] != pytest.approx(np.sqrt(32.0) / np.sqrt(2.0))


def test_single_spot_sd_is_unavailable_not_zero(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch
    from sers_core.spot_combination import spot_record_id

    case = scalar_case(tmp_path)
    spot = spot_record_id(case.records[0])
    result = summarize_cpa_batch(
        case.plan, case.band_results, records=case.records, selected_spot_ids=(spot,)
    )
    row, = summaries(result, "effective_envelope_center_cm1")

    assert row["equal_spot_mean"] == 2002.0
    assert row["sample_sd"] is None
    assert row["sample_sd_reason"] == "single_spot_sd_unavailable"


def test_ocv_and_applied_zero_remain_separate(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    first, second, third = case.records
    first.metadata = {**first.metadata, "voltage_kind": "ocv", "is_voltage_applied": False}
    first.voltage = 0.0
    second.metadata = {**second.metadata, "voltage_kind": "applied", "is_voltage_applied": True}
    second.voltage = 0.0
    third.metadata = {**third.metadata, "voltage_kind": "applied", "is_voltage_applied": True}
    third.voltage = 0.0
    records = (first, second, third)
    plan = complete_plan(statistics_plan(records))
    results = tuple(
        (entry.target_id, "CC", payload)
        for entry, (_, _, payload) in zip(plan.records, case.band_results, strict=True)
    )

    payload = plain(summarize_cpa_batch(plan, results, records=records).payload)
    conditions = {
        tuple(row["condition"][key] for key in ("kind", "applied", "voltage"))
        for row in payload["summaries"]
    }
    assert ("ocv", False, 0.0) in conditions
    assert ("applied", True, 0.0) in conditions


def test_missing_spot_or_failed_repeat_never_changes_denominator(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    missing = scalar_case(tmp_path / "missing-seed")
    missing.records[2].voltage = 0.4
    missing_plan = complete_plan(statistics_plan(missing.records))
    missing_results = tuple(
        (entry.target_id, "CC", payload)
        for entry, (_, _, payload) in zip(missing_plan.records, missing.band_results, strict=True)
    )
    missing_rows = summaries(
        summarize_cpa_batch(missing_plan, missing_results, records=missing.records),
        "effective_envelope_center_cm1",
    )
    missing_row = next(row for row in missing_rows if row["condition"]["voltage"] == 0.2)
    assert missing_row["equal_spot_mean"] is None
    assert missing_row["reason"] == "incomplete_selected_spot_coverage"
    assert missing_row["expected_spot_count"] == 2
    assert missing_row["expected_record_count"] == 2
    assert missing_row["contributing_record_count"] == 2

    failed = scalar_case(
        tmp_path / "failed",
        status_overrides={(1, "CC"): ("failed", "optimizer_failed")},
    )
    failed_row, = summaries(
        summarize_cpa_batch(failed.plan, failed.band_results, records=failed.records),
        "effective_envelope_center_cm1",
    )
    assert failed_row["equal_spot_mean"] is None
    assert failed_row["reason"] == "incomplete_selected_record_evidence"
    assert failed_row["expected_record_count"] == 3
    assert failed_row["contributing_record_count"] == 2
    assert failed_row["replicate_counts"] == [2, 1]


def test_completed_review_required_keeps_eligible_model_diagnostics(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(
        tmp_path,
        status_overrides={(0, "CC"): ("completed_review_required", "analyst_review")},
    )
    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    payload = plain(result.payload)
    row, = summaries(result, "effective_envelope_center_cm1")

    assert row["availability"] == "available"
    assert row["equal_spot_mean"] == 2006.0
    review_unit = next(unit for unit in payload["units"] if unit["status"] == "completed_review_required")
    assert review_unit["reason"] == "analyst_review"


def test_condition_without_scalar_evidence_retains_unavailable_row(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    case.records[1].voltage = 0.4
    case.records[2].voltage = 0.4
    plan = statistics_plan(case.records)
    payloads = {
        entry.source_path.casefold(): payload
        for entry, (_, _, payload) in zip(
            case.plan.records, case.band_results, strict=True
        )
    }
    outcomes = {
        case.records[0].filepath.casefold(): ("completed_eligible", None),
        case.records[1].filepath.casefold(): ("failed", "optimizer_failed"),
        case.records[2].filepath.casefold(): ("not_run", "review_not_approved"),
    }
    ledger = []
    results = []
    for entry in plan.records:
        status, reason = outcomes[entry.source_path.casefold()]
        ledger.append(replace(
            entry,
            status=status,
            reason=reason,
            bands=(BandLedgerEntry("CC", status, reason),),
            global_eligible=status == "completed_eligible",
            exportable=status == "completed_eligible",
        ))
        results.append((
            entry.target_id,
            "CC",
            payloads[entry.source_path.casefold()]
            if status == "completed_eligible" else None,
        ))

    result = summarize_cpa_batch(
        replace(plan, records=tuple(ledger)),
        tuple(results),
        records=case.records,
    )
    row = next(
        item for item in summaries(result, "effective_envelope_center_cm1")
        if item["condition"]["voltage"] == 0.4
    )

    assert row["availability"] == "unavailable"
    assert row["reason"] == "incomplete_selected_record_evidence"
    assert row["expected_record_count"] == 2
    assert row["contributing_record_count"] == 0
    assert row["expected_spot_count"] == 2
    assert row["contributing_spot_count"] == 0
    assert row["replicate_counts"] == [1, 1]
    assert [item["status"] for item in row["record_evidence"]] == ["failed", "not_run"]


def test_plan_settings_preserve_full_admission_larger_than_selection(
    tmp_path: Path,
) -> None:
    from sers_core.cpa_statistics import (
        cpa_statistics_plan_settings,
        summarize_cpa_batch,
    )

    case = scalar_case(tmp_path)
    source_admission = {
        "discovered_count": 8,
        "admitted_count": 6,
        "excluded_count": 2,
        "exclusions_acknowledged": False,
    }
    seed = replace(case.plan, settings=freeze_json_mapping({
        "fixture": "larger-admission",
        "source_admission": source_admission,
    }))

    settings = cpa_statistics_plan_settings(seed, case.records)
    plan = replace(case.plan, settings=freeze_json_mapping(settings))
    result = summarize_cpa_batch(plan, case.band_results, records=case.records)
    counts = plain(result.payload)["counts"]

    assert settings["source_admission"] == source_admission
    assert counts["discovered_records"] == 8
    assert counts["admitted_records"] == 6
    assert counts["intake_excluded_records"] == 2
    assert counts["exclusions_acknowledged"] is False
    assert counts["selected_records"] == 3
    assert counts["intake_exclusion_ledger_records"] == 0


def test_unknown_admission_totals_remain_null_with_reasons(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import (
        cpa_statistics_plan_settings,
        summarize_cpa_batch,
    )

    case = scalar_case(tmp_path)
    seed = replace(
        case.plan,
        settings=freeze_json_mapping({"fixture": "admission-not-retained"}),
    )

    settings = cpa_statistics_plan_settings(seed, case.records)
    plan = replace(case.plan, settings=freeze_json_mapping(settings))
    result = summarize_cpa_batch(plan, case.band_results, records=case.records)
    counts = plain(result.payload)["counts"]

    assert counts["discovered_records"] is None
    assert counts["discovered_records_reason"] == "source_admission_not_retained"
    assert counts["admitted_records"] is None
    assert counts["admitted_records_reason"] == "source_admission_not_retained"
    assert counts["intake_excluded_records"] is None
    assert counts["intake_excluded_records_reason"] == "source_admission_not_retained"
    assert counts["exclusions_acknowledged"] is None
    assert counts["exclusions_acknowledged_reason"] == "source_admission_not_retained"
    assert counts["selected_records"] == 3
    assert counts["record_band_units"] == 3
    assert counts["intake_exclusion_ledger_records"] == 0
