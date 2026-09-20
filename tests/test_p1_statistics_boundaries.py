from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from sers_core.batch_plan import BandLedgerEntry, BatchExclusion
from sers_core.spot_summary import _PUBLICATION_SHARED_KEYS, _SHARED_KEYS
from sers_core.types import freeze_json_mapping
from tests.p1_statistics_support import complete_plan, plain, scalar_case, statistics_plan, summaries


def test_duplicate_physical_source_is_rejected(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path)
    duplicate = replace(case.records[1], filepath=case.records[0].filepath.upper())

    with pytest.raises(ValueError, match="Duplicate physical source"):
        summarize_cpa_batch(
            case.plan,
            case.band_results,
            records=(case.records[0], duplicate, case.records[2]),
        )


def test_unknown_and_duplicate_spot_selection_are_rejected(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch
    from sers_core.spot_combination import spot_record_id

    case = scalar_case(tmp_path)
    known = spot_record_id(case.records[0])

    with pytest.raises(ValueError, match="known, unique SPOT"):
        summarize_cpa_batch(
            case.plan,
            case.band_results,
            records=case.records,
            selected_spot_ids=(known, known),
        )
    with pytest.raises(ValueError, match="known, unique SPOT"):
        summarize_cpa_batch(
            case.plan,
            case.band_results,
            records=case.records,
            selected_spot_ids=("unknown-spot",),
        )


def test_stale_metadata_and_native_bindings_are_rejected(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    metadata_case = scalar_case(tmp_path / "metadata")
    metadata_case.records[0].metadata = {
        **metadata_case.records[0].metadata,
        "method": "changed",
    }
    with pytest.raises(ValueError, match="acquisition binding"):
        summarize_cpa_batch(
            metadata_case.plan,
            metadata_case.band_results,
            records=metadata_case.records,
        )

    native_case = scalar_case(tmp_path / "native")
    native_case.records[0].intensities = native_case.records[0].intensities.copy()
    native_case.records[0].intensities[0] += 1.0
    with pytest.raises(ValueError, match="acquisition binding"):
        summarize_cpa_batch(
            native_case.plan,
            native_case.band_results,
            records=native_case.records,
        )


@pytest.mark.parametrize("key", tuple(dict.fromkeys((*_SHARED_KEYS, *_PUBLICATION_SHARED_KEYS))))
def test_incompatible_metadata_preserves_units_but_blocks_aggregate(
    tmp_path: Path,
    key: str,
) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    records = list(case.records)
    records[0].metadata = {**records[0].metadata, key: None}
    records[1].metadata = {**records[1].metadata, key: "declared-value"}
    records[2].metadata = {**records[2].metadata, key: "declared-value"}
    plan = complete_plan(statistics_plan(tuple(records)))
    result = summarize_cpa_batch(plan, case.band_results, records=tuple(records))
    payload = plain(result.payload)

    assert len(payload["units"]) == 3
    assert payload["selection"]["compatible"] is False
    row = summaries(result, "effective_envelope_center_cm1")[0]
    assert row["equal_spot_mean"] is None
    assert row["reason"] == "incompatible_acquisition_metadata"


def test_direct_publication_metadata_conflict_blocks_aggregate(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    records = list(case.records)
    records[0].metadata = {
        **records[0].metadata,
        "experiment_id": "direct",
        "publication_metadata": {"experiment_id": "publication"},
    }
    plan = complete_plan(statistics_plan(tuple(records)))
    result = summarize_cpa_batch(plan, case.band_results, records=tuple(records))

    assert plain(result.payload)["selection"]["compatible"] is False
    assert summaries(result, "effective_envelope_center_cm1")[0]["reason"] == (
        "incompatible_acquisition_metadata"
    )


def test_all_plan_order_units_statuses_reasons_and_counts_are_retained(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    plan = statistics_plan(case.records, bands=("CC", "CN"))
    statuses = (
        (("not_run", "not_started"), ("running", None)),
        (("completed_eligible", None), ("failed", "cn_failed")),
        (("completed_review_required", "review_cc"), ("cancelled", "cancelled_cn")),
    )
    records = []
    results = []
    payload_by_target = {
        target_id: payload for target_id, _, payload in case.band_results
    }
    for entry, record_statuses in zip(plan.records, statuses, strict=True):
        bands = tuple(
            BandLedgerEntry(band.band, status, reason)
            for band, (status, reason) in zip(entry.bands, record_statuses, strict=True)
        )
        records.append(replace(entry, bands=bands))
        for band in bands:
            payload = (
                payload_by_target[entry.target_id]
                if band.band == "CC" and band.status.startswith("completed_")
                else None
            )
            results.append((entry.target_id, band.band, payload))
    result = summarize_cpa_batch(
        replace(plan, records=tuple(records)), tuple(results), records=case.records
    )
    payload = plain(result.payload)

    assert [(unit["target_id"], unit["band"]) for unit in payload["units"]] == [
        (entry.target_id, band.band) for entry in plan.records for band in entry.bands
    ]
    assert [unit["status"] for unit in payload["units"]] == [
        "not_run", "running", "completed_eligible",
        "failed", "completed_review_required", "cancelled",
    ]
    assert [unit["reason"] for unit in payload["units"]] == [
        "not_started", None, None, "cn_failed", "review_cc", "cancelled_cn",
    ]
    assert set(payload["counts"]["by_status"].values()) == {1}
    assert payload["counts"]["by_band"] == {"CC": 3, "CN": 3}


def test_unconfirmed_fields_and_intake_exclusions_survive_statistics(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    exclusion = BatchExclusion(
        str(tmp_path / "excluded" / "never-open.asc"),
        "parse_failed",
    )
    case = scalar_case(tmp_path / "case", exclusions=(exclusion,))
    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    payload = plain(result.payload)

    assert payload["intake_exclusions"] == [{
        "source_path": exclusion.source_path,
        "reason": "parse_failed",
    }]
    assert payload["counts"]["intake_excluded_records"] == 1
    assert payload["selection"]["unverified_metadata"]
    assert all(unit["unconfirmed_fields"] for unit in payload["units"])
    assert payload["counts"]["n_electrodes"] is None
    assert payload["counts"]["n_electrodes_reason"] == (
        "electrode_identity_not_confirmed"
    )


def test_missing_metadata_is_unverified_without_ledger_declaration(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "seed")
    for record in case.records:
        record.metadata = {
            key: value
            for key, value in record.metadata.items()
            if key not in {"intensity_units", "laser_power_mw", "unconfirmed_fields"}
        }
        record.metadata["unconfirmed_fields"] = ()
    plan = complete_plan(statistics_plan(case.records))

    result = summarize_cpa_batch(plan, case.band_results, records=case.records)
    unverified = plain(result.payload)["selection"]["unverified_metadata"]

    assert len(unverified) == 3
    assert all("intensity_units" in row["fields"] for row in unverified)
    assert all("laser_power_mw" in row["fields"] for row in unverified)
    assert all(row["permitted_unconfirmed"] is True for row in unverified)


def test_source_admission_rejects_count_below_selected_records(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import (
        cpa_statistics_plan_settings,
        summarize_cpa_batch,
    )

    case = scalar_case(tmp_path)
    seed = replace(case.plan, settings=freeze_json_mapping({
        "source_admission": {
            "discovered_count": 2,
            "admitted_count": 2,
            "excluded_count": 0,
            "exclusions_acknowledged": True,
        },
    }))
    settings = cpa_statistics_plan_settings(seed, case.records)
    plan = replace(case.plan, settings=freeze_json_mapping(settings))

    with pytest.raises(ValueError, match="admitted_count cannot be smaller"):
        summarize_cpa_batch(plan, case.band_results, records=case.records)
