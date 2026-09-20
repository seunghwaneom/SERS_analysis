from __future__ import annotations

import builtins
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from sers_core._cpa_evidence_schema import JsonValue
from sers_core.frozen_export import make_band_result_payload
from tests.p1_statistics_support import (
    CCModelSpec,
    StatisticsCase,
    complete_plan,
    plain,
    scalar_case,
    statistics_plan,
    summaries,
    with_cc_payloads,
)


def test_model_roi_objective_and_strategy_are_not_pooled(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path / "cc")
    case = with_cc_payloads(case, tuple(
        (
            CCModelSpec("pseudo_voigt", 1, (center,), likelihood="objective-a"),
            CCModelSpec(
                "asymmetric_pseudo_voigt",
                1,
                (center + 1,),
                likelihood="objective-b",
            ),
            CCModelSpec(
                "pseudo_voigt",
                1,
                (9999.0,),
                bounds_cm1=(1940.0, 2090.0),
                run_kind="sensitivity",
            ),
        )
        for center in (2000.0, 2004.0, 2010.0)
    ))
    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    rows = summaries(result, "effective_envelope_center_cm1")

    assert {(row["model_family"], row["likelihood"]) for row in rows} == {
        ("pseudo_voigt", "objective-a"),
        ("asymmetric_pseudo_voigt", "objective-b"),
    }
    assert all(row["primary_fit_roi_cm1"] == [1930.0, 2100.0] for row in rows)
    assert all(9999.0 not in row["record_values"] for row in rows)
    assert all("aicc" not in row and "bic" not in row for row in rows)
    assert all(row["fit_strategy"] == "independent_record" for row in rows)

    cn_seed = scalar_case(tmp_path / "cn")
    cn_plan = complete_plan(statistics_plan(cn_seed.records, bands=("CN",)))
    center_strategy = dict(zip(
        (record.filepath.casefold() for record in cn_seed.records),
        ((2240.0, "individual"), (2241.0, "individual"),
         (2242.0, "global_voltage_set")),
        strict=True,
    ))
    cn_results = []
    record_by_path = {record.filepath.casefold(): record for record in cn_seed.records}
    for entry in cn_plan.records:
        record = record_by_path[entry.source_path.casefold()]
        center, strategy = center_strategy[entry.source_path.casefold()]
        cn_results.append((entry.target_id, "CN", make_band_result_payload(
            x=record.wavenumbers,
            raw_y=record.intensities,
            fitted_y=record.intensities,
            components=(np.zeros_like(record.intensities),),
            residuals=np.zeros_like(record.intensities),
            model_evidence={
                "model_family": "pseudo_voigt",
                "region_bounds_cm1": [2190.0, 2260.0],
                "components": [{"component_id": "resolved-1", "center_cm1": center,
                                "fwhm_cm1": 12.0, "height": 5.0}],
                "success": True,
                "error": None,
                "background_method": "endpoint",
                "baseline_provenance": {"method": "endpoint"},
                "likelihood": "estimated_noise_gaussian",
                "fit_strategy": strategy,
            },
        )))
    cn = StatisticsCase(cn_plan, cn_seed.records, tuple(cn_results))
    cn_rows = summaries(
        summarize_cpa_batch(cn.plan, cn.band_results, records=cn.records), "center_cm1"
    )
    assert {row["fit_strategy"] for row in cn_rows} == {
        "individual",
        "global_voltage_set",
    }
    assert all(row["availability"] == "unavailable" for row in cn_rows)


def test_exact_processing_contract_creates_separate_unavailable_rows(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path)
    case = with_cc_payloads(case, (
        (CCModelSpec("pseudo_voigt", 1, (2000.0,), baseline_degree=1),),
        (CCModelSpec("pseudo_voigt", 1, (2004.0,), bounds_cm1=(1940.0, 2090.0),
                     baseline_degree=2),),
        (CCModelSpec("pseudo_voigt", 1, (2010.0,), baseline_degree=1),),
    ))
    rows = summaries(
        summarize_cpa_batch(case.plan, case.band_results, records=case.records),
        "effective_envelope_center_cm1",
    )

    assert len(rows) == 2
    assert {row["processing_contract"]["baseline_degree"] for row in rows} == {1, 2}
    assert {tuple(row["primary_fit_roi_cm1"]) for row in rows} == {
        (1930.0, 2100.0), (1940.0, 2090.0),
    }
    assert all(row["availability"] == "unavailable" for row in rows)
    assert all(row["reason"] == "incomplete_selected_record_evidence" for row in rows)


def test_unresolved_multicomponent_branches_are_not_aligned_across_spots(
    tmp_path: Path,
) -> None:
    from sers_core.cpa_statistics import summarize_cpa_batch

    case = scalar_case(tmp_path)
    case = with_cc_payloads(case, tuple(
        (CCModelSpec("pseudo_voigt", 2, (center, center + 20.0)),)
        for center in (1980.0, 1984.0, 1990.0)
    ))
    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    center_rows = summaries(result, "component_center_cm1")
    whole_band, = summaries(result, "band_centroid_cm1")

    assert center_rows
    assert all(row["equal_spot_mean"] is None for row in center_rows)
    assert all(
        row["reason"] == "component_identity_not_established_across_spots"
        for row in center_rows
    )
    assert whole_band["availability"] == "available"
    assert whole_band["equal_spot_mean"] == pytest.approx(1996.0)


def test_statistics_use_retained_payloads_without_source_io_or_fitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_core import cpa_band
    from sers_core.cpa_statistics import summarize_cpa_batch
    import numpy as np

    case = scalar_case(tmp_path)

    def forbidden(*args: JsonValue, **kwargs: JsonValue) -> None:
        raise AssertionError("statistics attempted forbidden source I/O or numerical work")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(cpa_band, "_fit_model", forbidden)
    monkeypatch.setattr(np, "interp", forbidden)

    result = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    assert summaries(result, "effective_envelope_center_cm1")[0]["equal_spot_mean"] == 2006.0


def test_canonical_payload_is_immutable_and_hash_stable(tmp_path: Path) -> None:
    from sers_core.cpa_statistics import CPABatchStatistics, summarize_cpa_batch
    from sers_core.types import canonical_sha256

    case = scalar_case(tmp_path)
    first = summarize_cpa_batch(case.plan, case.band_results, records=case.records)
    second = summarize_cpa_batch(case.plan, case.band_results, records=case.records)

    assert isinstance(first, CPABatchStatistics)
    assert first.schema_version == "sers-cpa-batch-statistics/v1"
    assert first.payload == second.payload
    assert first.statistics_sha256 == second.statistics_sha256
    assert first.statistics_sha256 == canonical_sha256(first.payload)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        first.statistics_sha256 = "0" * 64
    with pytest.raises(TypeError):
        first.payload[0] = ("changed", None)

    payload = plain(first.payload)
    assert set(payload) == {
        "schema_version",
        "dependencies",
        "counts",
        "units",
        "intake_exclusions",
        "selection",
        "summaries",
    }
    assert payload["counts"]["record_band_units"] == 3
    assert payload["counts"]["native_points_are_acquisitions"] is False


def test_statistics_constructor_owns_nested_mutables_in_tuple_map() -> None:
    from sers_core.cpa_statistics import CPABatchStatistics
    from sers_core.types import canonical_sha256

    items = [{"value": 1}]
    payload = (
        ("items", items),
        ("schema_version", "sers-cpa-batch-statistics/v1"),
    )
    result = CPABatchStatistics(
        "sers-cpa-batch-statistics/v1",
        payload,
        canonical_sha256(payload),
    )

    items[0]["value"] = 2
    items.append({"value": 3})

    assert plain(result.payload)["items"] == [{"value": 1}]
    assert canonical_sha256(result.payload) == result.statistics_sha256
