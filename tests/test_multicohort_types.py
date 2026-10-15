"""Contract tests for the descriptive multi-cohort comparison types (phase 2, WP0)."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from sers_core.multicohort_types import (
    A_LABEL,
    C_LABEL,
    NO_METAL_FOLDER_GROUP,
    CohortEntry,
    CohortProjection,
    ComparisonRequest,
    ComponentSlope,
    ItemStatus,
    QuantitySummary,
    RecordObservable,
    ReferenceEntry,
    ReferenceRow,
    RegionProjection,
    SpotQuantities,
    _Contract,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _cohort(**overrides: object) -> CohortEntry:
    cohort = CohortEntry(
        cohort_id="20260804|BN EG|Au|NO_SERIES_FOLDER",
        molecule="BN EG",
        metal_folder_label="Au",
        date="20260804",
        source_dir="NIR/20260804/Au/BN",
        member_paths=("SPOTA1/bn -0.1V.asc", "SPOTA1/bn 0.0V.asc", "SPOTA1/bn OCV.asc"),
        plan_source="decided_file",
        plan_path="plans/bn.json",
        plan_sha256=SHA_A,
    )
    return replace(cohort, **overrides)


def _request_fixture() -> ComparisonRequest:
    bn = _cohort()
    cpa = _cohort(
        cohort_id="20250911|CPA EG|Ag|NO_SERIES_FOLDER",
        molecule="CPA EG",
        metal_folder_label="Ag",
        date="20250911",
        source_dir="NIR/20250911/Ag/CPA",
        member_paths=("SPOTA1/cpa -0.6V.asc",),
        plan_source="automatic",
        plan_path=None,
        plan_sha256=None,
    )
    in_cohort = ReferenceEntry(
        reference_id="ref-bn-ocv",
        molecule="BN EG",
        metal_folder_label="Au",
        date="20260804",
        source_dir="NIR/20260804/Au/BN",
        member_paths=("SPOTA1/bn OCV.asc",),
        voltage_kinds=("ocv",),
        in_cohort_id=bn.cohort_id,
    )
    standalone = ReferenceEntry(
        reference_id="ref-4ab-none",
        molecule="4AB EG",
        metal_folder_label=None,
        date="20260828",
        source_dir="NIR/20260828/4AB",
        member_paths=("SPOTA1/4ab plate 1800.asc",),
        voltage_kinds=("none",),
    )
    return ComparisonRequest(
        comparison_id="demo-D",
        profile_id="nir-cn-v1@63636fb98463",
        cohorts=(bn, cpa),
        references=(in_cohort, standalone),
        auto_policy="cli_auto_unambiguous",
        workers=2,
    )


def _spot(spot_id: str = "SPOT A") -> SpotQuantities:
    observables = (
        RecordObservable("r1", -0.1, 2224.5, 0.02, 1500.0, 12.0, 0.95, 0.008),
        RecordObservable("r2", 0.0, 2224.9, 0.02, 1650.0, 11.0, 1.05, 0.007),
        RecordObservable(
            "r3", 0.1, None, None, None, None, None, None, reason="fit_failed"
        ),
    )
    return SpotQuantities(
        spot_id=spot_id,
        record_count=3,
        observables=observables,
        c_slope_ols=4.0,
        c_slope_ols_se=None,
        c_slope_wls=4.1,
        c_slope_wls_se=None,
        c_slope_n=2,
        c_slope_reason="no_residual_degrees_of_freedom",
        centre_slopes=(
            ComponentSlope(
                1, 2210.4, "cand-1", "comp-1", "slope_included", 9, 3.2, 0.4
            ),
            ComponentSlope(
                2,
                2226.0,
                "cand-2",
                "comp-2",
                "slope_ci_unavailable",
                9,
                1.1,
                None,
                reason="covariance_unavailable",
            ),
        ),
        rel_a_denominator=1575.0,
        rel_a_denominator_members=("r1", "r2", "r3"),
        rel_a_n_valid=2,
        rel_a_reason=None,
        shape_x_cm1=(2200.0, 2200.65, 2201.3),
        shape_y=(0.1, 0.5, 1.0),
        shape_scale=1800.0,
        shape_n_potentials=2,
        shape_reason=None,
    )


def _projection() -> CohortProjection:
    region = RegionProjection(
        region_id="region-1",
        window_cm1=(2200.0, 2249.5723),
        component_count=2,
        spots=(_spot(),),
        summaries=(
            QuantitySummary("c_slope_ols", None, 4.0, 4.0, 4.0, 1, 1),
            QuantitySummary("centre_slope", 1, 3.2, 3.2, 3.2, 1, 1),
            QuantitySummary("c_slope_wls", None, None, None, None, 0, 1),
        ),
    )
    return CohortProjection(
        cohort_id="20260804|BN EG|Au|NO_SERIES_FOLDER",
        molecule="BN EG",
        metal_folder_label="Au",
        date="20260804",
        regions=(region,),
        plan_sha256=SHA_A,
        profile_sha256=SHA_B,
        source_record_ids=("r1", "r2", "r3"),
        source_raw_sha256=(SHA_A, SHA_B, SHA_A),
        rel_a_convention="replicate_first",
    )


def _reference_row(**overrides: object) -> ReferenceRow:
    row = ReferenceRow(
        owner_id="ref-bn-ocv",
        record_id="SPOTA1/bn OCV.asc",
        raw_sha256=SHA_A,
        kind="ocv",
        label="OCV",
        spot_id="SPOT A",
        region_id="region-1",
        fit_status="fit_success",
        centre_cm1=2225.23,
        centre_se_cm1=0.05,
        c_cm1=2226.29,
        c_se_cm1=0.03,
        a=36165.0,
        a_se=120.0,
        a_rel=None,
        a_rel_reason="no_applied_series",
        native_x_cm1=(2200.0, 2200.65),
        normalised_y=(0.2, 1.0),
    )
    return replace(row, **overrides)


def _round_trip(contract: _Contract) -> _Contract:
    kind = type(contract)
    text = contract.canonical_json()
    restored = kind.from_dict(json.loads(text))
    assert restored == contract
    assert restored.canonical_json() == text
    assert restored.content_sha256() == contract.content_sha256()
    return restored


@pytest.mark.parametrize(
    "factory",
    [
        _request_fixture,
        _projection,
        _reference_row,
        lambda: ItemStatus(
            "cohort-1",
            "cohort",
            "needs_analyst_decision",
            ("ambiguous_model",),
            "drafts/c1.json",
        ),
        lambda: ItemStatus("cohort-2", "cohort", "pending"),
    ],
)
def test_contracts_round_trip_through_canonical_json(factory) -> None:
    _round_trip(factory())


def test_canonical_json_is_sorted_compact_and_finite() -> None:
    text = _request_fixture().canonical_json()
    payload = json.loads(text)
    assert text == json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert payload["schema_version"] == 1
    assert payload["c_window"] == "region"
    assert payload["rel_a_convention"] == "replicate_first"


def test_reviewed_profile_opt_in_preserves_legacy_request_bytes() -> None:
    request = _request_fixture()
    legacy = request.canonical_json()
    assert "reviewed_per_cohort_profiles" not in json.loads(legacy)
    assert ComparisonRequest.from_json(legacy).canonical_json() == legacy
    reviewed = replace(
        request,
        cohorts=tuple(replace(cohort, plan_source="decided_file", plan_path="plan.json",
                              plan_sha256=SHA_A) for cohort in request.cohorts),
        reviewed_per_cohort_profiles=True,
    )
    assert reviewed.to_dict()["reviewed_per_cohort_profiles"] is True
    assert ComparisonRequest.from_json(reviewed.canonical_json()) == reviewed
    automatic = replace(request.cohorts[0], plan_source="automatic", plan_path=None, plan_sha256=None)
    with pytest.raises(ValueError):
        replace(request, cohorts=(automatic,), references=(), reviewed_per_cohort_profiles=True)


def test_contracts_are_frozen() -> None:
    row = _reference_row()
    with pytest.raises(FrozenInstanceError):
        setattr(row, "kind", "none")


@pytest.mark.parametrize("potential", [0.0, -0.1, 0, np.float64(0.0)])
def test_reference_row_rejects_any_numeric_potential(potential: object) -> None:
    with pytest.raises(ValueError, match="never carries a potential"):
        _reference_row(potential_v=potential)
    payload = _reference_row().to_dict()
    assert payload["potential_v"] is None
    payload["potential_v"] = (
        potential if not isinstance(potential, np.floating) else float(potential)
    )
    with pytest.raises(ValueError, match="never carries a potential"):
        ReferenceRow.from_dict(payload)


def test_reference_row_label_follows_kind() -> None:
    assert (
        _reference_row(kind="none", label="no potential recorded").label
        == "no potential recorded"
    )
    with pytest.raises(ValueError, match="labelled"):
        _reference_row(kind="none", label="OCV")
    with pytest.raises(ValueError, match="labelled"):
        _reference_row(kind="ocv", label="open-circuit potential")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_numbers_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        RecordObservable("r1", 0.0, bad, None, 1.0, None, None, None, reason="x")
    with pytest.raises(ValueError, match="finite"):
        _reference_row(centre_cm1=bad)
    with pytest.raises(ValueError, match="finite"):
        replace(_spot(), shape_y=(0.1, bad, 1.0))
    payload = _projection().to_dict()
    payload["regions"][0]["window_cm1"] = [2200.0, bad]
    with pytest.raises(ValueError, match="finite"):
        CohortProjection.from_dict(payload)
    nan_text = (
        _request_fixture()
        .canonical_json()
        .decode("utf-8")
        .replace('"workers":2', '"workers":NaN')
    )
    with pytest.raises(ValueError):
        ComparisonRequest.from_json(nan_text)


def test_metal_confirmed_defaults_false_and_folder_groups_stay_literal() -> None:
    request = _request_fixture()
    assert all(item.metal_confirmed is False for item in request.cohorts)
    assert all(item.metal_confirmed is False for item in request.references)
    assert _projection().metal_confirmed is False
    assert _cohort(metal_folder_label="Au2").metal_group == "Au2"
    assert request.references[1].metal_group == NO_METAL_FOLDER_GROUP
    with pytest.raises(ValueError, match="boolean"):
        _cohort(metal_confirmed="yes")


def test_request_rejects_shared_members_and_foreign_in_cohort_references() -> None:
    request = _request_fixture()
    bn, cpa = request.cohorts
    with pytest.raises(ValueError, match="more than one cohort"):
        replace(request, cohorts=(bn, replace(cpa, member_paths=bn.member_paths[:1])))
    with pytest.raises(ValueError, match="Duplicate cohort_id"):
        replace(request, cohorts=(bn, bn), references=())
    stray = replace(request.references[0], member_paths=("SPOTB1/other OCV.asc",))
    with pytest.raises(ValueError, match="members of that cohort"):
        replace(request, references=(stray,))
    other_metal = replace(request.references[0], metal_folder_label="Ag")
    with pytest.raises(ValueError, match="share its cohort"):
        replace(request, references=(other_metal,))
    owned = replace(request.references[1], member_paths=(bn.member_paths[0],))
    with pytest.raises(ValueError, match="already a cohort member"):
        replace(request, references=(owned,))


def test_request_fixes_window_rule_and_plan_source_bindings() -> None:
    request = _request_fixture()
    for field_name, value in (
        ("c_window", "W_full"),
        ("rel_a_convention", "pooled"),
        ("auto_policy", "always"),
    ):
        with pytest.raises(ValueError, match=field_name):
            replace(request, **{field_name: value})
    with pytest.raises(ValueError, match="plan_sha256"):
        _cohort(plan_sha256=None)
    with pytest.raises(ValueError, match="automatic cohort"):
        _cohort(plan_source="automatic")
    with pytest.raises(ValueError, match="workers"):
        replace(request, workers=0)
    payload = request.to_dict()
    payload["pooled_estimate"] = 1.0
    with pytest.raises(ValueError, match="unknown"):
        ComparisonRequest.from_dict(payload)


def test_unavailable_values_require_reasons_never_zero() -> None:
    with pytest.raises(ValueError, match="requires a reason"):
        RecordObservable("r1", 0.0, None, None, 10.0, None, 1.0, None)
    with pytest.raises(ValueError, match="c_slope_reason"):
        replace(_spot(), c_slope_reason=None)
    with pytest.raises(ValueError, match="denominator"):
        replace(_spot(), rel_a_denominator=0.0)
    with pytest.raises(ValueError, match="no standard error"):
        ComponentSlope(
            1,
            2210.0,
            "c",
            "k",
            "slope_ineligible_insufficient_voltage",
            2,
            1.0,
            0.1,
            reason="n<3",
        )
    with pytest.raises(ValueError, match="reason"):
        ItemStatus("cohort-1", "cohort", "failed")
    with pytest.raises(ValueError, match="draft_path"):
        ItemStatus("cohort-1", "cohort", "resolved", draft_path="drafts/c1.json")
    with pytest.raises(ValueError, match="no values"):
        QuantitySummary("c_slope_ols", None, 0.0, 0.0, 0.0, 0, 3)


def test_projection_labels_are_region_window_not_protocol_v21() -> None:
    projection = _projection()
    assert (
        (projection.c_label, projection.a_label)
        == (C_LABEL, A_LABEL)
        == ("region-window C", "region-window A")
    )
    with pytest.raises(ValueError, match="labels"):
        replace(projection, c_label="protocol v2.1 C")
