"""Typed uncertainty projection in reviewed A and C outputs (SPEC-UPDATE-001).

The characterization literals were computed once at commit 9b7427b (the v1
writers) and are pasted here; they pin the v1 behavior that v2 must preserve.
PDF bytes embed a creation timestamp and are therefore never pinned; PNG,
CSV, and reference digests are deterministic.
"""

from __future__ import annotations

import csv
from dataclasses import replace
import io
import json
from hashlib import sha256
from pathlib import Path

import pytest

from sers_core import _reviewed_uncertainty as registry
from sers_core import reviewed_a_publication as api
from sers_core import reporting
from sers_core.config import analysis_plan_content_sha256
from sers_core.scenarios import analysis_plan_to_dict, archived_analysis_plan_from_dict
from sers_core.potential_response_reporting import (
    PotentialFigureSelection,
    PotentialFigureSpec,
    build_c_references,
    prepare_potential_response_figure,
    prepare_potential_response_figure_data,
)
from sers_core.potential_response_types import PotentialResponseResult
from sers_core.publication_export import FixedPageSpec
from sers_core.reporting import build_a_references
from sers_core.types import canonical_sha256, freeze_json_mapping
import tests.test_potential_response_reporting as c_fixtures
from tests.test_reporting import _a_reference_result

# ---------------------------------------------------------------------------
# Frozen v1 contracts (literal on purpose: a later writer change must not
# redefine what v1 meant).
# ---------------------------------------------------------------------------

C_V1_COLUMNS = (
    "source_id",
    "spot_id",
    "group_id",
    "model_id",
    "observable",
    "unit",
    "status",
    "reason",
    "uncertainty_method",
    "uncertainty_kind",
    "uncertainty_scope",
    "confidence_level",
    "scale_factor",
    "uncertainty_value",
    "lower",
    "upper",
    "observable_value",
    "axis_x_cm1",
    "voltage_V",
    "role_id",
    "candidate_id",
    "ratio_numerator",
    "ratio_denominator",
    "feature",
    "binding_kind",
    "scope_binding",
)
C_V1_UNCERTAINTY_COLUMNS = (
    "uncertainty_method",
    "uncertainty_kind",
    "uncertainty_scope",
    "confidence_level",
    "scale_factor",
    "uncertainty_value",
    "lower",
    "upper",
)
A_V1_COLUMNS = (
    "series",
    "region_id",
    "record_id",
    "model_id",
    "component_index",
    "potential_v",
    "x",
    "y",
    "standard_error",
    "uncertainty_status",
    "unavailable_reason",
    "status",
    "track_id",
)

# Computed at 9b7427b with the fixtures below.  ``prepared_sha256`` uses the
# placeholder assets of ``_prepared_data_fixture`` so that it is reproducible.
C_V1 = {
    "native_fit_residual": {
        "result_sha256": "662fcae9e51f552e9d87293ffead3daf59a58eb4faeb182c660091b6e6337a06",
        "evidence_sha256": "e30e75aa1199c8c7d2830ae599a5b1a353bcd157fa13fe355fb0e76603a1d9a0",
        "prepared_sha256": "29e9164b9e806bcc1a4b18734186655baf16870cbf2baa7e3bd9a63ac993cf79",
        "csv_sha256": "277f4b4e2c8079d6818ed9892a680c5e3812070bef8e2770952c8908889277cb",
        "row_count": 48,
        "png_sha256": "76a92e34f8efaca291721e5dea52c752188f3d88a99661202fd1a8e1265f91c6",
    },
    "voltage_trajectories": {
        "result_sha256": "f1460debcee8e6d8f256fc853b09836940f80d85a8218d407135cb0ae0845131",
        "evidence_sha256": "17196b16278b103efe86b4cdacb0746b3b97f944558483b611130f8dbbeeef2d",
        "prepared_sha256": "0cdd2f2588ec0be0d4f0cd140502efb96888b1d0d9a457e98a7bdf82820fae2e",
        "csv_sha256": "2a423a918c7364ebf24b3dda24e7e6f402c3822212b4cb4f1bd1ae373925432f",
        "row_count": 6,
        "png_sha256": "f0aac333b06cd9eb3d43831e4c6900cd9bf1d76c8ee83a80d8e9abc51fcf5741",
    },
    "area_component": {
        "result_sha256": "d8159f25ff9d4b240285d755ca150c322138294f800a643cb336c8ee37232f0e",
        "evidence_sha256": "304624bcfbef9178e3566b9f2ac4833afd471d0916842e86a4f638b3b0b9c6de",
        "prepared_sha256": "fe39f5bac991a0874213352dae9849cf24d661bbd344344b69ca75dd44f1d3e3",
        "csv_sha256": "4137d6d0ea5f1e109a625b614a4ea64ef6b235c7afa47fa093893b73459638fd",
        "row_count": 2,
        "png_sha256": "21de8f7c859a90c7b6d9b83e82d9b79d81cdcb2eb9a69cda0485eda395af5850",
    },
    "area_ratio": {
        "result_sha256": "d8159f25ff9d4b240285d755ca150c322138294f800a643cb336c8ee37232f0e",
        "evidence_sha256": "304624bcfbef9178e3566b9f2ac4833afd471d0916842e86a4f638b3b0b9c6de",
        "prepared_sha256": "3363a1c357a1f25b9972a5bada974141136c2158efc00fabbaf0f5e27925cefe",
        "csv_sha256": "99d56963ee67f181a273a1b0d4413db8a335cac47d557a8dee387fdee55df7da",
        "row_count": 2,
        "png_sha256": "ca277839f79598af7a4c48b416518453b486ab973631a75acdea328b19e3a122",
    },
    "counterfactual_shapley": {
        "result_sha256": "a905b0ec717bcab673eab7499ad800a6521d848c0aa133a398fb1987e6d6c726",
        "evidence_sha256": "430719cdae598734730c75c07cfff9acdf8dfa6f79bea1b51d6039d3a21ecdb8",
        "prepared_sha256": "26a28f0e585d5091a7593de2c321cc7337e327bfbe7009a8033cb9a2db9556b5",
        "csv_sha256": "7b0d9cb583eae23606c53a3589087ac2c527a20990d0e5da72300976e7a7b6cc",
        "row_count": 9,
        "png_sha256": "887d442510625778fdb83b22cadbd62ff2f24563b5c5695b80eae59f03ceb6ca",
    },
}
A_RESULT_SHA256 = "756886efb417266757feed341081a95da3e212637ef278c516bc95ba905c6b4b"
A_EVIDENCE_SHA256 = "c405c8f7a03474a1995a8f435206fb380dc824f6a881b05cf0824d1d92b6e13a"
A_V1 = {
    "native_fit_residual": {
        "prepared_sha256": "5416f0903c599b0fc42d2405e6fc08953e4fcd0f153db4f7bae4f966f0752c4f",
        "csv_sha256": "1c5f765cc0bfe7aeb8392c7f7b9604fce47d7de0aa8b3b0901c60ba8c413f34c",
        "row_count": 405,
        "png_sha256": "ebaf292cf64f06fd7e2105e58d8289a643a54275a497995e7c46c2e9420a2e77",
    },
    "potential_position_intensity": {
        "prepared_sha256": "4d8f3247ac2f1e2c09d5d8bf2080c521971cdaf11b21d718eb277f69adbc1591",
        "csv_sha256": "e5e11edd998f5d9b3596aa3a49f0b6b808798f8ecffca6ee77e418ceb26f6c6e",
        "row_count": 4,
        "png_sha256": "97f696ebc5deaca635e65361b9e9e9413bb5dc0ffe55ca3dda92d85ee2a3f63c",
    },
    "area_fwhm": {
        "prepared_sha256": "298e5af148b0159f196c06383abbcc54d1af584f7da7b002f5aeb0739b2c2bb5",
        "csv_sha256": "45f728fc864ccfb1af87a0af49200448846bd83f5a44cb0d0c27fe4b5dbb7701",
        "row_count": 4,
        "png_sha256": "8c56ae53c542f64b84e2f58f743a34e475dae08ed294fb7452623a93da5144a1",
    },
}
A_FIXTURE_PATH = "characterization/source.asc"


# ---------------------------------------------------------------------------
# Fixtures and v1 views
# ---------------------------------------------------------------------------


def _area_spec() -> PotentialFigureSpec:
    return PotentialFigureSpec.for_figure(
        "area_widths",
        page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )


C_CASES = {
    "native_fit_residual": (
        c_fixtures._prepared_reviewed_payload,
        PotentialFigureSelection("native_fit_residual", "group-0", "R", "synthetic-1"),
        lambda: c_fixtures._figure_spec(85.0, 100.0),
    ),
    "voltage_trajectories": (
        c_fixtures._voltage_trajectories_reviewed_payload,
        c_fixtures._voltage_trajectory_selection(),
        c_fixtures._voltage_trajectory_figure_spec,
    ),
    "area_component": (
        c_fixtures._area_width_reviewed_payload,
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        ),
        _area_spec,
    ),
    "area_ratio": (
        c_fixtures._area_width_reviewed_payload,
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            ratio_numerator="CC_low",
            ratio_denominator="CC_mid",
        ),
        _area_spec,
    ),
    "counterfactual_shapley": (
        c_fixtures._selected_counterfactual_reviewed_payload,
        PotentialFigureSelection(
            "counterfactual_shapley", "group-1", "RS", "synthetic-target"
        ),
        c_fixtures._counterfactual_figure_spec,
    ),
}


def c_v1_view(csv_bytes: bytes) -> bytes:
    """Project C reviewed CSV bytes of any version onto the frozen v1 contract.

    SPOT-summary rows are v2 additions and are dropped; the v2 uncertainty
    columns are dropped; the eight v1 uncertainty columns are null by the v1
    contract.  Applied to v1 bytes this is the identity.
    """
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(C_V1_COLUMNS)
    for row in rows:
        if row["binding_kind"] == "spot_summary":
            continue
        writer.writerow(
            [
                "" if name in C_V1_UNCERTAINTY_COLUMNS else row[name]
                for name in C_V1_COLUMNS
            ]
        )
    return stream.getvalue().encode("utf-8")


def a_v1_view(csv_bytes: bytes) -> bytes:
    """Project A reviewed CSV bytes of any version onto the v1 columns."""
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(A_V1_COLUMNS)
    for row in rows:
        writer.writerow([row[name] for name in A_V1_COLUMNS])
    return stream.getvalue().encode("utf-8")


def a_v1_prepared_sha256(prepared: api.PreparedAFigure) -> str:
    """Recompute the A prepared descriptor digest over the v1 row fields only."""
    return canonical_sha256(
        {
            "selection": prepared.selection.to_dict(),
            "spec": api._spec_dict(prepared.spec),
            "result_sha256": prepared.result_ref.sha256,
            "evidence_sha256": prepared.evidence_ref.sha256,
            "rows": [
                {name: getattr(row, name) for name in A_V1_COLUMNS}
                for row in prepared.rows
            ],
            "assets": [asset.to_dict() for asset in prepared.assets],
        }
    )


def _c_placeholder_prepared(case: str):
    factory, selection, _spec = C_CASES[case]
    return c_fixtures._prepared_data_fixture(factory(), selection)


def _a_result():
    """Reconstruct the pre-v2 historical fixture, then authenticate its v1 plan."""
    result = _a_reference_result(A_FIXTURE_PATH)
    plan = result.plan
    recommendation = plan.recommendations[0]
    legacy = replace(
        recommendation,
        assessment_input_sha256=None,
        assessments=tuple(
            replace(
                assessment, aicc=21.0 + index, eligible=index == 2,
                rejection_reasons=() if index == 2 else ("not_selected",),
                fit_status=None, warning_codes=(),
            )
            for index, assessment in enumerate(recommendation.assessments)
        ),
    )
    plan = replace(
        plan, schema_version=1,
        candidates=replace(plan.candidates, candidates=()),
        selected_regions=(replace(plan.selected_regions[0], candidate_ids=()),),
        recommendations=(legacy,),
    )
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    context = reporting._plain_json(result.producer_context)
    context["producer_policy_version"] = "sers-a-producer-policy/v1"
    result.plan = archived_analysis_plan_from_dict(analysis_plan_to_dict(plan))
    result.region_results[0].region = result.plan.selected_regions[0]
    result.region_results[0].recommendation = legacy
    result.producer_context = freeze_json_mapping(context)
    return result


def _a_selection(result, family: str) -> api.AFigureSelection:
    return api.AFigureSelection(
        figure_id=family,
        region_id="region-a",
        model_id="pseudo_voigt/2",
        record_ids=(result.raw_records[0].filepath,),
        component_indices=(0, 1),
    )


def _a_placeholder_prepared(family: str) -> api.PreparedAFigure:
    result = _a_result()
    references = build_a_references(result)
    selection = _a_selection(result, family)
    return api.PreparedAFigure(
        selection,
        FixedPageSpec(180, 180),
        references.result_ref,
        references.evidence_ref,
        api._resolved_rows(result, selection),
        (
            api.PreparedAFigureAsset("pdf", b"prepared-pdf"),
            api.PreparedAFigureAsset("png", b"prepared-png"),
        ),
    )


# ---------------------------------------------------------------------------
# PRESERVE: characterization of the v1 behavior (TASK-001 / TASK-002)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(C_CASES))
def test_characterize_c_refs_prepared_and_v1_csv_view(case: str) -> None:
    expected = C_V1[case]
    prepared = _c_placeholder_prepared(case)
    data = prepare_potential_response_figure_data(prepared)

    assert prepared.result_sha256 == expected["result_sha256"]
    assert prepared.evidence_sha256 == expected["evidence_sha256"]
    # C prepared_sha256 does not cover the CSV, so v2 leaves it unchanged.
    assert prepared.prepared_sha256 == expected["prepared_sha256"]
    view = c_v1_view(data.csv_bytes)
    assert sha256(view).hexdigest() == expected["csv_sha256"]
    assert view.decode("utf-8").count("\r\n") - 1 == expected["row_count"]


@pytest.mark.parametrize("case", sorted(C_CASES))
def test_characterize_c_figure_png_bytes_are_unchanged(case: str) -> None:
    factory, selection, spec = C_CASES[case]
    references = build_c_references(PotentialResponseResult(factory()))
    prepared = prepare_potential_response_figure(references, selection, spec())

    assert references.result_ref.sha256 == C_V1[case]["result_sha256"]
    assert references.evidence_ref.sha256 == C_V1[case]["evidence_sha256"]
    png = next(asset for asset in prepared.assets if asset.format == "png")
    assert sha256(png.data).hexdigest() == C_V1[case]["png_sha256"]


@pytest.mark.parametrize("family", sorted(A_V1))
def test_characterize_a_refs_rows_and_v1_csv_view(family: str) -> None:
    expected = A_V1[family]
    prepared = _a_placeholder_prepared(family)
    data = api.prepare_a_figure_data(prepared)

    assert prepared.result_ref.sha256 == A_RESULT_SHA256
    assert prepared.evidence_ref.sha256 == A_EVIDENCE_SHA256
    assert len(prepared.rows) == expected["row_count"]
    assert a_v1_prepared_sha256(prepared) == expected["prepared_sha256"]
    assert sha256(a_v1_view(data.csv_bytes)).hexdigest() == expected["csv_sha256"]


@pytest.mark.parametrize("family", sorted(A_V1))
def test_characterize_a_figure_png_bytes_are_unchanged(family: str) -> None:
    result = _a_result()
    references = build_a_references(result)
    prepared = api.prepare_a_figure(
        result, references, _a_selection(result, family), FixedPageSpec(180, 180)
    )
    assert prepared.result_ref.sha256 == A_RESULT_SHA256
    assert sha256(prepared.asset("png")).hexdigest() == A_V1[family]["png_sha256"]


# ---------------------------------------------------------------------------
# TASK-003: closed uncertainty registry
# ---------------------------------------------------------------------------


def test_registry_is_frozen_versioned_and_uses_approved_tokens() -> None:
    sources = registry.REVIEWED_UNCERTAINTY_SOURCES
    assert registry.REVIEWED_UNCERTAINTY_REGISTRY_VERSION == (
        "sers-reviewed-uncertainty-registry/v1"
    )
    with pytest.raises(TypeError):
        sources["new"] = sources["c.spot_summary.sem"]  # type: ignore[index]
    assert {
        name: (item.kind, item.method, item.scope) for name, item in sources.items()
    } == {
        "c.spot_summary.sd_ddof1": (
            "standard_deviation",
            "sample_sd_ddof1",
            "between_source_spot",
        ),
        "c.spot_summary.sem": (
            "standard_error",
            "sample_sem_ddof1",
            "between_source_spot",
        ),
        "c.spot_summary.t_ci": (
            "confidence_interval",
            "student_t_interval",
            "between_source_spot",
        ),
        "c.family_observable": ("unavailable", None, None),
        "a.fit_parameter_se": (
            "standard_error",
            "conditional_fit_covariance_diagonal_se",
            "conditional_local",
        ),
        "a.propagated_quantity_se": (
            "standard_error",
            "conditional_fit_covariance_jacobian_propagation",
            "conditional_local",
        ),
        "a.curve_point": ("not_applicable", None, None),
    }
    source_text = Path(registry.__file__).read_text(encoding="utf-8")
    assert "1.96" not in source_text
    assert ".ppf" not in source_text


@pytest.mark.parametrize(
    "source",
    ["c.spot_summary.sd_ddof1", "c.spot_summary.sem", "a.fit_parameter_se"],
)
def test_registry_se_and_sd_never_carry_level_endpoints_or_scale(source: str) -> None:
    for value in (0.0, 0.8, 12.5):
        typed = registry.typed_uncertainty(source, value=value)
        assert typed.status == "available"
        assert typed.value == value
        assert (typed.confidence_level, typed.lower, typed.upper) == (None, None, None)
        assert typed.scale_factor is None
    zero = registry.typed_uncertainty(source, value=0.0)
    assert zero.kind == registry.REVIEWED_UNCERTAINTY_SOURCES[source].kind
    for forbidden in (
        {"confidence_level": 0.95},
        {"lower": 0.0},
        {"upper": 1.0},
    ):
        with pytest.raises(ValueError, match="never carry"):
            registry.typed_uncertainty(source, value=1.0, **forbidden)
    with pytest.raises(ValueError, match="requires a stored reason"):
        registry.typed_uncertainty(source)
    missing = registry.typed_uncertainty(source, reason="unavailable_sd_sem")
    assert (missing.kind, missing.status, missing.reason) == (
        "unavailable",
        "unavailable",
        "unavailable_sd_sem",
    )
    assert missing.value is None
    with pytest.raises(ValueError, match="negative"):
        registry.typed_uncertainty(source, value=-1.0)
    with pytest.raises(ValueError, match="finite"):
        registry.typed_uncertainty(source, value=float("nan"))
    with pytest.raises(ValueError, match="finite number"):
        registry.typed_uncertainty(source, value=True)


def test_registry_interval_keeps_stored_level_zero_width_and_nulls_unavailable_level() -> (
    None
):
    typed = registry.typed_uncertainty(
        "c.spot_summary.t_ci", lower=1.2, upper=3.4, confidence_level=0.9
    )
    assert (typed.kind, typed.confidence_level, typed.lower, typed.upper) == (
        "confidence_interval",
        0.9,
        1.2,
        3.4,
    )
    assert typed.value is None and typed.scale_factor is None
    flat = registry.typed_uncertainty(
        "c.spot_summary.t_ci", lower=2.0, upper=2.0, confidence_level=0.95
    )
    assert flat.lower == flat.upper == 2.0
    unavailable = registry.typed_uncertainty(
        "c.spot_summary.t_ci",
        confidence_level=0.95,
        reason="unavailable_single_or_missing_spot_variance",
    )
    assert unavailable.kind == "unavailable"
    assert unavailable.confidence_level is None
    with pytest.raises(ValueError, match="stored confidence level"):
        registry.typed_uncertainty("c.spot_summary.t_ci", lower=1.0, upper=2.0)
    with pytest.raises(ValueError, match="both endpoints"):
        registry.typed_uncertainty(
            "c.spot_summary.t_ci", lower=1.0, confidence_level=0.95
        )
    with pytest.raises(ValueError, match="no scalar"):
        registry.typed_uncertainty("c.spot_summary.t_ci", value=1.0)
    with pytest.raises(ValueError, match="invalid level or endpoint order"):
        registry.typed_uncertainty(
            "c.spot_summary.t_ci", lower=3.0, upper=2.0, confidence_level=0.95
        )


def test_registry_rejects_unknown_sources_and_direct_invariant_violations() -> None:
    with pytest.raises(ValueError, match="Unregistered"):
        registry.typed_uncertainty("c.bootstrap.quantile", value=1.0)
    valid = registry.typed_uncertainty("c.spot_summary.sem", value=0.5)
    fields = {
        name: getattr(valid, name) for name in registry.TypedUncertainty.__slots__
    }
    for change, match in (
        ({"scale_factor": 1.96}, "scale factor"),
        ({"confidence_level": 0.95}, "never carry"),
        ({"kind": "confidence_interval"}, "differs from its registered source"),
        ({"method": "sample_sem"}, "differ from the registry"),
        ({"scope": "between_spot"}, "differ from the registry"),
    ):
        with pytest.raises(ValueError, match=match):
            registry.TypedUncertainty(**{**fields, **change})
    family = registry.typed_uncertainty("c.family_observable")
    assert (family.kind, family.method, family.scope, family.reason) == (
        "unavailable",
        None,
        None,
        "no_stored_uncertainty_for_observable",
    )
    with pytest.raises(ValueError, match="no stored uncertainty value"):
        registry.typed_uncertainty("c.family_observable", value=0.0)
    with pytest.raises(ValueError, match="accepts no values"):
        registry.typed_uncertainty("a.curve_point", reason="x")


@pytest.mark.parametrize(
    ("series", "method"),
    [
        ("center_cm1", "conditional_fit_covariance_diagonal_se"),
        ("height", "conditional_fit_covariance_diagonal_se"),
        ("area", "conditional_fit_covariance_jacobian_propagation"),
        ("fwhm_cm1", "conditional_fit_covariance_jacobian_propagation"),
    ],
)
def test_registry_a_rows_map_series_and_legacy_status(series: str, method: str) -> None:
    se = registry.a_row_uncertainty(series, "conditional_local_1se", 0.3, None)
    assert (se.kind, se.method, se.scope, se.confidence_level, se.scale_factor) == (
        "standard_error",
        method,
        "conditional_local",
        None,
        None,
    )
    missing = registry.a_row_uncertainty(
        series, "unavailable", None, "rank_deficient_covariance"
    )
    assert (missing.kind, missing.method, missing.reason) == (
        "unavailable",
        method,
        "rank_deficient_covariance",
    )
    for status, error, reason in (
        ("conditional_local_1se", None, None),
        ("conditional_local_1se", 0.3, "reason"),
        ("unavailable", 0.3, "reason"),
        ("unavailable", None, None),
        ("not_applicable", None, None),
        ("available", 0.3, None),
    ):
        with pytest.raises(ValueError):
            registry.a_row_uncertainty(series, status, error, reason)


def test_registry_a_curve_points_are_not_applicable_only() -> None:
    for series in ("observed", "model", "residual", "component"):
        typed = registry.a_row_uncertainty(series, "not_applicable", None, None)
        assert (typed.kind, typed.method, typed.scope, typed.status) == (
            "not_applicable",
            None,
            None,
            "not_applicable",
        )
        with pytest.raises(ValueError):
            registry.a_row_uncertainty(series, "conditional_local_1se", 0.1, None)
        with pytest.raises(ValueError):
            registry.a_row_uncertainty(series, "not_applicable", 0.1, None)
    with pytest.raises(ValueError, match="no registered uncertainty"):
        registry.a_row_uncertainty("apex", "not_applicable", None, None)


# ---------------------------------------------------------------------------
# TASK-004 / TASK-005: C v2 family rows and SPOT-summary rows
# ---------------------------------------------------------------------------

_UNKNOWN_STRATUM = {
    "metal": "unknown",
    "compound": "unknown",
    "cohort": "unknown",
    "electrode_id": "unknown",
    "batch_id": "unknown",
}
_REPLICATION_CAVEAT = (
    "Descriptive source-SPOT summaries; physical independence must be "
    "established by acquisition metadata."
)
_NATIVE_SELECTION = PotentialFigureSelection(
    "native_fit_residual", "group-0", "R", "synthetic-1"
)


def _summary(**overrides: object) -> dict[str, object]:
    summary: dict[str, object] = {
        "status": "available",
        "scope": "within_source_spot_sweep_summary_then_equal_spot_weights",
        "n_expected": 4,
        "n_expected_known": 4,
        "n_unidentified_rows": 0,
        "unidentified_rows": [],
        "denominator_status": "declared_identified_spots",
        "n_used": 4,
        "missing": [],
        "missing_ids_reasons": [],
        "equal_spot_weights": True,
        "mean": 2.3,
        "arithmetic_mean": 2.3,
        "sd_ddof1": 0.8,
        "sem": 0.4,
        "single_spot_status": None,
        "scope_fields": list(_UNKNOWN_STRATUM),
        "calibrated_coverage": False,
        "replication_caveat": _REPLICATION_CAVEAT,
        "approved_band_only": False,
        "reml": {
            "status": "not_estimated_without_approved_band_random_effect_context",
            "tau": None,
            "mean": None,
            "variance": None,
        },
        "reml_mean": None,
        "reml_variance": None,
        "tau": None,
        "t_ci": {
            "status": "available",
            "confidence_level": 0.95,
            "lower": 1.2,
            "upper": 3.4,
            "df": 3,
        },
        "identity": dict(_UNKNOWN_STRATUM),
        "model_id": "R",
        "quantity": "center_cm1",
        "role": "CC_low",
        "voltage": 0.0,
        "reference_voltage": None,
        "rows": [],
        "units": "cm^-1",
        "quantity_scope": "conditional_observed_profile_not_mechanism_or_detection",
        "reference_covariance_status": None,
    }
    summary.update(overrides)
    return summary


def _with_spot_summaries(
    payload: dict[str, object], summaries: list[dict[str, object]]
) -> dict[str, object]:
    payload["diagnostics"] = {
        "scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "voltage_scope": {
            "status": "unavailable_missing_known_au_and_ag",
            "full_ranges": {},
            "overlap_status": "unavailable_missing_known_au_and_ag",
            "overlap_au_ag_range": None,
            "actual_common_au_ag_voltages": [],
            "actual_common_au_ag_range": None,
            "unknown_records": [],
            "endpoint_extrapolation": "not_estimated",
        },
        "ratio_comparison_policy": (
            "only_comparable_conditions_and_positive_detected_areas; unknowns_unavailable"
        ),
        "groups": [],
        "spot_summaries": summaries,
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
        "causal_status": "not_estimated",
    }
    return payload


def _csv_rows(csv_bytes: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))


def _native_data(summaries: list[dict[str, object]], selection=_NATIVE_SELECTION):
    payload = _with_spot_summaries(c_fixtures._prepared_reviewed_payload(), summaries)
    return prepare_potential_response_figure_data(
        c_fixtures._prepared_data_fixture(payload, selection)
    )


def _spot_rows(data) -> list[dict[str, str]]:
    return [
        row
        for row in _csv_rows(data.csv_bytes)
        if row["binding_kind"] == "spot_summary"
    ]


def test_c_v2_descriptor_and_family_rows_are_typed_unavailable() -> None:
    import sers_core.potential_response_reporting as prr

    assert (
        prr._REVIEWED_DATA_SCHEMA_VERSION == "sers-reviewed-potential-response-data/v2"
    )
    assert prr._REVIEWED_DATA_COLUMNS == (
        *C_V1_COLUMNS[: C_V1_COLUMNS.index("upper") + 1],
        "uncertainty_status",
        "uncertainty_reason",
        *C_V1_COLUMNS[C_V1_COLUMNS.index("upper") + 1 :],
    )
    for case in sorted(C_CASES):
        data = prepare_potential_response_figure_data(_c_placeholder_prepared(case))
        assert data.descriptor["schema_version"] == prr._REVIEWED_DATA_SCHEMA_VERSION
        assert data.descriptor["columns"] == list(prr._REVIEWED_DATA_COLUMNS)
        rows = _csv_rows(data.csv_bytes)
        assert rows and all(row["binding_kind"] != "spot_summary" for row in rows)
        for row in rows:
            # D-3: C native curve rows are unavailable (A curve rows are not_applicable).
            assert row["uncertainty_kind"] == "unavailable"
            assert row["uncertainty_status"] == "unavailable"
            assert row["uncertainty_reason"] == "no_stored_uncertainty_for_observable"
            assert all(
                row[name] == ""
                for name in (
                    "uncertainty_method",
                    "uncertainty_scope",
                    "confidence_level",
                    "scale_factor",
                    "uncertainty_value",
                    "lower",
                    "upper",
                )
            )
            assert row["group_id"] != ""


def test_c_spot_summary_interval_row_copies_the_stored_interval() -> None:
    data = _native_data([_summary()])
    rows = _spot_rows(data)
    assert [row["uncertainty_kind"] for row in rows] == [
        "standard_deviation",
        "standard_error",
        "confidence_interval",
    ]
    sd, sem, ci = rows
    assert (ci["uncertainty_method"], ci["uncertainty_scope"]) == (
        "student_t_interval",
        "between_source_spot",
    )
    assert (ci["confidence_level"], ci["lower"], ci["upper"]) == ("0.95", "1.2", "3.4")
    assert (ci["uncertainty_value"], ci["scale_factor"]) == ("", "")
    assert (ci["uncertainty_status"], ci["uncertainty_reason"]) == ("available", "")
    assert (sd["uncertainty_method"], sd["uncertainty_value"]) == (
        "sample_sd_ddof1",
        "0.8",
    )
    assert (sem["uncertainty_method"], sem["uncertainty_value"]) == (
        "sample_sem_ddof1",
        "0.4",
    )
    for row in rows:
        assert row["observable_value"] == "2.3"
        assert (row["group_id"], row["source_id"], row["spot_id"]) == ("", "", "")
        assert (row["model_id"], row["observable"], row["unit"]) == (
            "R",
            "center_cm1",
            "cm^-1",
        )
        assert (row["role_id"], row["voltage_V"], row["status"], row["reason"]) == (
            "CC_low",
            "0.0",
            "available",
            "",
        )
    scope = json.loads(ci["scope_binding"])
    assert scope["binding_kind"] == "spot_summary"
    assert scope["selection"] == _NATIVE_SELECTION.to_dict()
    assert scope["stratum"] == _UNKNOWN_STRATUM
    assert (scope["df"], scope["n_used"], scope["n_expected"]) == (3, 4, 4)
    assert scope["approved_band_only"] is False
    assert scope["calibrated_coverage"] is False
    assert scope["replication_caveat"] == _REPLICATION_CAVEAT
    assert scope["spot_independence"] == "not_established_by_producer"
    assert scope["stratum_rule"] == "producer_str_identity_missing_as_unknown"
    assert scope["requested_confidence_level"] is None
    assert scope["result_sha256"] == data.result_sha256
    assert scope["evidence_sha256"] == data.evidence_sha256
    # EC-6: the stored level is copied as-is, never normalized to 0.95.
    level_90 = _summary(
        t_ci={
            "status": "available",
            "confidence_level": 0.9,
            "lower": 1.5,
            "upper": 3.1,
            "df": 3,
        }
    )
    assert _spot_rows(_native_data([level_90]))[2]["confidence_level"] == "0.9"


def test_c_spot_summary_sd_only_keeps_kinds_separate_without_critical_values() -> None:
    summary = _summary(
        n_used=1,
        sd_ddof1=0.8,
        sem=None,
        single_spot_status="unavailable_sd_sem",
        t_ci={
            "status": "unavailable_single_or_missing_spot_variance",
            "confidence_level": 0.95,
            "lower": None,
            "upper": None,
            "df": 0,
        },
    )
    data = _native_data([summary])
    sd, sem, ci = _spot_rows(data)
    assert (sd["uncertainty_kind"], sd["uncertainty_value"]) == (
        "standard_deviation",
        "0.8",
    )
    assert (sd["confidence_level"], sd["lower"], sd["upper"]) == ("", "", "")
    assert (sem["uncertainty_kind"], sem["uncertainty_reason"]) == (
        "unavailable",
        "unavailable_sd_sem",
    )
    assert (
        ci["uncertainty_kind"],
        ci["uncertainty_status"],
        ci["uncertainty_reason"],
    ) == (
        "unavailable",
        "unavailable",
        "unavailable_single_or_missing_spot_variance",
    )
    assert (ci["confidence_level"], ci["lower"], ci["upper"]) == ("", "", "")
    assert ci["uncertainty_method"] == "student_t_interval"
    assert json.loads(ci["scope_binding"])["requested_confidence_level"] == 0.95
    text = data.csv_bytes.decode("utf-8")
    for forbidden in (0.8 * 1.96, 2.3 - 1.96 * 0.8, 2.3 + 1.96 * 0.8, 1.96):
        assert repr(forbidden) not in text


def test_c_spot_summary_true_zero_and_no_used_spots_are_distinct() -> None:
    zero = _summary(
        sd_ddof1=0.0,
        sem=0.0,
        t_ci={
            "status": "available",
            "confidence_level": 0.95,
            "lower": 2.3,
            "upper": 2.3,
            "df": 3,
        },
    )
    empty = _summary(
        status="unavailable",
        n_used=0,
        mean=None,
        arithmetic_mean=None,
        sd_ddof1=None,
        sem=None,
        single_spot_status=None,
        quantity="full_axis_area",
        units="counts*cm^-1",
        t_ci={
            "status": "unavailable_single_or_missing_spot_variance",
            "confidence_level": 0.95,
            "lower": None,
            "upper": None,
            "df": 0,
        },
    )
    rows = _spot_rows(_native_data([zero, empty]))
    assert len(rows) == 6
    sd, sem, ci = rows[:3]
    assert (
        sd["uncertainty_kind"],
        sd["uncertainty_value"],
        sd["uncertainty_status"],
    ) == (
        "standard_deviation",
        "0.0",
        "available",
    )
    assert (sem["uncertainty_kind"], sem["uncertainty_value"]) == (
        "standard_error",
        "0.0",
    )
    assert (ci["lower"], ci["upper"], ci["uncertainty_kind"]) == (
        "2.3",
        "2.3",
        "confidence_interval",
    )
    # REQ-N-02: n_used == 0 still emits SD/SEM/CI rows, all unavailable.
    for row in rows[3:]:
        assert (row["status"], row["observable_value"], row["uncertainty_kind"]) == (
            "unavailable",
            "",
            "unavailable",
        )
        assert row["uncertainty_value"] == ""
    assert [row["uncertainty_reason"] for row in rows[3:]] == [
        "no_used_spots",
        "no_used_spots",
        "unavailable_single_or_missing_spot_variance",
    ]


def test_c_spot_summaries_bind_by_model_producer_stratum_and_role() -> None:
    other_stratum = _summary(identity={**_UNKNOWN_STRATUM, "metal": "Au"})
    other_model = _summary(model_id="S")
    other_role = _summary(role="CN", quantity="observed_fwhm_cm1")
    summaries = [_summary(), other_stratum, other_model, other_role]
    # A native selection has no role, so both roles of the stratum attach.
    rows = _spot_rows(_native_data(summaries))
    assert [json.loads(row["scope_binding"])["summary_index"] for row in rows] == [
        0,
        0,
        0,
        3,
        3,
        3,
    ]
    # Two strata: the producer rule applied to the selected group decides.
    payload = _with_spot_summaries(c_fixtures._prepared_reviewed_payload(), summaries)
    payload["groups"][0]["identity"] = {"metal": "Au"}
    au_rows = _spot_rows(
        prepare_potential_response_figure_data(
            c_fixtures._prepared_data_fixture(payload, _NATIVE_SELECTION)
        )
    )
    assert {json.loads(row["scope_binding"])["summary_index"] for row in au_rows} == {1}
    assert json.loads(au_rows[0]["scope_binding"])["stratum"]["metal"] == "Au"
    # The producer keys a present-but-null identity field as the text "None".
    none_payload = _with_spot_summaries(
        c_fixtures._prepared_reviewed_payload(),
        [_summary(), _summary(identity={**_UNKNOWN_STRATUM, "metal": "None"})],
    )
    none_payload["groups"][0]["identity"] = {"metal": None}
    none_rows = _spot_rows(
        prepare_potential_response_figure_data(
            c_fixtures._prepared_data_fixture(none_payload, _NATIVE_SELECTION)
        )
    )
    assert {json.loads(row["scope_binding"])["summary_index"] for row in none_rows} == {
        1
    }
    # A role-bound selection keeps only its role.
    role_payload = _with_spot_summaries(
        c_fixtures._voltage_trajectories_reviewed_payload(), summaries
    )
    role_rows = _spot_rows(
        prepare_potential_response_figure_data(
            c_fixtures._prepared_data_fixture(
                role_payload, c_fixtures._voltage_trajectory_selection()
            )
        )
    )
    assert {json.loads(row["scope_binding"])["summary_index"] for row in role_rows} == {
        0
    }
    assert {row["role_id"] for row in role_rows} == {"CC_low"}


def test_c_spot_summary_rows_leave_family_rows_refs_and_prepared_identity_unchanged() -> (
    None
):
    plain = _c_placeholder_prepared("native_fit_residual")
    with_summaries = c_fixtures._prepared_data_fixture(
        _with_spot_summaries(c_fixtures._prepared_reviewed_payload(), [_summary()]),
        _NATIVE_SELECTION,
    )
    plain_data = prepare_potential_response_figure_data(plain)
    data = prepare_potential_response_figure_data(with_summaries)

    def family_rows(value) -> list[dict[str, object]]:
        # Diagnostics are result science, so the bound result/evidence digests
        # in each scope binding legitimately differ; everything else is equal.
        rows = []
        for row in _csv_rows(c_v1_view(value.csv_bytes)):
            scope = json.loads(row["scope_binding"])
            scope.pop("result_sha256")
            scope.pop("evidence_sha256")
            rows.append({**row, "scope_binding": scope})
        return rows

    assert family_rows(data) == family_rows(plain_data)
    assert data.descriptor["row_count"] == plain_data.descriptor["row_count"] + 3
    assert with_summaries.result_sha256 != plain.result_sha256
    assert sha256(c_v1_view(plain_data.csv_bytes)).hexdigest() == (
        C_V1["native_fit_residual"]["csv_sha256"]
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"units": None}, "no stored unit"),
        ({"quantity": None}, "no stored quantity"),
        ({"sd_ddof1": None}, "no stored sd_ddof1 and no recorded reason"),
        ({"sem": -0.1}, "cannot be negative"),
    ],
)
def test_c_spot_summary_rows_fail_closed_on_unmapped_or_inconsistent_summaries(
    change: dict[str, object], match: str
) -> None:
    import sers_core.potential_response_reporting as prr

    with pytest.raises(prr.PotentialResponseReportError, match=match):
        _native_data([_summary(**change)])


# ---------------------------------------------------------------------------
# TASK-007: A row typing and data v2
# ---------------------------------------------------------------------------

# D-4: the typed row fields enter the prepared descriptor, so the placeholder
# prepared digests change for identical input (v1 values are in A_V1).
A_V2_PREPARED_SHA256 = {
    "native_fit_residual": "b5799568bf905645659807e44f6efd5fc1c111052cd8af90d095a2f9ce9d2356",
    "potential_position_intensity": "cd28d997a163e59fcafb71e08d287a51265e4e3957134440ad89e5ac7456c608",
    "area_fwhm": "5e19412de8072b6a4ea705d64a5107012733f686ef693b9929bcf843a0a33171",
}
A_TYPED_COLUMNS = (
    "uncertainty_method",
    "uncertainty_kind",
    "uncertainty_scope",
    "confidence_level",
    "scale_factor",
)


@pytest.mark.parametrize("family", sorted(A_V1))
def test_a_v2_prepared_identity_changes_only_through_typed_row_fields(
    family: str,
) -> None:
    prepared = _a_placeholder_prepared(family)
    data = api.prepare_a_figure_data(prepared)
    assert prepared.prepared_sha256 == A_V2_PREPARED_SHA256[family]
    assert prepared.prepared_sha256 != A_V1[family]["prepared_sha256"]
    assert a_v1_prepared_sha256(prepared) == A_V1[family]["prepared_sha256"]
    assert api._ROW_COLUMNS == (*A_V1_COLUMNS, *A_TYPED_COLUMNS)
    assert data.to_dict()["schema_version"] == "sers-reviewed-a-data/v2"
    assert data.to_dict()["columns"] == list(api._ROW_COLUMNS)
    rows = _csv_rows(data.csv_bytes)
    assert tuple(rows[0]) == api._ROW_COLUMNS
    for row in rows:
        # EC-2: every A row keeps "1 SE" semantics; no level or scale is recorded.
        assert (row["confidence_level"], row["scale_factor"]) == ("", "")


def test_a_rows_are_typed_from_the_registry() -> None:
    position = _a_placeholder_prepared("potential_position_intensity")
    center = [row for row in position.rows if row.series == "center_cm1"]
    height = [row for row in position.rows if row.series == "height"]
    assert center and height
    for row in center:
        assert row.uncertainty_status == "conditional_local_1se"
        assert row.standard_error is not None
        assert (
            row.uncertainty_kind,
            row.uncertainty_method,
            row.uncertainty_scope,
            row.confidence_level,
            row.scale_factor,
        ) == (
            "standard_error",
            "conditional_fit_covariance_diagonal_se",
            "conditional_local",
            None,
            None,
        )
    for row in height:
        assert (row.uncertainty_kind, row.unavailable_reason, row.standard_error) == (
            "unavailable",
            "parameter_standard_error_unavailable",
            None,
        )
        assert row.uncertainty_method == "conditional_fit_covariance_diagonal_se"
    shape = _a_placeholder_prepared("area_fwhm")
    for row in shape.rows:
        assert (row.uncertainty_kind, row.uncertainty_method) == (
            "unavailable",
            "conditional_fit_covariance_jacobian_propagation",
        )
        assert row.unavailable_reason == "mismatched_parameter_order"
    native = _a_placeholder_prepared("native_fit_residual")
    assert {
        (row.uncertainty_kind, row.uncertainty_method, row.uncertainty_scope)
        for row in native.rows
    } == {("not_applicable", None, None)}
    csv_rows = _csv_rows(api.prepare_a_figure_data(position).csv_bytes)
    center_csv = next(row for row in csv_rows if row["series"] == "center_cm1")
    assert center_csv["uncertainty_kind"] == "standard_error"
    assert center_csv["uncertainty_scope"] == "conditional_local"
    assert center_csv["standard_error"] == repr(center[0].standard_error)


def test_a_row_invariants_are_enforced_at_construction() -> None:
    def row(series, standard_error, status, reason):
        return api.AFigureRow(
            series,
            "region-1",
            "record-0",
            "model/1",
            0,
            0.0,
            0.0,
            1.0,
            standard_error,
            status,
            reason,
            "ok",
            None,
        )

    propagated = row("area", 0.0, "conditional_local_1se", None)
    assert (propagated.uncertainty_kind, propagated.uncertainty_method) == (
        "standard_error",
        "conditional_fit_covariance_jacobian_propagation",
    )
    assert propagated.standard_error == 0.0
    for args in (
        ("center_cm1", 0.3, "available", None),
        ("center_cm1", None, "conditional_local_1se", None),
        ("center_cm1", 0.3, "unavailable", "reason"),
        ("height", None, "unavailable", None),
        ("observed", 0.3, "not_applicable", None),
        ("observed", None, "conditional_local_1se", None),
        ("unregistered_series", None, "not_applicable", None),
    ):
        with pytest.raises(ValueError):
            row(*args)
    with pytest.raises(TypeError):
        api.AFigureRow(
            "observed",
            "region-1",
            "record-0",
            "model/1",
            None,
            0.0,
            0.0,
            1.0,
            None,
            "not_applicable",
            None,
            "ok",
            None,
            "forged-method",
        )


# ---------------------------------------------------------------------------
# TASK-008: fail-closed bootstrap (EC-3) and no computation at export (EC-7)
# ---------------------------------------------------------------------------

_REGISTERED_ROW_KINDS = {
    "standard_error",
    "standard_deviation",
    "confidence_interval",
    "unavailable",
    "not_applicable",
}


@pytest.mark.parametrize(
    "variant",
    [
        {"uncertainty": {"bootstrap": {"q025": 1.0, "q975": 2.0}}},
        {"validation": {"status": "available", "bootstrap_ledger": {}}},
    ],
)
def test_c_bootstrap_variants_stay_fail_closed(variant: dict[str, object]) -> None:
    import sers_core.potential_response_reporting as prr

    payload = _with_spot_summaries(
        c_fixtures._prepared_reviewed_payload(), [_summary()]
    )
    payload.update(variant)
    with pytest.raises(prr.PotentialResponseReportError, match="Unsupported reviewed"):
        build_c_references(PotentialResponseResult(payload))


def test_c_bootstrap_and_reml_never_become_reviewed_rows() -> None:
    reml = {
        "status": "available",
        "method": "restricted_gaussian_likelihood_random_intercept",
        "tau": 0.1,
        "tau2": 0.01,
        "mean": 2.2,
        "variance": 0.04,
        "n": 4,
        "objective": 1.0,
    }
    data = _native_data(
        [_summary(reml=reml, reml_mean=2.2, reml_variance=0.04, tau=0.1)]
    )
    projection = data.prepared.result_ref.to_dict()["projection"]
    assert projection["uncertainty"]["bootstrap"] == {
        "status": "unavailable",
        "reason": "unregistered_metric_registry",
    }
    rows = _csv_rows(data.csv_bytes)
    assert {row["uncertainty_kind"] for row in rows} <= _REGISTERED_ROW_KINDS
    assert {row["uncertainty_method"] for row in rows} <= {
        "",
        "sample_sd_ddof1",
        "sample_sem_ddof1",
        "student_t_interval",
    }
    spot = [row for row in rows if row["binding_kind"] == "spot_summary"]
    # The stored REML mean/variance is never exported as a reviewed estimate.
    assert all(row["observable_value"] == "2.3" for row in spot)
    assert all(row["uncertainty_value"] not in {"0.04", "0.2", "0.1"} for row in spot)


def test_reviewed_exports_invoke_no_fitter_run_bootstrap_reml_or_critical_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sers_core.fitters as fitters
    import sers_core.pipeline as pipeline
    import sers_core.potential_response as potential_response
    import sers_core.potential_response_observables as observables
    import sers_core.potential_response_uncertainty as uncertainty
    import sers_core.potential_response_workflow as workflow
    import sers_core.stark_hierarchy as stark_hierarchy

    # Stored inputs are built before the spies: they are the sealed results.
    c_payload = _with_spot_summaries(
        c_fixtures._prepared_reviewed_payload(), [_summary()]
    )
    a_result = _a_result()
    calls: list[str] = []

    def spy(name: str):
        def fail(*_args: object, **_kwargs: object) -> object:
            calls.append(name)
            raise AssertionError(f"reviewed export must not call {name}")

        return fail

    class _NoCriticalValue:
        def __getattr__(self, name: str) -> object:
            calls.append(f"student_t.{name}")
            raise AssertionError("reviewed export must not evaluate Student-t")

    targets = [
        (potential_response, "run_potential_response"),
        (potential_response, "fit_group"),
        (workflow, "run_reviewed_potential_response"),
        (uncertainty, "moving_block_bootstrap"),
        (uncertainty, "profile_fixed_interest"),
        (uncertainty, "sensitivity_helper"),
        (uncertainty, "injection_recovery"),
        (observables, "summarize_spot_observations"),
        (observables, "spot_summaries"),
        (observables, "enrich_result"),
        (observables, "derive_model_observables"),
        (stark_hierarchy, "_reml"),
        (fitters.StagedRegionFitter, "fit"),
        (fitters.StagedRegionFitter, "fit_voltage_sets"),
        (fitters.StagedRegionFitter, "fit_voltage_matrix"),
        (fitters, "assess_region_models"),
        (pipeline, "fit_publication_region"),
        (pipeline, "run_analysis_on_records"),
    ]
    for owner, name in targets:
        monkeypatch.setattr(owner, name, spy(name))
    monkeypatch.setattr(observables, "student_t", _NoCriticalValue())

    references = build_c_references(PotentialResponseResult(c_payload))
    prepared = prepare_potential_response_figure(
        references, _NATIVE_SELECTION, c_fixtures._figure_spec(85.0, 100.0)
    )
    c_data = prepare_potential_response_figure_data(prepared)
    a_references = build_a_references(a_result)
    for family in sorted(A_V1):
        a_prepared = api.prepare_a_figure(
            a_result,
            a_references,
            _a_selection(a_result, family),
            FixedPageSpec(180, 180),
        )
        assert api.prepare_a_figure_data(a_prepared).byte_length > 0

    assert calls == []
    assert len(_spot_rows(c_data)) == 3


# ---------------------------------------------------------------------------
# Review follow-up: D-1 parity with the real producer and fail-closed binding
# ---------------------------------------------------------------------------


def _producer_parity_payload(selected_identity: dict[str, object]):
    """Seal a payload whose SPOT summaries come from the real producer.

    The producer sees the selected group plus two foreign groups whose
    identities exercise an integer value and a missing field.
    """
    from sers_core.potential_response_observables import spot_summaries

    payload = c_fixtures._prepared_reviewed_payload()
    payload["groups"][0]["identity"] = dict(selected_identity)
    foreign = [
        {
            "group_id": "foreign-int",
            "identity": {"metal": "Au", "batch_id": 7},
            "records": [{"voltage": 0.0}],
            "models": {"R": {}},
        },
        {
            "group_id": "foreign-missing",
            "identity": {"compound": "CN"},
            "records": [{"voltage": 0.0}],
            "models": {"R": {}},
        },
    ]
    produced = spot_summaries(
        [payload["groups"][0], *foreign], model_ids=["R"], roles=["band_2176"]
    )
    return payload, list(produced), list(produced.values())


def test_d1_binding_matches_the_real_producer_stratum_rule() -> None:
    # A present null is the producer text "None"; a missing field is "unknown".
    payload, keys, summaries = _producer_parity_payload(
        {"metal": None, "compound": "CN"}
    )
    expected = [
        index
        for index, key in enumerate(keys)
        if key.startswith("None|CN|unknown|unknown|unknown|R|")
    ]
    assert expected and len(expected) < len(keys)
    assert any(key.startswith("Au|unknown|unknown|unknown|7|R|") for key in keys)
    assert any(key.startswith("unknown|CN|unknown|unknown|unknown|R|") for key in keys)
    data = prepare_potential_response_figure_data(
        c_fixtures._prepared_data_fixture(
            _with_spot_summaries(payload, summaries), _NATIVE_SELECTION
        )
    )
    rows = _spot_rows(data)
    indices = [json.loads(row["scope_binding"])["summary_index"] for row in rows]
    assert indices == [index for index in expected for _kind in range(3)]
    scope = json.loads(rows[0]["scope_binding"])
    assert scope["stratum"] == {
        "metal": "None",
        "compound": "CN",
        "cohort": "unknown",
        "electrode_id": "unknown",
        "batch_id": "unknown",
    }
    assert scope["stratum_rule"] == registry.SPOT_STRATUM_RULE
    assert scope["stratum_rule"] == "producer_str_identity_missing_as_unknown"
    assert scope["spot_independence"] == registry.SPOT_INDEPENDENCE_NOT_ESTABLISHED


def test_d1_integer_identity_cannot_be_sealed_as_a_selected_group() -> None:
    import sers_core.potential_response_reporting as prr

    payload, _keys, summaries = _producer_parity_payload({"batch_id": 7})
    with pytest.raises(prr.PotentialResponseReportError, match="text or null"):
        build_c_references(
            PotentialResponseResult(_with_spot_summaries(payload, summaries))
        )


def test_d1_fails_closed_when_the_selected_stratum_has_no_summary() -> None:
    import sers_core.potential_response_reporting as prr

    # The producer always emits the selected group's stratum; sealed summaries
    # of the selected model that all belong to other strata cannot be bound.
    payload, keys, summaries = _producer_parity_payload({"metal": None})
    foreign_only = [
        summary
        for key, summary in zip(keys, summaries, strict=True)
        if not key.startswith("None|unknown|")
    ]
    assert foreign_only and len(foreign_only) < len(summaries)
    with pytest.raises(prr.PotentialResponseReportError, match="none match"):
        prepare_potential_response_figure_data(
            c_fixtures._prepared_data_fixture(
                _with_spot_summaries(payload, foreign_only), _NATIVE_SELECTION
            )
        )


def test_d1_fails_closed_when_a_selected_model_summary_lacks_stratum_fields() -> None:
    import sers_core.potential_response_reporting as prr

    partial = {key: value for key, value in _UNKNOWN_STRATUM.items() if key != "batch_id"}
    # Other models are never bound, so their identity shape is not inspected.
    rows = _spot_rows(_native_data([_summary(), _summary(model_id="S", identity=partial)]))
    assert len(rows) == 3
    with pytest.raises(prr.PotentialResponseReportError, match="identity stratum fields"):
        _native_data([_summary(), _summary(identity=partial)])
