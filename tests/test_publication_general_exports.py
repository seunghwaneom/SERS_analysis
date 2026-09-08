from __future__ import annotations

import csv
from dataclasses import fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import pytest
import numpy as np
from matplotlib.container import ErrorbarContainer

from nir_publication_plot_fixtures import build_plot_fixture
from nir_publication_result_fixtures import record_result
from sers_core.general_sers_export import (
    complete_publication_coverage,
    export_publication_batch,
    validate_publication_batch,
)
from sers_core.general_sers_publication_types import (
    PUBLICATION_GROUP_IDS,
    GeneralSersPublicationEvidence,
    PublicationBatchExportRequest,
    PublicationCoverageRequest,
    PublicationEvidenceArtifact,
    PublicationRatioCovariance,
)
from sers_core.nir_publication_export import PublicationFigureExportError
from sers_core.nir_publication_plot_comparisons import (
    ComparisonScope,
    build_relative_comparison,
)
from sers_core.nir_publication_plot_types import PublicationPlotRow
from sers_core.nir_publication_result import (
    OperationalValidity,
    PublicationQuantificationResult,
    PublicationRecordFailure,
    PublicationValidity,
)
from sers_core.visuals import get_visual_style

ROLES = (
    "diagnostics", "analysis_config", "analysis_plan", "support_protocol",
    "corpus_manifest", "support_envelope", "source_manifest",
)


def _canonical_json(value: dict[str, object]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n").encode()


def _self_hashed_json(
    role: str, extra: dict[str, object] | None = None,
) -> tuple[bytes, str]:
    body: dict[str, object] = {
        "schema_version": f"general-sers-{role}/v1",
        "artifact_role": role,
        **(extra or {}),
    }
    content_sha256 = sha256(_canonical_json(body).rstrip(b"\n")).hexdigest()
    return _canonical_json({**body, "content_sha256": content_sha256}), content_sha256


def _artifacts() -> tuple[tuple[PublicationEvidenceArtifact, ...], dict[str, str]]:
    artifacts = []
    result_digests = {}
    for role in ROLES:
        if role in ("support_protocol", "corpus_manifest"):
            payload, bound_digest = _self_hashed_json(role)
        elif role == "support_envelope":
            payload, bound_digest = _self_hashed_json(role, {
                "protocol_sha256": result_digests["protocol_sha256"],
                "corpus_manifest_sha256": result_digests["corpus_manifest_sha256"],
            })
        else:
            payload = _canonical_json({"artifact_role": role})
            bound_digest = sha256(payload).hexdigest()
        result_name = {
            "diagnostics": "diagnostic_sha256",
            "support_protocol": "protocol_sha256",
            "corpus_manifest": "corpus_manifest_sha256",
            "source_manifest": "source_tree_sha256",
        }.get(role)
        if result_name is not None:
            result_digests[result_name] = bound_digest
        artifacts.append(PublicationEvidenceArtifact(
            role, role, f"evidence/{role}.json", sha256(payload).hexdigest(),
            "application/json", None, payload,
        ))
    return tuple(artifacts), result_digests


def _evidence(
    result: PublicationQuantificationResult,
    covariances: tuple[PublicationRatioCovariance, ...] = (),
) -> GeneralSersPublicationEvidence:
    artifacts, digests = _artifacts()
    result = replace(result, **digests)
    return GeneralSersPublicationEvidence(result, artifacts, covariances)


def _missing_voltage(record):
    return replace(
        record,
        identity=replace(
            record.identity,
            potential_kind="unknown",
            potential_value_v=None,
            potential_label="not recorded",
        ),
    )


def _mixed_result() -> PublicationQuantificationResult:
    first = tuple(record_result(spot="A", scan="1", potential=value,
                                cohort="cohort-a") for value in (0.0, 1.0))
    second = (
        _missing_voltage(record_result(spot="B", scan="1", potential=0.0,
                                       cohort="cohort-b")),
    )
    failure = build_plot_fixture().failures[0]
    return PublicationQuantificationResult("0" * 64, "0" * 64, "0" * 64,
                                           "0" * 64, first + second, (failure,))


def _ratio_covariances(result):
    records = result.records[:2]
    reference = records[0]
    rows = []
    for record in records:
        view, reference_view = record.variants[0], reference.variants[0]
        for quantity in ("height", "area"):
            index = 2 if quantity == "height" else 3
            assert view.quantities is not None and reference_view.quantities is not None
            if record.record_id == reference.record_id:
                covariance = reference_view.quantities.components[0].standard_errors[index] ** 2
            else:
                covariance = (view.quantities.components[0].standard_errors[index]
                              * reference_view.quantities.components[0].standard_errors[index]
                              * 0.25)
            rows.append(PublicationRatioCovariance(
                record.record_id, view.variant_id, "component-0",
                reference.record_id, reference_view.variant_id, "component-0",
                quantity, covariance,
            ))
    return tuple(rows)


def test_complete_coverage_includes_only_compatible_cross_cohort_comparisons() -> None:
    records = tuple(
        record_result(spot=spot, scan="1", potential=potential, cohort=cohort)
        for spot, cohort in (("A", "cohort-a"), ("B", "cohort-b"))
        for potential in (0.0, 1.0)
    )
    result = replace(_mixed_result(), records=records, failures=())
    combined = [
        scope for scope in complete_publication_coverage(result)
        if len(scope.cohort_ids) > 1
    ]
    assert len(combined) == 1
    assert combined[0].cohort_ids == ("cohort-a", "cohort-b")
    assert combined[0].group_ids == ("relative-comparisons",)
    unrelated = replace(result, records=tuple(
        replace(record, identity=replace(record.identity, molecule="different"))
        if record.cohort_id == "cohort-b" else record
        for record in records
    ))
    assert not [
        scope for scope in complete_publication_coverage(unrelated)
        if len(scope.cohort_ids) > 1
    ]
    missing = _missing_voltage(record_result(spot="C", cohort="cohort-c"))
    extended = replace(result, records=records + (missing,))
    usable = [
        scope for scope in complete_publication_coverage(extended)
        if len(scope.cohort_ids) > 1
    ]
    assert len(usable) == 1
    assert usable[0].cohort_ids == ("cohort-a", "cohort-b")


def test_relative_figure_draws_matching_nonzero_covariance_intervals() -> None:
    result = _mixed_result()
    covariances = _ratio_covariances(result)
    asset = build_relative_comparison(
        result, ComparisonScope("visible-uncertainty", result.records[:2]),
        get_visual_style("paper", "light", export=True), covariances,
    )
    numerator = result.records[1].variants[0].quantities.components[0]
    reference = result.records[0].variants[0].quantities.components[0]
    try:
        for axis, quantity, index in zip(
            asset.figure.axes, ("height", "area"), (2, 3), strict=True,
        ):
            n_value = getattr(numerator, quantity)
            d_value = getattr(reference, quantity)
            covariance = next(
                entry.covariance for entry in covariances
                if entry.numerator_record_id == result.records[1].record_id
                and entry.quantity == quantity
            )
            error = (
                numerator.standard_errors[index] ** 2 / d_value ** 2
                + n_value ** 2 * reference.standard_errors[index] ** 2 / d_value ** 4
                - 2 * n_value * covariance / d_value ** 3
            ) ** 0.5
            expected = np.array([[1.0, n_value / d_value - error],
                                 [1.0, n_value / d_value + error]])
            segments = [
                segment
                for container in axis.containers
                if isinstance(container, ErrorbarContainer)
                for collection in container.lines[2]
                for segment in collection.get_segments()
            ]
            assert any(np.allclose(segment, expected) for segment in segments)
    finally:
        asset.figure.clear()


def test_cross_cohort_unknown_identity_is_not_supported_by_equal_placeholders() -> None:
    records = tuple(
        replace(
            record_result(spot=spot, cohort=cohort),
            identity=replace(record_result(spot=spot, cohort=cohort).identity, molecule="Unknown"),
        )
        for spot, cohort in (("A", "cohort-a"), ("B", "cohort-b"))
    )
    result = replace(_mixed_result(), records=records, failures=())
    asset = build_relative_comparison(
        result, ComparisonScope("unknown-identities", records),
        get_visual_style("paper", "light", export=True),
    )
    try:
        assert asset.table_rows
        assert all(row.comparison_status == "unsupported" for row in asset.table_rows)
        assert all("comparison_identity_unavailable" in row.failure_reasons for row in asset.table_rows)
    finally:
        asset.figure.clear()


def test_contracts_validate_artifact_paths_hashes_and_unique_evidence() -> None:
    payload = b"{}"
    artifact = PublicationEvidenceArtifact(
        "plan", "analysis_plan", "evidence/plan.json",
        sha256(payload).hexdigest(), "application/json", None, payload,
    )
    assert artifact.content == payload
    with pytest.raises(ValueError):
        replace(artifact, package_path="../plan.json")
    with pytest.raises(ValueError):
        replace(artifact, sha256="A" * 64)
    with pytest.raises(ValueError):
        replace(artifact, source_path=Path("plan.json"))
    with pytest.raises(ValueError):
        GeneralSersPublicationEvidence(_mixed_result(), (artifact, artifact))



def test_export_requires_support_envelope_decision_evidence(tmp_path: Path) -> None:
    evidence = _evidence(_mixed_result())
    evidence = replace(
        evidence,
        artifacts=tuple(item for item in evidence.artifacts
                        if item.role != "support_envelope"),
    )
    scope = replace(complete_publication_coverage(evidence.quantification)[0],
                    group_ids=("fit-diagnostics",))
    with pytest.raises(ValueError, match="support_envelope"):
        export_publication_batch(PublicationBatchExportRequest(
            evidence, (scope,), tmp_path / "missing-envelope",
        ))


def test_support_envelope_references_must_match_decision_evidence(tmp_path: Path) -> None:
    evidence = _evidence(_mixed_result())
    envelope = next(item for item in evidence.artifacts
                    if item.role == "support_envelope")
    payload, _content_sha256 = _self_hashed_json("support_envelope", {
        "protocol_sha256": "f" * 64,
        "corpus_manifest_sha256": evidence.quantification.corpus_manifest_sha256,
    })
    inconsistent = replace(
        evidence,
        artifacts=tuple(
            replace(envelope, content=payload, sha256=sha256(payload).hexdigest())
            if item is envelope else item
            for item in evidence.artifacts
        ),
    )
    scope = replace(complete_publication_coverage(evidence.quantification)[0],
                    group_ids=("fit-diagnostics",))
    with pytest.raises(ValueError, match="protocol/corpus references"):
        export_publication_batch(PublicationBatchExportRequest(
            inconsistent, (scope,), tmp_path / "mismatched-envelope",
        ))


def test_result_digests_must_bind_to_actual_evidence_identities(tmp_path: Path) -> None:
    evidence = _evidence(_mixed_result())
    inconsistent = replace(
        evidence,
        quantification=replace(evidence.quantification, diagnostic_sha256="f" * 64),
    )
    scope = replace(complete_publication_coverage(inconsistent.quantification)[0],
                    group_ids=("fit-diagnostics",))
    with pytest.raises(ValueError, match="diagnostic_sha256"):
        export_publication_batch(PublicationBatchExportRequest(
            inconsistent, (scope,), tmp_path / "inconsistent",
        ))
    assert not (tmp_path / "inconsistent").exists()


def test_reference_self_ratio_is_exact_without_covariance_and_contradiction_rejected() -> None:
    evidence = _evidence(_mixed_result())
    result = evidence.quantification
    style = get_visual_style("paper", "light", export=True)
    asset = build_relative_comparison(
        result, ComparisonScope("ratio", result.records[:2]), style,
    )
    try:
        self_rows = [row for row in asset.table_rows
                     if row.record_id == row.reference_record_id]
        assert self_rows
        assert {row.y for row in self_rows} == {1.0}
        assert {row.standard_error for row in self_rows} == {0.0}
        assert {row.uncertainty_kind for row in self_rows} == {"conditional_local"}
        assert {row.uncertainty_unavailable_reason for row in self_rows} == {None}
    finally:
        asset.figure.clear()

    reference = result.records[0]
    variant = reference.variants[0]
    contradictory = PublicationRatioCovariance(
        reference.record_id, variant.variant_id, "component-0",
        reference.record_id, variant.variant_id, "component-0",
        "height", 0.0,
    )
    with pytest.raises(ValueError, match="self-covariance"):
        replace(evidence, ratio_covariances=(contradictory,))


def test_two_regions_for_one_physical_source_have_separate_manifest_accounting(
    tmp_path: Path,
) -> None:
    first = record_result()
    first_variant = first.variants[0]
    second_region = replace(first.region, region_id="band-2")
    second_variant = replace(
        first_variant,
        fit=replace(first_variant.fit, region_id="band-2"),
    )
    second = replace(
        first,
        region=second_region,
        recommendation=replace(first.recommendation, region_id="band-2"),
        variants=(second_variant,),
    )
    raw = PublicationQuantificationResult(
        "0" * 64, "0" * 64, "0" * 64, "0" * 64, (first, second), (),
    )
    evidence = _evidence(raw)
    destination = tmp_path / "multi-region"
    export_publication_batch(PublicationBatchExportRequest(
        evidence, complete_publication_coverage(evidence.quantification), destination,
    ))
    manifest = validate_publication_batch(destination)
    assert manifest["source_record_count"] == 1
    assert manifest["source_record_ids"] == [first.record_id]
    assert manifest["record_region_count"] == 2
    assert manifest["record_region_ids"] == [
        {"record_id": first.record_id, "region_id": "band-1"},
        {"record_id": first.record_id, "region_id": "band-2"},
    ]


def test_no_voltage_absolute_table_is_complete_and_mixed_trend_survives() -> None:
    records = (
        record_result(spot="A", potential=0.0, cohort="mixed"),
        _missing_voltage(record_result(spot="B", potential=1.0, cohort="mixed")),
    )
    raw = PublicationQuantificationResult(
        "0" * 64, "0" * 64, "0" * 64, "0" * 64, records, (),
    )
    evidence = _evidence(raw)
    scope = complete_publication_coverage(evidence.quantification)[0]
    from sers_core.general_sers_export import _build_group
    style = get_visual_style("paper", "light", export=True)
    asset, status, reasons = _build_group(
        evidence, scope, "quantities-vs-potential", style,
    )
    try:
        assert status == "supported"
        assert reasons == ()
        missing_rows = [row for row in asset.table_rows
                        if row.record_id == records[1].record_id]
        assert {row.quantity for row in missing_rows} == {
            "center", "fwhm", "height", "area",
        }
        assert all(row.value is not None and row.standard_error is not None
                   for row in missing_rows)
        assert all(row.potential_v is None for row in missing_rows)
        voltage_rows = [row for row in asset.table_rows
                        if row.record_id == records[0].record_id]
        assert {row.quantity for row in voltage_rows} == {
            "center", "fwhm", "height", "area",
        }
    finally:
        asset.figure.clear()


def test_no_voltage_withheld_quantities_remain_in_exact_sensitivity_rows() -> None:
    record = _missing_voltage(record_result())
    variant = record.variants[0]
    withheld_component = replace(
        variant.components[0],
        validity=PublicationValidity("withheld", ("support_envelope_mismatch",)),
    )
    record = replace(
        record,
        variants=(replace(variant, components=(withheld_component,)),),
        published_variant_id=None,
    )
    raw = PublicationQuantificationResult(
        "0" * 64, "0" * 64, "0" * 64, "0" * 64, (record,), (),
    )
    evidence = _evidence(raw)
    scope = complete_publication_coverage(evidence.quantification)[0]
    from sers_core.general_sers_export import _build_group
    style = get_visual_style("paper", "light", export=True)
    asset, status, reasons = _build_group(
        evidence, scope, "model-baseline-sensitivity", style,
    )
    try:
        assert status == "supported" and reasons == ()
        assert {row.quantity for row in asset.table_rows} == {
            "center", "fwhm", "height", "area",
        }
        assert all(row.publication_status == "withheld" for row in asset.table_rows)
        assert all(row.potential_v is None for row in asset.table_rows)
        assert all(row.standard_error is not None for row in asset.table_rows)
        assert all(row.failure_reasons == ("support_envelope_mismatch",)
                   for row in asset.table_rows)
    finally:
        asset.figure.clear()


def test_fit_failure_only_batch_retains_complete_operational_reasons() -> None:
    record = record_result()
    variant = record.variants[0]
    failed = replace(
        record,
        variants=(replace(
            variant, fit=None, quantities=None, components=(),
            operational_validity=OperationalValidity(
                "fit_failed", ("optimizer_failed", "singular_covariance"),
            ),
        ),),
        published_variant_id=None,
    )
    raw = PublicationQuantificationResult(
        "0" * 64, "0" * 64, "0" * 64, "0" * 64, (failed,), (),
    )
    evidence = _evidence(raw)
    scope = complete_publication_coverage(evidence.quantification)[0]
    from sers_core.general_sers_export import _build_group
    style = get_visual_style("paper", "light", export=True)
    asset, status, reasons = _build_group(
        evidence, scope, "model-baseline-sensitivity", style,
    )
    try:
        assert status == "supported" and reasons == ()
        assert len(asset.table_rows) == 1
        assert asset.table_rows[0].series_kind == "fit_failure"
        assert asset.table_rows[0].failure_reasons == (
            "optimizer_failed", "singular_covariance",
        )
    finally:
        asset.figure.clear()


def test_failure_only_coverage_retains_every_reason() -> None:
    failures = (
        PublicationRecordFailure("bad-1", "bad-1.asc", "source_admission_failed",
                                 ("parse_failed", "nonfinite_input")),
        PublicationRecordFailure("bad-2", "bad-2.asc", "source_admission_failed",
                                 ("empty_spectrum",)),
    )
    raw = PublicationQuantificationResult(
        "0" * 64, "0" * 64, "0" * 64, "0" * 64, (), failures,
    )
    evidence = _evidence(raw)
    coverage = complete_publication_coverage(evidence.quantification)
    assert len(coverage) == 1
    from sers_core.general_sers_export import _build_group
    style = get_visual_style("paper", "light", export=True)
    asset, status, reasons = _build_group(
        evidence, coverage[0], "model-baseline-sensitivity", style,
    )
    try:
        assert status == "unsupported"
        assert reasons == ("all_source_records_failed",)
        assert {row.record_id: row.failure_reasons for row in asset.table_rows} == {
            failure.record_id: failure.reasons for failure in failures
        }
    finally:
        asset.figure.clear()


def test_publication_plot_row_addition_is_keyword_only_and_csv_ordered() -> None:
    parameter = PublicationPlotRow.__dataclass_fields__["uncertainty_unavailable_reason"]
    assert parameter.kw_only
    names = [item.name for item in fields(PublicationPlotRow)]
    assert names.index("uncertainty_unavailable_reason") == names.index("uncertainty_kind") + 1


def test_missing_voltage_retains_applicable_groups_and_only_skips_trends() -> None:
    result = _mixed_result()
    evidence = _evidence(result)
    scope = complete_publication_coverage(result)[1]
    request = PublicationBatchExportRequest(evidence, (scope,), Path("unused"))
    assert request.coverage[0].group_ids == PUBLICATION_GROUP_IDS

    from sers_core.general_sers_export import _build_group
    style = get_visual_style("paper", "light", export=True)
    assets = []
    try:
        statuses = {}
        for group_id in PUBLICATION_GROUP_IDS:
            asset, status, reasons = _build_group(evidence, scope, group_id, style)
            assets.append(asset)
            statuses[group_id] = (status, reasons, asset)
        for group_id in (
            "potential-overlays-heatmaps", "fit-diagnostics",
            "model-baseline-sensitivity",
        ):
            assert statuses[group_id][0] == "supported"
            assert statuses[group_id][2].table_rows
        status, reasons, asset = statuses["quantities-vs-potential"]
        assert status == "supported"
        assert reasons == ()
        assert {row.quantity for row in asset.table_rows} == {
            "center", "fwhm", "height", "area",
        }
        assert all(row.potential_v is None for row in asset.table_rows)
        status, reasons, asset = statuses["relative-comparisons"]
        assert status == "unsupported"
        assert reasons == ("potential_metadata_unavailable",)
        assert asset.table_rows[0].series_kind == "unsupported_group"
    finally:
        for asset in assets:
            asset.figure.clear()


def test_relative_ratio_uncertainty_requires_real_matching_covariance() -> None:
    result = _mixed_result()
    scope = ComparisonScope("ratio", result.records[:2])
    style = get_visual_style("paper", "light", export=True)
    absent = build_relative_comparison(result, scope, style)
    try:
        ratio_rows = [row for row in absent.table_rows
                      if row.series_kind.startswith("relative_")]
        assert ratio_rows
        self_rows = [row for row in ratio_rows
                     if row.record_id == row.reference_record_id]
        other_rows = [row for row in ratio_rows
                      if row.record_id != row.reference_record_id]
        assert all(row.standard_error == 0.0 for row in self_rows)
        assert all(row.uncertainty_kind == "conditional_local" for row in self_rows)
        assert all(row.uncertainty_unavailable_reason is None for row in self_rows)
        assert all(row.standard_error is None for row in other_rows)
        assert all(row.uncertainty_kind is None for row in other_rows)
        assert all(row.uncertainty_unavailable_reason ==
                   "cross_record_quantity_covariance_unavailable"
                   for row in other_rows)
        assert all(row.publication_status == "supported" and
                   row.comparison_status == "supported" for row in ratio_rows)
    finally:
        absent.figure.clear()

    covariances = _ratio_covariances(result)
    known = build_relative_comparison(result, scope, style, covariances)
    try:
        rows = [row for row in known.table_rows
                if row.series_kind.startswith("relative_")]
        assert all(row.standard_error is not None for row in rows)
        assert all(row.uncertainty_kind == "conditional_local" for row in rows)
        assert all(row.uncertainty_unavailable_reason is None for row in rows)
        target = next(row for row in rows
                      if row.record_id == result.records[1].record_id
                      and row.quantity == "relative_height")
        numerator = result.records[1].variants[0].quantities.components[0]
        denominator = result.records[0].variants[0].quantities.components[0]
        covariance = next(item.covariance for item in covariances
                          if item.numerator_record_id == target.record_id
                          and item.quantity == "height")
        expected_variance = (
            numerator.standard_errors[2] ** 2 / denominator.height ** 2
            + numerator.height
 ** 2 * denominator.standard_errors[2] ** 2
            / denominator.height ** 4
            - 2 * numerator.height * covariance / denominator.height ** 3
        )
        assert target.standard_error == pytest.approx(expected_variance ** 0.5)
    finally:
        known.figure.clear()


@pytest.fixture(scope="module")
def exported_batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("general-export")
    destination = root / "batch"
    result = _mixed_result()
    evidence = _evidence(result, _ratio_covariances(result))
    exported = export_publication_batch(PublicationBatchExportRequest(
        evidence, complete_publication_coverage(result), destination,
    ))
    yield destination, exported, result
    shutil.rmtree(root)


def test_real_complete_batch_has_every_scope_group_format_and_evidence_link(
    exported_batch,
) -> None:
    destination, exported, result = exported_batch
    manifest = validate_publication_batch(exported.manifest_path)
    coverage = complete_publication_coverage(result)
    assert exported.exported_scope_count == len(coverage) == 3
    assert len(manifest["coverage"]) == len(coverage) * len(PUBLICATION_GROUP_IDS)
    assert len(manifest["files"]) == len(manifest["coverage"]) * 4 + len(ROLES)
    assert manifest["source_record_count"] == manifest["record_count"] == 3
    assert manifest["record_region_count"] == 3
    assert manifest["failure_count"] == 1
    assert {row["group_id"] for row in manifest["coverage"]} == set(PUBLICATION_GROUP_IDS)
    for row in manifest["coverage"]:
        assert set(row["paths"]) == {"pdf", "svg", "png", "csv"}
        assert all((destination / value).is_file() for value in row["paths"].values())
    assert {row["role"] for row in manifest["evidence"]} == set(ROLES)
    assert all((destination / row["path"]).is_file() for row in manifest["evidence"])
    provenance = manifest["publication_decision_provenance"]
    assert provenance["protocol_sha256"] == manifest["result_digests"]["protocol_sha256"]
    assert provenance["corpus_manifest_sha256"] == manifest["result_digests"]["corpus_manifest_sha256"]
    envelope_row = next(row for row in manifest["evidence"]
                        if row["role"] == "support_envelope")
    envelope_payload = json.loads((destination / envelope_row["path"]).read_text())
    assert provenance["support_envelope_sha256"] == envelope_payload["content_sha256"]
    assert all(row["publication_decision_provenance"] == provenance
               for row in manifest["coverage"])
    unavailable = [row for row in manifest["coverage"]
                   if row["status"] == "unsupported"]
    assert any(row["scope_id"] == "cohort:cohort-b:region:band-1"
               and row["group_id"] == "relative-comparisons"
               and row["reasons"] == ["potential_metadata_unavailable"]
               for row in unavailable)
    failure_rows = [row for row in unavailable
                    if row["scope_id"] == "archive-failures"]
    assert len(failure_rows) == len(PUBLICATION_GROUP_IDS)
    assert all(row["reasons"] == ["all_source_records_failed"]
               for row in failure_rows)


def _copy_batch(exported_batch, tmp_path, name):
    source = exported_batch[0]
    target = tmp_path / name
    shutil.copytree(source, target)
    return target


def test_validator_rejects_result_digest_not_bound_to_packaged_evidence(
    exported_batch, tmp_path: Path,
) -> None:
    target = _copy_batch(exported_batch, tmp_path, "evidence-binding")
    path = target / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["result_digests"]["diagnostic_sha256"] = "f" * 64
    for coverage in manifest["coverage"]:
        coverage["result_digests"] = manifest["result_digests"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic_sha256"):
        validate_publication_batch(target)

    target = _copy_batch(exported_batch, tmp_path, "decision-provenance")
    path = target / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["publication_decision_provenance"]["support_envelope_sha256"] = "f" * 64
    for coverage in manifest["coverage"]:
        coverage["publication_decision_provenance"] = manifest["publication_decision_provenance"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="decision provenance"):
        validate_publication_batch(target)


@pytest.mark.parametrize("mutation", ["csv", "evidence", "extra", "missing", "count"])
def test_validator_rejects_tamper_extra_and_missing_files(
    exported_batch, tmp_path: Path, mutation: str,
) -> None:
    target = _copy_batch(exported_batch, tmp_path, mutation)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    if mutation == "csv":
        csv_path = next(target / item["path"] for item in manifest["files"]
                        if item["kind"] == "exact_table_csv")
        csv_path.write_bytes(csv_path.read_bytes() + b"tamper")
    elif mutation == "evidence":
        path = target / manifest["evidence"][0]["path"]
        path.write_bytes(path.read_bytes() + b"tamper")
    elif mutation == "extra":
        (target / "extra.bin").write_bytes(b"extra")
    elif mutation == "missing":
        (target / manifest["files"][0]["path"]).unlink()
    else:
        manifest["record_count"] += 1
        (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_publication_batch(target)


def test_validator_rejects_coverage_omission_path_escape_and_digest_disagreement(
    exported_batch, tmp_path: Path,
) -> None:
    for name, mutate in (
        ("coverage", lambda data: data["coverage"].pop()),
        ("escape", lambda data: data["coverage"][0]["paths"].__setitem__("csv", "../outside.csv")),
        ("digest", lambda data: data["coverage"][0]["result_digests"].__setitem__("diagnostic_sha256", "b" * 64)),
    ):
        target = _copy_batch(exported_batch, tmp_path, name)
        path = target / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        mutate(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_publication_batch(target)


def test_validator_rejects_symlink(exported_batch, tmp_path: Path) -> None:
    target = _copy_batch(exported_batch, tmp_path, "linked")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    victim = target / manifest["files"][0]["path"]
    saved = tmp_path / "saved.bin"
    shutil.copyfile(victim, saved)
    victim.unlink()
    try:
        victim.symlink_to(saved)
    except OSError as exc:
        pytest.fail(f"Test environment could not create required symlink: {exc}")
    with pytest.raises(ValueError):
        validate_publication_batch(target)


def test_quantitative_csv_rows_are_supported_and_absolute_uncertainty_is_retained(
    exported_batch,
) -> None:
    destination = exported_batch[0]
    manifest = validate_publication_batch(destination)
    quantity_entry = next(row for row in manifest["coverage"]
                          if row["group_id"] == "quantities-vs-potential"
                          and row["status"] == "supported")
    with (destination / quantity_entry["paths"]["csv"]).open(
        encoding="utf-8", newline="",
    ) as source:
        rows = list(csv.DictReader(source))
    assert rows
    assert {row["publication_status"] for row in rows} == {"supported"}
    assert {row["uncertainty_unavailable_reason"] for row in rows} == {""}


def test_source_backed_artifact_is_packaged_and_changed_source_is_rejected(
    tmp_path: Path,
) -> None:
    result = _mixed_result()
    source = tmp_path / "input.asc"
    source.write_bytes(b"source bytes")
    source_artifact = PublicationEvidenceArtifact(
        "input", "source_input", "evidence/inputs/input.asc",
        sha256(source.read_bytes()).hexdigest(), "text/plain", source, None,
    )
    base = _evidence(result)
    evidence = replace(base, artifacts=base.artifacts + (source_artifact,))
    scope = replace(complete_publication_coverage(result)[0],
                    group_ids=("fit-diagnostics",))
    destination = tmp_path / "batch"
    export_publication_batch(PublicationBatchExportRequest(
        evidence, (scope,), destination,
    ))
    manifest = validate_publication_batch(destination)
    assert next(row for row in manifest["evidence"]
                if row["artifact_id"] == "input")["role"] == "source_input"

    changed = tmp_path / "changed"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        export_publication_batch(PublicationBatchExportRequest(
            evidence, (scope,), changed,
        ))
    assert not changed.exists()
    assert not list(tmp_path.glob(".changed.general-sers-*"))


def test_collision_and_injected_publish_failure_leave_no_partial_owned_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _mixed_result()
    scope = replace(complete_publication_coverage(result)[0],
                    group_ids=("fit-diagnostics",))
    evidence = _evidence(result)
    destination = tmp_path / "batch"
    destination.mkdir()
    prior = destination / "prior.bin"
    prior.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        export_publication_batch(PublicationBatchExportRequest(
            evidence, (scope,), destination,
        ))
    assert list(destination.iterdir()) == [prior]

    failed = tmp_path / "failed"
    real_link = os.link
    links = 0

    def fail_second(source: Path, target: Path) -> None:
        nonlocal links
        links += 1
        if links == 2:
            (failed / "raced.bin").write_bytes(b"raced")
            raise PermissionError(5, "injected", str(target))
        real_link(source, target)

    monkeypatch.setattr(os, "link", fail_second)
    with pytest.raises(PublicationFigureExportError):
        export_publication_batch(PublicationBatchExportRequest(
            evidence, (scope,), failed,
        ))
    assert failed.is_dir()
    assert {path.name for path in failed.iterdir()} == {"raced.bin"}
    assert not list(tmp_path.glob(".failed.general-sers-*"))
