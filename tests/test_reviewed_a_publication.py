import csv
from importlib import import_module
from importlib.util import find_spec
from hashlib import sha256
from io import BytesIO
import json
from math import exp, sqrt
import struct

import numpy as np
import pytest
from pypdf import PdfReader
from scipy.integrate import quad

from sers_core.models import pseudo_voigt
from sers_core.publication_export import FixedPageSpec
from sers_core.reporting import build_a_references
from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.session_workflow import SessionWorkflow
from tests.test_reporting import _a_reference_result


def resolved_a_workflow(tmp_path, *, auto_range=False, narrowed=False, padded=False):
    source = tmp_path / "Spot A"
    source.mkdir()
    x = np.linspace(2160, 2320, 321)
    rng = np.random.default_rng(47)
    for voltage in (-0.4, -0.2, 0.0, 0.2):
        if narrowed and voltage != -0.4:
            x = np.linspace(2180, 2300, 241)
        intensity = 80 + 0.025 * (x - 2240)
        intensity += pseudo_voigt(x, 160, 2240 + 2 * voltage, 4.0, 0.45)
        intensity += rng.normal(0, 0.08, x.size)
        np.savetxt(source / f"sample_{voltage:+.1f}V.asc", np.c_[x, intensity])
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200, 2280, "endpoint", auto_range=auto_range)
    if auto_range:
        workflow.load_native_records()
        workflow.select_native_cohort("")
        if narrowed:
            workflow.confirm_native_range(workflow.native_range_status.proposal_digest)
    workflow.discover()
    candidate = min(
        workflow.draft.candidates.candidates,
        key=lambda item: abs(item.center_cm1 - 2240),
    )
    if padded:
        workflow.select_padded_candidates((candidate.candidate_id,), padding_cm1=20.0)
    else:
        workflow.select_candidates((candidate.candidate_id,))
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    workflow.decide(card.region_id, card.recommendation or card.eligible_choices[0])
    workflow.run_final()
    return workflow


@pytest.mark.parametrize("padded", [False, True])
def test_real_a_result_preserves_candidate_window_without_audit_ids_in_science(tmp_path, padded):
    workflow = resolved_a_workflow(tmp_path, padded=padded)
    try:
        references = workflow.prepare_a_result_review()
        science = references.result_ref.to_dict()["projection"]["preprocessing"]
        evidence = references.evidence_ref.to_dict()["projection"]["preprocessing"]
        assert science["candidate_window"] == {
            "policy": "filter_full_domain_candidate_centers",
            "range_cm1": [2200.0, 2280.0],
            "source_discovery_range_cm1": [2160.0, 2320.0],
        }
        assert evidence["candidate_window"]["included_candidate_ids"]
        assert "excluded_candidate_ids" in evidence["candidate_window"]
        assert evidence["explorer_stage"] == "formal_assessment"
        assert evidence["provisional"] is False
        assert evidence["record_ids"] == [str(tmp_path / "Spot A")]
        assert not {"explorer_stage", "provisional", "record_ids"} & science.keys()
        assert evidence["optimization_audit"]["regions"]
        assert "optimization_audit" not in science
        assert references.evidence_ref.to_dict()["projection"]["diagnostics"]["final_optimization_audit"]["regions"]
        if padded:
            from sers_core.reporting import _plain_json, validate_a_evidence_reference

            audit = _plain_json(workflow.result.plan.preprocessing_provenance)["fit_window_review"]
            assert evidence["fit_window_review"] == audit
            assert "fit_window_review" not in science
            validate_a_evidence_reference(references.evidence_ref.to_dict())
    finally:
        workflow.close()


@pytest.mark.parametrize("change", [
    {"unexpected": True},
    {"policy": "unknown"},
    {"padding_cm1": -1},
    {"padding_cm1": True},
    {"selected_candidate_ids": []},
    {"selected_candidate_ids": ["selected", "selected"]},
    {"additional_candidate_ids": ["selected"]},
    {"width_unavailable_candidate_ids": ["unknown"]},
    {"requested_bounds_cm1": [float("nan"), 1200]},
    {"actual_bounds_cm1": [1200, 1000]},
    {"actual_bounds_cm1": [1000]},
    {"actual_bounds_cm1": [0, 1200]},
    {"clipped": True},
    {"clipped": 0},
    {"caveat": ""},
])
def test_fit_window_review_rejects_malformed_evidence(tmp_path, change):
    from sers_core.fit_window_review import padded_peak_region
    from sers_core.reporting import _a_preprocessing_payload
    from tests.test_padded_fit_window import candidate_set

    result = _a_reference_result(str(tmp_path / "source.asc"))
    _, audit = padded_peak_region(candidate_set(), ("selected",), padding_cm1=50.0)
    preprocessing = {
        **dict(result.plan.preprocessing_provenance),
        "fit_window_review": [{**audit, **change}],
    }
    with pytest.raises(ValueError, match="fit_window_review"):
        _a_preprocessing_payload(preprocessing)


@pytest.mark.parametrize("change", [
    {"unexpected": True},
    {"range_cm1": [2280.0, 2200.0]},
    {"source_discovery_range_cm1": [2210.0, 2280.0]},
    {"included_candidate_ids": ["same"], "excluded_candidate_ids": ["same"]},
])
def test_candidate_window_rejects_unknown_or_inconsistent_evidence(tmp_path, change):
    from sers_core.reporting import _a_preprocessing_payload

    result = _a_reference_result(str(tmp_path / "source.asc"))
    preprocessing = dict(result.plan.preprocessing_provenance)
    preprocessing["candidate_window"] = {
        "policy": "filter_full_domain_candidate_centers",
        "range_cm1": [2200.0, 2280.0],
        "source_discovery_range_cm1": [2160.0, 2320.0],
        "included_candidate_ids": ["candidate-1"],
        "excluded_candidate_ids": [],
        **change,
    }
    with pytest.raises(ValueError):
        _a_preprocessing_payload(preprocessing)


def test_search_range_receipt_changes_evidence_not_scientific_identity(tmp_path):
    from dataclasses import replace
    from sers_core.config import analysis_plan_content_sha256
    from sers_core.reporting import _plain_json, validate_a_evidence_reference, validate_a_result_reference
    from sers_core.types import freeze_json_mapping

    workflow = resolved_a_workflow(tmp_path, auto_range=True, narrowed=True)
    try:
        result = workflow.result
        preprocessing = _plain_json(result.plan.preprocessing_provenance)
        receipt = preprocessing.pop("search_range_review")
        plan = replace(result.plan, preprocessing_provenance=freeze_json_mapping(preprocessing))
        result.plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
        original = build_a_references(result)
        evidence_hashes = []
        for digest in ("a" * 64, "b" * 64):
            receipt["proposal_digest"] = digest
            plan = replace(result.plan, preprocessing_provenance=freeze_json_mapping({
                **preprocessing, "search_range_review": receipt,
            }))
            result.plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
            references = build_a_references(result)
            assert references.result_ref.sha256 == original.result_ref.sha256
            assert "search_range_review" not in references.result_ref.to_dict()["projection"]["preprocessing"]
            assert references.evidence_ref.to_dict()["projection"]["preprocessing"]["search_range_review"] == receipt
            validate_a_result_reference(references.result_ref.to_dict())
            validate_a_evidence_reference(references.evidence_ref.to_dict())
            evidence_hashes.append(references.evidence_ref.sha256)
        assert len({original.evidence_ref.sha256, *evidence_hashes}) == 3
    finally:
        workflow.close()


@pytest.mark.parametrize("change", [
    {"unexpected": True}, {"schema": "cohort-search-range/v2"}, {"mode": "manual"},
    {"envelope": [2320.0, 2160.0]}, {"interval": [2280.0, 2200.0]},
    {"envelope": [2160.0]}, {"interval": [2200.0, 2280.0, 2300.0]},
    {"envelope": [float("nan"), 2320.0]}, {"interval": [2200.0, float("inf")]},
    {"interval": [True, 2280.0]}, {"interval": [2150.0, 2280.0]},
    {"interval": [2200.0, 2330.0]}, {"narrowed": False}, {"narrowed": 1},
    {"confirmed": False}, {"confirmed": 1}, {"proposal_digest": None},
    {"proposal_digest": "A" * 64}, {"proposal_digest": "a" * 63},
    {"envelope": [2200.0, 2280.0], "narrowed": False, "proposal_digest": "a" * 64},
])
def test_search_range_receipt_rejects_malformed_fields(tmp_path, change):
    from sers_core.reporting import _a_preprocessing_payload

    result = _a_reference_result(str(tmp_path / "source.asc"))
    preprocessing = dict(result.plan.preprocessing_provenance)
    preprocessing["search_range_review"] = {
        "schema": "cohort-search-range/v1", "mode": "automatic",
        "envelope": [2160.0, 2320.0], "interval": [2200.0, 2280.0],
        "narrowed": True, "proposal_digest": "a" * 64, "confirmed": True,
        **change,
    }
    with pytest.raises(ValueError):
        _a_preprocessing_payload(preprocessing)


@pytest.mark.parametrize("missing", [
    "schema", "mode", "envelope", "interval", "narrowed", "proposal_digest", "confirmed",
])
def test_search_range_receipt_requires_complete_closed_fields(tmp_path, missing):
    from sers_core.reporting import _a_preprocessing_payload

    result = _a_reference_result(str(tmp_path / "source.asc"))
    preprocessing = dict(result.plan.preprocessing_provenance)
    receipt = {
        "schema": "cohort-search-range/v1", "mode": "automatic",
        "envelope": [2200.0, 2280.0], "interval": [2200.0, 2280.0],
        "narrowed": False, "proposal_digest": None, "confirmed": True,
    }
    del receipt[missing]
    preprocessing["search_range_review"] = receipt
    with pytest.raises(ValueError):
        _a_preprocessing_payload(preprocessing)


def test_search_range_receipt_must_match_effective_profile_in_producer_and_archive(tmp_path):
    from dataclasses import replace
    from sers_core.config import analysis_plan_content_sha256
    from sers_core.reporting import _plain_json, a_reference_sha256, validate_a_evidence_reference
    from sers_core.types import freeze_json_mapping

    workflow = resolved_a_workflow(tmp_path, auto_range=True)
    try:
        result = workflow.result
        archived = build_a_references(result).evidence_ref.to_dict()
        projection = archived["projection"]
        receipt = {
            "schema": "cohort-search-range/v1", "mode": "automatic",
            "envelope": [2160.0, 2320.0], "interval": [2180.0, 2300.0],
            "narrowed": True, "proposal_digest": "a" * 64, "confirmed": True,
        }
        plan = replace(result.plan, preprocessing_provenance=freeze_json_mapping({
            **_plain_json(result.plan.preprocessing_provenance), "search_range_review": receipt,
        }))
        result.plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
        with pytest.raises(ValueError):
            build_a_references(result)

        projection["preprocessing"]["search_range_review"] = receipt
        projection["plan"]["preprocessing_provenance"]["search_range_review"] = receipt
        projection["plan"]["content_sha256"] = result.plan.content_sha256
        archived["sha256"] = a_reference_sha256(archived["schema_version"], projection)
        with pytest.raises(ValueError):
            validate_a_evidence_reference(archived)
    finally:
        workflow.close()


def _api():
    assert find_spec("sers_core.reviewed_a_publication") is not None, (
        "Reviewed A frozen figure preparation is not implemented."
    )
    return import_module("sers_core.reviewed_a_publication")


def _selection(api, result, family):
    return api.AFigureSelection(
        figure_id=family, region_id="region-a", model_id="pseudo_voigt/2",
        record_ids=(result.raw_records[0].filepath,), component_indices=(0, 1),
    )


def _receipt(prepared, data, destination):
    return {
        "schema_version": "sers-reviewed-figure-approval/v1", "domain": "A",
        "result_sha256": prepared.result_ref.sha256,
        "evidence_sha256": prepared.evidence_ref.sha256,
        "result_review_sha256": "a" * 64,
        "prepared_sha256": prepared.prepared_sha256,
        "data_sha256": data.csv_sha256,
        "destination": str(destination.resolve()),
        "reviewer": "synthetic-reviewer", "reviewed_at": None,
    }


def test_default_potential_projection_keeps_replicates_ocv_and_missing_uncertainty(tmp_path, monkeypatch):
    from dataclasses import replace
    from sers_core.nir_publication_quantities import publication_quantities
    from sers_core.staged_result_projection import (
        failed_fit_rows, potential_summary_rows, staged_result_rows,
    )
    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result(str(tmp_path / "first.asc"))
    region = result.region_results[0]
    fit = region.fits[0]
    duplicate = replace(fit, filepath=str(tmp_path / "second.asc"), warnings=("budget_limit",))
    ocv = replace(fit, filepath=str(tmp_path / "ocv.asc"), is_voltage_applied=False)
    failed = replace(fit, filepath=str(tmp_path / "failed.asc"), components=(), success=False,
                     error="fit_failed")
    region.fits = (fit, duplicate, ocv, failed)
    monkeypatch.setattr("sers_core.fitters.fit_region", lambda *a, **k: pytest.fail("projection refitted"), raising=False)

    rows = staged_result_rows(result)
    trends = potential_summary_rows(result)
    ledger = failed_fit_rows(result)
    assert len(rows) == 6
    assert len(ledger) == 1 and ledger[0].filepath == failed.filepath
    assert ledger[0].reason == "fit_failed"
    assert len(trends) == 4
    assert {row.filepath for row in trends} == {fit.filepath, duplicate.filepath}
    assert {row.potential_v for row in trends} == {-0.5}
    assert all(row.potential_v is None for row in rows if row.filepath == ocv.filepath)
    assert {row.warnings for row in trends if row.filepath == duplicate.filepath} == {("budget_limit",)}
    expected = publication_quantities(fit, fit.region_bounds_cm1)
    assert [row.area for row in rows[:2]] == pytest.approx([item.area for item in expected.components])
    assert all(row.standard_errors is None for row in rows)


def test_resolved_a_preparation_preserves_native_and_potential_quantities(tmp_path):
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    references = build_a_references(result)
    fit = result.region_results[0].fits[0]
    prepared = {}
    for family in ("native_fit_residual", "potential_position_intensity", "area_fwhm"):
        prepared[family] = api.prepare_a_figure(
            result, references, _selection(api, result, family), FixedPageSpec(180, 180),
        )
    native = prepared["native_fit_residual"]
    assert [row.y for row in native.rows if row.series == "observed"] == list(fit.y_roi)
    assert [row.y for row in native.rows if row.series == "model"] == list(fit.fitted_y)
    position = prepared["potential_position_intensity"]
    assert [row.y for row in position.rows if row.series == "center_cm1"] == [2228.0, 2240.0]
    assert [row.y for row in position.rows if row.series == "height"] == [100.0, 70.0]
    shape = prepared["area_fwhm"]
    expected_areas = [
        quad(lambda x: float(pseudo_voigt(x, height, center, sigma, eta)), 2210, 2250)[0]
        for height, center, sigma, eta in ((100, 2228, 2, 0.3), (70, 2240, 2.5, 0.5))
    ]
    assert [row.y for row in shape.rows if row.series == "area"] == pytest.approx(expected_areas, rel=1e-9)
    expected_widths = []
    for sigma, eta in ((2.0, 0.3), (2.5, 0.5)):
        low, high = 0.0, 10.0
        for _ in range(60):
            middle = (low + high) / 2
            if (1 - eta) * exp(-middle / 2) + eta / (1 + middle) > 0.5:
                low = middle
            else:
                high = middle
        expected_widths.append(2 * sigma * sqrt((low + high) / 2))
    assert [row.y for row in shape.rows if row.series == "fwhm_cm1"] == pytest.approx(expected_widths, abs=1e-9)
    assert all(row.standard_error is None for row in shape.rows)
    assert all(row.uncertainty_status == "unavailable" for row in shape.rows)


def test_a_geometry_reuses_prepared_rows_without_quantity_recomputation(tmp_path, monkeypatch):
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    references = build_a_references(result)
    selection = _selection(api, result, "area_fwhm")
    first = api.prepare_a_figure(result, references, selection, FixedPageSpec(180, 180))
    monkeypatch.setattr(
        api, "publication_quantities",
        lambda *_args: pytest.fail("Geometry change must reuse the frozen numeric rows"),
    )
    second = api.prepare_a_figure(
        result, references, selection, FixedPageSpec(180, 200), previous=first,
    )
    assert second.rows is first.rows
    assert api.prepare_a_figure_data(first).csv_bytes == api.prepare_a_figure_data(second).csv_bytes
    assert second.asset("png") != first.asset("png")


@pytest.mark.parametrize("family", [
    "native_fit_residual", "potential_position_intensity", "area_fwhm",
])
def test_a_single_column_pages_retain_readable_layout(tmp_path, family):
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(api, result, family),
        FixedPageSpec(85, 100),
    )
    assert struct.unpack(">II", prepared.asset("png")[16:24]) == (2008, 2362)
    assert len(PdfReader(BytesIO(prepared.asset("pdf"))).pages) == 1


def test_a_reviewed_package_saves_exact_bytes_and_refuses_stale_or_colliding_output(
    tmp_path, monkeypatch,
):
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(api, result, "native_fit_residual"),
        FixedPageSpec(180, 180),
    )
    data = api.prepare_a_figure_data(prepared)
    destination = tmp_path / "reviewed"
    receipt = _receipt(prepared, data, destination)
    monkeypatch.setattr(api, "_render_figure", lambda *_args: pytest.fail("Save must not render"))
    manifest_path = api.save_reviewed_a_package(prepared, data, receipt, destination)
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["schema_version"] == "sers-reviewed-a-package/v2"
    assert manifest["receipt"] == receipt
    assert manifest["data"] == data.to_dict()
    assert manifest["receipt"]["data_sha256"] == data.csv_sha256
    assert {item["path"] for item in manifest["assets"]} == {
        "figure.pdf", "figure.png", "plotted-data.csv", "summary_ko.csv",
    }
    summary_bytes = (destination / "summary_ko.csv").read_bytes()
    assert summary_bytes.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(summary_bytes.decode("utf-8-sig").splitlines()))
    assert {"전위 (V)", "계열", "값 (계열 단위)", "표준오차 (계열 단위)",
            "상태", "기록", "영역", "성분"} <= set(rows[0])
    assert len(rows) == len(prepared.rows)
    assert rows[0]["표준오차 (계열 단위)"] == "불확도 없음"
    assert rows[0]["가로축 (cm⁻¹ 또는 V)"] == f"{prepared.rows[0].x:.2f}"
    assert manifest["references"]["result"] == prepared.result_ref.to_dict()
    assert manifest["references"]["evidence"] == prepared.evidence_ref.to_dict()
    for asset in manifest["assets"]:
        content = (destination / asset["path"]).read_bytes()
        assert sha256(content).hexdigest() == asset["sha256"]
        assert len(content) == asset["byte_length"]
    assert (destination / "figure.pdf").read_bytes() == prepared.asset("pdf")
    assert (destination / "figure.png").read_bytes() == prepared.asset("png")
    assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes
    page = PdfReader(BytesIO(prepared.asset("pdf"))).pages[0]
    assert float(page.mediabox.width) == pytest.approx(180 / 25.4 * 72, abs=0.01)
    png = prepared.asset("png")
    phys = png.find(b"pHYs")
    assert struct.unpack(">IIB", png[phys + 4:phys + 13]) == (23623, 23623, 1)
    with pytest.raises(FileExistsError):
        api.save_reviewed_a_package(prepared, data, receipt, destination)
    bad = {**_receipt(prepared, data, tmp_path / "bad"), "data_sha256": "0" * 64}
    with pytest.raises(ValueError):
        api.save_reviewed_a_package(prepared, data, bad, tmp_path / "bad")
    collision = tmp_path / "collision"

    def collide():
        collision.mkdir()
        (collision / "prior").write_bytes(b"prior")

    with pytest.raises(FileExistsError):
        api.save_reviewed_a_package(
            prepared, data, _receipt(prepared, data, collision), collision,
            before_commit=collide,
        )
    assert (collision / "prior").read_bytes() == b"prior"
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".reviewed-a")]


@pytest.mark.parametrize("family, series, expected", [
    ("potential_position_intensity", "중심 (cm⁻¹)", "2228.00"),
    ("area_fwhm", None, None),
])
def test_human_summary_projects_sealed_trend_rows_without_refitting(
    tmp_path, monkeypatch, family, series, expected,
):
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(api, result, family),
        FixedPageSpec(180, 180),
    )
    data = api.prepare_a_figure_data(prepared)
    monkeypatch.setattr(api, "publication_quantities", lambda *_: pytest.fail("save refit"))
    destination = tmp_path / "reviewed"
    api.save_reviewed_a_package(prepared, data, _receipt(prepared, data, destination), destination)
    with (destination / "summary_ko.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    series_label = series or api._A_SUMMARY_SERIES["area"][0]
    selected = next(row for row in rows if row["계열"] == series_label)
    assert selected["전위 (V)"] == f"{prepared.rows[0].potential_v:.3f}"
    sealed = next(row for row in prepared.rows if row.series == (
        "center_cm1" if expected is not None else "area"
    ))
    precision = 2 if expected is not None else 1
    if expected is None:
        assert sealed.standard_error is None
    assert selected["표준오차 (계열 단위)"] == (
        "불확도 없음" if sealed.standard_error is None
        else f"{sealed.standard_error:.{precision}f}"
    )
    assert selected["값 (계열 단위)"] == (expected or f"{sealed.y:.1f}")
    assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes


def test_summary_rounding_and_missing_uncertainty_use_display_only_values():
    api = _api()
    source = "D:/input/spot-a/record.asc"
    rows = (
        api.AFigureRow("center_cm1", "r1", source, "pseudo_voigt/1", 0,
                       -0.45678, -0.45678, 2212.34567, 0.12345,
                       "conditional_local_1se", None, "fit_success", "track"),
        api.AFigureRow("height", "r1", source, "pseudo_voigt/1", 0,
                       -0.45678, -0.45678, 150.8, None,
                       "unavailable", "no_covariance", "fit_success", "track"),
        api.AFigureRow("area", "r1", source, "pseudo_voigt/1", 0,
                       -0.45678, -0.45678, 800.678, None,
                       "unavailable", "no_covariance", "fit_success", "track"),
    )
    payload = api._summary_ko_bytes(rows)
    assert payload.startswith(b"\xef\xbb\xbf")
    records = list(csv.DictReader(payload.decode("utf-8-sig").splitlines()))
    assert [record["전위 (V)"] for record in records] == ["-0.457"] * 3
    assert [record["값 (계열 단위)"] for record in records] == [
        "2212.35", "151", "800.7",
    ]
    assert [record["표준오차 (계열 단위)"] for record in records] == [
        "0.12", "불확도 없음", "불확도 없음",
    ]
    assert [row.y for row in rows] == [2212.34567, 150.8, 800.678]


@pytest.mark.parametrize("figure_id", ["potential_position_intensity", "area_fwhm"])
def test_single_column_trend_page_keeps_axis_labels_apart(figure_id):
    from sers_core.reviewed_a_publication import (
        AFigureRow, AFigureSelection, _render_figure,
    )
    from sers_core.visuals import PublicationStyle, publication_rc_context

    upper, lower = (
        ("center_cm1", "height") if figure_id == "potential_position_intensity"
        else ("area", "fwhm_cm1")
    )
    rows = []
    for index, voltage in enumerate((-0.4, -0.2, 0.0, 0.2, 0.4)):
        for series, value in ((upper, 2210.0 + 2 * voltage), (lower, 1500.0 + 900 * voltage)):
            rows.append(AFigureRow(
                series, "region-1", f"record-{index}", "model/1", 0, voltage,
                voltage, value, 0.3, "conditional_local_1se", None, "ok", "track-0",
            ))
    selection = AFigureSelection(
        figure_id, "region-1", "model/1",
        tuple(f"record-{index}" for index in range(5)), (0,),
    )
    with publication_rc_context(PublicationStyle(font_size=8.0)):
        figure = _render_figure(selection, rows, FixedPageSpec(85, 70))
        renderer = figure.canvas.get_renderer()
        top, bottom = figure.axes
        top_label = top.yaxis.label.get_window_extent(renderer)
        bottom_label = bottom.yaxis.label.get_window_extent(renderer)
        # A rotated label taller than its panel runs into the neighbouring one.
        assert not top_label.overlaps(bottom_label)
        assert top_label.height <= top.get_window_extent(renderer).height
        # Both panels share the component markers, so one legend is enough.
        assert sum(axis.get_legend() is not None for axis in figure.axes) == 1


def test_trend_page_too_short_for_its_labels_is_refused():
    from sers_core.visuals import PublicationStyle, publication_rc_context

    selection, rows = _five_spot_reviewed_rows("potential_position_intensity")
    with publication_rc_context(PublicationStyle(font_size=8.0)):
        with pytest.raises(ValueError, match="too small"):
            _api()._render_figure(selection, rows, FixedPageSpec(85, 60))
        figure = _api()._render_figure(selection, rows, FixedPageSpec(85, 70))
    assert len(figure.axes) == 2

@pytest.mark.parametrize("width_mm", [60, 85])
def test_native_page_wraps_a_long_unbroken_file_name(width_mm):
    from sers_core.reviewed_a_publication import (
        AFigureRow, AFigureSelection, _render_figure,
    )
    from sers_core.visuals import PublicationStyle, publication_rc_context

    record = "D:/Data/EXP_2026_09_15_NIR_785NM/SPOT_A1_POTENTIAL_MINUS_0400MV_ACQ.ASC"
    x = np.linspace(2200.0, 2250.0, 60)
    y = np.exp(-(((x - 2225.0) / 8.0) ** 2))
    rows = [
        AFigureRow(series, "region-1", record, "model/1",
                   0 if series == "component" else None, 0.0,
                   float(xx), float(yy), None, "not_applicable", None, "ok", None)
        for series in ("observed", "model", "residual", "component")
        for xx, yy in zip(x, y)
    ]
    selection = AFigureSelection(
        "native_fit_residual", "region-1", "model/1", (record,), (0,),
    )
    with publication_rc_context(PublicationStyle(font_size=8.0)):
        # The fixed-page bounds check raises if the wrapped title overflows.
        figure = _render_figure(selection, rows, FixedPageSpec(width_mm, 70))
    assert "\n" in figure._suptitle.get_text()


def _five_spot_reviewed_rows(figure_id, component_indices=(0,)):
    """Synthetic sealed rows with distinct equal-potential observations."""
    api = _api()
    rows = []
    for spot_index, spot in enumerate(("SPOTA1", "SPOTB1", "SPOTC1", "SPOTD1", "SPOTE1")):
        for record_index, voltage in enumerate((-0.6, -0.3, 0.0, 0.0)):
            record_id = f"{spot}/record-{record_index}.asc"
            for component_index in component_indices:
                quantities = (
                    ("center_cm1", 2224 + spot_index + 10 * component_index + voltage),
                    ("height", 100 + 15 * spot_index + 10 * component_index + 20 * voltage),
                ) if figure_id == "potential_position_intensity" else (
                    ("area", 500 + 50 * spot_index + 20 * component_index + 30 * voltage),
                    ("fwhm_cm1", 4 + 0.2 * spot_index + component_index + voltage),
                )
                error = None if record_index == 1 else 0.2
                for series, value in quantities:
                    rows.append(api.AFigureRow(
                        series, "region-2", record_id,
                        f"pseudo_voigt/{max(component_indices) + 1}",
                        component_index, voltage, voltage, value + 0.025 * record_index,
                        error, "unavailable" if error is None else "conditional_local_1se",
                        "no_covariance" if error is None else None,
                        "fit_success", f"{spot}|component-{component_index}",
                    ))
    selection = api.AFigureSelection(
        figure_id, "region-2", f"pseudo_voigt/{max(component_indices) + 1}",
        tuple(dict.fromkeys(row.record_id for row in rows)), tuple(component_indices),
    )
    return selection, tuple(rows)


@pytest.mark.parametrize("figure_id", ["potential_position_intensity", "area_fwhm"])
@pytest.mark.parametrize("component_indices", [(0,), (0, 1, 2)])
@pytest.mark.parametrize("width_mm", [85, 180])
def test_reviewed_trends_identify_spots_and_components_without_changing_points(
    figure_id, component_indices, width_mm,
):
    from dataclasses import replace
    from matplotlib.colors import to_rgba
    from sers_core.visuals import PublicationStyle, publication_rc_context

    # Given: five SPOTs, missing SE, and distinct records at the same voltage.
    api = _api()
    selection, rows = _five_spot_reviewed_rows(figure_id, component_indices)
    spots = ("SPOTA1", "SPOTB1", "SPOTC1", "SPOTD1", "SPOTE1")
    expected_ids = {
        f"track:{index}:{spot}|component-{index}"
        for index in component_indices for spot in spots
    }
    figures = []
    signatures = []
    try:
        with publication_rc_context(PublicationStyle(font_size=8.0)):
            # When: render both ordinary and reversed input/component order.
            for selected, supplied in (
                (selection, rows),
                (replace(selection, component_indices=tuple(reversed(component_indices))),
                 tuple(reversed(rows))),
            ):
                figure = api._render_figure(selected, supplied, FixedPageSpec(width_mm, 100))
                figures.append(figure)
                axis_signatures = []
                for axis, series in zip(
                    figure.axes, tuple(dict.fromkeys(row.series for row in rows)), strict=True,
                ):
                    tracks = {
                        line.get_gid(): line for line in axis.lines
                        if (line.get_gid() or "").startswith("track:")
                    }
                    # Then: every point and every available SE belongs to its actual track.
                    assert set(tracks) == expected_ids
                    errors = {container.get_label(): container for container in axis.containers}
                    assert set(errors) == {
                        identity.replace("track:", "se:", 1) for identity in expected_ids
                    }
                    for identity, line in tracks.items():
                        _, component, track = identity.split(":", 2)
                        expected = sorted(
                            (row for row in rows if row.series == series
                             and row.component_index == int(component) and row.track_id == track),
                            key=lambda row: (row.x, row.record_id),
                        )
                        np.testing.assert_array_equal(line.get_xdata(), [row.x for row in expected])
                        np.testing.assert_array_equal(line.get_ydata(), [row.y for row in expected])
                        available = [row for row in expected if row.standard_error is not None]
                        bars = errors[identity.replace("track:", "se:", 1)].lines[2][0]
                        np.testing.assert_array_equal(
                            bars.get_segments(),
                            [[[row.x, row.y - row.standard_error],
                              [row.x, row.y + row.standard_error]] for row in available],
                        )
                        np.testing.assert_allclose(
                            bars.get_colors(), np.atleast_2d(to_rgba(line.get_color())),
                        )
                    axis_signatures.append({
                        identity: (line.get_color(), line.get_marker(), line.get_linestyle())
                        for identity, line in tracks.items()
                    })
                    bounds = axis.get_tightbbox(figure.canvas.get_renderer()).transformed(
                        figure.transFigure.inverted(),
                    )
                    assert bounds.x0 >= -1e-6 and bounds.y0 >= -1e-6
                    assert bounds.x1 <= 1 + 1e-6 and bounds.y1 <= 1 + 1e-6
                assert axis_signatures[0] == axis_signatures[1]
                signatures.append(axis_signatures[0])
                spot_styles = {}
                for spot in spots:
                    styles = {
                        axis_signatures[0][f"track:{index}:{spot}|component-{index}"][:2]
                        for index in component_indices
                    }
                    assert len(styles) == 1
                    spot_styles[spot] = next(iter(styles))
                assert len({color for color, _marker in spot_styles.values()}) == 5
                assert len({marker for _color, marker in spot_styles.values()}) == 5
                assert len({
                    axis_signatures[0][f"track:{index}:SPOTA1|component-{index}"][2]
                    for index in component_indices
                }) == len(component_indices)
                legend = figure.axes[0].get_legend()
                assert legend is not None
                assert figure.axes[1].get_legend() is None
                handles = dict(zip(
                    (text.get_text() for text in legend.get_texts()),
                    legend.legend_handles, strict=True,
                ))
                assert set(spots) <= set(handles)
                for spot in spots:
                    handle = handles[spot]
                    assert (handle.get_color(), handle.get_marker()) == spot_styles[spot]
                if len(component_indices) > 1:
                    for index in component_indices:
                        assert handles[f"component {index + 1}"].get_linestyle() == (
                            axis_signatures[0][f"track:{index}:SPOTA1|component-{index}"][2]
                        )
        assert signatures[0] == signatures[1]
    finally:
        for figure in figures:
            figure.clear()
            figure.set_canvas(None)


@pytest.mark.parametrize("family", [
    "native_fit_residual", "potential_position_intensity", "area_fwhm",
])
@pytest.mark.parametrize("units", [None, "counts", "normalized units"])
def test_reviewed_axes_use_explicit_units_or_unknown_without_rescaling(family, units):
    from sers_core.visuals import PublicationStyle, publication_rc_context

    # Given: existing synthetic resolved quantities and an explicit presentation unit.
    api = _api()
    result = _a_reference_result("source.asc")
    selection = _selection(api, result, family)
    rows = api._resolved_rows(result, selection)
    arguments = {} if units is None else {"intensity_units": units}
    with publication_rc_context(PublicationStyle(font_size=8.0)):
        # When: draw the actual reviewed renderer.
        figure = api._render_figure(selection, rows, FixedPageSpec(85, 100), **arguments)
    try:
        # Then: dimensioned axes identify the supplied unit, never an inferred count scale.
        expected = units or "units unknown"
        axes = figure.axes if family == "native_fit_residual" else (
            figure.axes[1] if family == "potential_position_intensity" else figure.axes[0],
        )
        for axis in axes:
            label = " ".join(axis.get_ylabel().split())
            assert expected in label
            if units is None:
                assert "counts" not in label
        if family == "area_fwhm":
            assert "cm$^{-1}$" in figure.axes[0].get_ylabel()
        assert rows == api._resolved_rows(result, selection)
    finally:
        figure.clear()
        figure.set_canvas(None)


@pytest.mark.parametrize("family", [
    "native_fit_residual", "potential_position_intensity", "area_fwhm",
])
def test_preparation_forwards_shared_result_units_and_preserves_sealed_rows(
    tmp_path, monkeypatch, family,
):
    from sers_core.plotting import _result_intensity_units

    # Given: the existing normalized synthetic result and the shared unit projection.
    api = _api()
    result = _a_reference_result(str(tmp_path / "source.asc"))
    selection = _selection(api, result, family)
    expected_rows = api._resolved_rows(result, selection)
    expected_units = _result_intensity_units(result)
    assert expected_units is not None
    renderer = api._render_figure
    seen = []

    def capture(selected, rows, spec, **kwargs):
        seen.append(kwargs.get("intensity_units"))
        return renderer(selected, rows, spec, **kwargs)

    monkeypatch.setattr(api, "_render_figure", capture)
    # When: prepare through the real publication boundary.
    prepared = api.prepare_a_figure(
        result, build_a_references(result), selection, FixedPageSpec(85, 100),
    )
    # Then: labels receive the shared projection while all machine rows remain exact.
    assert seen == [expected_units]
    assert prepared.rows == expected_rows


@pytest.mark.parametrize("family", [
    "native_fit_residual", "potential_position_intensity", "area_fwhm",
])
def test_sealed_summary_does_not_certify_counts_without_a_unit_field(family):
    # Given: serialized numerical rows, whose closed schema has no certified unit field.
    api = _api()
    result = _a_reference_result("source.asc")
    rows = api._resolved_rows(result, _selection(api, result, family))
    # When: project the display-only companion.
    records = list(csv.DictReader(
        api._summary_ko_bytes(rows).decode("utf-8-sig").splitlines(),
    ))
    # Then: machine series keys still select the display rows without a false count claim.
    assert len(records) == len(rows)
    for row, record in zip(rows, records, strict=True):
        assert record["계열"] == api._A_SUMMARY_SERIES[row.series][0]
        assert "counts" not in record["계열"]
        assert record["기록"] == row.record_id
        assert record["영역"] == row.region_id
