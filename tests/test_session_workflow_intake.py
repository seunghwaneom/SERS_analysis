from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.io import InputAdmissionError
from sers_core.session_workflow import SessionWorkflow
from sers_core.potential_response_types import BandRole, PotentialResponseSettings
from sers_core.spot_summary import summary_cohort_id
from sers_core.types import SpectralRecord


def _write_spectrum(path: Path, center: float = 2200.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(1700.0, 2400.0, 71)
    y = 10.0 + np.exp(-((x - center) / 20.0) ** 2)
    np.savetxt(path, np.c_[x, y])


def _write_domain(path: Path, low: float, high: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(low, high, 71)
    np.savetxt(path, np.c_[x, np.ones_like(x)])


def _mixed_source(tmp_path: Path) -> Path:
    source = tmp_path / "intake"
    _write_spectrum(source / "experiment-a" / "Spot A" / "sample_+0.1V.asc")
    _write_spectrum(source / "experiment-b" / "Spot B" / "sample_+0.2V.asc")
    return source


def _record(path: Path) -> SpectralRecord:
    x = np.linspace(1700.0, 2400.0, 71)
    return SpectralRecord(
        filepath=str(path),
        datetime=None,
        voltage=0.1,
        suffix=0,
        spot_folder="Spot A",
        spot_letter="A",
        wavenumbers=x,
        intensities=np.ones_like(x),
        metadata={"voltage_kind": "applied", "is_voltage_applied": True},
    )


def _review(source: Path | None = None) -> dict[str, object]:
    records: list[dict[str, object]] = []
    if source is not None:
        records.append(
            {
                "record_id": str(source),
                "source_id": str(source),
                "raw_file_sha256": sha256(source.read_bytes()).hexdigest(),
            }
        )
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {
            "input_sha256": "a" * 64,
            "records": records,
            "exclusions": [],
            "calibration_status": "observed_profile_uncalibrated",
        },
        "candidate_set": {
            "candidates": [
                {
                    "candidate_id": "candidate-cn",
                    "center_cm1": 2225.0,
                    "bounds_cm1": [2200.0, 2250.0],
                }
            ]
        },
    }


def _settings(**changes: object) -> PotentialResponseSettings:
    settings = PotentialResponseSettings(
        bands=(
            BandRole(
                "CN",
                "candidate-cn",
                (2200.0, 2250.0),
                "analyst",
            ),
        ),
        models=("R",),
    )
    return replace(settings, **changes)


def _reviewed_workflow(tmp_path: Path, *, file_backed: bool = False) -> SessionWorkflow:
    source = tmp_path / "potential_+0.1V.asc"
    if file_backed:
        _write_spectrum(source)
    workflow = SessionWorkflow()
    workflow._state.potential_source = str(source)
    workflow._state.potential_records = (_record(source),)
    workflow._state.potential_review = _review(source if file_backed else None)
    return workflow


def test_native_intake_retains_sibling_cohorts_without_discovery(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0)
    monkeypatch.setattr(
        workflow.controller,
        "preview",
        lambda *_args, **_kwargs: pytest.fail("intake must not discover candidates"),
    )

    admission = workflow.load_native_records()

    assert workflow.native_admission is admission
    assert workflow.records == []
    assert len(workflow.native_cohorts) == 2
    with pytest.raises(ValueError):
        workflow.select_native_cohort("")
    first, second = workflow.native_cohorts
    first_records = workflow.select_native_cohort(first)
    second_records = workflow.select_native_cohort(second)
    assert {summary_cohort_id(record) for record in first_records} == {first}
    assert {summary_cohort_id(record) for record in second_records} == {second}
    assert workflow.native_admission is admission


def test_explicit_members_preserve_admission_and_reject_foreign_records(tmp_path):
    source = tmp_path / "Spot A"
    _write_spectrum(source / "first.asc")
    _write_spectrum(source / "second.asc")
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0)
    admission = workflow.load_native_records()
    member = admission.records[0].filepath

    selected = workflow.select_native_cohort("", member_paths=(member,))

    assert tuple(record.filepath for record in selected) == (member,)
    assert workflow.native_admission is admission
    for invalid in ((), (member, member), (str(tmp_path / "foreign.asc"),)):
        with pytest.raises(ValueError):
            workflow.select_native_cohort("", member_paths=invalid)
        assert tuple(record.filepath for record in workflow.records) == (member,)
    workflow.close()


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ((1900.0, 2200.0), "ready"),
        ((1800.0, 2300.0), "ready"),
        ((1700.0, 2200.0), "manual_outside_coverage"),
        ((1900.0, 2400.0), "manual_outside_coverage"),
        ((99999.0, 100000.0), "manual_outside_coverage"),
        ((1700.0, 1800.0), "manual_outside_coverage"),
    ],
)
def test_native_range_status_and_preflight_for_shared_coverage(
    tmp_path, monkeypatch, requested, expected,
):
    source = tmp_path / "Spot A"
    _write_spectrum(source / "first.asc")
    x = np.linspace(1800.0, 2300.0, 51)
    np.savetxt(source / "second.asc", np.c_[x, np.ones_like(x)])
    workflow = SessionWorkflow()
    workflow.configure(str(source), *requested)
    assert workflow.native_range_status.code == "awaiting_selection"
    assert workflow.native_range_status.requested_low is None
    assert workflow.native_range_status.shared_low is None
    admission = workflow.load_native_records()
    assert workflow.native_range_status.code == "awaiting_selection"
    selected = workflow.select_native_cohort("")
    status = workflow.native_range_status
    assert status.code == expected
    assert (status.requested_low, status.requested_high) == requested
    assert (status.shared_low, status.shared_high) == (1800.0, 2300.0)
    assert selected == tuple(admission.records)
    with pytest.raises(FrozenInstanceError):
        status.code = "ready"

    if expected == "ready":
        return

    def forbidden(*_args, **_kwargs):
        pytest.fail("Invalid manual bounds must stop before background, provider or discovery.")

    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background", forbidden)
    monkeypatch.setattr("sers_core.session_workflow.run_analysis_on_records", forbidden)
    monkeypatch.setattr(workflow.controller, "preview", forbidden)
    workflow._state.joint_a_binding = "existing-joint-binding"
    for action in (workflow.prepare_background_view, workflow.discover):
        with pytest.raises(ValueError, match="Requested candidate window.*shared native coverage") as error:
            action()
        assert f"{requested[0]:g}-{requested[1]:g}" in str(error.value)
        assert "1800-2300" in str(error.value)
        assert workflow._state.joint_a_binding == "existing-joint-binding"
        assert workflow.background is None
        assert workflow.draft.candidates is None
        assert workflow.records == list(selected)
        assert workflow.native_admission is admission
        assert workflow.native_range_status is status


def test_native_range_no_common_coverage_blocks_before_background_or_discovery(
    tmp_path, monkeypatch,
):
    source = tmp_path / "Spot A"
    _write_spectrum(source / "first.asc")
    x = np.linspace(2500.0, 2600.0, 11)
    np.savetxt(source / "second.asc", np.c_[x, np.ones_like(x)])
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0)
    admission = workflow.load_native_records()
    workflow.select_native_cohort("")
    status = workflow.native_range_status
    assert status.code == "no_common_coverage"
    assert (status.requested_low, status.requested_high) == (2200.0, 2280.0)
    assert (status.shared_low, status.shared_high) == (2500.0, 2400.0)

    def forbidden(*_args, **_kwargs):
        pytest.fail("No shared coverage must block all expensive preparation.")

    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background", forbidden)
    monkeypatch.setattr(workflow.controller, "preview", forbidden)
    for action in (workflow.prepare_background_view, workflow.discover):
        with pytest.raises(ValueError, match="no common coverage") as error:
            action()
        assert "2200-2280" in str(error.value)
        assert "2500-2400" in str(error.value)
        assert workflow.native_admission is admission
        assert workflow.background is None


def test_automatic_range_waits_for_selection_then_applies_homogeneous_cohort(tmp_path):
    source = tmp_path / "Spot A"
    _write_domain(source / "first.asc", 1700.0, 2400.0)
    _write_domain(source / "second.asc", 1700.0, 2400.0)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0, "endpoint", auto_range=True)
    placeholder = workflow.draft.acquisition_profile
    admission = workflow.load_native_records()
    assert workflow.native_range_status.code == "awaiting_selection"
    assert workflow.draft.acquisition_profile is placeholder
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (2200.0, 2280.0)
    with pytest.raises(ValueError, match="Select a native cohort"):
        workflow.discover()
    assert workflow.native_range_status.code == "awaiting_selection"
    selected = workflow.select_native_cohort("")
    status = workflow.native_range_status
    assert selected == tuple(admission.records)
    assert status.code == "ready"
    assert status.envelope == status.interval == (1700.0, 2400.0)
    assert status.narrowed is False
    assert status.proposal_digest is None
    assert status.per_record_coverage == tuple(
        (record.filepath, 1700.0, 2400.0) for record in selected
    )
    assert (status.requested_low, status.requested_high) == status.interval
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == status.interval
    assert workflow.draft.acquisition_profile.region_search.fallback_region_cm1 == status.interval
    assert workflow.draft.lifecycle == "needs_discovery"
    receipt = dict(dict(workflow.draft.preprocessing_provenance)["search_range_review"])
    assert receipt == {
        "schema": "cohort-search-range/v1", "mode": "automatic",
        "envelope": status.envelope, "interval": status.interval,
        "narrowed": False, "proposal_digest": None, "confirmed": True,
    }
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range("x" * 64)


def test_automatic_range_narrowing_requires_exact_confirmation(tmp_path, monkeypatch):
    source = tmp_path / "Spot A"
    _write_domain(source / "first.asc", 1700.0, 2400.0)
    _write_domain(source / "second.asc", 1800.0, 2300.0)
    workflow = SessionWorkflow()
    workflow.configure(
        str(source), 2200.0, 2280.0, "endpoint", endpoint_leveling=True,
        assessment_fit_attempts=4, assessment_fit_maxfev=2300, auto_range=True,
    )
    original = workflow.draft.acquisition_profile
    original_provenance = dict(workflow.draft.preprocessing_provenance)
    admission = workflow.load_native_records()
    selected = workflow.select_native_cohort("")
    status = workflow.native_range_status
    assert status.code == "confirmation_required"
    assert status.envelope == (1700.0, 2400.0)
    assert status.interval == (1800.0, 2300.0)
    assert status.narrowed is True
    assert status.per_record_coverage == tuple(
        (record.filepath, float(min(record.wavenumbers)), float(max(record.wavenumbers)))
        for record in selected
    )
    assert len(status.proposal_digest) == 64
    assert workflow.draft.acquisition_profile is original
    assert "search_range_review" not in dict(workflow.draft.preprocessing_provenance)

    def forbidden(*_args, **_kwargs):
        pytest.fail("An unconfirmed proposal cannot execute background or discovery.")

    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background", forbidden)
    monkeypatch.setattr(workflow.controller, "preview", forbidden)
    for action in (workflow.prepare_background_view, workflow.discover):
        with pytest.raises(ValueError, match="confirmation_required"):
            action()
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range("0" * 64)
    assert workflow.native_range_status is status
    assert workflow.draft.acquisition_profile is original
    workflow.confirm_native_range(status.proposal_digest)
    assert workflow.native_range_status.code == "ready"
    assert (workflow.native_range_status.requested_low,
            workflow.native_range_status.requested_high) == status.interval
    assert workflow.native_admission is admission
    assert workflow.native_cohort_id == summary_cohort_id(selected[0])
    assert workflow.records == list(selected)
    assert workflow.draft.lifecycle == "needs_discovery"
    profile = workflow.draft.acquisition_profile
    assert profile.region_search.search_range_cm1 == status.interval
    assert profile.region_search.fallback_region_cm1 == status.interval
    assert profile.discovery == original.discovery
    assert workflow.config.acquisition_profile == profile
    provenance = dict(workflow.draft.preprocessing_provenance)
    for key in ("despike", "endpoint_leveling", "fitting"):
        assert provenance[key] == original_provenance[key]
    assert dict(provenance["search_range_review"]) == {
        "schema": "cohort-search-range/v1", "mode": "automatic",
        "envelope": status.envelope, "interval": status.interval,
        "narrowed": True, "proposal_digest": status.proposal_digest, "confirmed": True,
    }
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range(status.proposal_digest)
    monkeypatch.undo()
    assert workflow.prepare_background_view() is workflow.background


@pytest.mark.parametrize("narrowed", [False, True])
def test_automatic_range_reaches_reviewed_references_without_refitting(tmp_path, monkeypatch, narrowed):
    from sers_core.reporting import validate_a_evidence_reference, validate_a_result_reference
    from tests.test_reviewed_a_publication import resolved_a_workflow

    workflow = resolved_a_workflow(tmp_path, auto_range=True, narrowed=narrowed)
    try:
        result = workflow.result
        status = workflow.native_range_status
        monkeypatch.setattr("sers_core.session_workflow.run_analysis_on_records",
                            lambda *_args, **_kwargs: pytest.fail("review preparation refitted"))

        references = workflow.prepare_a_result_review()

        assert workflow.result is result
        assert workflow.a_result_references == references
        assert workflow.a_result_review is None
        evidence = references.evidence_ref.to_dict()["projection"]
        receipt = evidence["preprocessing"]["search_range_review"]
        assert receipt == {
            "schema": "cohort-search-range/v1", "mode": "automatic",
            "envelope": [2160.0, 2320.0],
            "interval": [2180.0, 2300.0] if narrowed else [2160.0, 2320.0],
            "narrowed": narrowed, "proposal_digest": status.proposal_digest, "confirmed": True,
        }
        science = references.result_ref.to_dict()["projection"]
        assert "search_range_review" not in science["preprocessing"]
        assert science["effective_profile"]["region_search"]["search_range_cm1"] == receipt["interval"]
        validate_a_result_reference(references.result_ref.to_dict())
        validate_a_evidence_reference(references.evidence_ref.to_dict())
        workflow.approve_a_result_review()
        assert workflow.a_result_review.result_sha256 == references.result_ref.sha256
    finally:
        workflow.close()


def test_automatic_range_ignores_other_cohort_and_retires_old_proposal(tmp_path):
    source = tmp_path / "intake"
    wide = source / "experiment-a" / "Spot A"
    narrow = source / "experiment-b" / "Spot B"
    _write_domain(wide / "first.asc", 1700.0, 2400.0)
    _write_domain(wide / "second.asc", 1700.0, 2400.0)
    _write_domain(narrow / "third.asc", 1800.0, 2300.0)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0, auto_range=True)
    admission = workflow.load_native_records()
    wide_id = next(id_ for id_ in workflow.native_cohorts if "experiment-a" in id_)
    narrow_id = next(id_ for id_ in workflow.native_cohorts if "experiment-b" in id_)
    workflow.select_native_cohort(wide_id)
    assert len(admission.records) == 3
    assert workflow.native_range_status.code == "ready"
    assert workflow.native_range_status.interval == (1700.0, 2400.0)
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (1700.0, 2400.0)
    workflow.select_native_cohort(narrow_id)
    assert workflow.native_range_status.code == "ready"
    assert workflow.native_range_status.interval == (1800.0, 2300.0)
    assert workflow.native_admission is admission
    workflow.select_native_cohort(wide_id)
    assert workflow.native_range_status.interval == (1700.0, 2400.0)
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (1700.0, 2400.0)


def test_automatic_range_rejects_proposal_after_processing_settings_change(tmp_path):
    source = tmp_path / "Spot A"
    _write_domain(source / "first.asc", 1700.0, 2400.0)
    _write_domain(source / "second.asc", 1800.0, 2300.0)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0, auto_range=True)
    workflow.load_native_records()
    workflow.select_native_cohort("")
    pending = workflow.native_range_status
    workflow.controller.invalidate_for_preprocessing_change(
        despike_enabled=False, endpoint_leveling_enabled=False,
    )
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range(pending.proposal_digest)
    assert workflow.native_range_status is pending
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (2200.0, 2280.0)


def test_automatic_range_switch_retires_proposal_and_background(tmp_path):
    source = tmp_path / "intake"
    _write_domain(source / "experiment-a" / "Spot A" / "first.asc", 1700.0, 2400.0)
    _write_domain(source / "experiment-a" / "Spot A" / "second.asc", 1800.0, 2300.0)
    _write_domain(source / "experiment-b" / "Spot B" / "third.asc", 1700.0, 2400.0)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0, "endpoint", auto_range=True)
    admission = workflow.load_native_records()
    first, second = workflow.native_cohorts
    workflow.select_native_cohort(first)
    pending = workflow.native_range_status
    assert pending.code == "confirmation_required"
    workflow.confirm_native_range(pending.proposal_digest)
    workflow.prepare_background_view()
    assert workflow.background is not None
    workflow.select_native_cohort(second)
    assert workflow.native_range_status.code == "ready"
    assert workflow.background is None
    assert workflow.draft.candidates is None
    assert workflow.native_admission is admission
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range(pending.proposal_digest)
    workflow.select_native_cohort(first)
    assert workflow.native_range_status.code == "confirmation_required"
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (1700.0, 2400.0)
    assert "search_range_review" not in dict(workflow.draft.preprocessing_provenance)


def test_automatic_range_no_common_coverage_blocks(tmp_path, monkeypatch):
    source = tmp_path / "Spot A"
    _write_domain(source / "first.asc", 1700.0, 2000.0)
    _write_domain(source / "second.asc", 2100.0, 2400.0)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 2200.0, 2280.0, auto_range=True)
    workflow.load_native_records()
    workflow.select_native_cohort("")
    status = workflow.native_range_status
    assert status.code == "no_common_coverage"
    assert status.envelope == (1700.0, 2400.0)
    assert status.interval == (2100.0, 2000.0)
    assert status.proposal_digest is None
    assert workflow.draft.acquisition_profile.region_search.search_range_cm1 == (2200.0, 2280.0)
    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background",
                        lambda *_args, **_kwargs: pytest.fail("No background allowed."))
    for action in (workflow.prepare_background_view, workflow.discover):
        with pytest.raises(ValueError, match="no_common_coverage"):
            action()
    with pytest.raises(ValueError, match="absent or stale"):
        workflow.confirm_native_range("0" * 64)


def test_native_range_recovery_after_resubmitting_bounds(tmp_path):
    source = tmp_path / "Spot A"
    _write_spectrum(source / "first.asc")
    workflow = SessionWorkflow()
    workflow.configure(str(source), 99999.0, 100000.0)
    workflow.load_native_records()
    workflow.select_native_cohort("")
    assert workflow.native_range_status.code == "manual_outside_coverage"
    workflow.configure(str(source), 2200.0, 2280.0, "endpoint")
    assert workflow.native_range_status.code == "awaiting_selection"
    workflow.load_native_records()
    workflow.select_native_cohort("")
    assert workflow.native_range_status.code == "ready"
    assert (workflow.native_range_status.requested_low,
            workflow.native_range_status.requested_high) == (2200.0, 2280.0)
    assert len(workflow.records) == 1
    assert workflow.prepare_background_view() is workflow.background


@pytest.mark.parametrize("bounds", [(2200.0, 2200.0), (2280.0, 2200.0),
                                   (float("nan"), 2280.0), (2200.0, float("inf"))])
def test_invalid_search_bounds_fail_before_native_admission(tmp_path, bounds):
    source = tmp_path / "Spot A"
    _write_spectrum(source / "first.asc")
    workflow = SessionWorkflow()
    with pytest.raises(ValueError, match="finite increasing pair"):
        workflow.configure(str(source), *bounds)
    assert workflow.native_admission is None
    assert workflow.native_range_status.code == "awaiting_selection"


def test_background_publishes_before_discovery_and_reuses_only_exact_binding(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0, "endpoint")
    workflow.load_native_records()
    workflow.select_native_cohort(workflow.native_cohorts[0])
    assert workflow.background is None
    assert workflow.draft.candidates is None

    from sers_core.discovery_background import prepare_discovery_background as prepare

    calls = []

    def counted(records, config, **kwargs):
        calls.append(tuple(record.filepath for record in records))
        return prepare(records, config, **kwargs)

    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background", counted)
    workflow.prepare_background_view()
    background = workflow.background
    assert background is not None
    assert len(calls) == 1
    assert workflow.draft.candidates is None
    workflow.discover()
    assert workflow.background is background
    assert len(calls) == 1
    assert workflow.draft.candidates is not None

    workflow._state.background = replace(background, record_digests=())
    workflow.discover()
    assert len(calls) == 2
    assert workflow.background.record_digests
    workflow._state.background = replace(workflow.background, profile_sha256="a" * 64)
    workflow.discover()
    assert len(calls) == 3
    assert workflow.background.profile_sha256 == workflow.config.acquisition_profile_sha256
    workflow.select_native_cohort(workflow.native_cohort_id)
    assert workflow.background is None
    workflow.configure(str(source), 1800.0, 2300.0, "endpoint")
    assert workflow.background is None


def test_pipeline_receives_complete_intake_not_only_selected_cohort(tmp_path, monkeypatch):
    workflow = SessionWorkflow()
    workflow.configure(str(_mixed_source(tmp_path)), 1800.0, 2300.0)
    admission = workflow.load_native_records()
    selected = workflow.select_native_cohort(workflow.native_cohorts[0])
    captured = {}
    sentinel = object()

    def pipeline(records, config, plan, **kwargs):
        captured["records"] = tuple(records)
        captured["admission"] = kwargs["input_admission"]
        return sentinel

    monkeypatch.setattr("sers_core.session_workflow.run_analysis_on_records", pipeline)
    assert workflow._run_pipeline() is sentinel
    assert captured["admission"] is admission
    assert captured["records"] == tuple(selected)
    assert len(admission.loaded) == 2
    assert len(captured["records"]) == 1


def test_partial_native_admission_remains_blocked_at_selection(tmp_path):
    source = tmp_path / "intake"
    _write_spectrum(source / "Spot A" / "sample_+0.1V.asc")
    (source / "Spot A" / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0)

    admission = workflow.load_native_records()

    assert admission.has_skipped
    with pytest.raises(InputAdmissionError):
        workflow.select_native_cohort(workflow.native_cohorts[0])
    assert workflow.records == []


def test_background_worker_does_not_publish_before_poll(tmp_path):
    workflow = SessionWorkflow()
    workflow.configure(str(_mixed_source(tmp_path)), 1800.0, 2300.0, "endpoint")
    workflow.load_native_records()
    workflow.select_native_cohort(workflow.native_cohorts[0])
    workflow.start(workflow.prepare_background_view, "Background")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    assert workflow.background is None
    workflow.poll()
    assert workflow.background is not None
    assert workflow.draft.candidates is None


def test_potential_intake_requires_explicit_experiment_without_review(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    monkeypatch.setattr(
        "sers_core.session_workflow.review_potential_response_records",
        lambda *_args, **_kwargs: pytest.fail("intake and selection must not review candidates"),
    )

    intake = workflow.load_potential_response_records()

    assert intake
    assert workflow.potential_records == ()
    assert len(workflow.potential_experiments) == 2
    with pytest.raises(ValueError):
        workflow.select_potential_response_experiment("")
    selected_id = workflow.potential_experiments[0]
    selected = workflow.select_potential_response_experiment(selected_id)
    assert {summary_cohort_id(record) for record in selected} == {selected_id}
    assert workflow.potential_experiment_id == selected_id
    assert len(intake) == 2


def test_apply_approve_and_identical_submission_preserve_current_evidence(tmp_path):
    workflow = _reviewed_workflow(tmp_path)
    records = workflow.potential_records
    review = workflow.potential_review
    workflow._state.potential_result = SimpleNamespace()
    workflow._state.potential_last_export = tmp_path / "old-report"

    applied = workflow.apply_reviewed_potential_response_settings(_settings())
    workflow._state.potential_result = result = SimpleNamespace()
    workflow._state.potential_last_export = export = tmp_path / "current-report"
    workflow.approve_potential_response()
    revision = workflow.revision

    identical = workflow.apply_reviewed_potential_response_settings(applied.to_dict())

    assert identical is applied
    assert workflow.potential_records is records
    assert workflow.potential_review is review
    assert workflow.potential_result is result
    assert workflow.potential_last_export == export
    assert workflow.potential_approved
    assert workflow.revision == revision

    changed = workflow.apply_reviewed_potential_response_settings(
        replace(applied, starts=applied.starts + 1)
    )
    assert changed.starts == applied.starts + 1
    assert workflow.potential_records is records
    assert workflow.potential_review is review
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None
    assert not workflow.potential_approved


def test_apply_reviewed_settings_rejects_mismatch_atomically(tmp_path):
    workflow = _reviewed_workflow(tmp_path)
    before = workflow._state
    revision = workflow.revision

    with pytest.raises(ValueError, match="match|stale"):
        workflow.apply_reviewed_potential_response_settings(
            _settings(review_input_sha256="b" * 64)
        )

    assert workflow._state is before
    assert workflow.potential_settings is None
    assert workflow.revision == revision


def test_approved_run_delegates_without_consuming_current_approval(tmp_path, monkeypatch):
    workflow = _reviewed_workflow(tmp_path)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow.approve_potential_response()
    result = SimpleNamespace()
    calls: list[bool] = []
    monkeypatch.setattr(
        SessionWorkflow,
        "run_potential_response",
        lambda self: calls.append(self.potential_approved) or result,
    )

    assert workflow.run_approved_potential_response() is result
    assert calls == [True]
    assert workflow.potential_approved
    assert workflow.run_approved_potential_response() is result


def test_raw_change_clears_approval_result_and_export(tmp_path):
    workflow = _reviewed_workflow(tmp_path, file_backed=True)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow._state.potential_result = SimpleNamespace()
    workflow._state.potential_last_export = tmp_path / "report"
    workflow.approve_potential_response()
    Path(workflow.potential_source).write_bytes(b"changed")

    with pytest.raises(ValueError, match="changed since review"):
        workflow.run_approved_potential_response()

    assert not workflow.potential_approved
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None


def test_late_worker_cannot_restore_approval_or_result(tmp_path, monkeypatch):
    workflow = _reviewed_workflow(tmp_path)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow.approve_potential_response()
    entered, release = Event(), Event()
    completed = SimpleNamespace(to_payload=lambda: {"status": "complete"})

    def blocked_run(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)
        return completed

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response", blocked_run
    )
    workflow.start(workflow.run_approved_potential_response, "approved run")
    assert entered.wait(5)

    workflow.block_form_submission_while_busy()
    assert not workflow.potential_approved
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    workflow.poll()

    assert workflow.potential_result is None
    assert workflow.potential_last_export is None
    assert not workflow.potential_approved


def test_reviewed_destination_is_fresh_and_outside_the_full_directory_intake(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    destination = tmp_path / "reviewed-report"
    assert workflow.validate_reviewed_potential_destination(destination) == destination.resolve()
    assert not destination.exists()

    for nested in (
        source,
        source / "new-report",
        source / "experiment-b" / "Spot B" / "selected-excluded-report",
    ):
        with pytest.raises(ValueError, match="outside the original intake"):
            workflow.validate_reviewed_potential_destination(nested)


def test_reviewed_destination_rejects_existing_and_dangling_link_paths(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    existing = tmp_path / "existing-report"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        workflow.validate_reviewed_potential_destination(existing)

    dangling = tmp_path / "dangling-report"
    try:
        dangling.symlink_to(tmp_path / "missing-report", target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable on this platform")
    with pytest.raises(FileExistsError, match="already exists"):
        workflow.validate_reviewed_potential_destination(dangling)
    assert not (tmp_path / "missing-report").exists()


def test_reviewed_destination_rejects_directory_aliases_when_supported(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    alias = tmp_path / "intake-alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable on this platform")

    with pytest.raises(ValueError, match="outside the original intake"):
        workflow.validate_reviewed_potential_destination(alias / "future-report")
    assert not (alias / "future-report").exists()


def test_reviewed_destination_requires_a_captured_directory_scope(tmp_path):
    source = tmp_path / "potential.asc"
    _write_spectrum(source)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    with pytest.raises(ValueError, match="captured directory intake"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report")

    rootless = _reviewed_workflow(tmp_path)
    with pytest.raises(ValueError, match="captured directory intake"):
        rootless.validate_reviewed_potential_destination(tmp_path / "rootless-report")


def test_reviewed_destination_fails_closed_when_original_directory_changes(tmp_path):
    source = tmp_path / "intake"
    _write_spectrum(source / "Spot A" / "sample_+0.1V.asc")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    moved = tmp_path / "moved-intake"
    source.rename(moved)

    with pytest.raises(ValueError, match="unavailable"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report")

    source.mkdir()
    with pytest.raises(ValueError, match="replaced|current"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report-2")


def test_reviewed_source_scope_lifetime_tracks_source_changes_worker_snapshots_and_reset(
    tmp_path,
):
    first_source = _mixed_source(tmp_path / "first")
    second_source = _mixed_source(tmp_path / "second")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(first_source))
    first_admission = workflow._state.potential_source_admission
    assert first_admission is not None

    workflow.configure(str(tmp_path), 1800.0, 2300.0)
    assert workflow._state.potential_source_admission is first_admission

    workflow.start(
        lambda: workflow.configure_potential_response(str(second_source)),
        "Replace potential-response source",
    )
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow._state.potential_source_admission is first_admission

    assert workflow.poll()
    second_admission = workflow._state.potential_source_admission
    assert second_admission is not None
    assert second_admission is not first_admission
    assert second_admission.canonical_path == second_source.resolve()

    workflow.reset()
    assert workflow._state.potential_source_admission is None


def test_reviewed_destination_validation_does_not_read_source_or_discover(
    tmp_path, monkeypatch,
):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("reviewed destination validation must be metadata-only")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(
        "sers_core.session_workflow.load_spectral_data",
        forbidden,
    )
    monkeypatch.setattr(
        "sers_core.session_workflow.load_spectral_record",
        forbidden,
    )
    destination = tmp_path / "reviewed-report"
    assert workflow.validate_reviewed_potential_destination(destination) == destination.resolve()
    assert not destination.exists()
