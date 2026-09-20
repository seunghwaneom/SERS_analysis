from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from sers_core.cpa_band import CPA_BAND_MODELS, compare_cpa_band
from sers_core.cpa_preset import P0CPAPreset
from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.models import pseudo_voigt
from sers_core.io import P0_OUTPUT_MARKER, UNCONFIRMED_ANALYSIS_PERMISSION_LABEL
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


def _write_cpa_source(root: Path) -> Path:
    source = root / "cpa" / "Au" / "SPOTA"
    source.mkdir(parents=True)
    x = np.linspace(1700.0, 2420.0, 1200)
    x[1::2] += 0.003
    background = 800.0 + 0.2 * (x - 1700.0)
    peak = 2000.0 / (1.0 + ((x - 1998.0) / 10.0) ** 2)
    rows = "\n".join(
        f"{xi:.6f} {yi:.6f}"
        for xi, yi in zip(x, background + peak, strict=True)
    )
    path = source / "cpa_SPOTA_-0.4V.asc"
    path.write_text(
        "Date and Time: Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\n"
        "Exposure Time: 10\n"
        + rows
        + "\n",
        encoding="utf-8",
    )
    return path


def _fast_preset() -> P0CPAPreset:
    default = P0CPAPreset()
    settings = replace(
        default.cc_settings,
        starts=2,
        asymmetric_starts=2,
        max_optimization_rounds=1,
        check_sensitivity=False,
    )
    return P0CPAPreset(
        cc_fit_range_cm1=settings.bounds_cm1,
        settings=settings,
    )


def _run_worker(
    state: SessionState, trigger: Callable[[], None], timeout: float = 90.0
) -> None:
    workflow = state.workflow
    generation = workflow._generation + 1
    completed = Event()

    def record_completion() -> None:
        if workflow._generation == generation and not workflow.busy:
            completed.set()

    state.subscribe(record_completion)
    trigger()
    assert workflow._generation == generation
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=timeout)
        assert not worker.is_alive(), workflow.status
    state.refresh(force=True)
    assert completed.is_set(), workflow.status
    assert not workflow.busy


def _load_through_source_callback(
    section: SourceSection, root: Path, *, publish_before_wait: bool = False
) -> None:
    widgets = section.form.widgets
    widgets["source_mode"].value = "text"
    widgets["source"].value = str(root / "cpa")
    widgets["low"].value = 2190.0
    widgets["high"].value = 2260.0
    widgets["baseline"].value = "endpoint"
    def submit() -> None:
        section.form._submit()
        if publish_before_wait:
            worker = section.state.workflow._worker
            if worker is not None:
                worker.join(timeout=90)
                assert not worker.is_alive()
            section.state.refresh(force=True)

    _run_worker(section.state, submit)
    section.render()
    assert section.cohort_select.value
    section._on_cohort(None)


def _freeze_cc_through_source_callback(section: SourceSection) -> None:
    widgets = section.batch_form.widgets
    widgets["bands"].value = ["CC"]
    widgets["permit_unconfirmed_analysis"].value = True
    widgets["source_approved"].value = True
    widgets["candidate_model_approved"].value = True
    widgets["review_approved"].value = True
    widgets["roles_approved"].value = True
    widgets["starts"].value = 2
    widgets["asymmetric_starts"].value = 2
    widgets["max_optimization_rounds"].value = 1
    widgets["check_sensitivity"].value = False
    section.batch_form._submit()


@pytest.mark.parametrize("publish_before_wait", [False, True], ids=["ordinary", "already-published"])
def test_source_section_runs_real_cc_engine_and_frozen_export_end_to_end(
    tmp_path: Path, publish_before_wait: bool,
) -> None:
    asc = _write_cpa_source(tmp_path)
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        section = SourceSection(state)
        _load_through_source_callback(
            section, tmp_path, publish_before_wait=publish_before_wait
        )
        _freeze_cc_through_source_callback(section)

        frozen = workflow.cpa_batch
        assert frozen.plan is not None
        assert frozen.run_spec is not None
        assert frozen.plan.records[0].metadata
        assert frozen.plan.records[0].target_id
        assert frozen.plan.selected_bands == ("CC",)

        # Exercise the actual SourceSection run callback and SessionWorkflow worker.
        _run_worker(state, lambda: section._on_batch_run(None))
        assert workflow.error is None

        context = workflow.cpa_batch
        assert context.plan is not None
        assert context.band_results
        target_id, band, payload = context.band_results[0]
        assert target_id == context.plan.records[0].target_id
        assert band == "CC"
        assert payload is not None
        assert tuple(key for key, _ in payload.scores) == tuple(
            f"{choice.family}/{choice.component_count}" for choice in CPA_BAND_MODELS
        )

        # Core-direct and public Panel callback paths use the same numerical engine.
        direct = compare_cpa_band(workflow.records[0], context.preset.cc_settings)
        emitted = payload.as_dict()["model_evidence"]
        assert len(emitted["fits"]) == len(direct.fits) == 5
        np.testing.assert_allclose(
            emitted["fits"][0]["arrays"]["fitted_y"],
            direct.fits[0].fitted_y,
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_array_equal(payload.x, workflow.records[0].wavenumbers)
        np.testing.assert_array_equal(payload.raw_y, workflow.records[0].intensities)

        output = tmp_path / "frozen-output"
        section.batch_export_path.value = str(output)
        section._on_batch_export(None)
        assert workflow.cpa_batch.last_export == output
        assert (output / P0_OUTPUT_MARKER).is_file()
        assert {path.name for path in output.iterdir()} >= {
            P0_OUTPUT_MARKER,
            "manifest.json",
            "ledger.json",
            "results.json",
            "log.json",
            "report.html",
        }
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        ledger = json.loads((output / "ledger.json").read_text(encoding="utf-8"))
        results = json.loads((output / "results.json").read_text(encoding="utf-8"))
        assert manifest["settings"]
        assert manifest["run_spec"]
        assert manifest["asset_sha256"]["results.json"] == manifest["result_sha256"]
        for relative_path, expected_hash in manifest["asset_sha256"].items():
            assert sha256((output / relative_path).read_bytes()).hexdigest() == expected_hash, relative_path
        assert ledger[0]["metadata"]["field_sources"]
        assert results[0]["payload"]["model_evidence"]["fits"]
        assert asc.read_text(encoding="utf-8").startswith("Date and Time:")
    finally:
        workflow.close()


def test_batch_execution_rechecks_approvals_permission_and_source_binding(
    tmp_path: Path,
) -> None:
    asc = _write_cpa_source(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path / "cpa"), 2190.0, 2260.0, baseline="endpoint")
        workflow.load_native_records()
        workflow.select_native_cohort("")
        workflow.freeze_cpa_batch(
            selected_bands=("CC",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": False,
                "review": True,
                "roles": True,
            },
        )
        with pytest.raises(ValueError, match="candidate_model"):
            workflow.run_cpa_batch()

        first_id = workflow.cpa_batch.plan.records[0].target_id
        workflow.freeze_cpa_batch(
            selected_bands=("CC",),
            permit_unconfirmed_analysis=False,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
        )
        assert workflow.cpa_batch.plan.records[0].target_id == first_id
        assert workflow.cpa_batch.plan.records[0].status == "not_run"
        assert workflow.cpa_batch.plan.records[0].unconfirmed_fields
        assert dict(workflow.cpa_batch.plan.records[0].metadata)["field_sources"]
        with pytest.raises(ValueError, match=UNCONFIRMED_ANALYSIS_PERMISSION_LABEL):
            workflow.run_cpa_batch()

        workflow.freeze_cpa_batch(
            selected_bands=("CC",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
        )
        asc.write_text(asc.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
        with pytest.raises(ValueError, match=re.compile("source.*changed|stale", re.IGNORECASE)):
            workflow.run_cpa_batch()
        assert workflow.cpa_batch.plan is None
    finally:
        workflow.close()


def test_cn_cannot_freeze_without_existing_staged_review_and_decision(tmp_path: Path) -> None:
    _write_cpa_source(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path / "cpa"), 2190.0, 2260.0, baseline="endpoint")
        workflow.load_native_records()
        workflow.select_native_cohort("")
        with pytest.raises(ValueError, match=re.compile("staged.*review|CN", re.IGNORECASE)):
            workflow.freeze_cpa_batch(
                selected_bands=("CN",),
                permit_unconfirmed_analysis=True,
                approvals={
                    "source": True,
                    "candidate_model": True,
                    "review": True,
                    "roles": True,
                },
            )
    finally:
        workflow.close()


def test_one_cc_failure_does_not_suppress_an_unrelated_complete_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _write_cpa_source(tmp_path)
    second = first.with_name("cpa_SPOTA_-0.2V.asc")
    second.write_bytes(first.read_bytes())
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path / "cpa"), 2190.0, 2260.0, baseline="endpoint")
        workflow.load_native_records()
        workflow.select_native_cohort("")
        workflow.freeze_cpa_batch(
            selected_bands=("CC",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
            preset=_fast_preset(),
        )

        import sers_core.cpa_band as cpa_band

        real_compare = cpa_band.compare_cpa_band

        def fail_one(record, settings, *, cancel_check=None):
            if record.filepath == str(first.resolve()):
                raise RuntimeError("synthetic isolated failure")
            return real_compare(record, settings, cancel_check=cancel_check)

        monkeypatch.setattr(cpa_band, "compare_cpa_band", fail_one)
        plan = workflow.run_cpa_batch()
        by_path = {record.source_path: record for record in plan.records}
        assert by_path[str(first.resolve())].bands[0].status == "failed"
        assert by_path[str(second.resolve())].bands[0].status in {
            "completed_eligible", "completed_review_required"
        }
        payloads = {
            target_id: payload
            for target_id, band, payload in workflow.cpa_batch.band_results
            if band == "CC"
        }
        assert payloads[by_path[str(first.resolve())].target_id] is None
        assert payloads[by_path[str(second.resolve())].target_id] is not None
    finally:
        workflow.close()


def test_cancelled_generation_does_not_publish_partial_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_cpa_source(tmp_path)
    workflow = SessionWorkflow()
    entered = Event()
    release = Event()
    try:
        workflow.configure(str(tmp_path / "cpa"), 2190.0, 2260.0, baseline="endpoint")
        workflow.load_native_records()
        workflow.select_native_cohort("")
        workflow.freeze_cpa_batch(
            selected_bands=("CC",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
            preset=_fast_preset(),
        )
        frozen_before = workflow.cpa_batch

        import sers_core.cpa_band as cpa_band

        def block_until_cancelled(record, settings, *, cancel_check=None):
            entered.set()
            assert release.wait(10)
            assert cancel_check is not None
            cancel_check()
            raise AssertionError("cancel_check must raise")

        monkeypatch.setattr(cpa_band, "compare_cpa_band", block_until_cancelled)
        def cancel_batch() -> None:
            workflow.start(workflow.run_cpa_batch, "CPA batch")
            assert entered.wait(10)
            workflow.cancel()
            release.set()

        _run_worker(SessionState(workflow), cancel_batch)
        assert workflow.cpa_batch == frozen_before
        assert not workflow.cpa_batch.band_results
        assert workflow.error is None
    finally:
        release.set()
        workflow.close()


def test_cn_executes_only_from_the_resolved_existing_staged_plan(tmp_path: Path) -> None:
    source = tmp_path / "cpa" / "Au" / "SPOTA"
    source.mkdir(parents=True)
    x = np.linspace(2160.0, 2320.0, 321)
    rng = np.random.default_rng(47)
    for voltage in (-0.4, -0.2, 0.0, 0.2):
        y = 80.0 + 0.025 * (x - 2240.0)
        y += pseudo_voigt(x, 160.0, 2240.0 + 2.0 * voltage, 4.0, 0.45)
        y += rng.normal(0.0, 0.08, x.size)
        np.savetxt(source / f"cpa_{voltage:+.1f}V.asc", np.c_[x, y])

    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path / "cpa"), 2190.0, 2260.0, baseline="endpoint")
        workflow.discover()
        candidate = min(
            workflow.draft.candidates.candidates,
            key=lambda item: abs(item.center_cm1 - 2240.0),
        )
        workflow.select_candidates((candidate.candidate_id,))
        workflow.assess()
        card, = build_staged_decision_cards(workflow.draft)
        workflow.decide(
            card.region_id,
            card.recommendation or card.eligible_choices[0],
        )
        plan = workflow.freeze_cpa_batch(
            selected_bands=("CN",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
            preset=_fast_preset(),
        )
        staged_sha = plan.staged_plan_sha256
        assert staged_sha is not None

        settled = workflow.run_cpa_batch()
        assert settled.staged_plan_sha256 == staged_sha
        assert workflow.result is not None
        assert workflow.result.plan is not None
        assert workflow.result.plan.content_sha256 == staged_sha
        assert all(
            payload is not None
            and payload.as_dict()["provenance"]["execution"]
            == "resolved_staged_analysis_plan"
            for _, band, payload in workflow.cpa_batch.band_results
            if band == "CN"
        )
        assert workflow.cpa_batch.html.count("data:image/png;base64,") == len(workflow.records)
        output = workflow.export_cpa_batch(str(tmp_path / "cn-output"))
        assert (output / "report.html").read_bytes() == workflow.cpa_batch.html.encode("utf-8")
    finally:
        workflow.close()
