"""The optional potential-response path, driven without a browser.

The gates here are the ones that would do scientific damage if they drifted:
what a form submission means while a worker runs, and what counts as the
analyst having approved the review that a run is about to act on.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from sers_core.staged_result_projection import StagedResultRow
from sers_panel.sections.potential import (
    PotentialResponseSection,
    valid_bootstrap_models,
)
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def section(session):
    return PotentialResponseSection(session)


def write_source(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    return source


def test_default_potential_summary_is_read_only_and_keeps_duplicate_records(
        session, section, monkeypatch):
    rows = (
        StagedResultRow("r1", "r1", "spot/a.asc", "spot", 0.1, "PV", 1,
                        "component-0-peak-" + "a" * 64, 2240.0, 12.0, 20.0, 4.0, 1.2, (), None),
        StagedResultRow("r1", "r1", "spot/b.asc", "spot", 0.1, "PV", 1,
                        "component-1", 2241.0, 13.0, None, 4.1, 1.3, (), None),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: rows))
    session.workflow._state.result = SimpleNamespace(
        plan=object(), draft=None,
        raw_records=(SimpleNamespace(filepath="spot/a.asc", metadata={}),
                     SimpleNamespace(filepath="spot/b.asc", metadata={})),
    )
    calls = []
    monkeypatch.setattr(session.workflow, "initialize_joint_from_confirmed_a",
                        lambda: calls.append("joint"))
    section.render()
    summary = section.summary_layout()
    assert summary is not None
    assert len(section.summary_table.value) == 2
    assert list(section.summary_table.value["File"]) == ["a.asc", "b.asc"]
    assert list(section.summary_table.value["Potential (V)"]) == ["0.100 V", "0.100 V"]
    assert section.summary_table.value["Area"].iloc[0] == "20.0 units unknown·cm⁻¹"
    assert section.summary_table.value["Area"].iloc[1] == "not computable"
    assert list(section.summary_table.value["Uncertainty"]) == ["no uncertainty"] * 2
    assert "spot/a.asc" in section.summary_details.object
    assert "spot/a.asc" not in section.summary_table.value.to_string()
    assert list(section.summary_table.value["Component"]) == ["Component 1", "Component 2"]
    assert "a" * 64 not in section.summary_table.value.to_string()
    assert "a" * 64 in section.summary_details.object
    assert section.joint_button.disabled is False
    assert calls == []
    assert session.workflow.potential_result is None


@pytest.mark.parametrize(("source_units", "display_unit"), [
    (("photons", "photons"), "photons"),
    ((None, None), "units unknown"),
    (("counts", "photons"), "units unknown"),
])
def test_potential_summary_intensities_and_uncertainties_follow_all_a_records(
        session, section, monkeypatch, source_units, display_unit):
    from sers_core.workspace_ux import format_number_ko

    path = "spot/a.asc"
    row = StagedResultRow(
        "r1", "r1", path, "spot", 0.1, "PV", 1, "component-0",
        2240.0, 456.4, 14787.24, 4.0, 1.2, (),
        (("center_cm1", 0.123456), ("height", 0.234567),
         ("area", 1.234567), ("fwhm_cm1", 0.345678)),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows",
                        property(lambda _self: (row,)))
    records = tuple(SimpleNamespace(
        filepath=filepath,
        metadata={"intensity_units": unit} if unit is not None else {},
    ) for filepath, unit in zip((path, "spot/b.asc"), source_units))
    session.workflow._state.result = SimpleNamespace(
        plan=object(), draft=None, raw_records=records)

    section._render_summary()
    cells = section.summary_table.value.iloc[0]
    assert cells["Height"] == format_number_ko(row.height, "counts", intensity_unit=display_unit)
    assert cells["Area"] == format_number_ko(row.area, "area", intensity_unit=display_unit)
    assert cells["Uncertainty"] == (
        f"center_cm1: {format_number_ko(0.123456, 'uncertainty')}, "
        f"height: {format_number_ko(0.234567, 'uncertainty')} {display_unit}, "
        f"area: {format_number_ko(1.234567, 'uncertainty')} {display_unit}·cm⁻¹, "
        f"fwhm_cm1: {format_number_ko(0.345678, 'uncertainty')}"
    )
    assert cells["Center (cm⁻¹)"] == format_number_ko(row.center_cm1, "cm1")
    assert cells["Potential (V)"] == format_number_ko(row.potential_v, "voltage")
    assert cells["FWHM (cm⁻¹)"] == format_number_ko(row.fwhm_cm1, "cm1")
    assert cells["Reduced χ²"] == format_number_ko(row.reduced_chi2, "chi2")
    if display_unit == "units unknown":
        assert "counts" not in " ".join(str(cells[name]) for name in ("Height", "Area", "Uncertainty"))


def test_default_a_plot_families_use_resolved_values_without_joint_fit(
        session, section, tmp_path, monkeypatch):
    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result(str(tmp_path / "source.asc"))
    session.workflow._state.result = result
    numerical_runs = []
    monkeypatch.setattr(session.workflow, "run_approved_potential_response",
                        lambda: numerical_runs.append("C"))
    section.render()
    region = result.region_results[0].region.region_id
    section.summary_region.value = region
    assert "data:image/png;base64," in section.summary_plot.object
    section.summary_family.value = "area_fwhm"
    assert "data:image/png;base64," in section.summary_plot.object
    assert len(session.workflow.potential_summary_rows) == 2
    assert section.summary_table.value["Height"].tolist() == [
        "100 units unknown", "70 units unknown"
    ]
    assert all(value.endswith(" units unknown·cm⁻¹")
               for value in section.summary_table.value["Area"])
    assert session.workflow.potential_result is None
    assert numerical_runs == []


def test_joint_save_lane_requires_a_linked_c_result_and_its_own_approval(
        session, section, monkeypatch):
    from sers_core.session_workflow import JointRegionProposal

    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())
    session.workflow._state.a_figure_review = object()  # A receipt never authorizes C.
    section.render()
    lane = section.save_layout()
    assert lane.visible is False
    session.workflow._state.potential_result = _PublishedFigurePayload({"groups": []})
    session.workflow.busy = True  # Do not build numerical figures from an empty result.
    section.render()
    assert lane.visible is False  # An independent standalone C result is not linked.
    session.workflow._state.joint_role_proposals = (
        JointRegionProposal("region-1", "region-1", (2200.0, 2280.0), ()),
    )
    section.render()
    assert lane.visible is True
    assert section.approve_figure_button.disabled is True
    assert section.reviewed_export_button.disabled is True
    session.workflow._state.potential_result = None
    section.render()
    assert lane.visible is False


# -- the configuration boundary ----------------------------------------


def test_submitting_configures_the_task_when_idle(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.potential_source
    assert session.workflow.potential_form_blocked is False


def test_submitting_while_busy_retires_the_generation_instead(session, section, tmp_path):
    """The running fit was launched with settings the analyst has now changed.

    Reconfiguring would leave a result that no longer matches what is on
    screen, so the generation is retired and its evidence cleared instead.
    """
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()

    workflow = session.workflow
    workflow._state.potential_result = object()
    workflow.busy = True
    generation = workflow._generation

    section.form._submit()

    assert workflow._generation == generation + 1
    assert workflow._cancel.is_set()
    assert workflow.potential_result is None
    assert workflow.potential_form_blocked is True


def test_every_action_is_refused_while_the_form_is_blocked(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    session.workflow.busy = True
    section.form._submit()
    session.workflow.busy = False
    section.render()

    for button in (section.load_button, section.review_button, section.apply_button,
                   section.approve_button, section.run_button,
                   section.validate_button, section.export_button,
                   section.prepare_result_review_button,
                   section.approve_result_review_button):
        assert button.disabled is True, button.label


# -- the explicit approval gate ----------------------------------------


def test_the_run_is_refused_without_current_approval(session, section):
    """The refusal names the first missing prerequisite, never a generic error."""
    assert session.workflow.potential_approved is False
    section._on_run(None)
    assert session.notice == section.run_blocked_reason()
    assert session.workflow.potential_result is None


def test_the_form_carries_no_approval_control(section):
    """Approval follows applied roles; it is never a box on the intake form."""
    assert "confirm" not in section.form.widgets
    assert not any("pprov" in (getattr(w, "label", "") or "")
                   for w in section.form.widgets.values())


def test_the_run_stays_gated_until_review_settings_and_approval_exist(
        session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    section.render()
    assert session.workflow.potential_review is None
    assert section.apply_button.disabled is True
    assert section.approve_button.disabled is True
    assert section.run_button.disabled is True
    assert "review" in section.run_reason.object


# -- explicit result review --------------------------------------------


def test_result_review_handlers_guard_missing_approval_and_result(session, section):
    assert section.prepare_result_review_button.disabled is True
    assert section.approve_result_review_button.disabled is True

    section._on_prepare_result_review(None)
    assert "Approve" in session.notice
    section._on_approve_result_review(None)
    assert "Approve" in session.notice
    assert session.workflow.potential_result_ref is None
    assert session.workflow.potential_evidence_ref is None
    assert session.workflow.potential_result_review is None


def test_result_review_preparation_uses_poll_publication_without_a_second_run(
        tmp_path, monkeypatch):
    from threading import Event

    from tests.test_session_workflow import (
        _approved_potential_workflow,
        _review_result,
    )

    workflow = _approved_potential_workflow(tmp_path)
    state = SessionState(workflow)
    section = PotentialResponseSection(state)
    try:
        result = _review_result(workflow)
        workflow._state.potential_result = result
        workflow._state.potential_result_approval_identity = (
            workflow._state.potential_approval_identity
        )
        # Keep this review test about published evidence, not figure rendering.
        from sers_core import potential_response_reporting

        monkeypatch.setattr(
            potential_response_reporting, "build_potential_response_figures",
            lambda _payload: {},
        )
        section.render()
        import re

        summary = section.result_summary.object
        visible = re.sub(r"<details\b[^>]*>.*?</details>", "", summary, flags=re.S)
        assert "<details>" in summary and "<summary>Details</summary>" in summary
        assert workflow.potential_settings.settings_hash in summary
        assert not re.search(r"[0-9a-f]{64}|\{&quot;|input_sha256", visible)
        assert section.prepare_result_review_button.disabled is False

        numerical_runs: list[object] = []
        monkeypatch.setattr(
            "sers_core.session_workflow.run_reviewed_potential_response",
            lambda *_args, **_kwargs: numerical_runs.append(object()),
        )
        entered, release = Event(), Event()
        original_prepare = workflow.prepare_potential_result_review

        def delayed_prepare():
            entered.set()
            assert release.wait(5)
            return original_prepare()

        monkeypatch.setattr(
            workflow, "prepare_potential_result_review", delayed_prepare)
        section._on_prepare_result_review(None)
        assert entered.wait(5)
        assert workflow.potential_result_ref is None
        assert workflow.potential_evidence_ref is None
        release.set()
        worker = workflow._worker
        assert worker is not None
        worker.join(timeout=5)
        assert not worker.is_alive()
        # A worker may compute the references, but only poll publishes them.
        assert workflow.potential_result_ref is None
        assert workflow.potential_evidence_ref is None

        assert state.refresh() is True
        assert workflow.potential_result_ref is not None
        assert workflow.potential_evidence_ref is not None
        assert numerical_runs == []
        assert workflow.potential_result_review is None
        assert (
            workflow.potential_result_ref.sha256
            in section.result_review_evidence.object
        )
        assert (
            workflow.potential_evidence_ref.sha256
            in section.result_review_evidence.object
        )
    finally:
        workflow.close()


def test_result_review_approval_is_owner_thread_action_and_receipt_is_published(
        tmp_path):
    from tests.test_session_workflow import (
        _approved_potential_workflow,
        _review_result,
    )

    workflow = _approved_potential_workflow(tmp_path)
    state = SessionState(workflow)
    section = PotentialResponseSection(state)
    try:
        result = _review_result(workflow)
        workflow._state.potential_result = result
        workflow._state.potential_result_approval_identity = (
            workflow._state.potential_approval_identity
        )
        section._result_key = id(result)
        section._result_figures_key = id(result)
        section._on_prepare_result_review(None)
        worker = workflow._worker
        if worker is not None:
            worker.join(timeout=5)
            assert not worker.is_alive()
        state.refresh(force=True)
        assert workflow.error is None, workflow.error
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        assert result_ref is not None and evidence_ref is not None

        section._on_approve_result_review(None)
        receipt = workflow.potential_result_review
        assert receipt is not None
        assert receipt.result_sha256 == result_ref.sha256
        assert receipt.evidence_sha256 == evidence_ref.sha256
        assert receipt.reviewer is None
        assert receipt.reviewed_at is None
        import re

        markup = section.result_review_evidence.object
        visible = re.sub(r"<details\b[^>]*>.*?</details>", "", markup, flags=re.S)
        assert "<details>" in markup and "<summary>Details</summary>" in markup
        assert "potential_result_review" in markup
        assert receipt.pre_run_approval_identity in markup
        assert not re.search(r"[0-9a-f]{64}|\{&quot;|result_ref.sha256", visible)
    finally:
        workflow.close()


def test_result_review_receipt_and_refs_survive_save_path_render(tmp_path):
    from tests.test_session_workflow import (
        _approved_potential_workflow,
        _review_result,
    )

    workflow = _approved_potential_workflow(tmp_path)
    state = SessionState(workflow)
    section = PotentialResponseSection(state)
    try:
        result = _review_result(workflow)
        workflow._state.potential_result = result
        workflow._state.potential_result_approval_identity = (
            workflow._state.potential_approval_identity
        )
        section._result_key = id(result)
        section._result_figures_key = id(result)
        section._on_prepare_result_review(None)
        worker = workflow._worker
        if worker is not None:
            worker.join(timeout=5)
            assert not worker.is_alive()
        state.refresh(force=True)
        assert workflow.error is None, workflow.error
        section._on_approve_result_review(None)
        result_ref = workflow.potential_result_ref
        evidence_ref = workflow.potential_evidence_ref
        receipt = workflow.potential_result_review
        assert result_ref is not None and evidence_ref is not None
        assert receipt is not None

        section.export_path.value = str(tmp_path / "different-destination")
        assert workflow.potential_result_ref is result_ref
        assert workflow.potential_evidence_ref is evidence_ref
        assert workflow.potential_result_review is receipt
    finally:
        workflow.close()


class _PublishedFigurePayload:
    def __init__(self, payload):
        self._payload = copy.deepcopy(payload)

    def to_payload(self):
        return copy.deepcopy(self._payload)


def _figure_scope_payload():
    return {
        "groups": [
            {
                "group_id": "group-first",
                "models": {
                    "model-R": {
                        "model_id": "model-R",
                        "records": [
                            {"record_id": "record-a", "voltage": 0.0},
                            {"record_id": "record-b", "voltage": 0.0},
                        ],
                    },
                },
            },
            {
                "group_id": "group-second",
                "models": {
                    "model-S": {
                        "model_id": "model-S",
                        "records": [
                            {"record_id": "record-c", "voltage": 0.2},
                        ],
                    },
                },
            },
        ],
    }


def test_figure_scope_controls_keep_published_order_and_duplicate_voltage_identity(
        session, section):
    """A one-item scope is still explicit; voltage is never a record key."""
    workflow = session.workflow
    workflow._state.potential_result = _PublishedFigurePayload(_figure_scope_payload())
    workflow.busy = True  # Keep this scope-only test away from ordinary report plotting.
    section._render_figure_controls()
    workflow.busy = False

    assert section.figure_type_select.value is None
    assert section.figure_group_select.value is None
    assert section.figure_model_select.value is None
    assert section.figure_record_select.value is None

    section.figure_type_select.value = "native_fit_residual"
    assert list(section.figure_group_select.options.values()) == [
        None, "group-first", "group-second",
    ]
    assert section.figure_group_select.value is None

    section.figure_group_select.value = "group-first"
    assert list(section.figure_model_select.options.values()) == [None, "model-R"]
    assert section.figure_model_select.value is None
    section.figure_model_select.value = "model-R"
    assert list(section.figure_record_select.options.values()) == [
        None, "record-a", "record-b",
    ]
    labels = list(section.figure_record_select.options)
    assert "record-a" in labels[1] and "0 V" in labels[1]
    assert "record-b" in labels[2] and "0 V" in labels[2]
    assert section.figure_record_select.value is None


def test_figure_prepare_guard_requires_current_stage2_and_explicit_geometry(
        session, section):
    workflow = session.workflow
    workflow._state.potential_result = _PublishedFigurePayload(_figure_scope_payload())
    workflow.busy = True
    section._render_figure_controls()
    workflow.busy = False
    assert "Approve" in section.prepare_figure_blocked_reason()

    section.figure_type_select.value = "native_fit_residual"
    section.figure_group_select.value = "group-first"
    section.figure_model_select.value = "model-R"
    section.figure_record_select.value = "record-a"
    assert "Approve" in section.prepare_figure_blocked_reason()
    assert section.prepare_figure_button.disabled is True


def test_figure_geometry_controls_require_height_and_keep_fixed_export_policy(
        session, section):
    workflow = session.workflow
    workflow._state.potential_result = _PublishedFigurePayload(_figure_scope_payload())
    section._render_figure_controls()
    section.figure_type_select.value = "native_fit_residual"
    section.figure_group_select.value = "group-first"
    section.figure_model_select.value = "model-R"
    section.figure_record_select.value = "record-a"
    section.figure_width_preset.value = 85.0
    section.figure_height_input.value = 100.0
    section.figure_svg_checkbox.value = True
    selection, spec = section._figure_snapshot()

    assert selection.figure_id == "native_fit_residual"
    assert spec.page.width_mm == 85.0
    assert spec.page.height_mm == 100.0
    assert spec.page.formats == ("pdf", "png", "svg")
    assert section.figure_dpi_input.value == 600
    assert section.figure_dpi_input.disabled is True
    section.figure_height_input.value = None
    assert "그림 높이" in section._figure_dimension_reason(
        section.figure_height_input.value, "그림 높이")


def test_figure_snapshot_captures_geometry_and_publishes_only_after_poll(
        tmp_path, monkeypatch):
    from threading import Event

    from tests.test_session_workflow import _receipt_ready_workflow

    workflow, result, _receipt = _receipt_ready_workflow(tmp_path, monkeypatch)
    state = SessionState(workflow)
    # Build the section before exposing the result so ordinary multi-figure
    # report rendering is not part of this preparation-boundary test.
    workflow._state.potential_result = None
    section = PotentialResponseSection(state)
    workflow._state.potential_result = result
    try:
        # Render the ordinary published result once before denying its
        # builder/ACF.  Subsequent visual preparation must reuse this exact
        # result view across busy, poll, path, and draft-only refreshes.
        section._render_result()
        ordinary_figures_before = section.result_figures.object
        assert ordinary_figures_before

        def deny_ordinary_figure_work(*_args, **_kwargs):
            raise AssertionError("ordinary result figures rerendered")

        monkeypatch.setattr(
            "sers_core.potential_response_reporting.build_potential_response_figures",
            deny_ordinary_figure_work,
        )
        monkeypatch.setattr(
            "sers_core.potential_response_plotting._acf",
            deny_ordinary_figure_work,
        )
        section._render_figure_controls()
        section.figure_type_select.value = "native_fit_residual"
        section.figure_group_select.value = "group-0"
        section.figure_model_select.value = "R"
        section.figure_record_select.value = "synthetic-0"
        section.figure_width_input.value = 85.0
        section.figure_height_input.value = 100.0

        entered, release = Event(), Event()
        captured = []

        from sers_core.session_workflow import (
            prepare_potential_response_figure as real_prepare,
        )

        def delayed_prepare(_references, selection, spec, *, cancel_check=None):
            captured.append((selection, spec))
            entered.set()
            assert release.wait(5)
            return real_prepare(
                _references, selection, spec, cancel_check=cancel_check,
            )

        monkeypatch.setattr(
            "sers_core.session_workflow.prepare_potential_response_figure",
            delayed_prepare,
        )
        section._on_prepare_figure(None)
        assert entered.wait(5)
        assert workflow.potential_prepared_figure is None
        assert "Result figures pause while busy." in section.result_figures.object
        assert section.result_figures.object != ordinary_figures_before
        # Draft edits after start cannot alter the worker's immutable snapshot.
        section.figure_width_input.value = 180.0
        section.figure_height_input.value = 140.0
        release.set()
        worker = workflow._worker
        assert worker is not None
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert workflow.potential_prepared_figure is None
        assert state.refresh() is True
        assert workflow.potential_prepared_figure is not None
        assert section.result_figures.object == ordinary_figures_before
        assert len(captured) == 1
        selection, spec = captured[0]
        assert selection.group_id == "group-0"
        assert selection.model_id == "R"
        assert selection.record_id == "synthetic-0"
        assert spec.page.width_mm == 85.0
        assert spec.page.height_mm == 100.0
        assert spec.page.dpi == 600
        prepared = workflow.potential_prepared_figure
        assert prepared.asset("png")
        assert prepared.prepared_sha256 in section.prepared_figure_pane.object
        png_asset = next(asset for asset in prepared.assets if asset.format == "png")
        assert png_asset.sha256 in section.prepared_figure_pane.object

        # Path and draft edits keep the old published bytes and metadata.
        before = section.prepared_figure_pane.object
        section.export_path.value = str(tmp_path / "ordinary-report")
        section.figure_height_input.value = 160.0
        section.render()
        assert section.result_figures.object == ordinary_figures_before
        assert section.prepared_figure_pane.object == before
        assert prepared.prepared_sha256 in section.prepared_figure_pane.object
        assert png_asset.sha256 in section.prepared_figure_pane.object
    finally:
        workflow.close()


def test_published_result_audit_render_is_read_only_and_keeps_contexts_separate(
        session, section, tmp_path):
    class PublishedPayload:
        def __init__(self, payload):
            self.payload = copy.deepcopy(payload)

        def to_payload(self):
            return copy.deepcopy(self.payload)

    class Reference:
        def __init__(self, digest):
            self.sha256 = digest

    payload = {
        "status": "partial",
        "settings": {"window_cm1": [1700.0, 2400.0], "max_nfev": 1200},
        "groups": [{
            "group_id": "g-a",
            "record_ids": ["native-2", "native-1"],
            "models": {
                "RS": {
                    "status": "qualified",
                    "flags": ["noise_not_converged"],
                    "records": [{"record_id": "native-2"}],
                    "covariance": None,
                    "wrss": 10.0,
                    "penalty": 3.0,
                    "objective": -5.0,
                    "logdet": 2.0,
                    "neg2_log_likelihood": 900.0,
                    "aicc": 901.0,
                    "bic": 902.0,
                    "n_points": 12,
                    "n_parameters": 4,
                    "information_criterion_scope": "stored scope",
                    "profile_id": "profile-a",
                    "background": {"method": "spline"},
                    "noise": {
                        "model": "ar1", "rho": 0.2, "sigma": 2.0,
                        "status": "not_converged", "converged": False,
                        "history": [{
                            "iteration": "final_consistency_check_0",
                            "delta": 0.2,
                        }],
                    },
                    "optimizer": {
                        "status": "converged", "converged": True,
                        "starts_requested": 3, "starts_evaluated": 3,
                        "final_noise_starts": 3, "continuations": 2,
                        "total_nfev": 40,
                    },
                    "starts": [{
                        "start": 0, "noise_iteration": 0, "success": True,
                        "optimizer_message": "stored", "nfev": 10,
                    }],
                    "continuations": [],
                    "final_start_solutions": [],
                },
            },
        }],
    }
    published = PublishedPayload(payload)
    workflow = session.workflow
    workflow._state.potential_result = published
    workflow._state.potential_result_ref = Reference("result-digest")
    workflow._state.potential_evidence_ref = Reference("evidence-digest")
    workflow.busy = True  # Skip existing figure work; this test exercises only UI.
    before_payload = json.dumps(
        published.payload, ensure_ascii=False, sort_keys=True,
    )
    refs = (workflow.potential_result_ref, workflow.potential_evidence_ref)

    section.render()

    details = section.result_details.object
    assert "objective = WRSS + penalty" in details
    assert "neg2_log_likelihood = objective - penalty" in details
    assert "-5.0" in details
    assert "final_consistency_check_0" in details
    assert "not an independent start" in details
    assert "noise_status" in details
    assert "optimizer_status" in details
    assert "unavailable" in details
    assert json.dumps(published.payload, ensure_ascii=False, sort_keys=True) == before_payload
    assert (workflow.potential_result_ref, workflow.potential_evidence_ref) == refs

    section.export_path.value = str(tmp_path / "different-destination")

    assert json.dumps(published.payload, ensure_ascii=False, sort_keys=True) == before_payload
    assert (workflow.potential_result_ref, workflow.potential_evidence_ref) == refs

    payload["groups"][0]["models"]["RS"]["flags"] = []
    workflow._state.potential_result = PublishedPayload(payload)
    section.render()
    assert section.result_warnings.object == ""
    del payload["groups"][0]["models"]["RS"]["flags"]
    workflow._state.potential_result = PublishedPayload(payload)
    section.render()
    assert section.result_warnings.object == ""


def test_attempt_audit_keeps_exact_producer_noise_and_score_fields():
    from sers_panel.sections.potential import _audit_entry_fields, _audit_sequence_html

    entry = {
        "objective": 11.0,
        "evidence": {
            "start": 0, "noise_iteration": 5, "noise_rho": 0.0,
            "noise_sigma": 2.5, "final_noise_pass": True,
            "success": False, "optimizer_message": "budget exhausted",
            "nfev": 0, "objective": 99.0,
        },
    }
    fields = _audit_entry_fields(entry, final_solution=True)
    assert fields["label"] == 0
    assert fields["noise_rho"] == 0.0
    assert fields["noise_sigma"] == 2.5
    assert fields["nfev"] == 0
    assert fields["success"] is False
    assert fields["objective"] == 11.0
    html = _audit_sequence_html("final_start_solutions", [entry], final_solution=True)
    assert "<th>noise_rho</th>" in html
    assert "<th>noise_sigma</th>" in html
    assert "<td>11.0</td>" in html
    missing = _audit_entry_fields({"label": "unqualified", "message": "unqualified"})
    assert missing["label"] == "not recorded"
    assert missing["message"] == "not recorded"


# -- bootstrap model intersection --------------------------------------


class _Result:
    def __init__(self, groups):
        self._groups = groups

    def to_payload(self):
        return {"groups": self._groups}


class _Settings:
    def __init__(self, models=()):
        self.models = models


def test_only_models_fitted_in_every_group_are_offered():
    result = _Result([
        {"models": {"R": {}, "S": {}, "RS": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings()) == ("R", "S")


def test_configured_models_narrow_the_offer_further():
    result = _Result([
        {"models": {"R": {}, "S": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings(models=("S",))) == ("S",)


def test_no_result_offers_no_model():
    assert valid_bootstrap_models(None, _Settings()) == ()
    assert valid_bootstrap_models(_Result([]), _Settings()) == ()


def test_validation_needs_a_positive_replicate_count_and_a_fitted_model(session, section):
    section.replicates.value = 0
    assert section._validation_ready() is False
    section._on_validate(None)
    assert "positive replicate" in session.notice


# -- task isolation ----------------------------------------------------


def test_the_optional_path_does_not_touch_the_staged_draft(session, section, tmp_path):
    source = write_source(tmp_path)
    before = session.workflow.draft
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.draft is before


# -- assembly ----------------------------------------------------------


def test_the_console_offers_the_optional_path_last(session):
    app = build_app(session)
    assert list(app.sections)[-1] == "potential"


def test_summary_opens_with_the_first_region_figure_and_facts(session, section, tmp_path):
    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result(str(tmp_path / "source.asc"))
    session.workflow._state.result = result
    section.render()
    assert section.summary_region.value == result.region_results[0].region.region_id
    assert "data:image/png;base64," in section.summary_plot.object
    note = section.summary_note.object
    assert 'class="sers-facts"' in note
    assert "Read-only: the confirmed fit is not recomputed." in note


def test_step_six_shows_one_save_lane_at_a_time(session, monkeypatch):
    from sers_core.session_workflow import JointRegionProposal
    from sers_panel.app import build_app

    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    app = build_app(session)
    lanes = app.save_lanes
    assert lanes.switch.visible is False
    assert "Joint fit: no result to save." in lanes.note.object
    assert lanes.a.visible is True and lanes.c.visible is False
    session.workflow._state.potential_result = _PublishedFigurePayload({"groups": []})
    session.workflow._state.joint_role_proposals = (
        JointRegionProposal("region-1", "region-1", (2200.0, 2280.0), ()),
    )
    session.workflow.busy = True  # Do not build numerical figures from an empty result.
    session.refresh(force=True)
    assert lanes.switch.visible is True
    lanes.switch.value = "c"
    assert lanes.c.visible is True and lanes.a.visible is False
    session.workflow._state.potential_result = None
    session.refresh(force=True)
    assert lanes.switch.value == "a" and lanes.a.visible is True


def test_step_six_rail_and_footer_say_where_the_package_went(session):
    from pathlib import Path
    from sers_panel.app import build_app

    app = build_app(session)
    session.workflow._state.a_reviewed_export = Path("/data/out/reviewed-a/manifest.json")
    assert app.navigator._done_note("save") == "Done · saved to reviewed-a"
    app.navigator.show("save")
    assert "This is the last step." in app.navigator.gate_note.object
