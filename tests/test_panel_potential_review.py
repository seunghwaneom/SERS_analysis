"""Panel potential review."""

from __future__ import annotations

from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState
from panel_potential_fixtures import session, section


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
