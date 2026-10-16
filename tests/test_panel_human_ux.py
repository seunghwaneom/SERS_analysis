"""Human-facing feedback: short record names, deferred approvals, paged tables."""
from __future__ import annotations

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import ConsoleShell
from sers_panel.display import short_record_names
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState

PREFIX = "/data/SPOTA1/CPA SAM 633nm 20mW 20Xlense 100um grating2 2sx15 cell 2200 "


def test_shared_instrument_prefix_is_hidden_at_a_word_boundary():
    paths = [PREFIX + "-0_10V.asc", PREFIX + "0_00V.asc",
             PREFIX.replace("SPOTA1", "SPOTB1") + "-0_10V.asc"]
    names = short_record_names(paths)
    assert names[paths[0]] == "…-0_10V.asc"
    assert names[paths[1]] == "…0_00V.asc"
    # The same file name in another SPOT folder keeps the same label; the
    # SPOT column, not the name, distinguishes them.
    assert names[paths[2]] == "…-0_10V.asc"


@pytest.mark.parametrize("paths", [
    ["/x/a.asc", "/x/b.asc"],                       # nothing worth hiding
    ["/x/only one file -0_10V.asc"],                # a single name
    ["/x/CPA_A_-0.6V.asc", "/x/CPA_A_-0.4V.asc"],   # no word boundary
])
def test_names_without_a_long_shared_word_prefix_are_shown_in_full(paths):
    from pathlib import Path

    assert short_record_names(paths) == {path: Path(path).name for path in paths}


def test_shortened_names_stay_distinct():
    paths = [PREFIX + f"{volt}V.asc" for volt in ("-0_10", "-0_20", "-0_30", "0_00")]
    labels = short_record_names(paths).values()
    assert len(set(labels)) == len(paths)


class _Document:
    """Stands in for a served document: records the deferred callback."""

    def __init__(self):
        self.callbacks = []

    def add_timeout_callback(self, callback, timeout_ms):
        self.callbacks.append((callback, timeout_ms))


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def test_deferred_action_publishes_busy_state_before_it_runs(session, monkeypatch):
    document = _Document()
    monkeypatch.setattr(session, "_served_document", lambda: document)
    shell = ConsoleShell(session)
    calls = []

    session.execute(lambda: calls.append("ran"), "Result review approval",
                    background=False, defer=True)

    assert calls == []
    assert session.busy
    assert "Busy" in shell.status.object
    assert "Result review approval in progress" in shell.status.object
    assert shell.reset_button.disabled

    # A second press while pending is refused, not queued behind the first.
    session.execute(lambda: calls.append("again"), "Result review approval",
                    background=False, defer=True)
    assert "has finished" in session.notice
    assert len(document.callbacks) == 1

    callback, delay = document.callbacks[0]
    assert delay > 0
    callback()
    assert calls == ["ran"]
    assert not session.busy
    assert session.notice == ""
    assert "Busy" not in shell.status.object


def test_deferred_action_runs_at_once_without_a_served_document(session):
    calls = []
    session.execute(lambda: calls.append("ran"), "Approval", background=False, defer=True)
    assert calls == ["ran"]
    assert not session.busy


def test_deferred_refusal_is_still_reported(session, monkeypatch):
    document = _Document()
    monkeypatch.setattr(session, "_served_document", lambda: document)

    def refuse():
        raise ValueError("Prepare the current A result references before approval.")

    session.execute(refuse, "Result review approval", background=False, defer=True)
    document.callbacks[0][0]()
    assert session.notice_label == "Result review approval"
    assert "references" in session.notice
    assert not session.busy


def test_result_tables_page_their_rows(session):
    section = ResultSection(session)
    assert section.per_record_table.pagination == "local"
    assert section.failed_fit_ledger.pagination == "local"


def test_workflow_status_is_shown_in_korean_and_unknown_text_passes_through(
    korean_interface,
):
    from sers_panel.display import format_status_text

    assert format_status_text("Discovered candidates in 35 native spectra.") == (
        "스펙트럼 35개에서 후보를 찾았습니다. 후보를 골라 피팅 영역을 지정하세요.")
    assert format_status_text("최종 피팅 · 기울기 분석 complete.") == "최종 피팅 · 기울기 분석 완료."
    assert format_status_text("publication_original_fit: 3/35") == "출판 원자료 피팅: 3/35"
    assert format_status_text("Reviewed A package saved: C:/out/manifest.json").endswith(
        "C:/out/manifest.json")
    # A status nobody has translated yet is shown as published, never hidden.
    assert format_status_text("A brand new status.") == "A brand new status."


def test_regions_and_models_use_the_names_the_page_already_uses():
    from sers_panel.display import model_label, region_names

    assert region_names(["region-2", "region-1", "region-2"]) == {
        "region-2": "R1", "region-1": "R2"}
    assert model_label("asymmetric_pseudo_voigt", 3) == "asymmetric pseudo-Voigt · 3 components"
    assert model_label("unknown_family", 1) == "unknown_family · 1 component"


def test_korean_model_labels_keep_their_wording(korean_interface):
    from sers_panel.display import model_label

    assert model_label("asymmetric_pseudo_voigt", 3) == "asymmetric pseudo-Voigt · 3개 성분"
