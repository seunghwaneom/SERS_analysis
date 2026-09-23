"""Workspace B-local failure feedback and table pagination contracts."""
from __future__ import annotations

import numpy as np
import pytest
from dataclasses import replace
from zipfile import ZipFile

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.sections.summary import SummarySection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_spot(root, spot, *, voltages=(-0.4, 0.0, 0.4)):
    folder = root / spot
    folder.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(2150.0, 2330.0, 180)
    for voltage in voltages:
        peak = 900.0 * np.exp(-0.5 * ((grid - (2240.0 + 4.0 * voltage)) / 7.0) ** 2)
        body = "\n".join(f"{x:.3f}\t{y:.3f}" for x, y in zip(grid, peak + 120.0))
        name = f"sample {voltage:+.2f}V".replace(".", "_") + ".asc"
        (folder / name).write_text(
            "Date and Time:   Mon Jan 06 10:00:00 2026\n"
            "Exposure Time: 5\nAccumulations: 3\n" + body + "\n",
            encoding="utf-8",
        )
    return folder


def load_and_apply(session, section, root):
    section.form.widgets["source"].value = str(root)
    section.form._submit()
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
    session.refresh(force=True)
    section._on_cohort(None)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=30)
        assert not worker.is_alive()
    session.refresh(force=True)


def test_endpoint_failure_is_shown_at_b_and_clears_after_success(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    section.display_select.value = "endpoint"
    section._on_build(None)

    assert session.notice
    assert 'role="alert"' in section.build_error.object

    section.display_select.value = "raw"
    assert section.build_error.object == ""
    section._on_build(None)

    assert session.notice == ""
    assert section.build_error.object == ""


def test_corrected_views_exist_before_discovery_and_gain_markers(session, tmp_path, monkeypatch):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT B1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=30)
        assert not worker.is_alive()
    session.refresh(force=True)

    assert session.workflow.background is not None
    assert session.workflow.draft.candidates is None
    assert section.display_select.value == "baseline"
    assert section.record_select.options
    assert all("/" not in label and "\\" not in label
               for label in section.record_select.options)
    assert "<details>" in section.record_details.object
    assert "data:image/png;base64," in section.record_preview.object
    assert "data:image/png;base64," in section.figure.object
    assert section._summary.provenance["display_mode"] == "baseline_corrected"
    assert section._summary.provenance["baseline_method"] == session.workflow.background.method
    assert len(section._summary.provenance["contributor_record_ids"]) == len(session.workflow.records)
    assert section.download.disabled is False
    with ZipFile(section._archive()) as archive:
        assert {"spot_mean.png", "spot_mean.pdf", "spot_mean.svg", "spot_mean.csv",
                "summary_ko.csv", "provenance.json"} == set(archive.namelist())

    from sers_core import preview_views

    seen = []
    mean_markers = []
    original = preview_views.background_record_preview
    original_mean = preview_views.background_spot_mean_preview

    def capture(trace, **kwargs):
        seen.append((trace.record_id, tuple(kwargs["candidates"]), kwargs["search_range_cm1"]))
        return original(trace, **kwargs)

    def capture_mean(summary, **kwargs):
        mean_markers.append(tuple(kwargs["candidates"]))
        return original_mean(summary, **kwargs)

    monkeypatch.setattr(preview_views, "background_record_preview", capture)
    monkeypatch.setattr(preview_views, "background_spot_mean_preview", capture_mean)
    session.workflow.discover()
    session.refresh(force=True)
    assert seen[-1][1] == session.workflow.draft.candidates.candidates
    assert seen[-1][2] == session.workflow.background.display_window_cm1
    assert mean_markers[-1] == session.workflow.draft.candidates.candidates

    from sers_core.preprocess import ProjectBaselineProvider

    def forbid_second_baseline(*args, **kwargs):
        raise AssertionError("a display mean must reuse the prepared correction")

    monkeypatch.setattr(ProjectBaselineProvider, "estimate", forbid_second_baseline)
    section.table.selection = [0]
    assert section._summary.provenance["selected_spot_ids"] == [section.selected_ids()[0]]
    assert len(section._summary.provenance["contributor_record_ids"]) == 3


def test_nonconverged_record_remains_visible_and_missing_trace_is_unavailable(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    background = session.workflow.background
    assert background is not None
    first = background.traces[0]
    session.workflow._state.background = replace(
        background, traces=(replace(first, converged=False, termination="iteration_limit"),
                            *background.traces[1:]),
        warnings=(*background.warnings, "baseline:arpls:record:nonconverged:iteration_limit"),
    )
    session.refresh(force=True)
    assert section.record_select.options
    assert "data:image/png;base64," in section.record_preview.object
    assert section._summary is not None
    assert first.record_id in section._summary.provenance["contributor_record_ids"]
    assert 'role="alert"' not in section.evidence.object
    assert 'class="sers-muted-note"' in section.evidence.object
    assert section.record_status.object

    session.workflow._state.background = replace(
        background, traces=(replace(first, corrected_context=np.array([]), reason="unavailable"),
                            *background.traces[1:]),
    )
    session.refresh(force=True)
    assert len(section.record_select.options) == len(background.traces)
    assert section._summary is None
    assert 'role="alert"' in section.record_status.object
    assert 'role="alert"' in section.build_error.object


def test_incomplete_selected_spot_coverage_is_a_guarded_build_error(session, tmp_path):
    write_spot(tmp_path, "SPOT A1", voltages=(0.0, 1.0))
    write_spot(tmp_path, "SPOT B1", voltages=(0.0,))
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    section.render()
    assert section.build_error.object
    assert 'role="alert"' in section.build_error.object
    section.table.selection = [0]
    assert section._summary is not None
    section.table.selection = [0, 1]
    assert section.build_error.object


def test_busy_summary_refresh_does_not_render_record_preview(session, tmp_path, monkeypatch):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    from sers_core import preview_views

    calls = []
    monkeypatch.setattr(preview_views, "background_record_preview",
                        lambda *args, **kwargs: calls.append(1) or b"image")
    session.workflow.busy = True
    try:
        section.render()
        assert calls == []
        assert section.record_preview.object
    finally:
        session.workflow.busy = False
    section.render()
    assert calls == []  # Same published trace and overlays reuse the existing image.
    section.record_select.value = None
    section.record_select.value = 0
    assert calls == [1]


def test_spot_table_uses_local_pagination(session):
    section = SummarySection(session)

    assert section.table.pagination == "local"
