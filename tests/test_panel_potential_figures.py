"""Panel potential figures."""

from __future__ import annotations

from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState
from panel_potential_fixtures import session, section, _PublishedFigurePayload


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
