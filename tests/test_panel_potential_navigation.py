"""Panel potential navigation."""

from __future__ import annotations

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from panel_potential_fixtures import session, section, write_source, _PublishedFigurePayload


def test_the_optional_path_does_not_touch_the_staged_draft(session, section, tmp_path):
    source = write_source(tmp_path)
    before = session.workflow.draft
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.draft is before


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
    assert "reviewed-a" in app.navigator._done_note("save")
    app.navigator.show("save")
    assert "This is the last step." in app.navigator.gate_note.object
