"""Panel app navigation."""

from __future__ import annotations

import re
import panel as pn
import pytest
from sers_panel.display import format_status_text
from sers_panel.app import ConsoleShell, build_app
from panel_app_fixtures import session, shell


def test_interface_defaults_to_english(session, shell):
    from sers_core.ui_text import language

    assert language() == "en"
    assert re.search(r'sers-state-word">[A-Za-z]', shell.status.object)
    assert shell.cancel_button.label == "Cancel"
    assert shell.reset_button.label == "Reset…"


def test_korean_interface_keeps_the_korean_wording(korean_interface, session):
    shell = ConsoleShell(session)
    assert re.search(r'sers-state-word">[가-힣]', shell.status.object)
    assert shell.reset_button.label == "초기화…"
    assert format_status_text("Workflow reset. Configure a source to begin again.") == (
        "초기화했습니다. 자료 경로를 정하고 다시 시작하세요."
    )
    app = build_app(session)
    assert "자료·코호트" in app.navigator.header.object
    assert "1단계 / 6" in app.navigator.header.object


def test_english_status_passes_through_unchanged():
    message = "Assessment complete; confirm a fitted model for each region."
    assert format_status_text(message) == message
    assert format_status_text("publication_original_fit: 3/35") == (
        "Publication original fit: 8% (3/35)"
    )


def test_language_codes_are_normalized_and_unknown_ones_refused():
    from sers_core import ui_text

    assert ui_text.set_language("KO-kr") == "ko"
    assert ui_text.tr("Ready", "준비됨") == "준비됨"
    assert ui_text.set_language("en_US") == "en"
    with pytest.raises(ValueError, match="Unsupported interface language"):
        ui_text.set_language("fr")
    assert ui_text.language() == "en"


def test_launcher_refuses_an_unknown_language_before_serving(capsys):
    from sers_panel.launcher import main

    assert main(["--lang", "fr", "--no-show"]) == 2
    assert "Unsupported interface language" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--prot", "5010"],
        ["--port", "0"],
        ["--port", "70000"],
        ["--port", "abc"],
        ["--port"],
    ],
)
def test_launcher_rejects_unknown_flags_and_invalid_ports(argv, capsys):
    from sers_panel.launcher import main

    assert main(argv) == 2
    assert capsys.readouterr().err


def test_launcher_help_exits_zero_and_port_bind_failure_is_clean(monkeypatch, capsys):
    import panel as pn
    from sers_panel.launcher import main

    assert main(["--help"]) == 0
    assert "--port" in capsys.readouterr().out

    def fail_serve(*args, **kwargs):
        raise OSError("Address already in use")

    monkeypatch.setattr(pn, "serve", fail_serve)
    assert main(["--no-show", "--port", "5099"]) == 1
    err = capsys.readouterr().err
    assert "--port" in err
    assert "Traceback" not in err


def test_header_names_what_the_session_holds(session, shell):
    assert "No data loaded" in shell.session_info.object
    session.workflow._state.records = (object(),)
    session.workflow._state.native_cohort_id = "D:/data/20260826/Ag/CPA"
    shell.render()
    assert "Cohort · CPA · 1 record" in shell.session_info.object
    assert "aria-live" not in shell.session_info.object


def test_step_list_names_every_state_in_words(session):
    app = build_app(session)
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    assert [step["number"] for step in app.navigator.selector.steps] == [1, 2, 3, 4, 5, 6]
    assert steps["source"]["note"] == "Current step"
    assert steps["source"]["status"] == "open"
    assert steps["background"]["status"] == "locked"
    assert steps["background"]["note"] == "Locked · after step 1"
    # Steps 5 and 6 open with the final analysis of step 4.
    assert steps["save"]["note"] == "Locked · after step 4"
    assert re.findall(r"\d+", app.navigator.selector.progress_text) == ["0", "6"]
    assert app.navigator.selector.value == "source"


def test_step_list_summarizes_a_finished_step_from_published_state(session):
    app = build_app(session)
    workflow = session.workflow
    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    workflow._state.background = object()
    app.navigator.render()
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    # Placeholder records cannot be counted, so the note carries no counts.
    assert steps["source"]["status"] == "done"
    assert not any(char.isdigit() for char in steps["source"]["note"])
    assert steps["background"]["note"].startswith("Current step")
    assert re.findall(r"\d+", app.navigator.selector.progress_text) == ["2", "6"]


def test_step_header_and_footer_explain_where_the_analyst_is(session):
    app = build_app(session)
    navigator = app.navigator

    assert "Step 1 of 6" in navigator.header.object
    assert "Data &amp; cohort" in navigator.header.object
    assert "never merged automatically" in navigator.header.object
    assert navigator.next_button.disabled
    assert navigator.next_button.label == "Next: 2 · Background & SPOT mean →"
    assert "Finish this step to open 2 · Background &amp; SPOT mean." in (
        navigator.gate_note.object
    )

    navigator.show("discovery")
    assert "Step 3 of 6" in navigator.header.object
    assert "Finish 2 · Background &amp; SPOT mean first." in navigator.locked_notice.object
    assert navigator.previous_button.label == "← 2 · Background & SPOT mean"


def test_advanced_settings_title_counts_changed_values(session):
    app = build_app(session)
    card = app.advanced["source"]
    widget = app.sections["source"].form.widgets["endpoint_leveling"]

    assert card.title == "Advanced settings · all defaults"
    assert card.collapsed is True
    widget.value = True
    assert card.title == "Advanced settings · 1 changed from default"
    widget.value = False
    assert card.title == "Advanced settings · all defaults"
