"""Keep multiline failure causes visible without losing recovery details."""

from html import escape

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import ConsoleShell, _error_summary
from sers_panel.state import SessionState


SIF_WRAPPED_ERROR = (
    "InputAdmissionError: SIF 자동 변환이 중단되어 분석하지 않았습니다.\n"
    "SPOTA1/PhCN SAM 633nm 5mW 20Xlense 100um -0_10V.sif: "
    "Raw SIF calibration unit is not labelled. Select the verified unit.\n"
    "Panel의 SIF 변환 설정에서 보정축을 선택하세요.\n"
    "Only add a verified --laser-nm value."
)
SIF_CAUSE = "Raw SIF calibration unit is not labelled. Select the verified unit."


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            "InputAdmissionError: Raw SIF calibration unit is not labelled.\n"
            "Select a verified axis unit.\nOnly add a verified --laser-nm value.",
            "Raw SIF calibration unit is not labelled.",
        ),
        (SIF_WRAPPED_ERROR, SIF_CAUSE),
        (SIF_WRAPPED_ERROR.removeprefix("InputAdmissionError: "), SIF_CAUSE),
        (
            "InputAdmissionError: SIF 자동 변환이 중단되어 분석하지 않았습니다.\n"
            "ASC 출력이 없습니다.\nSelect a verified unit.",
            "ASC 출력이 없습니다.",
        ),
        (
            "\n  Raw SIF calibration unit is not labelled.\n"
            "Only add a verified --laser-nm value.\n",
            "Raw SIF calibration unit is not labelled.",
        ),
        (
            'Traceback (most recent call last):\n  File "loader.py", line 3, in load\n'
            '    raise ValueError("bad input")\nValueError: bad input\n'
            "Try another file.",
            "bad input",
        ),
        (
            'Traceback (most recent call last):\n  File "loader.py", line 3, in load\n'
            "KeyError: 'unit'\n\nThe above exception was the direct cause of the following exception:\n\n"
            'Traceback (most recent call last):\n  File "loader.py", line 8, in load\n'
            "    load_sif()\nsers_core.io.InputAdmissionError: Calibration unavailable.\n"
            "Recovery hint.",
            "Calibration unavailable.",
        ),
        ("\n \n", ""),
        ("Path C:\\data does not exist.", "Path C:\\data does not exist."),
    ],
)
def test_error_summary_keeps_cause_before_multiline_recovery(message, reason):
    assert _error_summary(message) == reason


@pytest.mark.parametrize("error_source", ["worker", "refused_action"])
@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("ValueError: Invalid <spectrum> & unit\nUse a verified --laser-nm value.",
         "Invalid <spectrum> & unit"),
        (SIF_WRAPPED_ERROR, SIF_CAUSE),
    ],
)
def test_error_banner_escapes_cause_and_preserves_full_details(error_source, message, reason):
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        shell = ConsoleShell(state)
        if error_source == "worker":
            workflow.error = message
        else:
            state.notice = message
            state.notice_label = "Load"
        shell.render()

        assert shell.error.visible
        assert ('<p class="sers-error__reason">' + escape(reason) + '</p>'
                in shell.error.object)
        assert '<pre class="sers-evidence">' + escape(message) + '</pre>' in shell.error.object
        assert '<spectrum>' not in shell.error.object
    finally:
        workflow.close()
