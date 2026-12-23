"""Potential response entries."""

from __future__ import annotations

import json
import os
import runpy
import sys
import pytest
from sers_core.potential_response_workflow import write_potential_response_review
from potential_response_entries_fixtures import ROOT, _runner, _review


def test_potential_task_is_opt_in_and_dispatches_before_staged(monkeypatch):
    runner = _runner()
    defaults = runner.build_parser().parse_args([])
    assert defaults.task == "staged"
    assert defaults.potential_bootstrap == 0
    assert defaults.potential_bootstrap_shared is False
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--base-dir",
            "/tmp/source",
            "--potential-review-output",
            "/tmp/review.json",
        ]
    )
    called: list[object] = []
    monkeypatch.setattr(
        runner,
        "run_potential_response_from_args",
        lambda value, **kwargs: called.append(value)
        or runner.CLIOutcome(0, {}, None, None, None),
    )
    outcome = runner.run_from_args(args, run_plots=False)
    assert outcome.exit_code == 0
    assert called == [args]


def test_potential_task_rejects_staged_plan_controls_before_source_io(tmp_path):
    runner = _runner()
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--base-dir",
            str(tmp_path),
            "--analysis-plan",
            str(tmp_path / "old.json"),
        ]
    )
    with pytest.raises(runner.CLIUsageError, match="staged/publication"):
        runner.run_from_args(args, run_plots=False)


def test_potential_task_rejects_uvvis_modality_without_touching_loader(tmp_path):
    runner = _runner()
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--analysis-type",
            "uvvis",
            "--base-dir",
            str(tmp_path),
        ]
    )
    with pytest.raises(runner.CLIUsageError, match="requires NIR/SERS"):
        runner.run_from_args(args, run_plots=False)


def test_potential_review_output_is_new_path_and_atomic(tmp_path):
    target = tmp_path / "review.json"
    output = write_potential_response_review(_review(), target)
    assert output == target.resolve()
    assert json.loads(target.read_text(encoding="utf-8"))["input_sha256"] == "a" * 64
    with pytest.raises(FileExistsError):
        write_potential_response_review(_review(), target)


def test_potential_review_preserves_competing_file_after_staging(tmp_path, monkeypatch):
    target = tmp_path / "review.json"

    def disallow_hard_links(*args, **kwargs):
        raise PermissionError("hard links unavailable")

    if os.name == "nt":
        monkeypatch.setattr(os, "link", disallow_hard_links)

    def publish_competing_file():
        if any(tmp_path.glob(".review.json.*")):
            with target.open("xb") as stream:
                stream.write(b"competing export")

    with pytest.raises(FileExistsError):
        write_potential_response_review(_review(), target, cancel_check=publish_competing_file)
    assert target.read_bytes() == b"competing export"
    assert list(tmp_path.iterdir()) == [target]


def test_gui_task_selection_is_explicit_and_does_not_leak_between_runs(monkeypatch):
    runner = _runner()
    panel_calls = []
    monkeypatch.setattr(
        "sers_panel.launcher.main",
        lambda argv=None: panel_calls.append(list(argv or ())) or 0,
    )
    opened_tk_tasks = []
    monkeypatch.setattr(
        "sers_local_gui.run_gui",
        lambda core, *, initial_task="peak": opened_tk_tasks.append(initial_task) or 0,
    )
    assert runner.main(["--gui", "--task", "potential_response"]) == 0
    assert runner.main(["--gui"]) == 0
    assert runner.main([]) == 0
    monkeypatch.setattr(sys, "argv", [str(ROOT / "SERS data analysis local.py")])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(sys.argv[0], run_name="__main__")
    assert stopped.value.code == 0
    assert panel_calls == [[], [], [], []]
    assert opened_tk_tasks == []

    with pytest.warns(DeprecationWarning, match="legacy and frozen"):
        assert runner.main(["--gui", "--legacy-tk", "--task", "potential_response"]) == 0
    with pytest.warns(DeprecationWarning, match="legacy and frozen"):
        assert runner.main(["--gui", "--legacy-tk"]) == 0
    assert opened_tk_tasks == ["potential_response", "peak"]


def test_gui_rejects_incompatible_backend_before_launch(monkeypatch, capsys):
    runner = _runner()

    def unexpected_launch(**kwargs):
        pytest.fail("Incompatible backend must not open the GUI")

    monkeypatch.setattr(runner, "run_gui", unexpected_launch)
    assert runner.main(["--gui", "--legacy-tk", "--matplotlib-backend", "Agg"]) == 2
    assert "TkAgg" in capsys.readouterr().err


def test_gui_accepts_explicit_tkagg_backend(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "run_gui", lambda **kwargs: 0)
    assert runner.main(["--gui", "--legacy-tk", "--matplotlib-backend", "TkAgg"]) == 0


@pytest.mark.parametrize(
    "options",
    [
        ["--potential-settings", "{}"],
        ["--potential-metadata", "[]"],
        ["--potential-metadata", '{"unknown-record": {}}'],
    ],
)
def test_potential_invalid_json_inputs_remain_usage_errors(tmp_path, capsys, options):
    runner = _runner()
    source = tmp_path / "CPA_633nm_50um_+0.0V.asc"
    source.write_text("1700 1\n1701 2\n1702 1\n", encoding="utf-8")
    assert runner.main([
        "--task", "potential_response", "--base-dir", str(source), *options,
    ]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_potential_missing_source_remains_usage_error(tmp_path, capsys):
    runner = _runner()
    assert runner.main([
        "--task", "potential_response", "--base-dir", str(tmp_path / "missing"),
    ]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_potential_no_applied_records_is_usage_error_but_discovery_bug_is_not(
    tmp_path, monkeypatch, capsys,
):
    runner = _runner()
    source = tmp_path / "CPA_633nm_50um_OCV.asc"
    source.write_text("1700 1\n1701 2\n1702 1\n", encoding="utf-8")
    argv = ["--task", "potential_response", "--base-dir", str(source)]
    assert runner.main(argv) == 2

    def broken_discovery(*args, **kwargs):
        raise ValueError("candidate engine failed")

    monkeypatch.setattr(
        "sers_core.potential_response_workflow.review_potential_response_records",
        broken_discovery,
    )
    assert runner.main(argv) == 1
    assert "candidate engine failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "staged_flag",
    [
        ["--voltage-solver", "lsmr"],
        ["--covariance-conditioning", "raw"],
        ["--width-parametrization", "fwhm"],
        ["--minimum-relative-prominence", "0.1"],
    ],
)
def test_potential_response_rejects_new_staged_flags(tmp_path, capsys, staged_flag):
    runner = _runner()
    source = tmp_path / "CPA_633nm_50um_+0.0V.asc"
    source.write_text("1700 1\n1701 2\n1702 1\n", encoding="utf-8")
    assert runner.main([
        "--task", "potential_response", "--base-dir", str(source), *staged_flag,
    ]) == 2
    assert staged_flag[0] in capsys.readouterr().err
