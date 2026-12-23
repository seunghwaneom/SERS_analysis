"""Validate the GUI, plotting backend and Panel command arguments."""
from __future__ import annotations

import argparse
import sys
import warnings
from typing import Sequence

import matplotlib
import matplotlib.rcsetup

from .contracts import CLIUsageError, ensure_project_on_path
from .decisions import _preflight_decision_mode
from .extra_search import _preflight_extra_search
from .potential_options import _is_potential_response_task, _preflight_potential_response_task


def validate_launch(args: argparse.Namespace) -> str | None:
    _preflight_extra_search(args)
    _preflight_decision_mode(args)
    if getattr(args, "legacy_tk", False) and not getattr(args, "gui", False):
        raise CLIUsageError("--legacy-tk requires --gui.")
    panel_options = (
        getattr(args, "port", None) is not None
        or getattr(args, "lang", None) is not None
        or bool(getattr(args, "no_show", False))
    )
    if panel_options and (not getattr(args, "gui", False) or getattr(args, "legacy_tk", False)):
        raise CLIUsageError("--port, --lang, and --no-show apply only to the Panel --gui launcher.")
    backend: str | None = None
    if args.matplotlib_backend:
        try:
            backend = matplotlib.rcsetup.validate_backend(args.matplotlib_backend)
        except ValueError as exc:
            raise CLIUsageError(f"Invalid --matplotlib-backend: {exc}") from exc
        if args.gui and args.legacy_tk and backend.casefold() != "tkagg":
            raise CLIUsageError("--gui --legacy-tk requires --matplotlib-backend TkAgg.")
    return backend


def gui_arguments(args: argparse.Namespace) -> tuple[str, list[str]]:
    gui_conflicts = [
        f"--{name.replace('_', '-')}"
        for name in (
            "discover_only", "report_output", "write_analysis_plan",
            "analysis_plan", "publication_output", "publication_phase",
            "extra_search", "save_diagnostics",
        )
        if getattr(args, name, None) not in (None, False, "", [])
    ]
    if gui_conflicts:
        raise CLIUsageError(
            "--gui cannot be combined with batch CLI options: "
            + ", ".join(sorted(gui_conflicts))
        )
    if _is_potential_response_task(args):
        _preflight_potential_response_task(args)
        initial_task = "potential_response"
    else:
        initial_task = "peak"
    panel_argv: list[str] = []
    if getattr(args, "port", None) is not None:
        panel_argv.extend(["--port", str(args.port)])
    if getattr(args, "lang", None) is not None:
        panel_argv.extend(["--lang", str(args.lang)])
    if getattr(args, "no_show", False):
        panel_argv.append("--no-show")
    return initial_task, panel_argv


def launch_gui(
    module_name: str,
    *,
    initial_task: str = "peak",
    legacy_tk: bool = False,
    panel_argv: Sequence[str] = (),
) -> int:
    ensure_project_on_path()
    if not legacy_tk:
        if initial_task == "potential_response":
            print(
                "Note: Interactive potential response review is integrated as Step 5 of the Panel console.",
                file=sys.stderr,
            )
        from sers_panel.launcher import main as run_panel_main

        return int(run_panel_main(list(panel_argv)))

    warnings.warn(
        "Tk desktop GUI (sers_local_gui) is legacy and frozen; Panel (sers_panel) is the unified interactive UI.",
        DeprecationWarning,
        stacklevel=3,
    )
    from sers_local_gui import run_gui as run_gui_impl

    return run_gui_impl(sys.modules[module_name], initial_task=initial_task)
