"""Tkinter GUI for the local SERS analysis runner.

The analysis entry points live in "SERS data analysis local.py"; that filename
cannot be imported as a module name, so the GUI receives the already-loaded
module object via ``run_gui(core, initial_task="peak")`` and resolves analysis helpers on it at
call time.
"""

from __future__ import annotations

from .app import GuiLog, SersGuiApp, run_gui

__all__ = ["GuiLog", "SersGuiApp", "run_gui"]
