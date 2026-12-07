"""Frozen legacy Tkinter GUI for the local SERS analysis runner.

The unified active interactive UI is ``sers_panel`` (launched via
``SERS data analysis panel.py`` or ``SERS data analysis local.py --gui``).
This Tk package is retained as frozen legacy compatibility (``--legacy-tk``).

The analysis entry points live in "SERS data analysis local.py"; that filename
cannot be imported as a module name, so the GUI receives the already-loaded
module object via ``run_gui(core, initial_task="peak")`` and resolves analysis helpers on it at
call time.
"""

from __future__ import annotations

import warnings
from typing import Any

from .app import GuiLog, SersGuiApp, run_gui as _app_run_gui


def run_gui(core: Any, *, initial_task: str = "peak") -> int:
    """Launch the frozen legacy Tk desktop GUI."""
    warnings.warn(
        "sers_local_gui.run_gui is legacy and frozen; use sers_panel (SERS data analysis panel.py or --gui) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _app_run_gui(core, initial_task=initial_task)


__all__ = ["GuiLog", "SersGuiApp", "run_gui"]
