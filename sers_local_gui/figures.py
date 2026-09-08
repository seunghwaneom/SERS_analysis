"""Ownership bookkeeping for the Matplotlib figures the GUI opens.

``GuiState.python_figures`` is the GUI's ownership list. A figure the user
closed is no longer owned, and anything still owned at shutdown has to be
closed explicitly or the interpreter keeps the canvas alive.
"""

from __future__ import annotations

from typing import Any


def _is_open(figure: Any) -> bool:
    """True when ``figure`` is still a live pyplot-managed figure.

    Closed figure numbers are handed out again, so the manager registered under
    this figure's number has to be confirmed to belong to *this* figure.
    """
    number = getattr(figure, "number", None)
    if number is None:
        return False

    from matplotlib._pylab_helpers import Gcf

    try:
        manager = Gcf.get_fig_manager(number)
    except Exception:
        return False
    return manager is not None and getattr(manager.canvas, "figure", None) is figure


def prune_closed_figures(state: Any) -> int:
    """Drop closed figures from ``state.python_figures``; return how many went."""
    figures = state.python_figures
    if not figures:
        return 0
    kept = [figure for figure in figures if _is_open(figure)]
    removed = len(figures) - len(kept)
    if removed:
        figures[:] = kept
    return removed


def register_figure(state: Any, figure: Any) -> None:
    """Take ownership of ``figure``, discarding figures closed in the meantime."""
    prune_closed_figures(state)
    if not any(figure is owned for owned in state.python_figures):
        state.python_figures.append(figure)


def close_owned_figures(state: Any) -> int:
    """Close every owned figure and clear the list; return how many were open."""
    figures = state.python_figures
    if not figures:
        return 0

    import matplotlib.pyplot as plt

    closed = 0
    for figure in list(figures):
        was_open = _is_open(figure)
        try:
            plt.close(figure)
        except Exception:
            pass
        if was_open:
            closed += 1
    figures.clear()
    return closed
