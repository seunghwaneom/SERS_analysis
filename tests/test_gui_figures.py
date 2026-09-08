"""GUI-owned Matplotlib figure ownership contracts.

Figures the GUI opens must leave ``GuiState.python_figures`` once the user
closes them, and shutdown must close whatever the GUI still owns.
"""

from __future__ import annotations

import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402

from sers_local_gui.analysis_assessment import build_global_presentation_payload  # noqa: E402

from sers_local_gui.app import SersGuiApp  # noqa: E402
from sers_local_gui.figures import (  # noqa: E402
    close_owned_figures,
    prune_closed_figures,
    register_figure,
)


def _state() -> SimpleNamespace:
    return SimpleNamespace(python_figures=[])


class FigureRegistryTests(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_register_figure_tracks_the_figure(self) -> None:
        state = _state()
        figure = plt.figure()
        register_figure(state, figure)
        self.assertEqual(state.python_figures, [figure])

    def test_closed_figures_are_pruned(self) -> None:
        state = _state()
        kept = plt.figure()
        closed = plt.figure()
        register_figure(state, kept)
        register_figure(state, closed)

        plt.close(closed)
        removed = prune_closed_figures(state)

        self.assertEqual(removed, 1)
        self.assertEqual(state.python_figures, [kept])

    def test_register_prunes_previously_closed_figures(self) -> None:
        state = _state()
        stale = plt.figure()
        register_figure(state, stale)
        plt.close(stale)

        fresh = plt.figure()
        register_figure(state, fresh)

        self.assertEqual(state.python_figures, [fresh])

    def test_number_reuse_does_not_resurrect_a_closed_figure(self) -> None:
        state = _state()
        stale = plt.figure()
        register_figure(state, stale)
        plt.close(stale)

        replacement = plt.figure()
        self.assertEqual(replacement.number, stale.number, "test needs a reused figure number")

        self.assertEqual(prune_closed_figures(state), 1)
        self.assertEqual(state.python_figures, [])

    def test_close_owned_figures_closes_and_clears(self) -> None:
        state = _state()
        figures = [plt.figure(), plt.figure()]
        for figure in figures:
            register_figure(state, figure)

        closed = close_owned_figures(state)

        self.assertEqual(closed, 2)
        self.assertEqual(state.python_figures, [])
        for figure in figures:
            self.assertFalse(plt.fignum_exists(figure.number))

    def test_close_owned_figures_is_idempotent(self) -> None:
        state = _state()
        register_figure(state, plt.figure())
        close_owned_figures(state)
        self.assertEqual(close_owned_figures(state), 0)

    def test_helpers_tolerate_non_pyplot_figures(self) -> None:
        from matplotlib.figure import Figure

        state = _state()
        detached = Figure()
        register_figure(state, detached)

        self.assertEqual(prune_closed_figures(state), 1)
        self.assertEqual(state.python_figures, [])


def test_shared_payload_does_not_advertise_figures_before_rendering() -> None:
    from tests.test_analysis_visualization import _assessed_result

    payload = build_global_presentation_payload(_assessed_result(), generation=0)
    assert payload.figure_names == ()
    assert payload.figure_keys == ()
    assert all(region.figure_keys == () for region in payload.regions)


class _Core:
    DEFAULT_DATA_ROOT = "data"


class _Output:
    def __init__(self) -> None:
        self.events: list[str] = []

    def append_output(self, text: str) -> None:
        self.events.append(text)

    def clear_output(self) -> None:
        self.events.append("clear")


class _FakeRoot:
    """Stand-in for the Tk root.

    A second ``tk.Tk()`` root in the same process is unreliable on Windows, and
    ``tests/test_local_gui_workflow.py`` already owns the suite's only root.
    Figure ownership never touches Tk, so a stub keeps this module root-free;
    real Tk teardown is covered by the isolated lifecycle QA run.
    """

    def __init__(self) -> None:
        self.after_calls: list[int] = []
        self.destroyed = False

    def after(self, delay: int, _callback: object) -> str:
        self.after_calls.append(delay)
        return "after#0"

    def destroy(self) -> None:
        self.destroyed = True


class GuiFigureLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        show_patcher = patch("matplotlib.figure.Figure.show")
        pause_patcher = patch.object(plt, "pause")
        show_patcher.start()
        pause_patcher.start()
        self.addCleanup(pause_patcher.stop)
        self.addCleanup(show_patcher.stop)
        self.app = SersGuiApp.__new__(SersGuiApp)
        self.app.root = _FakeRoot()
        self.app.core = _Core()
        self.app.state = SimpleNamespace(python_figures=[], running=False, cancelling=False)
        self.app.worker_events = queue.SimpleQueue()
        self.app.output = _Output()
        self.app.cancel_event = threading.Event()
        self.app.worker_thread = None
        self.app.job_id = 0
        self.app.active_job_id = None
        self.app._active_job_cancellable = False
        self.app._close_requested = False

    def tearDown(self) -> None:
        plt.close("all")

    def test_show_python_figure_registers_the_figure(self) -> None:
        figure = plt.figure()
        self.app.show_python_figure("Title", figure)
        self.assertIn(figure, self.app.state.python_figures)

    def test_drain_worker_events_prunes_closed_figures(self) -> None:
        kept = plt.figure()
        closed = plt.figure()
        self.app.show_python_figure("kept", kept)
        self.app.show_python_figure("closed", closed)
        plt.close(closed)

        self.app.drain_worker_events()

        self.assertEqual(self.app.state.python_figures, [kept])

    def test_shutdown_closes_owned_figures(self) -> None:
        figure = plt.figure()
        self.app.show_python_figure("owned", figure)

        self.app.shutdown(destroy_root=False)

        self.assertEqual(self.app.state.python_figures, [])
        self.assertFalse(plt.fignum_exists(figure.number))

    def test_shutdown_is_idempotent(self) -> None:
        self.app.show_python_figure("owned", plt.figure())
        self.app.shutdown(destroy_root=False)
        self.app.shutdown(destroy_root=False)
        self.assertEqual(self.app.state.python_figures, [])

    def test_shutdown_closes_figures_before_destroying_the_root(self) -> None:
        figure = plt.figure()
        self.app.show_python_figure("owned", figure)

        self.app.shutdown()

        self.assertTrue(self.app.root.destroyed)
        self.assertEqual(self.app.state.python_figures, [])
        self.assertFalse(plt.fignum_exists(figure.number))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
