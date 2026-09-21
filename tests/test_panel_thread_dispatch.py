"""Entry points leave callback ownership on the document event loop."""
from __future__ import annotations

from pathlib import Path
import runpy
from types import SimpleNamespace

import panel as pn
import pytest


@pytest.mark.parametrize("entry", ["root", "package"])
def test_panel_entries_do_not_create_a_callback_thread_pool(monkeypatch, entry):
    import sers_panel.app as app

    previous = pn.config.nthreads
    pn.config.nthreads = None
    monkeypatch.setattr(pn, "extension", lambda **_kwargs: None)
    monkeypatch.setattr(pn, "serve", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app, "build_app",
        lambda: SimpleNamespace(servable=lambda **_kwargs: None),
    )
    try:
        if entry == "root":
            namespace = runpy.run_path(
                str(Path(__file__).parents[1] / "SERS data analysis panel.py"),
            )
            assert namespace["main"](["--no-show"]) == 0
        else:
            app.serve()
        # Panel zero means an automatically sized executor, not no executor.
        # Check the installed runtime effect, not just the assigned integer.
        assert pn.state._thread_pool is None
    finally:
        pn.config.nthreads = None
        pn.config.nthreads = previous
