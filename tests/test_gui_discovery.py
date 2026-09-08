from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from sers_local_gui.app import SersGuiApp


def test_initial_discovery_lets_pipeline_build_canonical_provenance() -> None:
    app = SersGuiApp.__new__(SersGuiApp)
    draft = SimpleNamespace(lifecycle="needs_discovery")
    app.state = SimpleNamespace(
        analysis_type_var=SimpleNamespace(get=lambda: "nir"),
        workflow=SimpleNamespace(draft=draft),
    )

    with (
        patch.object(app, "_start") as start_worker,
        patch.object(app, "_run_plan", return_value=object()) as run_plan,
    ):
        app.discover()
        start_worker.assert_called_once()
        label, operation = start_worker.call_args.args
        assert label == "Discovering candidates"
        operation()

    run_plan.assert_called_once_with(draft)
