from dataclasses import fields
import inspect

from sers_local_gui import app, frames


def test_desktop_cpa_button_is_absent() -> None:
    # Given the desktop widget and application APIs.
    # When their shipped definitions are inspected.
    names = {field.name for field in fields(frames.ControlsWidgets)}
    # Then the removed route is absent, not stubbed.
    assert "cpa_button" not in names
    assert not hasattr(app.SersGuiApp, "run_cpa_band_comparison")
    assert not hasattr(app.SersGuiApp, "_run_cpa_band_comparison")
    assert "CPA 2000" not in inspect.getsource(frames)
    assert "cpa_button" not in inspect.getsource(app)
