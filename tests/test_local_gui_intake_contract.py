"""P0-B GUI intake contract: public seams, refusal to partially replace state, QC digests.

Every assertion here drives the real handlers on a real ``SersGuiApp`` instance.
The seams themselves are asserted rather than imported at module scope, so a tree
without the P0-B intake surface fails inside a named test instead of collection.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import json
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path

import pytest


_SOURCE_MODULE = "sers_core.general_sers_source"
_STATE_MODULE = "sers_local_gui.state"
_APP_MODULE = "sers_local_gui.app"
_LAUNCHER_MODULE = "sers_launcher_p0b_intake_contract"

#: The §2.4 handlers the GUI intake lane must expose on the real application.
_INTAKE_HANDLERS = (
    "load_acquisition_profile",
    "load_analysis_plan",
    "_apply_loaded_analysis_plan",
    "apply_preprocessing_number",
    "_capture_source_evidence",
)

#: Every editable preprocessing number with an accepted non-default value.
_NUMBER_CASES = (
    ("despike_threshold", "despike_threshold_var", "12.5", 12.5),
    ("despike_max_passes", "despike_max_passes_var", "5", 5),
    ("despike_max_width_cm1", "despike_max_width_var", "6.0", 6.0),
    ("endpoint_leveling_fraction", "endpoint_leveling_fraction_var", "0.05", 0.05),
)

_PROVENANCE_KEYS = {
    "despike_threshold": ("despike", "threshold"),
    "despike_max_passes": ("despike", "max_passes"),
    "despike_max_width_cm1": ("despike", "max_width_cm1"),
    "endpoint_leveling_fraction": ("endpoint_leveling", "fraction"),
}

_TCL: list = []


def _module(name: str):
    """Import a P0-B seam, asserting its absence instead of failing collection."""
    spec = importlib.util.find_spec(name)
    assert spec is not None, (
        f"{name} is absent; the P0-B GUI intake seam does not exist yet."
    )
    return importlib.import_module(name)


def _source_module():
    module = _module(_SOURCE_MODULE)
    for name in ("PublicationSourceSnapshot", "capture_publication_source_snapshot"):
        assert hasattr(module, name), f"{_SOURCE_MODULE} does not expose {name}."
    return module


def _state_module():
    module = _module(_STATE_MODULE)
    for name in (
        "create_gui_state",
        "build_source_quality_snapshot",
        "SOURCE_CONDITION_FIELDS",
        "NOT_RECORDED_TEXT",
        "DIGEST_UNAVAILABLE_TEXT",
    ):
        assert hasattr(module, name), f"{_STATE_MODULE} does not expose {name}."
    return module


def _app_module():
    module = _module(_APP_MODULE)
    app_class = getattr(module, "SersGuiApp", None)
    assert app_class is not None, f"{_APP_MODULE} does not expose SersGuiApp."
    for name in _INTAKE_HANDLERS:
        assert hasattr(app_class, name), (
            f"SersGuiApp does not expose {name}; the P0-B intake handler is absent."
        )
    return module


def _launcher_module():
    """Load the launcher shipped beside the GUI package that is under test."""
    existing = sys.modules.get(_LAUNCHER_MODULE)
    if existing is None:
        package = _module("sers_local_gui")
        assert package.__file__ is not None
        path = Path(package.__file__).resolve().parents[1] / "SERS data analysis local.py"
        assert path.is_file(), f"The launcher is missing beside {package.__file__}."
        spec = importlib.util.spec_from_file_location(_LAUNCHER_MODULE, path)
        assert spec is not None and spec.loader is not None
        existing = importlib.util.module_from_spec(spec)
        sys.modules[_LAUNCHER_MODULE] = existing
        spec.loader.exec_module(existing)
    assert hasattr(existing, "load_staged_acquisition_profile"), (
        "The launcher does not expose the narrow public wrapper "
        "load_staged_acquisition_profile; the P0-B seam does not exist yet."
    )
    return existing


@pytest.fixture(scope="module", autouse=True)
def _owned_tcl_interpreter():
    """Own exactly one interpreter for this module and destroy it at teardown."""
    yield
    while _TCL:
        interpreter = _TCL.pop()
        try:
            interpreter.destroy()
        except tk.TclError:
            pass


def _tcl_root():
    if not _TCL:
        _TCL.append(tk.Tcl())
    return _TCL[0]


class _RecordingOutput:
    def __init__(self) -> None:
        self.cleared = 0

    def clear_output(self) -> None:
        self.cleared += 1


def _intake_app(data_root: str = "D:/data"):
    """Build the real application object with only its non-widget collaborators."""
    app_module = _app_module()
    state_module = _state_module()
    app = object.__new__(app_module.SersGuiApp)
    app.state = state_module.create_gui_state(_tcl_root(), data_root)
    app.core = _launcher_module()
    app.controller = app_module.AnalysisController(app)
    app.active_thread = None
    app.cancel_event = threading.Event()
    app.events = queue.SimpleQueue()
    app._completed_configs = {}
    app._source_quality_snapshots = {}
    app._publication_reviews = []
    app.output = _RecordingOutput()
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    return app


def _profile_payload() -> dict:
    from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
    from sers_core.scenarios import analysis_plan_to_dict

    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    payload = dict(analysis_plan_to_dict(draft)["acquisition_profile"])
    payload["artifact_type"] = "acquisition_profile"
    return payload


def _spectrum(offset: float, laser_power: int) -> str:
    rows = "\n".join(
        f"{2200.0 + index * 10.0:.1f}\t{100.0 + offset + index:.1f}"
        for index in range(6)
    )
    return (
        "Date and Time:   Mon Jan 06 10:00:00 2026\n"
        "Exposure Time: 5\n"
        "Accumulations: 3\n"
        f"Laser Power: {laser_power}\n"
        f"{rows}\n"
    )


def _cohort(tmp_path: Path) -> Path:
    source = tmp_path / "cohort"
    source.mkdir()
    (source / "alpha.asc").write_text(_spectrum(0.0, 10), encoding="utf-8")
    (source / "beta.asc").write_text(_spectrum(4.0, 10), encoding="utf-8")
    (source / "broken.asc").write_text("2200.0\n", encoding="utf-8")
    return source


def test_p0b_intake_seams_match_the_planned_public_signatures() -> None:
    app_module = _app_module()
    source_module = _source_module()
    state_module = _state_module()
    launcher = _launcher_module()
    app_class = app_module.SersGuiApp

    profile_signature = inspect.signature(app_class.load_acquisition_profile)
    assert list(profile_signature.parameters) == ["self", "path"]
    assert profile_signature.parameters["path"].default is None

    plan_signature = inspect.signature(app_class.load_analysis_plan)
    assert list(plan_signature.parameters) == ["self", "path"]
    assert plan_signature.parameters["path"].default is None

    apply_signature = inspect.signature(app_class._apply_loaded_analysis_plan)
    assert list(apply_signature.parameters) == ["self", "plan", "source_path"]
    assert (
        apply_signature.parameters["source_path"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    assert apply_signature.parameters["source_path"].default is inspect.Parameter.empty

    capture_signature = inspect.signature(
        source_module.capture_publication_source_snapshot
    )
    assert list(capture_signature.parameters) == ["admission"]

    snapshot_type = source_module.PublicationSourceSnapshot
    assert dataclasses.is_dataclass(snapshot_type)
    assert [field.name for field in dataclasses.fields(snapshot_type)] == [
        "admission",
        "source_sha256s",
    ]
    parameters = snapshot_type.__dataclass_params__
    assert parameters.frozen is True
    assert getattr(snapshot_type, "__slots__", None) is not None

    wrapper_signature = inspect.signature(launcher.load_staged_acquisition_profile)
    assert list(wrapper_signature.parameters) == ["source"]

    assert len(state_module.SOURCE_CONDITION_FIELDS) == 7
    assert [field for field, _label in state_module.SOURCE_CONDITION_FIELDS] == [
        "exposure_time",
        "accumulation_count",
        "laser_power",
        "objective",
        "grating",
        "laser_wavelength",
        "slit_width",
    ]


def test_launcher_wrapper_reports_parser_detail_as_a_plain_value_error() -> None:
    launcher = _launcher_module()

    with pytest.raises(ValueError) as excinfo:
        launcher.load_staged_acquisition_profile("no-such-profile-id")

    assert type(excinfo.value) is ValueError
    assert "no-such-profile-id" in str(excinfo.value)


def test_duplicate_key_profile_import_never_partially_replaces_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_module = _app_module()
    app = _intake_app()
    state = app.state
    original_profile = state.workflow.profile
    original_draft = state.workflow.draft
    original_kind = state.workflow.profile_source_kind
    generation = state.workflow.generation
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    payload = json.dumps(_profile_payload())
    duplicated = tmp_path / "duplicate-key-profile.json"
    duplicated.write_text(
        payload[:1] + '"profile_id": "a@1", "profile_id": "b@2", ' + payload[1:],
        encoding="utf-8",
    )

    app.load_acquisition_profile(duplicated)

    assert errors
    assert "duplicate key" in errors[-1][1]
    assert state.workflow.profile is original_profile
    assert state.workflow.draft is original_draft
    assert state.workflow.profile_source_kind == original_kind
    assert state.workflow.generation == generation
    assert state.status_var.get() == "Failed"
    assert state.last_error_var.get() == errors[-1][1]
    assert app.output.cleared == 0


def test_valid_profile_import_uses_the_launcher_wrapper_and_invalidates_once(
    tmp_path: Path,
) -> None:
    app = _intake_app()
    state = app.state
    state.last_result = object()
    state.last_config = object()
    state.last_export = object()
    generation = state.workflow.generation
    payload = _profile_payload()
    payload["region_search"]["search_range_cm1"] = [1980.0, 2060.0]
    path = tmp_path / "generic-profile.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    app.load_acquisition_profile(path)

    workflow = state.workflow
    assert workflow.profile.region_search.search_range_cm1 == (1980.0, 2060.0)
    assert workflow.profile_source_kind == "file"
    assert workflow.generation == generation + 1
    assert workflow.draft.lifecycle == "needs_discovery"
    assert state.last_result is None
    assert state.last_config is None
    assert state.last_export is None
    assert workflow.despike_enabled_var.get() is True
    assert workflow.endpoint_leveling_enabled_var.get() is True


def test_unreadable_admitted_source_keeps_every_row_with_an_unavailable_digest(
    tmp_path: Path,
) -> None:
    from sers_core.io import load_spectral_data

    state_module = _state_module()
    app = _intake_app()
    source = _cohort(tmp_path)
    app.state.base_dir_var.set(str(source))
    config = app._config()
    admission = load_spectral_data(str(source))
    assert len(admission.discovered) == 3
    removed = str(source / "beta.asc")
    Path(removed).unlink()

    snapshot = app._capture_source_evidence(admission, config)

    assert snapshot.digest_unavailable_paths == (removed,)
    assert snapshot.digest_for(removed) is None
    quality = app._source_quality_snapshots[app.state.workflow.generation]
    assert len(quality.rows) == 3
    rows = {row.filename: row for row in quality.rows}
    assert rows["beta.asc"].sha256 is None
    assert rows["beta.asc"].admitted is True
    assert rows["alpha.asc"].sha256 is not None
    assert rows["broken.asc"].sha256 is not None
    assert rows["broken.asc"].admitted is False
    assert "broken.asc" in (rows["broken.asc"].reason or "")
    assert [path for path, _detail in quality.condition_errors] == [removed]
    values = {row.field: row.value_text for row in quality.conditions}
    assert values["exposure_time"] == "5 s"
    assert values["grating"] == state_module.NOT_RECORDED_TEXT
    assert "grating" in quality.missing_fields
    assert quality.admitted_count == 2
    assert quality.skipped_count == 1


@pytest.mark.parametrize(("field", "variable", "text", "value"), _NUMBER_CASES)
def test_each_preprocessing_number_writes_provenance_once_and_reaches_the_config(
    tmp_path: Path,
    field: str,
    variable: str,
    text: str,
    value: float | int,
) -> None:
    app = _intake_app()
    state = app.state
    state.base_dir_var.set(str(tmp_path))
    state.last_result = object()
    state.last_config = object()
    state.last_export = object()
    generation = state.workflow.generation

    getattr(state.workflow, variable).set(text)
    app.apply_preprocessing_number(field)

    section, key = _PROVENANCE_KEYS[field]
    provenance = dict(dict(state.workflow.draft.preprocessing_provenance)[section])
    assert state.workflow.generation == generation + 1
    assert getattr(state.workflow, field) == value
    assert provenance[key] == value
    assert getattr(app._config(), field) == value
    assert state.last_result is None
    assert state.last_config is None
    assert state.last_export is None
    assert state.workflow.draft.lifecycle == "needs_discovery"
    assert state.workflow.despike_enabled_var.get() is True
    assert state.workflow.endpoint_leveling_enabled_var.get() is True
    assert state.status_var.get() != "Failed"

    app.apply_preprocessing_number(field)

    assert state.workflow.generation == generation + 1
    assert getattr(state.workflow, field) == value
