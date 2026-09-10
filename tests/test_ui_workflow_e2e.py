from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
import pytest

from sers_core import gui
from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.explorer_redesign import build_staged_scenario_plan


def test_both_modern_wrappers_delegate_to_one_explorer_builder() -> None:
    sentinel = object()
    with patch("sers_core.explorer_redesign.build_explorer_gui", return_value=sentinel) as build:
        assert gui.launch_nir_explorer_gui("/analysis-root") is sentinel
        assert gui.launch_nir_selector_gui("/analysis-root") is sentinel
    assert build.call_count == 2
    assert all(call.kwargs == {"base_root": "/analysis-root"} for call in build.call_args_list)


def test_explorer_scenarios_keep_independent_immutable_plans() -> None:
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    left = build_staged_scenario_plan("left", draft)
    right = build_staged_scenario_plan("right", draft)
    assert left is not right
    assert left.analysis_plan is draft
    assert right.analysis_plan is draft


def test_removed_selector_entrypoint_is_not_exposed() -> None:
    assert not hasattr(gui, "launch_nir_selector_gui_legacy")


def test_tk_global_gallery_publishes_shared_figure_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_local_gui import app as app_module
    from sers_local_gui.app import SersGuiApp

    canonical = (
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
        "representative-fit-residual",
        "global-fit-voltage-set",
    )
    figures = {("region-1", name): object() for name in canonical}
    published: list[tuple[str, object]] = []
    app = object.__new__(SersGuiApp)
    app.state = SimpleNamespace(last_config=None)
    app.output = SimpleNamespace(
        clear_output=lambda: None,
        append_figure_output=lambda title, figure: published.append((title, figure)),
    )
    result = SimpleNamespace(
        gallery_result=SimpleNamespace(
            status="complete",
            figures=figures,
            ordered_manifest=tuple(
                SimpleNamespace(region_id="region-1", figure_name=name, rendered=True)
                for name in canonical
            ),
        )
    )
    monkeypatch.setattr(
        app_module,
        "build_analysis_gallery_figures",
        lambda *_args, **_kwargs: pytest.fail("Tk must consume the shared gallery result"),
    )

    app._publish_final_plot_gallery(result)  # type: ignore[arg-type]

    assert tuple(title.rsplit(" / ", 1)[-1].rstrip("]") for title, _ in published) == canonical
    assert tuple(figure for _, figure in published) == tuple(figures.values())


def test_tk_global_manual_qa_projects_named_state_into_visible_canvas() -> None:
    from sers_local_gui.app import (
        SersGuiApp,
        _MANUAL_QA_FIGURES,
        _draw_manual_qa_canvas,
        _manual_qa_surface_spec,
    )

    expected_markers = {
        "manual_happy_one_peak_global_fit": ("ELIGIBLE", "COMPLETE"),
        "manual_ambiguous_recommendation": ("AMBIGUOUS",),
        "manual_no_eligible_status_panels": ("NO ELIGIBLE",),
        "manual_less_than_two_global_voltages": ("INSUFFICIENT", "VOLTAGE"),
        "manual_replicate_and_missing_voltage_status": ("REPLICATE", "MISSING"),
        "manual_candidate_matrix_failure": ("FAILED", "MATRIX"),
        "manual_stale_assessment_rejected_after_input_hash_change": ("STALE",),
        "manual_cancel_during_assessment": ("CANCELLED",),
        "manual_export_collision_no_overwrite": ("COLLISION",),
    }
    for scenario, markers in expected_markers.items():
        spec = _manual_qa_surface_spec(scenario)
        visible = " ".join((spec.title, spec.summary, *spec.body_lines)).upper()
        assert "FIXTURE QA / NOT SCIENTIFIC DATASET" in visible
        assert "CHOOSE A SPECTRA FOLDER" not in visible
        assert all(marker in visible for marker in markers)

    happy = "manual_happy_one_peak_global_fit"
    figure = Figure(figsize=(14.4, 9.0), dpi=100)
    _draw_manual_qa_canvas(figure, _manual_qa_surface_spec(happy), _MANUAL_QA_FIGURES[happy])
    assert figure.axes
    assert any(
        axis.lines or axis.collections or axis.images or axis.patches
        for axis in figure.axes
    )
    visible_canvas_text = " ".join(
        value
        for axis in figure.axes
        for value in (axis.get_title(), *(text.get_text() for text in axis.texts))
    )
    assert "voltage-matrix-qc" in visible_canvas_text
    assert "global-model-evidence" in visible_canvas_text

    class Visible:
        def __init__(self) -> None:
            self.values: dict[str, object] = {}

        def configure(self, **values: object) -> None:
            self.values.update(values)

    class Variable:
        def __init__(self) -> None:
            self.value = ""

        def set(self, value: str) -> None:
            self.value = value

    class Listbox(Visible):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[str] = []

        def delete(self, _first: object, _last: object) -> None:
            self.rows.clear()

        def insert(self, _position: object, value: str) -> None:
            self.rows.append(value)

    class Canvas:
        draw_count = 0

        def draw_idle(self) -> None:
            self.draw_count += 1

    class EvidenceControls:
        hidden = False

        def grid_remove(self) -> None:
            self.hidden = True

    app = object.__new__(SersGuiApp)
    app.workflow_header = SimpleNamespace(
        stages=tuple(
            SimpleNamespace(
                number_label=Visible(), title_label=Visible(), state_label=Visible()
            )
            for _ in range(5)
        ),
        hint_label=Visible(),
    )
    app.controls = SimpleNamespace(
        action_hint_label=Visible(),
        candidate_listbox=Listbox(),
        candidate_hint_label=Visible(),
        discover_button=Visible(),
        select_button=Visible(),
        assess_button=Visible(),
        decide_button=Visible(),
        run_button=Visible(),
    )
    app.state = SimpleNamespace(
        workflow=SimpleNamespace(
            profile_display_var=Variable(),
            draft_status_var=Variable(),
            decision_evidence_var=Variable(),
        )
    )
    app.analysis_visualization = SimpleNamespace(
        title_var=Variable(),
        summary_var=Variable(),
        evidence_controls=EvidenceControls(),
        frame=SimpleNamespace(winfo_width=lambda: 1440),
        figure=Figure(),
        canvas=Canvas(),
    )

    app._project_manual_qa_surface(
        _manual_qa_surface_spec(happy), _MANUAL_QA_FIGURES[happy]
    )

    assert "ELIGIBLE" in " ".join(app.controls.candidate_listbox.rows)
    assert app.workflow_header.stages[-1].state_label.values["text"] == "DONE"
    assert app.analysis_visualization.title_var.value != "Analysis canvas"
    assert app.analysis_visualization.evidence_controls.hidden
    assert app.analysis_visualization.canvas.draw_count == 1
    assert any(axis.lines or axis.images for axis in app.analysis_visualization.figure.axes)


def test_tk_manual_qa_completed_projection_clears_stale_primary_action_style() -> None:
    from sers_local_gui.app import SersGuiApp, _MANUAL_QA_FIGURES, _manual_qa_surface_spec

    class Visible:
        def __init__(self) -> None:
            self.values: dict[str, object] = {}

        def configure(self, **values: object) -> None:
            self.values.update(values)

    class Variable:
        def __init__(self) -> None:
            self.value = ""

        def set(self, value: str) -> None:
            self.value = value

    class Listbox(Visible):
        def delete(self, _first: object, _last: object) -> None:
            pass

        def insert(self, _position: object, _value: str) -> None:
            pass

    class Canvas:
        def draw_idle(self) -> None:
            pass

    class EvidenceControls:
        def grid_remove(self) -> None:
            pass

    app = object.__new__(SersGuiApp)
    action_buttons = tuple(Visible() for _ in range(5))
    app.workflow_header = SimpleNamespace(
        stages=tuple(
            SimpleNamespace(
                number_label=Visible(), title_label=Visible(), state_label=Visible()
            )
            for _ in range(5)
        ),
        hint_label=Visible(),
    )
    app.controls = SimpleNamespace(
        action_hint_label=Visible(),
        candidate_listbox=Listbox(),
        candidate_hint_label=Visible(),
        discover_button=action_buttons[0],
        select_button=action_buttons[1],
        assess_button=action_buttons[2],
        decide_button=action_buttons[3],
        run_button=action_buttons[4],
    )
    app.state = SimpleNamespace(
        workflow=SimpleNamespace(
            profile_display_var=Variable(),
            draft_status_var=Variable(),
            decision_evidence_var=Variable(),
        )
    )
    app.analysis_visualization = SimpleNamespace(
        title_var=Variable(),
        summary_var=Variable(),
        evidence_controls=EvidenceControls(),
        frame=SimpleNamespace(winfo_width=lambda: 1440),
        figure=Figure(),
        canvas=Canvas(),
    )
    for button in action_buttons:
        button.configure(style="Primary.TButton")
    action_buttons[0].configure(text="1  Discover spectra")

    scenario = "manual_less_than_three_slope_voltages"
    app._project_manual_qa_surface(
        _manual_qa_surface_spec(scenario), _MANUAL_QA_FIGURES[scenario]
    )

    assert action_buttons[0].values["text"] == "Start new discovery"
    assert tuple(button.values["style"] for button in action_buttons) == (
        "Secondary.TButton",
    ) * 5


def test_tk_and_widget_manual_qa_call_the_shared_family_renderer(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ipywidgets as widgets

    from sers_core import plotting
    from sers_core.explorer_redesign import build_explorer_gui
    from sers_core.types import (
        MANDATORY_GALLERY_FIGURE_NAMES,
        OPTIONAL_GALLERY_FIGURE_NAMES,
    )
    from sers_local_gui import app as tk_module
    from sers_local_gui.app import (
        _MANUAL_QA_FIGURE_KEYS,
        _draw_manual_qa_canvas,
        _manual_qa_surface_spec,
    )

    shared_draw = plotting._draw_manual_qa_fixture_family
    canonical = (
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
        "representative-fit-residual",
        "global-fit-voltage-set",
        "joint-component-overlay",
        "joint-center-voltage",
    )
    assert MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES == canonical
    assert _MANUAL_QA_FIGURE_KEYS == canonical
    assert tk_module._draw_manual_qa_fixture_family is shared_draw
    tk_calls: list[str] = []

    def draw_tk(axis, figure_key):
        tk_calls.append(figure_key)
        return shared_draw(axis, figure_key)

    monkeypatch.setattr(tk_module, "_draw_manual_qa_fixture_family", draw_tk)
    _draw_manual_qa_canvas(
        Figure(figsize=(14.4, 9.0), dpi=100),
        _manual_qa_surface_spec("manual_happy_one_peak_global_fit"),
        _MANUAL_QA_FIGURE_KEYS,
    )
    assert tuple(tk_calls) == _MANUAL_QA_FIGURE_KEYS[:4]

    widget_calls: list[str] = []

    def draw_widget(axis, figure_key):
        widget_calls.append(figure_key)
        return shared_draw(axis, figure_key)

    monkeypatch.setattr(plotting, "_draw_manual_qa_fixture_family", draw_widget)
    widget_app = build_explorer_gui(str(tmp_path))
    widget_app.load_manual_qa_scenario(
        "manual_happy_one_peak_global_fit",
        {"fixture": "happy", "selected_peak_count": 1, "voltage_count": 4},
        tmp_path,
    )

    def button(description: str):
        pending = list(getattr(widget_app, "children", ()))
        while pending:
            item = pending.pop()
            if isinstance(item, widgets.Button) and item.description == description:
                return item
            pending.extend(getattr(item, "children", ()))
        raise AssertionError(f"missing widget control: {description}")

    for description in (
        "3  Build matrices & assess globally",
        "4  Save decision",
        "5  Run final analysis",
    ):
        button(description).click()
    assert tuple(widget_calls[-len(canonical) :]) == canonical
    widget_app.close()


def _manual_qa_wait_idle_test_app(tmp_path):
    from sers_local_gui.app import SersGuiApp

    class Control:
        def configure(self, **_kwargs) -> None:
            pass

    app = object.__new__(SersGuiApp)
    app._manual_qa_scenario = "manual_happy_one_peak_global_fit"
    app._manual_qa_output = tmp_path
    app._manual_qa_artifacts = {}
    app._manual_qa_owned_artifact_hashes = {}
    app._project_manual_qa_surface = lambda *_args: None
    app.controls = SimpleNamespace(
        discover_button=Control(),
        select_button=Control(),
        assess_button=Control(),
        widen_button=Control(),
        decide_button=Control(),
        run_button=Control(),
        export_button=Control(),
        cancel_button=Control(),
    )
    app.state = SimpleNamespace(status_var=SimpleNamespace(set=lambda _value: None))
    app.header = SimpleNamespace(status_label=Control())
    app.root = SimpleNamespace(update_idletasks=lambda: None)
    return app


def test_tk_manual_qa_wait_idle_reuses_only_same_instance_matching_pngs(tmp_path) -> None:
    from sers_local_gui.app import _MANUAL_QA_FIGURE_KEYS

    app = _manual_qa_wait_idle_test_app(tmp_path)
    app.manual_qa_wait_idle()
    first_paths = tuple(sorted(tmp_path.glob("*.png")))
    first_bytes = {path.name: path.read_bytes() for path in first_paths}

    app.manual_qa_wait_idle()

    assert tuple(path.name for path in sorted(tmp_path.glob("*.png"))) == tuple(
        f"{key}.png" for key in sorted(_MANUAL_QA_FIGURE_KEYS)
    )
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.png")} == first_bytes
    assert app._manual_qa_artifacts == {
        key: f"{key}.png" for key in _MANUAL_QA_FIGURE_KEYS
    }
    assert set(app._manual_qa_owned_artifact_hashes) == set(_MANUAL_QA_FIGURE_KEYS)


def test_tk_manual_qa_wait_idle_preserves_untracked_png_collision(tmp_path) -> None:
    app = _manual_qa_wait_idle_test_app(tmp_path)
    target = tmp_path / "voltage-matrix-qc.png"
    target.write_bytes(b"foreign-fixture-output")

    with pytest.raises(FileExistsError, match="not this instance"):
        app.manual_qa_wait_idle()

    assert target.read_bytes() == b"foreign-fixture-output"
    assert app._manual_qa_artifacts == {}
    assert app._manual_qa_owned_artifact_hashes == {}


def test_tk_manual_qa_wait_idle_removes_only_matching_owned_stale_families(tmp_path) -> None:
    from sers_local_gui.app import _MANUAL_QA_FIGURES

    app = _manual_qa_wait_idle_test_app(tmp_path)
    app.manual_qa_wait_idle()
    app._manual_qa_scenario = "manual_ambiguous_recommendation"

    app.manual_qa_wait_idle()

    expected = _MANUAL_QA_FIGURES["manual_ambiguous_recommendation"]
    assert tuple(path.name for path in sorted(tmp_path.glob("*.png"))) == tuple(
        f"{key}.png" for key in sorted(expected)
    )
    assert app._manual_qa_artifacts == {key: f"{key}.png" for key in expected}
    assert set(app._manual_qa_owned_artifact_hashes) == set(expected)


def test_tk_manual_qa_wait_idle_preserves_tampered_owned_stale_png(tmp_path) -> None:
    app = _manual_qa_wait_idle_test_app(tmp_path)
    app.manual_qa_wait_idle()
    stale = tmp_path / "aggregate-slope-forest.png"
    stale.write_bytes(b"tampered-after-ownership")
    app._manual_qa_scenario = "manual_ambiguous_recommendation"

    with pytest.raises(FileExistsError, match="changed; preserving"):
        app.manual_qa_wait_idle()

    assert stale.read_bytes() == b"tampered-after-ownership"
    assert set(app._manual_qa_artifacts) == {
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
        "representative-fit-residual",
        "global-fit-voltage-set",
        "joint-component-overlay",
        "joint-center-voltage",
    }


def test_tk_manual_qa_gallery_footer_is_below_axes_and_ticks_for_every_family() -> None:
    from sers_local_gui.app import (
        _MANUAL_QA_FIGURE_KEYS,
        _draw_manual_qa_canvas,
        _manual_qa_surface_spec,
    )

    spec = _manual_qa_surface_spec("manual_happy_one_peak_global_fit")
    for figure_key in _MANUAL_QA_FIGURE_KEYS:
        figure = Figure(figsize=(4.8, 2.6), dpi=100)
        canvas = FigureCanvasAgg(figure)
        _draw_manual_qa_canvas(figure, spec, (figure_key,))
        canvas.draw()
        renderer = canvas.get_renderer()
        footer = [text for text in figure.texts if text.get_text() == "fixture"]
        assert len(footer) == 1
        assert not any(
            text.get_text() == "fixture"
            for axis in figure.axes
            for text in axis.texts
        )
        footer_bbox = footer[0].get_window_extent(renderer)
        axis_bottom = min(axis.get_window_extent(renderer).y0 for axis in figure.axes)
        all_axes = tuple(
            child_axis
            for axis in figure.axes
            for child_axis in (axis, *axis.child_axes)
        )
        tick_bboxes = [
            label.get_window_extent(renderer).y0
            for axis in all_axes
            for label in (*axis.get_xticklabels(), *axis.get_yticklabels())
            if label.get_visible() and label.get_text()
        ]
        assert tick_bboxes, f"{figure_key} must expose visible tick labels"
        assert axis_bottom - footer_bbox.y1 >= 2
        assert min(tick_bboxes) - footer_bbox.y1 >= 2
        saved = BytesIO()
        figure.savefig(saved, format="png", dpi=100)
        with Image.open(saved) as image:
            assert image.size == (480, 260)
        assert any(axis.lines or axis.collections or axis.images for axis in all_axes)


def test_tk_manual_qa_global_fit_families_have_distinct_visual_primitives() -> None:
    from sers_local_gui.app import (
        _MANUAL_QA_FIGURE_KEYS,
        _draw_manual_qa_canvas,
        _manual_qa_surface_spec,
    )

    spec = _manual_qa_surface_spec("manual_happy_one_peak_global_fit")
    signatures = {}
    for figure_key in _MANUAL_QA_FIGURE_KEYS:
        figure = Figure(figsize=(4.8, 2.6), dpi=100)
        _draw_manual_qa_canvas(figure, spec, (figure_key,))
        axes = tuple(
            child_axis
            for axis in figure.axes
            for child_axis in (axis, *axis.child_axes)
        )
        visible_text = " ".join(
            (
                *(axis.get_title() for axis in axes),
                *(axis.get_xlabel() for axis in axes),
                *(axis.get_ylabel() for axis in axes),
                *(label.get_text() for axis in axes for label in axis.get_xticklabels()),
                *(label.get_text() for axis in axes for label in axis.get_yticklabels()),
                *(text.get_text() for axis in axes for text in axis.texts),
                *(text.get_text() for text in figure.texts),
            )
        )
        line_labels = {
            line.get_label()
            for axis in axes
            for line in axis.lines
            if not line.get_label().startswith("_")
        }
        marker_styles = tuple(
            sorted(
                {
                    str(line.get_marker())
                    for axis in axes
                    for line in axis.lines
                    if str(line.get_marker()) not in {"None", "none", ""}
                }
            )
        )
        signatures[figure_key] = (
            sum(len(axis.patches) for axis in axes),
            sum(len(axis.collections) for axis in axes),
            sum(len(axis.images) for axis in axes),
            marker_styles,
            tuple(sorted(line_labels)),
            visible_text,
        )

    assert "OBS" in signatures["voltage-matrix-qc"][-1]
    assert "MISS" in signatures["voltage-matrix-qc"][-1]
    assert signatures["global-model-evidence"][0] >= 2
    assert "lower is better" in signatures["global-model-evidence"][-1]
    assert "slope:" in signatures["spot-slope-small-multiples"][-1]
    assert "spot A" in signatures["aggregate-slope-forest"][-1]
    assert "aggregate" in signatures["aggregate-slope-forest"][-1]
    assert "zero residual" in signatures["representative-fit-residual"][4]
    assert "residual" in signatures["representative-fit-residual"][-1].lower()
    assert "RMSE" in signatures["global-fit-voltage-set"][-1]
    assert any("fit" in label for label in signatures["global-fit-voltage-set"][4])
    assert len({signature[:-1] for signature in signatures.values()}) == len(
        _MANUAL_QA_FIGURE_KEYS
    )


def test_tk_390_width_uses_compact_layout_without_horizontal_minimum() -> None:
    from sers_local_gui.app import _manual_qa_grid_shape, _manual_qa_layout_width
    from sers_local_gui.analysis_visualization import EMBEDDED_ANALYSIS_CANVAS_HEIGHT
    from sers_local_gui.frames import _is_compact_width

    class Geometry:
        def __init__(self, width: int) -> None:
            self.width = width

        def winfo_width(self) -> int:
            return self.width

    assert _is_compact_width(390)
    assert not _is_compact_width(1440)
    assert _manual_qa_grid_shape(390, 4) == (1, 1)
    assert _manual_qa_grid_shape(760, 4) == (1, 1)
    assert _manual_qa_grid_shape(1440, 4) == (1, 4)
    assert _manual_qa_layout_width(Geometry(1), Geometry(1440)) == 1440
    assert _manual_qa_layout_width(Geometry(1), Geometry(390)) == 390
    assert _manual_qa_layout_width(Geometry(760), Geometry(1)) == 760
    assert _manual_qa_layout_width(Geometry(1), Geometry(1)) == 1
    assert EMBEDDED_ANALYSIS_CANVAS_HEIGHT >= 320


def test_tk_manual_qa_no_eligible_uses_status_panels_without_fixture_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_local_gui import app as tk_module
    from sers_local_gui.app import _draw_manual_qa_canvas, _manual_qa_surface_spec

    monkeypatch.setattr(
        tk_module,
        "_draw_manual_qa_fixture_family",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("no-eligible projection rendered scientific fixture evidence")
        ),
    )
    figure = Figure(figsize=(14.4, 3.2), dpi=100)
    _draw_manual_qa_canvas(
        figure,
        _manual_qa_surface_spec("manual_no_eligible_status_panels"),
        (
            "voltage-matrix-qc",
            "global-model-evidence",
            "spot-slope-small-multiples",
            "aggregate-slope-forest",
        ),
        layout_width=1440,
    )
    embedded_canvas = FigureCanvasAgg(figure)
    embedded_canvas.draw()
    assert embedded_canvas.get_width_height() == (1440, 320)
    assert min(axis.get_window_extent(embedded_canvas.get_renderer()).height for axis in figure.axes) >= 150
    visible = " ".join(
        (
            *(axis.get_title() for axis in figure.axes),
            *(text.get_text() for axis in figure.axes for text in axis.texts),
        )
    ).lower()
    assert visible.count("no eligible model") == 4
    assert visible.count("status panel") == 4
    assert not any(
        axis.lines or axis.collections or axis.images or axis.patches
        for axis in figure.axes
    )
    for figure_key in (
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
    ):
        standalone = Figure(figsize=(4.8, 2.6), dpi=100)
        _draw_manual_qa_canvas(
            standalone,
            _manual_qa_surface_spec("manual_no_eligible_status_panels"),
            (figure_key,),
        )
        saved = BytesIO()
        standalone.savefig(saved, format="png", dpi=100)
        with Image.open(saved) as image:
            assert image.size == (480, 260)


def test_selected_candidate_ids_follow_discovery_order() -> None:
    from sers_local_gui.app import _selected_ids_in_candidate_order

    candidates = (
        SimpleNamespace(candidate_id="candidate-z"),
        SimpleNamespace(candidate_id="candidate-a"),
    )

    assert _selected_ids_in_candidate_order(
        candidates, {"candidate-a", "candidate-z"}
    ) == ("candidate-z", "candidate-a")
