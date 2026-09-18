from __future__ import annotations

import gc
from pathlib import Path
from collections.abc import Iterator
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import tkinter as tk

import pytest

from sers_core.config import build_analysis_plan_draft
from sers_core.types import AnalysisPlanDraft
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_local_gui.app import AnalysisController, SersGuiApp
from sers_local_gui.state import create_gui_state, staged_preprocessing_provenance
from tests.test_local_gui_workflow import _assessed_draft


def _core(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        DEFAULT_DATA_ROOT=tmp_path,
        GUI_RECOVERY_PATH=tmp_path / "isolated-recovery.json",
        NIR_SPEED_PROFILES={
            "accurate": SimpleNamespace(fit_attempts=6, refinement_iterations=3),
            "balanced": SimpleNamespace(fit_attempts=4, refinement_iterations=2),
            "fast": SimpleNamespace(fit_attempts=2, refinement_iterations=1),
        },
    )


def _plan(*, attempts: int = 6, maxfev: int = 6000, refinement: int = 3) -> AnalysisPlanDraft:
    draft = _assessed_draft(candidate_pool_count=2)
    provenance: dict[str, Any] = staged_preprocessing_provenance(draft.acquisition_profile, "built_in")
    fitting = dict(provenance["fitting"])
    fitting.update(fit_attempts=attempts, fit_maxfev=maxfev, random_seed=19)
    provenance.update(fitting=fitting, refinement_iterations=refinement)
    return build_analysis_plan_draft(
        lifecycle=draft.lifecycle, acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates, selected_regions=draft.selected_regions,
        recommendations=draft.recommendations, preprocessing_provenance=provenance,
    )


@pytest.fixture
def controller_app(tmp_path: Path) -> Iterator[SersGuiApp]:
    root = tk.Tcl()
    app = object.__new__(SersGuiApp)
    app.root = root
    app.core = _core(tmp_path)
    app.state = create_gui_state(root, str(tmp_path))
    app.state.base_dir_var.set(str(tmp_path))
    app.state.workflow.draft = _plan()
    app.controller = AnalysisController(app)
    yield app
    del app
    gc.collect()


def test_saved_fitting_budget_is_restored_without_changing_profile(controller_app: SersGuiApp) -> None:
    app = controller_app
    draft = _plan(attempts=5, maxfev=2345, refinement=7)
    restored = analysis_plan_from_dict(analysis_plan_to_dict(draft))
    assert isinstance(restored, AnalysisPlanDraft)
    app.state.workflow.draft = restored
    config = app._config()
    assert (config.fit_attempts, config.fit_maxfev, config.random_seed) == (5, 2345, 19)
    assert config.refinement_iterations == 7
    assert (config.assessment_fit_attempts, config.assessment_fit_maxfev) == (2, 1200)
    assert config.acquisition_profile == draft.acquisition_profile
    app._refresh_fitting_summary()
    assert app.state.fit_effort_var is not None
    assert app.state.fit_summary_var is not None
    assert app.state.fit_effort_var.get() == "custom"


def test_effort_preserves_preprocessing_regions_and_candidates_but_invalidates_fits(controller_app: SersGuiApp) -> None:
    app = controller_app
    workflow = app.state.workflow
    previous = workflow.draft
    workflow.selected_candidate_ids.add("candidate-1")
    workflow.merged_candidate_groups.append(("candidate-1", "candidate-2"))
    workflow.resolved_generation = workflow.generation
    workflow.resolved_draft_sha256 = previous.content_sha256
    app.state.last_result = object()
    generation = workflow.generation
    replacement = app.controller.apply_fitting_effort("fast")
    assert replacement.lifecycle == "regions_selected"
    assert replacement.candidates == previous.candidates
    assert replacement.selected_regions == previous.selected_regions
    assert replacement.acquisition_profile == previous.acquisition_profile
    assert workflow.selected_candidate_ids == {"candidate-1"}
    assert workflow.merged_candidate_groups == [("candidate-1", "candidate-2")]
    assert not replacement.recommendations and not replacement.partial_decisions
    assert workflow.resolved_generation is None and workflow.resolved_draft_sha256 is None
    assert app.state.last_result is None
    assert workflow.generation == generation + 1
    before: dict[str, Any] = dict(previous.preprocessing_provenance)
    after: dict[str, Any] = dict(replacement.preprocessing_provenance)
    for key in before.keys() - {"fitting", "refinement_iterations"}:
        assert after[key] == before[key]
    expected = dict(before["fitting"])
    expected["fit_attempts"] = 2
    assert dict(after["fitting"]) == expected
    assert after["refinement_iterations"] == 1
    assert app._config().fit_maxfev == 6000
    assert app._config().fit_attempts == 2
    assert not app.controller.can_run


def test_busy_effort_change_is_rejected_without_mutating_draft(controller_app: SersGuiApp) -> None:
    app = controller_app
    previous = app.state.workflow.draft
    app.state.running = True
    with pytest.raises(RuntimeError, match="active operation"):
        app.controller.apply_fitting_effort("fast")
    assert app.state.workflow.draft is previous


def test_same_effort_is_noop_and_survives_preprocessing_reset(controller_app: SersGuiApp) -> None:
    app = controller_app
    previous = app.state.workflow.draft
    generation = app.state.workflow.generation
    assert app.controller.apply_fitting_effort("accurate") is previous
    assert app.state.workflow.generation == generation
    app.controller.apply_fitting_effort("balanced")
    app.controller._reset_draft()
    assert (app._config().fit_attempts, app._config().refinement_iterations) == (4, 2)


def _native_fit_controls(tmp_path: Path) -> None:
    root = tk.Tk()
    app = SersGuiApp(_core(tmp_path), root)
    failures: list[BaseException] = []

    def exercise() -> None:
        try:
            app.state.base_dir_var.set(str(tmp_path))
            saved = _plan(attempts=5, maxfev=2345, refinement=7)
            app._apply_loaded_analysis_plan(saved, source_path=tmp_path / "saved-plan.json")
            app._refresh_workflow_controls()
            app._update_buttons()
            assert app.state.fit_effort_var is not None
            assert app.state.fit_effort_var.get() == "custom"
            assert app._config().fit_maxfev == 2345
            assert app.state.workflow.decision_choices_var.get() == ("pseudo_voigt/1",)
            root.update_idletasks()
            combo = app.options.fit_effort_combo
            assert str(combo.cget("state")) == "readonly"
            assert combo.winfo_viewable()
            combo.set("fast")
            combo.event_generate("<<ComboboxSelected>>")
            assert app.state.workflow.draft.lifecycle == "regions_selected"
            assert app._config().fit_attempts == 2
            assert app._config().fit_maxfev == 2345
            assert not app.controller.can_run
            app.state.running = True
            app._update_buttons()
            assert str(combo.cget("state")) == "disabled"
            previous = app.state.workflow.draft
            combo.set("balanced")
            combo.event_generate("<<ComboboxSelected>>")
            assert app.state.workflow.draft is previous
            assert combo.get() == "fast"
            app.state.running = False
            app.analysis_mode_var.set("cc")
            root.update_idletasks()
            assert not app.options.fitting_frame.winfo_viewable()
            assert app.cc_comparison_view.frame.winfo_viewable()
            app.analysis_mode_var.set("peak")
            root.update_idletasks()
            assert app.options.fitting_frame.winfo_viewable()
            assert app.analysis_visualization.frame.winfo_viewable()
        except BaseException as exc:
            failures.append(exc)
        finally:
            app.shutdown()

    root.update()
    root.after_idle(exercise)
    root.mainloop()
    if failures:
        raise failures[0]


def test_native_effort_picker_saved_plan_and_busy_mode_guards(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from pathlib import Path; "
            "from tests.test_local_ui_fit_controls import _native_fit_controls; "
            "_native_fit_controls(Path(sys.argv[1]))"
        ), str(tmp_path)], capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
