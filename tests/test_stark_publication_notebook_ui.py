from __future__ import annotations

import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import ipywidgets as widgets
from matplotlib.figure import Figure
import pytest

from test_explorer_staged import (
    _candidate_set,
    _explorer_control,
    _final_region_results,
    _recommendation,
    _spectral_record,
)
from sers_core.config import build_analysis_plan_draft
from sers_core.types import AnalysisPlanDraft, AnalysisResult, ResolvedAnalysisPlan


def _wait_until(app, predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.poll_operations()
        if predicate():
            return
        time.sleep(0.01)
    app.poll_operations()
    assert predicate()


def _install_mock_pipeline(monkeypatch) -> None:
    from sers_core import explorer_redesign, pipeline

    def records_for_sources(paths: tuple[str, ...], *, cancel_check=None):
        if cancel_check is not None:
            cancel_check()
        return [_spectral_record(paths[0])]

    def run_pipeline(records, config, plan=None, **_kwargs):
        if isinstance(plan, ResolvedAnalysisPlan):
            return AnalysisResult(
                records=records,
                raw_records=records,
                draft=None,
                plan=plan,
                region_results=_final_region_results(plan),
                diagnostics={},
            )
        if plan is None or (
            isinstance(plan, AnalysisPlanDraft)
            and plan.lifecycle == "needs_discovery"
        ):
            return AnalysisResult(
                records=records,
                raw_records=records,
                draft=build_analysis_plan_draft(
                    lifecycle="discovered",
                    acquisition_profile=config.acquisition_profile,
                    candidates=_candidate_set(config.acquisition_profile),
                    preprocessing_provenance={},
                ),
                plan=None,
                region_results=(),
                diagnostics={},
            )
        return AnalysisResult(
            records=records,
            raw_records=records,
            draft=build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                suggested_regions=plan.suggested_regions,
                selected_regions=plan.selected_regions,
                recommendations=(
                    _recommendation(
                        plan.selected_regions[0].region_id,
                        selected_peak_count=len(plan.selected_regions[0].candidate_ids),
                    ),
                ),
                preprocessing_provenance=plan.preprocessing_provenance,
            ),
            plan=None,
            region_results=(),
            diagnostics={},
        )

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", records_for_sources)
    monkeypatch.setattr(pipeline, "run_analysis_on_records", run_pipeline)


def _finish_notebook_analysis(app) -> object:
    preview = _explorer_control(app, widgets.Button, "1  Discover spectra")
    candidates = _explorer_control(app, widgets.SelectMultiple, "Candidates")
    select = _explorer_control(app, widgets.Button, "2  Confirm regions")
    assess = _explorer_control(app, widgets.Button, "3  Build matrices & assess globally")
    region = _explorer_control(app, widgets.Dropdown, "Region")
    decide = _explorer_control(app, widgets.Button, "4  Save decision")
    run = _explorer_control(app, widgets.Button, "5  Run final analysis")

    preview.click()
    app.manual_qa_wait_idle()
    candidates.value = ("candidate-a",)
    select.click()
    assess.click()
    app.manual_qa_wait_idle()
    region.value = "region-1"
    decide.click()
    run.click()
    app.manual_qa_wait_idle()
    _wait_until(app, lambda: app.completed_analysis_result() is not None)
    result = app.completed_analysis_result()
    assert result is not None and result.plan is not None
    return result


class SpyRegistry:
    calls: list[tuple[object, object]] = []

    def __init__(self, result, *, publication_context=None):
        self.result = result
        self.publication_context = publication_context
        self.region_ids = ("region-a",)
        self.region_labels = {"region-a": "Region A"}
        self.calls.append((result, publication_context))

    def choices(self, category, region_id):
        del region_id
        if category == "publication":
            return (("M1", "M1"),)
        return ()

    def spots(self, region_id):
        del region_id
        return ()

    def voltages(self, region_id, spot_id=None):
        del region_id, spot_id
        return ()

    def build(self, selection):
        figure = Figure(figsize=(2, 1))
        figure.subplots().set_title(selection.figure_name)
        return figure

    def caption(self, selection):
        return f"Caption for {selection.figure_name}"

    def close(self) -> None:
        return None


def test_notebook_publication_button_uses_common_exporter_and_publishes_context(
    monkeypatch, tmp_path
) -> None:
    from sers_core import gallery_rendering, stark_publication_run
    from sers_core.explorer_redesign import build_explorer_gui

    _install_mock_pipeline(monkeypatch)
    monkeypatch.setattr(gallery_rendering, "AnalysisGalleryRegistry", SpyRegistry)
    SpyRegistry.calls = []
    app = build_explorer_gui(
        str(tmp_path),
        publication_protocol_path="frozen-protocol.json",
        publication_input_manifest_path="input-sha256.json",
    )
    try:
        result = _finish_notebook_analysis(app)
        export_output = _explorer_control(app, widgets.Text, "Export output")
        export_button = _explorer_control(app, widgets.Button, "Save publication figures…")
        assert not export_button.disabled
        destination = tmp_path / "publication-package"
        export_output.value = str(destination)
        started, release = Event(), Event()
        seen = []

        def exporter(actual, actual_config, actual_destination, **kwargs):
            seen.append((actual, actual_config, Path(actual_destination), kwargs))
            kwargs["progress_callback"]("measured", 2, 5)
            started.set()
            release.wait(2.0)
            return SimpleNamespace(
                result=actual,
                context={"measured_diagnostics": {"status": "actual"}},
                output_dir=Path(actual_destination),
            )

        monkeypatch.setattr(
            stark_publication_run, "export_stark_publication_result", exporter
        )
        export_button.click()
        assert started.wait(1.0)
        assert export_button.disabled
        assert seen and seen[0][0] is result
        assert seen[0][1].base_dir == str(tmp_path)
        assert seen[0][1].profile_base_id == result.plan.acquisition_profile.profile_id
        assert seen[0][2] == destination
        assert seen[0][3]["protocol_path"] == "frozen-protocol.json"
        assert seen[0][3]["input_manifest_path"] == "input-sha256.json"
        release.set()

        _wait_until(app, lambda: app.latest_publication_export() is not None)
        package = app.latest_publication_export()
        assert package.result is result
        assert app.completed_analysis_result() is result
        assert SpyRegistry.calls[-1] == (result, package.context)
    finally:
        if "release" in locals():
            release.set()
        app.close()


@pytest.mark.parametrize("invalidate", ("cancel", "source_change", "close"))
def test_notebook_publication_export_drops_stale_or_closed_completion(
    monkeypatch, tmp_path, invalidate
) -> None:
    from sers_core import gallery_rendering, stark_publication_run
    from sers_core.explorer_redesign import build_explorer_gui

    _install_mock_pipeline(monkeypatch)
    monkeypatch.setattr(gallery_rendering, "AnalysisGalleryRegistry", SpyRegistry)
    SpyRegistry.calls = []
    app = build_explorer_gui(str(tmp_path))
    release = Event()
    try:
        result = _finish_notebook_analysis(app)
        export_output = _explorer_control(app, widgets.Text, "Export output")
        export_button = _explorer_control(app, widgets.Button, "Save publication figures…")
        cancel_button = _explorer_control(app, widgets.Button, "Cancel operation")
        source = _explorer_control(app, widgets.Text, "Source")
        export_output.value = str(tmp_path / f"publication-{invalidate}")
        started = Event()

        def exporter(actual, _actual_config, actual_destination, **kwargs):
            started.set()
            release.wait(2.0)
            if kwargs["cancel_check"]():
                raise RuntimeError("common exporter saw cancellation")
            return SimpleNamespace(
                result=actual,
                context={"measured_diagnostics": {"status": "actual"}},
                output_dir=Path(actual_destination),
            )

        monkeypatch.setattr(
            stark_publication_run, "export_stark_publication_result", exporter
        )
        export_button.click()
        assert started.wait(1.0)
        if invalidate == "cancel":
            cancel_button.click()
        elif invalidate == "source_change":
            source.value = str(tmp_path / "changed-source")
        else:
            app.close()
        release.set()

        if invalidate == "cancel":
            _wait_until(app, lambda: not export_button.disabled)
        elif invalidate == "source_change":
            _wait_until(app, lambda: app.completed_analysis_result() is None)
        else:
            time.sleep(0.05)
        assert app.latest_publication_export() is None
        assert all(context is None for _result, context in SpyRegistry.calls)
        if invalidate == "source_change":
            assert app.completed_analysis_result() is None
        else:
            assert app.completed_analysis_result() is result
    finally:
        release.set()
        app.close()
