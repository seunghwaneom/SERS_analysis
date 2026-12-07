"""Unified Panel flow contracts, driven without a browser.

The page shows one of six analyst steps at a time; switching steps is
presentation only and never changes the workflow. Intake stops at the admission
ledger until a cohort is chosen explicitly, and the SPOT mean remains a
description of the selected cohort rather than a fitting input.
"""
from __future__ import annotations

import re
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from sers_panel.sections.source import SourceSection
from sers_panel.sections.summary import SummarySection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_spot(root, spot, *, voltages=(-0.4, 0.0, 0.4),
               coverage=(2150.0, 2330.0)):
    folder = root / spot
    folder.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(*coverage, 180)
    for voltage in voltages:
        peak = 900.0 * np.exp(-0.5 * ((grid - (2240.0 + 4.0 * voltage)) / 7.0) ** 2)
        body = "\n".join(f"{x:.4f}\t{y:.3f}" for x, y in zip(grid, peak + 120.0))
        name = f"sample {voltage:+.2f}V".replace(".", "_") + ".asc"
        (folder / name).write_text(
            "Date and Time:   Mon Jan 06 10:00:00 2026\n"
            "Exposure Time: 5\nAccumulations: 3\n" + body + "\n",
            encoding="utf-8",
        )
    return folder


def load_and_apply(session, section, root):
    section.form.widgets["source"].value = str(root)
    section.form._submit()
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    section._on_cohort(None)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)


# -- one always-visible unified page -----------------------------------


STEP_KEYS = ("source", "background", "discovery", "review", "potential", "save")


def test_unified_page_shows_one_step_at_a_time_without_workspace_router(session):
    app = build_app(session)

    assert tuple(app.steps) == STEP_KEYS
    assert [key for key, step in app.steps.items() if step.visible] == ["source"]
    assert app.navigator.selector.value == "source"
    assert not hasattr(app, "columns")


def test_switching_steps_is_presentation_only(session):
    app = build_app(session)
    workflow = session.workflow
    revision = workflow.revision
    navigator = app.navigator

    navigator.selector.value = "review"
    assert navigator.current == "review"
    # A step whose prerequisite is unpublished shows its reason, not its controls.
    assert not any(step.visible for step in app.steps.values())
    assert "3 · Candidates &amp; regions" in navigator.locked_notice.object
    assert navigator.next_button.disabled
    navigator.previous_button.clicks += 1
    assert navigator.current == "discovery"
    navigator.show("source")
    assert app.steps["source"].visible
    assert navigator.locked_notice.object == ""
    assert workflow.revision == revision


def test_entered_forms_persist_across_step_switches(session):
    app = build_app(session)
    source = app.sections["source"]
    summary = app.sections["summary"]
    potential = app.sections["potential"]

    source.form.widgets["low"].value = 2210.0
    summary.display_select.value = "raw"
    potential.summary_family.value = "area_fwhm"
    for key in STEP_KEYS + ("source",):
        app.navigator.show(key)
    session.refresh(force=True)

    assert source.form.widgets["low"].value == 2210.0
    assert summary.display_select.value == "raw"
    assert potential.summary_family.value == "area_fwhm"


def test_completing_the_viewed_step_moves_the_view_on(session):
    app = build_app(session)
    navigator = app.navigator
    workflow = session.workflow

    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    workflow._state.background = object()
    navigator.render()
    assert navigator.current == "background"
    assert app.steps["background"].visible

    # Region selection can take several actions, so it waits for "Next".
    navigator.show("discovery")
    workflow._state.controller = SimpleNamespace(
        draft=SimpleNamespace(candidates=object(), selected_regions=(object(),)),
    )
    navigator.render()
    assert navigator.current == "discovery"
    assert not navigator.next_button.disabled
    navigator.next_button.clicks += 1
    assert navigator.current == "review"

    # Approving the A result moves the view on to the potential summary.
    workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    navigator.render()
    assert navigator.current == "review"
    workflow._state.a_result_review = object()
    navigator.render()
    assert navigator.current == "potential"

    # An upstream reset closes later steps and brings the view back.
    navigator.show("review")
    assert app.steps["review"].visible
    workflow._state.records = ()
    navigator.render()
    assert navigator.current == "source"


def test_passive_progress_projects_published_state_without_workflow_action(session):
    app = build_app(session)
    workflow = session.workflow
    revision = workflow.revision

    assert app.progress.flags == (False, False, False, False, False, False)
    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    workflow._state.background = object()
    workflow._state.controller = SimpleNamespace(
        draft=SimpleNamespace(candidates=object(), selected_regions=(object(),)),
    )
    workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    workflow._state.a_result_review = object()
    workflow._state.a_figure_review = object()
    app.progress.render()

    assert app.progress.flags == (True, True, True, True, True, True)
    assert workflow.revision == revision


def test_each_step_owns_its_advanced_settings(session):
    import panel as pn

    app = build_app(session)
    advanced = [item for item in app.select(pn.Card)
                if item.title.startswith("Advanced settings")]
    assert set(app.advanced) == {"source", "background", "potential"}
    assert len(advanced) == len(app.advanced)
    def descendants(container):
        for child in getattr(container, "objects", ()):
            yield child
            yield from descendants(child)

    # Each collapsed area sits inside the step whose action uses its values.
    for key, panel in app.advanced.items():
        assert panel in tuple(descendants(app.steps[key]))
        assert panel.collapsed is True
    children = tuple(child for panel in advanced for child in descendants(panel))
    source, candidate = app.sections["source"], app.sections["candidates"]
    step_children = {key: tuple(descendants(panel)) for key, panel in app.advanced.items()}
    assert source.form.widgets["endpoint_leveling"] in step_children["source"]
    assert source.form.widgets["assessment_fit_attempts"] in step_children["source"]
    # Step 3 keeps its margin and manual bounds beside the region choice.
    step3 = tuple(descendants(app.steps["discovery"]))
    assert candidate.padding_input in step3
    assert all(widget in step3 for widget in candidate.manual_form.widgets.values())
    assert candidate.padding_input not in children
    assert app.sections["summary"].display_select in step_children["background"]
    assert app.sections["potential"].replicates in step_children["potential"]
    summary, potential = app.sections["summary"], app.sections["potential"]
    expected = (
        source.form.widgets["endpoint_leveling"],
        source.form.widgets["assessment_fit_attempts"],
        source.form.widgets["assessment_fit_maxfev"],
        summary.display_select, summary.low_target, summary.high_target,
        summary.edge_width, potential.form.widgets["window_low"],
        potential.form.widgets["window_high"],
        potential.form.widgets["metadata_path"],
        *[w for key, w in potential.form.widgets.items() if key.startswith("meta_")],
        *potential.settings_controls.values(), potential.replicates,
        potential.block_size, potential.seed, potential.model, potential.shared,
        potential.roles["CN"].candidate, potential.roles["CN"].low,
        potential.roles["CN"].center_mode, potential.roles["CN"].width_mode,
    )
    assert all(widget in children for widget in expected)
    inherited = (
        potential.form.widgets["window_low"], potential.form.widgets["window_high"],
        potential.form.widgets["metadata_path"],
        *[w for key, w in potential.form.widgets.items() if key.startswith("meta_")],
    )
    assert all(widget.disabled for widget in inherited)
    assert all("confirmed A raw cohort" in next(
        row["pane"].object for row in app.advanced_rows if row["widget"] is widget
    ) for widget in inherited)
    assert potential.form.widgets["settings_path"].disabled is False
    # FileSelector's own disabled transfer hint and Step 1's saved-fit paths are the only text areas.
    pickers = app.select(pn.widgets.FileSelector)
    allowed_areas = {id(picker._selector._placeholder) for picker in pickers} | {
        id(app.sections["saved_fits"].load_paths),
    }
    assert all(id(area) in allowed_areas for area in app.select(pn.widgets.TextAreaInput))
    assert app.sections["saved_fits"].load_paths in tuple(descendants(app.steps["source"]))
    assert app.sections["saved_fits"].load_paths not in children
    assert candidate.create_button in tuple(descendants(app.steps["discovery"]))
    assert potential.validate_button in tuple(descendants(app.steps["potential"]))

    row = next(row for row in app.advanced_rows
               if row["widget"] is source.form.widgets["endpoint_leveling"])
    assert row["default"] is False and row["unit"] == "none"
    assert row["changed"] is False
    source.form.widgets["endpoint_leveling"].value = True
    assert row["changed"] is True
    assert "changed from default" in row["pane"].object


def test_candidate_warning_is_localized_with_raw_detail(session, monkeypatch):
    from sers_panel.sections.candidates import CandidateSection
    from sers_core import staged_views

    draft = SimpleNamespace(
        selected_regions=(), candidates=SimpleNamespace(candidates=(
            SimpleNamespace(candidate_id="peak-1", center_cm1=2200.0,
                            flags=("suspected_overlap", "irregular_grid")),
        )))
    monkeypatch.setattr(SessionWorkflow, "draft", property(lambda _self: draft))
    monkeypatch.setattr(staged_views, "build_staged_candidate_cards",
                        lambda _draft: (SimpleNamespace(
                            candidate_id="peak-1", center_cm1=2200.0,
                            width_cm1=10.0, support_record_count=2,
                            total_record_count=3,
                            flags=("suspected_overlap", "irregular_grid")),))
    section = CandidateSection(session)
    warning = section.table.value["Warnings"].iloc[0]
    assert "suspected_overlap" not in warning
    assert "irregular_grid" not in warning
    assert "suspected_overlap" in section.warning_details.object
    assert "irregular_grid" in section.warning_details.object


def test_repeatable_custom_role_uses_typed_guided_rows(session):
    app = build_app(session)
    potential = app.sections["potential"]
    potential.add_role_button.clicks += 1
    row, = potential.custom_roles
    row.role_input.value = "custom_1"
    row.use.value = True
    row.origin.value = "manual"
    row.manual_candidate.value = "custom-candidate"
    row.low.value, row.high.value = 2200.0, 2240.0
    row.confirmed_by.value = "analyst"
    row.rationale.value = "reviewed separately"
    payload, = potential._role_rows()
    assert payload["role"] == "custom_1"
    assert payload["candidate_id"] == "custom-candidate"
    assert payload["bounds_cm1"] == [2200.0, 2240.0]
    assert payload["origin"] == "manual"
    row.remove_button.clicks += 1
    assert potential.custom_roles == []


# -- intake: explicit cohort, no silent pooling -------------------------


def test_mixed_cohorts_require_an_explicit_choice(session, tmp_path):
    first = write_spot(tmp_path / "exp-1", "SPOT A1")
    second = write_spot(tmp_path / "exp-2", "SPOT A1")
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    session.refresh(force=True)
    assert len(section.cohort_select.options) == 2
    assert section.cohort_select.value is None
    assert 'role="alert"' in section.cohort_notice.object
    assert section.cohort_button.disabled is True
    assert not session.workflow.records

    chosen = next(iter(section.cohort_select.options.values()))
    section.cohort_select.value = chosen
    section._on_cohort(None)
    assert session.workflow.native_cohort_id == chosen
    assert len(session.workflow.records) == 3
    assert section.cohort_notice.object == ""
    # The sibling experiment stays listed in the ledger; it was never pooled.
    assert len(section.ledger.value) == 6
    assert {first.parent.name, second.parent.name} <= {
        row["Cohort"]
        for row in section.ledger.value.to_dict("records")
    }


def test_the_ledger_lists_excluded_files_with_their_reason(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    (tmp_path / "SPOT A1" / "broken.asc").write_text("not a spectrum\n", encoding="utf-8")
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    session.refresh(force=True)
    ledger = section.ledger.value
    excluded = ledger[ledger["Status"] == "Excluded"]
    assert list(excluded["File"]) == ["broken.asc"]
    assert excluded["Exclusion reason"].iloc[0]
    assert "excluded 1" in section.intake_evidence.object
    assert "broken.asc" in section.ledger_details.object
    assert 'role="alert"' in section.warnings.object


def test_browser_mode_uses_the_picked_path_not_the_typed_one(session, tmp_path):
    values = {
        "source_mode": "browser", "source": str(tmp_path / "typed"),
        "browse": [str(tmp_path / "picked")],
    }
    selection = SourceSection.selection_of(values)
    assert selection["path"] == str(tmp_path / "picked")
    assert selection["error"] is None
    two = SourceSection.selection_of({**values, "browse": ["a", "b"]})
    assert two["error"] and two["path"] == ""


def _search_range(session):
    return tuple(session.workflow.draft.acquisition_profile.region_search.search_range_cm1)


def test_the_search_range_defaults_to_the_full_shared_range_of_the_loaded_files(
        session, tmp_path, monkeypatch):
    write_spot(tmp_path, "SPOT A1")  # native grid 2150-2330 cm-1
    section = SourceSection(session)
    widgets = section.form.widgets
    assert widgets["auto_range"].value is True
    loads = []
    load_native_records = session.workflow.load_native_records

    def counted_load():
        loads.append(1)
        return load_native_records()

    monkeypatch.setattr(session.workflow, "load_native_records", counted_load)
    widgets["source"].value = str(tmp_path)
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)
    assert loads == [1]
    assert session.workflow.native_range_status.code == "awaiting_selection"
    assert _search_range(session) == (2200.0, 2280.0)
    assert (widgets["low"].value, widgets["high"].value) == (2200.0, 2280.0)
    assert (section.form.value["low"], section.form.value["high"]) == (2200.0, 2280.0)

    section._on_cohort(None)
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)
    assert session.workflow.native_range_status.code == "ready"
    assert session.workflow.native_range_status.narrowed is False
    assert widgets["auto_range"].value is True
    assert section.range_confirm_button.disabled is True
    assert _search_range(session) == pytest.approx((2150.0, 2330.0))
    assert (widgets["low"].value, widgets["high"].value) == pytest.approx((2150.0, 2330.0))
    assert (section.form.value["low"], section.form.value["high"]) == pytest.approx(
        (2150.0, 2330.0))
    assert len(session.workflow.records) == 3
    # The filled range stays editable, and editing it turns the automatic range off.
    widgets["low"].value = 2200.0
    assert widgets["auto_range"].value is False


def test_pending_manual_range_survives_summary_refresh_after_automatic_cohort_application(
        session, tmp_path):
    applied_range = (1651.5835, 2692.4841)
    manual_range = (1652.5835, 2691.4841)
    write_spot(tmp_path, "SPOT A1", coverage=applied_range)
    write_spot(tmp_path, "SPOT A2", coverage=applied_range)
    source = SourceSection(session)
    summary = SummarySection(session)
    load_and_apply(session, source, tmp_path)
    widgets = source.form.widgets

    assert widgets["auto_range"].value is True
    assert (widgets["low"].value, widgets["high"].value) == pytest.approx(applied_range)
    assert _search_range(session) == pytest.approx(applied_range)
    applied_profile = session.workflow.draft.acquisition_profile

    widgets["low"].value, widgets["high"].value = manual_range
    assert widgets["auto_range"].value is False
    assert (source.form.value["low"], source.form.value["high"]) == pytest.approx(
        applied_range)

    summary.table.selection = [0]
    summary._on_build(None)

    assert (widgets["low"].value, widgets["high"].value) == pytest.approx(manual_range)
    assert widgets["auto_range"].value is False
    assert session.workflow.draft.acquisition_profile is applied_profile
    assert _search_range(session) == pytest.approx(applied_range)


def test_an_edited_search_range_is_used_as_typed(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SourceSection(session)
    widgets = section.form.widgets
    widgets["low"].value = 2210.0
    widgets["high"].value = 2270.0
    assert widgets["auto_range"].value is False
    load_and_apply(session, section, tmp_path)
    assert _search_range(session) == pytest.approx((2210.0, 2270.0))
    assert (widgets["low"].value, widgets["high"].value) == (2210.0, 2270.0)


def test_typing_a_path_or_picking_a_file_selects_the_matching_source_mode(session, tmp_path):
    section = SourceSection(session)
    mode = section.form.widgets["source_mode"]
    mode.value = "browser"
    section.form.widgets["source"].value = str(tmp_path / "typed")
    assert mode.value == "text"
    section.browser.value = [str(tmp_path)]
    assert mode.value == "browser"


def test_pending_edits_are_shown_as_not_yet_applied(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SourceSection(session)
    load_and_apply(session, section, tmp_path)
    assert "Applied:" in section.intake_state.object
    section.form.widgets["source"].value = str(tmp_path / "elsewhere")
    section.form._submit()
    # Submission refresh may already publish a fast failure and release its worker.
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    # The worker refused the missing path, so the applied source is unchanged
    # and the submitted one is reported as pending rather than applied.
    session.refresh(force=True)
    assert "Pending" in section.intake_state.object


# -- workspace B: descriptive only ----------------------------------------


def _presentation_background(units, normalization="none"):
    from sers_core.config import (
        AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile,
    )
    from sers_core.discovery_background import DiscoveryBackground, DiscoveryBackgroundTrace
    from sers_core.spot_combination import spot_record_id
    from sers_core.types import SpectralRecord

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="C:/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        spectrum_normalization=normalization,
    )
    x = np.linspace(2200.0, 2280.0, 12)
    records = []
    for index, (letter, unit) in enumerate(zip("AB", units)):
        metadata = {
            "metal_group_path": "Ag", "reference_electrode": None,
            "unconfirmed_fields": ["metal_group_path", "reference_electrode"],
            "acquisition_header": {"normalized": {"data_type": "Counts"}},
        }
        if unit is not None:
            metadata["intensity_units"] = unit
        y = (np.arange(12.0) + index if normalization == "none"
             else np.linspace(0.0, 1.0, 12))
        records.append(SpectralRecord(
            filepath=f"C:/synthetic/SPOT {letter}/{letter}.asc", datetime=None,
            voltage=0.0, suffix=1, spot_folder=f"SPOT {letter}", spot_letter=letter,
            wavenumbers=x.copy(), intensities=y, metadata=metadata,
        ))
    traces = tuple(DiscoveryBackgroundTrace(
        record_id=record.filepath, filepath=record.filepath,
        spot_id=spot_record_id(record), voltage=record.voltage,
        x_context=record.wavenumbers, corrected_context=record.intensities,
        baseline=np.zeros_like(x), search_mask=np.ones_like(x, dtype=bool),
        converged=True, termination="completed", reason=None,
        raw_context=record.intensities,
    ) for record in records)
    return DiscoveryBackground(
        profile_sha256=config.acquisition_profile_sha256, record_digests=(),
        method="arpls", effective_search_range_cm1=(2200.0, 2280.0),
        display_window_cm1=(2200.0, 2280.0), traces=traces, warnings=(),
        working_records=tuple(records), config=config,
    )


def test_f04_corrected_mean_retains_admitted_unconfirmed_metadata(session, tmp_path):
    from sers_core import workspace_ux as ux

    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    unresolved = set(section._summary.provenance["unverified_metadata"])
    assert {"metal_group_path", "reference_electrode", "intensity_units"} <= unresolved
    assert set(ux.summary_status(section._summary.provenance)["unverified"]) == unresolved
    assert all({"metal_group_path", "reference_electrode"} <=
               set(record.metadata["unconfirmed_fields"])
               for record in session.workflow.records)


@pytest.mark.parametrize(("provenance", "expected"), [
    ({}, None),
    ({"unverified_metadata": None}, None),
    ({"unverified_metadata": []}, ()),
    ({"unverified_metadata": ["metal_group_path"]}, ("metal_group_path",)),
])
def test_f04_summary_status_preserves_unknown_verification_state(provenance, expected):
    from sers_core import workspace_ux as ux

    assert ux.summary_status(provenance)["unverified"] == expected


def test_f04_unconfirmed_metadata_uses_only_mean_contributors():
    from sers_core.discovery_background import summarize_discovery_background

    background = _presentation_background(("counts", "counts"))
    background.working_records[1].metadata["unconfirmed_fields"].append("calibration_id")

    summary = summarize_discovery_background(background, (background.traces[0].spot_id,))

    assert {"metal_group_path", "reference_electrode"} <= set(summary.provenance["unverified_metadata"])
    assert "calibration_id" not in summary.provenance["unverified_metadata"]


@pytest.mark.parametrize(("units", "normalization", "expected"), [
    ((None, None), "none", "units unknown"),
    (("counts", "counts"), "none", "counts"),
    ((" photons ", " photons "), "none", "photons"),
    (("Unknown", "Unknown"), "none", "units unknown"),
    (("None", "None"), "none", "units unknown"),
    ((None, None), "minmax", "normalized units"),
    (("counts", "counts"), "minmax", "normalized units"),
    ((None, None), "background_match", "normalized units"),
])
def test_f07_unit_provenance_matches_corrected_record_and_mean(
        session, monkeypatch, units, normalization, expected):
    from sers_core import preview_views

    background = _presentation_background(units, normalization)
    snapshots = tuple((record.wavenumbers.copy(), record.intensities.copy())
                      for record in background.working_records)
    figures = []
    monkeypatch.setattr(preview_views, "_png", lambda figure: figures.append(figure) or b"preview")
    session.workflow._state.records = background.working_records
    session.workflow._state.background = background
    try:
        section = SummarySection(session)

        assert section._summary.provenance["intensity_units"] == expected
        assert any(figure.axes[0].get_title() == "A.asc" for figure in figures)
        assert all(axis.get_ylabel().endswith(f"({expected})")
                   for figure in figures for axis in figure.axes)
        np.testing.assert_array_equal(
            section._summary.curves[0].mean,
            np.mean([trace.corrected_context for trace in background.traces], axis=0),
        )
        for record, (x, y) in zip(background.working_records, snapshots):
            np.testing.assert_array_equal(record.wavenumbers, x)
            np.testing.assert_array_equal(record.intensities, y)
    finally:
        for figure in figures:
            figure.clear()


@pytest.mark.parametrize("preview", ["raw", "potential"])
@pytest.mark.parametrize(("unit", "expected"), [
    (None, "units unknown"), ("None", "units unknown"),
    ("counts", "counts"), ("photons", "photons"),
])
def test_f07_native_record_previews_use_only_explicit_units(monkeypatch, preview, unit, expected):
    from sers_core import preview_views

    record = _presentation_background((unit, unit)).working_records[0]
    x, y = record.wavenumbers.copy(), record.intensities.copy()
    figures = []
    monkeypatch.setattr(preview_views, "_png", lambda figure: figures.append(figure) or b"preview")
    try:
        if preview == "raw":
            preview_views.raw_preview(record, None)
        else:
            preview_views.potential_raw_preview(record, (2200.0, 2280.0))

        axis = figures[0].axes[0]
        assert axis.get_ylabel().endswith(f"({expected})")
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), x)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), y)
        np.testing.assert_array_equal(record.wavenumbers, x)
        np.testing.assert_array_equal(record.intensities, y)
    finally:
        for figure in figures:
            figure.clear()


@pytest.mark.parametrize("units", [("counts", "photons"), ("counts", None)])
def test_f07_corrected_mean_refuses_mixed_or_missing_native_units(units):
    from sers_core.discovery_background import summarize_discovery_background

    background = _presentation_background(units)

    with pytest.raises(ValueError, match="intensity_units"):
        summarize_discovery_background(background)


def test_f07_native_unit_display_does_not_change_content_identity():
    from sers_core.types import native_record_content_sha256

    record = _presentation_background((None, None)).working_records[0]
    declared = replace(record, metadata={**record.metadata, "intensity_units": "counts"})

    assert native_record_content_sha256(declared) == native_record_content_sha256(record)


def test_f07_corrected_record_unit_changes_invalidate_preview_cache(session, monkeypatch):
    from sers_core import preview_views

    background = _presentation_background(("counts", "counts"))
    figures = []
    monkeypatch.setattr(preview_views, "_png", lambda figure: figures.append(figure) or b"preview")
    session.workflow._state.records = background.working_records
    session.workflow._state.background = background
    try:
        section = SummarySection(session)
        changed_records = tuple(replace(
            record, metadata={**record.metadata, "intensity_units": "photons"},
        ) for record in background.working_records)
        session.workflow._state.background = replace(background, working_records=changed_records)
        previous_count = len(figures)

        section._render_record()

        assert len(figures) == previous_count + 1
        assert figures[-1].axes[0].get_ylabel().endswith("(photons)")
        np.testing.assert_array_equal(figures[-1].axes[0].lines[0].get_ydata(),
                                      background.traces[0].corrected_context)
    finally:
        for figure in figures:
            figure.clear()


def test_the_spot_mean_needs_a_cohort_and_a_checked_spot(session, tmp_path):
    section = SummarySection(session)
    assert section.build_button.disabled is True
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT A2")
    load_and_apply(session, SourceSection(session), tmp_path)
    assert [row["SPOT"] for row in section._rows] == ["SPOT A1", "SPOT A2"]
    assert section.table.selection == [0, 1]
    assert section.build_button.disabled is False
    section.table.selection = []
    assert section.build_button.disabled is True


def test_prepared_background_mean_never_fits_and_offers_the_archive(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT A2")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    assert section._summary is not None
    assert section.download.disabled is False
    assert session.notice == ""
    assert "included SPOTs 2" in section.evidence.object
    assert section._archive().getvalue()[:2] == b"PK"
    assert session.workflow.result is None
    assert session.workflow.draft is None or session.workflow.draft.candidates is None


def test_a_single_spot_reports_sd_as_unavailable(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    section._on_build(None)
    from sers_core import workspace_ux as ux

    assert ux.summary_status(section._summary.provenance)["sd_available"] is False
    assert 'class="sers-muted-note"' in section.evidence.object
    assert 'role="alert"' not in section.evidence.object


def test_unchecking_a_spot_excludes_it_by_identity(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT A2")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    section.table.selection = [1]
    assert section.selected_ids() == (section._rows[1]["spot_id"],)
    section._on_build(None)
    assert "included SPOTs 1 · excluded SPOTs 1" in section.evidence.object


def test_the_background_mean_is_refreshed_when_records_change(session, tmp_path):
    write_spot(tmp_path / "one", "SPOT A1")
    write_spot(tmp_path / "two", "SPOT A1")
    section = SummarySection(session)
    source = SourceSection(session)
    load_and_apply(session, source, tmp_path / "one")
    first_summary = section._summary
    assert first_summary is not None

    load_and_apply(session, source, tmp_path / "two")

    assert section._summary is not None
    assert section._summary is not first_summary
    assert section._built_inputs == section.current_inputs()
    assert section.download.disabled is False


@pytest.mark.parametrize("change", ["uncheck_one", "uncheck_all", "mode", "endpoint"])
def test_a_built_mean_is_marked_stale_and_unsaveable_after_inputs_change(
        session, tmp_path, change):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT A2")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    if change == "endpoint":
        # Both fixture ends sit at 120 counts, so one positive scale needs equal targets.
        section.low_target.value = section.high_target.value = 240.0
        section.display_select.value = "endpoint"
    section._on_build(None)
    assert section.download.disabled is False
    assert section.stale_notice.object == ""

    if change == "uncheck_one":
        section.table.selection = [0]
        # The prepared background mean updates on the published SPOT selection.
        assert section.download.disabled is False
        assert section.stale_notice.object == ""
    else:
        if change == "uncheck_all":
            section.table.selection = []
        elif change == "mode":
            section.display_select.value = "endpoint"
        else:
            section.high_target.value = 175.0
        assert section.download.disabled is True
        assert 'role="alert"' in section.stale_notice.object
        with pytest.raises(ValueError):
            section._archive()


def test_changing_selected_spots_refreshes_the_prepared_background_mean(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT A2")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    section.table.selection = [1]

    assert section.download.disabled is False
    assert section.stale_notice.object == ""
    assert "included SPOTs 1 · excluded SPOTs 1" in section.evidence.object
    # Endpoint targets are irrelevant to raw mode and must not mark it stale.
    section.low_target.value = 999.0
    assert section.download.disabled is False


def test_baseline_mode_uses_prepared_background_and_is_blocked_without_one(
        session, tmp_path, monkeypatch):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    assert session.workflow.background is not None
    section.display_select.value = "baseline"
    assert section.build_button.disabled is False

    monkeypatch.setattr(SessionWorkflow, "background", property(lambda _self: None))
    section.display_select.value = "raw"
    section.display_select.value = "baseline"
    assert section.build_button.disabled is True
    section.display_select.value = "raw"
    assert section.build_button.disabled is False


# -- server-local browser roots --------------------------------------------


def test_the_browser_offers_configured_roots_and_explains_refusals(
        session, tmp_path, monkeypatch):
    allowed = tmp_path / "측정 자료"
    allowed.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("SERS_BROWSE_ROOTS", str(allowed))
    section = SourceSection(session)
    assert str(allowed) in section.browse_root_select.options

    section.browse_root_select.value = str(allowed)
    assert section.browser.root_directory == str(allowed)
    assert section.browser.directory == str(allowed)
    assert str(allowed) in section.browse_notice.object

    # A typed, existing folder outside the roots is the analyst's explicit
    # choice: the picker re-roots there instead of silently reverting.
    section.browser._directory.value = str(outside)
    assert section.browser.root_directory == str(outside)
    assert section.browser.directory == str(outside)
    assert section.browse_root_select.value == str(outside)
    assert str(outside) in section.browse_root_select.options
    assert 'role="alert"' not in section.browse_notice.object

    section.browser._directory.value = str(allowed / "missing")
    assert 'role="alert"' in section.browse_notice.object

    inside = allowed / "SPOT A1"
    inside.mkdir()
    section.browser._directory.value = str(inside)
    assert 'role="alert"' not in section.browse_notice.object


# -- layout: advanced batch work stays out of the basic path --------------


def test_source_layout_has_no_cpa_batch_controls(session):
    import panel as pn

    section = SourceSection(session)
    column = section.layout()

    assert not hasattr(section, "batch_form")
    assert not hasattr(section, "batch_export_button")
    accordions = column.select(pn.Accordion)
    assert all(
        "CPA" not in str(name)
        for accordion in accordions
        for name in getattr(accordion, "_names", ())
    )


def test_the_mean_is_gated_while_busy(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)
    entered, release = Event(), Event()

    def operation():
        entered.set()
        assert release.wait(5)

    session.workflow.start(operation, "Working")
    assert entered.wait(5)
    session.refresh(force=True)
    assert section.build_button.disabled is True
    release.set()
    session.workflow._worker.join(5)
    session.refresh()
    assert section.build_button.disabled is False


# -- assembly ----------------------------------------------------------


def test_the_summary_sits_between_the_staged_path_and_the_optional_one(session):
    app = build_app(session)
    assert list(app.sections) == ["source", "candidates", "models", "results",
                                  "saved_fits", "summary", "potential"]


# -- an unsaved A result is never discarded by a single click ------------


def _with_unsaved_result(session):
    # A resolved final result: a plan and no draft, as export requires.
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None)


def test_cohort_change_over_an_unsaved_result_needs_a_second_press(session, tmp_path):
    write_spot(tmp_path / "exp-1", "SPOT A1")
    write_spot(tmp_path / "exp-2", "SPOT A1")
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    session.refresh(force=True)
    first, second = section.cohort_select.options.values()
    section.cohort_select.value = first
    section._on_cohort(None)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    _with_unsaved_result(session)

    section.cohort_select.value = second
    section._on_cohort(None)
    assert session.workflow.native_cohort_id == first
    assert 'role="alert"' in section.cohort_discard_notice.object

    section._on_cohort(None)
    assert session.workflow.native_cohort_id == second
    assert section.cohort_discard_notice.object == ""


def test_reload_over_an_unsaved_result_needs_a_second_press(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SourceSection(session)
    load_and_apply(session, section, tmp_path)
    _with_unsaved_result(session)
    revision = session.workflow.revision
    applied = section.form.value

    section.form.widgets["endpoint_leveling"].value = True
    section.form._submit()
    assert session.workflow._worker is None
    assert session.workflow.revision == revision
    assert 'role="alert"' in section.load_discard_notice.object
    # A declined submit was never applied, so the reported snapshot is unchanged.
    assert section.form.value == applied

    # Changing an input between presses asks again instead of confirming.
    section.form.widgets["endpoint_leveling"].value = False
    section.form._submit()
    assert session.workflow._worker is None
    assert section.form.value == applied

    section.form._submit()
    session.workflow._worker.join(timeout=20)
    session.refresh(force=True)
    assert section.load_discard_notice.object == ""
    assert session.workflow.result is None


def test_a_saved_result_does_not_ask_before_a_cohort_change(session, tmp_path):
    write_spot(tmp_path / "exp-1", "SPOT A1")
    write_spot(tmp_path / "exp-2", "SPOT A1")
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    session.refresh(force=True)
    first, second = section.cohort_select.options.values()
    section.cohort_select.value = first
    section._on_cohort(None)
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    _with_unsaved_result(session)
    session.workflow._state.last_export = tmp_path / "summary_manifest.json"

    section.cohort_select.value = second
    section._on_cohort(None)
    assert session.workflow.native_cohort_id == second
    assert section.cohort_discard_notice.object == ""


def test_every_console_checkbox_has_an_accessible_name(session):
    import panel as pn
    from bokeh.document import Document
    from sers_panel.widgets import AccessibleCheckbox

    app = build_app(session)
    boxes = [
        box
        for step in app.steps.values()
        for box in step.select(pn.widgets.Checkbox)
    ]
    assert boxes
    for box in boxes:
        assert isinstance(box, AccessibleCheckbox), box.name
        model = box.get_root(Document())
        assert model.labels == [box.name]


def test_rediscovery_over_an_unsaved_result_needs_a_second_press(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SourceSection(session)
    load_and_apply(session, section, tmp_path)
    _with_unsaved_result(session)

    section._on_discover(None)
    assert session.workflow._worker is None
    assert 'role="alert"' in section.discover_discard_notice.object

    section._on_discover(None)
    session.workflow._worker.join(timeout=60)
    session.refresh(force=True)
    assert section.discover_discard_notice.object == ""
    assert session.workflow.result is None


# -- interface language ---------------------------------------------------


def test_english_loading_names_the_step_summary_from_published_state(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    write_spot(tmp_path, "SPOT B1")
    app = build_app(session)
    load_and_apply(session, app.sections["source"], tmp_path)
    app.navigator.render()
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    # The note counts the records and SPOTs, in that order.
    assert re.findall(r"\d+", steps["source"]["note"]) == ["6", "2"]
    assert "Cohort · " in app.shell.session_info.object
    assert "6 records" in app.shell.session_info.object
    assert app.sections["source"].spot_table.titles["원 스펙트럼 수"] == "Raw spectra"


def test_korean_interface_runs_the_same_load(korean_interface, session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    app = build_app(session)
    source = app.sections["source"]
    load_and_apply(session, source, tmp_path)
    app.navigator.render()
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    assert source.form.submit_button.label == "설정 적용 · 자료 불러오기"
    assert "적용됨" in source.intake_state.object
    assert source.ledger.titles["File"] == "파일"
    assert re.findall(r"\d+", steps["source"]["note"]) == ["3", "1"]
    assert "기록 3개" in app.shell.session_info.object
    # Identities and data keys do not follow the language.
    assert list(source.ledger.value.columns)[0] == "File"
    assert session.workflow.native_cohort_id
