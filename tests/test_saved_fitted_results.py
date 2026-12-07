"""Saved single fits and comparison packages replay without analysis or raw files."""

from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from sers_core.comparison_plot_evidence import encode_comparison_plot_result
from sers_core.fitted_result_store import load_fitted_results, save_fitted_result
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.multicohort_store import load_comparison
from sers_panel.app import build_app
from test_comparison_plot_evidence import _fixture


def fitted_result(item="first", metal="Au", *, multiple=True):
    result, entry = _fixture(item, multiple=multiple)
    for record in result.source_records:
        record.metadata.update(sam_compound=entry.molecule, date_dir=entry.date, metal_group_path=metal)
    return result


def forbidden(*args, **kwargs):
    pytest.fail("Saved-fit replay must not load spectra, fit, or recompute projections")


def forbid_analysis(monkeypatch):
    for name in ("load_spectral_data", "load_spectral_record"):
        monkeypatch.setattr(f"sers_core.io.{name}", forbidden)
    for name in ("run_analysis", "run_analysis_on_records"):
        monkeypatch.setattr(f"sers_core.pipeline.{name}", forbidden)
    monkeypatch.setattr("sers_core.fitted_result_store.summarize_cohort", forbidden)
    monkeypatch.setattr("sers_core.multicohort.capture_projection_inputs", forbidden)
    monkeypatch.setattr("sers_core.multicohort.project_comparison_inputs", forbidden)


def comparison_package(root, prefix, *, legacy=False, failed=False):
    """Distinct sources but deliberately repeated package-local item IDs."""
    from sers_core import multicohort as batch
    from sers_core.multicohort_store import ComparisonStore
    from sers_core.multicohort_summary import summarize_cohort
    from sers_core.multicohort_types import ComparisonRequest, ItemStatus

    entries, outcomes = [], []
    for local in ("first", "second"):
        result, entry = _fixture(f"{prefix}-{local}")
        entry = replace(entry, cohort_id=local)
        entries.append(entry)
        outcomes.append(batch._capture_outcome(batch.ItemOutcome(
            ItemStatus(local, "cohort", "resolved"), summarize_cohort(result, entry), result=result,
        )))
    if failed:
        entries.append(replace(entries[0], cohort_id="failed", member_paths=(f"{prefix}-failed.asc",)))
        outcomes.append(batch.ItemOutcome(ItemStatus("failed", "cohort", "failed", ("retained failure",))))
    request = ComparisonRequest(prefix, result.plan.acquisition_profile.profile_id, tuple(entries))
    store = ComparisonStore(root, request)
    if legacy:
        for outcome in outcomes:
            if outcome.projection is not None:
                store.write_cohort(outcome.projection)
            else:
                store.write_status(outcome.status)
    else:
        for outcome in batch._freeze_windows(request, outcomes):
            batch._persist(store, outcome)
    return store.root


def test_comparison_packages_and_single_fit_keep_all_results_and_original_audits(tmp_path, monkeypatch):
    from sers_core.comparison_plotting import build_shape_figure

    paths = [comparison_package(tmp_path / name, name) for name in ("batch-one", "batch-two")]
    paths.append(save_fitted_result(fitted_result("single", multiple=False), tmp_path / "single"))
    originals = [load_comparison(path) for path in paths]
    forbid_analysis(monkeypatch)
    combined = load_fitted_results(paths)
    assert len(combined.cohorts) == len(combined.folder_results) == len(combined.source_items) == 5
    assert combined.window_policy == "saved_package_windows"
    assert not combined.window_conflicts
    for index, (path, original) in enumerate(zip(paths, originals, strict=True)):
        for old, projection in original.cohorts.items():
            key = f"saved-{index + 1}|{old}"
            assert combined.source_items[key] == (str(path.resolve()), old)
            assert combined.cohorts[key] == replace(projection, cohort_id=key)
            assert encode_comparison_plot_result(combined.folder_results[key]) == encode_comparison_plot_result(original.folder_results[old])
            if old in original.comparison_windows:
                assert combined.comparison_windows[key] == original.comparison_windows[old]
                assert combined.comparison_windows[key]["item_id"] == old
    figure, rows = build_shape_figure(combined, "Au")
    figure.canvas.draw()
    assert {row["cohort"] for row in rows if row.get("cohort") in combined.cohorts} == set(combined.cohorts)
    plt.close(figure)


@pytest.mark.parametrize("in_cohort", [False, True])
def test_saved_references_keep_owners_parent_links_and_original_window_evidence(tmp_path, monkeypatch, in_cohort):
    from sers_core import multicohort as batch
    from sers_core.multicohort_store import ComparisonStore
    from test_multicohort_store import _in_cohort_audit_outcomes, _reference_audit_outcomes

    if in_cohort:
        request, parent, child = _in_cohort_audit_outcomes()
        outcomes = (parent, child)
    else:
        request, outcomes = _reference_audit_outcomes()
    package = ComparisonStore(tmp_path / "references", request)
    for outcome in outcomes:
        batch._persist(package, outcome)
    single = save_fitted_result(fitted_result("single", multiple=False), tmp_path / "single")
    original = load_comparison(package.root)
    forbid_analysis(monkeypatch)
    combined = load_fitted_results((single, package.root))
    entry = combined.request.references[0]
    old = request.references[0]
    assert entry.reference_id == f"saved-2|{old.reference_id}"
    assert entry.in_cohort_id == (f"saved-2|{old.in_cohort_id}" if in_cohort else None)
    assert combined.references[entry.reference_id] == tuple(
        replace(row, owner_id=entry.reference_id) for row in original.references[old.reference_id]
    )
    assert combined.comparison_windows[entry.reference_id] == original.comparison_windows[old.reference_id]
    if not in_cohort:
        # The reference package's old intersection is narrower than the single
        # fit. Preserve both and withhold incompatible C/A comparisons.
        assert len(combined.window_conflicts) == 2


def test_legacy_multi_package_keeps_available_projections_and_failed_states(tmp_path, app, monkeypatch):
    legacy = comparison_package(tmp_path / "legacy", "legacy", legacy=True, failed=True)
    single = save_fitted_result(fitted_result("single", multiple=False), tmp_path / "single")
    forbid_analysis(monkeypatch)
    section = app.sections["saved_fits"]
    section.load_paths.value_input = f"{legacy}\n{single}"
    section.load_button.clicks += 1
    assert not app.session.notice
    combined = app.comparison.state.stored
    assert len(combined.request.cohorts) == 4
    assert len(combined.cohorts) == 3
    assert len(combined.folder_results) == 1
    assert next(item for item in combined.statuses if item.item_id == "saved-1|failed").reasons == ("retained failure",)
    assert set(app.comparison.dataset_checks.value) == {entry.cohort_id for entry in combined.request.cohorts}
    app.comparison.dataset_checks.value = ["saved-1|second"]
    assert app.live_update.apply()
    assert app.comparison.state.stored is combined
    assert app.comparison.dataset_checks.value == ["saved-1|second"]
    assert app.session.workflow.result is None


def test_ui_keeps_each_saved_package_window_group_separate(tmp_path, app, monkeypatch):
    paths = [comparison_package(tmp_path / name, name) for name in ("one", "two")]
    forbid_analysis(monkeypatch)
    app.sections["saved_fits"].library.compare(tuple(map(str, paths)))
    assert app.comparison.window_summary.object.count('data-participant-count="2"') == 2
    assert 'data-participant-count="4"' not in app.comparison.window_summary.object
    assert 'saved-1|first, saved-1|second' in app.comparison.window_note.object
    assert 'saved-2|first, saved-2|second' in app.comparison.window_note.object
    combined = app.comparison.state.stored
    assert len(combined.comparison_windows) == 4
    assert all(audit["contributors"] == ("first", "second") for audit in combined.comparison_windows.values())


def test_single_archives_reopen_together_without_sources_or_numerical_changes(tmp_path, monkeypatch):
    originals = [fitted_result("gold", "Au"), fitted_result("silver", "Ag")]
    paths = [save_fitted_result(result, tmp_path / str(i)) for i, result in enumerate(originals)]
    encoded = [encode_comparison_plot_result(result) for result in originals]
    assert not any(Path(record.filepath).exists() for result in originals for record in result.records)
    forbid_analysis(monkeypatch)
    stored = load_fitted_results([paths[0] / "comparison.json", paths[1]])
    assert len(stored.cohorts) == len(stored.folder_results) == 2
    assert not stored.window_conflicts
    assert [entry.metal_folder_label for entry in stored.request.cohorts] == ["Au", "Ag"]
    assert [encode_comparison_plot_result(result) for result in stored.folder_results.values()] == encoded
    for result in stored.folder_results.values():
        assert len(result.region_results) == 2
        assert result.region_results[0].fits[0].warnings == ("retained warning",)
        figure = AnalysisGalleryRegistry(result).build(GallerySelection(
            "region", "quality", "representative-fit-residual",
        ))
        figure.canvas.draw()
        plt.close(figure)


def test_save_is_no_replace_and_draft_or_missing_metadata_never_publishes(tmp_path):
    result = fitted_result()
    root = save_fitted_result(result, tmp_path / "fit")
    before = (root / "comparison.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_fitted_result(result, root)
    assert (root / "comparison.json").read_bytes() == before
    result.draft = object()
    with pytest.raises(ValueError):
        save_fitted_result(result, tmp_path / "draft")
    assert not (tmp_path / "draft").exists()
    result.draft = None
    for record in result.source_records:
        record.metadata.pop("date_dir")
    with pytest.raises(ValueError, match="metadata"):
        save_fitted_result(result, tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_atomic_save_failure_does_not_publish_partial_archive(tmp_path, monkeypatch):
    monkeypatch.setattr("sers_core.fitted_result_store.load_comparison", lambda root: (_ for _ in ()).throw(ValueError("invalid staged evidence")))
    with pytest.raises(ValueError, match="invalid staged"):
        save_fitted_result(fitted_result(), tmp_path / "fit")
    assert list(tmp_path.iterdir()) == []


def test_duplicate_and_overlapping_inputs_are_refused(tmp_path):
    result = fitted_result()
    first = save_fitted_result(result, tmp_path / "one")
    second = save_fitted_result(result, tmp_path / "two")
    with pytest.raises(ValueError, match="more than once"):
        load_fitted_results([first, first])
    with pytest.raises(ValueError, match="same source spectra"):
        load_fitted_results([first, second])


def test_tampered_archive_rejected(tmp_path):
    root = save_fitted_result(fitted_result(), tmp_path / "fit")
    asset = next(root.rglob("gallery-result.json"))
    data = json.loads(asset.read_bytes())
    data["schema_version"] = "tampered"
    asset.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_fitted_results([root])


def test_malformed_archive_reports_a_readable_error(tmp_path):
    (tmp_path / "comparison.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid structure"):
        load_fitted_results([tmp_path])


def test_different_windows_stay_original_and_activate_existing_gate(tmp_path):
    first = fitted_result("one", multiple=False)
    second = fitted_result("two", multiple=False)
    # Fixture plan and region must remain bound; create a different valid plan
    # through the same fixture builder instead of editing serialized fit data.
    from test_multicohort_summary import _resolved_comparison_plan
    region = second.region_results[0]
    selected = replace(region.region, bounds_cm1=(2210.0, 2270.0))
    plan = _resolved_comparison_plan((selected,), tuple(r.filepath for r in second.records))
    second.plan = plan
    second.region_results = (replace(region, region=selected, recommendation=plan.recommendations[0], final_decision=plan.final_decisions[0]),)
    paths = [save_fitted_result(first, tmp_path / "one"), save_fitted_result(second, tmp_path / "two")]
    stored = load_fitted_results(paths)
    assert len(stored.window_conflicts) == 2
    assert [next(iter(result.region_results)).region.bounds_cm1 for result in stored.folder_results.values()] == [(2200.0, 2280.0), (2210.0, 2270.0)]


@pytest.fixture
def app():
    view = build_app()
    yield view
    view.live_update.close()
    view.comparison_intake.close()
    view.comparison.state.close()
    view.session.close()


def test_ui_save_then_fresh_session_compare_and_live_refresh(tmp_path, app, monkeypatch):
    section = app.sections["saved_fits"]
    assert section.save_button.disabled
    current = fitted_result("current")
    app.session.workflow._state.result = current
    app.session.refresh(force=True)
    assert not section.save_button.disabled
    section.save_path.value_input = str(tmp_path / "one")
    section.save_button.clicks += 1
    assert not app.session.notice
    assert load_comparison(tmp_path / "one").folder_results
    assert app.session.workflow.result is current
    other = save_fitted_result(fitted_result("other", "Ag"), tmp_path / "two")
    # Clear only the synthetic test workflow to exercise the fresh-window gate.
    app.session.workflow._state.result = None
    app.session.refresh(force=True)
    forbid_analysis(monkeypatch)
    section.load_paths.value = str(tmp_path / "one") + "\n" + str(other)
    section.load_button.clicks += 1
    assert not app.session.notice
    assert app.session.workflow.result is None
    assert len(app.comparison.state.folder_results) == 2
    assert app.navigator.current == "potential"
    assert app.comparison_intake.multiple
    assert app.review_tabs.active == 1
    app.comparison.folder_plots.collapsed = False
    assert "data-folder-figure" in app.comparison.folder_gallery.preview.object
    before = app.comparison.state.stored
    assert app.live_update.apply()
    assert app.comparison.state.stored is before
    section = app.sections["saved_fits"]
    assert str(other) in section.load_paths.value
    # Browser input events may arrive before a blur/change commits value.
    # A new selection after presentation refresh must replace the old archive.
    section.load_paths.value_input = str(other)
    section.load_button.clicks += 1
    assert not app.session.notice
    assert len(app.comparison.state.folder_results) == 1
    assert app.comparison.state.request.cohorts[0].metal_folder_label == "Ag"
    before = app.comparison.state.stored
    section.load_paths.value = str(tmp_path / "does-not-exist")
    section.load_button.clicks += 1
    assert app.session.notice
    assert app.comparison.state.stored is before


def test_load_preserves_active_single_fit_and_rejects_busy_comparison(tmp_path, app, monkeypatch):
    current = fitted_result("current")
    path = save_fitted_result(fitted_result("other"), tmp_path / "other")
    app.session.workflow._state.result = current
    app.session.refresh(force=True)
    library = app.sections["saved_fits"].library
    library.compare((str(path),))
    assert app.session.workflow.result is current
    assert app.session.workflow.a_reviewed_export is None
    stored = app.comparison.state.stored
    monkeypatch.setattr(type(app.comparison.state), "busy", property(lambda self: True))
    with pytest.raises(ValueError, match="comparison run"):
        library.compare((str(path),))
    assert app.comparison.state.stored is stored
