from copy import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Event, Thread

import numpy as np
import pytest

import sers_core.potential_response_reporting as potential_reporting
import sers_core.reviewed_a_publication as reviewed_a_publication
from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.io import AdmissionEntry, load_spectral_record
from sers_core.potential_response_reporting import PotentialFigureSelection
from sers_core.potential_response_types import PotentialResponseSettings
from sers_core.publication_export import FixedPageSpec
from sers_core.reviewed_a_publication import AFigureSelection
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import canonical_sha256
from tests.test_panel_potential_guided import C_SETTINGS, C_SOURCE
from tests.test_potential_response_reporting import _figure_spec
from tests.test_reviewed_a_publication import resolved_a_workflow


def _wait_for_worker(workflow) -> None:
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=120)
    assert not worker.is_alive(), workflow.status


def _a_selection(workflow, figure_id: str = "native_fit_residual"):
    result = workflow.result
    assert result is not None
    region = result.region_results[0]
    successful = tuple(fit for fit in region.fits if fit.success)
    assert successful
    selected = successful[:1] if figure_id == "native_fit_residual" else successful
    component_count = len(selected[0].components)
    assert component_count
    return AFigureSelection(
        figure_id=figure_id,
        region_id=region.region.region_id,
        model_id=f"{selected[0].model_family}/{component_count}",
        record_ids=tuple(fit.filepath for fit in selected),
        component_indices=tuple(range(component_count)),
    )


def _ready_a(tmp_path: Path, *, figure_id: str = "native_fit_residual"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    workflow = resolved_a_workflow(tmp_path)
    references = workflow.prepare_a_result_review()
    result_review = workflow.approve_a_result_review(
        reviewer="result-reviewer",
        reviewed_at="2026-09-21T00:00:00Z",
    )
    prepared = workflow.prepare_a_figure(
        _a_selection(workflow, figure_id),
        FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )
    return workflow, references, result_review, prepared


def _ready_nested_a(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed_root = tmp_path / "seed"
    seed_root.mkdir()
    seed = resolved_a_workflow(seed_root)
    original_source = Path(seed._state.source)
    intake = tmp_path / "outer-intake"
    spectra = intake / "experiment" / "Spot A"
    spectra.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(original_source, spectra)
    seed.close()

    workflow = SessionWorkflow()
    workflow.configure(str(intake), 2200.0, 2280.0, "endpoint")
    workflow.discover()
    candidate = min(
        workflow.draft.candidates.candidates,
        key=lambda item: abs(item.center_cm1 - 2240.0),
    )
    workflow.select_candidates((candidate.candidate_id,))
    workflow.assess()
    card, = build_staged_decision_cards(workflow.draft)
    workflow.decide(
        card.region_id,
        card.recommendation or card.eligible_choices[0],
    )
    workflow.run_final()
    references = workflow.prepare_a_result_review()
    result_review = workflow.approve_a_result_review()
    prepared = workflow.prepare_a_figure(
        _a_selection(workflow),
        FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )
    return workflow, references, result_review, prepared, intake


def _prepare_c_on(workflow, tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "intake"
    spectra = source / "experiment" / "Spot A"
    spectra.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(C_SOURCE, spectra)
    settings_path = tmp_path / "ancillary" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_bytes(C_SETTINGS.read_bytes())

    workflow.configure_potential_response(
        str(source),
        settings=settings_path,
    )
    workflow.load_potential_response_records()
    workflow.select_potential_response_experiment("")
    review = workflow.review_potential_response()
    settings = workflow.potential_settings
    assert settings is not None
    settings_payload = settings.to_dict()
    settings_payload["review_input_sha256"] = review["input_sha256"]
    workflow.apply_reviewed_potential_response_settings(
        PotentialResponseSettings.from_dict(settings_payload)
    )
    workflow.approve_potential_response()
    result = workflow.run_potential_response_for_review()
    result_review = workflow.approve_potential_result_review(
        reviewer="result-reviewer",
        reviewed_at="2026-09-21T00:00:00Z",
    )

    payload = result.to_payload()
    selected = None
    for group in payload["groups"]:
        for model_id, model in group["models"].items():
            if model["records"]:
                selected = PotentialFigureSelection(
                    "native_fit_residual",
                    group["group_id"],
                    model_id,
                    model["records"][0]["record_id"],
                )
                break
        if selected is not None:
            break
    assert selected is not None
    prepared = workflow.prepare_potential_figure(
        selected,
        _figure_spec(180.0, 180.0),
    )
    return {
        "workflow": workflow,
        "source": source,
        "settings_path": settings_path,
        "result": result,
        "result_review": result_review,
        "prepared": prepared,
        "selection": selected,
    }


def _ready_c(tmp_path: Path):
    return _prepare_c_on(SessionWorkflow(), tmp_path)


def _replace_with_directory_alias(directory: Path) -> Path:
    moved = directory.with_name(directory.name + "-moved")
    directory.rename(moved)
    if os.name == "nt":
        completed = subprocess.run(
            [
                os.environ.get("COMSPEC", "cmd.exe"),
                "/c",
                "mklink",
                "/J",
                str(directory),
                str(moved),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, (
            completed.stderr or completed.stdout or "junction creation failed"
        )
    else:
        directory.symlink_to(moved, target_is_directory=True)
    assert directory.exists()
    return moved


def test_reviewed_a_happy_path_saves_exact_prepared_bytes_without_rendering(
    tmp_path, monkeypatch,
):
    workflow, references, result_review, prepared = _ready_a(tmp_path)
    data = workflow.a_prepared_data
    assert data is not None
    destination = tmp_path / "reviewed-a"

    approval = workflow.approve_a_figure_review(
        destination,
        reviewer="figure-reviewer",
        reviewed_at="2026-09-21T00:01:00Z",
    )
    assert set(approval.to_dict()) == {
        "schema_version",
        "domain",
        "result_sha256",
        "evidence_sha256",
        "result_review_sha256",
        "prepared_sha256",
        "data_sha256",
        "destination",
        "reviewer",
        "reviewed_at",
    }
    assert approval.domain == "A"
    assert approval.result_sha256 == references.result_ref.sha256
    assert approval.evidence_sha256 == references.evidence_ref.sha256
    assert approval.result_review_sha256 == canonical_sha256(
        result_review.to_dict()
    )
    assert approval.prepared_sha256 == prepared.prepared_sha256
    assert approval.data_sha256 == data.csv_sha256
    monkeypatch.setattr(
        reviewed_a_publication,
        "_render_figure",
        lambda *_args, **_kwargs: pytest.fail("reviewed save must not render"),
    )

    manifest_path = workflow.export_reviewed_a_package(destination)

    assert manifest_path == destination / "manifest.json"
    assert workflow.a_reviewed_export == manifest_path
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["receipt"] == approval.to_dict()
    assert (destination / "figure.pdf").read_bytes() == prepared.asset("pdf")
    assert (destination / "figure.png").read_bytes() == prepared.asset("png")
    assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes


def test_reviewed_c_happy_path_saves_exact_prepared_bytes_without_science(
    tmp_path, monkeypatch,
):
    ready = _ready_c(tmp_path)
    workflow = ready["workflow"]
    prepared = ready["prepared"]
    result_review = ready["result_review"]
    data = workflow.potential_prepared_data
    assert data is not None
    destination = tmp_path / "reviewed-c"

    approval = workflow.approve_potential_figure_review(
        destination,
        reviewer="figure-reviewer",
        reviewed_at="2026-09-21T00:01:00Z",
    )
    assert approval.domain == "C"
    assert approval.result_review_sha256 == canonical_sha256(
        result_review.to_dict()
    )
    assert approval.prepared_sha256 == prepared.prepared_sha256
    assert approval.data_sha256 == data.csv_sha256
    monkeypatch.setattr(
        potential_reporting,
        "build_selected_potential_response_figure",
        lambda *_args, **_kwargs: pytest.fail("reviewed save must not render"),
    )
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: pytest.fail("reviewed save must not fit"),
    )

    manifest_path = workflow.export_reviewed_potential_package(destination)

    assert manifest_path == destination / "manifest.json"
    assert workflow.potential_reviewed_export == manifest_path
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["receipt"] == approval.to_dict()
    assert (destination / "figure.pdf").read_bytes() == prepared.asset("pdf")
    assert (destination / "figure.png").read_bytes() == prepared.asset("png")
    assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes


def test_reviewed_exports_require_exact_live_approval_and_reject_replay(
    tmp_path,
):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    approved = tmp_path / "a" / "approved"
    wrong = tmp_path / "a" / "wrong"

    with pytest.raises(ValueError, match="figure approval"):
        workflow.export_reviewed_a_package(approved)

    workflow.approve_a_figure_review(approved)
    copied_state = copy(workflow._published)
    copied_authority = workflow._a_figure_authority
    with pytest.raises(ValueError, match="approved destination"):
        workflow.export_reviewed_a_package(wrong)

    workflow.clear_a_figure_review()
    workflow._published = copied_state
    workflow._a_figure_authority = copied_authority
    with pytest.raises(ValueError, match="live figure approval"):
        workflow.export_reviewed_a_package(approved)

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    c_approved = tmp_path / "c" / "approved"
    c_wrong = tmp_path / "c" / "wrong"
    with pytest.raises(ValueError, match="figure approval"):
        c_workflow.export_reviewed_potential_package(c_approved)

    c_workflow.approve_potential_figure_review(c_approved)
    copied_state = copy(c_workflow._published)
    copied_authority = c_workflow._potential_figure_authority
    with pytest.raises(ValueError, match="approved destination"):
        c_workflow.export_reviewed_potential_package(c_wrong)

    c_workflow.clear_potential_figure_review()
    c_workflow._published = copied_state
    c_workflow._potential_figure_authority = copied_authority
    with pytest.raises(ValueError, match="live figure approval"):
        c_workflow.export_reviewed_potential_package(c_approved)


def test_incomplete_c_source_coverage_reaches_producer_coverage_gate(
    tmp_path,
):
    ready = _ready_c(tmp_path)
    workflow = ready["workflow"]
    state = workflow._state
    review = state.potential_review
    assert isinstance(review, dict)
    source_review = review["source_review"]
    assert isinstance(source_review, dict)
    review_rows = source_review["records"]
    assert isinstance(review_rows, list)
    assert len(review_rows) > 1
    review_rows.pop()

    identity = workflow._potential_approval_identity()
    assert identity is not None
    state.potential_approval_identity = identity
    state.potential_result_approval_identity = identity
    result_review = state.potential_result_review
    assert result_review is not None
    state.potential_result_review = replace(
        result_review,
        pre_run_approval_identity=identity,
    )

    with pytest.raises(
        ValueError,
        match="producer source coverage differs",
    ):
        workflow.approve_potential_figure_review(tmp_path / "reviewed")

    assert workflow.potential_result is None
    assert workflow.potential_result_review is None
    assert workflow.potential_figure_review is None


def test_a_result_ledger_cannot_omit_retained_unselected_input(tmp_path):
    workflow, _refs, _review, _prepared = _ready_a(tmp_path)
    retained = workflow.native_admission
    assert retained is not None
    source = Path(workflow.result.raw_records[0].filepath)
    unselected = source.parent / "unselected_+0.6V.asc"
    unselected.write_bytes(source.read_bytes())
    extra_record = load_spectral_record(str(unselected))
    workflow._state.native_admission = replace(
        retained,
        discovered=(*retained.discovered, str(unselected)),
        loaded=(*retained.loaded, AdmissionEntry(str(unselected), extra_record)),
    )
    assert str(unselected) not in workflow.result.input_admission.selected_record_ids

    with pytest.raises(ValueError, match="retained intake"):
        workflow.prepare_a_result_review()

    assert workflow.result is None
    assert workflow.a_result_references is None
    assert workflow.a_result_review is None
    assert workflow.a_figure_review is None


def test_configuration_does_not_walk_or_inspect_unrelated_source_files(
    tmp_path, monkeypatch,
):
    source = tmp_path / "intake"
    source.mkdir(parents=True)
    unrelated = source / "unrelated.bin"
    unrelated.write_bytes(b"not a spectrum")
    original_lstat = Path.lstat

    def guarded_lstat(path, *args, **kwargs):
        if path == unrelated:
            pytest.fail("configuration inspected an unrelated source-tree file")
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", guarded_lstat)
    monkeypatch.setattr(
        "sers_core.session_workflow.os.walk",
        lambda *_args, **_kwargs: pytest.fail(
            "configuration walked the source tree"
        ),
    )
    workflow = SessionWorkflow()

    workflow.configure_potential_response(str(source))

    admission = workflow._state.potential_source_admission
    assert admission is not None
    assert admission.scope_entries is not None
    assert tuple(entry.path for entry in admission.scope_entries) == (
        source.resolve(),
    )


def test_result_and_figure_approvals_require_the_idle_owner_thread(tmp_path):
    a_workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    c_workflow = _ready_c(tmp_path / "c")["workflow"]
    cases = (
        (
            a_workflow,
            lambda: a_workflow.approve_a_figure_review(
                tmp_path / "a" / "reviewed"
            ),
            lambda: a_workflow.approve_a_result_review(),
        ),
        (
            c_workflow,
            lambda: c_workflow.approve_potential_figure_review(
                tmp_path / "c" / "reviewed"
            ),
            lambda: c_workflow.approve_potential_result_review(),
        ),
    )

    for workflow, figure_approval, result_approval in cases:
        private_errors = []

        def private_attempt():
            try:
                figure_approval()
            except Exception as error:
                private_errors.append(error)

        workflow.start(private_attempt, "Private figure approval")
        _wait_for_worker(workflow)
        assert workflow.poll()
        assert len(private_errors) == 1
        assert "published idle state" in str(private_errors[0])

        foreign_errors = []

        def foreign_attempt():
            try:
                result_approval()
            except Exception as error:
                foreign_errors.append(error)

        thread = Thread(target=foreign_attempt)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(foreign_errors) == 1
        assert "owner thread" in str(foreign_errors[0])


def test_raw_and_ancillary_mutations_retire_only_the_affected_domain(
    tmp_path,
):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    preserved_c = object()
    workflow._state.potential_result_review = preserved_c
    destination = tmp_path / "a" / "reviewed"
    workflow.approve_a_figure_review(destination)
    result = workflow.result
    assert result is not None
    source = Path(result.raw_records[0].filepath)
    source.write_bytes(source.read_bytes() + b"\nchanged")

    with pytest.raises(ValueError, match="raw source changed"):
        workflow.export_reviewed_a_package(destination)

    assert workflow.result is None
    assert workflow.a_result_references is None
    assert workflow.a_result_review is None
    assert workflow.a_figure_review is None
    assert workflow.potential_result_review is preserved_c

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    preserved_a = object()
    c_workflow._state.a_result_review = preserved_a
    c_destination = tmp_path / "c" / "reviewed"
    c_workflow.approve_potential_figure_review(c_destination)
    settings_path = ready["settings_path"]
    settings_path.write_bytes(settings_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="ancillary file changed"):
        c_workflow.export_reviewed_potential_package(c_destination)

    assert c_workflow.potential_result is None
    assert c_workflow.potential_result_references is None
    assert c_workflow.potential_result_review is None
    assert c_workflow.potential_figure_review is None
    assert c_workflow.a_result_review is preserved_a


def test_parent_directory_aliases_retire_a_c_and_ancillary_evidence(tmp_path):
    (
        workflow,
        _references,
        _review,
        _prepared,
        intake,
    ) = _ready_nested_a(tmp_path / "a")
    destination = tmp_path / "a" / "reviewed"
    workflow.approve_a_figure_review(destination)
    result = workflow.result
    assert result is not None
    source_parent = Path(result.raw_records[0].filepath).parent
    assert source_parent.is_relative_to(intake)
    assert source_parent != intake
    _replace_with_directory_alias(source_parent)

    with pytest.raises(ValueError, match="scope|ancestry|alias|changed"):
        workflow.export_reviewed_a_package(destination)
    assert workflow.result is None

    ready = _ready_c(tmp_path / "c-source")
    c_workflow = ready["workflow"]
    destination = tmp_path / "c-source" / "reviewed"
    c_workflow.approve_potential_figure_review(destination)
    review = c_workflow.potential_review
    assert review is not None
    source_row = review["source_review"]["records"][0]
    source_parent = Path(source_row["source_id"]).parent
    assert source_parent.is_relative_to(ready["source"])
    assert source_parent != ready["source"]
    _replace_with_directory_alias(source_parent)

    with pytest.raises(ValueError, match="scope|ancestry|alias|changed"):
        c_workflow.export_reviewed_potential_package(destination)
    assert c_workflow.potential_result is None

    ancillary_ready = _ready_c(tmp_path / "c-ancillary")
    ancillary_workflow = ancillary_ready["workflow"]
    destination = tmp_path / "c-ancillary" / "reviewed"
    ancillary_workflow.approve_potential_figure_review(destination)
    _replace_with_directory_alias(ancillary_ready["settings_path"].parent)

    with pytest.raises(ValueError, match="scope|ancestry|alias|changed"):
        ancillary_workflow.export_reviewed_potential_package(destination)
    assert ancillary_workflow.potential_result is None


def test_a_geometry_reprepare_reuses_rows_and_only_retires_final_approval(
    tmp_path, monkeypatch,
):
    workflow, references, result_review, first = _ready_a(
        tmp_path,
        figure_id="area_fwhm",
    )
    first_data = workflow.a_prepared_data
    assert first_data is not None
    workflow.approve_a_figure_review(tmp_path / "first-reviewed")
    monkeypatch.setattr(
        reviewed_a_publication,
        "publication_quantities",
        lambda *_args: pytest.fail("geometry-only preparation must reuse rows"),
    )

    second = workflow.prepare_a_figure(
        first.selection,
        FixedPageSpec(85.0, 110.0, formats=("pdf", "png")),
    )

    assert second.rows is first.rows
    assert workflow.a_prepared_data is not None
    assert workflow.a_prepared_data.csv_bytes == first_data.csv_bytes
    assert workflow.a_result_references == references
    assert workflow.a_result_review is result_review
    assert workflow.a_figure_review is None
    assert workflow.a_reviewed_export is None


def test_cross_domain_configuration_preserves_all_unaffected_reviewed_state(
    tmp_path,
):
    workflow, a_refs, a_review, a_prepared = _ready_a(tmp_path / "a")
    a_destination = tmp_path / "a" / "reviewed"
    a_final = workflow.approve_a_figure_review(a_destination)
    a_data = workflow.a_prepared_data

    c_ready = _prepare_c_on(workflow, tmp_path / "c")

    assert workflow.a_result_references == a_refs
    assert workflow.a_result_review is a_review
    assert workflow.a_prepared_figure is a_prepared
    assert workflow.a_prepared_data is a_data
    assert workflow.a_figure_review is a_final

    c_review = c_ready["result_review"]
    c_prepared = c_ready["prepared"]
    c_data = workflow.potential_prepared_data
    c_final = workflow.approve_potential_figure_review(
        tmp_path / "c" / "reviewed"
    )
    staged_source = tmp_path / "new-staged.asc"
    np.savetxt(
        staged_source,
        np.c_[np.linspace(2160.0, 2320.0, 8), np.ones(8)],
    )

    workflow.configure(str(staged_source), 2200.0, 2280.0)

    assert workflow.potential_result_review is c_review
    assert workflow.potential_prepared_figure is c_prepared
    assert workflow.potential_prepared_data is c_data
    assert workflow.potential_figure_review is c_final


def test_commit_time_source_mutation_blocks_both_domains_atomically(
    tmp_path, monkeypatch,
):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    destination = tmp_path / "a" / "reviewed"
    workflow.approve_a_figure_review(destination)
    source = Path(workflow.result.raw_records[0].filepath)
    original_writer = reviewed_a_publication.save_reviewed_a_package

    def mutate_a(*args, **kwargs):
        actual_before_commit = kwargs["before_commit"]

        def before_commit():
            source.write_bytes(source.read_bytes() + b"\ncommit race")
            actual_before_commit()

        return original_writer(
            *args,
            **{**kwargs, "before_commit": before_commit},
        )

    monkeypatch.setattr(
        reviewed_a_publication,
        "save_reviewed_a_package",
        mutate_a,
    )
    with pytest.raises(ValueError, match="raw source changed"):
        workflow.export_reviewed_a_package(destination)
    assert not destination.exists()
    assert workflow.result is None

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    destination = tmp_path / "c" / "reviewed"
    c_workflow.approve_potential_figure_review(destination)
    review = c_workflow.potential_review
    assert review is not None
    source = Path(review["source_review"]["records"][0]["source_id"])
    original_writer = potential_reporting.save_reviewed_potential_response_package

    def mutate_c(*args, **kwargs):
        actual_before_commit = kwargs["before_commit"]

        def before_commit():
            source.write_bytes(source.read_bytes() + b"\ncommit race")
            actual_before_commit()

        return original_writer(
            *args,
            **{**kwargs, "before_commit": before_commit},
        )

    monkeypatch.setattr(
        potential_reporting,
        "save_reviewed_potential_response_package",
        mutate_c,
    )
    with pytest.raises(ValueError, match="source changed|scope"):
        c_workflow.export_reviewed_potential_package(destination)
    assert not destination.exists()
    assert c_workflow.potential_result is None


def test_reviewed_save_cancellation_before_and_after_commit_is_poll_only(
    tmp_path, monkeypatch,
):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    original_writer = reviewed_a_publication.save_reviewed_a_package
    destination = tmp_path / "a" / "cancel-before"
    workflow.approve_a_figure_review(destination)
    entered, release = Event(), Event()

    def before_writer(*args, **kwargs):
        actual_before_commit = kwargs["before_commit"]

        def blocked_before_commit():
            entered.set()
            assert release.wait(10)
            actual_before_commit()

        return original_writer(
            *args,
            **{**kwargs, "before_commit": blocked_before_commit},
        )

    monkeypatch.setattr(
        reviewed_a_publication,
        "save_reviewed_a_package",
        before_writer,
    )
    workflow.start(
        lambda: workflow.export_reviewed_a_package(destination),
        "Save reviewed A before cancellation",
    )
    assert entered.wait(30)
    assert workflow.a_reviewed_export is None
    workflow.cancel()
    release.set()
    _wait_for_worker(workflow)
    assert workflow.a_reviewed_export is None
    assert workflow.poll()
    assert workflow.error is None
    assert workflow.a_reviewed_export is None
    assert not destination.exists()

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    destination = tmp_path / "c" / "cancel-after"
    c_workflow.approve_potential_figure_review(destination)
    original_writer = potential_reporting.save_reviewed_potential_response_package
    committed, finish = Event(), Event()

    def after_writer(*args, **kwargs):
        manifest = original_writer(*args, **kwargs)
        committed.set()
        assert finish.wait(10)
        return manifest

    monkeypatch.setattr(
        potential_reporting,
        "save_reviewed_potential_response_package",
        after_writer,
    )
    c_workflow.start(
        lambda: c_workflow.export_reviewed_potential_package(destination),
        "Save reviewed C after commit",
    )
    assert committed.wait(60)
    assert destination.exists()
    assert c_workflow.potential_reviewed_export is None
    c_workflow.cancel()
    finish.set()
    _wait_for_worker(c_workflow)
    assert c_workflow.potential_reviewed_export is None
    assert c_workflow.poll()
    assert c_workflow.error is None
    assert (
        c_workflow.potential_reviewed_export
        == destination / "manifest.json"
    )


def test_confirmed_invalidations_survive_completion_then_cancel_before_poll(
    tmp_path,
):
    a_workflow, _refs, _review, _prepared = _ready_a(tmp_path / "first-a")
    _prepare_c_on(a_workflow, tmp_path / "first-c")
    preserved_c = a_workflow.potential_result
    assert preserved_c is not None

    a_workflow.start(a_workflow._invalidate_a_evidence, "Invalidate A")
    _wait_for_worker(a_workflow)
    a_workflow.cancel()
    assert a_workflow.poll()

    assert a_workflow.result is None
    assert a_workflow.a_result_review is None
    assert a_workflow.a_figure_review is None
    assert a_workflow.potential_result is preserved_c

    c_workflow, _refs, _review, _prepared = _ready_a(tmp_path / "second-a")
    _prepare_c_on(c_workflow, tmp_path / "second-c")
    preserved_a = c_workflow.result
    assert preserved_a is not None

    c_workflow.start(
        c_workflow._invalidate_potential_evidence,
        "Invalidate C",
    )
    _wait_for_worker(c_workflow)
    c_workflow.cancel()
    assert c_workflow.poll()

    assert c_workflow.potential_result is None
    assert c_workflow.potential_result_review is None
    assert c_workflow.potential_figure_review is None
    assert c_workflow.result is preserved_a


def test_committed_exports_recheck_and_retire_stale_opposite_domain(
    tmp_path, monkeypatch,
):
    workflow, _refs, _review, _prepared = _ready_a(tmp_path / "a-first")
    c_ready = _prepare_c_on(workflow, tmp_path / "c-first")
    a_destination = tmp_path / "a-first" / "reviewed"
    c_destination = tmp_path / "c-first" / "reviewed"
    workflow.approve_a_figure_review(a_destination)
    workflow.approve_potential_figure_review(c_destination)
    a_result = workflow.result
    c_review = workflow.potential_review
    assert a_result is not None
    assert c_review is not None
    c_source = Path(c_review["source_review"]["records"][0]["source_id"])
    original_a_writer = reviewed_a_publication.save_reviewed_a_package
    committed, finish = Event(), Event()

    def hold_a_after_commit(*args, **kwargs):
        manifest = original_a_writer(*args, **kwargs)
        committed.set()
        assert finish.wait(10)
        return manifest

    monkeypatch.setattr(
        reviewed_a_publication,
        "save_reviewed_a_package",
        hold_a_after_commit,
    )
    workflow.start(
        lambda: workflow.export_reviewed_a_package(a_destination),
        "Commit A while C changes",
    )
    assert committed.wait(60)
    c_source.write_bytes(c_source.read_bytes() + b"\nlate C mutation")
    finish.set()
    _wait_for_worker(workflow)
    assert workflow.poll()

    assert workflow.a_reviewed_export == a_destination / "manifest.json"
    assert workflow.result is a_result
    assert workflow.potential_result is None
    assert workflow.potential_result_review is None
    assert workflow.potential_figure_review is None
    assert c_ready["result"] is not None

    second, _refs, _review, _prepared = _ready_a(tmp_path / "a-second")
    _prepare_c_on(second, tmp_path / "c-second")
    a_destination = tmp_path / "a-second" / "reviewed"
    c_destination = tmp_path / "c-second" / "reviewed"
    second.approve_a_figure_review(a_destination)
    second.approve_potential_figure_review(c_destination)
    c_result = second.potential_result
    a_source = Path(second.result.raw_records[0].filepath)
    assert c_result is not None
    original_c_writer = potential_reporting.save_reviewed_potential_response_package
    committed, finish = Event(), Event()

    def hold_c_after_commit(*args, **kwargs):
        manifest = original_c_writer(*args, **kwargs)
        committed.set()
        assert finish.wait(10)
        return manifest

    monkeypatch.setattr(
        potential_reporting,
        "save_reviewed_potential_response_package",
        hold_c_after_commit,
    )
    second.start(
        lambda: second.export_reviewed_potential_package(c_destination),
        "Commit C while A changes",
    )
    assert committed.wait(60)
    a_source.write_bytes(a_source.read_bytes() + b"\nlate A mutation")
    finish.set()
    _wait_for_worker(second)
    assert second.poll()

    assert (
        second.potential_reviewed_export
        == c_destination / "manifest.json"
    )
    assert second.potential_result is c_result
    assert second.result is None
    assert second.a_result_review is None
    assert second.a_figure_review is None


def test_generic_failure_after_commit_keeps_path_without_replacing_results(
    tmp_path,
):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    destination = tmp_path / "a" / "reviewed"
    workflow.approve_a_figure_review(destination)
    result = workflow.result

    def export_then_fail_a():
        workflow.export_reviewed_a_package(destination)
        raise RuntimeError("post-commit A failure")

    workflow.start(export_then_fail_a, "A post-commit failure")
    _wait_for_worker(workflow)
    assert destination.exists()
    assert workflow.a_reviewed_export is None
    assert workflow.poll()
    assert "post-commit A failure" in workflow.error
    assert workflow.a_reviewed_export == destination / "manifest.json"
    assert workflow.result is result

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    destination = tmp_path / "c" / "reviewed"
    c_workflow.approve_potential_figure_review(destination)
    result = c_workflow.potential_result

    def export_then_fail_c():
        c_workflow.export_reviewed_potential_package(destination)
        raise RuntimeError("post-commit C failure")

    c_workflow.start(export_then_fail_c, "C post-commit failure")
    _wait_for_worker(c_workflow)
    assert destination.exists()
    assert c_workflow.potential_reviewed_export is None
    assert c_workflow.poll()
    assert "post-commit C failure" in c_workflow.error
    assert (
        c_workflow.potential_reviewed_export
        == destination / "manifest.json"
    )
    assert c_workflow.potential_result is result


def test_worker_and_attachment_invalidations_are_combined(tmp_path):
    workflow, _references, _review, _prepared = _ready_a(tmp_path / "a")
    c_ready = _prepare_c_on(workflow, tmp_path / "c")
    workflow.approve_a_figure_review(tmp_path / "a" / "reviewed")
    workflow.approve_potential_figure_review(tmp_path / "c" / "reviewed")

    workflow.start(workflow._invalidate_a_evidence, "Invalidate A privately")
    _wait_for_worker(workflow)
    review = workflow.potential_review
    assert review is not None
    c_source = Path(review["source_review"]["records"][0]["source_id"])
    c_source.write_bytes(c_source.read_bytes() + b"\nlate C mutation")

    assert workflow.poll()
    assert workflow.result is None
    assert workflow.a_result_review is None
    assert workflow.a_figure_review is None
    assert workflow.potential_result is None
    assert workflow.potential_result_review is None
    assert workflow.potential_figure_review is None
    assert c_ready["result"] is not None


def test_reset_close_and_stale_generations_cannot_attach_reviewed_state(
    tmp_path, monkeypatch,
):
    workflow, _references, _review, prepared = _ready_a(tmp_path / "a")
    entered, release = Event(), Event()
    original_prepare = reviewed_a_publication.prepare_a_figure

    def blocked_a(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(
        reviewed_a_publication,
        "prepare_a_figure",
        blocked_a,
    )
    generation = workflow._generation
    workflow.start(
        lambda: workflow.prepare_a_figure(
            prepared.selection,
            FixedPageSpec(85.0, 110.0, formats=("pdf", "png")),
        ),
        "Prepare stale A",
    )
    assert entered.wait(30)
    workflow.reset()
    assert workflow._generation > generation
    release.set()
    _wait_for_worker(workflow)
    workflow.poll()
    assert workflow.result is None
    assert workflow.a_result_review is None
    assert workflow.a_prepared_figure is None
    assert workflow.a_figure_review is None

    ready = _ready_c(tmp_path / "c")
    c_workflow = ready["workflow"]
    entered, release = Event(), Event()
    original_prepare = (
        __import__(
            "sers_core.session_workflow",
            fromlist=["prepare_potential_response_figure"],
        ).prepare_potential_response_figure
    )

    def blocked_c(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(
        "sers_core.session_workflow.prepare_potential_response_figure",
        blocked_c,
    )
    c_workflow.start(
        lambda: c_workflow.prepare_potential_figure(
            ready["selection"],
            _figure_spec(85.0, 110.0),
        ),
        "Prepare stale C",
    )
    assert entered.wait(30)
    c_workflow.close()
    release.set()
    _wait_for_worker(c_workflow)
    c_workflow.poll()
    assert c_workflow.potential_result is None
    assert c_workflow.potential_result_review is None
    assert c_workflow.potential_prepared_figure is None
    assert c_workflow.potential_figure_review is None


def test_a_preparation_publishes_only_through_poll(tmp_path):
    workflow, references, result_review, prepared = _ready_a(tmp_path)
    old_data = workflow.a_prepared_data
    workflow.start(
        lambda: workflow.prepare_a_figure(
            prepared.selection,
            FixedPageSpec(85.0, 110.0, formats=("pdf", "png")),
        ),
        "Prepare A geometry",
    )
    _wait_for_worker(workflow)

    assert workflow.a_prepared_figure is prepared
    assert workflow.a_prepared_data is old_data
    assert workflow.a_result_references == references
    assert workflow.a_result_review is result_review

    assert workflow.poll()
    assert workflow.error is None
    assert workflow.a_prepared_figure is not prepared
    assert workflow.a_prepared_data is not old_data
    assert workflow.a_result_references == references
    assert workflow.a_result_review is result_review
