"""Comparison replay is source-free, no-replace, and hash-bound."""

import json
from dataclasses import replace

import pytest

from sers_core.multicohort_store import ComparisonStore, comparison_window_conflicts, load_comparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from test_multicohort_types import _cohort, _projection, _reference_row, _request_fixture


def _request():
    projection = _projection()
    entry = _cohort(member_paths=projection.source_record_ids)
    return ComparisonRequest("store-test", "profile", (entry,))


def test_roundtrip_without_raw_loading_or_fitting(tmp_path, monkeypatch) -> None:
    request = _request()
    destination = tmp_path / "comparison"
    store = ComparisonStore(destination, request)
    store.write_cohort(_projection())

    def forbidden(*args, **kwargs):
        raise AssertionError("Replay must not load or fit")

    monkeypatch.setattr("sers_core.pipeline.run_analysis", forbidden)
    monkeypatch.setattr("sers_core.io.load_spectral_data", forbidden)
    restored = load_comparison(destination)
    assert restored.request == request
    assert restored.cohorts[_projection().cohort_id] == _projection()
    assert restored.statuses[0].state == "resolved"


def test_existing_destination_and_published_item_refused(tmp_path) -> None:
    destination = tmp_path / "comparison"
    store = ComparisonStore(destination, _request())
    with pytest.raises(FileExistsError):
        ComparisonStore(destination, _request())
    store.write_cohort(_projection())
    with pytest.raises(ValueError, match="already published"):
        store.write_cohort(_projection())


@pytest.mark.parametrize("filename", ["display-arrays.npz", "analysis-summary.json"])
def test_flipped_asset_byte_rejected(tmp_path, filename) -> None:
    store = ComparisonStore(tmp_path / "comparison", _request())
    store.write_cohort(_projection())
    path = next(store.root.rglob(filename))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_comparison(store.root)


def test_nonfinite_projection_rejected_before_storage() -> None:
    with pytest.raises(ValueError, match="finite"):
        replace(_projection().regions[0].spots[0], shape_y=(float("nan"), 1, 2))


def test_request_tamper_rejected(tmp_path) -> None:
    store = ComparisonStore(tmp_path / "comparison", _request())
    index_path = store.root / "comparison.json"
    index = json.loads(index_path.read_bytes())
    index["request"]["comparison_id"] = "other"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="request hash"):
        load_comparison(store.root)


def test_unresolved_status_and_references_replay_in_request_order(tmp_path) -> None:
    request = _request_fixture()
    store = ComparisonStore(tmp_path / "comparison", request)
    row = _reference_row(owner_id=request.references[0].reference_id)
    store.write_references(row.owner_id, (row,))
    store.write_status(ItemStatus(request.cohorts[1].cohort_id, "cohort", "needs_analyst_decision",
                                 ("blocked",), "draft.json"), draft={"state": "draft"})
    result = load_comparison(store.root)
    assert result.references[row.owner_id] == (row,)
    assert [s.item_id for s in result.statuses] == [request.cohorts[1].cohort_id, row.owner_id]


def test_path_traversal_and_foreign_projection_rejected(tmp_path) -> None:
    store = ComparisonStore(tmp_path / "comparison", _request())
    store.write_cohort(replace(_projection(), molecule="other"))
    with pytest.raises(ValueError, match="identity"):
        load_comparison(store.root)


@pytest.mark.parametrize("same_window", [True, False])
def test_same_molecule_window_gate_survives_replay(tmp_path, same_window) -> None:
    first = _projection()
    bounds = first.regions[0].window_cm1
    second_region = replace(
        first.regions[0], region_id="other-local-region",
        window_cm1=bounds if same_window else (bounds[0], bounds[1] - 0.01),
    )
    second = replace(first, cohort_id="other-experiment", regions=(second_region,),
                     source_record_ids=("other1", "other2", "other3"))
    entries = tuple(_cohort(cohort_id=p.cohort_id, member_paths=p.source_record_ids) for p in (first, second))
    request = ComparisonRequest("window-gate", "profile", entries)
    store = ComparisonStore(tmp_path / "comparison", request)
    store.write_cohort(first)
    store.write_cohort(second)
    saved = load_comparison(store.root)
    expected = {} if same_window else {
        first.cohort_id: ("incompatible_region_windows",),
        second.cohort_id: ("incompatible_region_windows",),
    }
    assert saved.window_conflicts == expected
    assert comparison_window_conflicts(saved.cohorts) == expected
    assert saved.cohorts[second.cohort_id].regions[0].window_cm1 == second_region.window_cm1
    assert all(status.state == "resolved" for status in saved.statuses)


def test_window_gate_keeps_literal_molecules_independent() -> None:
    first = _projection()
    second = replace(first, cohort_id="other", molecule="AgBN EG",
                     regions=(replace(first.regions[0], window_cm1=(2201.0, 2249.0)),))
    assert comparison_window_conflicts({first.cohort_id: first, second.cohort_id: second}) == {}


def _shared_store(tmp_path):
    from sers_core import multicohort as batch
    from test_multicohort import _request, _synthetic_outcome
    from test_multicohort_summary import comparison_fixture
    entries = (comparison_fixture("first")[1], comparison_fixture("second")[1])
    request = _request(*entries)
    outcomes = [
        batch._capture_outcome(_synthetic_outcome(entry, bounds))
        for entry, bounds in zip(entries, ((2200, 2270), (2220, 2280)), strict=True)
    ]
    store = ComparisonStore(tmp_path / "new-root", request)
    for outcome in batch._freeze_windows(request, outcomes):
        batch._persist(store, outcome)
    return store


def test_intersection_audit_is_immutable_and_replays_without_inputs(tmp_path, monkeypatch):
    import operator
    store = _shared_store(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must use only published evidence")

    monkeypatch.setattr("sers_core.multicohort.capture_projection_inputs", forbidden)
    monkeypatch.setattr("sers_core.multicohort.run_analysis", forbidden)
    monkeypatch.setattr("sers_core.multicohort.load_spectral_record", forbidden)
    saved = load_comparison(store.root)
    assert saved.window_policy == "molecule_selected_region_intersection"
    audit = saved.comparison_windows["first"]
    assert audit["common_bounds_cm1"] == (2220, 2270)
    assert audit["contributors"] == ("first", "second")
    assert [item["regions"][0]["bounds_cm1"] for item in audit["original_windows"]] == [
        (2200, 2270), (2220, 2280),
    ]
    assert len(audit["input_sha256"]) == len(audit["projection_sha256"]) == 64
    pytest.raises(TypeError, operator.setitem, audit, "common_bounds_cm1", (2200, 2280))
    pytest.raises(TypeError, operator.setitem, audit["original_windows"][0], "input_sha256", "a" * 64)


@pytest.mark.parametrize("rehash", [False, True])
def test_comparison_window_audit_tamper_rejected(tmp_path, rehash):
    from hashlib import sha256
    store = _shared_store(tmp_path)
    path = next(store.root.rglob("comparison-window.json"))
    payload = json.loads(path.read_bytes())
    payload["common_bounds_cm1"][0] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    if rehash:
        index_path = store.root / "comparison.json"
        index = json.loads(index_path.read_bytes())
        relative = path.relative_to(store.root).as_posix()
        for item in index["items"]:
            if relative in item["assets"]:
                item["assets"][relative] = sha256(path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="intersection mismatch" if rehash else "hash mismatch"):
        load_comparison(store.root)


def test_old_store_keeps_old_policy_without_shared_window_claim(tmp_path):
    store = ComparisonStore(tmp_path / "old", _request())
    store.write_cohort(_projection())
    saved = load_comparison(store.root)
    assert saved.window_policy == "cohort_selected_region"
    assert saved.comparison_windows == {}
    assert saved.cohorts[_projection().cohort_id] == _projection()


def _reference_audit_outcomes():
    from sers_core import multicohort as batch
    from sers_core.io import AdmissionEntry, AdmissionResult
    from sers_core.multicohort_types import ReferenceEntry
    from sers_core.reference_records import reference_rows
    from test_multicohort import _request, _synthetic_outcome
    from test_multicohort_summary import _resolved_comparison_plan, comparison_fixture

    _, cohort = comparison_fixture("applied")
    source, _ = comparison_fixture("reference", (2230, 2250))
    # The first admitted record has no projected fit row. Its bound identity
    # must still be checked, not inferred from the successful reference row.
    source.records[0].metadata.update(is_voltage_applied=False, voltage_kind="ocv")
    source.records = source.raw_records = source.source_records = (source.records[0], source.records[-1])
    source.region_results[0].fits = (source.region_results[0].fits[-1],)
    paths = tuple(record.filepath for record in source.records)
    source.plan = _resolved_comparison_plan((source.region_results[0].region,), paths)
    entry = ReferenceEntry("reference", cohort.molecule, "Ag", cohort.date, "reference", paths, ("ocv", "ocv"))
    reference = batch.ItemOutcome(
        ItemStatus(entry.reference_id, "reference", "resolved"),
        references=reference_rows(source, "region", owner_id=entry.reference_id),
        admission=batch._ledger(AdmissionResult(
            paths, tuple(AdmissionEntry(record.filepath, record) for record in source.records), (),
        )),
        result=source,
    )
    request = _request(cohort, references=(entry,))
    outcomes = batch._freeze_windows(request, [
        batch._capture_outcome(_synthetic_outcome(cohort)), batch._capture_outcome(reference),
    ])
    return request, outcomes


def test_reference_audit_binds_admitted_records_without_rows_source_free(tmp_path, monkeypatch):
    from sers_core import multicohort as batch
    request, outcomes = _reference_audit_outcomes()
    store = ComparisonStore(tmp_path / "reference-evidence", request)
    for outcome in outcomes:
        batch._persist(store, outcome)

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not recover source evidence by reading or fitting")

    monkeypatch.setattr("sers_core.io.load_spectral_record", forbidden)
    monkeypatch.setattr("sers_core.multicohort.run_item", forbidden)
    monkeypatch.setattr("sers_core.multicohort.capture_projection_inputs", forbidden)
    saved = load_comparison(store.root)
    original = saved.comparison_windows["reference"]["original_windows"][1]
    assert len(original["source_bindings"]) == 2
    assert len(saved.references["reference"]) == 1
    assert saved.references["reference"][0].potential_v is None
    plan_path = next((store.root / "references").rglob("analysis-plan.json"))
    assert json.loads(plan_path.read_bytes())["content_sha256"] == original["plan_sha256"]
    bindings = json.loads(next((store.root / "references").rglob("source-bindings.json")).read_bytes())
    assert bindings == [[row["record_id"], row["raw_sha256"]] for row in original["source_bindings"]]


@pytest.mark.parametrize("change", ["raw", "record", "unprojected_raw", "omit_unprojected", "duplicate", "plan"])
def test_reference_audit_rejects_false_source_or_plan_identity(tmp_path, change):
    from sers_core import multicohort as batch
    request, outcomes = _reference_audit_outcomes()
    store = ComparisonStore(tmp_path / "false-reference", request)
    for outcome in outcomes:
        audit = json.loads(json.dumps(outcome.comparison_window))
        original = audit["original_windows"][1]
        if change in {"raw", "unprojected_raw"}:
            original["source_bindings"][0 if change == "unprojected_raw" else 1]["raw_sha256"] = "f" * 64
        elif change == "record":
            original["source_bindings"][1]["record_id"] = "unadmitted.asc"
        elif change == "omit_unprojected":
            original["source_bindings"].pop(0)
        elif change == "duplicate":
            original["source_bindings"].append(original["source_bindings"][0])
        else:
            original["plan_sha256"] = "f" * 64
        batch._persist(store, replace(outcome, comparison_window=audit))
    with pytest.raises(ValueError, match="source or plan identity mismatch"):
        load_comparison(store.root)


@pytest.mark.parametrize("change", ["row_raw", "row_record", "admitted_raw", "admitted_record", "admitted_missing"])
def test_reference_projection_and_admission_must_match_saved_sources(tmp_path, change):
    from sers_core import multicohort as batch
    from sers_core.multicohort_store import comparison_item_sha256
    request, outcomes = _reference_audit_outcomes()
    store = ComparisonStore(tmp_path / "false-evidence", request)
    for outcome in outcomes:
        if outcome.status.item_id == "reference":
            if change.startswith("row_"):
                row = outcome.references[0]
                row = replace(row, **({"raw_sha256": "f" * 64} if change == "row_raw"
                                      else {"record_id": "unadmitted.asc"}))
                assert outcome.comparison_window is not None
                audit = dict(outcome.comparison_window)
                audit["projection_sha256"] = comparison_item_sha256(None, (row,))
                outcome = replace(outcome, references=(row,), comparison_window=audit)
            else:
                admission = json.loads(json.dumps(outcome.admission))
                if change == "admitted_missing":
                    admission["admitted"].pop(0)
                else:
                    field = "raw_sha256" if change == "admitted_raw" else "record_id"
                    admission["admitted"][0][field] = "f" * 64 if field == "raw_sha256" else "unadmitted.asc"
                outcome = replace(outcome, admission=admission)
        batch._persist(store, outcome)
    with pytest.raises(ValueError, match="reference source identity|differs from admitted records"):
        load_comparison(store.root)


@pytest.mark.parametrize("change", ["bounds", "region_id", "duplicate", "missing"])
def test_original_windows_must_match_actual_saved_plan(tmp_path, change):
    from sers_core import multicohort as batch
    request, outcomes = _reference_audit_outcomes()
    store = ComparisonStore(tmp_path / "false-original", request)
    for outcome in outcomes:
        audit = json.loads(json.dumps(outcome.comparison_window))
        regions = audit["original_windows"][0]["regions"]
        if change == "bounds":
            regions[0]["bounds_cm1"][0] = 2210  # Does not change the intersection.
        elif change == "region_id":
            regions[0]["region_id"] = "not-the-selected-region"
        elif change == "duplicate":
            regions.append(regions[0])
        else:
            regions.clear()
        batch._persist(store, replace(outcome, comparison_window=audit))
    with pytest.raises(ValueError, match="original regions differ from the saved resolved plan"):
        load_comparison(store.root)


@pytest.mark.parametrize("change", ["missing", "truncated", "content_hash", "draft"])
def test_audited_reference_requires_genuine_resolved_plan_evidence(tmp_path, change):
    from sers_core import multicohort as batch
    from sers_core.config import build_analysis_plan_draft
    request, outcomes = _reference_audit_outcomes()
    store = ComparisonStore(tmp_path / "false-plan", request)
    for outcome in outcomes:
        if outcome.status.item_id == "reference":
            plan = json.loads(json.dumps(outcome.plan))
            if change == "missing":
                plan = None
            elif change == "truncated":
                plan = {"selected_bounds_cm1": [2230, 2250]}
            elif change == "content_hash":
                plan["content_sha256"] = "f" * 64
            else:
                assert outcome.result is not None and outcome.result.plan is not None
                plan = batch.analysis_plan_to_dict(build_analysis_plan_draft(
                    lifecycle="needs_discovery", acquisition_profile=outcome.result.plan.acquisition_profile,
                ))
            outcome = replace(outcome, plan=plan)
        batch._persist(store, outcome)
    with pytest.raises(ValueError, match="saved plan|missing required field|content_sha256 mismatch"):
        load_comparison(store.root)


@pytest.mark.parametrize("change", [
    "foreign", "other_molecule", "state", "reason", "duplicate", "contributor", "omit", "pending", "missing_status",
])
def test_exclusions_must_match_terminal_nonparticipant_evidence(tmp_path, change):
    from sers_core import multicohort as batch
    from test_multicohort import _request, _synthetic_outcome
    from test_multicohort_summary import comparison_fixture
    _, applied = comparison_fixture("applied")
    _, unresolved = comparison_fixture("unresolved")
    _, other = comparison_fixture("other", molecule="AgBN EG")
    request = _request(applied, unresolved, other)
    originals = [
        batch._capture_outcome(_synthetic_outcome(applied)),
        batch.ItemOutcome(ItemStatus("unresolved", "cohort", "needs_analyst_decision", ("ambiguous",))),
        batch.ItemOutcome(ItemStatus("other", "cohort", "failed", ("failed",))),
    ]
    outcomes = batch._freeze_windows(request, originals)
    store = ComparisonStore(tmp_path / "false-exclusion", request)
    for outcome in outcomes:
        if outcome.status.item_id == "unresolved":
            if change == "missing_status":
                continue
            if change == "pending":
                outcome = replace(outcome, status=ItemStatus("unresolved", "cohort", "pending"))
        if outcome.comparison_window is not None:
            audit = json.loads(json.dumps(outcome.comparison_window))
            excluded = audit["excluded_items"]
            if change in {"foreign", "other_molecule", "contributor"}:
                excluded[0]["item_id"] = {"foreign": "unknown", "other_molecule": "other",
                                          "contributor": "applied"}[change]
            elif change == "state":
                excluded[0]["state"] = "failed"
            elif change == "reason":
                excluded[0]["reason"] = "no_selected_region"
            elif change == "duplicate":
                excluded.append(excluded[0])
            elif change == "omit":
                excluded.clear()
            outcome = replace(outcome, comparison_window=audit)
        batch._persist(store, outcome)
    with pytest.raises(ValueError, match="excluded items|terminal participant evidence"):
        load_comparison(store.root)


def test_empty_reference_exclusion_requires_bound_empty_admission(tmp_path):
    from sers_core import multicohort as batch
    from sers_core.multicohort_types import ReferenceEntry
    from test_multicohort import _request, _synthetic_outcome
    from test_multicohort_summary import comparison_fixture
    _, cohort = comparison_fixture()
    reference = ReferenceEntry("empty", cohort.molecule, "Ag", cohort.date, "empty", ("outside.asc",), ("none",))
    request = _request(cohort, references=(reference,))
    empty = batch.ItemOutcome(ItemStatus("empty", "reference", "resolved"), admission={
        "discovered_record_ids": ["outside.asc"], "admitted": [],
        "excluded": [{"record_id": "outside.asc", "reason": "window_not_covering_search_range"}],
    })
    outcomes = batch._freeze_windows(request, [batch._capture_outcome(_synthetic_outcome(cohort)), empty])
    for invalid in (False, True):
        store = ComparisonStore(tmp_path / str(invalid), request)
        for outcome in outcomes:
            if invalid and outcome.status.item_id == "empty":
                outcome = replace(outcome, admission={})
            batch._persist(store, outcome)
        if invalid:
            with pytest.raises(ValueError, match="missing its window audit"):
                load_comparison(store.root)
        else:
            saved = load_comparison(store.root)
            assert saved.references["empty"] == ()
            exclusion, = saved.comparison_windows[cohort.cohort_id]["excluded_items"]
            assert dict(exclusion) == {"item_id": "empty", "state": "resolved", "reason": "no_selected_region"}


def _in_cohort_audit_outcomes(member_indices=(4, 0), *, all_failed=False):
    from sers_core import multicohort as batch
    from sers_core.io import AdmissionEntry, AdmissionResult
    from sers_core.multicohort_store import comparison_item_sha256
    from sers_core.multicohort_summary import summarize_cohort
    from sers_core.multicohort_types import ReferenceEntry
    from sers_core.reference_records import reference_rows
    from test_multicohort import _request
    from test_multicohort_summary import comparison_fixture

    source, cohort = comparison_fixture("applied")
    for index in (0, 1):
        source.records[index].metadata.update(is_voltage_applied=False, voltage_kind="ocv")
        fit = source.region_results[0].fits[index]
        fit.is_voltage_applied = False
        fit.voltage_label = "OCV"
        fit.fit_strategy = "individual"
    source.region_results[0].fits[1].success = False
    if all_failed:
        source.region_results[0].fits[0].success = False
        source.region_results[0].fits[-1].success = False
    members = tuple(cohort.member_paths[index] for index in member_indices)
    entry = ReferenceEntry(
        "in-cohort", cohort.molecule, cohort.metal_folder_label, cohort.date,
        cohort.source_dir, members, ("ocv",) * len(members), cohort.cohort_id,
    )
    request = _request(cohort, references=(entry,))
    original = batch.ItemOutcome(
        ItemStatus(cohort.cohort_id, "cohort", "resolved"),
        summarize_cohort(source, cohort), reference_rows(source, "region", owner_id=cohort.cohort_id),
        admission=batch._ledger(AdmissionResult(
            cohort.member_paths, tuple(AdmissionEntry(record.filepath, record) for record in source.records), (),
        )),
        result=source,
    )
    parent, = batch._freeze_windows(request, [batch._capture_outcome(original)])
    rows = tuple(replace(row, owner_id=entry.reference_id) for row in parent.references if row.record_id in members)
    assert parent.comparison_window is not None
    audit = dict(parent.comparison_window, item_id=entry.reference_id,
                 projection_sha256=comparison_item_sha256(None, rows))
    child = batch.ItemOutcome(ItemStatus(entry.reference_id, "reference", "resolved"),
                              references=rows, comparison_window=audit)
    return request, parent, child


@pytest.mark.parametrize("members,all_failed,expected_ids", [
    ((4, 0), False, ("applied/0.asc", "applied/reference.asc")),
    ((4,), False, ("applied/reference.asc",)),
    ((1, 4), False, ("applied/reference.asc",)),
    ((1,), False, ()),
    ((4, 0), True, ()),
])
def test_in_cohort_reference_replays_filtered_parent_rows_source_free(
    tmp_path, monkeypatch, members, all_failed, expected_ids,
):
    from sers_core import multicohort as batch
    request, parent, child = _in_cohort_audit_outcomes(members, all_failed=all_failed)
    store = ComparisonStore(tmp_path / "valid", request)
    for outcome in (parent, child):
        batch._persist(store, outcome)

    def forbidden(*args, **kwargs):
        pytest.fail("In-cohort replay must use only saved parent evidence")

    for module, name in (
        ("sers_core.io", "load_spectral_record"),
        ("sers_core.pipeline", "run_analysis"),
        ("sers_core.pipeline", "run_analysis_on_records"),
        ("sers_core.multicohort", "run_item"),
        ("sers_core.multicohort", "capture_projection_inputs"),
    ):
        monkeypatch.setattr(f"{module}.{name}", forbidden)
    saved = load_comparison(store.root)
    assert saved.references["in-cohort"] == child.references
    assert tuple(row.record_id for row in saved.references["in-cohort"]) == expected_ids
    assert all(row.potential_v is None for row in saved.references["in-cohort"])
    assert saved.comparison_windows["in-cohort"]["input_owner_id"] == "applied"


@pytest.mark.parametrize("change", [
    "raw", "foreign_record", "unrequested_parent_record", "kind", "region", "centre",
    "area", "curve", "missing", "duplicate", "order",
])
def test_in_cohort_reference_rejects_divergent_parent_rows(tmp_path, change):
    from sers_core import multicohort as batch
    from sers_core.multicohort_store import comparison_item_sha256
    from sers_core.multicohort_types import REFERENCE_LABELS
    request, parent, child = _in_cohort_audit_outcomes((4,) if change == "unrequested_parent_record" else (4, 0))
    valid = ComparisonStore(tmp_path / "valid", request)
    for outcome in (parent, child):
        batch._persist(valid, outcome)
    assert load_comparison(valid.root).references["in-cohort"] == child.references
    rows = child.references
    row = rows[0]
    if change == "missing":
        rows = rows[1:]
    elif change == "duplicate":
        rows = (*rows, row)
    elif change == "order":
        rows = tuple(reversed(rows))
    elif change == "unrequested_parent_record":
        rows = (replace(parent.references[0], owner_id="in-cohort"),)
    else:
        changes = {
            "raw": {"raw_sha256": "f" * 64},
            "foreign_record": {"record_id": "outside-request.asc"},
            "kind": {"kind": "none", "label": REFERENCE_LABELS["none"]},
            "region": {"region_id": "foreign-region"},
            "centre": {"centre_cm1": 2241.25},
            "area": {"a": 123.5},
            "curve": {"normalised_y": tuple(value * 0.5 for value in row.normalised_y)},
        }
        rows = (replace(row, **changes[change]), *rows[1:])
    assert child.comparison_window is not None
    audit = dict(child.comparison_window, projection_sha256=comparison_item_sha256(None, rows))
    invalid = ComparisonStore(tmp_path / "contradictory", request)
    for outcome in (parent, replace(child, references=rows, comparison_window=audit)):
        batch._persist(invalid, outcome)
    with pytest.raises(ValueError, match="differ from the requested parent reference rows"):
        load_comparison(invalid.root)


@pytest.mark.parametrize("change", ["absent", "failed", "unaudited", "unbound"])
def test_in_cohort_reference_requires_resolved_bound_parent(tmp_path, change):
    from sers_core import multicohort as batch
    request, parent, child = _in_cohort_audit_outcomes()
    store = ComparisonStore(tmp_path / "invalid-parent", request)
    if change == "failed":
        batch._persist(store, batch.ItemOutcome(ItemStatus("applied", "cohort", "failed", ("failed",))))
    elif change != "absent":
        batch._persist(store, replace(
            parent, comparison_window=None if change == "unaudited" else parent.comparison_window,
            descriptor_inputs=None if change == "unbound" else parent.descriptor_inputs,
        ))
    batch._persist(store, child)
    with pytest.raises(ValueError, match="bound parent evidence|saved plan and source evidence"):
        load_comparison(store.root)


@pytest.mark.parametrize("all_failed", [False, True])
@pytest.mark.parametrize("audited_parent", [False, True])
def test_in_cohort_reference_missing_audit_requires_unaudited_parent(
    tmp_path, all_failed, audited_parent,
):
    from sers_core import multicohort as batch
    request, parent, child = _in_cohort_audit_outcomes(all_failed=all_failed)
    store = ComparisonStore(tmp_path / "missing-child-audit", request)
    for outcome in (
        parent if audited_parent else replace(parent, comparison_window=None),
        replace(child, comparison_window=None),
    ):
        batch._persist(store, outcome)
    if audited_parent:
        with pytest.raises(ValueError, match="missing its parent-bound window audit"):
            load_comparison(store.root)
    else:
        saved = load_comparison(store.root)
        assert saved.references["in-cohort"] == child.references
        assert saved.comparison_windows == {}


def test_failed_in_cohort_reference_with_audited_parent_replays(tmp_path):
    from sers_core import multicohort as batch
    request, parent, _child = _in_cohort_audit_outcomes()
    store = ComparisonStore(tmp_path / "failed-child", request)
    batch._persist(store, parent)
    batch._persist(store, batch.ItemOutcome(
        ItemStatus("in-cohort", "reference", "failed", ("failed",)),
    ))
    saved = load_comparison(store.root)
    assert saved.statuses[-1].state == "failed"
    assert "in-cohort" not in saved.references
    assert tuple(saved.comparison_windows) == ("applied",)


def test_failed_in_cohort_reference_keeps_parent_terminal_state(tmp_path):
    from sers_core import multicohort as batch
    request, _parent, _child = _in_cohort_audit_outcomes()
    store = ComparisonStore(tmp_path / "failed", request)
    for status in (
        ItemStatus("applied", "cohort", "failed", ("failed",)),
        ItemStatus("in-cohort", "reference", "failed", ("failed",)),
    ):
        batch._persist(store, batch.ItemOutcome(status))
    saved = load_comparison(store.root)
    assert [(status.item_id, status.state) for status in saved.statuses] == [
        ("applied", "failed"), ("in-cohort", "failed"),
    ]
    assert saved.references == {} and saved.comparison_windows == {}
