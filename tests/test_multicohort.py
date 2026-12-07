"""Independent routing, fail-closed intake and immutable batch publication."""

from dataclasses import replace
import operator
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core import multicohort as batch
from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.io import AdmissionEntry, AdmissionResult
from sers_core.multicohort_types import ComparisonRequest, ItemStatus, ReferenceEntry
from sers_core.types import SpectralRecord
from test_multicohort_types import _cohort, _projection
from test_multicohort_summary import _resolved_comparison_plan, comparison_fixture
from sers_core.multicohort_summary import summarize_cohort
from sers_core.reference_records import reference_rows


def _config() -> AnalysisConfig:
    profile = built_in_acquisition_profile()
    return AnalysisConfig(".", profile, acquisition_profile_sha256(profile), "built_in", profile.profile_id)


def _request(*entries, **kwargs):
    return ComparisonRequest("test", _config().acquisition_profile.profile_id, entries, **kwargs)


def _automatic_entry(**kwargs):
    return _cohort(plan_source="automatic", plan_path=None, plan_sha256=None, **kwargs)


@pytest.mark.parametrize("cohorts,cpus,requested,expected", [
    (6, 24, 0, 4), (2, 24, 0, 2), (6, 2, 0, 2),
    (6, None, 0, 1), (1, 24, 0, 1), (6, 24, 1, 1),
    (2, 24, 8, 2), (6, 2, 4, 4),
])
def test_comparison_worker_count(cohorts, cpus, requested, expected, monkeypatch):
    monkeypatch.setattr(batch.os, "process_cpu_count", lambda: cpus)
    assert batch.comparison_worker_count(cohorts, requested) == expected


@pytest.mark.parametrize("cohorts,requested", [(0, 0), (2, -1), (2, 1.5), (2, True)])
def test_comparison_worker_count_rejects_invalid_limits(cohorts, requested):
    with pytest.raises(ValueError):
        batch.comparison_worker_count(cohorts, requested)


def _admission(paths):
    records = tuple(SpectralRecord(
        filepath=path, datetime=None, voltage=0, suffix=0, spot_folder="SPOTA1", spot_letter="A",
        wavenumbers=np.arange(10.0), intensities=np.ones(10),
        metadata={"is_voltage_applied": True, "voltage_kind": "applied"},
    ) for path in paths)
    return AdmissionResult(tuple(paths), tuple(AdmissionEntry(r.filepath, r) for r in records), ())


def _final(admission):
    return SimpleNamespace(plan=object(), draft=None, source_records=admission.records, region_results=())


def _synthetic_outcome(entry, bounds=(2200.0, 2280.0)):
    result, _ = comparison_fixture(entry.cohort_id, bounds, entry.molecule, entry.metal_folder_label)
    assert result.plan is not None
    return batch.ItemOutcome(
        ItemStatus(entry.cohort_id, "cohort", "resolved"), summarize_cohort(result, entry),
        reference_rows(result, "region", owner_id=entry.cohort_id),
        plan=batch.analysis_plan_to_dict(result.plan),
        admission=batch._ledger(AdmissionResult(
            entry.member_paths, tuple(AdmissionEntry(r.filepath, r) for r in result.source_records), (),
        )),
        result=result,
    )


def _synthetic_process_item(entry, request, config, cancelled):
    """Exercise the actual capsule boundary in a spawned worker, without fitting."""
    from unittest.mock import patch
    bounds = (2200.0, 2270.0) if entry.cohort_id == "first" else (2220.0, 2280.0)
    with patch.object(batch, "run_item", return_value=_synthetic_outcome(entry, bounds)):
        return batch._process_item(entry, request, config, cancelled)


@pytest.mark.parametrize("changes", [
    {"workers": 0}, {"auto_policy": "force"}, {"schema_version": 2}, {"c_window": "W_full"},
])
def test_invalid_request_rejected(changes):
    with pytest.raises(ValueError):
        _request(_automatic_entry(), **changes)


def test_membership_mismatch_never_calls_fitting(monkeypatch):
    entry = _automatic_entry()
    monkeypatch.setattr(batch, "iter_asc_filepaths", lambda source: ["extra.asc"])
    monkeypatch.setattr(batch, "parse_metadata", lambda *args: {"sam_compound": entry.molecule})
    monkeypatch.setattr(batch, "load_spectral_record", lambda *args: pytest.fail("Unexpected raw load"))
    outcome = batch.run_item(entry, _request(entry), _config())
    assert outcome.status.state == "membership_mismatch"
    assert "unexpected" in outcome.status.reasons[0]


@pytest.mark.parametrize("extra, mismatch", [
    (None, False), ("PhCN/new 0.1V.asc", True), ("PhCN/SPOT B/new 0.1V.asc", True),
])
def test_admission_scope_matches_intake_folders(tmp_path, monkeypatch, extra, mismatch):
    # Intake makes PhCN/OCV its own reference item; the PhCN cohort's admission
    # must not count those files as unexpected, yet still catch new own files.
    files = ["PhCN/SPOT A/phcn -0.1V.asc", "PhCN/SPOT A/phcn 0.1V.asc", "PhCN/OCV/phcn OCV 1.asc"]
    for name in files + ([extra] if extra else []):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    members = tuple(str(tmp_path / name) for name in files[:2])
    entry = _automatic_entry(source_dir=str(tmp_path / "PhCN"), member_paths=members)
    monkeypatch.setattr(batch, "parse_metadata", lambda *args: {"sam_compound": entry.molecule})
    monkeypatch.setattr(batch, "load_spectral_record", lambda path: SimpleNamespace(
        metadata={"date_dir": entry.date, "metal_group_path": entry.metal_folder_label}))
    if mismatch:
        with pytest.raises(batch.MembershipMismatch, match="unexpected"):
            batch._admit(entry, lambda: None)
    else:
        assert batch._admit(entry, lambda: None).discovered == tuple(sorted(members))


@pytest.mark.parametrize("decided", [False, True])
def test_decided_and_automatic_routing(tmp_path, monkeypatch, decided):
    entry = _automatic_entry(member_paths=_projection().source_record_ids)
    if decided:
        plan_path = tmp_path / "plan.json"
        plan_path.write_bytes(b"plan bytes")
        import hashlib
        entry = replace(entry, plan_source="decided_file", plan_path=str(plan_path),
                        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())
    admission = _admission(entry.member_paths)
    final = _final(admission)
    calls = []
    monkeypatch.setattr(batch, "_admit", lambda *args: admission)
    monkeypatch.setattr(batch, "iter_asc_filepaths", lambda *args: entry.member_paths)
    monkeypatch.setattr(batch, "load_analysis_plan", lambda *args: object())
    monkeypatch.setattr(batch, "config_from_plan", lambda *args: _config())
    monkeypatch.setattr(batch, "analysis_plan_to_dict", lambda *args: {"resolved": True})
    monkeypatch.setattr(batch, "summarize_cohort", lambda *args, **kwargs: _projection())

    def direct(records, config, plan, *, input_admission, **kwargs):
        assert records == list(admission.records)
        assert input_admission is admission
        calls.append("decided")
        return final

    def automatic(*args, **kwargs):
        calls.append("automatic")
        return final

    monkeypatch.setattr(batch, "run_analysis_on_records", direct)
    monkeypatch.setattr(batch, "_automatic", automatic)
    outcome = batch.run_item(entry, _request(entry, auto_policy="cli_auto_unambiguous"), _config())
    assert outcome.status.state == "resolved"
    assert outcome.result is final
    assert calls == ["decided" if decided else "automatic"]


def test_decided_cohort_keeps_reviewed_asc_members_in_mixed_folder(tmp_path, monkeypatch):
    import hashlib

    from sers_core.io import InputAdmissionError, load_spectral_data

    source = tmp_path / "20250911" / "Au" / "CPA"
    spot = source / "SPOT A1"
    spot.mkdir(parents=True)
    stem = "CPA EG 633nm 20mW 50Xlense 100um grating2 3sx10 cell 2200 -0_10V"
    asc = spot / f"{stem}_sig.asc"
    asc.write_text("2200 10\n2240 20\n2280 11\n", encoding="utf-8")
    sif = spot / f"{stem}.sif"
    sif.write_bytes(b"unpaired SIF must not be converted or fitted")
    original_bytes = {path: path.read_bytes() for path in (asc, sif)}
    intake = load_spectral_data(str(source), max_workers=1)
    assert [item.filepath for item in intake.skipped] == [str(sif)]
    with pytest.raises(InputAdmissionError):
        intake.require_complete()
    intake.require_complete(acknowledged=True)

    plan_path = tmp_path / "plan.json"
    plan_path.write_bytes(b"reviewed plan")
    entry = _cohort(
        molecule="CPA EG", date="20250911", source_dir=str(source),
        member_paths=tuple(record.filepath for record in intake.records),
        plan_path=str(plan_path), plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    )
    plan = object()
    monkeypatch.setattr(batch, "load_analysis_plan", lambda *_: plan)
    monkeypatch.setattr(batch, "config_from_plan", lambda *_: replace(_config(), base_dir=str(source)))
    monkeypatch.setattr(batch, "analysis_plan_to_dict", lambda *_: {"resolved": True})
    monkeypatch.setattr(batch, "summarize_cohort", lambda *args, **kwargs: _projection())
    calls = []

    def fit(records, config, decided_plan, *, input_admission, cancel_check, progress_callback):
        calls.append(tuple(record.filepath for record in records))
        assert decided_plan is plan
        assert config.base_dir == str(source)
        assert input_admission.discovered == (str(asc),)
        assert all(record is admitted for record, admitted in zip(records, input_admission.records))
        assert not input_admission.skipped
        cancel_check()
        progress_callback("final_fit", 1, 1)
        return _final(input_admission)

    progress = []
    monkeypatch.setattr(batch, "run_analysis_on_records", fit)
    outcome = batch.run_item(
        entry, _request(entry), _config(), progress_callback=lambda *event: progress.append(event),
    )
    assert outcome.status.state == "resolved", outcome.status.reasons
    assert calls == [(str(asc),)]
    assert ("final_fit", 1, 1) in progress
    assert outcome.admission["admitted"] == [{
        "record_id": str(asc), "raw_sha256": hashlib.sha256(original_bytes[asc]).hexdigest(),
    }]
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


@pytest.mark.parametrize("opt_in", [False, True])
def test_different_reviewed_profile_requires_explicit_request(tmp_path, monkeypatch, opt_in):
    import hashlib

    path = tmp_path / "plan.json"
    path.write_bytes(b"reviewed plan")
    entry = _cohort(plan_path=str(path), plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    admission = _admission(entry.member_paths)
    config = _config()
    changed = replace(config, acquisition_profile=replace(config.acquisition_profile, profile_id="reviewed-other"))
    monkeypatch.setattr(batch, "_admit", lambda *_: admission)
    monkeypatch.setattr(batch, "load_analysis_plan", lambda *_: object())
    monkeypatch.setattr(batch, "config_from_plan", lambda *_: changed)
    monkeypatch.setattr(batch, "iter_asc_filepaths", lambda *_: entry.member_paths)
    calls = []

    def run(records, config, *_args, **_kwargs):
        calls.append(config.acquisition_profile.profile_id)
        return _final(admission)

    monkeypatch.setattr(batch, "run_analysis_on_records", run)
    monkeypatch.setattr(batch, "analysis_plan_to_dict", lambda *_: {})
    monkeypatch.setattr(batch, "summarize_cohort", lambda *_args, **_kwargs: _projection())
    outcome = batch.run_item(
        entry, _request(entry, reviewed_per_cohort_profiles=opt_in), config,
    )
    assert outcome.status.state == ("resolved" if opt_in else "failed")
    assert calls == (["reviewed-other"] if opt_in else [])


def test_changed_plan_hash_fails_before_analysis(tmp_path, monkeypatch):
    path = tmp_path / "changed.json"
    path.write_bytes(b"changed")
    entry = _cohort(plan_path=str(path))
    monkeypatch.setattr(batch, "_admit", lambda *args: _admission(entry.member_paths))
    outcome = batch.run_item(entry, _request(entry), _config())
    assert outcome.status.state == "failed"
    assert "hash mismatch" in outcome.status.reasons[0]


def test_automatic_policy_none_persists_reviewable_draft(monkeypatch):
    entry = _automatic_entry()
    monkeypatch.setattr(batch, "_admit", lambda *args: _admission(entry.member_paths))
    outcome = batch.run_item(entry, _request(entry), _config())
    assert outcome.status.state == "needs_analyst_decision"
    assert outcome.plan is not None
    assert outcome.plan["lifecycle"] == "needs_discovery"
    assert outcome.plan["preprocessing_provenance"]["fitting"]["random_seed"] == _config().random_seed


@pytest.mark.parametrize("has_candidates", [False, True])
def test_automatic_selection_only_consumes_nonfallback_suggestions(monkeypatch, has_candidates):
    selected = SimpleNamespace(candidate_ids=("candidate",) if has_candidates else (), selection_origin="automatic")
    draft = SimpleNamespace(lifecycle="discovered", suggested_regions=(selected,), acquisition_profile=object(),
                            candidates=object(), preprocessing_provenance=())
    discovered = SimpleNamespace(draft=draft)
    final = SimpleNamespace(draft=None)
    calls = []

    def pipeline(*args, **kwargs):
        calls.append((args, kwargs))
        return discovered if len(calls) == 1 else final

    monkeypatch.setattr(batch, "run_analysis_on_records", pipeline)
    monkeypatch.setattr(batch, "build_analysis_plan_draft", lambda **kwargs: kwargs)
    admission = _admission(("r1",))
    result = batch._automatic(admission, _config(), lambda: None)
    assert result is (final if has_candidates else discovered)
    assert len(calls) == (2 if has_candidates else 1)
    if has_candidates:
        assert calls[1][0][2]["selected_regions"] == (selected,)
        assert calls[1][0][2]["suggested_regions"] == ()


def test_one_undecided_item_does_not_block_following_cohort(tmp_path, monkeypatch):
    first = _automatic_entry(cohort_id="first", member_paths=("other",))
    _, second = comparison_fixture("second")
    request = _request(first, second)

    def run(entry, *args):
        if entry == first:
            return batch.ItemOutcome(ItemStatus("first", "cohort", "needs_analyst_decision", ("ambiguous",)),
                                     plan={"lifecycle": "awaiting_decisions"})
        return _synthetic_outcome(entry)

    monkeypatch.setattr(batch, "run_item", run)
    result = batch.run_comparison(request, tmp_path / "out", config=_config())
    assert [s.state for s in result.stored.statuses] == ["needs_analyst_decision", "resolved"]
    draft = result.stored.statuses[0].draft_path
    assert draft is not None and (tmp_path / "out" / draft).is_file()
    audit = result.stored.comparison_windows[second.cohort_id]
    assert audit["contributors"] == ("second",)
    assert audit["excluded_items"][0]["item_id"] == "first"
    assert audit["common_bounds_cm1"] == (2200, 2280)
    with pytest.raises(FileExistsError):
        batch.run_comparison(request, tmp_path / "out", config=_config())


def test_cancelled_batch_has_terminal_status_for_every_item(tmp_path):
    entry = _automatic_entry()
    token = batch.CancellationToken()
    token.set()
    result = batch.run_comparison(_request(entry), tmp_path / "cancelled", config=_config(), cancel=token)
    assert result.stored.statuses[0].state == "cancelled"


def test_cancellation_subscription_is_immediate_and_removable():
    token = batch.CancellationToken()
    calls = []
    unsubscribe = token.subscribe(lambda: calls.append("cancel"))
    token.set()
    unsubscribe()
    token.subscribe(lambda: calls.append("late"))
    assert calls == ["cancel", "late"]


def test_in_cohort_reference_comes_from_own_result(tmp_path, monkeypatch):
    _, entry = comparison_fixture()
    original = _synthetic_outcome(entry)
    reference = ReferenceEntry("ref", entry.molecule, entry.metal_folder_label, entry.date, entry.source_dir,
                               ("first/reference.asc",), ("ocv",), entry.cohort_id)
    calls = []

    def run(item, *args):
        calls.append(item)
        return original

    monkeypatch.setattr(batch, "run_item", run)
    result = batch.run_comparison(_request(entry, references=(reference,)), tmp_path / "out", config=_config())
    assert calls == [entry]
    assert result.stored.references["ref"] == (replace(result.outcomes[0].references[0], owner_id="ref"),)
    assert result.stored.references["ref"][0].potential_v is None
    assert result.stored.comparison_windows["ref"]["contributors"] == ("first",)


def test_reference_coverage_retains_exclusion_ledger(monkeypatch):
    entry = ReferenceEntry("ref", "BN EG", "Au", "20260804", "source", ("a", "b"), ("none", "none"))
    admission = _admission(entry.member_paths)
    for record in admission.records:
        record.metadata.update(is_voltage_applied=False, voltage_kind="none")
    monkeypatch.setattr(batch, "_admit", lambda *args: admission)
    monkeypatch.setattr(batch, "reference_coverage", lambda *args: SimpleNamespace(
        covering_record_ids=(), excluded=tuple(SimpleNamespace(record_id=path, reason="window_not_covering_search_range")
                                             for path in entry.member_paths),
    ))
    outcome = batch.run_item(entry, _request(_automatic_entry(), references=(entry,)), _config())
    assert outcome.status.state == "resolved" and outcome.references == ()
    assert len(outcome.admission["excluded"]) == 2
    assert all(row["reason"] == "window_not_covering_search_range" for row in outcome.admission["excluded"])


def test_template_profile_mismatch_rejected_before_output(tmp_path):
    request = replace(_request(_automatic_entry()), profile_id="different")
    with pytest.raises(ValueError, match="profile differs"):
        batch.run_comparison(request, tmp_path / "absent", config=_config())
    assert not (tmp_path / "absent").exists()


def test_live_window_gate_freezes_intersection_before_publication(tmp_path, monkeypatch):
    entries = (comparison_fixture("first")[1], comparison_fixture("second", metal="Ag")[1])
    originals = {
        entry.cohort_id: _synthetic_outcome(entry, bounds)
        for entry, bounds in zip(entries, ((2200.0, 2270.0), (2220.0, 2280.0)), strict=True)
    }
    calls = []

    def run(entry, *args):
        calls.append(entry.cohort_id)
        # No item may be published before all molecule bounds are known.
        assert batch.load_comparison(tmp_path / "out").statuses == ()
        return originals[entry.cohort_id]

    monkeypatch.setattr(batch, "run_item", run)
    gates = []
    result = batch.run_comparison(_request(*entries), tmp_path / "out", config=_config(), compatibility=gates.append)
    assert calls == ["first", "second"]
    assert len(gates) == 1
    assert not gates[0].window_conflicts
    assert result.compatibility.policy == "molecule_selected_region_intersection"
    assert result.compatibility.window_conflicts == result.stored.window_conflicts == {}
    assert result.compatibility.region_windows == {"first": ((2220, 2270),), "second": ((2220, 2270),)}
    assert all(status.state == "resolved" for status in result.stored.statuses)
    for outcome in originals.values():
        original = outcome.projection
        assert original is not None
        stored = result.stored.cohorts[original.cohort_id]
        assert stored.metal_folder_label == original.metal_folder_label
        assert stored.plan_sha256 == original.plan_sha256
        assert result.outcomes[0].plan == originals["first"].plan
        assert stored.regions[0].spots[0].centre_slopes == original.regions[0].spots[0].centre_slopes
        assert stored.regions[0].spots[0].shape_y == original.regions[0].spots[0].shape_y
    with pytest.raises(TypeError):
        operator.setitem(gates[0].window_conflicts, "first", ())


@pytest.mark.parametrize("case", ["empty", "multiple"])
def test_empty_intersection_and_unmatched_regions_are_explicit(tmp_path, monkeypatch, case):
    entries = (comparison_fixture("first")[1], comparison_fixture("second")[1])
    originals = {
        "first": _synthetic_outcome(entries[0], (2200, 2230)),
        "second": _synthetic_outcome(entries[1], (2240, 2280)),
    }
    if case == "multiple":
        outcome = originals["first"]
        result = outcome.result
        assert result is not None
        first_region = result.region_results[0]
        second_region = replace(
            first_region,
            region=replace(first_region.region, region_id="other", bounds_cm1=(2240, 2270)),
            recommendation=replace(first_region.recommendation, region_id="other"),
            final_decision=replace(first_region.final_decision, region_id="other"),
            fits=tuple(replace(fit, region_id="other", region_bounds_cm1=(2240, 2270)) for fit in first_region.fits),
            spot_slopes=tuple(replace(slope, region_id="other") for slope in first_region.spot_slopes),
        )
        result.region_results = (*result.region_results, second_region)
        result.plan = _resolved_comparison_plan(
            tuple(region.region for region in result.region_results),
            tuple(record.filepath for record in result.source_records),
        )
        originals["first"] = replace(
            outcome, projection=summarize_cohort(result, entries[0]),
            plan=batch.analysis_plan_to_dict(result.plan),
        )
    monkeypatch.setattr(batch, "run_item", lambda entry, *args: originals[entry.cohort_id])
    run = batch.run_comparison(_request(*entries), tmp_path / "out", config=_config())
    reason = "empty_intersection" if case == "empty" else "unmatched_multiple_regions"
    assert all(s.state == "resolved" for s in run.stored.statuses)
    for item_id, projection in run.stored.cohorts.items():
        audit = run.stored.comparison_windows[item_id]
        assert audit["common_bounds_cm1"] is None and audit["unavailable_reason"] == reason
        assert audit["intersection_bounds_cm1"] == (2240, 2230)
        assert run.compatibility.window_conflicts[item_id] == (reason,)
        for region in projection.regions:
            for spot in region.spots:
                assert spot.rel_a_denominator is None and spot.c_slope_ols is None
                assert all(row.c_cm1 is row.a is row.a_rel is None and row.reason == reason
                           for row in spot.observables)
                assert spot.centre_slopes and spot.shape_y


def test_two_worker_capsules_equal_serial_without_second_fit(tmp_path, monkeypatch):
    entries = (comparison_fixture("first")[1], comparison_fixture("second")[1])
    calls = []

    def run_item(entry, *args):
        calls.append(entry.cohort_id)
        return _synthetic_outcome(entry, (2200, 2270) if entry.cohort_id == "first" else (2220, 2280))

    def forbidden(*args, **kwargs):
        pytest.fail("Descriptor reprojection must not fit or reload a source")

    monkeypatch.setattr(batch, "run_item", run_item)
    monkeypatch.setattr("sers_core.pipeline.run_analysis", forbidden)
    monkeypatch.setattr(batch, "run_analysis_on_records", forbidden)
    monkeypatch.setattr(batch, "load_spectral_record", forbidden)
    serial = batch.run_comparison(_request(*entries), tmp_path / "serial", config=_config())
    assert calls == ["first", "second"]
    process_item = batch._process_item
    captured = process_item(entries[0], _request(*entries), _config(), batch.CancellationToken())
    assert captured.result is None and captured.descriptor_inputs is not None
    assert calls == ["first", "second", "first"]
    monkeypatch.setattr(batch, "_process_item", _synthetic_process_item)
    parallel = batch.run_comparison(_request(*entries, workers=2), tmp_path / "parallel", config=_config())
    assert serial.stored.cohorts == parallel.stored.cohorts
    assert serial.stored.comparison_windows == parallel.stored.comparison_windows
    assert [o.references for o in serial.outcomes] == [o.references for o in parallel.outcomes]
    assert all(o.result is None and o.descriptor_inputs is not None for o in parallel.outcomes)
    assert calls == ["first", "second", "first"]


def test_cancellation_at_fit_barrier_never_publishes_partial_molecule(tmp_path, monkeypatch):
    entries = (comparison_fixture("first")[1], comparison_fixture("second")[1])
    token = batch.CancellationToken()

    def run_item(entry, *args):
        outcome = _synthetic_outcome(entry)
        if entry.cohort_id == "second":
            token.set()
        return outcome

    monkeypatch.setattr(batch, "run_item", run_item)
    run = batch.run_comparison(_request(*entries), tmp_path / "cancelled", config=_config(), cancel=token)
    assert [s.state for s in run.stored.statuses] == ["cancelled", "cancelled"]
    assert run.stored.cohorts == run.stored.comparison_windows == {}


def test_standalone_references_constrain_only_their_literal_molecule(tmp_path, monkeypatch):
    _, applied = comparison_fixture("first")
    _, other = comparison_fixture("other", molecule="AgBN EG")
    source, _ = comparison_fixture("standalone", (2230, 2250))
    reference_fit = source.region_results[0].fits[-1]
    source.region_results[0].fits = (reference_fit,)
    source.source_records = source.raw_records = source.records = (source.records[-1],)
    entry = ReferenceEntry(
        "standalone", applied.molecule, "Ag", applied.date, "standalone",
        (reference_fit.filepath,), ("ocv",),
    )
    original_rows = reference_rows(source, "region", owner_id=entry.reference_id)
    original = batch.ItemOutcome(ItemStatus("standalone", "reference", "resolved"),
                                 references=original_rows, result=source)
    calls = []

    def run_item(item, *args):
        calls.append(getattr(item, "cohort_id", None) or item.reference_id)
        if isinstance(item, ReferenceEntry):
            return original
        return _synthetic_outcome(item)

    monkeypatch.setattr(batch, "run_item", run_item)
    run = batch.run_comparison(_request(applied, other, references=(entry,)), tmp_path / "out", config=_config())
    assert calls == ["first", "other", "standalone"]
    assert run.stored.cohorts["first"].regions[0].window_cm1 == (2230, 2250)
    assert run.stored.cohorts["other"].regions[0].window_cm1 == (2200, 2280)
    audit = run.stored.comparison_windows["standalone"]
    assert audit["contributors"] == ("first", "standalone")
    row, = run.stored.references["standalone"]
    assert row.potential_v is None and row.a_rel is None and row.a_rel_reason == "no_applied_series"
    assert (row.native_x_cm1, row.normalised_y, row.centre_cm1) == (
        original_rows[0].native_x_cm1, original_rows[0].normalised_y, original_rows[0].centre_cm1,
    )
