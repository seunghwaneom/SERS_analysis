from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

import sers_core.candidate_discovery as discovery
from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile, validate_acquisition_profile
from sers_core.types import BaselineResult, CandidateSet, SpectralRecord, canonical_sha256, freeze_json_mapping

PREFIX = "baseline_execution:v1:"


def _profile(*, method="arpls", challengers=()):
    base = built_in_acquisition_profile()
    baseline = base.discovery.baseline
    if method == "endpoint":
        baseline = replace(baseline, method="endpoint", parameters=freeze_json_mapping({}),
                           provider="project_endpoint", provider_version="project-endpoint/v1")
    return validate_acquisition_profile(replace(base, discovery=replace(
        base.discovery, baseline=baseline,
        challengers=replace(base.discovery.challengers, enabled=bool(challengers), methods=challengers))))


def _record(record_id="C:/synthetic/SPOT:A/record:1.asc", *, sparse=False):
    x = np.linspace(2200.0, 2280.0, 2 if sparse else 161)
    y = 10.0 + np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2)
    return SpectralRecord(filepath=record_id, datetime=None, voltage=0.0, suffix=0,
                          spot_folder="SPOT A1", spot_letter="A", wavenumbers=x, intensities=y)


class _Provider:
    def __init__(self, outcomes=None, defect=None):
        self.outcomes = outcomes or {}
        self.defect = defect
        self.calls = []

    def estimate(self, x, y, spec, *, cancel_check=None):
        self.calls.append(spec.method)
        if self.defect in {"provider_error", "cancel"}:
            raise CancelledError() if self.defect == "cancel" else RuntimeError("provider failed")
        convergence, termination = self.outcomes.get(spec.method, (True, "converged"))
        baseline = np.zeros_like(y)
        corrected = np.asarray(y).copy()
        output_x = np.asarray(x).copy()
        if self.defect == "shape":
            baseline = baseline[:-1]
        elif self.defect == "nonfinite":
            corrected[0] = np.nan
        elif self.defect == "grid":
            output_x[0] += 0.01
        return BaselineResult(x=output_x, baseline=baseline, corrected=corrected,
                              diagnostics=freeze_json_mapping({}), converged=convergence, iterations=1,
                              termination=termination)


def _receipts(candidates):
    return [json.loads(item[len(PREFIX):]) for item in candidates.warnings if item.startswith(PREFIX)]


def _decode(candidates, profile):
    return discovery.decode_baseline_execution(candidates, profile)


def _replace_receipts(candidates, receipts):
    warnings = tuple(item for item in candidates.warnings if not item.startswith(PREFIX))
    return replace(candidates, warnings=warnings + tuple(
        PREFIX + json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for item in receipts))


def test_real_producer_records_primary_and_all_challenger_populations():
    profile = _profile(challengers=("iarpls", "snip", "rolling_ball"))
    records = [_record(), _record("D:/spectra/second.asc")]
    provider = _Provider({"snip": (None, "snip"), "rolling_ball": (None, "rolling_ball")})
    candidates = discovery.discover_peak_candidates(records, profile, provider)
    receipts = _receipts(candidates)
    assert len(receipts) == 8
    assert all(set(item) == {"role", "method", "record_id", "state", "convergence", "termination", "reason"} for item in receipts)
    assert {(item["role"], item["method"]) for item in receipts} == {
        ("primary", "arpls"), ("challenger", "iarpls"), ("challenger", "snip"), ("challenger", "rolling_ball")}
    evidence = _decode(candidates, profile)
    assert evidence.primary.state == evidence.challenger_state == "usable"
    assert evidence.record_ids == candidates.record_ids
    assert all(item.requested_record_ids == candidates.record_ids for item in evidence.methods)
    assert all(item.completed_record_ids == item.usable_record_ids == candidates.record_ids for item in evidence.methods)
    assert all(item.failure_count == item.not_run_count == 0 for item in evidence.methods)


def test_disabled_empty_and_unexecuted_are_distinct_from_missing_legacy_evidence():
    profile = _profile()
    empty = discovery.discover_peak_candidates([], profile)
    assert _decode(empty, profile).primary.state == "not_run"
    assert _decode(None, profile).primary.state == "not_run"
    assert _decode(empty, profile).challenger_state == "disabled"
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider())
    legacy = _replace_receipts(candidates, [])
    assert _decode(legacy, profile).primary.state == "evidence_unavailable"
    assert _decode(legacy, profile).primary.completed_count == 0
    assert _decode(legacy, profile).primary.usable_count == 0
    assert _decode(legacy, profile).challenger_state == "disabled"


@pytest.mark.parametrize("method,convergence,termination,expected", [
    ("arpls", False, "iteration_limit", "unusable"),
    ("arpls", None, "fixed_iteration_limit", "unusable"),
    ("arpls", True, "converged", "usable"),
    ("endpoint", None, "endpoint", "usable"),
])
def test_primary_health_follows_executed_convergence(method, convergence, termination, expected):
    profile = _profile(method=method)
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider({method: (convergence, termination)}))
    evidence = _decode(candidates, profile).primary
    assert evidence.method == method
    assert evidence.state == expected
    assert evidence.completed_count == 1
    assert evidence.usable_count == int(expected == "usable")
    assert evidence.failure_count == int(expected == "unusable")
    if expected == "unusable":
        assert evidence.unusable_record_ids == candidates.record_ids
        assert evidence.reasons


@pytest.mark.parametrize("method,convergence,termination,expected", [
    ("iarpls", None, "iarpls", "unusable"),
    ("iarpls", False, "iteration_limit", "unusable"),
    ("iarpls", True, "converged", "usable"),
    ("snip", None, "snip", "usable"),
    ("rolling_ball", None, "rolling_ball", "usable"),
    ("snip", None, "unknown", "unusable"),
    ("rolling_ball", None, "snip", "unusable"),
])
def test_challenger_null_convergence_requires_matching_noniterative_termination(method, convergence, termination, expected):
    profile = _profile(challengers=(method,))
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider({method: (convergence, termination)}))
    evidence = _decode(candidates, profile)
    assert evidence.primary.state == "usable"
    assert evidence.challenger_state == expected
    assert evidence.challengers[0].state == expected


def test_partial_counts_requested_pairs_and_deduplicates_reported_failures():
    profile = _profile(challengers=("iarpls", "snip"))
    candidates = discovery.discover_peak_candidates([_record()], profile,
        _Provider({"iarpls": (False, "iteration_limit"), "snip": (None, "snip")}))
    failures = tuple(item for item in candidates.warnings if item.startswith("baseline:iarpls:"))
    candidates = replace(candidates, warnings=candidates.warnings + failures + failures)
    evidence = _decode(candidates, profile)
    assert evidence.challenger_state == "partial"
    assert evidence.challengers[0].failure_count == 1
    legacy = _decode(_replace_receipts(candidates, []), profile).challengers[0]
    assert legacy.state == "evidence_unavailable"
    assert legacy.reported_failure_record_ids == candidates.record_ids
    assert legacy.failure_count == 1
    assert legacy.completed_count == legacy.usable_count == 0


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown_record", "wrong_role", "wrong_method", "extra_field", "invalid_bool", "invalid_state", "invalid_reason", "invalid_not_run"])
def test_malformed_or_inconsistent_population_never_becomes_usable(mutation):
    profile = _profile()
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider())
    receipts = _receipts(candidates)
    assert receipts, "producer must issue execution receipts"
    if mutation == "missing":
        receipts = []
    elif mutation == "duplicate":
        receipts += receipts
    else:
        updates = {"unknown_record": {"record_id": "missing"}, "wrong_role": {"role": "challenger"},
                   "wrong_method": {"method": "snip"}, "extra_field": {"invented": 1},
                   "invalid_bool": {"convergence": 1}, "invalid_state": {"state": "usable"},
                   "invalid_reason": {"reason": "not_the_outcome"},
                   "invalid_not_run": {"state": "not_run", "reason": "insufficient_search_points"}}
        receipts[0].update(updates[mutation])
    evidence = _decode(_replace_receipts(candidates, receipts), profile)
    assert evidence.primary.state == "evidence_unavailable"
    assert evidence.primary.usable_count == evidence.primary.completed_count == 0
    assert evidence.issues


@pytest.mark.parametrize("malformed", [PREFIX + "{", PREFIX + '{"role":"primary","role":"challenger"}', "baseline_execution:v2:{}"])
def test_malformed_json_and_unknown_schema_are_unavailable(malformed):
    profile = _profile()
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider())
    evidence = _decode(replace(candidates, warnings=candidates.warnings + (malformed,)), profile)
    assert evidence.primary.state == "evidence_unavailable"


def test_config_and_retained_population_mismatch_are_unavailable():
    profile = _profile()
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider())
    assert _decode(candidates, _profile(method="endpoint")).primary.state == "evidence_unavailable"
    duplicate_ids = replace(candidates, record_ids=candidates.record_ids * 2)
    assert _decode(duplicate_ids, profile).primary.state == "evidence_unavailable"


@pytest.mark.parametrize("reason,search", [("insufficient_context_points", (3000.0, 3001.0)), ("insufficient_search_points", (2200.0, 2200.1))])
def test_early_return_receipts_are_not_run_without_provider_call(reason, search):
    profile = _profile()
    profile = replace(profile, region_search=replace(profile.region_search, search_range_cm1=search))
    provider = _Provider()
    record = discovery._working_records([_record()])[0]
    warnings = []
    assert discovery._record_observations(record, profile, provider, profile.discovery.baseline, warnings, None, role="primary") == []
    assert not provider.calls
    candidates = CandidateSet(search_range_cm1=search, candidates=(), config=profile.discovery,
                              record_ids=(record.record_id,), warnings=tuple(warnings))
    evidence = _decode(candidates, profile).primary
    assert evidence.state == "not_run"
    assert evidence.not_run_record_ids == (record.record_id,)
    assert evidence.completed_count == evidence.failure_count == 0
    assert evidence.reasons == ((record.record_id, reason),)


def test_no_peaks_still_records_completed_execution_and_real_endpoint_provider():
    profile = _profile(method="endpoint")
    record = _record()
    record = replace(record, intensities=np.ones_like(record.intensities))
    candidates = discovery.discover_peak_candidates([record], profile)
    assert candidates.candidates == ()
    assert _receipts(candidates)[0]["state"] == "completed"
    assert _decode(candidates, profile).primary.state == "usable"


@pytest.mark.parametrize("defect", ["provider_error", "cancel", "shape", "nonfinite", "grid"])
def test_provider_failure_propagates_without_publishing_candidate_set(defect):
    with pytest.raises(CancelledError if defect == "cancel" else RuntimeError):
        discovery.discover_peak_candidates([_record()], _profile(), _Provider(defect=defect))


def test_cancel_after_provider_return_publishes_no_completed_receipt():
    warnings = []
    provider = _Provider()
    def cancelled():
        if provider.calls:
            raise CancelledError()
    profile = _profile()
    with pytest.raises(CancelledError):
        discovery._record_observations(discovery._working_records([_record()])[0], profile,
            provider, profile.discovery.baseline, warnings, cancelled, role="primary")
    assert not any(item.startswith(PREFIX) for item in warnings)


def test_receipts_cover_retained_records_and_do_not_change_native_evidence():
    profile = _profile()
    record = _record()
    candidates = discovery.discover_peak_candidates([record, _record("C:/sparse.asc", sparse=True)], profile, _Provider())
    assert candidates.record_ids == (record.filepath,)
    assert _decode(candidates, profile).primary.requested_record_ids == candidates.record_ids
    legacy = _replace_receipts(candidates, [])
    assert canonical_sha256(tuple(asdict(item) for item in legacy.candidates)) == canonical_sha256(tuple(asdict(item) for item in candidates.candidates))
    assert legacy.record_digests == candidates.record_digests
    before = canonical_sha256(asdict(legacy))
    _decode(legacy, profile)
    assert canonical_sha256(asdict(legacy)) == before


def test_staged_cards_share_decoder_and_preserve_legacy_plan_hash():
    from sers_core.explorer_redesign import build_staged_baseline_cards, build_staged_baseline_table_html
    profile = _profile()
    candidates = discovery.discover_peak_candidates([_record()], profile, _Provider())
    draft = build_analysis_plan_draft(lifecycle="discovered",
        acquisition_profile=profile, candidates=candidates)
    cards = build_staged_baseline_cards(draft)
    assert cards == _decode(candidates, profile).methods
    rendered = build_staged_baseline_table_html(draft)
    assert "primary" in rendered and "arpls" in rendered and "usable" in rendered
    legacy = build_analysis_plan_draft(lifecycle="discovered",
        acquisition_profile=profile, candidates=_replace_receipts(candidates, []))
    before = canonical_sha256(asdict(legacy))
    assert "evidence_unavailable" in build_staged_baseline_table_html(legacy)
    assert canonical_sha256(asdict(legacy)) == before


@pytest.mark.parametrize("convergence,termination", [
    (True, "iteration_limit"), (True, "insufficient_negative_residuals"),
    (True, "fixed_iteration_limit"), (False, "converged"),
])
def test_contradictory_convergence_and_termination_are_unavailable(convergence, termination):
    profile = _profile()
    candidates = discovery.discover_peak_candidates([_record()], profile,
        _Provider({"arpls": (convergence, termination)}))
    evidence = _decode(candidates, profile)
    assert evidence.primary.state == "evidence_unavailable"
    assert evidence.primary.completed_count == evidence.primary.usable_count == 0


def test_primary_partial_population_and_independent_qualifications():
    profile = _profile(challengers=("snip",))
    candidates = discovery.discover_peak_candidates([_record(), _record("C:/synthetic/SPOT:B/record:2.asc")],
        profile, _Provider({"snip": (None, "snip")}))
    receipts = _receipts(candidates)
    failed = next(item for item in receipts if item["role"] == "primary")
    failed.update(convergence=False, termination="iteration_limit", reason="nonconverged:iteration_limit")
    candidates = _replace_receipts(candidates, receipts)
    assert candidates.candidates
    marked = tuple(replace(item, flags=("baseline_sensitive", "width_unavailable"))
                   for item in candidates.candidates)
    candidates = replace(candidates, candidates=marked,
        warnings=candidates.warnings + ("challenge:snip:withheld:no_comparable_candidate",))
    evidence = _decode(candidates, profile)
    assert evidence.primary.state == "partial"
    assert evidence.primary.requested_count == evidence.primary.completed_count == 2
    assert evidence.primary.usable_count == evidence.primary.failure_count == 1
    assert evidence.primary.unusable_record_ids == (failed["record_id"],)
    assert evidence.challenger_state == "usable"
    assert evidence.qualifications == ("baseline_sensitive", "challenger_evidence_withheld", "width_unavailable")


def test_enabled_empty_and_all_not_run_populations_are_not_run():
    profile = _profile(challengers=("iarpls", "snip"))
    empty = discovery.discover_peak_candidates([], profile)
    assert _decode(empty, profile).challenger_state == "not_run"
    candidates = discovery.discover_peak_candidates([_record()], profile,
        _Provider({"snip": (None, "snip")}))
    receipts = _receipts(candidates)
    for item in receipts:
        item.update(state="not_run", convergence=None, termination=None, reason="insufficient_context_points")
    evidence = _decode(_replace_receipts(candidates, receipts), profile)
    assert all(row.state == "not_run" and row.not_run_count == 1 for row in evidence.methods)
    assert evidence.challenger_state == "not_run"
