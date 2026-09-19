from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk

import pytest

from sers_core.cc_mechanism import CCComparisonResult
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
from sers_core.types import canonical_sha256
from sers_local_gui.app import SersGuiApp
from sers_local_gui.cc_comparison import (
    CCExportOutcome,
    CCRunOutcome,
    build_cc_peak_selection,
)
from tests.test_candidate_scope_ui import _scope_fixture
from tests.test_cc_gui_integration import _assignments, _request, _selected_peak_draft
from tests.test_cc_mechanism_reporting import _payload_with_source_snapshots
from tests.test_cc_ui_lifecycle import _lifecycle_view


@pytest.mark.parametrize("digest_evidence", ("present", "missing"))
def test_snapshot_preserves_imported_candidate_and_detaches_review_evidence(
    digest_evidence: str,
) -> None:
    draft, _records = _scope_fixture()
    assert draft.candidates is not None
    if digest_evidence == "missing":
        draft = replace(draft, candidates=replace(draft.candidates, record_digests=()))
    candidates = draft.candidates.candidates
    peaks = build_cc_peak_selection(
        draft,
        {"lower_cc": candidates[0].candidate_id, "upper_cc": candidates[1].candidate_id},
    )
    review = peaks.audit_payload()["candidate_review"]

    assert review["status"] == "review_required"
    assert review["local_support"] == {
        "status": "unavailable",
        "reason": "not_remeasured",
        "candidate_ids": list(peaks.confirmed_candidate_ids),
    }
    snapshot = review["discovery_snapshot"]
    assert len(snapshot["record_ids"]) == 6
    assert len(snapshot["candidates"]) == 4
    imported = snapshot["candidates"][0]
    assert imported["candidate_id"] == candidates[0].candidate_id
    assert imported["center_cm1"] == 1991.0
    assert (imported["support_record_count"], imported["total_record_count"]) == (3, 6)
    assert imported["support_fraction"] == 0.5
    assert len(imported["observations"]) == 3
    assert all("SPOT B" in item["record_id"] for item in imported["observations"])
    assert len(snapshot["record_digests"]) == (6 if digest_evidence == "present" else 0)
    assert snapshot["config"]["baseline"]["method"] == draft.candidates.config.baseline.method
    assert review["discovery_scope_sha256"] == canonical_sha256({
        "record_ids": sorted(draft.candidates.record_ids),
        "record_digests": [
            {"record_id": item.record_id, "sha256": item.sha256}
            for item in sorted(draft.candidates.record_digests, key=lambda item: item.record_id)
        ],
    })
    region = review["selected_regions"][0]
    assert region["region_id"] == draft.selected_regions[0].region_id
    assert region["bounds_cm1"] == [1983.0, 1999.0]
    assert region["selection_origin"] == "manual"
    assert region["rationale"] == draft.selected_regions[0].rationale

    snapshot["candidates"][0]["support_record_count"] = 0
    region["bounds_cm1"][0] = -1.0
    fresh = peaks.audit_payload()["candidate_review"]
    assert fresh["discovery_snapshot"]["candidates"][0]["support_record_count"] == 3
    assert fresh["selected_regions"][0]["bounds_cm1"] == [1983.0, 1999.0]


@pytest.mark.parametrize("scope", ("matching", "subset", "disjoint"))
def test_snapshot_keeps_current_raw_scope_separate_without_inventing_local_support(
    tmp_path: Path, scope: str,
) -> None:
    request = replace(
        _request(tmp_path),
        peaks=build_cc_peak_selection(_selected_peak_draft(), _assignments()),
    )
    discovery_ids = request.peaks.audit_payload()["candidate_review"]["discovery_snapshot"]["record_ids"]
    paths = tuple(Path(value) for value in discovery_ids)
    if scope == "subset":
        paths = paths[:1]
    elif scope == "disjoint":
        paths = request.raw.source_paths
    request = replace(request, raw=replace(request.raw, source_paths=paths))
    audit = request.audit_payload()
    assert audit["raw_selection"]["source_paths"] == [str(path) for path in paths]
    assert audit["peak_selection"]["candidate_review"]["discovery_snapshot"]["record_ids"] == discovery_ids
    assert audit["peak_selection"]["candidate_review"]["local_support"]["status"] == "unavailable"
    assert audit["peak_selection"]["candidate_review"]["status"] == "review_required"


def test_result_export_retains_captured_request_without_refitting_or_changing_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = replace(
        _request(tmp_path, revision=11),
        peaks=build_cc_peak_selection(_selected_peak_draft(), _assignments()),
    )
    original = _payload_with_source_snapshots()
    original_copy = copy.deepcopy(original)
    calls: list[tuple[Path, ...]] = []

    def compare(paths, settings, **kwargs):
        calls.append(tuple(paths))
        return CCComparisonResult(original), None

    view = _lifecycle_view(tk.Tcl(), revision=11)
    app = object.__new__(SersGuiApp)
    app.core = SimpleNamespace(run_cc_comparison=compare)
    app.cc_comparison_view = view
    app._is_busy = lambda: False
    app._is_cc_mode = lambda: True
    app._build_cc_run_request = lambda: request
    app._cancel_check = lambda: None
    pending: list[Callable[[], CCRunOutcome | CCExportOutcome]] = []
    app._start = lambda _label, operation: pending.append(operation)
    app.run_cc_comparison()
    outcome = pending.pop()()
    assert isinstance(outcome, CCRunOutcome)

    captured_audit = copy.deepcopy(request.audit_payload())
    assert outcome.payload["gui_selection"] == captured_audit
    assert outcome.result.to_payload() == outcome.payload
    assert {key: value for key, value in outcome.payload.items() if key != "gui_selection"} == original_copy
    assert original == original_copy
    outcome.payload["gui_selection"]["raw_selection"]["spot_id"] = "changed display copy"
    assert outcome.result.to_payload()["gui_selection"] == captured_audit
    outcome.payload["gui_selection"]["raw_selection"]["spot_id"] = request.raw.spot_id

    view._show_result = lambda: None
    view.notebook = SimpleNamespace(select=lambda _tab: None)
    view.scores_tab = object()
    assert view.present_result(outcome)

    changed = replace(request, raw=replace(request.raw, spot_id="different spot"))
    app._build_cc_run_request = lambda: changed
    app.state = SimpleNamespace(base_dir_var=tk.StringVar(view.status_var._root, str(tmp_path)))
    monkeypatch.setattr("sers_local_gui.app.filedialog.askdirectory", lambda **_kwargs: str(tmp_path))
    app.save_cc_export()
    exported = pending.pop()()
    assert isinstance(exported, CCExportOutcome)
    report_payload = json.loads((exported.report_path.parent / "comparison.json").read_text(encoding="utf-8"))
    assert report_payload == outcome.payload
    assert report_payload["gui_selection"] == captured_audit
    assert len(calls) == 1
    assert view.present_export(exported)
    assert view.result is outcome.result


def test_review_status_is_visible_without_promoting_the_fit_or_missing_snapshot(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    payload = _payload_with_source_snapshots()
    payload["gui_selection"] = request.audit_payload()
    view = _lifecycle_view(tk.Tcl(), revision=request.input_revision)
    view._show_result = lambda: None
    view.notebook = SimpleNamespace(select=lambda _tab: None)
    view.scores_tab = object()
    assert view.present_result(CCRunOutcome(request, CCComparisonResult(payload), payload))
    assert "Candidate review: required" in view.status_var.get()
    assert "WITHHELD" in view.status_var.get()
    assert payload["status"] == "identification_withheld"

    entrypoint = save_cc_mechanism_report(payload, tmp_path / "pending-review")
    document = entrypoint.read_text(encoding="utf-8")
    assert 'id="candidate-review-status"' in document
    assert "Candidate review: required" in document
    assert "not remeasured" in document

    missing = replace(request.peaks, discovery_snapshot=None, selected_regions=())
    missing_review = missing.audit_payload()["candidate_review"]
    assert missing_review["status"] == "review_required"
    assert missing_review["discovery_snapshot"] is None
    assert missing_review["discovery_scope_sha256"] is None
    assert missing_review["local_support"]["status"] == "unavailable"
