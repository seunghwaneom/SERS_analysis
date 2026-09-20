from __future__ import annotations

import json
from pathlib import Path

import pytest

from sers_core.batch_plan import freeze_batch_plan
from sers_core.cpa_band import CPA_BAND_MODELS
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState
from test_p0_session_workflow_integration import (
    _load_through_source_callback,
    _run_worker,
    _write_cpa_source,
)


CN_UNRESOLVED_REVIEW_REASON = (
    "CN requires the existing staged candidate review and an explicit model decision."
)


def test_mixed_batch_runs_and_exports_cc_while_unreviewed_cn_stays_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_cpa_source(tmp_path)
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        section = SourceSection(state)
        _load_through_source_callback(section, tmp_path)

        widgets = section.batch_form.widgets
        widgets["bands"].value = ["CC", "CN"]
        widgets["permit_unconfirmed_analysis"].value = True
        widgets["source_approved"].value = True
        widgets["candidate_model_approved"].value = True
        widgets["review_approved"].value = True
        widgets["roles_approved"].value = True
        widgets["starts"].value = 2
        widgets["asymmetric_starts"].value = 2
        widgets["max_optimization_rounds"].value = 1
        widgets["check_sensitivity"].value = False
        section.batch_form._submit()

        context = workflow.cpa_batch
        assert state.notice == ""
        assert context.plan is not None
        assert context.plan.selected_bands == ("CC", "CN")
        assert context.plan.staged_plan_sha256 is None
        bands = {item.band: item for item in context.plan.records[0].bands}
        assert bands["CC"].status == "not_run"
        assert bands["CC"].reason == "batch_not_started"
        assert bands["CN"].status == "not_run"
        assert bands["CN"].reason == CN_UNRESOLVED_REVIEW_REASON
        section.render()
        assert "CC not_run" in section.batch_status.object
        assert "CN not_run" in section.batch_status.object
        assert CN_UNRESOLVED_REVIEW_REASON in section.batch_status.object
        assert section.batch_run_blocked_reason() is None

        import sers_core.cpa_band as cpa_band

        real_compare = cpa_band.compare_cpa_band
        engine_calls = {"CC": 0, "CN": 0}

        def observed_compare(record, settings, *, cancel_check=None):
            engine_calls["CC"] += 1
            return real_compare(record, settings, cancel_check=cancel_check)

        def reject_unreviewed_cn(*args, **kwargs):
            engine_calls["CN"] += 1
            raise AssertionError("unreviewed CN must not reach the staged numerical engine")

        monkeypatch.setattr(cpa_band, "compare_cpa_band", observed_compare)
        monkeypatch.setattr(workflow, "_run_pipeline", reject_unreviewed_cn)

        _run_worker(state, lambda: section._on_batch_run(None))
        assert workflow.error is None
        assert engine_calls == {"CC": 1, "CN": 0}

        settled = workflow.cpa_batch
        assert settled.plan is not None
        record = settled.plan.records[0]
        settled_bands = {item.band: item for item in record.bands}
        assert settled_bands["CC"].status in {
            "completed_eligible", "completed_review_required"
        }
        assert settled_bands["CN"].status == "not_run"
        assert settled_bands["CN"].reason == CN_UNRESOLVED_REVIEW_REASON
        assert record.independent_complete
        assert len(settled.plan.independent_results_view()) == 1

        results = {
            band: payload
            for target_id, band, payload in settled.band_results
            if target_id == record.target_id
        }
        assert results["CC"] is not None
        assert tuple(key for key, _ in results["CC"].scores) == tuple(
            f"{choice.family}/{choice.component_count}" for choice in CPA_BAND_MODELS
        )
        assert results["CN"] is None

        output = tmp_path / "mixed-frozen-output"
        section.batch_export_path.value = str(output)
        section._on_batch_export(None)
        assert state.notice == ""
        assert workflow.cpa_batch.last_export == output

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        ledger = json.loads((output / "ledger.json").read_text(encoding="utf-8"))
        exported_results = json.loads(
            (output / "results.json").read_text(encoding="utf-8")
        )
        assert manifest["selected_bands"] == ["CC", "CN"]
        assert manifest["staged_plan_sha256"] is None
        exported_bands = {item["band"]: item for item in ledger[0]["bands"]}
        assert exported_bands["CC"]["status"] == settled_bands["CC"].status
        assert exported_bands["CN"] == {
            "band": "CN",
            "status": "not_run",
            "reason": CN_UNRESOLVED_REVIEW_REASON,
        }
        result_by_band = {item["band"]: item for item in exported_results}
        assert result_by_band["CC"]["payload"] is not None
        assert result_by_band["CN"] == {
            "target_id": record.target_id,
            "band": "CN",
            "band_status": "not_run",
            "band_reason": CN_UNRESOLVED_REVIEW_REASON,
            "payload": None,
        }
    finally:
        workflow.close()


def test_failed_cn_does_not_hide_complete_independent_cc(tmp_path: Path) -> None:
    source = tmp_path / "source.asc"
    source.write_text("1900 1\n2000 2\n2300 1\n", encoding="utf-8")
    plan = freeze_batch_plan(
        eligible_sources=((str(source), False, ()),),
        settings_sha256="b" * 64,
        seed=1,
        revision="band-readiness-test/v1",
        approvals={
            "source": True,
            "candidate_model": True,
            "review": True,
            "roles": True,
        },
        unconfirmed_analysis_permitted=True,
        bands=("CC", "CN"),
        staged_plan_sha256="a" * 64,
    )
    target_id = plan.records[0].target_id
    plan = plan.mark_running(target_id, "CC")
    plan = plan.mark_completed_eligible(target_id, "CC")
    plan = plan.mark_running(target_id, "CN")
    plan = plan.mark_failed(target_id, "CN", "synthetic staged CN failure")

    record = plan.records[0]
    bands = {item.band: item for item in record.bands}
    assert bands["CC"].status == "completed_eligible"
    assert bands["CN"].status == "failed"
    assert record.status == "completed_eligible"
    assert plan.independent_results_view() == (record,)
