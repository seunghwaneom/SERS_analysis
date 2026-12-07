"""Submitted exploratory controls and read-only, digest-bound export contracts."""

from __future__ import annotations

import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest

from sers_core.adaptive_peak_search_reporting import (
    adaptive_peak_search_csv,
    adaptive_peak_search_json,
    read_adaptive_peak_search_json,
)
from sers_panel.adaptive_peak_search_view import AdaptivePeakSearchView
from sers_panel.sections.models import ModelSection
from sers_panel.state import SessionState


def _sign(payload):
    payload.pop("evidence_sha256", None)
    payload["evidence_sha256"] = sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    return payload


def _payload():
    return _sign({
        "schema": "adaptive-peak-search/v1", "region_id": "region-a",
        "input_sha256": "a" * 64, "record_ids": ["native-record"],
        "detected_candidate_ids": ["candidate-1"],
        "policy": {"bootstrap_samples": 4, "fit_attempts": 2},
        "models": [
            {"choice_id": "pv-1", "family": "pseudo_voigt", "component_count": 1,
             "shape_policy": "shared", "aicc": None, "delta_aicc": None, "bic": None,
             "fit_success": False, "origin": "exploratory", "latent_component_count": 0,
             "center_definition": "maximum", "warning_codes": ["fit_failed"], "rows": [],
             "quantification": {"center": "exploratory_only", "slope": "withheld", "final_promotion": False}},
            {"choice_id": "pv-2", "family": "pseudo_voigt", "component_count": 2,
             "shape_policy": "shared", "aicc": 1.5, "delta_aicc": 0, "bic": 3.5,
             "fit_success": True, "origin": "exploratory", "latent_component_count": 1,
             "center_definition": "maximum", "warning_codes": ["latent_component", "<raw WARN>"],
             "quantification": {"center": "exploratory_only", "slope": "withheld", "final_promotion": False,
                                "center_status": "withheld", "reason_codes": ["component_identity_ambiguous"]},
             "rows": [{"x_cm1": [1001.0, 1001.7, 1003.2], "observed_y": [2.0, 3.2, 2.5],
                       "prediction": [2.1, 3.1, 2.4], "standardized_residual": [-0.5, 0.5, 0.5]}]},
        ],
        "ranking": ["pv-2"], "best_choice_id": "pv-2",
        "morphology": {"broad_unresolved": True},
        "quantification": {"status": "exploratory_only", "slope": "withheld", "final_promotion": False},
        "stability": {"status": "computed", "requested_samples": 4, "successful_samples": 3,
                      "failed_samples": 1, "models": [
                          {"choice_id": "pv-2", "selection_count": 3, "selection_frequency": 0.75,
                           "failed_fit_count": 1, "successful_fit_count": 3,
                           "centers_by_record": [[{"sample_count": 3, "standard_deviation_cm1": 0.21}]]},
                          {"choice_id": "pv-1", "selection_frequency": 0.0,
                           "failed_fit_count": 4, "centers_by_record": []},
                      ]},
    })


def _state(region_ids=("region-a",)):
    calls, pending = [], []
    workflow = SimpleNamespace(
        draft=SimpleNamespace(selected_regions=tuple(
            SimpleNamespace(region_id=key, bounds_cm1=(1000.0, 1100.0)) for key in region_ids
        )),
        busy=False, adaptive_peak_search_results={},
        run_adaptive_peak_search=lambda region, config: calls.append((region, config)),
    )
    state = SimpleNamespace(
        workflow=workflow, pending_label="", subscribe=lambda callback: None,
        execute=lambda action, label: pending.append(action), calls=calls, pending=pending,
    )
    return state


def test_submit_captures_reviewed_settings_before_dispatch():
    state = _state(("region-a", "region-b"))
    view = AdaptivePeakSearchView(state)
    view.region.value = "region-b"
    view.form.widgets["maximum_fwhm_cm1"].value = 67.0
    view.form.widgets["random_seed"].value = 9
    view.form.submit()
    assert not state.calls
    assert len(state.pending) == 1
    view.region.value = "region-a"
    view.form.widgets["maximum_fwhm_cm1"].value = 12.0
    state.pending[0]()
    region, config = state.calls[0]
    assert region == "region-b"
    assert config.maximum_fwhm_cm1 == 67.0
    assert config.random_seed == 9
    assert config.bootstrap_samples == 0
    assert config.compare_background_modes is False


def test_explicit_bootstrap_and_shape_policy_are_submitted():
    state = _state()
    view = AdaptivePeakSearchView(state)
    view.form.widgets["bootstrap_enabled"].value = True
    view.form.widgets["bootstrap_samples"].value = 3
    view.form.widgets["bootstrap_block_length"].value = 5
    view.form.widgets["shape_policy"].value = "independent"
    view.form.submit()
    state.pending[0]()
    config = state.calls[0][1]
    assert (config.bootstrap_samples, config.bootstrap_block_length) == (3, 5)
    assert config.shape_policy == "independent"


def test_residual_background_comparison_uses_submitted_opt_in():
    state = _state()
    view = AdaptivePeakSearchView(state)
    view.form.widgets["compare_background_modes"].value = True
    view.form.submit()
    view.form.widgets["compare_background_modes"].value = False
    state.pending[0]()
    assert state.calls[0][1].compare_background_modes is True


@pytest.mark.parametrize("busy,pending", [(True, ""), (False, "search")])
def test_busy_or_pending_blocks_submit_and_download(busy, pending):
    state = _state()
    state.workflow.adaptive_peak_search_results = {"region-a": _payload()}
    state.workflow.busy, state.pending_label = busy, pending
    view = AdaptivePeakSearchView(state)
    assert view.form.submit_button.disabled
    assert all(widget.disabled for widget in view.form.widgets.values())
    assert view.json_download.disabled and view.csv_download.disabled
    view.form.submit()
    assert not state.pending
    with pytest.raises(ValueError, match="completed published"):
        view._json_bytes()


def test_no_regions_disables_search_and_stale_result_cannot_export():
    state = _state(())
    state.workflow.adaptive_peak_search_results = {"region-a": _payload()}
    view = AdaptivePeakSearchView(state)
    assert view.form.submit_button.disabled and view.json_download.disabled
    assert view.evidence.object == ""
    with pytest.raises(ValueError, match="completed published"):
        view._csv_bytes()


def test_region_selection_survives_reorder_and_falls_back_on_removal():
    state = _state(("region-a", "region-b"))
    view = AdaptivePeakSearchView(state)
    view.region.value = "region-b"
    regions = state.workflow.draft.selected_regions
    state.workflow.draft.selected_regions = tuple(reversed(regions))
    view.render()
    assert view.region.value == "region-b"
    state.workflow.draft.selected_regions = regions[:1]
    view.render()
    assert view.region.value == "region-a"


def test_ranking_warnings_latent_components_and_stability_are_visible():
    state = _state()
    state.workflow.adaptive_peak_search_results = {"region-a": _payload()}
    view = AdaptivePeakSearchView(state)
    html = view.evidence.object
    assert html.index("pv-2") < html.index("pv-1")
    for value in ("candidate", "<raw WARN>"):
        assert value not in html
    assert "&lt;raw WARN&gt;" in html
    assert "latent_component" in html and "withheld" in html
    assert "component_identity_ambiguous" in html
    assert "0.75" in html and "0.21" in html and "native-record" in html
    assert "failed" in html
    assert not view.json_download.disabled
    assert read_adaptive_peak_search_json(view._json_bytes().getvalue()) == _payload()
    assert len(list(csv.DictReader(io.StringIO(view._csv_bytes().getvalue().decode("utf-8-sig"))))) == 2


def test_not_requested_stability_is_missing_not_zero_uncertainty():
    state = _state()
    payload = _payload()
    payload["stability"] = {"status": "not_computed", "requested_samples": 0}
    state.workflow.adaptive_peak_search_results = {"region-a": _sign(payload)}
    view = AdaptivePeakSearchView(state)
    assert "계산되지 않음" in view.evidence.object
    assert "중심 SD (cm⁻¹)" not in view.evidence.object


def test_overlay_and_residual_use_published_native_coordinates_without_refit():
    state = _state()
    payload = _payload()
    state.workflow.adaptive_peak_search_results = {"region-a": payload}
    view = AdaptivePeakSearchView(state)
    assert view.plots.visible
    observed, fitted = view.fit_plot.object.renderers
    residual = view.residual_plot.object.renderers[0]
    native = payload["models"][1]["rows"][0]
    assert observed.data_source.data["x"] == native["x_cm1"]
    assert observed.data_source.data["y"] == native["observed_y"]
    assert fitted.data_source.data["y"] == native["prediction"]
    assert residual.data_source.data["x"] == native["x_cm1"]
    assert residual.data_source.data["y"] == native["standardized_residual"]
    assert view.fit_plot.object.x_range is view.residual_plot.object.x_range
    assert not state.calls and not state.pending
    state.workflow.busy = True
    view.render()
    assert not view.plots.visible


def test_export_round_trip_preserves_evidence_and_csv_missing_values():
    payload = _payload()
    encoded = adaptive_peak_search_json(payload)
    assert read_adaptive_peak_search_json(encoded) == payload
    assert adaptive_peak_search_json(payload) == encoded
    rows = list(csv.DictReader(io.StringIO(adaptive_peak_search_csv(payload).decode("utf-8-sig"))))
    assert rows[0]["aicc"] == ""
    assert rows[0]["evidence_sha256"] == payload["evidence_sha256"]
    assert rows[1]["latent_component_count"] == "1"
    assert json.loads(rows[1]["stability"])["selection_frequency"] == 0.75


def test_initialization_and_background_summaries_preserve_core_values():
    payload = _payload()
    payload["models"][1]["initialization_stability"] = {
        "requested_attempts": 3, "successful_attempts": 2,
        "center_spans_cm1_by_record": [[0.18, 0.04]], "maximum_center_span_cm1": 0.18,
    }
    summary = {
        "choice_id": "pv-2", "maximum_center_span_cm1": 0.42,
        "center_spans_by_record": [{"record_index": 0, "span_cm1": [0.42, None],
                                    "successful_mode_counts": [2, 1]}],
    }
    payload["background_sensitivity"] = {
        "status": "computed", "reference_mode": "linear", "models": [summary],
        "modes_summary": [
            {"mode": "none", "best_choice_id": None, "successful_fit_count": 0,
             "failed_fit_count": 2, "reused_fit_count": 0},
            {"mode": "constant", "best_choice_id": "pv-2", "successful_fit_count": 1,
             "failed_fit_count": 1, "reused_fit_count": 0},
            {"mode": "linear", "best_choice_id": "pv-2", "successful_fit_count": 1,
             "failed_fit_count": 1, "reused_fit_count": 2},
        ],
    }
    state = _state()
    state.workflow.adaptive_peak_search_results = {"region-a": _sign(payload)}
    view = AdaptivePeakSearchView(state)
    assert "0.18" in view.evidence.object
    assert "0.42" in view.evidence.object
    assert all(mode in view.evidence.object for mode in ("none", "constant", "linear"))
    csv_rows = list(csv.DictReader(io.StringIO(view._csv_bytes().getvalue().decode("utf-8-sig"))))
    initialization = json.loads(csv_rows[1]["initialization_stability"])
    assert initialization["maximum_center_span_cm1"] == 0.18
    exported_background = json.loads(csv_rows[1]["background_sensitivity"])
    assert exported_background["model"] == summary
    assert exported_background["modes_summary"][0]["best_choice_id"] is None


def test_exports_reject_nonfinite_or_tampered_evidence():
    payload = _payload()
    payload["models"][0]["aicc"] = float("nan")
    with pytest.raises(ValueError):
        adaptive_peak_search_json(payload)
    payload = _payload()
    payload["policy"]["fit_attempts"] = 22
    with pytest.raises(ValueError, match="evidence digest"):
        adaptive_peak_search_csv(payload)
    envelope = json.loads(adaptive_peak_search_json(_payload()))
    envelope["result_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="export digest"):
        read_adaptive_peak_search_json(json.dumps(envelope))


def test_real_engine_result_exports_and_replays_without_refitting(monkeypatch):
    import sers_core.adaptive_peak_search as engine
    from tests.test_adaptive_peak_search import _fixture

    inputs, region, profile, config = _fixture()
    result = engine.run_adaptive_peak_search(
        inputs, region, profile, replace(config, compare_background_modes=True),
    ).to_dict()
    assert result["background_sensitivity"]["status"] == "computed"

    def forbidden(*args, **kwargs):
        raise AssertionError("Export and replay cannot refit")

    monkeypatch.setattr(engine, "run_adaptive_peak_search", forbidden)
    encoded = adaptive_peak_search_json(result)
    assert read_adaptive_peak_search_json(encoded) == result
    assert adaptive_peak_search_csv(result).decode("utf-8-sig").startswith("region_id,")


def test_model_section_uses_integrated_assessment_without_exploratory_lane():
    state = SessionState()
    try:
        section = ModelSection(state)
        import panel as pn
        assert not hasattr(section, "adaptive_peak_search")
        buttons = section.layout().select(pn.widgets.Button)
        assert section.assess_button in buttons
        assert not any("확장 피크 탐색" in button.label or "Explore peak" in button.label
                       for button in buttons)
    finally:
        state.close()
