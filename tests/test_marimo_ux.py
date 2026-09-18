"""Pure presentation contracts for the three-workspace marimo surface.

These tests cover only the notebook's presentation adapter:
dataclass-sourced defaults, lossless band-row payloads, intake ledger rows and
the notebook's wiring/dependency structure.  No scientific validator, numerical
default, or workflow behaviour is re-implemented or relaxed here.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core import marimo_ux
from sers_core.io import AdmissionEntry, AdmissionResult
from sers_core.marimo_views import potential_raw_preview, raw_preview
from sers_core.potential_response_types import (
    BandRole,
    PotentialResponseSettings,
    canonical_role,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "SERS data analysis marimo.py"
VIEWS = ROOT / "sers_core" / "marimo_views.py"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _Record:
    """Minimal duck-typed stand-in for an admitted native record."""

    def __init__(self, filepath, *, voltage=0.0, metadata=None, spot_folder="SPOT A1"):
        self.filepath = str(filepath)
        self.voltage = voltage
        self.spot_folder = spot_folder
        self.metadata = dict(metadata or {})
        self.wavenumbers = np.linspace(1700.0, 2400.0, 64)
        self.intensities = np.linspace(100.0, 160.0, 64)


def test_settings_field_defaults_come_from_the_installed_dataclass():
    defaults = marimo_ux.settings_field_defaults()
    installed = {
        field.name: field
        for field in dataclasses.fields(PotentialResponseSettings)
        if field.name != "bands"
    }
    assert set(defaults) == set(installed)
    assert defaults["starts"] == 3
    assert defaults["max_nfev"] == 1200
    assert defaults["seed"] == 1337
    assert defaults["window_cm1"] == [1700.0, 2400.0]
    assert defaults["cc_window_cm1"] == [1900.0, 2080.0]
    assert defaults["models"] == ["R", "S", "RS", "R_W", "RS_W", "E3"]
    assert defaults["noise_model"] == "ar1"
    assert defaults["fit_eta"] is True
    assert defaults["fit_asymmetry"] is False
    assert defaults["u0"] is None
    assert defaults["review_input_sha256"] is None
    assert json.loads(json.dumps(defaults, allow_nan=False)) == defaults


def test_model_catalog_covers_every_installed_model_id():
    defaults = marimo_ux.settings_field_defaults()
    assert list(marimo_ux.MODEL_CATALOG) == defaults["models"]
    for meaning in marimo_ux.MODEL_CATALOG.values():
        assert isinstance(meaning, str) and meaning.strip()


def test_role_catalog_is_canonical_and_marks_the_cc_triplet():
    roles = dict(marimo_ux.ROLE_CATALOG)
    for role in roles:
        assert canonical_role(role) == role
    assert marimo_ux.CC_ROLES == ("CC_low", "CC_mid", "CC_high")
    assert set(marimo_ux.CC_ROLES) <= set(roles)
    assert {"CN", "band_2090", "band_2176", "auxiliary"} <= set(roles)
    assert set(marimo_ux.OPTIONAL_ROLES) == set(roles) - set(marimo_ux.CC_ROLES)


def test_band_row_payload_retains_every_band_field():
    payload = marimo_ux.band_row_payload(
        role="custom-shoulder",
        candidate_id="manual-1",
        bounds_cm1=(2100.0, 2150.0),
        confirmed_by="analyst",
        center_mode="quadratic",
        width_mode="split_loglinear",
        origin="manual",
        rationale="visible shoulder",
    )
    assert set(payload) == set(BandRole.to_dict(
        BandRole("CN", "c", (1.0, 2.0), "a")
    ))
    assert payload["role"] == "custom-shoulder"
    assert payload["origin"] == "manual"
    assert payload["rationale"] == "visible shoulder"
    assert payload["bounds_cm1"] == [2100.0, 2150.0]
    restored = BandRole.from_dict(payload)
    assert restored.to_dict() == payload


def test_ordinary_role_row_exposes_the_manual_identity_path_without_json():
    basic = set(marimo_ux.BASIC_ROLE_FIELDS)
    advanced = set(marimo_ux.ADVANCED_ROLE_FIELDS)
    assert set(marimo_ux.ROLE_CONTROL_FIELDS) == basic | advanced
    assert not basic & advanced
    # An undiscovered band (the fixture's ~1998 CC_mid) must be assignable in the
    # ordinary view: manual candidate ID, bounds, reviewer, origin and rationale.
    assert {"candidate", "low", "high", "confirmed_by",
            "origin", "manual_candidate", "rationale"} <= basic
    assert advanced == {"center_mode", "width_mode"}


def _manual_row(**overrides):
    payload = {
        "role": "CC_mid",
        "candidate_value": None,
        "manual_candidate": "manual-cc-mid-1998",
        "origin": "manual",
        "rationale": "1998 cm-1 shoulder confirmed against the raw review",
        "use_candidate_bounds": False,
        "candidate_bounds": {"peak-2170": (2164.0, 2176.0)},
        "low": 1970.0,
        "high": 2022.0,
        "confirmed_by": "analyst",
        "center_mode": "linear",
        "width_mode": "constant",
    }
    payload.update(overrides)
    return marimo_ux.guided_band_row(**payload)


def test_guided_manual_band_keeps_its_own_identity_bounds_and_rationale():
    row = _manual_row()
    assert row["candidate_id"] == "manual-cc-mid-1998"
    assert row["origin"] == "manual"
    assert row["rationale"].startswith("1998 cm-1")
    assert row["bounds_cm1"] == [1970.0, 2022.0]
    assert row["role"] == "CC_mid"
    assert BandRole.from_dict(row).to_dict() == row


def test_guided_rows_never_borrow_or_invent_a_discovered_candidate():
    # A manual identity cannot take a discovered candidate's reviewed bounds.
    with pytest.raises(ValueError):
        _manual_row(use_candidate_bounds=True)
    # A manual identity without a reviewer rationale is rejected, not defaulted.
    with pytest.raises(ValueError):
        _manual_row(rationale="   ")
    # An automatic row with nothing selected never falls back to a nearby peak.
    with pytest.raises(ValueError):
        _manual_row(origin="automatic", manual_candidate="", candidate_value=None)
    # An automatic row keeps exactly the selected candidate and its bounds.
    automatic = _manual_row(origin="automatic", manual_candidate="",
                            candidate_value="peak-2170", rationale="",
                            use_candidate_bounds=True, low=None, high=None)
    assert automatic["candidate_id"] == "peak-2170"
    assert automatic["bounds_cm1"] == [2164.0, 2176.0]
    assert automatic["rationale"] == ""


def test_extra_band_rows_are_parsed_or_rejected_but_never_dropped():
    assert marimo_ux.parse_extra_band_rows("") == ()
    assert marimo_ux.parse_extra_band_rows("   ") == ()
    row = marimo_ux.band_row_payload(
        role="auxiliary-2",
        candidate_id="manual-2",
        bounds_cm1=(2000.0, 2050.0),
        confirmed_by="analyst",
        origin="manual",
        rationale="documented",
    )
    assert marimo_ux.parse_extra_band_rows(json.dumps([row])) == (row,)
    for bad in ("{}", "[1]", "not json", '[{"role": "x"}]'):
        with pytest.raises(ValueError):
            marimo_ux.parse_extra_band_rows(bad)


def test_admission_ledger_rows_account_for_every_discovered_file(tmp_path):
    cohort = tmp_path / "20260917" / "Au"
    (cohort / "SPOT A1").mkdir(parents=True)
    good = cohort / "SPOT A1" / "0.0V.asc"
    bad = cohort / "SPOT A1" / "broken.asc"
    good.write_text("x", encoding="utf-8")
    bad.write_text("x", encoding="utf-8")
    record = _Record(
        good,
        voltage=0.1,
        metadata={
            "voltage_label": "+0.10 V",
            "metal_group_path": "Au",
            "intensity_units": "counts",
        },
    )
    admission = AdmissionResult(
        discovered=(str(good), str(bad)),
        loaded=(AdmissionEntry(str(good), record=record),),
        skipped=(AdmissionEntry(str(bad), reason="unreadable header"),),
    )
    rows = marimo_ux.admission_ledger_rows(admission)
    assert len(rows) == len(admission.discovered)
    required = {
        "file", "status", "cohort", "spot", "voltage", "coverage_cm1",
        "metadata", "reason",
    }
    assert all(required <= set(row) for row in rows)
    loaded_row = next(row for row in rows if row["status"] == "admitted")
    skipped_row = next(row for row in rows if row["status"] == "excluded")
    assert loaded_row["voltage"] == "+0.10 V"
    assert loaded_row["coverage_cm1"] == "1700–2400"
    assert skipped_row["reason"] == "unreadable header"
    assert skipped_row["cohort"] == loaded_row["cohort"]
    counts = marimo_ux.admission_counts(admission)
    assert counts["discovered"] == 2
    assert counts["admitted"] == 1
    assert counts["excluded"] == 1
    assert counts["complete"] is False


def test_cohort_choices_require_explicit_selection_when_mixed(tmp_path):
    first = tmp_path / "expA" / "SPOT A1" / "0.0V.asc"
    second = tmp_path / "expB" / "SPOT B1" / "0.0V.asc"
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_text("x", encoding="utf-8")
    single = marimo_ux.cohort_choices([_Record(first)])
    mixed = marimo_ux.cohort_choices([_Record(first), _Record(second)])
    assert single["mixed"] is False
    assert single["default"] == single["ids"][0]
    assert mixed["mixed"] is True
    assert mixed["default"] is None
    assert len(mixed["ids"]) == 2
    assert set(mixed["labels"].values()) == set(mixed["ids"])


def test_common_coverage_is_the_intersection_of_native_ranges(tmp_path):
    first = _Record(tmp_path / "a.asc")
    second = _Record(tmp_path / "b.asc")
    second.wavenumbers = np.linspace(1800.0, 2300.0, 32)
    assert marimo_ux.common_coverage([first]) == (1700.0, 2400.0)
    assert marimo_ux.common_coverage([first, second]) == (1800.0, 2300.0)
    assert marimo_ux.common_coverage([]) is None
    disjoint = _Record(tmp_path / "c.asc")
    disjoint.wavenumbers = np.linspace(2500.0, 2600.0, 16)
    assert marimo_ux.common_coverage([first, disjoint]) is None


def test_voltage_ledger_separates_applied_potentials_from_ocv(tmp_path):
    applied = _Record(tmp_path / "a.asc", voltage=0.2,
                      metadata={"voltage_label": "+0.20 V", "voltage_kind": "applied"})
    ocv = _Record(tmp_path / "b.asc", voltage=0.0,
                  metadata={"voltage_label": "OCV", "voltage_kind": "ocv"})
    ledger = marimo_ux.voltage_ledger([applied, ocv])
    assert ledger["applied"] == ("+0.20 V",)
    assert ledger["ocv"] == ("OCV",)
    assert ledger["applied_records"] == 1
    assert ledger["ocv_records"] == 1
    empty = marimo_ux.voltage_ledger([])
    assert empty["applied"] == () and empty["ocv"] == ()


def test_spot_summary_status_reports_inclusion_and_sd_availability():
    provenance = {
        "n_spots": 1,
        "selected_spot_ids": ["a::SPOT A1"],
        "excluded_spot_ids": ["a::SPOT A2"],
        "n_selected_records": 4,
        "n_cohort_records": 9,
        "display_mode": "raw",
        "intensity_units": "counts",
        "coverage_cm1": [1700.0, 2400.0],
        "uncertainty": "between_spot_sample_SD_ddof_1_not_SEM_or_CI",
        "unverified_metadata": ["laser_power_mw"],
    }
    status = marimo_ux.summary_status(provenance)
    assert status["n_spots"] == 1
    assert status["sd_available"] is False
    assert status["included_spots"] == 1
    assert status["excluded_spots"] == 1
    assert status["included_records"] == 4
    assert status["cohort_records"] == 9
    assert status["display_mode"] == "raw"
    assert status["units"] == "counts"
    multi = marimo_ux.summary_status({**provenance, "n_spots": 3})
    assert multi["sd_available"] is True


def test_metal_groups_separate_au_and_ag_coverage(tmp_path):
    gold = _Record(tmp_path / "Au" / "a.asc", metadata={"metal_group_path": "Au"})
    silver = _Record(tmp_path / "Ag" / "b.asc", metadata={"metal_group_path": "Ag"})
    silver.wavenumbers = np.linspace(1500.0, 2200.0, 32)
    groups = {row["metal"]: row for row in marimo_ux.metal_groups([gold, silver])}
    assert set(groups) == {"Au", "Ag"}
    assert groups["Au"]["records"] == 1
    assert groups["Au"]["coverage_cm1"] == (1700.0, 2400.0)
    assert groups["Ag"]["coverage_cm1"] == (1500.0, 2200.0)
    assert marimo_ux.metal_groups([gold])[0]["metal"] == "Au"
    unknown = _Record(tmp_path / "x" / "c.asc", metadata={})
    assert marimo_ux.metal_groups([unknown])[0]["metal"] == "unknown"


def test_blocked_reasons_name_one_cause_each_and_clear_when_ready():
    ready = marimo_ux.run_blocked_reason(
        busy=False, form_blocked=False, review={"input_sha256": "a"},
        settings=object(), approved=True,
    )
    assert ready is None
    causes = {
        "busy": marimo_ux.run_blocked_reason(
            busy=True, form_blocked=False, review={"input_sha256": "a"},
            settings=object(), approved=True),
        "form": marimo_ux.run_blocked_reason(
            busy=False, form_blocked=True, review={"input_sha256": "a"},
            settings=object(), approved=True),
        "review": marimo_ux.run_blocked_reason(
            busy=False, form_blocked=False, review=None,
            settings=object(), approved=True),
        "settings": marimo_ux.run_blocked_reason(
            busy=False, form_blocked=False, review={"input_sha256": "a"},
            settings=None, approved=True),
        "approval": marimo_ux.run_blocked_reason(
            busy=False, form_blocked=False, review={"input_sha256": "a"},
            settings=object(), approved=False),
    }
    assert all(reason for reason in causes.values())
    assert len(set(causes.values())) == len(causes)
    assert marimo_ux.export_blocked_reason(busy=False, result=object(), destination="out") is None
    assert marimo_ux.export_blocked_reason(busy=False, result=None, destination="out")
    assert marimo_ux.export_blocked_reason(busy=False, result=object(), destination="  ")
    assert marimo_ux.discover_blocked_reason(busy=False, admission=object(), cohort_id="c") is None
    assert marimo_ux.discover_blocked_reason(busy=False, admission=None, cohort_id=None)
    assert marimo_ux.discover_blocked_reason(busy=False, admission=object(), cohort_id=None)


def test_presentation_files_carry_no_type_ignore_comments():
    for path in (NOTEBOOK, VIEWS, ROOT / "sers_core" / "marimo_ux.py"):
        text = path.read_text(encoding="utf-8")
        assert "type: ignore" not in text, path.name
        assert "type:ignore" not in text, path.name


class _Flow:
    """Minimal stand-in for the workflow's public potential-response surface."""

    def __init__(self):
        self.potential_source = "D:/data"
        self.potential_window_cm1 = (1700.0, 2400.0)
        self.potential_review = {"input_sha256": "a" * 64}
        self.potential_experiments = ("D:/data",)
        self.potential_experiment_id = "D:/data"
        self.potential_records = ()
        self.potential_settings = None
        self.potential_approved = False


def test_potential_input_key_ignores_applied_settings_and_approval():
    flow = _Flow()
    before = marimo_ux.potential_input_key(flow)
    # Applying roles/settings and approving must not move the creator key, or
    # the guided role rows would be rebuilt blank under the analyst.
    flow.potential_settings = object()
    flow.potential_approved = True
    assert marimo_ux.potential_input_key(flow) == before
    # A re-review of identical bytes is also not a rebuild.
    flow.potential_review = dict(flow.potential_review)
    assert marimo_ux.potential_input_key(flow) == before
    # New reviewed input, a new experiment choice, or a new intake do rebuild.
    flow.potential_review = {"input_sha256": "b" * 64}
    assert marimo_ux.potential_input_key(flow) != before
    flow.potential_review = {"input_sha256": "a" * 64}
    flow.potential_experiments = ("D:/data", "D:/other")
    assert marimo_ux.potential_input_key(flow) != before
    flow.potential_experiments = ("D:/data",)
    flow.potential_experiment_id = "D:/other"
    assert marimo_ux.potential_input_key(flow) != before
    flow.potential_experiment_id = "D:/data"
    assert marimo_ux.potential_input_key(flow) == before
    flow.potential_review = None
    assert marimo_ux.potential_input_key(flow) != before


class _Info:
    def __init__(self, path):
        self.path = path


def test_source_selection_never_lets_a_stale_browser_choice_win():
    stale = {"source_mode": "text", "source": "D:/typed/new",
             "browse": [_Info("D:/browsed/old")]}
    selection = marimo_ux.source_selection(stale)
    assert selection["path"] == "D:/typed/new"
    assert selection["mode"] == "text"
    assert selection["error"] is None

    browsing = {"source_mode": "browser", "source": "D:/typed/new",
                "browse": [_Info("D:/browsed/old")]}
    assert marimo_ux.source_selection(browsing)["path"] == "D:/browsed/old"
    assert marimo_ux.source_selection(browsing)["mode"] == "browser"

    # A mode with nothing to use fails explicitly instead of falling back.
    empty_browser = marimo_ux.source_selection(
        {"source_mode": "browser", "source": "D:/typed", "browse": []})
    assert empty_browser["path"] == ""
    assert empty_browser["error"]
    blank_text = marimo_ux.source_selection(
        {"source_mode": "text", "source": "   ", "browse": [_Info("D:/browsed")]})
    assert blank_text["path"] == ""
    assert blank_text["error"]
    assert blank_text["error"] != empty_browser["error"]
    assert set(marimo_ux.SOURCE_MODES.values()) == {"text", "browser"}


def test_warning_headlines_keep_every_warning_and_fold_only_verbose_tails():
    warnings = (
        'baseline_execution:v1:{"convergence":null,"method":"endpoint"}',
        "short warning",
        "x" * 300,
    )
    digest = marimo_ux.warning_digest(warnings)
    assert len(digest["headlines"]) == len(warnings)
    assert digest["headlines"][0] == "baseline_execution:v1"
    assert digest["headlines"][1] == "short warning"
    assert digest["headlines"][2].endswith("…")
    assert len(digest["headlines"][2]) <= 121
    assert digest["abbreviated"] is True
    assert digest["count"] == 3
    plain = marimo_ux.warning_digest(("a", "b"))
    assert plain["headlines"] == ("a", "b")
    assert plain["abbreviated"] is False
    assert marimo_ux.warning_digest(())["count"] == 0


def test_same_source_compares_resolved_paths_not_raw_text(tmp_path):
    import os

    folder = tmp_path / "20260917" / "Au"
    folder.mkdir(parents=True)
    forward = str(folder).replace("\\", "/")
    backward = str(folder).replace("/", "\\")
    # The submitted forward-slash path and the resolved loaded path are the
    # same source; raw string comparison is what wrongly showed 적용 대기.
    assert forward != backward or os.sep == "/"
    assert marimo_ux.same_source(forward, backward) is True
    assert marimo_ux.same_source(forward + "/", backward) is True
    assert marimo_ux.same_source(str(folder), str(folder)) is True
    assert marimo_ux.same_source(forward.upper(), backward) is (
        os.path.normcase("A") == os.path.normcase("a"))
    assert marimo_ux.same_source(str(folder), str(tmp_path / "other")) is False
    assert marimo_ux.same_source("", str(folder)) is False
    assert marimo_ux.same_source(str(folder), "") is False
    assert marimo_ux.same_source("", "") is False


def test_browsed_path_reads_a_server_local_selection_in_either_shape():
    class _Info:
        path = "D:/data/spot"

    assert marimo_ux.browsed_path({"browse": [_Info()]}) == "D:/data/spot"
    assert marimo_ux.browsed_path({"browse": [{"path": "D:/other"}]}) == "D:/other"
    assert marimo_ux.browsed_path({"browse": []}) == ""
    assert marimo_ux.browsed_path({}) == ""
    assert marimo_ux.browsed_path({"browse": None}) == ""


def test_model_choice_labels_follow_the_installed_default_ids():
    installed = marimo_ux.settings_field_defaults()["models"]
    labels = marimo_ux.model_choice_labels(installed)
    assert list(labels.values()) == list(installed)
    assert all(model in label for model, label in zip(installed, labels))
    # An id the catalog does not describe still gets a usable option.
    extra = marimo_ux.model_choice_labels(["R", "Z9"])
    assert list(extra.values()) == ["R", "Z9"]


def _nondefault_settings():
    defaults = marimo_ux.settings_field_defaults()
    payload = {
        **defaults,
        "window_cm1": [1700.0, 2400.0],
        "cc_window_cm1": [1910.0, 2070.0],
        "models": ["RS", "E3"],
        "background": "polynomial_cubic",
        "knot_spacing_cm1": 175.5,
        "baseline_penalty": 2.25,
        "noise_model": "white",
        "starts": 5,
        "max_nfev": 900,
        "seed": 24,
        "noise_max_iterations": 7,
        "noise_tolerance": 5e-5,
        "minimum_points": 9,
        "u0": 0.15,
        "reference_record_id": "record-7",
        "review_input_sha256": "e" * 64,
        "fwhm_bounds_cm1": [3.5, 140.0],
        "slope_bounds_cm1_per_v": [-80.0, 90.0],
        "curvature_bounds_cm1_per_v2": [-70.0, 60.0],
        "width_slope_bounds_per_v": [-1.5, 1.75],
        "q_bounds": [-9.0, 11.0],
        "eta": 0.42,
        "eta_bounds": [0.05, 0.95],
        "fit_eta": False,
        "asymmetry": 0.12,
        "asymmetry_bounds": [-0.8, 0.85],
        "fit_asymmetry": True,
        "bands": [
            {"role": "band_2176", "candidate_id": "manual-2176", "bounds_cm1": [2140.0, 2200.0],
             "confirmed_by": "analyst", "center_mode": "quadratic",
             "width_mode": "split_loglinear", "origin": "manual",
             "rationale": "shoulder confirmed in the raw review"},
            {"role": "CN", "candidate_id": "peak-cn", "bounds_cm1": [2210.0, 2260.0],
             "confirmed_by": "analyst", "center_mode": "linear", "width_mode": "constant",
             "origin": "automatic", "rationale": ""},
            {"role": "custom-shoulder", "candidate_id": "peak-other",
             "bounds_cm1": [1750.0, 1800.0], "confirmed_by": "analyst",
             "center_mode": "free", "width_mode": "loglinear", "origin": "automatic",
             "rationale": ""},
        ],
    }
    return PotentialResponseSettings.from_dict(payload)


def test_settings_form_values_hydrate_from_applied_settings():
    blank = marimo_ux.settings_form_values(None)
    defaults = marimo_ux.settings_field_defaults()
    assert blank["starts"] == defaults["starts"] == 3
    assert blank["max_nfev"] == defaults["max_nfev"] == 1200
    assert blank["u0"] == "" and blank["reference_record_id"] == ""
    assert blank["models"] == defaults["models"]

    hydrated = marimo_ux.settings_form_values(_nondefault_settings())
    assert hydrated["models"] == ["RS", "E3"]
    assert hydrated["starts"] == 5 and hydrated["max_nfev"] == 900 and hydrated["seed"] == 24
    assert hydrated["background"] == "polynomial_cubic"
    assert hydrated["noise_model"] == "white"
    assert hydrated["cc_window_low"] == 1910.0 and hydrated["cc_window_high"] == 2070.0
    assert hydrated["u0"] == "0.15"
    assert hydrated["reference_record_id"] == "record-7"
    assert hydrated["fit_eta"] is False and hydrated["fit_asymmetry"] is True


def test_settings_payload_retains_fields_no_widget_owns():
    settings = _nondefault_settings()
    values = marimo_ux.settings_form_values(settings)
    payload = marimo_ux.settings_payload_from_values(
        values, retained=settings, window_cm1=(1700.0, 2400.0))
    # Widget-free fields survive a guided re-apply instead of snapping back.
    assert payload["fwhm_bounds_cm1"] == [3.5, 140.0]
    assert payload["q_bounds"] == [-9.0, 11.0]
    assert payload["eta_bounds"] == [0.05, 0.95]
    assert payload["asymmetry_bounds"] == [-0.8, 0.85]
    assert payload["width_slope_bounds_per_v"] == [-1.5, 1.75]
    assert payload["curvature_bounds_cm1_per_v2"] == [-70.0, 60.0]
    assert payload["review_input_sha256"] is None
    assert "bands" not in payload
    empty = marimo_ux.settings_payload_from_values(
        marimo_ux.settings_form_values(None), retained=None, window_cm1=(1700.0, 2400.0))
    assert empty["fwhm_bounds_cm1"] == marimo_ux.settings_field_defaults()["fwhm_bounds_cm1"]


def test_role_form_values_hydrate_guided_rows_and_keep_the_rest():
    settings = _nondefault_settings()
    state = marimo_ux.role_form_values(settings, candidate_ids={"peak-cn"})
    values, extras, order = state["values"], state["extras"], state["order"]
    assert set(values) == {role for role, _ in marimo_ux.ROLE_CATALOG}

    manual = values["band_2176"]
    assert manual["use"] is True
    assert manual["origin"] == "manual"
    assert manual["manual_candidate"] == "manual-2176"
    assert manual["candidate"] is None
    assert manual["low"] == 2140.0 and manual["high"] == 2200.0
    assert manual["rationale"] == "shoulder confirmed in the raw review"
    assert manual["center_mode"] == "quadratic"
    assert manual["width_mode"] == "split_loglinear"

    automatic = values["CN"]
    assert automatic["use"] is True and automatic["candidate"] == "peak-cn"
    assert automatic["manual_candidate"] == "" and automatic["origin"] == "automatic"

    assert values["CC_low"]["use"] is False
    assert values["CC_low"]["confirmed_by"] == ""

    # A custom role the guided rows cannot hold is retained verbatim, not dropped.
    assert len(extras) == 1
    assert extras[0]["role"] == "custom-shoulder"
    assert extras[0]["center_mode"] == "free"
    assert order == ("band_2176", "CN", "#0")

    blank = marimo_ux.role_form_values(None, candidate_ids=())
    assert all(row["use"] is False for row in blank["values"].values())
    assert blank["extras"] == () and blank["order"] == ()


def test_automatic_row_whose_candidate_left_the_review_is_retained_as_extra():
    settings = _nondefault_settings()
    state = marimo_ux.role_form_values(settings, candidate_ids=())
    assert state["values"]["CN"]["use"] is False
    assert [row["role"] for row in state["extras"]] == ["CN", "custom-shoulder"]
    assert state["order"] == ("band_2176", "#0", "#1")


def test_ui_round_trip_preserves_every_imported_setting_band_and_order():
    from sers_core.marimo_potential_response_form import (
        POTENTIAL_RESPONSE_FORM_SCHEMA,
        parse_potential_response_form,
    )

    original = _nondefault_settings()
    candidate_ids = {"peak-cn"}
    state = marimo_ux.role_form_values(original, candidate_ids=candidate_ids)
    values = marimo_ux.settings_form_values(original)

    guided = {}
    for role, row in state["values"].items():
        if not row["use"]:
            continue
        guided[role] = marimo_ux.guided_band_row(
            role=role, candidate_value=row["candidate"],
            manual_candidate=row["manual_candidate"], origin=row["origin"],
            rationale=row["rationale"],
            use_candidate_bounds=row["use_candidate_bounds"],
            candidate_bounds={}, low=row["low"], high=row["high"],
            confirmed_by=row["confirmed_by"], center_mode=row["center_mode"],
            width_mode=row["width_mode"])
    extras = marimo_ux.parse_extra_band_rows(
        json.dumps(list(state["extras"]), ensure_ascii=False))
    rows = marimo_ux.assemble_band_rows(guided, extras, state["order"])
    payload = marimo_ux.band_rows_to_form(
        marimo_ux.settings_payload_from_values(
            values, retained=original, window_cm1=original.window_cm1),
        rows, schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
    rebuilt = parse_potential_response_form(
        payload, review_input_sha256=original.review_input_sha256)
    assert rebuilt.to_dict() == original.to_dict()
    assert rebuilt.settings_hash == original.settings_hash


def test_assemble_band_rows_falls_back_to_catalogue_order():
    row = marimo_ux.band_row_payload(
        role="CN", candidate_id="c", bounds_cm1=(1.0, 2.0), confirmed_by="a")
    other = marimo_ux.band_row_payload(
        role="CC_low", candidate_id="d", bounds_cm1=(1.0, 2.0), confirmed_by="a")
    assembled = marimo_ux.assemble_band_rows({"CC_low": other, "CN": row}, (), ())
    assert [item["role"] for item in assembled] == ["CN", "CC_low"]
    extra = {**row, "role": "custom"}
    ordered = marimo_ux.assemble_band_rows({"CN": row}, (extra,), ("#0", "CN"))
    assert [item["role"] for item in ordered] == ["custom", "CN"]


def test_approval_summary_exposes_bound_identities():
    assert marimo_ux.approval_summary(None) == {"approved": False}
    assert marimo_ux.approval_summary(False) == {"approved": False}
    assert marimo_ux.approval_summary(True) == {"approved": True}

    class _Receipt:
        review_input_sha256 = "a" * 64
        settings_sha256 = "b" * 64
        ancillary_bindings_sha256 = "c" * 64
        input_revision = 3

    summary = marimo_ux.approval_summary(_Receipt())
    assert summary["approved"] is True
    assert summary["review_input_sha256"] == "a" * 64
    assert summary["settings_sha256"] == "b" * 64
    assert summary["ancillary_bindings_sha256"] == "c" * 64
    assert summary["input_revision"] == 3


def test_candidate_rows_expose_id_center_and_bounds():
    review = {
        "input_sha256": "d" * 64,
        "window_cm1": [1700.0, 2400.0],
        "candidate_set": {
            "candidates": [
                {
                    "candidate_id": "cand-1",
                    "center_cm1": 2176.25,
                    "width_cm1": 12.5,
                    "support_record_count": 5,
                    "flags": ["weak"],
                }
            ]
        },
    }
    rows = marimo_ux.candidate_rows(review)
    assert len(rows) == 1
    row = rows[0]
    assert row["candidate_id"] == "cand-1"
    assert row["center_cm1"] == 2176.25
    assert row["bounds_cm1"] == (2170.0, 2182.5)
    assert row["flags"] == "weak"
    labels = marimo_ux.candidate_choice_labels(rows)
    assert list(labels) == ["cand-1 · 2176.25 cm⁻¹"]
    assert labels["cand-1 · 2176.25 cm⁻¹"] == "cand-1"
    assert marimo_ux.candidate_rows(None) == ()


def test_metadata_override_payload_only_emits_entered_fields():
    assert marimo_ux.metadata_override_payload({}) == {}
    assert marimo_ux.metadata_override_payload({"electrode_id": "   "}) == {}
    payload = marimo_ux.metadata_override_payload(
        {"electrode_id": "E1", "laser_power_mw": "1.5", "reference_electrode": ""}
    )
    assert payload == {"*": {"electrode_id": "E1", "laser_power_mw": 1.5}}
    assert set(marimo_ux.METADATA_OVERRIDE_FIELDS) >= {
        "electrode_id", "reference_electrode", "laser_power_mw",
        "integration_time_s", "intensity_units",
    }
    with pytest.raises(ValueError):
        marimo_ux.metadata_override_payload({"laser_power_mw": "abc"})


def test_raw_preview_marks_selected_candidate_positions(tmp_path):
    record = _Record(tmp_path / "a.asc")
    plain = raw_preview(record, None)
    marked = raw_preview(record, None, selected_centers=(1900.0, 2176.0))
    assert plain.startswith(PNG_MAGIC) and marked.startswith(PNG_MAGIC)
    assert plain != marked


def test_potential_raw_preview_marks_window_and_role_bounds(tmp_path):
    record = _Record(tmp_path / "b.asc")
    window = potential_raw_preview(record, (1700.0, 2400.0), ())
    with_roles = potential_raw_preview(
        record, (1700.0, 2400.0), (("CN", (2200.0, 2260.0)),)
    )
    assert window.startswith(PNG_MAGIC) and with_roles.startswith(PNG_MAGIC)
    assert window != with_roles


def _notebook_tree() -> ast.Module:
    return ast.parse(NOTEBOOK.read_text(encoding="utf-8"), filename=str(NOTEBOOK))


def _cells(tree: ast.Module):
    return [node for node in tree.body if isinstance(node, ast.FunctionDef)]


def _cell_stores(cell: ast.FunctionDef) -> set[str]:
    return {
        node.id
        for node in ast.walk(cell)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _cell_args(cell: ast.FunctionDef) -> set[str]:
    return {arg.arg for arg in cell.args.args}


def test_notebook_wires_every_integration_seam():
    tree = _notebook_tree()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert {
        "load_native_records",
        "select_native_cohort",
        "discover",
        "load_potential_response_records",
        "select_potential_response_experiment",
        "review_potential_response",
        "apply_reviewed_potential_response_settings",
        "approve_potential_response",
        "run_approved_potential_response",
        "potential_approved",
        "native_admission",
        "native_cohorts",
        "native_cohort_id",
        "potential_experiments",
        "potential_experiment_id",
        "file_browser",
    } <= attributes
    assert {
        "source_form", "potential_form", "export_path", "potential_export_path",
        "potential_bootstrap_replicates", "workspace",
    } <= names
    assert {
        "parse_potential_response_form",
        "potential_response_form_from_settings",
        "new_potential_response_form",
        "POTENTIAL_RESPONSE_FORM_SCHEMA",
        "BASIC_ROLE_FIELDS",
        "ADVANCED_ROLE_FIELDS",
        "guided_band_row",
    } <= (names | attributes)


def _batch_calls(tree):
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "batch" and len(node.args) >= 2
        and isinstance(node.args[1], ast.Dict)
    ]


def _batch_keys(node):
    return {
        key.value for key in node.args[1].keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }


def test_potential_form_has_no_persistent_confirmation_checkbox():
    tree = _notebook_tree()
    keys = set()
    for node in _batch_calls(tree):
        keys |= _batch_keys(node)
    assert "confirm" not in keys
    assert {"assessment_fit_attempts", "assessment_fit_maxfev"} <= keys


def test_assessment_budget_fields_sit_in_a_collapsed_advanced_block():
    tree = _notebook_tree()
    batch = next(node for node in _batch_calls(tree)
                 if {"assessment_fit_attempts", "assessment_fit_maxfev"} <= _batch_keys(node))
    template = next(
        node.value for node in ast.walk(batch.args[0])
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and "{assessment_fit_attempts}" in node.value
    )
    start = template.index("<details")
    end = template.index("</details>")
    for field in ("{assessment_fit_attempts}", "{assessment_fit_maxfev}"):
        assert start < template.index(field) < end, field
    assert "<summary" in template[start:end]
    # The basic path stays outside the collapsed block.
    assert template.index("{source}") < start
    assert "{source_mode}" in template


def test_intake_pending_state_uses_normalized_path_comparison():
    tree = _notebook_tree()
    cell = next(cell for cell in _cells(tree) if "view_intake" in _cell_stores(cell))
    attributes = {
        node.attr for node in ast.walk(cell) if isinstance(node, ast.Attribute)
    }
    assert "same_source" in attributes
    text = ast.unparse(cell)
    assert "_submitted != _loaded" not in text


def test_source_resolution_uses_the_explicit_mode_not_a_stale_fallback():
    tree = _notebook_tree()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "source_selection" in attributes
    assert "browsed_path" not in attributes
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "browsed_path(" not in text
    assert "source_mode" in names | {
        key.value for node in _batch_calls(tree) for key in node.args[1].keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }


def test_notebook_imports_both_owner_seams_directly_without_a_fallback_shim():
    tree = _notebook_tree()
    imported = {
        alias.name
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if node.module == "sers_core.marimo_potential_response_form"
    }
    assert {
        "POTENTIAL_RESPONSE_FORM_SCHEMA", "new_potential_response_form",
        "parse_potential_response_form", "potential_response_form_from_settings",
    } <= imported
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for removed in ("form_seam", "has_seam", "workflow_seam_gaps"):
        assert removed not in names | attributes
        assert not hasattr(marimo_ux, removed)
    assert "getattr" not in names


def test_review_input_identity_drives_the_role_creator_not_settings_or_approval():
    tree = _notebook_tree()
    sync = next(
        cell for cell in _cells(tree)
        if "sync_revision" in _cell_stores(cell) or any(
            isinstance(node, ast.FunctionDef) and node.name == "sync_revision"
            for node in ast.walk(cell))
    )
    domains = {}
    for node in ast.walk(sync):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_bump" and node.args
                and isinstance(node.args[0], ast.Constant)):
            domains[node.args[0].value] = {
                inner.attr for inner in ast.walk(node.args[1])
                if isinstance(inner, ast.Attribute)
            }
    assert "input" in domains, sorted(domains)
    # The creator key is the shared, tested identity helper; it must not be an
    # ad-hoc tuple that could drift back to settings/approval.
    assert "potential_input_key" in domains["input"]
    assert "potential_settings" not in domains["input"]
    assert "potential_approved" not in domains["input"]
    assert "potential_intake_records" not in domains["input"]
    assert {"potential_settings", "potential_approved"} <= domains["review"]


def test_role_and_settings_creators_key_only_on_input_and_hydration():
    tree = _notebook_tree()
    for cell in _cells(tree):
        stores = _cell_stores(cell)
        args = _cell_args(cell)
        if stores & {"potential_role_controls", "potential_settings_controls",
                     "potential_extra_bands"}:
            assert "potential_review_revision" not in args, sorted(stores)
            assert args & {"potential_hydration_revision"}, sorted(stores)
        if "potential_settings_controls" in stores:
            assert "potential_input_revision" not in args


def test_admission_and_review_warnings_are_not_only_collapsed():
    tree = _notebook_tree()
    for attribute in ("warnings", "potential_warnings"):
        cells = [
            cell for cell in _cells(tree)
            if any(isinstance(node, ast.Attribute) and node.attr == attribute
                   and isinstance(node.value, ast.Name) and node.value.id == "workflow"
                   for node in ast.walk(cell))
            and not any(node.name == "sync_revision" for node in ast.walk(cell)
                        if isinstance(node, ast.FunctionDef))
        ]
        assert cells, attribute
        for cell in cells:
            calls = {
                node.func.attr for node in ast.walk(cell)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            }
            assert "callout" in calls, (attribute, sorted(calls))


def test_widget_creator_cells_never_depend_on_polling_or_view_state():
    tree = _notebook_tree()
    forbidden = {
        "heartbeat", "ui_revision", "staged_revision", "potential_result_revision",
        "workspace", "stage", "revision",
    }
    creators = {
        "source_form", "source_browser", "potential_form", "potential_export_path",
        "export_path", "potential_bootstrap_replicates", "potential_bootstrap_seed",
        "potential_settings_controls", "potential_role_controls",
        "potential_extra_bands", "potential_form_json", "workspace", "mean_display",
        "fit_padding", "manual_form", "merge_candidates",
    }
    seen: set[str] = set()
    for cell in _cells(tree):
        stores = _cell_stores(cell) & creators
        if not stores:
            continue
        seen |= stores
        assert not (_cell_args(cell) & forbidden), (sorted(stores), sorted(_cell_args(cell)))
    assert creators <= seen


def test_panel_widget_creators_emit_no_top_level_output():
    """A creator cell must not render its widget outside its workspace panel.

    Only the global header controls own a cell output; every panel-scoped
    widget is displayed by the workspace view that contains it.
    """
    tree = _notebook_tree()
    panel_creators = {
        "source_form", "source_browser", "potential_form", "potential_export_path",
        "export_path", "potential_bootstrap_replicates", "potential_bootstrap_seed",
        "potential_bootstrap_block_size", "potential_bootstrap_model",
        "potential_bootstrap_shared", "potential_settings_controls",
        "potential_role_controls", "potential_extra_bands", "potential_form_json",
        "mean_display", "mean_spots", "fit_padding", "manual_form",
        "merge_candidates", "record_select", "candidate_table", "native_cohort",
        "potential_record_select", "potential_candidate_table",
        "potential_experiment", "gallery_region", "gallery_figure",
    }
    for cell in _cells(tree):
        stores = _cell_stores(cell) & panel_creators
        if not stores:
            continue
        body = [node for node in cell.body if not isinstance(node, ast.Return)]
        assert body, sorted(stores)
        assert not isinstance(body[-1], ast.Expr), sorted(stores)


def test_result_figure_cells_are_not_regenerated_by_polling():
    tree = _notebook_tree()
    for cell in _cells(tree):
        used = {
            node.id for node in ast.walk(cell)
            if isinstance(node, ast.Name)
        }
        if not used & {"gallery_preview", "build_potential_response_figures"}:
            continue
        assert not (_cell_args(cell) & {"heartbeat", "ui_revision"})


def test_workspace_selection_never_reaches_the_workflow():
    tree = _notebook_tree()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "workflow"):
            continue
        used = {
            inner.id for argument in [*node.args, *(kw.value for kw in node.keywords)]
            for inner in ast.walk(argument) if isinstance(inner, ast.Name)
        }
        assert not (used & {"workspace", "stage", "advanced"}), ast.dump(func)
