"""Pure presentation contracts for the three-workspace console surface.

These tests cover only the framework-free presentation adapter:
dataclass-sourced defaults, lossless band-row payloads, intake ledger rows and
blocked-action reasons.  No scientific validator, numerical default, or
workflow behaviour is re-implemented or relaxed here.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core import workspace_ux
from sers_core.io import AdmissionEntry, AdmissionResult
from sers_core.preview_views import potential_raw_preview, raw_preview
from sers_core.potential_response_types import (
    BandRole,
    PotentialResponseSettings,
    canonical_role,
)

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ROOT / "sers_core" / "preview_views.py"
UX = ROOT / "sers_core" / "workspace_ux.py"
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


@pytest.mark.parametrize(("units", "paths", "expected"), [
    ((" photons ", "photons"), ("a.asc", "b.asc"), "photons"),
    (("counts", "counts"), ("a.asc", "b.asc"), "counts"),
    ((None, "counts"), ("a.asc",), "단위 미상"),
    (("", ""), ("a.asc",), "단위 미상"),
    (("counts", "photons"), ("a.asc",), "단위 미상"),
    (("unknown", "unknown"), ("a.asc",), "단위 미상"),
    (("units unknown", "units unknown"), ("a.asc",), "단위 미상"),
    (("단위 미상", "단위 미상"), ("a.asc",), "단위 미상"),
    (("counts", "counts"), ("missing.asc",), "단위 미상"),
    ((), (), "단위 미상"),
])
def test_result_intensity_unit_requires_shared_provenance_and_row_paths(units, paths, expected):
    records = [_Record(f"{letter}.asc", metadata=(
        {"intensity_units": unit} if unit is not None else {}
    )) for letter, unit in zip("ab", units)]
    assert workspace_ux.result_intensity_unit(records, paths) == expected


def test_unknown_intensity_unit_is_a_stable_value_shown_in_the_active_language(
    request,
):
    # The returned value is data other modules compare; it never follows the
    # interface language.  Only its display does.
    assert workspace_ux.UNKNOWN_INTENSITY_UNIT == "단위 미상"
    assert workspace_ux.result_intensity_unit([], ()) == workspace_ux.UNKNOWN_INTENSITY_UNIT
    for sentinel in (workspace_ux.UNKNOWN_INTENSITY_UNIT, "unknown", "units unknown"):
        assert workspace_ux.display_intensity_unit(sentinel) == "units unknown"
    assert workspace_ux.display_intensity_unit("counts") == "counts"
    assert workspace_ux.display_intensity_unit("photons") == "photons"
    request.getfixturevalue("korean_interface")
    assert workspace_ux.result_intensity_unit([], ()) == "단위 미상"
    assert workspace_ux.display_intensity_unit("units unknown") == "단위 미상"
    assert workspace_ux.display_intensity_unit("counts") == "counts"


def test_settings_field_defaults_come_from_the_installed_dataclass():
    defaults = workspace_ux.settings_field_defaults()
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
    defaults = workspace_ux.settings_field_defaults()
    assert list(workspace_ux.MODEL_CATALOG) == defaults["models"]
    for meaning in workspace_ux.MODEL_CATALOG.values():
        assert isinstance(meaning, str) and meaning.strip()
    catalog = workspace_ux.model_catalog()
    assert list(catalog) == defaults["models"]
    assert all(meaning.strip() and meaning != workspace_ux.MODEL_CATALOG[model]
               for model, meaning in catalog.items())


def test_model_and_role_catalogs_follow_the_active_language(korean_interface):
    assert workspace_ux.model_catalog() == workspace_ux.MODEL_CATALOG
    assert workspace_ux.role_catalog() == workspace_ux.ROLE_CATALOG
    assert workspace_ux.source_modes() == workspace_ux.SOURCE_MODES


def test_role_catalog_is_canonical_and_marks_the_cc_triplet():
    roles = dict(workspace_ux.ROLE_CATALOG)
    for role in roles:
        assert canonical_role(role) == role
    assert workspace_ux.CC_ROLES == ("CC_low", "CC_mid", "CC_high")
    assert set(workspace_ux.CC_ROLES) <= set(roles)
    assert {"CN", "band_2090", "band_2176", "auxiliary"} <= set(roles)
    assert set(workspace_ux.OPTIONAL_ROLES) == set(roles) - set(workspace_ux.CC_ROLES)
    localized = workspace_ux.role_catalog()
    assert [role for role, _ in localized] == [role for role, _ in workspace_ux.ROLE_CATALOG]
    assert dict(localized)["CC_mid"] == "CC triplet · middle component (all three required)"


def test_band_row_payload_retains_every_band_field():
    payload = workspace_ux.band_row_payload(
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
    basic = set(workspace_ux.BASIC_ROLE_FIELDS)
    advanced = set(workspace_ux.ADVANCED_ROLE_FIELDS)
    assert set(workspace_ux.ROLE_CONTROL_FIELDS) == basic | advanced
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
    return workspace_ux.guided_band_row(**payload)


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
    assert workspace_ux.parse_extra_band_rows("") == ()
    assert workspace_ux.parse_extra_band_rows("   ") == ()
    row = workspace_ux.band_row_payload(
        role="auxiliary-2",
        candidate_id="manual-2",
        bounds_cm1=(2000.0, 2050.0),
        confirmed_by="analyst",
        origin="manual",
        rationale="documented",
    )
    assert workspace_ux.parse_extra_band_rows(json.dumps([row])) == (row,)
    for bad in ("{}", "[1]", "not json", '[{"role": "x"}]'):
        with pytest.raises(ValueError):
            workspace_ux.parse_extra_band_rows(bad)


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
    rows = workspace_ux.admission_ledger_rows(admission)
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
    counts = workspace_ux.admission_counts(admission)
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
    single = workspace_ux.cohort_choices([_Record(first)])
    mixed = workspace_ux.cohort_choices([_Record(first), _Record(second)])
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
    assert workspace_ux.common_coverage([first]) == (1700.0, 2400.0)
    assert workspace_ux.common_coverage([first, second]) == (1800.0, 2300.0)
    assert workspace_ux.common_coverage([]) is None
    disjoint = _Record(tmp_path / "c.asc")
    disjoint.wavenumbers = np.linspace(2500.0, 2600.0, 16)
    assert workspace_ux.common_coverage([first, disjoint]) is None


def test_voltage_ledger_classifies_four_disjoint_categories_without_mutation(tmp_path):
    evidence = (
        ("zero.asc", 0.0, {"voltage_label": "0 V", "voltage_kind": "applied",
                            "is_voltage_applied": True}, "applied"),
        ("ocv.asc", 0.0, {"voltage_label": "OCV", "voltage_kind": "ocv",
                           "is_voltage_applied": False}, "ocv"),
        ("none.asc", 0.0, {"voltage_label": "none", "voltage_kind": "none",
                            "is_voltage_applied": False}, "non_applied"),
        ("no-kind.asc", 0.0, {"is_voltage_applied": False}, "non_applied"),
        ("none-unknown.asc", 0.0, {"voltage_label": "unknown", "voltage_kind": "none",
                                    "is_voltage_applied": False}, "unknown"),
        ("unknown.asc", 0.0, {"voltage_kind": "unknown",
                               "is_voltage_applied": False}, "unknown"),
        ("ambiguous.asc", 0.0, {"voltage_label": "ambiguous",
                                 "is_voltage_applied": True, "voltage_kind": "applied"}, "unknown"),
        ("conflict.asc", 0.0, {"voltage_kind": "ocv",
                                "is_voltage_applied": True}, "unknown"),
        ("missing.asc", 0.0, {}, "unknown"),
    )
    records = [_Record(tmp_path / name, voltage=voltage, metadata=metadata)
               for name, voltage, metadata, _ in evidence]
    original_metadata = [dict(record.metadata) for record in records]
    ledger = workspace_ux.voltage_ledger(records)
    categories = ("applied", "ocv", "non_applied", "unknown")
    assert {category: ledger[f"{category}_records"] for category in categories} == {
        "applied": 1, "ocv": 1, "non_applied": 2, "unknown": 5,
    }
    for category in categories:
        assert set(ledger[f"{category}_record_ids"]) == {
            str(tmp_path / name) for name, _, _, expected in evidence
            if expected == category
        }
        assert len(ledger[f"{category}_record_ids"]) == ledger[f"{category}_records"]
    assert sum(ledger[f"{category}_records"] for category in categories) == len(records)
    assert ledger["applied"] == ("0 V",)
    assert ledger["ocv"] == ("OCV",)
    assert [record.metadata for record in records] == original_metadata
    empty = workspace_ux.voltage_ledger([])
    assert all(empty[f"{category}_records"] == 0 and
               empty[f"{category}_record_ids"] == () for category in categories)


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
    status = workspace_ux.summary_status(provenance)
    assert status["n_spots"] == 1
    assert status["sd_available"] is False
    assert status["included_spots"] == 1
    assert status["excluded_spots"] == 1
    assert status["included_records"] == 4
    assert status["cohort_records"] == 9
    assert status["display_mode"] == "raw"
    assert status["units"] == "counts"
    multi = workspace_ux.summary_status({**provenance, "n_spots": 3})
    assert multi["sd_available"] is True


def test_metal_groups_separate_au_and_ag_coverage(tmp_path):
    gold = _Record(tmp_path / "Au" / "a.asc", metadata={"metal_group_path": "Au"})
    silver = _Record(tmp_path / "Ag" / "b.asc", metadata={"metal_group_path": "Ag"})
    silver.wavenumbers = np.linspace(1500.0, 2200.0, 32)
    groups = {row["metal"]: row for row in workspace_ux.metal_groups([gold, silver])}
    assert set(groups) == {"Au", "Ag"}
    assert groups["Au"]["records"] == 1
    assert groups["Au"]["coverage_cm1"] == (1700.0, 2400.0)
    assert groups["Ag"]["coverage_cm1"] == (1500.0, 2200.0)
    assert workspace_ux.metal_groups([gold])[0]["metal"] == "Au"
    unknown = _Record(tmp_path / "x" / "c.asc", metadata={})
    assert workspace_ux.metal_groups([unknown])[0]["metal"] == "unknown"


def test_blocked_reasons_name_one_cause_each_and_clear_when_ready():
    ready = workspace_ux.run_blocked_reason(
        busy=False, form_blocked=False, review={"input_sha256": "a"},
        settings=object(), approved=True,
    )
    assert ready is None
    causes = {
        "busy": workspace_ux.run_blocked_reason(
            busy=True, form_blocked=False, review={"input_sha256": "a"},
            settings=object(), approved=True),
        "form": workspace_ux.run_blocked_reason(
            busy=False, form_blocked=True, review={"input_sha256": "a"},
            settings=object(), approved=True),
        "review": workspace_ux.run_blocked_reason(
            busy=False, form_blocked=False, review=None,
            settings=object(), approved=True),
        "settings": workspace_ux.run_blocked_reason(
            busy=False, form_blocked=False, review={"input_sha256": "a"},
            settings=None, approved=True),
        "approval": workspace_ux.run_blocked_reason(
            busy=False, form_blocked=False, review={"input_sha256": "a"},
            settings=object(), approved=False),
    }
    assert all(reason for reason in causes.values())
    assert len(set(causes.values())) == len(causes)
    assert workspace_ux.export_blocked_reason(busy=False, result=object(), destination="out") is None
    assert workspace_ux.export_blocked_reason(busy=False, result=None, destination="out")
    assert workspace_ux.export_blocked_reason(busy=False, result=object(), destination="  ")
    assert workspace_ux.discover_blocked_reason(busy=False, admission=object(), cohort_id="c") is None
    assert workspace_ux.discover_blocked_reason(busy=False, admission=None, cohort_id=None)
    assert workspace_ux.discover_blocked_reason(busy=False, admission=object(), cohort_id=None)


def test_presentation_files_carry_no_type_ignore_comments():
    for path in (VIEWS, UX):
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
    before = workspace_ux.potential_input_key(flow)
    # Applying roles/settings and approving must not move the creator key, or
    # the guided role rows would be rebuilt blank under the analyst.
    flow.potential_settings = object()
    flow.potential_approved = True
    assert workspace_ux.potential_input_key(flow) == before
    # A re-review of identical bytes is also not a rebuild.
    flow.potential_review = dict(flow.potential_review)
    assert workspace_ux.potential_input_key(flow) == before
    # New reviewed input, a new experiment choice, or a new intake do rebuild.
    flow.potential_review = {"input_sha256": "b" * 64}
    assert workspace_ux.potential_input_key(flow) != before
    flow.potential_review = {"input_sha256": "a" * 64}
    flow.potential_experiments = ("D:/data", "D:/other")
    assert workspace_ux.potential_input_key(flow) != before
    flow.potential_experiments = ("D:/data",)
    flow.potential_experiment_id = "D:/other"
    assert workspace_ux.potential_input_key(flow) != before
    flow.potential_experiment_id = "D:/data"
    assert workspace_ux.potential_input_key(flow) == before
    flow.potential_review = None
    assert workspace_ux.potential_input_key(flow) != before


class _Info:
    def __init__(self, path):
        self.path = path


def test_source_selection_never_lets_a_stale_browser_choice_win():
    stale = {"source_mode": "text", "source": "D:/typed/new",
             "browse": [_Info("D:/browsed/old")]}
    selection = workspace_ux.source_selection(stale)
    assert selection["path"] == "D:/typed/new"
    assert selection["mode"] == "text"
    assert selection["error"] is None

    browsing = {"source_mode": "browser", "source": "D:/typed/new",
                "browse": [_Info("D:/browsed/old")]}
    assert workspace_ux.source_selection(browsing)["path"] == "D:/browsed/old"
    assert workspace_ux.source_selection(browsing)["mode"] == "browser"

    # A mode with nothing to use fails explicitly instead of falling back.
    empty_browser = workspace_ux.source_selection(
        {"source_mode": "browser", "source": "D:/typed", "browse": []})
    assert empty_browser["path"] == ""
    assert empty_browser["error"]
    blank_text = workspace_ux.source_selection(
        {"source_mode": "text", "source": "   ", "browse": [_Info("D:/browsed")]})
    assert blank_text["path"] == ""
    assert blank_text["error"]
    assert blank_text["error"] != empty_browser["error"]
    assert set(workspace_ux.SOURCE_MODES.values()) == {"text", "browser"}
    assert workspace_ux.source_modes() == {
        "Typed path": "text",
        "File browser selection (server-local)": "browser",
    }


def test_warning_headlines_keep_every_warning_and_fold_only_verbose_tails():
    warnings = (
        'baseline_execution:v1:{"convergence":null,"method":"endpoint"}',
        "short warning",
        "x" * 300,
    )
    digest = workspace_ux.warning_digest(warnings)
    assert len(digest["headlines"]) == len(warnings)
    assert digest["headlines"][0] == "baseline_execution:v1"
    assert digest["headlines"][1] == "short warning"
    assert digest["headlines"][2].endswith("…")
    assert len(digest["headlines"][2]) <= 121
    assert digest["abbreviated"] is True
    assert digest["count"] == 3
    plain = workspace_ux.warning_digest(("a", "b"))
    assert plain["headlines"] == ("a", "b")
    assert plain["abbreviated"] is False
    assert workspace_ux.warning_digest(())["count"] == 0


@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [
        ("cm1", 2221.3456, "2,221.35 cm⁻¹"),
        ("cm1_per_v", -0.1234, "-0.123 cm⁻¹/V"),
        ("voltage", -0.45, "-0.450 V"),
        ("counts", 12345.6, "12,346 counts"),
        ("area", 12345.67, "12,345.7 counts·cm⁻¹"),
        ("chi2", 0.012345, "0.0123"),
        ("ic", -123.456, "-123.5"),
        ("delta_ic", 1.23456, "1.23"),
        ("percent", 0.8, "80.0%"),
    ],
)
def test_korean_number_formatter_uses_display_units_and_rounding(kind, value, expected):
    assert workspace_ux.format_number_ko(value, kind) == expected


def test_number_formatter_never_turns_missing_values_into_zero():
    assert workspace_ux.format_number_ko(None, "cm1") == "not computable"
    assert workspace_ux.format_number_ko(float("nan"), "counts") == "not computable"
    assert workspace_ux.format_number_ko(float("inf"), "uncertainty") == "no uncertainty"


@pytest.mark.parametrize(("value", "error", "unit", "expected"), [
    (0.234567, 0.000234, "photons", ("0.23457 photons", "0.00023 photons")),
    (2240.123456, 0.000123, "cm⁻¹", ("2240.12346 cm⁻¹", "0.00012 cm⁻¹")),
    (0.012345, 0.0000123, "units unknown·cm⁻¹",
     ("0.012345 units unknown·cm⁻¹", "0.000012 units unknown·cm⁻¹")),
    (1.23456, None, "counts", ("1.23 counts", "no uncertainty")),
    (1.23456, -1.0, "counts", ("1.23 counts", "no uncertainty")),
    (1.23456, float("nan"), "counts", ("1.23 counts", "no uncertainty")),
    (1.23456, 0.0, "", ("1.23", "0")),
    (None, 0.123, "cm⁻¹", ("not computable", "0.12 cm⁻¹")),
])
def test_measurement_display_pairs_precision_without_inventing_uncertainty(
        value, error, unit, expected):
    assert workspace_ux.format_measurement_ko(value, error, unit) == expected


def test_measurement_display_localizes_only_unavailable_values(korean_interface):
    assert workspace_ux.format_measurement_ko(None, None, "counts") == (
        "계산 불가", "불확도 없음")
    assert workspace_ux.format_measurement_ko(0.234567, 0.000234, "photons") == (
        "0.23457 photons", "0.00023 photons")


def test_korean_number_formatter_never_turns_missing_values_into_zero(korean_interface):
    assert workspace_ux.format_number_ko(None, "cm1") == "계산 불가"
    assert workspace_ux.format_number_ko(float("nan"), "counts") == "계산 불가"
    assert workspace_ux.format_number_ko(float("inf"), "uncertainty") == "불확도 없음"
    # Numeric formatting itself never depends on the language.
    assert workspace_ux.format_number_ko(2221.3456, "cm1") == "2,221.35 cm⁻¹"


_STATUS_CASES = (
    ("shell", "BUSY", "Busy", "계산"),
    ("admission", "admitted", "Loaded", "불러"),
    ("recommendation", "recommended", "AICc", "AICc"),
    ("recommendation", "review_required_no_finite_aicc", "Review", "검토"),
    ("recommendation", "fit_failed", "region", "영역"),
    ("recommendation", "ambiguous", "Review", "검토"),
    ("recommendation", "no_eligible_model", "region", "영역"),
    ("batch", "completed_review_required", "Review", "검토"),
    ("fit", "fit_success", "Fit", "피팅"),
    ("c_model", "not_attempted", "attempted", "시도"),
)


@pytest.mark.parametrize(("domain", "code", "token", "_ko"), _STATUS_CASES)
def test_status_formatter_covers_the_published_domains(domain, code, token, _ko):
    assert token in workspace_ux.format_status_ko(domain, code)
    unknown = workspace_ux.format_status_ko(domain, "raw-unknown-status")
    assert "raw-unknown-status" in unknown


@pytest.mark.parametrize(("domain", "code", "_en", "token"), _STATUS_CASES)
def test_korean_status_formatter_covers_the_published_domains(
    domain, code, _en, token, korean_interface,
):
    assert token in workspace_ux.format_status_ko(domain, code)
    unknown = workspace_ux.format_status_ko(domain, "raw-unknown-status")
    assert "raw-unknown-status" in unknown


def test_korean_warning_formatter_parses_discovery_codes_without_losing_raw_data():
    names = {"record-1": r"D:\\data\\SPOT A1\\sample.asc"}
    raw = "baseline:arpls:record-1:nonconverged:iteration_limit"
    rendered = workspace_ux.format_warning_ko(raw, record_name_by_id=names)
    assert "sample.asc" in rendered.headline_ko
    assert rendered.raw == raw
    assert rendered.severity == "warning"

    execution = workspace_ux.format_warning_ko(
        'baseline_execution:v1:{"convergence":false,"method":"arpls",'
        '"record_id":"record-1","reason":"nonconverged:iteration_limit",'
        '"role":"primary","state":"completed","termination":"iteration_limit"}',
        record_name_by_id=names,
    )
    assert "sample.asc" in execution.headline_ko

    ranges = workspace_ux.format_warning_ko(
        "full_shared_spectral_range:lower=2200:upper=2280"
    )
    assert "2,200.00" in ranges.detail_ko
    assert "2,280.00" in ranges.detail_ko

    limited = workspace_ux.format_warning_ko(
        "candidate_limit_applied:eligible=12:retained=5"
    )
    assert "12" in limited.detail_ko and "5" in limited.detail_ko

    filtered = workspace_ux.format_warning_ko(
        "candidate_filter_applied:lower=2200:upper=2280:retained=2:discovered=5"
    )
    assert "2" in filtered.detail_ko

    for warning in (
        "record:record-1:insufficient_search_points",
        "relative_prominence_filter_applied:scale=within_record:minimum_fraction=0.2",
        "challenge:snip:count_mismatch:primary=2:challenger=3:matched=1",
        "candidate_filter_empty:review_filter_or_select_manual_region",
        "no_candidates_found:manual_or_fallback_region_review_required",
    ):
        item = workspace_ux.format_warning_ko(warning, record_name_by_id=names)
        assert item.raw == warning
        assert item.headline_ko

    unknown = workspace_ux.format_warning_ko("raw-warning-code")
    assert unknown.raw == "raw-warning-code"
    assert unknown.headline_ko == "Candidate search warning"


def test_korean_warning_formatter_keeps_the_korean_wording(korean_interface):
    names = {"record-1": r"D:\\data\\SPOT A1\\sample.asc"}
    rendered = workspace_ux.format_warning_ko(
        "baseline:arpls:record-1:nonconverged:iteration_limit",
        record_name_by_id=names,
    )
    assert rendered.headline_ko == "sample.asc: arPLS 배경 보정 경고"
    assert rendered.detail_ko == "배경 보정이 수렴하지 않았습니다 (종료: iteration_limit)."
    ranges = workspace_ux.format_warning_ko(
        "full_shared_spectral_range:lower=2200:upper=2280"
    )
    assert ranges.detail_ko == "후보 탐색에 사용한 공통 관측 범위는 2,200.00–2,280.00 cm⁻¹입니다."
    assert workspace_ux.format_warning_ko("raw-warning-code").headline_ko == "후보 탐색 경고"


def test_korean_candidate_and_rejection_formatters_keep_unknown_codes_visible():
    flags = (
        "edge", "plateau", "suspected_overlap", "possible_saturation",
        "baseline_sensitive", "width_unavailable", "irregular_grid",
    )
    assert all(workspace_ux.format_candidate_flag_ko(flag) for flag in flags)
    assert "raw-flag" in workspace_ux.format_candidate_flag_ko("raw-flag")

    known = workspace_ux.format_rejection_ko("width_out_of_bounds")
    assert known.raw == "width_out_of_bounds"
    assert known.headline_ko
    unknown = workspace_ux.format_rejection_ko("raw-rejection-code")
    assert unknown.raw == "raw-rejection-code"
    assert "raw-rejection-code" in unknown.headline_ko
    assert known.headline_ko == "Width out of bounds"
    assert workspace_ux.format_candidate_flag_ko("plateau") == "The peak top is flat."


def test_korean_candidate_and_rejection_formatters_keep_the_korean_wording(
    korean_interface,
):
    from sers_core.rejection_catalog import describe_rejection

    info = describe_rejection("width_out_of_bounds")
    known = workspace_ux.format_rejection_ko("width_out_of_bounds")
    assert known.headline_ko == info.label_ko
    assert known.detail_ko == f"{info.explanation_ko} {info.suggested_action_ko}"
    unknown = workspace_ux.format_rejection_ko("raw-rejection-code")
    assert unknown.headline_ko == "미분류 피팅 경고 (raw-rejection-code)"
    assert workspace_ux.format_candidate_flag_ko("plateau") == "피크 정상부가 평평합니다."
    assert "raw-flag" in workspace_ux.format_candidate_flag_ko("raw-flag")


def test_korean_path_and_review_binding_formatters_keep_details_separate():
    path = r"D:\\analysis\\root\\experiment\\SPOT A1"
    breadcrumb = workspace_ux.format_path_breadcrumb_ko(path, r"D:\\analysis\\root")
    assert breadcrumb == "experiment > SPOT A1"
    assert "D:" not in breadcrumb

    notice = workspace_ux.format_path_notice_ko(path)
    assert "SPOT A1" in notice
    assert "D:" not in notice

    hashes = {"result_sha256": "a" * 64, "evidence_sha256": "b" * 64}
    binding = workspace_ux.format_review_binding_ko({**hashes, "domain": "A"})
    assert binding["details"] == hashes
    assert binding["hashes"] == hashes
    assert "result" in binding["conclusion_ko"]
    assert notice == "Saved: SPOT A1"


def test_korean_path_and_review_binding_wording(korean_interface):
    hashes = {"result_sha256": "a" * 64, "evidence_sha256": "b" * 64}
    binding = workspace_ux.format_review_binding_ko({**hashes, "domain": "A"})
    assert "결과" in binding["conclusion_ko"]
    assert workspace_ux.format_path_notice_ko(r"D:\\x\\SPOT A1") == "저장됨: SPOT A1"
    assert workspace_ux.format_path_breadcrumb_ko("", "") == "경로 없음"


def test_same_source_compares_resolved_paths_not_raw_text(tmp_path):
    import os

    folder = tmp_path / "20260917" / "Au"
    folder.mkdir(parents=True)
    forward = str(folder).replace("\\", "/")
    backward = str(folder).replace("/", "\\")
    # The submitted forward-slash path and the resolved loaded path are the
    # same source; raw string comparison is what wrongly showed 적용 대기.
    assert forward != backward or os.sep == "/"
    assert workspace_ux.same_source(forward, backward) is True
    assert workspace_ux.same_source(forward + "/", backward) is True
    assert workspace_ux.same_source(str(folder), str(folder)) is True
    assert workspace_ux.same_source(forward.upper(), backward) is (
        os.path.normcase("A") == os.path.normcase("a"))
    assert workspace_ux.same_source(str(folder), str(tmp_path / "other")) is False
    assert workspace_ux.same_source("", str(folder)) is False
    assert workspace_ux.same_source(str(folder), "") is False
    assert workspace_ux.same_source("", "") is False


def test_browsed_path_reads_a_server_local_selection_in_either_shape():
    class _Info:
        path = "D:/data/spot"

    assert workspace_ux.browsed_path({"browse": [_Info()]}) == "D:/data/spot"
    assert workspace_ux.browsed_path({"browse": [{"path": "D:/other"}]}) == "D:/other"
    assert workspace_ux.browsed_path({"browse": []}) == ""
    assert workspace_ux.browsed_path({}) == ""
    assert workspace_ux.browsed_path({"browse": None}) == ""


def test_model_choice_labels_follow_the_installed_default_ids():
    installed = workspace_ux.settings_field_defaults()["models"]
    labels = workspace_ux.model_choice_labels(installed)
    assert list(labels.values()) == list(installed)
    assert all(model in label for model, label in zip(installed, labels))
    # An id the catalog does not describe still gets a usable option.
    extra = workspace_ux.model_choice_labels(["R", "Z9"])
    assert list(extra.values()) == ["R", "Z9"]
    assert "Z9 · no description registered" in extra


def test_blocked_reasons_and_analyst_errors_follow_the_active_language(request):
    english = workspace_ux.export_blocked_reason(busy=False, result=None, destination="out")
    assert english == "There is no result to save. Run the analysis first."
    with pytest.raises(ValueError, match="must be a JSON array"):
        workspace_ux.parse_extra_band_rows("{}")
    request.getfixturevalue("korean_interface")
    assert workspace_ux.export_blocked_reason(
        busy=False, result=None, destination="out",
    ) == "저장할 결과가 없습니다. 먼저 분석을 실행하세요."
    with pytest.raises(ValueError, match="JSON 배열이어야"):
        workspace_ux.parse_extra_band_rows("{}")


def _nondefault_settings():
    defaults = workspace_ux.settings_field_defaults()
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
    blank = workspace_ux.settings_form_values(None)
    defaults = workspace_ux.settings_field_defaults()
    assert blank["starts"] == defaults["starts"] == 3
    assert blank["max_nfev"] == defaults["max_nfev"] == 1200
    assert blank["u0"] == "" and blank["reference_record_id"] == ""
    assert blank["models"] == defaults["models"]

    hydrated = workspace_ux.settings_form_values(_nondefault_settings())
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
    values = workspace_ux.settings_form_values(settings)
    payload = workspace_ux.settings_payload_from_values(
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
    empty = workspace_ux.settings_payload_from_values(
        workspace_ux.settings_form_values(None), retained=None, window_cm1=(1700.0, 2400.0))
    assert empty["fwhm_bounds_cm1"] == workspace_ux.settings_field_defaults()["fwhm_bounds_cm1"]


def test_role_form_values_hydrate_guided_rows_and_keep_the_rest():
    settings = _nondefault_settings()
    state = workspace_ux.role_form_values(settings, candidate_ids={"peak-cn"})
    values, extras, order = state["values"], state["extras"], state["order"]
    assert set(values) == {role for role, _ in workspace_ux.ROLE_CATALOG}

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

    blank = workspace_ux.role_form_values(None, candidate_ids=())
    assert all(row["use"] is False for row in blank["values"].values())
    assert blank["extras"] == () and blank["order"] == ()


def test_automatic_row_whose_candidate_left_the_review_is_retained_as_extra():
    settings = _nondefault_settings()
    state = workspace_ux.role_form_values(settings, candidate_ids=())
    assert state["values"]["CN"]["use"] is False
    assert [row["role"] for row in state["extras"]] == ["CN", "custom-shoulder"]
    assert state["order"] == ("band_2176", "#0", "#1")


def test_ui_round_trip_preserves_every_imported_setting_band_and_order():
    from sers_core.potential_response_form import (
        POTENTIAL_RESPONSE_FORM_SCHEMA,
        parse_potential_response_form,
    )

    original = _nondefault_settings()
    candidate_ids = {"peak-cn"}
    state = workspace_ux.role_form_values(original, candidate_ids=candidate_ids)
    values = workspace_ux.settings_form_values(original)

    guided = {}
    for role, row in state["values"].items():
        if not row["use"]:
            continue
        guided[role] = workspace_ux.guided_band_row(
            role=role, candidate_value=row["candidate"],
            manual_candidate=row["manual_candidate"], origin=row["origin"],
            rationale=row["rationale"],
            use_candidate_bounds=row["use_candidate_bounds"],
            candidate_bounds={}, low=row["low"], high=row["high"],
            confirmed_by=row["confirmed_by"], center_mode=row["center_mode"],
            width_mode=row["width_mode"])
    extras = workspace_ux.parse_extra_band_rows(
        json.dumps(list(state["extras"]), ensure_ascii=False))
    rows = workspace_ux.assemble_band_rows(guided, extras, state["order"])
    payload = workspace_ux.band_rows_to_form(
        workspace_ux.settings_payload_from_values(
            values, retained=original, window_cm1=original.window_cm1),
        rows, schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
    rebuilt = parse_potential_response_form(
        payload, review_input_sha256=original.review_input_sha256)
    assert rebuilt.to_dict() == original.to_dict()
    assert rebuilt.settings_hash == original.settings_hash


def test_assemble_band_rows_falls_back_to_catalogue_order():
    row = workspace_ux.band_row_payload(
        role="CN", candidate_id="c", bounds_cm1=(1.0, 2.0), confirmed_by="a")
    other = workspace_ux.band_row_payload(
        role="CC_low", candidate_id="d", bounds_cm1=(1.0, 2.0), confirmed_by="a")
    assembled = workspace_ux.assemble_band_rows({"CC_low": other, "CN": row}, (), ())
    assert [item["role"] for item in assembled] == ["CN", "CC_low"]
    extra = {**row, "role": "custom"}
    ordered = workspace_ux.assemble_band_rows({"CN": row}, (extra,), ("#0", "CN"))
    assert [item["role"] for item in ordered] == ["custom", "CN"]


def test_approval_summary_exposes_bound_identities():
    assert workspace_ux.approval_summary(None) == {"approved": False}
    assert workspace_ux.approval_summary(False) == {"approved": False}
    assert workspace_ux.approval_summary(True) == {"approved": True}

    class _Receipt:
        review_input_sha256 = "a" * 64
        settings_sha256 = "b" * 64
        ancillary_bindings_sha256 = "c" * 64
        input_revision = 3

    summary = workspace_ux.approval_summary(_Receipt())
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
    rows = workspace_ux.candidate_rows(review)
    assert len(rows) == 1
    row = rows[0]
    assert row["candidate_id"] == "cand-1"
    assert row["center_cm1"] == 2176.25
    assert row["bounds_cm1"] == (2170.0, 2182.5)
    assert row["flags"] == "weak"
    labels = workspace_ux.candidate_choice_labels(rows)
    assert list(labels) == ["cand-1 · 2176.25 cm⁻¹"]
    assert labels["cand-1 · 2176.25 cm⁻¹"] == "cand-1"
    assert workspace_ux.candidate_rows(None) == ()


def test_metadata_override_payload_only_emits_entered_fields():
    assert workspace_ux.metadata_override_payload({}) == {}
    assert workspace_ux.metadata_override_payload({"electrode_id": "   "}) == {}
    payload = workspace_ux.metadata_override_payload(
        {"electrode_id": "E1", "laser_power_mw": "1.5", "reference_electrode": ""}
    )
    assert payload == {"*": {"electrode_id": "E1", "laser_power_mw": 1.5}}
    assert set(workspace_ux.METADATA_OVERRIDE_FIELDS) >= {
        "electrode_id", "reference_electrode", "laser_power_mw",
        "integration_time_s", "intensity_units",
    }
    with pytest.raises(ValueError):
        workspace_ux.metadata_override_payload({"laser_power_mw": "abc"})


def test_background_png_previews_mark_discovered_candidates(tmp_path):
    from sers_core.discovery_background import DiscoveryBackgroundTrace
    from sers_core import preview_views
    from sers_core.spot_summary import SpotMean, SpotSummary

    assert callable(getattr(preview_views, "background_record_preview", None))
    assert callable(getattr(preview_views, "background_spot_mean_preview", None))
    background_record_preview = preview_views.background_record_preview
    background_spot_mean_preview = preview_views.background_spot_mean_preview
    from sers_core.types import PeakCandidate

    x = np.linspace(1800, 2300, 501)
    trace = DiscoveryBackgroundTrace(
        record_id="record", filepath=str(tmp_path / "spectrum.asc"), spot_id="A",
        voltage=0.0, x_context=x, corrected_context=np.sin(x / 20),
        baseline=np.zeros_like(x), search_mask=np.ones(x.shape, dtype=bool),
        converged=True, termination="endpoint", reason=None,
    )
    candidate = PeakCandidate(candidate_id="candidate", center_cm1=2200.0,
                              prominence=1.0, width_cm1=3.0,
                              support_record_count=1, total_record_count=1,
                              support_fraction=1.0, observations=())
    plain = background_record_preview(trace, search_range_cm1=(1800, 2300))
    marked = background_record_preview(trace, search_range_cm1=(1800, 2300),
                                       candidates=(candidate,))
    assert plain.startswith(PNG_MAGIC) and marked.startswith(PNG_MAGIC) and plain != marked
    curve = SpotMean(("applied", True, 0.0), x, np.sin(x / 20), None,
                     np.sin(x / 20)[None, :], ("A",), (1,))
    summary = SpotSummary((curve,), {"display_mode": "baseline_corrected",
                                     "n_spots": 1, "intensity_units": "counts"})
    mean = background_spot_mean_preview(summary)
    marked_mean = background_spot_mean_preview(summary, candidates=(candidate,))
    assert mean.startswith(PNG_MAGIC) and marked_mean.startswith(PNG_MAGIC) and mean != marked_mean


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
