from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import threading
import tkinter as tk

import numpy as np
import pytest

from sers_core.cc_mechanism import CCFitSettings
from sers_core.config import (
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    candidate_region_bounds,
)
from sers_core.spot_combination import spot_record_id
from sers_core.types import CandidateSet, PeakCandidate, SelectedRegion, SpectralRecord
from sers_local_gui.app import SersGuiApp
from sers_local_gui.cc_comparison import (
    CCComparisonView,
    CCPeakRole,
    CCPeakSelection,
    CCRawSelection,
    CCRunOutcome,
    CCRunRequest,
    build_cc_fit_settings,
    build_cc_peak_selection,
    select_cc_raw_records,
)


def _selected_peak_draft(
    centers: tuple[float, float, float] = (2205.0, 2260.0, 2270.0),
    *,
    extra_selected: bool = False,
):
    profile = built_in_acquisition_profile()
    candidate_centers = (*centers, *((2245.0,) if extra_selected else ()))
    candidates = tuple(
        PeakCandidate(
            candidate_id=f"peak-{index + 1}",
            center_cm1=center,
            prominence=20.0 - index,
            width_cm1=5.0,
            support_record_count=3,
            total_record_count=3,
            support_fraction=1.0,
            observations=(),
        )
        for index, center in enumerate(candidate_centers)
    )
    candidate_set = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=candidates,
        config=profile.discovery,
        record_ids=("raw-a.asc", "raw-b.asc", "raw-c.asc"),
    )
    # Lower and upper CC intentionally share one grouped observation window.
    # CN's selected window overlaps it, so the CC domain must be unioned once.
    regions = (
        SelectedRegion(
            region_id="cc-group",
            bounds_cm1=(2200.0, 2280.0),
            candidate_ids=("peak-1", "peak-2"),
            selection_origin="automatic",
            rationale="Grouped selected peaks.",
        ),
        SelectedRegion(
            region_id="cn-region",
            bounds_cm1=(2260.0, 2280.0),
            candidate_ids=("peak-3",),
            selection_origin="automatic",
            rationale="Selected nuisance peak.",
        ),
        *(
            (
                SelectedRegion(
                    region_id="unrelated-region",
                    bounds_cm1=(2225.0, 2265.0),
                    candidate_ids=("peak-4",),
                    selection_origin="automatic",
                    rationale="Unrelated selected peak.",
                ),
            )
            if extra_selected
            else ()
        ),
    )
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=candidate_set,
        selected_regions=regions,
        preprocessing_provenance={},
    )


def _assignments() -> dict[str, str]:
    return {
        "lower_cc": "peak-1",
        "upper_cc": "peak-2",
        "cn_nuisance": "peak-3",
    }


def _record(
    path: Path,
    voltage: float,
    *,
    applied: bool = True,
    spot: str = "SPOT A1",
    suffix: int = 0,
) -> SpectralRecord:
    kind = "applied" if applied else "ocv"
    return SpectralRecord(
        filepath=str(path),
        datetime=None,
        voltage=voltage,
        suffix=suffix,
        spot_folder=spot,
        spot_letter="A",
        wavenumbers=np.asarray([2200.0, 2240.0, 2280.0]),
        intensities=np.asarray([10.0, 11.0, 10.0]),
        metadata={
            "voltage_kind": kind,
            "is_voltage_applied": applied,
            "metal_group_path": "Au",
        },
    )


def test_cc_roles_reuse_individual_peak_bounds_and_merge_group_windows() -> None:
    draft = _selected_peak_draft()

    selection = build_cc_peak_selection(draft, _assignments())

    assert selection.candidate_ids == ("peak-1", "peak-2", "peak-3")
    assert selection.windows_cm1 == ((2200.0, 2280.0),)
    candidate_map = {
        candidate.candidate_id: candidate for candidate in draft.candidates.candidates
    }
    region_map = {
        candidate_id: region
        for region in draft.selected_regions
        for candidate_id in region.candidate_ids
    }
    expected_bounds = []
    for candidate_id in selection.candidate_ids:
        candidate = candidate_map[candidate_id]
        region = region_map[candidate_id]
        candidate_bounds = candidate_region_bounds(
            draft.acquisition_profile,
            (candidate,),
            draft.candidates.search_range_cm1,
        )
        expected_bounds.append(
            (
                max(candidate_bounds[0], region.bounds_cm1[0]),
                min(candidate_bounds[1], region.bounds_cm1[1]),
            )
        )
    assert selection.center_bounds_cm1 == tuple(expected_bounds)
    assert selection.roles[0].observed_window_cm1 == selection.roles[1].observed_window_cm1
    assert selection.roles[0].center_bounds_cm1 != selection.roles[0].observed_window_cm1


def test_unrelated_selected_peak_is_audited_without_requiring_deselection() -> None:
    draft = _selected_peak_draft(extra_selected=True)

    selection = build_cc_peak_selection(draft, _assignments())

    assert selection.candidate_ids == ("peak-1", "peak-2", "peak-3")
    assert selection.confirmed_candidate_ids == (
        "peak-1",
        "peak-2",
        "peak-3",
        "peak-4",
    )
    assert selection.unassigned_candidate_ids == ("peak-4",)
    assert {role.region_id for role in selection.roles} == {"cc-group", "cn-region"}
    audit = selection.audit_payload()
    assert audit["assigned_candidate_ids"] == ["peak-1", "peak-2", "peak-3"]
    assert audit["unassigned_selected_candidate_ids"] == ["peak-4"]
    assert audit["comparison_pair_candidate_ids"] == ["peak-1", "peak-2"]
    assert audit["center_constraint_policy"] == "disjoint"


def test_cc_role_validation_rejects_duplicates_order_and_overlapping_center_bounds() -> None:
    draft = _selected_peak_draft()
    duplicate = _assignments() | {"upper_cc": "peak-1"}
    with pytest.raises(ValueError, match="distinct"):
        build_cc_peak_selection(draft, duplicate)

    reversed_roles = _assignments() | {
        "lower_cc": "peak-2",
        "upper_cc": "peak-1",
    }
    with pytest.raises(ValueError, match="lower-center peak"):
        build_cc_peak_selection(draft, reversed_roles)

    overlapping = _selected_peak_draft((2225.0, 2240.0, 2270.0))
    with pytest.raises(ValueError, match="center bounds overlap"):
        build_cc_peak_selection(overlapping, _assignments())


def test_cc_settings_take_geometry_only_from_peak_selection() -> None:
    peaks = build_cc_peak_selection(_selected_peak_draft(), _assignments())

    settings = build_cc_fit_settings(
        peaks,
        instrument_sigma_text="1.25",
        noise_sigma_text="2.5",
        advanced_json='{"starts":2,"profile_points":0}',
    )

    assert settings.windows_cm1 == peaks.windows_cm1
    assert settings.center_bounds_cm1 == peaks.center_bounds_cm1
    assert settings.instrument_sigma_cm1 == 1.25
    assert settings.noise_sigma_counts == 2.5
    with pytest.raises(ValueError, match="dedicated calibration fields own"):
        build_cc_fit_settings(
            peaks,
            instrument_sigma_text="1.25",
            noise_sigma_text="2.5",
            advanced_json='{"windows_cm1":[[2200,2280]]}',
        )


@pytest.mark.parametrize("path_type", [str, Path])
def test_raw_cc_input_reuses_selected_spot_applied_records_and_excludes_ocv(
    tmp_path: Path, path_type,
) -> None:
    first_spot = tmp_path / "Au" / "CPA" / "SPOTA1"
    second_spot = tmp_path / "Au" / "CPA" / "SPOTB1"
    records = tuple(
        _record(first_spot / f"{voltage:+g}V.asc", voltage, suffix=index)
        for index, voltage in enumerate((-0.4, 0.0, 0.4))
    ) + (
        _record(first_spot / "OCV.asc", 0.0, applied=False, suffix=4),
        _record(second_spot / "-0.4V.asc", -0.4, spot="SPOT B1"),
    )
    records = tuple(replace(record, filepath=path_type(record.filepath)) for record in records)
    selected_spot = spot_record_id(records[0])

    selection = select_cc_raw_records(records, (selected_spot,))

    assert selection.source_paths == tuple(Path(record.filepath) for record in records[:3])
    assert selection.distinct_voltages == (-0.4, 0.0, 0.4)
    assert selection.excluded_non_applied_count == 1
    assert "3 original record(s)" in selection.summary
    assert "1 OCV/non-applied" in selection.summary
    with pytest.raises(ValueError, match="exactly one raw spot"):
        select_cc_raw_records(records, ())


def _request(tmp_path: Path, revision: int = 3) -> CCRunRequest:
    roles = (
        CCPeakRole("lower_cc", "Lower CC", "a", 2210.0, "r", (2200.0, 2280.0), (2200.0, 2240.0)),
        CCPeakRole("upper_cc", "Upper CC", "b", 2260.0, "r", (2200.0, 2280.0), (2240.0, 2280.0)),
        CCPeakRole("cn_nuisance", "CN nuisance", "c", 2270.0, "r", (2200.0, 2280.0), (2250.0, 2280.0)),
    )
    peaks = CCPeakSelection(
        roles=roles,
        windows_cm1=((2200.0, 2280.0),),
        center_bounds_cm1=((2200.0, 2240.0), (2240.0, 2280.0), (2250.0, 2280.0)),
    )
    raw = CCRawSelection(
        spot_id="fixture::SPOT A1",
        source_paths=tuple(tmp_path / f"{index}.asc" for index in range(3)),
        voltages=(-0.4, 0.0, 0.4),
        distinct_voltages=(-0.4, 0.0, 0.4),
        excluded_non_applied_count=1,
    )
    settings = CCFitSettings(
        windows_cm1=peaks.windows_cm1,
        center_bounds_cm1=peaks.center_bounds_cm1,
        instrument_sigma_cm1=1.0,
        noise_sigma_counts=2.0,
        profile_points=0,
    )
    return CCRunRequest(revision, raw, peaks, settings)


def test_shared_run_dispatch_passes_only_explicit_raw_paths(tmp_path: Path) -> None:
    request = _request(tmp_path)
    captured: list[object] = []
    result = SimpleNamespace(to_payload=lambda: {})

    class Core:
        @staticmethod
        def run_cc_comparison(paths, settings, **kwargs):
            captured.append((tuple(paths), settings, kwargs))
            return result, None

    class View:
        def begin_run(self, value):
            captured.append(("begin", value))

        def finish_operation(self, error):
            raise AssertionError(f"unexpected failure: {error}")

    app = object.__new__(SersGuiApp)
    app.core = Core()
    app.cc_comparison_view = View()
    app._is_busy = lambda: False
    app._is_cc_mode = lambda: True
    app._build_cc_run_request = lambda: request
    app._cancel_check = lambda: captured.append("cancel-check")
    pending: list[tuple[str, object]] = []
    app._start = lambda label, operation: pending.append((label, operation))

    app.run_cc_comparison()
    outcome = pending[0][1]()

    assert isinstance(outcome, CCRunOutcome)
    assert captured[0] == ("begin", request)
    paths, settings, kwargs = captured[2]
    assert paths == request.source_paths
    assert settings is request.settings
    assert kwargs["output_dir"] is None
    assert kwargs["cancel_check"] == app._cancel_check


def test_run_final_and_cancel_share_existing_main_controls() -> None:
    app = object.__new__(SersGuiApp)
    root = tk.Tcl()
    app.state = SimpleNamespace(
        analysis_type_var=tk.StringVar(root, "nir"),
        cancelling=False,
        status_var=tk.StringVar(root, "Ready"),
    )
    app.analysis_mode_var = tk.StringVar(root, "cc")
    dispatched: list[str] = []
    app.run_cc_comparison = lambda: dispatched.append("cc")

    app.run_final()

    assert dispatched == ["cc"]
    app.cancel_event = threading.Event()
    app._update_buttons = lambda: dispatched.append("buttons")
    app.cancel()
    assert app.cancel_event.is_set()
    assert app.state.cancelling
    assert app.state.status_var.get() == "Cancelling"
    assert dispatched[-1] == "buttons"


def test_cc_view_rejects_completed_result_from_stale_input_revision(
    tmp_path: Path,
) -> None:
    view = object.__new__(CCComparisonView)
    view.input_revision = 4
    view.running = True
    view.operation = "comparison"
    view._request = None
    discarded: list[str] = []
    view._clear_published = lambda status: discarded.append(status)
    stale = CCRunOutcome(
        request=_request(tmp_path, revision=3),
        result=SimpleNamespace(to_payload=lambda: {"must_not": "publish"}),
        payload={"must_not": "publish"},
    )

    assert not view.present_result(stale)
    assert not view.running
    assert view._request is None
    assert discarded and "discarded" in discarded[0]


def test_native_cc_mode_is_embedded_and_uses_existing_action_surface(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from tests.test_cc_gui_integration import _native_embedded_scenario; "
                "_native_embedded_scenario(Path(sys.argv[1]))"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _native_embedded_scenario(tmp_path: Path) -> None:
    root = tk.Tk()
    app = SersGuiApp(
        SimpleNamespace(
            DEFAULT_DATA_ROOT=tmp_path,
            GUI_RECOVERY_PATH=tmp_path / "recovery.json",
        ),
        root,
    )
    try:
        assert not hasattr(app, "cc_comparison_button")
        assert app.cc_comparison_view.frame.winfo_toplevel() is root
        run_button = app.controls.run_button
        cancel_button = app.controls.cancel_button

        app.analysis_mode_var.set("cc")
        root.update_idletasks()
        assert app.options.cc_settings_frame.winfo_ismapped()
        assert app.controls.cc_roles_frame.winfo_ismapped()
        assert app.cc_comparison_view.frame.winfo_ismapped()
        assert not app.analysis_visualization.frame.winfo_ismapped()
        assert app.controls.run_button is run_button
        assert app.controls.cancel_button is cancel_button
        assert str(run_button.cget("text")) == "Run CC comparison"

        app.analysis_mode_var.set("peak")
        root.update_idletasks()
        assert not app.options.cc_settings_frame.winfo_ismapped()
        assert not app.controls.cc_roles_frame.winfo_ismapped()
        assert not app.cc_comparison_view.frame.winfo_ismapped()
        assert app.analysis_visualization.frame.winfo_ismapped()
    finally:
        app.shutdown()
