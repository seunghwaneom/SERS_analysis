"""Local Tk application for staged NIR analysis and isolated UV/Vis review."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import fields, replace
from datetime import datetime
from math import isfinite
from pathlib import Path
import queue
import re
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Literal, Mapping, NamedTuple, Sequence
from uuid import uuid4

import matplotlib
from matplotlib.figure import Figure
from sers_core.spot_combination import (
    SpotCombinationSpec, spot_record_id, spot_cohort_id, build_spot_combination_spec,
    build_total_spot_sum_figure, export_total_spot_sum,
)

from sers_core.config import (
    AnalysisConfig,
    accept_recommended_decisions,
    assert_region_selection_allowed,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    build_decision_reason,
    candidate_region_bounds,
    can_iterative_refit_region,
    can_widen_no_eligible_region,
    derive_acquisition_profile,
    iterative_refit_region,
    iterative_refit_request,
    resolve_analysis_plan,
    widen_no_eligible_region,
)
from sers_core.fitters import GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS
from sers_core.general_sers_publication import build_general_sers_publication_evidence
from sers_core.general_sers_publication_types import (
    GeneralSersPublicationError,
    GeneralSersPublicationEvidence,
)
from sers_core.general_sers_source import (
    capture_publication_source_snapshot,
)
from sers_core.general_sers_validation import (
    GENERAL_SERS_CORPUS_MANIFEST_PATH,
    GENERAL_SERS_SUPPORT_ENVELOPE_PATH,
    GENERAL_SERS_SUPPORT_PROTOCOL_PATH,
)
from sers_core.io import AdmissionResult, load_spectral_data
from sers_core.nir_publication_conditions import parse_acquisition_settings
from sers_core.cpa_band import supports_voltage_independent_bounds
from sers_core.rejection_catalog import describe_rejection
from sers_core.pipeline import finalize_voltage_independent_analysis, run_analysis_on_records
from sers_core.potential_response_workflow import (
    PotentialJSONFileBinding,
    attach_potential_response_ancillary_bindings,
    load_potential_response_metadata_with_provenance,
    review_potential_response_records,
    run_reviewed_potential_response,
    verify_potential_response_ancillary_bindings,
    verify_potential_response_source_current,
)
from sers_core.nir_publication_result import PublicationQuantificationResult
from sers_core.plotting import (
    _draw_no_eligible_status_panel,
    _draw_manual_qa_fixture_family,
    build_analysis_gallery_figures,
    build_analysis_gallery_result,
    count_staged_fit_overlay_figures,
)
from sers_core.recording import NIRExportRequest, export_and_record_nir
from sers_core.run_spec import NIRRunInputs, build_run_spec, nir_run_spec_to_analysis_config
from sers_core.scenarios import (
    analysis_plan_from_dict,
    analysis_plan_to_dict,
    load_analysis_plan as load_saved_analysis_plan,
)
from sers_core.types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    AnalysisResult,
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateSet,
    FinalRegionDecision,
    MANDATORY_GALLERY_FIGURE_NAMES,
    ModelChoice,
    ModelAssessment,
    OPTIONAL_GALLERY_FIGURE_NAMES,
    PeakCandidate,
    ResolvedAnalysisPlan,
    SelectedRegion,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
)
from sers_core.uvvis import plot_uvvis_summary, summarize_uvvis_records

from .frames import (
    COLORS,
    ControlsWidgets,
    OptionsWidgets,
    PathWidgets,
    build_controls_frame,
    build_footer,
    build_header,
    build_options_frame,
    build_paths_frame,
    build_workflow_frame,
    configure_app_style,
    reveal_focused_widget,
)
from .analysis_visualization import AnalysisVisualization
from .figures import close_owned_figures, prune_closed_figures, register_figure
from .output_window import OutputWindow
from .publication_review import PublicationReviewWindow
from .cc_calibration import estimate_cc_noise
from .potential_response import (
    PotentialExportOutcome, PotentialResponseView, PotentialReviewOutcome,
    PotentialRunOutcome, PotentialRunRequest, PotentialValidationOutcome,
    capture_raw_file_hashes,
    verify_raw_file_hashes,
)
from .cc_comparison import (
    CCExportOutcome,
    CCPeakSelection,
    CCRawSelection,
    CCRunOutcome,
    CCRunRequest,
    CCComparisonView,
    CC_ROLE_FIELDS,
    available_cc_candidate_ids,
    build_cc_fit_settings,
    build_cc_peak_selection,
    cc_candidate_choices,
    cc_role_summary,
    default_advanced_settings_json,
    select_cc_raw_records,
)
from .state import (
    DIGEST_UNAVAILABLE_TEXT,
    NOT_RECORDED_TEXT,
    NO_LOADED_PLAN_TEXT,
    NO_SOURCE_ADMISSION_TEXT,
    GuiState,
    SourceQualitySnapshot,
    build_source_quality_snapshot,
    create_gui_state,
    staged_preprocessing_provenance,
)

MAX_FINAL_GALLERY_FIGURES = 48

_POTENTIAL_ROLE_FIELDS = (
    ("CN", "CN"), ("CC_low", "CC low"), ("CC_mid", "CC mid"),
    ("CC_high", "CC high"), ("band_2090", "Band 2090"),
    ("band_2176", "Band 2176"), ("auxiliary", "Auxiliary"),
)
_POTENTIAL_SETTINGS_DEFAULTS = {
    "window_low": "1700", "window_high": "2400",
    "cc_window_low": "1900", "cc_window_high": "2080",
    "starts": "3", "max_nfev": "1200", "knot_spacing_cm1": "150",
    "baseline_penalty": "1", "seed": "1337",
}

_MANUAL_QA_FIGURE_KEYS = (
    MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES
)
_MANUAL_QA_SNAPSHOTS: Mapping[str, Mapping[str, object]] = {
    "manual_happy_one_peak_global_fit": {
        "selected_peak_count": 1, "recommendation_status": "eligible",
        "final_status": "complete", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
    "manual_happy_two_peak_global_fit": {
        "selected_peak_count": 2, "recommendation_status": "eligible",
        "final_status": "complete", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
    "manual_ambiguous_recommendation": {
        "recommendation_status": "ambiguous", "decision_provenance": "analyst_override",
        "draft_lifecycle": "resolved", "final_ready": True,
        "assessment_generation_valid": True,
    },
    "manual_no_eligible_status_panels": {
        "recommendation_status": "no_eligible_model", "mandatory_status_panels": 4,
        "draft_lifecycle": "assessed", "final_ready": False,
        "assessment_generation_valid": True,
    },
    "manual_less_than_two_global_voltages": {
        "global_fit_status": "insufficient_voltage", "global_voltage_count": 1,
        "draft_lifecycle": "assessed", "final_ready": False,
        "assessment_generation_valid": True,
    },
    "manual_less_than_three_slope_voltages": {
        "slope_status": "insufficient_voltage", "slope_voltage_count": 2,
        "final_status": "complete", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
    "manual_replicate_and_missing_voltage_status": {
        "matrix_qc_status": "replicate_and_missing_voltage", "excluded_cells": 1,
        "final_status": "complete", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
    "manual_candidate_matrix_failure": {
        "matrix_qc_status": "failed", "fit_dispatch_count": 0,
        "operation_status": "failed", "draft_lifecycle": "regions_selected",
        "final_ready": False, "assessment_generation_valid": False,
    },
    "manual_stale_assessment_rejected_after_input_hash_change": {
        "final_status": "blocked_stale_assessment", "final_fit_dispatch_count": 0,
        "operation_status": "stale_discarded", "draft_lifecycle": "regions_selected",
        "final_ready": False, "assessment_generation_valid": False,
    },
    "manual_cancel_during_assessment": {
        "operation_status": "cancelled", "draft_lifecycle": "regions_selected",
        "final_ready": False, "assessment_generation_valid": False,
    },
    "manual_cancel_during_gallery_export": {
        "operation_status": "cancelled", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
    "manual_export_collision_no_overwrite": {
        "export_status": "collision_rejected", "draft_lifecycle": "resolved",
        "final_ready": True, "assessment_generation_valid": True,
    },
}


_MANUAL_QA_FIGURES: Mapping[str, tuple[str, ...]] = {
    "manual_happy_one_peak_global_fit": _MANUAL_QA_FIGURE_KEYS,
    "manual_happy_two_peak_global_fit": _MANUAL_QA_FIGURE_KEYS,
    "manual_ambiguous_recommendation": _MANUAL_QA_FIGURE_KEYS[:2],
    "manual_no_eligible_status_panels": _MANUAL_QA_FIGURE_KEYS[:4],
    "manual_less_than_two_global_voltages": _MANUAL_QA_FIGURE_KEYS[:2],
    "manual_less_than_three_slope_voltages": _MANUAL_QA_FIGURE_KEYS,
    "manual_replicate_and_missing_voltage_status": _MANUAL_QA_FIGURE_KEYS,
    "manual_candidate_matrix_failure": _MANUAL_QA_FIGURE_KEYS[:2],
    "manual_stale_assessment_rejected_after_input_hash_change": (),
    "manual_cancel_during_assessment": (),
    "manual_cancel_during_gallery_export": _MANUAL_QA_FIGURE_KEYS[:2],
    "manual_export_collision_no_overwrite": _MANUAL_QA_FIGURE_KEYS,
}
_MANUAL_QA_ENABLED: Mapping[str, frozenset[str]] = {
    "manual_happy_one_peak_global_fit": frozenset(("discover", "select", "assess", "decide", "run", "export")),
    "manual_happy_two_peak_global_fit": frozenset(("discover", "select", "assess", "decide", "run", "export")),
    "manual_ambiguous_recommendation": frozenset(("discover", "select", "assess", "decide", "run")),
    "manual_no_eligible_status_panels": frozenset(("discover", "select", "assess", "widen")),
    "manual_less_than_two_global_voltages": frozenset(("discover", "select", "assess")),
    "manual_less_than_three_slope_voltages": frozenset(("discover", "select", "assess", "decide", "run", "export")),
    "manual_replicate_and_missing_voltage_status": frozenset(("discover", "select", "assess", "decide", "run", "export")),
    "manual_candidate_matrix_failure": frozenset(("discover", "select", "assess")),
    "manual_stale_assessment_rejected_after_input_hash_change": frozenset(("discover", "select", "assess")),
    "manual_cancel_during_assessment": frozenset(("discover", "select", "assess")),
    "manual_cancel_during_gallery_export": frozenset(("discover", "select", "assess", "decide", "run")),
    "manual_export_collision_no_overwrite": frozenset(("discover", "select", "assess", "decide", "run", "export")),
}


class _ManualQASurfaceSpec(NamedTuple):
    title: str
    summary: str
    body_lines: tuple[str, ...]
    stage_index: int
    status: str


_MANUAL_QA_SURFACES: Mapping[str, _ManualQASurfaceSpec] = {
    "manual_happy_one_peak_global_fit": _ManualQASurfaceSpec(
        "Global fit complete · 1 selected region",
        "Fixture QA / not scientific dataset · ELIGIBLE decision saved · COMPLETE final gallery",
        ("ELIGIBLE · pseudo-Voigt · analyst decision saved", "COMPLETE · shared gallery published"),
        5,
        "QA · COMPLETE",
    ),
    "manual_happy_two_peak_global_fit": _ManualQASurfaceSpec(
        "Global fit complete · 2 selected peaks",
        "Fixture QA / not scientific dataset · ELIGIBLE grouped decision · COMPLETE final gallery",
        ("ELIGIBLE · grouped multi-peak region", "COMPLETE · shared gallery published"),
        5,
        "QA · COMPLETE",
    ),
    "manual_ambiguous_recommendation": _ManualQASurfaceSpec(
        "Ambiguous recommendation resolved",
        "Fixture QA / not scientific dataset · AMBIGUOUS evidence required an explicit saved reason",
        ("AMBIGUOUS · two eligible model choices", "SAVED · analyst override reason recorded"),
        5,
        "QA · AMBIGUOUS RESOLVED",
    ),
    "manual_no_eligible_status_panels": _ManualQASurfaceSpec(
        "No eligible global model",
        "Fixture QA / not scientific dataset · NO ELIGIBLE model · final analysis remains blocked",
        ("NO ELIGIBLE · mandatory status panels published", "NEXT · widen range and reassess"),
        3,
        "QA · NO ELIGIBLE",
    ),
    "manual_less_than_two_global_voltages": _ManualQASurfaceSpec(
        "Insufficient global voltage sets",
        "Fixture QA / not scientific dataset · INSUFFICIENT VOLTAGE · only 1 global voltage set",
        ("INSUFFICIENT VOLTAGE · global fit requires at least 2 sets", "FINAL DISABLED"),
        3,
        "QA · INSUFFICIENT VOLTAGE",
    ),
    "manual_less_than_three_slope_voltages": _ManualQASurfaceSpec(
        "Final fit complete · slope status retained",
        "Fixture QA / not scientific dataset · INSUFFICIENT VOLTAGE for slope interval · final fit COMPLETE",
        ("INSUFFICIENT VOLTAGE · 2 slope voltages", "COMPLETE · status panel retained in gallery"),
        5,
        "QA · COMPLETE / SLOPE STATUS",
    ),
    "manual_replicate_and_missing_voltage_status": _ManualQASurfaceSpec(
        "Final fit complete · matrix QC status",
        "Fixture QA / not scientific dataset · REPLICATE and MISSING VOLTAGE cells remain visible",
        ("REPLICATE VOLTAGE · aggregated by matrix contract", "MISSING VOLTAGE · excluded cell retained"),
        5,
        "QA · COMPLETE / MATRIX QC",
    ),
    "manual_candidate_matrix_failure": _ManualQASurfaceSpec(
        "Candidate matrix build failed",
        "Fixture QA / not scientific dataset · FAILED MATRIX build · no model fit dispatched",
        ("FAILED MATRIX · input status panel published", "FINAL DISABLED · fit dispatch count 0"),
        2,
        "QA · FAILED MATRIX",
    ),
    "manual_stale_assessment_rejected_after_input_hash_change": _ManualQASurfaceSpec(
        "Stale assessment rejected",
        "Fixture QA / not scientific dataset · STALE input hash/generation · final result not published",
        ("STALE · assessment generation rejected", "FINAL DISABLED · run dispatch count 0"),
        2,
        "QA · STALE REJECTED",
    ),
    "manual_cancel_during_assessment": _ManualQASurfaceSpec(
        "Assessment cancelled",
        "Fixture QA / not scientific dataset · CANCELLED assessment · last stable controls restored",
        ("CANCELLED · partial assessment discarded", "RESOURCES · 0 live worker/figure owners"),
        2,
        "QA · CANCELLED",
    ),
    "manual_cancel_during_gallery_export": _ManualQASurfaceSpec(
        "Gallery export cancelled",
        "Fixture QA / not scientific dataset · CANCELLED export · resolved decision remains stable",
        ("CANCELLED · unconsumed gallery figures closed", "RESOLVED · final-ready controls restored"),
        5,
        "QA · CANCELLED EXPORT",
    ),
    "manual_export_collision_no_overwrite": _ManualQASurfaceSpec(
        "Export collision rejected",
        "Fixture QA / not scientific dataset · COLLISION REJECTED · existing result bytes preserved",
        ("COLLISION · destination already exists", "NO OVERWRITE · sentinel preserved"),
        5,
        "QA · COLLISION REJECTED",
    ),
}


def _manual_qa_surface_spec(scenario: str) -> _ManualQASurfaceSpec:
    try:
        return _MANUAL_QA_SURFACES[scenario]
    except KeyError as exc:
        raise ValueError(f"Unknown manual QA scenario: {scenario}") from exc


def _manual_qa_grid_shape(width: int, key_count: int) -> tuple[int, int]:
    if width < 820 and key_count > 1:
        return (1, 1)
    return (1, max(1, key_count))


def _manual_qa_layout_width(frame: Any, canvas: Any) -> int:
    canvas_widget = canvas.get_tk_widget() if hasattr(canvas, "get_tk_widget") else canvas
    canvas_width = (
        max(1, int(canvas_widget.winfo_width()))
        if hasattr(canvas_widget, "winfo_width")
        else 1
    )
    if canvas_width > 1:
        return canvas_width
    return max(1, int(frame.winfo_width()))


def _selected_ids_in_candidate_order(
    candidates: tuple[Any, ...], selected_ids: set[str]
) -> tuple[str, ...]:
    return tuple(
        candidate.candidate_id
        for candidate in candidates
        if candidate.candidate_id in selected_ids
    )


def _draw_manual_qa_canvas(
    figure: Any,
    spec: _ManualQASurfaceSpec,
    figure_keys: tuple[str, ...],
    *,
    layout_width: int = 1440,
) -> None:
    figure.clear()
    keys = figure_keys[:4]
    if not keys:
        axis = figure.subplots(1, 1)
        axis.axis("off")
        axis.text(0.02, 0.70, spec.title, transform=axis.transAxes, weight="bold", size=11)
        axis.text(0.02, 0.43, "\n".join(spec.body_lines), transform=axis.transAxes, size=9)
        axis.text(0.02, 0.08, "FIXTURE QA / NOT SCIENTIFIC DATASET", transform=axis.transAxes, size=8, color=COLORS["danger"])
        return

    rows, columns = _manual_qa_grid_shape(layout_width, len(keys))
    axes = tuple(figure.subplots(rows, columns, squeeze=False).flat)
    for axis in axes[len(keys):]:
        axis.set_visible(False)
    for axis, key in zip(axes, keys, strict=False):
        if spec.status == "QA · NO ELIGIBLE":
            _draw_no_eligible_status_panel(axis)
        else:
            axis.set_title(key, fontsize=7, pad=2)
            _draw_manual_qa_fixture_family(axis, key)
    figure.text(
        0.02,
        0.025,
        "fixture",
        fontsize=6,
        color=COLORS["muted"],
        ha="left",
        va="bottom",
    )
    figure.suptitle(
        "FIXTURE QA / NOT SCIENTIFIC DATASET · shared gallery key order",
        fontsize=7 if layout_width < 820 else 8,
        color=COLORS["danger"],
    )
    figure.tight_layout(rect=(0, 0.14, 1, 0.88), pad=0.45 if layout_width < 820 else 0.6)


class _WorkerCompletion(NamedTuple):
    value: object
    config: AnalysisConfig | None = None
    source_quality: SourceQualitySnapshot | None = None
    publication_evidence: GeneralSersPublicationEvidence | GeneralSersPublicationError | None = None
    discarded_result: AnalysisResult | None = None


class _AdmissionReviewRequired(RuntimeError):
    def __init__(
        self,
        admission: AdmissionResult,
        signature: tuple[tuple[str, str], ...],
        source_quality: SourceQualitySnapshot | None = None,
    ) -> None:
        self.admission = admission
        self.signature = signature
        self.source_quality = source_quality
        skipped = "\n".join(
            f"• {Path(entry.filepath).name}: {entry.reason}"
            for entry in admission.skipped
        )
        super().__init__(
            f"{len(admission.skipped)} of {len(admission.discovered)} source file(s) "
            f"were excluded:\n{skipped}"
        )


def _admission_signature(admission: AdmissionResult) -> tuple[tuple[str, str], ...]:
    return tuple(
        (entry.filepath, entry.reason or "")
        for entry in admission.skipped
    )


class _PreprocessingNumberSpec(NamedTuple):
    label: str
    variable: str


#: Editable full-range preprocessing numbers, parsed at the UI boundary.
PREPROCESSING_NUMBER_FIELDS: Mapping[str, _PreprocessingNumberSpec] = {
    "despike_threshold": _PreprocessingNumberSpec(
        "Spike threshold", "despike_threshold_var"
    ),
    "despike_max_passes": _PreprocessingNumberSpec(
        "Spike passes", "despike_max_passes_var"
    ),
    "despike_max_width_cm1": _PreprocessingNumberSpec(
        "Spike max width (cm⁻¹)", "despike_max_width_var"
    ),
    "endpoint_leveling_fraction": _PreprocessingNumberSpec(
        "Endpoint fraction", "endpoint_leveling_fraction_var"
    ),
}


def _parse_preprocessing_number(field: str, text: str) -> float | int:
    """Parse one preprocessing number against the existing AnalysisConfig domain."""
    label = PREPROCESSING_NUMBER_FIELDS[field].label
    value_text = text.strip()
    if field == "despike_max_passes":
        try:
            passes = int(value_text)
        except ValueError:
            raise ValueError(
                f"{label} must be a whole number greater than 0."
            ) from None
        if passes <= 0:
            raise ValueError(f"{label} must be a whole number greater than 0.")
        return passes
    try:
        value = float(value_text)
    except ValueError:
        raise ValueError(f"{label} must be a finite number greater than 0.") from None
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be a finite number greater than 0.")
    if field == "endpoint_leveling_fraction" and value > 0.25:
        raise ValueError(f"{label} must be at most 0.25.")
    return value


def _format_preprocessing_number(value: float | int) -> str:
    return str(value) if isinstance(value, int) else f"{value:g}"


class GuiLog:
    """Small file-like sink retained for callers that redirect worker output."""

    def __init__(self, messages: queue.SimpleQueue[tuple[str, Any]], job_id: int) -> None:
        self.messages = messages
        self.job_id = job_id

    def write(self, text: str) -> int:
        if text:
            self.messages.put(("log", self.job_id, text))
        return len(text)

    def flush(self) -> None:
        return None


def _normalize_profile_override(value: object, current: object) -> object:
    """Canonicalize JSON numerics before profile hashing and persistence."""
    if isinstance(current, float) and not isinstance(value, bool) and isinstance(value, (int, float)):
        return float(value)
    if (
        isinstance(current, tuple)
        and current
        and all(isinstance(item, float) for item in current)
        and isinstance(value, (list, tuple))
        and not any(isinstance(item, bool) for item in value)
    ):
        try:
            return tuple(float(item) for item in value)
        except (TypeError, ValueError):
            return value
    return value


def _baseline_override(value: object) -> BaselineSpec:
    if isinstance(value, BaselineSpec):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("baseline override must be a BaselineSpec or mapping.")
    required = {
        "method",
        "parameters",
        "context_pad_cm1",
        "provider",
        "provider_version",
        "irregular_grid_policy",
    }
    if set(value) != required:
        raise ValueError("baseline override must include exactly the documented fields.")
    parameters = value["parameters"]
    if not isinstance(parameters, Mapping):
        raise ValueError("baseline override parameters must be a mapping.")
    try:
        return BaselineSpec(
            method=str(value["method"]),
            parameters=freeze_json_mapping(parameters),
            context_pad_cm1=float(value["context_pad_cm1"]),
            provider=str(value["provider"]),
            provider_version=str(value["provider_version"]),
            irregular_grid_policy=str(value["irregular_grid_policy"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"baseline override is invalid: {error}") from error


def _challenger_override(value: object) -> BaselineChallengeSpec:
    if isinstance(value, BaselineChallengeSpec):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(
            "challenger override must be a BaselineChallengeSpec or mapping."
        )
    required = {
        "enabled",
        "methods",
        "center_drift_cm1",
        "width_relative_drift",
        "count_mismatch_is_sensitive",
    }
    if set(value) != required:
        raise ValueError(
            "challenger override must include exactly the documented fields."
        )
    methods = value["methods"]
    enabled = value["enabled"]
    count_sensitive = value["count_mismatch_is_sensitive"]
    if (
        isinstance(methods, (str, bytes))
        or not isinstance(methods, (list, tuple))
        or not isinstance(enabled, bool)
        or not isinstance(count_sensitive, bool)
    ):
        raise ValueError("challenger override has invalid array or boolean fields.")
    try:
        return BaselineChallengeSpec(
            enabled=enabled,
            methods=tuple(str(method) for method in methods),
            center_drift_cm1=float(value["center_drift_cm1"]),
            width_relative_drift=float(value["width_relative_drift"]),
            count_mismatch_is_sensitive=count_sensitive,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"challenger override is invalid: {error}") from error



def _candidate_support_text(candidate: PeakCandidate) -> str:
    return (
        f"{candidate.support_record_count}/{candidate.total_record_count} spectra "
        f"({candidate.support_fraction:.0%})"
    )


def _candidate_display_text(
    candidate: PeakCandidate,
    *,
    included: bool,
    ordinal: int,
) -> str:
    marker = "IN" if included else "  "
    visible = (
        f"[{marker}] P{ordinal} · {candidate.center_cm1:.1f} cm⁻¹ · "
        f"{_candidate_support_text(candidate)}"
    )
    return visible


def _candidate_scope_text(
    candidates: CandidateSet | None,
    raw_selection: CCRawSelection | None,
) -> str:
    """Describe record-path overlap without promoting it to local validation."""
    lines = [
        f"Discovery scope: {len(candidates.record_ids)} spectra."
        if candidates is not None else "Discovery scope: unavailable."
    ]
    if raw_selection is None:
        lines.append("Selected CC scope: unavailable; choose one original spot.")
    elif candidates is not None:
        discovery_paths = {Path(record_id) for record_id in candidates.record_ids}
        overlap = sum(path in discovery_paths for path in raw_selection.source_paths)
        lines.append(
            f"{overlap}/{len(raw_selection.source_paths)} selected record paths occur in the discovery snapshot."
        )
    lines.append("Local support: unavailable / pending spot review; not remeasured.")
    return "\n".join(lines)


def _candidate_support_details(
    candidates: CandidateSet | None,
    *,
    raw_selection: CCRawSelection | None = None,
    selected_regions: tuple[SelectedRegion, ...] = (),
) -> str:
    scope_lines = [_candidate_scope_text(candidates, raw_selection)]
    if raw_selection is not None:
        scope_lines.extend((
            f"Selected CC scope: {raw_selection.spot_id}",
            raw_selection.summary,
            *(str(path) for path in raw_selection.source_paths),
        ))
    scope_lines.append(
        "Current content has not been rechecked by this display. Path overlap is not local support."
    )
    if candidates is None:
        return "\nCandidate support: no discovery snapshot available.\n" + "\n".join(scope_lines) + "\n"
    scope_fingerprint = canonical_sha256({
        "record_ids": sorted(candidates.record_ids),
        "record_digests": [
            {"record_id": item.record_id, "sha256": item.sha256}
            for item in sorted(candidates.record_digests, key=lambda item: item.record_id)
        ],
    })
    config = candidates.config
    coverage_suffix = ":quarantined_insufficient_shared_coverage"
    exclusions = tuple(
        warning.removeprefix("record:").removesuffix(coverage_suffix)
        for warning in candidates.warnings
        if warning.startswith("record:") and warning.endswith(coverage_suffix)
    )
    lines = [
        "\nCandidate support — Discovery snapshot",
        *scope_lines,
        f"Discovery scope fingerprint (SHA-256): {scope_fingerprint}",
        f"Content digests: {len(candidates.record_digests)}/{len(candidates.record_ids)} discovery records (stored evidence).",
        f"Window: {candidates.search_range_cm1[0]:g}–{candidates.search_range_cm1[1]:g} cm⁻¹",
        "Scope is the discovery record list below; selecting another spot does not remeasure support.",
        "Support n/N spectra: n counts at most one retained observation per spectrum",
        "after the configured discovery filters. N includes admitted spectra with no retained peak.",
        "The denominator counts spectra, not spots.",
        f"Stored filters: primary baseline={config.baseline.method}; prominence/noise ratio={config.minimum_prominence_noise_ratio}.",
        f"Relative prominence={config.minimum_relative_prominence}; width settings: minimum={config.minimum_width_cm1} cm⁻¹, maximum={config.maximum_width_cm1}.",
        f"Minimum separation={config.minimum_separation_cm1} cm⁻¹; aggregation tolerance={config.aggregation_tolerance_cm1} cm⁻¹.",
        f"Candidate support settings: minimum records={config.minimum_support_records}, minimum fraction={config.minimum_support_fraction}.",
        "Single-spectrum discovery requires one. Existing discovery flags and exceptions still apply.",
        f"\nDiscovery denominator: {len(candidates.record_ids)} spectra",
        *(candidates.record_ids or ("No admitted discovery records.",)),
        f"\nExcluded from discovery denominator: {len(exclusions)} recorded shared-coverage exclusions",
        *(f"{record_id}: insufficient shared coverage (too few native points)" for record_id in exclusions),
        "Files rejected during loading are listed separately in Source QC for that loaded source.",
        "\nCandidate observations:",
    ]
    for ordinal, candidate in enumerate(candidates.candidates, start=1):
        lines.extend((
            f"P{ordinal} · {candidate.center_cm1:.1f} cm⁻¹ · {_candidate_support_text(candidate)}",
            f"Candidate ID: {candidate.candidate_id}",
            "Supporting records:",
            *(tuple(item.record_id for item in candidate.observations) or ("not recorded",)),
            "Flags: " + (", ".join(candidate.flags) or "none"),
        ))
        for region in selected_regions:
            if candidate.candidate_id in region.candidate_ids:
                lines.extend((
                    f"Confirmed region: {region.region_id} · bounds {region.bounds_cm1[0]:g}–{region.bounds_cm1[1]:g} cm⁻¹",
                    f"Confirmation origin: {region.selection_origin}; rationale: {region.rationale}",
                ))
    if not candidates.candidates:
        lines.append("No candidates discovered in this snapshot.")
    if candidates.warnings:
        lines.extend(("\nRecorded discovery notes:", *candidates.warnings))
    return "\n".join(lines) + "\n"


def _candidate_id_from_display(value: str) -> str:
    if "\t" in value:
        return value.rsplit("\t", maxsplit=1)[1]
    marker_end = value.find("] ")
    return value[marker_end + 2 :] if value.startswith("[") and marker_end >= 0 else value


def _model_choice_display_text(value: str) -> str:
    family, _separator, count_text = value.partition("/")
    family_label = family.replace("_", " ")
    component_label = "single peak" if count_text == "1" else f"{count_text}-peak model"
    return f"{family_label} / {component_label}"


def _aicc_display_text(assessment: ModelAssessment) -> str:
    value = assessment.aicc
    if value is not None and isfinite(float(value)):
        return f"{float(value):.2f}"
    if (
        "aicc_undefined" in assessment.rejection_reasons
        and assessment.n_points <= assessment.n_parameters + 1
    ):
        return (
            "unavailable (too few ROI points: "
            f"{assessment.n_points} used; need at least "
            f"{assessment.n_parameters + 2})"
        )
    return "unavailable"


def _workflow_focus_order(
    paths: PathWidgets,
    options: OptionsWidgets,
    controls: ControlsWidgets,
) -> tuple[tk.Misc, ...]:
    return (
        paths.source_entry,
        paths.browse_button,
        *options.analysis_type_buttons,
        *getattr(options, "analysis_mode_buttons", ()),
        *options.mode_buttons,
        *((options.fit_effort_combo,) if hasattr(options, "fit_effort_combo") else ()),
        *getattr(options, "setup_focus_controls", ()),
        *getattr(controls, "advanced_focus_controls", ()),
        controls.candidate_listbox,
        *((controls.merged_listbox,) if hasattr(controls, "merged_listbox") else ()),
        controls.select_candidate_button,
        controls.deselect_candidate_button,
        controls.merge_candidate_button,
        controls.clear_merge_button,
        controls.discover_button,
        controls.select_button,
        controls.assess_button,
        *(
            (controls.refit_button,)
            if hasattr(controls, "refit_button")
            else ()
        ),
        *(
            (controls.widen_button,)
            if hasattr(controls, "widen_button")
            else ()
        ),
        controls.decide_button,
        controls.run_button,
        *(
            (controls.export_button,)
            if hasattr(controls, "export_button")
            else ()
        ),
        controls.cancel_button,
        options.decision_region_combo,
        options.decision_choice_check_frame,
    )


def _can_accept_remaining_assessed_choices(draft: AnalysisPlanDraft) -> bool:
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        return False
    decisions = {item.region_id for item in draft.partial_decisions}
    recommendations = {item.region_id: item for item in draft.recommendations}
    for region in draft.selected_regions:
        if region.region_id in decisions:
            continue
        request = iterative_refit_request(draft, region.region_id)
        if isinstance(request, Mapping) and request.get("attempts"):
            return False
        recommendation = recommendations.get(region.region_id)
        if (
            recommendation is None
            or recommendation.status != "recommended"
            or recommendation.recommendation is None
        ):
            return False
        if not any(
            assessment.choice == recommendation.recommendation
            and assessment.eligible
            for assessment in recommendation.assessments
        ):
            return False
    return bool(draft.selected_regions)


def _independent_rebuild_ready(
    draft: AnalysisPlanDraft,
    result: object | None,
) -> bool:
    if result is not None or draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        return False
    recommendations = {item.region_id: item for item in draft.recommendations}
    return any(
        (recommendation := recommendations.get(region.region_id)) is not None
        and recommendation.status == "no_eligible_model"
        and recommendation.assessment_operation == "ready"
        and recommendation.assessment_input_sha256 is not None
        and bool(region.candidate_ids)
        and supports_voltage_independent_bounds(region.bounds_cm1)
        for region in draft.selected_regions
    )


def _final_analysis_ready(
    draft: AnalysisPlanDraft, resolved_plan: ResolvedAnalysisPlan | None,
    result: AnalysisResult | None = None,
) -> bool:
    return resolved_plan is not None or bool(
        result is not None
        and any(item.records for item in result.voltage_independent_results)
        and draft.lifecycle in {"assessed", "awaiting_decisions"}
    )


def _final_fit_counts(
    result: object,
) -> tuple[int, int, int, int] | None:
    if not isinstance(result, AnalysisResult) or result.plan is None:
        return None
    fits = tuple(
        fit
        for region in result.region_results
        for fit in region.fits
    )
    successful = sum(fit.success for fit in fits)
    failed_records = {
        fit.filepath
        for fit in fits
        if not fit.success
    }
    failed_regions = {
        region.region.region_id
        for region in result.region_results
        if not any(fit.success for fit in region.fits)
    }
    return successful, len(fits), len(failed_records), len(failed_regions)


class AnalysisController:
    def __init__(self, app: "SersGuiApp") -> None:
        self.app = app
        self.workflow = app.state.workflow

    @property
    def can_run(self) -> bool:
        result = self.app.state.last_result
        if isinstance(result, AnalysisResult) and result.voltage_independent_results:
            return _final_analysis_ready(self.workflow.draft, None, result)
        return (
            _final_analysis_ready(self.workflow.draft, self.workflow.resolved_plan)
            and self.workflow.resolved_generation == self.workflow.generation
            and self.workflow.resolved_draft_sha256
            == self.workflow.draft.content_sha256
        )

    def sync_decision_controls(self) -> None:
        draft = self.workflow.draft
        decided = {decision.region_id for decision in draft.partial_decisions}
        unresolved = tuple(
            recommendation.region_id
            for recommendation in draft.recommendations
            if recommendation.region_id not in decided
        )
        self.workflow.decision_regions_var.set(unresolved)
        current = self.workflow.decision_region_var.get()
        if current not in unresolved:
            self.workflow.decision_region_var.set(unresolved[0] if unresolved else "")
        self.sync_decision_choice()

    def sync_decision_choice(self) -> None:
        region_id = self.workflow.decision_region_var.get()
        recommendation = next(
            (
                item
                for item in self.workflow.draft.recommendations
                if item.region_id == region_id
            ),
            None,
        )
        eligible = (
            ()
            if recommendation is None
            else tuple(
                assessment.choice
                for assessment in recommendation.assessments
                if assessment.eligible
            )
        )
        choices = eligible
        values = tuple(
            f"{choice.family}/{choice.component_count}" for choice in choices
        )
        self.workflow.decision_choices_var.set(values)
        preferred = (
            None if recommendation is None else recommendation.recommendation
        )
        preferred_text = (
            ""
            if preferred is None
            else f"{preferred.family}/{preferred.component_count}"
        )
        self.workflow.decision_choice_var.set(
            preferred_text if preferred_text in values else (values[0] if values else "")
        )
        self.sync_decision_evidence()

    def sync_decision_evidence(self) -> None:
        region_id = self.workflow.decision_region_var.get()
        choice_text = self.workflow.decision_choice_var.get()
        recommendation = next(
            (
                item
                for item in self.workflow.draft.recommendations
                if item.region_id == region_id
            ),
            None,
        )
        assessment = None
        if recommendation is not None and "/" in choice_text:
            family, count_text = choice_text.split("/", 1)
            choice = ModelChoice(family, int(count_text))
            assessment = next(
                (
                    item
                    for item in recommendation.assessments
                    if item.choice == choice
                ),
                None,
            )
        if recommendation is None or assessment is None:
            if recommendation is not None and recommendation.status == "no_eligible_model":
                reasons = tuple(dict.fromkeys(
                    reason
                    for item in recommendation.assessments
                    for reason in item.rejection_reasons
                ))
                infos = tuple(describe_rejection(reason) for reason in reasons)
                lines = [
                    f"{info.label_ko} [{info.code}] · {info.explanation_ko}"
                    if info.category != "unknown"
                    else info.code
                    for info in infos
                ]
                actions = tuple(dict.fromkeys(
                    info.suggested_action_ko
                    for info in infos
                    if info.category != "unknown"
                ))
                text = "No eligible model · " + (
                    "\n".join(lines) or recommendation.rationale
                )
                if actions:
                    text += "\n→ " + "\n→ ".join(actions)
                self.workflow.decision_evidence_var.set(text)
                return
            self.workflow.decision_evidence_var.set(
                "Assess models to compare evidence."
            )
            return
        status = (
            "recommended"
            if assessment.choice == recommendation.recommendation
            else "eligible"
        )
        aicc = _aicc_display_text(assessment)
        bic = "unavailable" if assessment.bic is None else f"{assessment.bic:.2f}"
        reduced_chi2 = (
            "unavailable"
            if assessment.reduced_chi2 is None
            else f"{assessment.reduced_chi2:.2f}"
        )
        reason = ""
        if assessment.eligible:
            differs = (
                recommendation.recommendation != assessment.choice
                or recommendation.status == "ambiguous"
            )
            reason = "\n" + build_decision_reason(
                recommendation,
                f"{assessment.choice.family}_{assessment.choice.component_count}",
                "analyst_override" if differs else "analyst_accept",
            )
        self.workflow.decision_evidence_var.set(
            f"{status} · AICc {aicc} · BIC {bic} · χ²ν {reduced_chi2}{reason}"
        )

    def publish(self, value: AnalysisResult) -> None:
        if value.draft is not None:
            pending_refits = tuple(
                region.region_id for region in self.workflow.draft.selected_regions
                if (request := iterative_refit_request(self.workflow.draft, region.region_id))
                and not request.get("attempts")
            )
            if value.draft.lifecycle == "discovered":
                self.workflow.selected_candidate_ids.clear()
                self.workflow.merged_candidate_groups.clear()
            self.workflow.draft = value.draft
            self.workflow.last_valid_draft = value.draft
            self.workflow.resolved_plan = None
            self.workflow.resolved_generation = None
            self.workflow.resolved_draft_sha256 = None
            if value.voltage_independent_finalized:
                self.workflow.last_result = value
                self.workflow.draft_status_var.set(
                    "Final: voltage-independent diagnostics · global plan unresolved"
                )
            else:
                self.workflow.draft_status_var.set(f"Draft: {value.draft.lifecycle}")
            if len(pending_refits) == 1:
                self.workflow.decision_region_var.set(pending_refits[0])
            self.sync_decision_controls()
        else:
            assert value.plan is not None
            self.workflow.resolved_plan = value.plan
            self.workflow.last_result = value
            self.workflow.draft_status_var.set("Plan: resolved")
        self.workflow.evidence_var.set(self._evidence_text(value))
        refresh = getattr(self.app, "_refresh_workflow_controls", None)
        if refresh is not None:
            refresh()

    def _evidence_text(self, value: AnalysisResult) -> str:
        draft = value.draft
        if draft is not None and draft.recommendations:
            regions = []
            for recommendation in draft.recommendations:
                request = iterative_refit_request(draft, recommendation.region_id)
                attempts = (
                    request.get("attempts")
                    if isinstance(request, Mapping)
                    else None
                )
                if isinstance(attempts, list) and attempts:
                    attempt = attempts[-1]
                    alternatives = attempt.get("alternatives", [])
                    alternatives = alternatives if isinstance(alternatives, list) else []
                    eligible_count = sum(
                        bool(item.get("eligible"))
                        for item in alternatives
                        if isinstance(item, Mapping)
                    )
                    rounds = [
                        matrix.get("optimization_rounds")
                        for item in alternatives
                        if isinstance(item, Mapping)
                        for matrix in item.get("matrices", [])
                        if isinstance(matrix, Mapping)
                        and matrix.get("optimization_rounds") is not None
                    ]
                    reasons = tuple(dict.fromkeys(
                        reason
                        for item in alternatives
                        if isinstance(item, Mapping) and not item.get("eligible")
                        for reason in item.get("rejection_reasons", [])
                    ))
                    regions.append(
                        f"{recommendation.region_id}: iterative refit "
                        f"{attempt.get('outcome', 'unknown')}; "
                        f"{len(alternatives)} alternatives, {eligible_count} eligible; "
                        f"optimization rounds {','.join(map(str, rounds)) or 'unavailable'}; "
                        f"rejected: {', '.join(reasons) or 'none'}"
                    )
                assessments = " | ".join(
                    (
                        f"{assessment.choice.family}/{assessment.choice.component_count}: "
                        f"AICc {_aicc_display_text(assessment)}; "
                        + (
                            "chi2=unavailable"
                            if assessment.chi2 is None
                            or assessment.chi2_dof is None
                            or assessment.reduced_chi2 is None
                            else (
                                f"chi2={assessment.chi2:.6g}; "
                                f"dof={assessment.chi2_dof}; "
                                f"reduced_chi2={assessment.reduced_chi2:.6g}; "
                                + (
                                    "p=unavailable"
                                    if assessment.chi2_p_value is None
                                    else f"p={assessment.chi2_p_value:.6g}"
                                )
                            )
                        )
                        + "; "
                        f"{'eligible' if assessment.eligible else 'ineligible'}"
                        + (
                            "; rejected: " + ", ".join(assessment.rejection_reasons)
                            if assessment.rejection_reasons
                            else ""
                        )
                    )
                    for assessment in recommendation.assessments
                )
                if not assessments:
                    assessments = f"{recommendation.status}; {recommendation.rationale}"
                regions.append(f"{recommendation.region_id}: {assessments}")
            if value.voltage_independent_results:
                from .analysis_rendering import voltage_independent_summary

                regions.insert(0, voltage_independent_summary(value))
            return "\n".join(regions)
        if draft is not None and draft.candidates is not None:
            parts = []
            for candidate in draft.candidates.candidates:
                width = (
                    "unavailable"
                    if candidate.width_cm1 is None
                    else f"{candidate.width_cm1:.2f} cm⁻¹"
                )
                flags = ",".join(candidate.flags) or "none"
                parts.append(
                    f"{candidate.candidate_id}: center={candidate.center_cm1:.2f}, "
                    f"width={width}, support={candidate.support_fraction:.0%}, "
                    f"flags={flags}"
                )
            return " | ".join(parts) or "No eligible candidates were discovered."
        if value.plan is not None:
            return (
                f"Resolved plan {value.plan.content_sha256[:12]} with "
                f"{len(value.plan.selected_regions)} region(s)."
            )
        return ""

    def _reset_draft(
        self,
        profile_source_kind: Literal[
            "built_in", "file", "workspace", "cli_override", "ui_override"
        ]
        | None = None,
        *,
        fitting_overrides: Mapping[str, int] | None = None,
    ) -> AnalysisPlanDraft:
        if profile_source_kind is not None:
            self.workflow.profile_source_kind = profile_source_kind
        profile = self.workflow.profile
        previous_provenance = dict(self.workflow.draft.preprocessing_provenance)
        fitting = dict(previous_provenance.get("fitting", ()))
        if fitting_overrides:
            fitting.update(fitting_overrides)
        lifecycle = (
            "needs_baseline_review"
            if profile.discovery.baseline.method == "asls"
            else "needs_discovery"
        )
        preprocessing_provenance = staged_preprocessing_provenance(
            profile,
            self.workflow.profile_source_kind,
            despike_enabled=self.workflow.despike_enabled_var.get(),
            despike_threshold=self.workflow.despike_threshold,
            despike_max_passes=self.workflow.despike_max_passes,
            despike_max_width_cm1=self.workflow.despike_max_width_cm1,
            endpoint_leveling_enabled=self.workflow.endpoint_leveling_enabled_var.get(),
            endpoint_leveling_fraction=self.workflow.endpoint_leveling_fraction,
        )
        if fitting:
            preprocessing_provenance["fitting"] = fitting
        if "refinement_iterations" in previous_provenance:
            preprocessing_provenance["refinement_iterations"] = previous_provenance["refinement_iterations"]
        replacement = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=profile,
            preprocessing_provenance=preprocessing_provenance,
        )
        if self.workflow.spot_combination is not None:
            provenance = dict(replacement.preprocessing_provenance)
            provenance["spot_combination"] = self.workflow.spot_combination.model_dump(mode="json")
            replacement = build_analysis_plan_draft(
                lifecycle=replacement.lifecycle, acquisition_profile=profile,
                preprocessing_provenance=provenance,
            )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.resolved_generation = None
        self.workflow.resolved_draft_sha256 = None
        self.workflow.last_result = None
        self.workflow.admission_acknowledgement = None
        self.workflow.source_quality = None
        self.workflow.source_qc_summary_var.set(NO_SOURCE_ADMISSION_TEXT)
        self.workflow.loaded_plan_sha256 = None
        self.workflow.loaded_plan_var.set(NO_LOADED_PLAN_TEXT)
        self.workflow.generation += 1
        self.workflow.manual_bounds_var.set("")
        self.workflow.manual_bounds_generation = self.workflow.generation
        self.workflow.selected_candidate_ids.clear()
        self.workflow.merged_candidate_groups.clear()
        self.workflow.decision_regions_var.set(())
        self.workflow.decision_region_var.set("")
        self.workflow.decision_choice_var.set("")
        self.workflow.draft_status_var.set(f"Draft: {replacement.lifecycle}")
        self._clear_app_outputs()
        return replacement

    def apply_fitting_effort(self, name: str) -> AnalysisPlanDraft:
        if self.app._is_busy():
            raise RuntimeError("Wait for the active operation before changing fitting effort.")
        profiles = getattr(self.app.core, "NIR_SPEED_PROFILES", {})
        if name not in profiles:
            raise ValueError("Choose an available final-fit effort.")
        preset = profiles[name]
        attempts = int(preset.fit_attempts)
        refinement = int(preset.refinement_iterations)
        if attempts <= 0 or refinement <= 0:
            raise ValueError("Fitting effort must use positive iteration counts.")
        previous = self.workflow.draft
        provenance: dict[str, Any] = dict(previous.preprocessing_provenance)
        fitting = dict(provenance.get("fitting", ()))
        if (int(fitting.get("fit_attempts", 6)) == attempts
                and int(provenance.get("refinement_iterations", 3)) == refinement):
            return previous
        defaults: dict[str, Any] = staged_preprocessing_provenance(
            self.workflow.profile, self.workflow.profile_source_kind,
            despike_enabled=self.workflow.despike_enabled_var.get(),
            despike_threshold=self.workflow.despike_threshold,
            despike_max_passes=self.workflow.despike_max_passes,
            despike_max_width_cm1=self.workflow.despike_max_width_cm1,
            endpoint_leveling_enabled=self.workflow.endpoint_leveling_enabled_var.get(),
            endpoint_leveling_fraction=self.workflow.endpoint_leveling_fraction,
        )
        defaults.update(provenance)
        provenance = defaults
        fitting = dict(provenance.get("fitting", ()))
        fitting["fit_attempts"] = attempts
        provenance["fitting"] = fitting
        provenance["refinement_iterations"] = refinement
        provenance.pop("speed_profile", None)
        provenance.pop("iterative_refit", None)
        lifecycle = previous.lifecycle
        if previous.selected_regions:
            lifecycle = "regions_selected"
        elif previous.candidates is not None:
            lifecycle = "discovered"
        replacement = build_analysis_plan_draft(
            lifecycle=lifecycle, acquisition_profile=previous.acquisition_profile,
            candidates=previous.candidates, suggested_regions=previous.suggested_regions,
            selected_regions=previous.selected_regions,
            preprocessing_provenance=provenance,
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.resolved_generation = None
        self.workflow.resolved_draft_sha256 = None
        self.workflow.last_result = None
        self.workflow.admission_acknowledgement = None
        self.workflow.loaded_plan_sha256 = None
        self.workflow.loaded_plan_var.set(NO_LOADED_PLAN_TEXT)
        self.workflow.generation += 1
        self.workflow.manual_bounds_generation = self.workflow.generation
        self.workflow.draft_status_var.set(f"Draft: {replacement.lifecycle}")
        self._clear_app_outputs()
        self.sync_decision_controls()
        return replacement

    def _clear_app_outputs(self) -> None:
        state = self.app.state
        state.last_result = None
        state.last_config = None
        active_thread = getattr(self.app, "active_thread", None)
        worker_active = active_thread is not None and active_thread.is_alive()
        state.running = worker_active
        state.cancelling = worker_active
        cancel_event = getattr(self.app, "cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        if hasattr(state, "last_export"):
            state.last_export = None
        invalidate_publication = getattr(
            self.app, "_invalidate_publication_evidence", None
        )
        if invalidate_publication is not None:
            invalidate_publication()
        else:
            state.last_publication_evidence = None
            state.last_publication_error = None
            state.last_publication_evidence_generation = None
        output = getattr(self.app, "output", None)
        if output is not None:
            output.clear_output()

    def widen_active_region(self) -> AnalysisPlanDraft:
        region_id = self.workflow.decision_region_var.get().strip()
        if not region_id:
            raise ValueError("Choose a region with no eligible model before widening it.")
        previous = next(
            item
            for item in self.workflow.draft.selected_regions
            if item.region_id == region_id
        )
        replacement = widen_no_eligible_region(self.workflow.draft, region_id)
        widened = next(
            item for item in replacement.selected_regions if item.region_id == region_id
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.resolved_generation = None
        self.workflow.resolved_draft_sha256 = None
        self.workflow.generation += 1
        self.workflow.decision_regions_var.set(())
        self.workflow.decision_region_var.set("")
        self.workflow.decision_choices_var.set(())
        self.workflow.decision_choice_var.set("")
        self.workflow.draft_status_var.set("Draft: regions selected")
        self.workflow.evidence_var.set(
            f"{region_id}: range widened from "
            f"{previous.bounds_cm1[0]:.2f}–{previous.bounds_cm1[1]:.2f} to "
            f"{widened.bounds_cm1[0]:.2f}–{widened.bounds_cm1[1]:.2f} cm⁻¹; "
            "reassessment pending."
        )
        self._clear_app_outputs()
        return replacement

    def refit_active_region(self) -> AnalysisPlanDraft:
        region_id = self.workflow.decision_region_var.get().strip()
        if not region_id:
            raise ValueError(
                "Choose a region with a numerical rejection before iterative refit."
            )
        region = next(
            item
            for item in self.workflow.draft.selected_regions
            if item.region_id == region_id
        )
        replacement = iterative_refit_region(self.workflow.draft, region_id)
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.resolved_generation = None
        self.workflow.resolved_draft_sha256 = None
        self.workflow.generation += 1
        self.workflow.decision_regions_var.set(())
        self.workflow.decision_region_var.set("")
        self.workflow.decision_choices_var.set(())
        self.workflow.decision_choice_var.set("")
        self.workflow.draft_status_var.set("Draft: regions selected")
        self.workflow.evidence_var.set(
            f"{region_id}: iterative refit requested (same range "
            f"{region.bounds_cm1[0]:.2f}–{region.bounds_cm1[1]:.2f} cm⁻¹, "
            "rounds 4–6); reassessment pending."
        )
        self._clear_app_outputs()
        return replacement

    def invalidate_for_source_change(self, source: str) -> AnalysisPlanDraft:
        del source
        self.workflow.spot_records = ()
        self.workflow.pending_spot_ids.clear()
        self.workflow.spot_combination = None
        self.workflow.spot_cohort_var.set("")
        self.workflow.spot_status_var.set("Load spots to select raw contributors.")
        close_reviews = getattr(self.app, "_close_spot_reviews", None)
        if close_reviews is not None:
            close_reviews()
            self.app._refresh_spot_list()
        replacement = self._reset_draft()
        self.workflow.evidence_var.set("Source changed; discover candidates again.")
        self.app.state.status_var.set("Source changed; draft reset")
        return replacement

    def invalidate_for_preprocessing_change(self) -> AnalysisPlanDraft:
        replacement = self._reset_draft()
        self.workflow.evidence_var.set("Preprocessing changed; discover spectra again.")
        self.app.state.status_var.set("Preprocessing changed; draft reset")
        return replacement

    def invalidate_for_analysis_type_change(self) -> AnalysisPlanDraft:
        replacement = self._reset_draft()
        self.workflow.evidence_var.set(
            "Analysis path changed; choose a source and start the new review."
        )
        self.app.state.status_var.set("Analysis path changed; draft reset")
        return replacement

    def restart_discovery(self) -> AnalysisPlanDraft:
        replacement = self._reset_draft()
        self.workflow.evidence_var.set(
            "New discovery started; prior unpublished results were cleared."
        )
        self.app.state.status_var.set("New discovery; draft reset")
        return replacement

    def reset_to_basic_profile(self) -> AnalysisPlanDraft:
        from sers_core.config import built_in_acquisition_profile

        profile = built_in_acquisition_profile()
        self.workflow.despike_enabled_var.set(True)
        self.workflow.endpoint_leveling_enabled_var.set(True)
        self.workflow.endpoint_leveling_fraction = 0.02
        self.workflow.profile = profile
        self.workflow.profile_base_id = profile.profile_id
        self.workflow.profile_sha256 = acquisition_profile_sha256(profile)
        self.workflow.profile_display_var.set(
            f"Profile: {profile.profile_id} (built-in)"
        )
        return self._reset_draft(profile_source_kind="built_in")

    def apply_imported_profile(self, profile: AcquisitionProfile) -> AnalysisPlanDraft:
        """Adopt a validated imported profile and invalidate the staged draft."""
        self.workflow.profile = profile
        self.workflow.profile_base_id = profile.profile_id.split("@", 1)[0]
        self.workflow.profile_sha256 = acquisition_profile_sha256(profile)
        self.workflow.profile_display_var.set(f"Profile: {profile.profile_id} (file)")
        replacement = self._reset_draft(profile_source_kind="file")
        self.workflow.evidence_var.set(
            "Acquisition profile imported; discover candidates again."
        )
        return replacement

    def apply_advanced_overrides(
        self,
        overrides: Mapping[str, object],
    ) -> AnalysisPlanDraft:
        profile = self.workflow.profile
        region_fields = set(profile.region_search.__dataclass_fields__)
        discovery_fields = set(profile.discovery.__dataclass_fields__)
        region_updates = {
            key: _normalize_profile_override(
                value,
                getattr(profile.region_search, key),
            )
            for key, value in overrides.items()
            if key in region_fields
        }
        discovery_updates = {
            key: _normalize_profile_override(
                value,
                getattr(profile.discovery, key),
            )
            for key, value in overrides.items()
            if key in discovery_fields
        }
        for optional_float in ("maximum_width_cm1", "smoothing_window_cm1"):
            value = discovery_updates.get(optional_float)
            if (
                value is not None
                and not isinstance(value, bool)
                and isinstance(value, (int, float))
            ):
                discovery_updates[optional_float] = float(value)
        fitting_fields = {
            "assessment_fit_attempts",
            "assessment_fit_maxfev",
        }
        fitting_updates: dict[str, int] = {}
        for key in fitting_fields.intersection(overrides):
            value = overrides[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer.")
            fitting_updates[key] = value
        unknown = set(overrides) - region_fields - discovery_fields - fitting_fields
        if unknown:
            raise ValueError(
                f"Unknown acquisition-profile overrides: {sorted(unknown)!r}."
            )
        if "baseline" in discovery_updates:
            discovery_updates["baseline"] = _baseline_override(
                discovery_updates["baseline"]
            )
        if "challengers" in discovery_updates:
            challenger_value = discovery_updates["challengers"]
            if isinstance(challenger_value, Mapping) and "baseline" not in overrides:
                raise ValueError(
                    "challenger mapping override requires an explicit baseline "
                    "mapping in the same replacement."
                )
            discovery_updates["challengers"] = _challenger_override(challenger_value)
        try:
            derived = derive_acquisition_profile(
                profile,
                region_search=replace(profile.region_search, **region_updates),
                discovery=replace(profile.discovery, **discovery_updates),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Acquisition-profile override is invalid: {error}"
            ) from error
        self.workflow.profile = derived
        self.workflow.profile_source_kind = "ui_override"
        self.workflow.profile_base_id = derived.profile_id.split("@", 1)[0]
        self.workflow.profile_sha256 = acquisition_profile_sha256(derived)
        self.workflow.profile_display_var.set(
            f"Profile: {derived.profile_id} (ui override)"
        )
        return self._reset_draft(fitting_overrides=fitting_updates)

    def select_candidate_ids(self, candidate_ids: tuple[str, ...]) -> None:
        self._require_candidate_selection_editable()
        self.workflow.selected_candidate_ids.update(candidate_ids)

    def deselect_candidate_ids(self, candidate_ids: tuple[str, ...]) -> None:
        self._require_candidate_selection_editable()
        self.workflow.selected_candidate_ids.difference_update(candidate_ids)
        self.workflow.merged_candidate_groups[:] = [
            group
            for group in self.workflow.merged_candidate_groups
            if not set(group).intersection(candidate_ids)
        ]

    def _require_candidate_selection_editable(self) -> None:
        if self.workflow.draft.lifecycle != "discovered":
            raise ValueError(
                "Candidate selections are locked after regions are confirmed; "
                "restart discovery to revise them."
            )

    def merge_selected_candidates(
        self,
        candidate_ids: tuple[str, ...] | None = None,
    ) -> None:
        self._require_candidate_selection_editable()
        if self.workflow.draft.candidates is None:
            raise ValueError("Discover candidates before merging.")
        group = (
            _selected_ids_in_candidate_order(
                self.workflow.draft.candidates.candidates,
                self.workflow.selected_candidate_ids,
            )
            if candidate_ids is None
            else tuple(dict.fromkeys(candidate_ids))
        )
        if len(group) < 2:
            raise ValueError("Select at least two candidates before merging.")
        known = {
            candidate.candidate_id
            for candidate in self.workflow.draft.candidates.candidates
        }
        unknown = set(group) - known
        if unknown:
            raise ValueError(f"Unknown candidate(s): {sorted(unknown)!r}.")
        already_merged = {
            candidate_id
            for merged_group in self.workflow.merged_candidate_groups
            for candidate_id in merged_group
        }
        overlap = already_merged.intersection(group)
        if overlap:
            raise ValueError(
                f"Candidate(s) already belong to a merged region: {sorted(overlap)!r}."
            )
        if candidate_ids is not None:
            self.workflow.selected_candidate_ids.update(group)
        self.workflow.merged_candidate_groups.append(group)
        self.workflow.selected_candidate_ids.difference_update(group)

    def unmerge_candidate_groups(self, indices: tuple[int, ...]) -> None:
        self._require_candidate_selection_editable()
        selected_indices = set(indices)
        self.workflow.merged_candidate_groups[:] = [
            group
            for index, group in enumerate(self.workflow.merged_candidate_groups)
            if index not in selected_indices
        ]

    def select_regions(
        self,
        *,
        candidate_ids: tuple[str, ...] | None = None,
        merged_candidate_groups: tuple[tuple[str, ...], ...] | None = None,
    ) -> AnalysisPlanDraft:
        self._require_candidate_selection_editable()
        draft = self.workflow.draft
        if draft.candidates is None:
            raise ValueError("Discover candidates before selecting regions.")
        candidate_map = {
            candidate.candidate_id: candidate
            for candidate in draft.candidates.candidates
        }
        selected_ids = (
            _selected_ids_in_candidate_order(
                draft.candidates.candidates,
                self.workflow.selected_candidate_ids,
            )
            if candidate_ids is None
            else candidate_ids
        )
        merged_groups = (
            tuple(self.workflow.merged_candidate_groups)
            if merged_candidate_groups is None
            else merged_candidate_groups
        )
        groups = [(candidate_id,) for candidate_id in selected_ids] + [
            tuple(group) for group in merged_groups
        ]
        if any(not group for group in groups):
            raise ValueError("Merged candidate groups must be non-empty.")
        flattened = [candidate_id for group in groups for candidate_id in group]
        if len(flattened) != len(set(flattened)):
            raise ValueError("A candidate can belong to only one selected region.")
        unknown = set(flattened) - set(candidate_map)
        if unknown:
            raise ValueError(
                f"Selected regions reference unknown candidates: {sorted(unknown)!r}."
            )
        selected: list[SelectedRegion] = [
            SelectedRegion(
                region_id=f"candidate-{index}",
                bounds_cm1=candidate_region_bounds(
                    draft.acquisition_profile,
                    tuple(candidate_map[item] for item in group),
                    draft.candidates.search_range_cm1,
                ),
                candidate_ids=group,
                selection_origin="automatic",
                rationale=(
                    "Tk analyst selected a candidate."
                    if len(group) == 1
                    else "Tk analyst merged candidates into one region."
                ),
            )
            for index, group in enumerate(groups, start=1)
        ]
        manual = self.workflow.manual_bounds_var.get().strip()
        if manual and self.workflow.manual_bounds_generation != self.workflow.generation:
            raise ValueError(
                "Manual bounds are from an earlier analysis context; enter them again."
            )
        if manual:
            fields = [
                item.strip()
                for item in manual.replace(";", ",").split(",")
                if item.strip()
            ]
            if len(fields) != 2:
                raise ValueError("Manual bounds must be START, END.")
            low, high = (float(item) for item in fields)
            if low >= high:
                raise ValueError("Manual bounds require start < end.")
            selected.append(
                SelectedRegion(
                    region_id=f"manual-{canonical_sha256([low, high])[:12]}",
                    bounds_cm1=(low, high),
                    candidate_ids=(),
                    selection_origin="manual",
                    rationale="Tk manual bounds",
                )
            )
        if not selected:
            raise ValueError("Select at least one discovered or manual region.")
        assert_region_selection_allowed(
            retained=(),
            proposed=selected,
            candidates=draft.candidates.candidates,
        )
        replacement = build_analysis_plan_draft(
            lifecycle="regions_selected",
            acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates,
            suggested_regions=draft.suggested_regions,
            selected_regions=tuple(selected),
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.resolved_generation = None
        self.workflow.resolved_draft_sha256 = None
        self.workflow.selected_candidate_ids.clear()
        self.workflow.merged_candidate_groups.clear()
        self.workflow.draft_status_var.set("Draft: regions selected")
        return replacement

    def save_decision(self) -> AnalysisPlanDraft:
        draft = self.workflow.draft
        if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
            raise ValueError("Assess models before saving a decision.")
        region_id = self.workflow.decision_region_var.get().strip()
        choice_text = self.workflow.decision_choice_var.get().strip()
        if not region_id or "/" not in choice_text:
            raise ValueError("Choose an unresolved region and an eligible model.")
        family, count_text = choice_text.split("/", 1)
        choice = ModelChoice(family, int(count_text))
        recommendation = next((item for item in draft.recommendations if item.region_id == region_id), None)
        if recommendation is None:
            raise ValueError("Choose a region present in the assessment.")
        assessment = next(
            (
                item
                for item in recommendation.assessments
                if item.choice == choice
            ),
            None,
        )
        if assessment is None:
            raise ValueError("The selected alternative was not assessed.")
        if not assessment.eligible:
            raise ValueError("Choose an eligible model.")
        differs = (
            recommendation.recommendation != choice
            or recommendation.status == "ambiguous"
        )
        origin = "analyst_override" if differs else "analyst_accept"
        reason = build_decision_reason(
            recommendation, f"{choice.family}_{choice.component_count}", origin,
        )
        decision = FinalRegionDecision(
            region_id=region_id,
            choice=choice,
            origin=origin,
            override_reason=reason,
            decided_by=None,
            decided_at=None,
        )
        decisions = {item.region_id: item for item in draft.partial_decisions}
        decisions[region_id] = decision
        lifecycle = (
            "awaiting_decisions"
            if len(decisions) < len(draft.selected_regions)
            else "assessed"
        )
        replacement = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates,
            suggested_regions=draft.suggested_regions,
            selected_regions=draft.selected_regions,
            recommendations=draft.recommendations,
            partial_decisions=tuple(decisions[key] for key in sorted(decisions)),
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.draft_status_var.set(f"Draft: {replacement.lifecycle}")
        self.sync_decision_controls()
        return replacement

    def promote(self) -> ResolvedAnalysisPlan:
        plan = resolve_analysis_plan(self.workflow.draft)
        self.workflow.resolved_plan = plan
        self.workflow.resolved_generation = self.workflow.generation
        self.workflow.resolved_draft_sha256 = self.workflow.draft.content_sha256
        self.workflow.draft_status_var.set("Plan: resolved")
        return plan

    def accept_recommendations(self) -> AnalysisPlanDraft:
        replacement = accept_recommended_decisions(
            self.workflow.draft,
            decided_by=None,
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.draft_status_var.set("Draft: assessed; recommendations accepted")
        return replacement

    def accept_remaining_assessed_choices(self) -> AnalysisPlanDraft:
        draft = self.workflow.draft
        if not _can_accept_remaining_assessed_choices(draft):
            raise ValueError(
                "Every unresolved region needs an eligible assessed choice."
            )
        decisions = {item.region_id: item for item in draft.partial_decisions}
        for recommendation in draft.recommendations:
            if recommendation.region_id in decisions:
                continue
            choice = recommendation.recommendation
            if choice is None:
                continue
            decisions[recommendation.region_id] = FinalRegionDecision(
                region_id=recommendation.region_id,
                choice=choice,
                origin="analyst_accept",
                override_reason=build_decision_reason(
                    recommendation, f"{choice.family}_{choice.component_count}",
                    "analyst_accept",
                ),
                decided_by=None,
                decided_at=None,
            )
        replacement = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates,
            suggested_regions=draft.suggested_regions,
            selected_regions=draft.selected_regions,
            recommendations=draft.recommendations,
            partial_decisions=tuple(decisions[key] for key in sorted(decisions)),
            preprocessing_provenance=draft.preprocessing_provenance,
        )
        self.workflow.draft = replacement
        self.workflow.last_valid_draft = replacement
        self.workflow.resolved_plan = None
        self.workflow.draft_status_var.set(
            "Draft: assessed; remaining choices accepted"
        )
        return replacement


class SersGuiApp:
    def __init__(self, core: Any, root: tk.Tk, *, initial_task: str = "peak") -> None:
        self.core = core
        self.root = root
        self.root.title("SERS Lab Console")
        initial_width, initial_height = 1160, 900
        self.root.geometry(f"{initial_width}x{initial_height}")
        self.root.minsize(390, 640)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        configure_app_style(root)

        default_root = str(getattr(core, "DEFAULT_DATA_ROOT", Path.cwd()))
        self.state: GuiState = create_gui_state(root, default_root)
        self.output = OutputWindow(root, self.state.status_var)
        self.events: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        self.cancel_event = threading.Event()
        self.active_thread: threading.Thread | None = None
        self._publication_reviews: list[PublicationReviewWindow] = []
        self.analysis_mode_var = tk.StringVar(root, initial_task)
        self.potential_source_var = tk.StringVar(root, "")
        self.potential_metadata_json_var = tk.StringVar(root, "{}")
        self.potential_metadata_file_var = tk.StringVar(root, "")
        self.potential_summary_var = tk.StringVar(
            root, "Choose a dedicated raw source or use explicitly loaded raw records, then review candidates."
        )
        self.potential_status_var = tk.StringVar(root, "Source review required before role assignment.")
        self.potential_error_var = tk.StringVar(root, "")
        self.potential_models_var = tk.StringVar(root, "R,S,RS,R_W,RS_W,E3")
        self.potential_background_var = tk.StringVar(root, "spline")
        self.potential_noise_model_var = tk.StringVar(root, "ar1")
        self.potential_settings_json_var = tk.StringVar(root, "{}")
        self.potential_bootstrap_replicates_var = tk.StringVar(root, "0")
        self.potential_bootstrap_block_size_var = tk.StringVar(root, "8")
        self.potential_bootstrap_shared_var = tk.BooleanVar(root, False)
        self.potential_bootstrap_model_var = tk.StringVar(root, "")
        self.potential_role_vars = {
            role: tk.StringVar(root, "") for role, _label in _POTENTIAL_ROLE_FIELDS
        }
        self.potential_bounds_low_vars = {
            role: tk.StringVar(root, "") for role, _label in _POTENTIAL_ROLE_FIELDS
        }
        self.potential_bounds_high_vars = {
            role: tk.StringVar(root, "") for role, _label in _POTENTIAL_ROLE_FIELDS
        }
        self.potential_confirmed_by_vars = {
            role: tk.StringVar(root, "") for role, _label in _POTENTIAL_ROLE_FIELDS
        }
        self.potential_confirm_vars = {
            role: tk.BooleanVar(root, False) for role, _label in _POTENTIAL_ROLE_FIELDS
        }
        self.potential_settings_vars = {
            key: tk.StringVar(root, value) for key, value in _POTENTIAL_SETTINGS_DEFAULTS.items()
        }
        self._potential_input_revision = 0
        self._potential_source_label = ""
        self._potential_source_input_snapshot: str | None = None
        self._potential_records: tuple[SpectralRecord, ...] = ()
        self._potential_review: Mapping[str, Any] | None = None
        self._potential_discovery: Mapping[str, Any] | None = None
        self._potential_candidate_map: dict[str, Mapping[str, Any]] = {}
        self._potential_result: Any | None = None
        self._potential_raw_file_hashes: tuple[tuple[str, str], ...] = ()
        self._potential_source_spec: tuple[str, tuple[tuple[str, str], ...]] | None = None
        self._potential_result_source_spec: tuple[str, tuple[tuple[str, str], ...]] | None = None
        self._potential_result_input_sha256: str | None = None
        self._potential_result_settings_sha256: str | None = None
        self._potential_settings: Any | None = None
        self._potential_syncing = False
        self.cc_instrument_sigma_var = tk.StringVar(root, "")
        self.cc_noise_sigma_var = tk.StringVar(root, "")
        self.cc_noise_estimate_var = tk.StringVar(root, "Noise: select one raw spot and CC peaks.")
        self.cc_advanced_settings_var = tk.StringVar(
            root, default_advanced_settings_json()
        )
        self.cc_input_summary_var = tk.StringVar(
            root, "Load original spots and confirm at least two CC peak candidates."
        )
        self.cc_role_summary_var = tk.StringVar(
            root, "Select CC peaks; all selected components are fitted together."
        )
        self.cc_role_vars = {
            key: tk.StringVar(root, "") for key, _label in CC_ROLE_FIELDS
        }
        self.cc_role_display_vars = {
            key: tk.StringVar(root, "") for key, _label in CC_ROLE_FIELDS
        }
        self.cc_spot_display_var = tk.StringVar(root, "")
        self.cc_confirmed_peaks_var = tk.StringVar(root, "0 confirmed peaks")
        self.cc_raw_summary_var = tk.StringVar(root, "")
        self.cc_readiness_var = tk.StringVar(root, "Next: Raw input")
        self.cc_raw_error_var = tk.StringVar(root, "")
        self.cc_role_error_var = tk.StringVar(root, "")
        self.cc_settings_error_var = tk.StringVar(root, "")
        self._cc_choice_id_to_display: dict[str, str] = {}
        self._cc_choice_display_to_id: dict[str, str] = {}
        self._cc_selected_peak_ids: set[str] = set()
        self._cc_spot_display_to_id: dict[str, str] = {}
        self._cc_policy_expanded = False
        self._cc_editing_peaks = False
        self._syncing_cc_inputs = False
        self._cc_peak_ready = False
        self._cc_raw_ready = False
        self._cc_settings_ready = False
        self._last_source = self.state.base_dir_var.get()
        self._restoring_source = False
        self._last_mode = self.state.ui_mode_var.get()
        self._restoring_mode = False
        self._last_analysis_type = self.state.analysis_type_var.get()
        self._restoring_analysis_type = False
        configured_recovery = getattr(core, "GUI_RECOVERY_PATH", None)
        self._recovery_path = (
            Path(configured_recovery)
            if configured_recovery is not None
            else Path.home() / ".sers-analysis" / "gui-recovery.json"
        )
        self._recovery_signature: str | None = None

        viewport = tk.Canvas(
            root,
            background=COLORS["canvas"],
            highlightthickness=0,
            width=1,
            height=1,
        )
        viewport.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(root, orient="vertical", command=viewport.yview)
        viewport.configure(yscrollcommand=scrollbar.set)
        main = ttk.Frame(viewport, padding=(18, 12), style="Canvas.TFrame")
        # Bound the content before the first native Configure event. Leaving
        # width/height at zero lets wrapped labels and requested geometry feed
        # back indefinitely inside update_idletasks during a mode transition.
        main_window = viewport.create_window(
            (0, 0), window=main, anchor="nw", width=initial_width, height=initial_height
        )
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)
        main.rowconfigure(4, minsize=0, weight=0)
        self.header = build_header(main, self.state)
        self.workflow_header = build_workflow_frame(main)
        self.paths = build_paths_frame(main, self.state, self)
        self.options = build_options_frame(main, self.state, self)
        from .summary_workspace import install_summary_controls

        summary_controls = install_summary_controls(self)
        self.options.spot_controls += summary_controls
        self.options.setup_focus_controls += summary_controls
        self.analysis_visualization = AnalysisVisualization(
            self.options.analysis_host,
            copy_image=self.output.copy_png_to_clipboard,
            show_image=self.output.append_png_output,
        )
        self.analysis_visualization.frame.grid(row=1, column=0, sticky="nsew")
        self.cc_comparison_view = CCComparisonView(self.options.analysis_host)
        self.cc_comparison_view.hide()
        self.potential_response_view = PotentialResponseView(self.options.analysis_host)
        self.potential_response_view.hide()
        self.publication_export_button = ttk.Button(
            self.options.analysis_host, text="Save publication figures…",
            command=self.save_publication_export, state="disabled", style="Quiet.TButton",
        )
        self.publication_export_button.grid(row=2, column=0, sticky="e", pady=(6, 0))
        self.publication_review_button = ttk.Button(
            self.options.analysis_host,
            text="Review publication figures",
            command=self.review_completed_publication,
            state="disabled",
            style="Secondary.TButton",
        )
        self.publication_review_button.grid(
            row=3, column=0, sticky="e", pady=(6, 0)
        )
        self.publication_review_status_label = ttk.Label(
            self.options.analysis_host,
            textvariable=self.state.publication_review_status_var,
            style="Muted.TLabel",
            wraplength=720,
            justify="right",
        )
        self.publication_review_status_label.grid(
            row=4, column=0, sticky="e", pady=(4, 0)
        )
        self.controls = build_controls_frame(self.options.controls_host, self.state, self)
        self.controls.frame.grid_configure(row=1, column=0)
        self.options.cc_peak_editor = self.controls.frame
        self.options.cc_return_button = self.controls.cc_return_button
        self.preprocessing_frame = ttk.LabelFrame(
            self.options.controls_host, text="Before peak search and fitting", padding=8,
        )
        self.preprocessing_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.despike_check = ttk.Checkbutton(
            self.preprocessing_frame, text="Remove sharp spikes",
            variable=self.state.workflow.despike_enabled_var,
            command=self._on_preprocessing_changed,
        )
        self.despike_check.grid(row=0, column=0, sticky="w")
        self.endpoint_leveling_check = ttk.Checkbutton(
            self.preprocessing_frame, text="Level full-range endpoints",
            variable=self.state.workflow.endpoint_leveling_enabled_var,
            command=self._on_preprocessing_changed,
        )
        self.endpoint_leveling_check.grid(row=1, column=0, sticky="w")
        ttk.Label(
            self.preprocessing_frame,
            text="Applied to the full recorded range. Raw view stays original.",
            wraplength=260, justify="left",
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.preprocessing_numbers_frame = ttk.Frame(
            self.preprocessing_frame, style="Card.TFrame",
        )
        self.preprocessing_numbers_frame.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.preprocessing_numbers_frame.columnconfigure(1, weight=1)
        self.preprocessing_number_entries: dict[str, ttk.Entry] = {}
        for index, (field, spec) in enumerate(PREPROCESSING_NUMBER_FIELDS.items()):
            ttk.Label(
                self.preprocessing_numbers_frame,
                text=spec.label,
                style="Body.TLabel",
            ).grid(row=index, column=0, sticky="w", pady=1)
            entry = ttk.Entry(
                self.preprocessing_numbers_frame,
                textvariable=getattr(self.state.workflow, spec.variable),
                width=8,
                justify="right",
            )
            entry.grid(row=index, column=1, sticky="e", padx=(8, 0), pady=1)
            entry.bind(
                "<Return>",
                lambda _event, name=field: self.apply_preprocessing_number(name),
            )
            entry.bind(
                "<FocusOut>",
                lambda _event, name=field: self.apply_preprocessing_number(name),
            )
            self.preprocessing_number_entries[field] = entry
        self._sync_preprocessing_number_vars()
        self.footer = build_footer(main, self.state)

        compact_layout = {"enabled": False}

        def sync_scroll_region(_event: tk.Event[ttk.Frame]) -> None:
            bounds = viewport.bbox(main_window)
            if bounds is not None:
                viewport.configure(scrollregion=bounds)

        def resize_content(event: tk.Event[tk.Canvas]) -> None:
            if event.widget is not viewport:
                return
            if compact_layout["enabled"]:
                viewport.itemconfigure(
                    main_window,
                    width=max(1, event.width - scrollbar.winfo_reqwidth()),
                    height=0,
                )
            else:
                viewport.itemconfigure(
                    main_window,
                    width=max(1, event.width),
                    height=max(1, event.height),
                )

        def resize_main(event: tk.Event[tk.Tk]) -> None:
            if event.widget is not self.root:
                return
            compact = event.width < 820
            compact_layout["enabled"] = compact
            viewport.configure(
                width=max(1, event.width),
                height=max(1, event.height),
            )
            viewport.itemconfigure(
                main_window,
                width=max(1, event.width - scrollbar.winfo_reqwidth() if compact else event.width),
                height=0 if compact else max(1, event.height),
            )
            if compact:
                scrollbar.grid(row=0, column=0, sticky="nse")
                main.configure(padding=(8, 7))
            else:
                scrollbar.grid_forget()
                viewport.yview_moveto(0.0)
                main.configure(padding=(18, 12))

        def scroll_main(event: tk.Event[tk.Tk]) -> str | None:
            if not compact_layout["enabled"]:
                return None
            viewport.yview_scroll(-int(event.delta / 120), "units")
            return "break"

        def reveal_main_focus(event: tk.Event[tk.Misc]) -> None:
            if not compact_layout["enabled"]:
                return
            reveal_focused_widget(event.widget, viewport, main)

        main.bind("<Configure>", sync_scroll_region, add="+")
        viewport.bind("<Configure>", resize_content, add="+")
        self.root.bind("<Configure>", resize_main, add="+")
        self.root.bind("<MouseWheel>", scroll_main, add="+")
        self.root.bind("<FocusIn>", reveal_main_focus, add="+")

        self.controller = AnalysisController(self)
        self._offer_recovery_snapshot()
        self.state.base_dir_var.trace_add("write", self._on_source_changed)
        self.state.workflow.manual_bounds_var.trace_add(
            "write",
            self._on_manual_bounds_changed,
        )
        self.state.ui_mode_var.trace_add("write", self._on_mode_changed)
        self.state.analysis_type_var.trace_add(
            "write", self._on_analysis_type_changed
        )
        self.analysis_mode_var.trace_add("write", self._on_analysis_mode_changed)
        for variable in (
            self.potential_source_var, self.potential_models_var,
            self.potential_background_var, self.potential_noise_model_var,
            self.potential_settings_json_var,
            *self.potential_role_vars.values(), *self.potential_bounds_low_vars.values(),
            *self.potential_bounds_high_vars.values(), *self.potential_confirmed_by_vars.values(),
            *self.potential_confirm_vars.values(), *self.potential_settings_vars.values(),
        ):
            variable.trace_add("write", self._on_potential_input_changed)
        for variable in (
            self.potential_metadata_json_var,
            self.potential_metadata_file_var,
        ):
            variable.trace_add("write", self._on_potential_metadata_changed)
        for variable in (
            self.potential_bootstrap_replicates_var,
            self.potential_bootstrap_block_size_var,
            self.potential_bootstrap_shared_var,
            self.potential_bootstrap_model_var,
        ):
            variable.trace_add("write", self._on_potential_validation_input_changed)
        for variable in (
            self.cc_instrument_sigma_var,
            self.cc_noise_sigma_var,
            self.cc_advanced_settings_var,
            *self.cc_role_vars.values(),
        ):
            variable.trace_add("write", self._on_cc_input_changed)
        self.options.decision_region_combo.bind(
            "<<ComboboxSelected>>",
            self._on_decision_region_changed,
        )
        self._configure_focus_order()
        self._refresh_workflow_controls()
        self._update_buttons()

    def _configure_focus_order(self) -> None:
        self._focus_order = (
            _workflow_focus_order(self.paths, self.options, self.controls)
            + (self.despike_check, self.endpoint_leveling_check)
            + tuple(self.preprocessing_number_entries.values())
            + self.analysis_visualization.focus_controls
            + self.cc_comparison_view.focus_controls
            + self.potential_response_view.focus_controls
        )
        self.options.workspace_notebook.configure(takefocus=True)
        self.options.workspace_notebook.enable_traversal()
        self.analysis_visualization.canvas.get_tk_widget().configure(
            takefocus=False
        )
        for canvas in (
            self.cc_comparison_view.spectrum_canvas,
            self.cc_comparison_view.trend_canvas,
            self.cc_comparison_view.profile_canvas,
        ):
            canvas.get_tk_widget().configure(takefocus=False)
        for index, widget in enumerate(self._focus_order):
            widget.configure(takefocus=True)
            widget.bind(
                "<Tab>",
                lambda _event, current=index: self._move_workflow_focus(
                    current,
                    1,
                ),
            )
            widget.bind(
                "<Shift-Tab>",
                lambda _event, current=index: self._move_workflow_focus(
                    current,
                    -1,
                ),
            )

    def _move_workflow_focus(self, current: int, step: int) -> str:
        decision_controls = (
            self.options.decision_region_combo,
            self.options.decision_choice_check_frame,
        )
        for distance in range(1, len(self._focus_order) + 1):
            target = self._focus_order[
                (current + step * distance) % len(self._focus_order)
            ]
            try:
                disabled = str(target.cget("state")) == "disabled"
            except tk.TclError:
                disabled = False
            if disabled:
                continue
            visualization = getattr(self, "analysis_visualization", None)
            result_controls = getattr(visualization, "focus_controls", ())
            cc_view = getattr(self, "cc_comparison_view", None)
            cc_result_controls = getattr(cc_view, "focus_controls", ())
            if target is getattr(self.options, "fit_effort_combo", None):
                self.options.workspace_notebook.select(0)
            elif target in result_controls:
                if target is not visualization.summary_toggle and visualization._gallery_result is None:
                    continue
                self.options.workspace_notebook.select(0)
            elif target in cc_result_controls:
                if not self._is_cc_mode() or not target.winfo_viewable():
                    continue
                self.options.workspace_notebook.select(0)
            elif target in decision_controls:
                self.options.workspace_notebook.select(1)
            elif target is self.paths.source_entry:
                self.options.workspace_notebook.select(0)
            elif not target.winfo_viewable():
                continue
            if target is self.options.decision_choice_check_frame:
                choices = self._decision_focus_widgets()
                if choices:
                    target = choices[0 if step > 0 else -1]
            target.focus_set()
            return "break"
        return "break"

    def _decision_focus_widgets(self) -> tuple[ttk.Checkbutton, ...]:
        return tuple(
            widget for widget in getattr(self, "_decision_choice_check_widgets", ())
            if isinstance(widget, ttk.Checkbutton) and not widget.instate(("disabled",))
        )

    def _move_decision_choice_focus(self, current: int, step: int) -> str:
        choices = self._decision_focus_widgets()
        next_index = current + step
        if 0 <= next_index < len(choices):
            choices[next_index].focus_set()
        else:
            index = self._focus_order.index(self.options.decision_choice_check_frame)
            self._move_workflow_focus(index, step)
        return "break"

    def _refresh_analysis_visualization(self) -> None:
        visualization = getattr(self, "analysis_visualization", None)
        if visualization is None:
            return
        result = (
            self.state.last_result
            if isinstance(self.state.last_result, AnalysisResult)
            else None
        )
        visualization.render(
            result,
            self.state.workflow.draft,
            frozenset(self.state.workflow.selected_candidate_ids),
            tuple(self.state.workflow.merged_candidate_groups),
            self.state.workflow.decision_region_var.get() or None,
            self.state.workflow.generation,
        )

    def _is_cc_mode(self) -> bool:
        mode = getattr(self, "analysis_mode_var", None)
        return bool(
            mode is not None
            and mode.get() == "cc"
            and self.state.analysis_type_var.get() == "nir"
        )

    def _is_potential_response_mode(self) -> bool:
        mode = getattr(self, "analysis_mode_var", None)
        return bool(
            mode is not None
            and mode.get() == "potential_response"
            and self.state.analysis_type_var.get() == "nir"
        )

    def _on_cc_role_display_changed(self, role: str) -> None:
        display = self.cc_role_display_vars[role].get()
        if role == "cn_nuisance":
            self._cc_selected_peak_ids.discard(self._cc_choice_display_to_id.get(display, ""))
        self.cc_role_vars[role].set(self._cc_choice_display_to_id.get(display, ""))

    def _on_cc_spot_selection(self, _event: object = None) -> None:
        spot_id = self._cc_spot_display_to_id.get(self.cc_spot_display_var.get(), "")
        self.state.workflow.pending_spot_ids = {spot_id} if spot_id else set()
        self._refresh_spot_list()
        self._update_buttons()

    def _on_cc_peak_selection(self, _event: object = None) -> None:
        if self._syncing_cc_inputs or self._is_busy():
            return
        box = self.options.cc_peak_listbox
        choices = cc_candidate_choices(self.state.workflow.draft)
        self._cc_selected_peak_ids = {
            choices[index][0] for index in box.curselection() if index < len(choices)
        }
        self._syncing_cc_inputs = True
        try:
            for key, _label in CC_ROLE_FIELDS[:2]:
                if self.cc_role_vars[key].get() not in self._cc_selected_peak_ids:
                    self.cc_role_vars[key].set("")
            if self.cc_role_vars["cn_nuisance"].get() in self._cc_selected_peak_ids:
                self.cc_role_vars["cn_nuisance"].set("")
        finally:
            self._syncing_cc_inputs = False
        self._on_cc_input_changed()

    def toggle_cc_policy(self) -> None:
        self._cc_policy_expanded = not self._cc_policy_expanded
        self._refresh_analysis_mode_surfaces()

    def show_cc_peak_editor(self) -> None:
        self._cc_editing_peaks = True
        self._refresh_analysis_mode_surfaces()
        self.options.setup_canvas.yview_moveto(0.0)

    def show_cc_setup(self) -> None:
        self._cc_editing_peaks = False
        self.options.setup_canvas.yview_moveto(0.0)
        self._refresh_analysis_mode_surfaces()

    def _refresh_cc_inputs(self) -> None:
        if getattr(self, "_syncing_cc_inputs", False):
            return
        role_vars = getattr(self, "cc_role_vars", None)
        if not role_vars:
            return
        self._syncing_cc_inputs = True
        try:
            draft = self.state.workflow.draft
            choices = cc_candidate_choices(draft)
            candidate_ids = tuple(candidate_id for candidate_id, _display in choices)
            selected_cc = getattr(self, "_cc_selected_peak_ids", set()).intersection(candidate_ids)
            selected_cc.update(
                role_vars[key].get() for key, _label in CC_ROLE_FIELDS[:2]
                if role_vars[key].get() in candidate_ids
            )
            self._cc_selected_peak_ids = selected_cc
            self._cc_choice_id_to_display = dict(choices)
            self._cc_choice_display_to_id = {
                display: candidate_id for candidate_id, display in choices
            }
            self.cc_confirmed_peaks_var.set(f"{len(candidate_ids)} confirmed peaks")
            controls = getattr(self, "controls", None)
            role_combos = getattr(controls, "cc_role_combos", {})
            displays = tuple(display for _candidate_id, display in choices)
            for key, _label in CC_ROLE_FIELDS:
                variable = role_vars[key]
                if variable.get() and variable.get() not in candidate_ids:
                    variable.set("")
                self.cc_role_display_vars[key].set(
                    self._cc_choice_id_to_display.get(variable.get(), "")
                )
                combo = role_combos.get(key)
                if combo is not None:
                    combo.configure(values=("", *displays) if key == "cn_nuisance" else displays)
            peak_box = getattr(getattr(self, "options", None), "cc_peak_listbox", None)
            if peak_box is not None:
                prior_state = str(peak_box.cget("state"))
                peak_box.configure(state="normal")
                peak_box.delete(0, tk.END)
                for index, (candidate_id, display) in enumerate(choices):
                    peak_box.insert(tk.END, display)
                    if candidate_id in selected_cc:
                        peak_box.selection_set(index)
                peak_box.configure(state=prior_state)

            assignments = {
                key: role_vars[key].get() for key, _label in CC_ROLE_FIELDS
            }
            raw: CCRawSelection | None = None
            peaks: CCPeakSelection | None = None
            settings = None
            raw_error = ""
            peak_error = ""
            settings_error = ""
            noise_estimate = None
            noise_summary = "Noise: select one raw spot and CC peaks."
            try:
                cohort_id = self.state.workflow.spot_cohort_var.get()
                cohort_records = tuple(
                    record
                    for record in self.state.workflow.spot_records
                    if spot_cohort_id(record) == cohort_id
                )
                raw = select_cc_raw_records(
                    cohort_records,
                    tuple(sorted(self.state.workflow.pending_spot_ids)),
                )
            except (TypeError, ValueError, OSError) as error:
                raw_error = str(error)
            try:
                peaks = build_cc_peak_selection(
                    draft, assignments,
                    selected_cc_candidate_ids=tuple(
                        candidate_id for candidate_id in candidate_ids if candidate_id in selected_cc
                    ),
                    joint_center_order=True,
                )
            except (TypeError, ValueError) as error:
                peak_error = str(error)
            automatic_noise = self.cc_noise_sigma_var.get().strip().casefold() in ("", "auto")
            if automatic_noise and raw is not None and peaks is not None:
                try:
                    noise_estimate = estimate_cc_noise(
                        cohort_records, source_paths=raw.source_paths,
                        windows_cm1=peaks.windows_cm1,
                    )
                    noise_summary = (
                        f"Auto noise σ = {noise_estimate.sigma_counts:.6g} counts · "
                        f"{len(raw.source_paths)} originals (estimated, not calibrated)."
                        if noise_estimate.sigma_counts is not None else
                        f"Auto noise unavailable: {noise_estimate.reason}"
                    )
                except (TypeError, ValueError) as error:
                    noise_summary = f"Auto noise unavailable: {error}"
            elif not automatic_noise:
                noise_summary = "Noise: caller-supplied calibration. Clear the field to estimate automatically."
            if peaks is not None:
                try:
                    settings = build_cc_fit_settings(
                        peaks,
                        instrument_sigma_text=self.cc_instrument_sigma_var.get(),
                        noise_sigma_text=self.cc_noise_sigma_var.get(),
                        advanced_json=self.cc_advanced_settings_var.get(),
                        estimated_noise_sigma=(
                            noise_estimate.sigma_counts if noise_estimate is not None else None
                        ),
                    )
                except (TypeError, ValueError) as error:
                    settings_error = str(error)
            else:
                settings_error = "Valid CC role geometry is required before calibration can be checked."

            self._cc_raw_selection = raw
            self._cc_peak_selection = peaks
            self._cc_fit_settings = settings
            self._cc_noise_estimate = noise_estimate
            self._cc_raw_ready = raw is not None
            self._cc_peak_ready = peaks is not None
            self._cc_settings_ready = settings is not None
            self.cc_raw_summary_var.set(
                raw.summary + "\n" + _candidate_scope_text(draft.candidates, raw)
                if raw is not None else ""
            )
            self.cc_raw_error_var.set(raw_error)
            self.cc_role_error_var.set(peak_error)
            self.cc_settings_error_var.set(settings_error)
            estimate_variable = getattr(self, "cc_noise_estimate_var", None)
            if estimate_variable is not None:
                estimate_variable.set(noise_summary)
            options = getattr(self, "options", None)
            raw_summary_label = getattr(options, "cc_raw_summary_label", None)
            if raw_summary_label is not None:
                if raw is not None:
                    raw_summary_label.grid()
                else:
                    raw_summary_label.grid_remove()
            for name, error in (
                ("cc_raw_error_label", raw_error),
                ("cc_role_error_label", peak_error),
                ("cc_settings_error_label", settings_error if peaks is not None else ""),
            ):
                label = getattr(options, name, None)
                if label is not None:
                    if error:
                        label.grid()
                    else:
                        label.grid_remove()
            if peaks is None:
                self.cc_role_summary_var.set("")
            else:
                self.cc_role_summary_var.set(" · ".join(
                    f"{role.label}: {self._cc_choice_id_to_display.get(role.candidate_id, '')}"
                    for role in peaks.roles
                ))
            summary_parts = [
                raw.summary if raw is not None else f"Raw input unavailable: {raw_error}",
                noise_summary,
            ]
            if peak_error:
                summary_parts.append(f"Peak roles: {peak_error}")
            if settings_error:
                summary_parts.append(f"Settings: {settings_error}")
            if raw is not None and peaks is not None and settings is not None:
                summary_parts.append(
                    "Ready: original selected raw spectra will be jointly fitted; "
                    "no peak summaries or processed fit outputs are inputs."
                )
            summary = "\n".join(summary_parts)
            self.cc_input_summary_var.set(summary)
            if raw is None:
                readiness = "Next: Raw input"
            elif not candidate_ids:
                readiness = "Next: Selected peaks"
            elif peaks is None:
                readiness = "Next: Roles"
            elif settings is None:
                readiness = "Next: Calibration"
            else:
                readiness = "Ready: original applied-voltage records"
            self.cc_readiness_var.set(readiness)

            record_key = tuple(
                (
                    record.filepath,
                    float(record.voltage),
                    record.suffix,
                    record.metadata.get("voltage_kind"),
                    record.metadata.get("is_voltage_applied"),
                )
                for record in self.state.workflow.spot_records
            )
            input_key = (
                self.state.workflow.generation,
                draft.content_sha256,
                self.state.workflow.spot_cohort_var.get(),
                tuple(sorted(self.state.workflow.pending_spot_ids)),
                tuple(sorted(self.state.workflow.selected_candidate_ids)),
                tuple(self.state.workflow.merged_candidate_groups),
                tuple(assignments[key] for key, _label in CC_ROLE_FIELDS),
                tuple(sorted(selected_cc)),
                record_key,
                self.cc_instrument_sigma_var.get(),
                self.cc_noise_sigma_var.get(),
                self.cc_advanced_settings_var.get(),
                canonical_sha256(noise_estimate.audit_payload()) if noise_estimate is not None else None,
            )
            view = getattr(self, "cc_comparison_view", None)
            if view is not None:
                view.set_input_state(
                    input_key,
                    ready=raw is not None and peaks is not None and settings is not None,
                    message=summary,
                )
        finally:
            self._syncing_cc_inputs = False

    def _build_cc_run_request(self) -> CCRunRequest:
        self._refresh_cc_inputs()
        raw = getattr(self, "_cc_raw_selection", None)
        peaks = getattr(self, "_cc_peak_selection", None)
        settings = getattr(self, "_cc_fit_settings", None)
        view = getattr(self, "cc_comparison_view", None)
        if raw is None or peaks is None or settings is None or view is None:
            raise ValueError(self.cc_input_summary_var.get())
        return CCRunRequest(
            input_revision=view.input_revision,
            raw=raw,
            peaks=peaks,
            settings=settings,
            noise_estimate=getattr(self, "_cc_noise_estimate", None),
        )

    def _potential_loaded_records(self) -> tuple[SpectralRecord, ...]:
        """Resolve the current loaded/selected raw cohort, ignoring reviewed snapshots."""
        records = tuple(self.state.workflow.spot_records)
        if not records:
            raise ValueError("Load original raw records or choose a dedicated source first.")
        selected_ids = set(self.state.workflow.pending_spot_ids)
        if selected_ids:
            selected = tuple(
                record for record in records if spot_record_id(record) in selected_ids
            )
            if not selected:
                raise ValueError("The selected raw spot records are no longer available.")
            return selected
        return records

    def _potential_source_records(self) -> tuple[SpectralRecord, ...]:
        """Return the frozen reviewed cohort, or the current loaded cohort before review."""
        if self._potential_records:
            return tuple(self._potential_records)
        return self._potential_loaded_records()

    def _potential_review_summary(
        self,
        review: Mapping[str, Any] | None = None,
        discovery: Mapping[str, Any] | None = None,
    ) -> str:
        review = review if review is not None else self._potential_review
        discovery = discovery if discovery is not None else self._potential_discovery
        if review is None:
            return "Source review required before role assignment."
        source_review = review.get("source_review", {})
        if isinstance(source_review, Mapping):
            rows = tuple(source_review.get("records", ()))
            exclusions = tuple(source_review.get("exclusions", ()))
        else:
            rows = tuple(review.get("records", ()))
            exclusions = tuple(review.get("exclusions", ()))
        rows = tuple(row for row in rows if isinstance(row, Mapping))
        potential_rows = tuple(row for row in rows if row.get("voltage") is not None)
        ocv_rows = sum(bool(row.get("ocv")) for row in rows)
        spots = {
            row.get("identity", {}).get("source_spot_id")
            for row in rows
            if row.get("identity", {}).get("source_spot_id")
        }
        timestamps = sum(bool(row.get("timestamp")) for row in rows)
        conflicts = []
        for row in rows:
            evidence = row.get("metadata_evidence", {})
            conflicts.extend(evidence.get("conflicts", ()))
            conflicts.extend(row.get("metadata", {}).get("metadata_conflicts", ()))
        candidates = ()
        if discovery is not None:
            candidate_set = discovery.get("candidate_set", {})
            if isinstance(candidate_set, Mapping):
                candidates = tuple(candidate_set.get("candidates", ()))
        role_tokens = []
        for role, _label in _POTENTIAL_ROLE_FIELDS:
            candidate_id = self.potential_role_vars[role].get().strip()
            if not candidate_id:
                continue
            confirmed = self.potential_confirm_vars[role].get()
            role_tokens.append(f"{role}={candidate_id} ({'confirmed' if confirmed else 'unconfirmed'})")
        window = (
            discovery.get("window_cm1", (1700, 2400))
            if discovery else (1700, 2400)
        )
        return "\n".join((
            f"Source: {self._potential_source_label or 'loaded raw records'}",
            f"Raw source records: {len(rows)} admitted snapshot(s) · {len(exclusions)} exclusion(s) · "
            f"SPOT identities: {len(spots)} · potential/applied records: {len(potential_rows)} · OCV: {ocv_rows}",
            f"SPOT timestamps retained: {timestamps}/{len(rows)}",
            f"Reviewed source/metadata byte bindings: {len(self._potential_raw_file_hashes)} file(s) verified; "
            "these exact bytes are checked before run publication and export.",
            "Source review spec: " + (
                f"{self._potential_source_spec[0]} · {len(self._potential_source_spec[1])} exact byte hash(es)"
                if self._potential_source_spec is not None else "not captured"
            ),
            f"Window: {tuple(window)} cm⁻¹ · candidates: {len(candidates)} · roles assigned: {len(role_tokens)}",
            f"Metadata/conflicts: {len(conflicts)} recorded conflict(s) · "
            + ("details: " + "; ".join(str(item) for item in conflicts[:3]) if conflicts else "no recorded conflicts") + "; "
            "calibration: observed_profile_uncalibrated (no instrument σ inferred)",
            "Roles: " + ("; ".join(role_tokens) if role_tokens else "none; assign and confirm explicitly"),
            f"Input SHA-256: {review.get('input_sha256', 'unavailable')}",
        ))

    def _potential_invalidate(self, message: str, *, clear_review: bool = False) -> None:
        self._potential_input_revision += 1
        self._potential_result = None
        self._potential_result_input_sha256 = None
        self._potential_result_settings_sha256 = None
        self._potential_result_source_spec = None
        self._potential_settings = None
        if clear_review:
            self._potential_raw_file_hashes = ()
            self._potential_source_spec = None
            self._potential_source_input_snapshot = None
            self._potential_records = ()
            self._potential_review = None
            self._potential_discovery = None
            self._potential_candidate_map.clear()
        view = getattr(self, "potential_response_view", None)
        if view is not None:
            view.invalidate(message, revision=self._potential_input_revision)
        self.potential_status_var.set(message)

    def _on_potential_input_changed(self, *_args: object) -> None:
        if self._potential_syncing:
            return
        source_text = self.potential_source_var.get().strip()
        expected_source_text = getattr(self, "_potential_source_input_snapshot", None)
        source_changed = bool(
            self._potential_review is not None
            and expected_source_text is not None
            and source_text != expected_source_text
        )
        self._potential_invalidate(
            "Potential-response inputs changed; review/run evidence is stale.",
            clear_review=source_changed,
        )
        self._refresh_potential_inputs()
        self._update_buttons()

    def _set_potential_candidate_choices(self) -> None:
        options = getattr(self, "options", None)
        potential = getattr(options, "potential_widgets", None)
        if potential is None:
            return
        choices = []
        for candidate_id, candidate in self._potential_candidate_map.items():
            center = candidate.get("center_cm1", "?")
            choices.append((candidate_id, f"{candidate_id} · {center} cm⁻¹"))
        values = tuple(item[0] for item in choices)
        potential.candidate_listbox.configure(state="normal")
        potential.candidate_listbox.delete(0, tk.END)
        for _candidate_id, display in choices:
            potential.candidate_listbox.insert(tk.END, display)
        if not choices:
            potential.candidate_listbox.configure(state="disabled")
        for combo in potential.role_combos.values():
            combo.configure(values=values)

    def _refresh_potential_inputs(self) -> None:
        if not self._is_potential_response_mode():
            return
        if self._potential_review is None:
            self.potential_summary_var.set(self._potential_review_summary())
            self.potential_status_var.set("Source review required before role assignment.")
            view = getattr(self, "potential_response_view", None)
            if view is not None:
                view.set_input_state(
                    ("potential", self._potential_input_revision, None),
                    ready=False,
                    message=self.potential_status_var.get(),
                    revision=self._potential_input_revision,
                )
            self._set_potential_candidate_choices()
            return
        self._set_potential_candidate_choices()
        self.potential_summary_var.set(self._potential_review_summary())
        try:
            settings = self._build_potential_settings()
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self._potential_settings = None
            message = f"Role/settings review required: {error}"
            self.potential_error_var.set(message)
            self.potential_status_var.set(message)
            ready = False
        else:
            self._potential_settings = settings
            self.potential_error_var.set("")
            self.potential_status_var.set(
                "Ready: explicit role confirmations and observed uncalibrated native input captured."
            )
            ready = True
        key = (
            "potential",
            self._potential_input_revision,
            self._potential_review.get("input_sha256"),
            getattr(self._potential_settings, "settings_hash", None),
        )
        view = getattr(self, "potential_response_view", None)
        if view is not None:
            view.set_input_state(
                key,
                ready=ready,
                message=self.potential_status_var.get(),
                revision=self._potential_input_revision,
            )

    def _build_potential_settings(self) -> Any:
        if self._potential_review is None:
            raise ValueError("Review raw source records first.")
        from sers_core.potential_response_types import BandRole, PotentialResponseSettings

        input_sha256 = str(self._potential_review.get("input_sha256", ""))
        if len(input_sha256) != 64 or any(char not in "0123456789abcdef" for char in input_sha256):
            raise ValueError("Source review is missing a canonical input SHA-256 binding.")
        advanced: dict[str, Any] = {}
        advanced_text = self.potential_settings_json_var.get().strip()
        if advanced_text and advanced_text != "{}":
            parsed_advanced = json.loads(advanced_text)
            if not isinstance(parsed_advanced, Mapping):
                raise ValueError("Potential-response settings JSON must be an object.")
            advanced = dict(parsed_advanced)
        raw_role_policies = advanced.pop("role_policies", {})
        if not isinstance(raw_role_policies, Mapping):
            raise ValueError("role_policies must be an object keyed by confirmed role.")
        role_policies: dict[str, Mapping[str, Any]] = {}
        for role_name, policy in raw_role_policies.items():
            if role_name not in {name for name, _label in _POTENTIAL_ROLE_FIELDS}:
                raise ValueError(f"role_policies references unknown role: {role_name}")
            if not isinstance(policy, Mapping):
                raise ValueError(f"role_policies.{role_name} must be an object.")
            unknown_policy = set(policy) - {"center_mode", "width_mode"}
            if unknown_policy:
                raise ValueError(
                    f"role_policies.{role_name} has unknown fields: {sorted(unknown_policy)}"
                )
            role_policies[str(role_name)] = policy
        bands = []
        window_low = float(self.potential_settings_vars["window_low"].get())
        window_high = float(self.potential_settings_vars["window_high"].get())
        for role, _label in _POTENTIAL_ROLE_FIELDS:
            candidate_id = self.potential_role_vars[role].get().strip()
            if not candidate_id:
                continue
            if not self.potential_confirm_vars[role].get():
                raise ValueError(f"{role} requires the explicit OK confirmation.")
            confirmed_by = self.potential_confirmed_by_vars[role].get().strip()
            if not confirmed_by:
                raise ValueError(f"{role} requires a reviewer or manual-review reason.")
            low_text = self.potential_bounds_low_vars[role].get().strip()
            high_text = self.potential_bounds_high_vars[role].get().strip()
            if not low_text or not high_text:
                raise ValueError(f"{role} requires explicit bounds.")
            low, high = float(low_text), float(high_text)
            if not window_low <= low < high <= window_high:
                raise ValueError(f"{role} bounds must lie within the observed window.")
            manual_candidate = candidate_id not in self._potential_candidate_map
            policy = role_policies.get(role, {})
            bands.append(
                BandRole(
                    role=role,
                    candidate_id=candidate_id,
                    bounds_cm1=(low, high),
                    confirmed_by=confirmed_by,
                    center_mode=str(policy.get("center_mode", "linear")),
                    width_mode=str(policy.get("width_mode", "constant")),
                    origin="manual" if manual_candidate else "automatic",
                    rationale=confirmed_by if manual_candidate else "",
                )
            )
        if not bands:
            raise ValueError("Assign and confirm at least one explicit band role.")
        models = tuple(
            item.strip() for item in self.potential_models_var.get().split(",") if item.strip()
        )
        if not models:
            raise ValueError("Select at least one declared model.")
        values: dict[str, Any] = {
            "bands": tuple(bands),
            "window_cm1": (window_low, window_high),
            "cc_window_cm1": (
                float(self.potential_settings_vars["cc_window_low"].get()),
                float(self.potential_settings_vars["cc_window_high"].get()),
            ),
            "models": models,
            "background": self.potential_background_var.get().strip(),
            "noise_model": self.potential_noise_model_var.get().strip(),
            "starts": int(self.potential_settings_vars["starts"].get()),
            "max_nfev": int(self.potential_settings_vars["max_nfev"].get()),
            "knot_spacing_cm1": float(self.potential_settings_vars["knot_spacing_cm1"].get()),
            "baseline_penalty": float(self.potential_settings_vars["baseline_penalty"].get()),
            "seed": int(self.potential_settings_vars["seed"].get()),
        }
        if advanced:
            values.update(advanced)
            values["bands"] = tuple(bands)
            values["window_cm1"] = (window_low, window_high)
            values["cc_window_cm1"] = tuple(values["cc_window_cm1"])
            values["models"] = tuple(values["models"])
        values["review_input_sha256"] = input_sha256
        return PotentialResponseSettings.from_dict(values)

    def _potential_metadata_snapshot(
        self,
    ) -> tuple[dict[str, dict[str, Any]], tuple[PotentialJSONFileBinding, ...]]:
        """Capture parsed metadata and its byte binding from one file read."""
        def adapt(
            value: Any,
            label: str,
        ) -> dict[str, dict[str, Any]]:
            if not isinstance(value, Mapping):
                raise ValueError(f"{label} must be a JSON object.")
            # A flat object is an explicit all-record override; keyed nested
            # objects remain available for record-specific overrides.
            if value and all(not isinstance(item, Mapping) for item in value.values()):
                value = {"*": dict(value)}
            output: dict[str, dict[str, Any]] = {}
            for record_id, metadata in value.items():
                if not isinstance(record_id, str) or not record_id.strip():
                    raise ValueError(f"{label} keys must be record IDs or '*'.")
                if not isinstance(metadata, Mapping):
                    raise ValueError(f"{label}.{record_id} must be a JSON object.")
                output[record_id] = dict(metadata)
            return output

        file_path = self.potential_metadata_file_var.get().strip()
        merged: dict[str, dict[str, Any]] = {}
        bindings: list[PotentialJSONFileBinding] = []
        if file_path:
            path = Path(file_path).expanduser()
            try:
                # The core loader reads, parses, and hashes this exact byte
                # buffer before returning both values; do not read the file
                # separately for metadata and provenance.
                file_metadata, binding = load_potential_response_metadata_with_provenance(
                    path
                )
            except (TypeError, ValueError, OSError) as error:
                raise ValueError(
                    f"Metadata override file is unreadable: {path}"
                ) from error
            merged.update(adapt(file_metadata, f"Metadata override file {path}"))
            if binding is not None:
                bindings.append(binding)

        inline_text = self.potential_metadata_json_var.get().strip()
        if inline_text:
            try:
                inline_value = json.loads(inline_text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Metadata JSON override must be valid JSON: {error}"
                ) from error
            inline = adapt(inline_value, "Metadata JSON override")
            for record_id, metadata in inline.items():
                merged[record_id] = {**merged.get(record_id, {}), **metadata}
        return merged, tuple(bindings)

    def choose_potential_metadata_file(self) -> None:
        if self._is_busy():
            return
        selected = filedialog.askopenfilename(
            title="Choose metadata override JSON",
            filetypes=(("JSON metadata", "*.json"), ("All files", "*.*")),
        )
        if not selected:
            return
        self._potential_syncing = True
        try:
            self.potential_metadata_file_var.set(str(selected))
        finally:
            self._potential_syncing = False
        self._potential_invalidate(
            "Metadata override file changed; source review is stale.",
            clear_review=True,
        )
        self.potential_status_var.set("Metadata override file selected; review the dedicated source again.")
        self._refresh_potential_inputs()
        self._update_buttons()

    def choose_potential_source(self) -> None:
        if self._is_busy():
            return
        source = filedialog.askdirectory(title="Choose original raw spectra for potential response")
        if not source:
            source = filedialog.askopenfilename(
                title="Choose one original raw spectrum",
                filetypes=(("ASC spectra", "*.asc"), ("All files", "*.*")),
            )
        if not source:
            return
        self._potential_syncing = True
        try:
            self.potential_source_var.set(str(source))
        finally:
            self._potential_syncing = False
        self._potential_records = ()
        self._potential_source_label = str(source)
        self._potential_invalidate("Dedicated source selected; review is required.", clear_review=True)
        self.review_potential_source()

    def review_loaded_potential_records(self) -> None:
        if self._is_busy():
            return
        if self.potential_metadata_json_var.get().strip() not in {"", "{}"} or self.potential_metadata_file_var.get().strip():
            self.potential_error_var.set(
                "Metadata overrides apply to a dedicated source path; choose a source before reviewing them."
            )
            self.potential_status_var.set("Choose a dedicated raw source for metadata overrides.")
            self._update_buttons()
            return
        try:
            records = self._potential_loaded_records()
        except (TypeError, ValueError, OSError) as error:
            self.potential_error_var.set(str(error))
            self.potential_status_var.set("Raw source selection is incomplete.")
            self._update_buttons()
            return
        self._potential_records = tuple(records)
        self._potential_syncing = True
        try:
            self.potential_source_var.set("")
        finally:
            self._potential_syncing = False
        self._potential_source_label = "loaded original raw records"
        self._potential_invalidate("Loaded raw records changed; reviewing source…", clear_review=True)
        self._start_potential_review(tuple(records), self._potential_source_label)

    def review_potential_source(self) -> None:
        if self._is_busy():
            return
        source = self.potential_source_var.get().strip()
        if source:
            source_label = source
            try:
                metadata_overrides, metadata_bindings = self._potential_metadata_snapshot()
            except (TypeError, ValueError, OSError) as error:
                self.potential_error_var.set(str(error))
                self.potential_status_var.set("Metadata override is invalid; source review did not start.")
                self._update_buttons()
                return
            self._potential_invalidate(
                "Reviewing dedicated source; prior potential-response result is stale.",
                clear_review=True,
            )
            self._potential_records = ()
            self._potential_source_input_snapshot = source
            revision = self._potential_input_revision
            generation = self.state.workflow.generation
            window_cm1 = (
                float(self.potential_settings_vars["window_low"].get()),
                float(self.potential_settings_vars["window_high"].get()),
            )
            def operation() -> PotentialReviewOutcome:
                from sers_core.potential_response_inputs import load_potential_response_records
                verify_potential_response_ancillary_bindings(
                    metadata_bindings, cancel_check=self._cancel_check
                )
                records = load_potential_response_records(
                    source, metadata_overrides=metadata_overrides, cancel_check=self._cancel_check
                )
                review = review_potential_response_records(
                    records,
                    window_cm1=window_cm1,
                    cancel_check=self._cancel_check,
                )
                verify_potential_response_ancillary_bindings(
                    metadata_bindings, cancel_check=self._cancel_check
                )
                review = attach_potential_response_ancillary_bindings(
                    review, metadata_bindings
                )
                raw_file_hashes = capture_raw_file_hashes(review)
                verify_raw_file_hashes(raw_file_hashes)
                return PotentialReviewOutcome(
                    generation, revision, source_label, tuple(records), review, review,
                    raw_file_hashes,
                )
            self._start("Reviewing potential-response source", operation)
            return
        if self.potential_metadata_json_var.get().strip() not in {"", "{}"} or self.potential_metadata_file_var.get().strip():
            self.potential_error_var.set(
                "Metadata overrides apply to a dedicated source path; choose a source before reviewing them."
            )
            self.potential_status_var.set("Choose a dedicated raw source for metadata overrides.")
            self._update_buttons()
            return
        try:
            records = self._potential_loaded_records()
        except (TypeError, ValueError, OSError) as error:
            self.potential_error_var.set(str(error))
            self.potential_status_var.set("Choose or load original raw records first.")
            self._update_buttons()
            return
        self._potential_records = tuple(records)
        self._potential_source_label = "loaded original raw records"
        self._potential_invalidate(
            "Reviewing loaded raw records; prior potential-response result is stale.",
            clear_review=True,
        )
        self._start_potential_review(tuple(records), self._potential_source_label)

    def _start_potential_review(
        self, records: tuple[SpectralRecord, ...], source_label: str
    ) -> None:
        self._potential_source_input_snapshot = self.potential_source_var.get().strip()
        revision = self._potential_input_revision
        generation = self.state.workflow.generation
        window_cm1 = (
            float(self.potential_settings_vars["window_low"].get()),
            float(self.potential_settings_vars["window_high"].get()),
        )
        def operation() -> PotentialReviewOutcome:
            review = review_potential_response_records(
                records,
                window_cm1=window_cm1,
                cancel_check=self._cancel_check,
            )
            raw_file_hashes = capture_raw_file_hashes(review)
            verify_raw_file_hashes(raw_file_hashes)
            return PotentialReviewOutcome(
                generation, revision, source_label, records, review, review, raw_file_hashes,
            )
        self._start("Reviewing potential-response source", operation)

    def _present_potential_review(self, outcome: PotentialReviewOutcome) -> bool:
        if outcome.input_revision != self._potential_input_revision:
            return False
        self._potential_records = tuple(outcome.records)
        self._potential_source_label = outcome.source_label
        self._potential_review = dict(outcome.review)
        self._potential_discovery = dict(outcome.discovery)
        self._potential_raw_file_hashes = tuple(outcome.raw_file_hashes)
        self._potential_source_spec = (
            outcome.source_label, tuple(sorted(set(outcome.raw_file_hashes)))
        )
        # Candidate choices must be derived from the same immutable review
        # snapshot that will be passed to the shared reviewed runner.
        candidate_set = self._potential_review.get("candidate_set", {})
        candidates = candidate_set.get("candidates", ()) if isinstance(candidate_set, Mapping) else ()
        self._potential_candidate_map = {
            str(candidate.get("candidate_id")): dict(candidate)
            for candidate in candidates
            if isinstance(candidate, Mapping) and candidate.get("candidate_id")
        }
        self.potential_error_var.set("")
        self.potential_summary_var.set(self._potential_review_summary())
        self.potential_status_var.set(
            "Review complete. Assign explicit roles, bounds and reviewer confirmation before Run."
        )
        self._refresh_potential_inputs()
        return True

    def import_potential_settings(self) -> None:
        text = self.potential_settings_json_var.get().strip()
        try:
            value = json.loads(text or "{}")
            if not isinstance(value, Mapping):
                raise ValueError("Settings JSON must be an object.")
            self._potential_syncing = True
            try:
                for key, var in self.potential_settings_vars.items():
                    if key in value:
                        var.set(str(value[key]))
                if "models" in value:
                    self.potential_models_var.set(",".join(map(str, value["models"])))
                if "background" in value:
                    self.potential_background_var.set(str(value["background"]))
                if "noise_model" in value:
                    self.potential_noise_model_var.set(str(value["noise_model"]))
            finally:
                self._potential_syncing = False
            self.potential_status_var.set("Advanced settings imported; review current roles and bounds before Run.")
            self._potential_invalidate("Advanced settings changed; result is stale.")
            self._refresh_potential_inputs()
            self._update_buttons()
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self.potential_error_var.set(str(error))
            self.potential_status_var.set("Settings JSON was not imported.")

    def _build_potential_run_request(self) -> PotentialRunRequest:
        self._refresh_potential_inputs()
        if self._potential_review is None or self._potential_settings is None:
            raise ValueError(self.potential_status_var.get())
        records = self._potential_source_records()
        view = self.potential_response_view
        if not view.can_run:
            raise ValueError("Potential-response inputs changed; review them before fitting.")
        return PotentialRunRequest(
            self.state.workflow.generation,
            self._potential_input_revision,
            self._potential_source_label or "loaded original raw records",
            tuple(records),
            self._potential_review,
            self._potential_settings,
            self._potential_raw_file_hashes,
        )

    def run_potential_response(self) -> None:
        if self._is_busy() or not self._is_potential_response_mode():
            return
        try:
            request = self._build_potential_run_request()
            self.potential_response_view.begin_run(request)
        except (TypeError, ValueError, OSError) as error:
            self.potential_error_var.set(str(error))
            self.state.status_var.set("Potential-response input is incomplete")
            messagebox.showerror("Potential response", str(error))
            self._update_buttons()
            return
        def operation() -> PotentialRunOutcome:
            self._cancel_check()
            verify_raw_file_hashes(request.raw_file_hashes)
            result = run_reviewed_potential_response(
                request.records,
                request.settings,
                request.review,
                cancel_check=self._cancel_check,
            )
            self._cancel_check()
            verify_raw_file_hashes(request.raw_file_hashes)
            payload = result.to_payload() if hasattr(result, "to_payload") else dict(result)
            return PotentialRunOutcome(request, result, payload)
        try:
            self._start("Running observed potential response", operation)
        except BaseException as error:
            self.potential_response_view.finish_operation(error)
            raise

    def _on_potential_metadata_changed(self, *_args: object) -> None:
        if self._potential_syncing:
            return
        self._potential_invalidate(
            "Metadata override changed; source review is stale.",
            clear_review=True,
        )
        self._refresh_potential_inputs()
        self._update_buttons()

    def _on_potential_validation_input_changed(self, *_args: object) -> None:
        if not getattr(self, "_potential_syncing", False):
            self._update_buttons()

    def _potential_validation_parameters(self) -> tuple[int, int, bool, str]:
        try:
            replicates = int(self.potential_bootstrap_replicates_var.get().strip())
            block_size = int(self.potential_bootstrap_block_size_var.get().strip())
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("Validation resamples and block size must be integers.") from error
        if replicates <= 0:
            raise ValueError("Set a positive validation resample count before starting optional validation.")
        if block_size <= 0:
            raise ValueError("Validation block size must be positive.")
        model_id = self.potential_bootstrap_model_var.get().strip()
        if model_id not in getattr(self._potential_settings, "models", ()):
            raise ValueError("Choose an explicitly fitted model for optional validation.")
        return replicates, block_size, bool(self.potential_bootstrap_shared_var.get()), model_id

    def validate_potential_result(self) -> None:
        """Opt-in bootstrap validation of the current immutable result only."""
        if self._is_busy() or not self._is_potential_response_mode():
            return
        view = self.potential_response_view
        if not view.has_current_result or view.result is None:
            messagebox.showerror(
                "Potential-response validation",
                "Run a current potential-response result before optional validation.",
            )
            return
        try:
            replicates, block_size, shared_across_voltages, model_id = self._potential_validation_parameters()
            request = self._build_potential_run_request()
            verify_raw_file_hashes(request.raw_file_hashes)
            if request.input_revision != self._potential_input_revision:
                raise ValueError("Potential-response result is stale; review it again before validation.")
            if request.input_sha256 != self._potential_result_input_sha256:
                raise ValueError("Potential-response input hash is stale; review it again before validation.")
            if request.settings_sha256 != self._potential_result_settings_sha256:
                raise ValueError("Potential-response settings hash is stale; review it again before validation.")
            if self._potential_result_source_spec != (
                request.source_label, tuple(sorted(set(request.raw_file_hashes)))
            ):
                raise ValueError("Potential-response source specification is stale; review it again before validation.")
            validation_result = view.result
            if validation_result is None:
                raise ValueError("Current potential-response result disappeared before validation.")
            view.begin_validation(request)
        except (TypeError, ValueError, OSError) as error:
            if isinstance(error, ValueError) and (
                "stale" in str(error).casefold()
                or "source specification" in str(error).casefold()
                or "raw bytes" in str(error).casefold()
            ):
                self._potential_invalidate(
                    "Potential-response result cleared because reviewed source evidence is stale.",
                    clear_review=True,
                )
            self.potential_error_var.set(str(error))
            self.potential_status_var.set("Optional validation did not start.")
            messagebox.showerror("Potential-response validation", str(error))
            self._update_buttons()
            return

        def operation() -> PotentialValidationOutcome:
            from sers_core.potential_response_workflow import validate_potential_response_result
            self._cancel_check()
            verify_raw_file_hashes(request.raw_file_hashes)
            validated = validate_potential_response_result(
                validation_result,
                request.settings,
                n_replicates=replicates,
                block_size=block_size,
                seed=request.settings.seed,
                shared_across_voltages=shared_across_voltages,
                model_id=model_id,
                cancel_check=self._cancel_check,
            )
            self._cancel_check()
            verify_raw_file_hashes(request.raw_file_hashes)
            payload = validated.to_payload() if hasattr(validated, "to_payload") else dict(validated)
            return PotentialValidationOutcome(request, validated, payload)

        try:
            self._start("Validating current potential-response result", operation)
        except BaseException as error:
            view.finish_operation(error)
            raise

    def save_potential_export(self) -> None:
        view = self.potential_response_view
        if not view.has_current_result or view.result is None:
            messagebox.showerror("Save potential-response report", "Run a current potential response before exporting.")
            return
        initial_dir = self.state.base_dir_var.get().strip() or self._potential_source_label or str(Path.cwd())
        parent = filedialog.askdirectory(
            title="Choose a parent folder for a new potential-response report",
            initialdir=initial_dir,
        )
        if not parent:
            return
        destination = Path(parent) / f"potential-response-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        revision = view.begin_export()
        result = view.result
        input_sha256 = self._potential_result_input_sha256
        settings_sha256 = self._potential_result_settings_sha256
        raw_file_hashes = tuple(self._potential_raw_file_hashes)
        source_spec = (
            self._potential_source_label, tuple(sorted(set(raw_file_hashes)))
        )
        result_source_spec = self._potential_result_source_spec
        review = deepcopy(self._potential_review)
        current_revision = self._potential_input_revision
        current_settings_sha256 = getattr(self._potential_settings, "settings_hash", None)
        def export() -> PotentialExportOutcome:
            verify_raw_file_hashes(raw_file_hashes)
            if review is None:
                raise ValueError("Potential-response source review is missing before export.")
            verify_potential_response_source_current(
                review, cancel_check=self._cancel_check
            )
            if result_source_spec is None or source_spec != result_source_spec:
                raise ValueError("Potential-response source specification is stale before export.")
            current_input_sha256 = review.get("input_sha256")
            if (revision != current_revision
                    or current_input_sha256 != input_sha256
                    or current_settings_sha256 != settings_sha256):
                raise ValueError("Potential-response source review or settings changed before export.")
            from sers_core.potential_response_reporting import save_potential_response_report
            report_path = save_potential_response_report(
                result, destination, cancel_check=self._cancel_check
            )
            # The report writer's atomic staging rename is the publication
            # commit point.  Once it returns, cancellation or later source
            # changes must not reclassify the committed report as cancelled.
            return PotentialExportOutcome(
                revision, input_sha256, settings_sha256, Path(report_path), raw_file_hashes
            )
        try:
            self._start("Exporting potential-response report", export)
        except BaseException as error:
            view.finish_operation(error)
            raise

    def _refresh_analysis_mode_surfaces(self) -> None:
        cc_mode = self._is_cc_mode()
        potential_mode = self._is_potential_response_mode()
        options = getattr(self, "options", None)
        controls = getattr(self, "controls", None)
        if (
            options is not None
            and controls is not None
            and hasattr(options, "cc_normal_body")
            and hasattr(controls, "frame")
        ):
            if cc_mode and not getattr(self, "_cc_editing_peaks", False):
                options.setup_canvas.grid_remove()
                options.setup_scrollbar.grid_remove()
                options.potential_body.grid_remove()
                controls.frame.grid_remove()
                options.cc_normal_body.grid(row=0, column=0, sticky="nsew")
            elif potential_mode:
                options.setup_canvas.grid_remove()
                options.setup_scrollbar.grid_remove()
                options.cc_normal_body.grid_remove()
                options.potential_body.grid(row=0, column=0, sticky="nsew")
                controls.frame.grid()
                controls.candidate_frame.grid_remove()
                controls.advanced_frame.grid_remove()
                controls.cc_return_button.grid_remove()
            else:
                options.cc_normal_body.grid_remove()
                options.potential_body.grid_remove()
                options.setup_canvas.grid(row=0, column=0, sticky="nsew")
                options.setup_scrollbar.grid(row=0, column=1, sticky="ns")
                controls.frame.grid()
                controls.candidate_frame.grid()
                controls.cc_return_button.grid_remove()
                options.setup_frame.grid()
                options.spots_frame.grid()

            options.cc_peak_editor = controls.frame
            options.cc_return_button = controls.cc_return_button
            if cc_mode:
                controls.candidate_frame.grid_remove()
                controls.action_hint_label.grid_remove()
                for widget in (
                    controls.assess_button, controls.refit_button,
                    controls.widen_button, controls.decide_button,
                ):
                    widget.grid_remove()
                for column, widget in enumerate((
                    controls.discover_button, controls.select_button, controls.run_button,
                    controls.export_button, controls.cancel_button,
                )):
                    widget.grid(row=1, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0))
                advanced = self.state.ui_mode_var.get() == "advanced"
                if advanced:
                    options.cc_policy_toggle_button.grid()
                    options.cc_policy_toggle_button.configure(
                        text="Hide numerical policy" if self._cc_policy_expanded
                        else "Show numerical policy"
                    )
                    if self._cc_policy_expanded:
                        options.cc_policy_frame.grid(row=2, column=1, sticky="ew", pady=(3, 0))
                    else:
                        options.cc_policy_frame.grid_remove()
                else:
                    options.cc_policy_toggle_button.grid_remove()
                    options.cc_policy_frame.grid_remove()
            elif potential_mode:
                controls.action_hint_label.grid(row=0, column=0, columnspan=6, sticky="ew", pady=(0, 4))
                controls.action_hint_label.configure(
                    text="Review raw records and explicitly confirm each role before fitting; observed calibration stays uncalibrated."
                )
                for widget in (
                    controls.select_button, controls.assess_button, controls.refit_button,
                    controls.widen_button, controls.decide_button,
                ):
                    widget.grid_remove()
                for column, widget in enumerate((
                    controls.discover_button, controls.run_button,
                    controls.export_button, controls.cancel_button,
                )):
                    widget.grid(row=1, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0))
            else:
                controls.cc_return_button.grid_remove()
                controls.actions_frame.event_generate(
                    "<Configure>", width=max(900, controls.actions_frame.winfo_width())
                )

        fitting_frame = getattr(options, "fitting_frame", None)
        if fitting_frame is not None and options is not None:
            if cc_mode or potential_mode or self.state.analysis_type_var.get() == "uvvis":
                fitting_frame.grid_remove()
            else:
                fitting_frame.grid()
            options.analysis_host.rowconfigure(0, weight=1 if (cc_mode or potential_mode) else 0)
            options.analysis_host.rowconfigure(1, weight=0 if (cc_mode or potential_mode) else 1)
        preprocessing = getattr(self, "preprocessing_frame", None)
        if preprocessing is not None:
            if cc_mode or potential_mode:
                preprocessing.grid_remove()
            else:
                preprocessing.grid()
        visualization = getattr(self, "analysis_visualization", None)
        cc_view = getattr(self, "cc_comparison_view", None)
        potential_view = getattr(self, "potential_response_view", None)
        if visualization is not None and cc_view is not None:
            if cc_mode:
                visualization.frame.grid_remove()
                cc_view.show()
                if potential_view is not None:
                    potential_view.hide()
            elif potential_mode:
                visualization.frame.grid_remove()
                cc_view.hide()
                if potential_view is not None:
                    potential_view.show()
            else:
                cc_view.hide()
                if potential_view is not None:
                    potential_view.hide()
                visualization.frame.grid()
        for name in ("publication_export_button", "publication_review_button", "publication_review_status_label"):
            widget = getattr(self, name, None)
            if widget is not None:
                if cc_mode or potential_mode:
                    widget.grid_remove()
                else:
                    widget.grid()

    def _highlighted_candidate_ids(self, candidate_listbox: Any) -> tuple[str, ...]:
        """Candidate ids the analyst has highlighted, read before a repaint.

        Identity travels as candidate ids rather than row numbers because a
        repaint can reorder or remove rows; an id that disappears simply stops
        being restored instead of silently highlighting a different peak.
        """
        curselection = getattr(candidate_listbox, "curselection", None)
        if curselection is None:
            return ()
        visible_ids = getattr(self, "_visible_candidate_ids", ())
        return tuple(
            visible_ids[int(index)]
            for index in curselection()
            if int(index) < len(visible_ids)
        )

    def _restore_candidate_highlight(
        self, candidate_listbox: Any, candidate_ids: tuple[str, ...]
    ) -> None:
        """Re-highlight surviving rows so curation keeps the analyst's place.

        Include, Exclude, Group and Undo each repaint the whole list, so without
        this the highlight is lost after every action and a multi-step selection
        has to be rebuilt by hand before the next one.
        """
        selection_set = getattr(candidate_listbox, "selection_set", None)
        if not candidate_ids or selection_set is None:
            return
        wanted = frozenset(candidate_ids)
        restored = tuple(
            index
            for index, candidate_id in enumerate(self._visible_candidate_ids)
            if candidate_id in wanted
        )
        for index in restored:
            selection_set(index)
        see = getattr(candidate_listbox, "see", None)
        if restored and see is not None:
            see(restored[0])

    def _highlighted_merged_index(self, merged_listbox: Any) -> int | None:
        """The merged group the analyst had highlighted, read before a repaint."""
        curselection = getattr(merged_listbox, "curselection", None)
        if curselection is None:
            return None
        selected = tuple(int(index) for index in curselection())
        return selected[0] if selected else None

    def _refresh_workflow_controls(self) -> None:
        controls = getattr(self, "controls", None)
        candidate_listbox = getattr(controls, "candidate_listbox", None)
        candidates = self.state.workflow.draft.candidates
        candidate_values = () if candidates is None else candidates.candidates
        merged_groups = tuple(self.state.workflow.merged_candidate_groups)
        merged_ids = {
            candidate_id for group in merged_groups for candidate_id in group
        }
        committed_candidate_ids = {
            candidate_id
            for region in self.state.workflow.draft.selected_regions
            for candidate_id in region.candidate_ids
        }
        included_candidate_ids = (
            set(self.state.workflow.selected_candidate_ids)
            | committed_candidate_ids
        )
        retained_candidate_focus = self._highlighted_candidate_ids(candidate_listbox)
        visible_candidates = tuple(
            candidate
            for candidate in candidate_values
            if candidate.candidate_id not in merged_ids
        )
        self._visible_candidate_ids = tuple(
            candidate.candidate_id for candidate in visible_candidates
        )
        if candidate_listbox is not None:
            candidate_listbox.configure(state="normal")
            candidate_listbox.delete(0, tk.END)
            for index, candidate in enumerate(visible_candidates):
                included = (
                    candidate.candidate_id
                    in included_candidate_ids
                )
                candidate_listbox.insert(
                    tk.END,
                    _candidate_display_text(
                        candidate,
                        included=included,
                        ordinal=index + 1,
                    ),
                )
                if included:
                    candidate_listbox.itemconfigure(
                        index,
                        background=COLORS["accent_soft"],
                        foreground=COLORS["accent_dark"],
                    )
            self._restore_candidate_highlight(
                candidate_listbox, retained_candidate_focus
            )
            if not visible_candidates:
                candidate_listbox.configure(state="disabled")

        merged_label = getattr(controls, "merged_label", None)
        merged_listbox = getattr(controls, "merged_listbox", None)
        if merged_label is not None and merged_listbox is not None:
            retained_merged_focus = self._highlighted_merged_index(merged_listbox)
            merged_listbox.configure(state="normal")
            merged_listbox.delete(0, tk.END)
            candidate_map = {
                candidate.candidate_id: candidate for candidate in candidate_values
            }
            half_width = (
                self.state.workflow.profile.region_search.suggested_region_width_cm1
                / 2.0
            )
            for index, group in enumerate(merged_groups, start=1):
                group_candidates = [
                    candidate_map[candidate_id]
                    for candidate_id in group
                    if candidate_id in candidate_map
                ]
                if group_candidates:
                    start = min(item.center_cm1 for item in group_candidates) - half_width
                    end = max(item.center_cm1 for item in group_candidates) + half_width
                    bounds = f"{start:.1f}–{end:.1f} cm⁻¹"
                else:
                    bounds = "bounds unavailable"
                merged_listbox.insert(
                    tk.END,
                    f"M{index}  {len(group)} peaks  {bounds}  {' + '.join(group)}",
                )
            if merged_groups:
                merged_label.grid()
                merged_listbox.grid()
                merged_listbox.selection_set(
                    retained_merged_focus
                    if retained_merged_focus is not None
                    and retained_merged_focus < len(merged_groups)
                    else 0
                )
                candidate_listbox.configure(height=2)
            else:
                merged_label.grid_remove()
                merged_listbox.grid_remove()
                candidate_listbox.configure(height=3)

        candidate_hint_label = getattr(controls, "candidate_hint_label", None)
        if candidate_hint_label is not None:
            if candidates is None:
                candidate_hint = "No candidates yet — start with Discover spectra."
            elif not candidate_values:
                candidate_hint = (
                    "No candidate regions found. Enter manual bounds above, "
                    "then Confirm regions."
                )
            elif self.state.workflow.draft.selected_regions:
                candidate_hint = (
                    f"{len(included_candidate_ids)} candidates → "
                    f"{len(self.state.workflow.draft.selected_regions)} regions · "
                    "Restart to revise."
                )
            else:
                selected = len(included_candidate_ids)
                merge_text = (
                    f" • {len(merged_groups)} merged region(s) pending"
                    if merged_groups
                    else ""
                )
                candidate_hint = (
                    f"{len(candidate_values)} candidates • {selected} included"
                    f"{merge_text}. [IN] rows are included; select rows, then Include or Exclude."
                    " Group peaks compares 1–N components from the selected candidate pool."
                )
            if candidates is not None:
                candidate_hint += " Support details lists the discovery scope, filters and exclusions."
            candidate_hint_label.configure(text=candidate_hint)
        candidate_buttons = getattr(controls, "candidate_buttons", None)
        if candidate_buttons is not None:
            if self.state.workflow.draft.lifecycle == "discovered":
                candidate_buttons.grid()
            else:
                candidate_buttons.grid_remove()

        advanced = self.state.ui_mode_var.get() == "advanced"
        advanced_frame = getattr(controls, "advanced_frame", None)
        if advanced_frame is not None:
            if advanced:
                advanced_frame.grid()
            else:
                advanced_frame.grid_remove()

        for advanced_only in (
            getattr(getattr(self, "options", None), "intake_frame", None),
            getattr(self, "preprocessing_numbers_frame", None),
        ):
            if advanced_only is not None:
                if advanced:
                    advanced_only.grid()
                else:
                    advanced_only.grid_remove()

        options = getattr(self, "options", None)
        decision_region_combo = getattr(options, "decision_region_combo", None)
        if decision_region_combo is not None:
            decision_region_combo.configure(
                values=tuple(self.state.workflow.decision_regions_var.get())
            )
        self._refresh_decision_choice_checks()
        self._refresh_source_quality()
        self._refresh_cc_inputs()
        self._refresh_potential_inputs()
        self._refresh_analysis_mode_surfaces()
        self._refresh_analysis_visualization()
        self._refresh_visual_state()
        self._persist_recovery_snapshot()

    def _refresh_source_quality(self) -> None:
        options = getattr(self, "options", None)
        listbox = getattr(options, "source_admission_listbox", None)
        if listbox is None:
            return
        quality = self.state.workflow.source_quality
        listbox.configure(state="normal")
        listbox.delete(0, tk.END)
        if quality is None:
            self.state.workflow.source_qc_summary_var.set(NO_SOURCE_ADMISSION_TEXT)
            listbox.configure(state="disabled")
            for label in options.source_condition_labels.values():
                label.configure(text=NOT_RECORDED_TEXT, foreground=COLORS["muted"])
            options.source_conflict_label.configure(text="")
            options.source_missing_label.configure(text="")
            return
        self.state.workflow.source_qc_summary_var.set(
            f"{quality.admitted_count} admitted · {quality.skipped_count} skipped "
            f"of {len(quality.rows)} discovered file(s) in {quality.base_dir}"
        )
        for index, row in enumerate(quality.rows):
            digest = (
                row.sha256[:12] if row.sha256 is not None else DIGEST_UNAVAILABLE_TEXT
            )
            marker = "[ADMITTED]" if row.admitted else "[SKIPPED] "
            reason = "" if row.admitted else f"  — {row.reason}"
            listbox.insert(tk.END, f"{marker} {row.filename}  {digest}{reason}")
            if not row.admitted:
                listbox.itemconfigure(
                    index,
                    background=COLORS["danger_soft"],
                    foreground=COLORS["danger"],
                )
        for row in quality.conditions:
            label = options.source_condition_labels.get(row.field)
            if label is None:
                continue
            label.configure(
                text=row.value_text,
                foreground=(
                    COLORS["danger"]
                    if row.conflicting
                    else (COLORS["ink"] if row.recorded else COLORS["muted"])
                ),
            )
        options.source_conflict_label.configure(
            text=(
                "Conflicting evidence: " + ", ".join(quality.conflicting_fields)
                if quality.conflicting_fields
                else "No conflicting condition evidence."
            )
        )
        missing_text = (
            "Not recorded: " + ", ".join(quality.missing_fields)
            if quality.missing_fields
            else "Every condition field is recorded."
        )
        if quality.condition_errors:
            missing_text += (
                f" · {len(quality.condition_errors)} file(s) could not be read for "
                "condition evidence."
            )
        options.source_missing_label.configure(text=missing_text)

    def _sync_preprocessing_number_vars(self) -> None:
        """Show the accepted preprocessing numbers, never an unparsed edit."""
        workflow = self.state.workflow
        for field, spec in PREPROCESSING_NUMBER_FIELDS.items():
            getattr(workflow, spec.variable).set(
                _format_preprocessing_number(getattr(workflow, field))
            )

    def apply_preprocessing_number(self, field: str) -> None:
        """Commit one edited preprocessing number and invalidate stale evidence once."""
        workflow = self.state.workflow
        spec = PREPROCESSING_NUMBER_FIELDS[field]
        try:
            value = _parse_preprocessing_number(
                field,
                getattr(workflow, spec.variable).get(),
            )
        except ValueError as exc:
            message = str(exc)
            self._sync_preprocessing_number_vars()
            self.state.last_error_var.set(message)
            self.state.status_var.set("Failed")
            messagebox.showerror("Preprocessing value", message)
            return
        if value == getattr(workflow, field):
            getattr(workflow, spec.variable).set(_format_preprocessing_number(value))
            return
        setattr(workflow, field, value)
        getattr(workflow, spec.variable).set(_format_preprocessing_number(value))
        self.state.last_error_var.set("")
        self._on_preprocessing_changed()
        self.state.status_var.set(
            f"{spec.label} set to {_format_preprocessing_number(value)}; draft reset"
        )

    def _on_preprocessing_changed(self) -> None:
        self.controller.invalidate_for_preprocessing_change()
        self._refresh_workflow_controls()
        self._update_buttons()

    def _refresh_decision_choice_checks(self) -> None:
        options = getattr(self, "options", None)
        frame = getattr(options, "decision_choice_check_frame", None)
        if frame is None or not hasattr(frame, "winfo_children"):
            return
        for child in frame.winfo_children():
            child.destroy()
        choices = tuple(self.state.workflow.decision_choices_var.get())
        selected = self.state.workflow.decision_choice_var.get()
        self._decision_choice_check_vars = {}
        self._decision_choice_check_widgets = []
        if not choices:
            region_id = self.state.workflow.decision_region_var.get()
            recommendation = next(
                (
                    item
                    for item in self.state.workflow.draft.recommendations
                    if item.region_id == region_id
                ),
                None,
            )
            help_text = (
                "This saved grouping needs a new assessment. Discover spectra again, "
                "select the peaks to fit together, and reassess."
                if recommendation is not None
                and recommendation.assessment_operation == "unsupported_selection"
                else self._refit_outcome_hint() or "No eligible model. Use Widen range & reassess when available, or revise the region."
            )
            label = ttk.Label(
                frame,
                text=help_text,
                style="Muted.TLabel",
                wraplength=650,
                justify="left",
            )
            label.grid(row=0, column=0, sticky="w")
            self._decision_choice_check_widgets.append(label)
            return
        for index, value in enumerate(choices):
            variable = tk.BooleanVar(master=frame, value=value == selected)
            check = ttk.Checkbutton(
                frame,
                text=_model_choice_display_text(value),
                variable=variable,
                command=lambda choice=value: self._choose_decision_model(choice),
            )
            check.grid(row=index, column=0, sticky="w", pady=(0, 2))
            check.bind("<Tab>", lambda _event, current=index: self._move_decision_choice_focus(current, 1))
            check.bind("<Shift-Tab>", lambda _event, current=index: self._move_decision_choice_focus(current, -1))
            self._decision_choice_check_vars[value] = variable
            self._decision_choice_check_widgets.append(check)

    def _choose_decision_model(self, choice: str) -> None:
        self.state.workflow.decision_choice_var.set(choice)
        variables = getattr(self, "_decision_choice_check_vars", {})
        for value, variable in variables.items():
            variable.set(value == choice)
        self.controller.sync_decision_evidence()
        self._update_buttons()

    def _workflow_stage_index(self) -> int:
        if self.state.analysis_type_var.get() == "uvvis":
            return 0
        if self._is_potential_response_mode():
            view = getattr(self, "potential_response_view", None)
            if view is not None and view.has_current_result:
                return 5
            if self._potential_review is None:
                return 0
            try:
                self._build_potential_settings()
            except (TypeError, ValueError, json.JSONDecodeError):
                return 2
            return 4
        if self._is_cc_mode():
            view = getattr(self, "cc_comparison_view", None)
            if view is not None and view.has_current_result:
                return 5
            draft = self.state.workflow.draft
            if draft.lifecycle in {"needs_discovery", "needs_baseline_review"}:
                return 0
            if draft.lifecycle == "discovered":
                return 1
            if not getattr(self, "_cc_peak_ready", False):
                return 2
            if not (
                getattr(self, "_cc_raw_ready", False)
                and getattr(self, "_cc_settings_ready", False)
            ):
                return 3
            return 4
        last_result = self.state.last_result
        if isinstance(last_result, AnalysisResult) and (
            last_result.plan is not None or last_result.voltage_independent_finalized
        ):
            return 5
        if self.state.workflow.resolved_plan is not None:
            return 4
        draft = self.state.workflow.draft
        if _independent_rebuild_ready(draft, self.state.last_result):
            return 2
        if draft.lifecycle in {"needs_discovery", "needs_baseline_review"}:
            return 0
        if draft.lifecycle == "discovered":
            return 1
        if draft.lifecycle == "regions_selected":
            return 2
        if draft.lifecycle in {"assessed", "awaiting_decisions"}:
            return 4 if self.controller.can_run else 3
        return 0

    def _refit_outcome_hint(self) -> str:
        draft = self.state.workflow.draft
        region_id = self.state.workflow.decision_region_var.get().strip()
        request = iterative_refit_request(draft, region_id)
        attempts = request.get("attempts", []) if request else []
        if not attempts or attempts[-1].get("outcome") != "exhausted":
            return ""
        rounds = max(
            (matrix.get("optimization_rounds", 0)
             for alternative in attempts[-1].get("alternatives", [])
             for matrix in alternative.get("matrices", [])),
            default=0,
        )
        detail = f" (up to {rounds} rounds)" if rounds else ""
        next_action = (
            "Widen range & reassess is available."
            if can_widen_no_eligible_region(draft, region_id)
            else "Review the rejection reasons in the Decision record."
        )
        return (
            f"{region_id}: iterative refit completed{detail}; no eligible model remains. "
            f"Repeating this refit is disabled. {next_action}"
        )

    def _workflow_hint(self, stage_index: int) -> str:
        if self._is_busy():
            return (
                f"{self.state.status_var.get()} — partial results will not be published. "
                "Cancel remains available."
            )
        if self.state.analysis_type_var.get() == "uvvis":
            return "Choose a spectra folder, then open the isolated UV–Vis review."
        if self._is_potential_response_mode():
            view = getattr(self, "potential_response_view", None)
            if view is not None and view.has_current_result:
                return (
                    "Potential-response fit complete. Review numerical previews, execution/noise/uncertainty flags and source scope before export."
                )
            if stage_index == 0:
                return "Review original raw source records and discover candidates; OCV/exclusions and metadata conflicts remain visible."
            if stage_index in {2, 3}:
                return self.potential_status_var.get()
            return "Explicit roles and bounds are confirmed. Run the observed potential-response fit when ready."
        if self._is_cc_mode():
            view = getattr(self, "cc_comparison_view", None)
            if view is not None and view.has_current_result:
                return (
                    "CC comparison complete. Review model scores, joint fits/residuals "
                    "and the g/kappa profile; mechanism identification remains withheld."
                )
            if stage_index == 0:
                return (
                    "Discover spectra to reuse the original raw spot and peak candidates "
                    "for CC comparison."
                )
            if stage_index == 1:
                return (
                    "Include at least two CC candidate peaks (grouping is allowed), then "
                    "Confirm regions."
                )
            return self.cc_readiness_var.get()
        refit_hint = self._refit_outcome_hint()
        if refit_hint:
            return refit_hint
        result = self.state.last_result
        if _independent_rebuild_ready(self.state.workflow.draft, result):
            return (
                "Recovered global assessment is valid, but its independent fit records "
                "were not persisted. Rebuild independent fits before running final analysis."
            )
        if isinstance(result, AnalysisResult) and any(
            item.records for item in result.voltage_independent_results
        ):
            if result.voltage_independent_finalized:
                from .analysis_rendering import voltage_independent_summary

                return voltage_independent_summary(
                    replace(result, draft=self.state.workflow.draft)
                )
            return (
                "Independent native fits are ready. Run final analysis to finalize their "
                "diagnostic results without rerunning fits. Global rejection remains; "
                "other global regions are not finalized."
            )
        if stage_index == 5:
            counts = _final_fit_counts(self.state.last_result)
            if counts is not None and counts[0] == 0:
                return (
                    f"Final analysis produced no successful fits "
                    f"(0/{counts[1]}; {counts[2]} failed record(s), "
                    f"{counts[3]} failed region(s)). Review the failures and revise."
                )
            if counts is not None and counts[0] < counts[1]:
                return (
                    f"Final analysis completed with partial fit failures "
                    f"({counts[0]}/{counts[1]}; {counts[2]} failed record(s), "
                    f"{counts[3]} failed region(s)). Review the failures before saving."
                )
            return (
                "Final analysis complete. Save the resolved result before starting "
                "a new discovery for updated source data."
            )
        if stage_index == 3:
            unresolved = len(tuple(self.state.workflow.decision_regions_var.get()))
            unsupported = sum(
                item.assessment_operation == "unsupported_selection"
                for item in self.state.workflow.draft.recommendations
            )
            if unsupported:
                return (
                    f"{unsupported} region(s) need a new grouping assessment. "
                    "Discover spectra again, select the peaks to fit together, and reassess."
                )
            no_eligible = sum(
                item.status == "no_eligible_model"
                for item in self.state.workflow.draft.recommendations
            )
            if no_eligible:
                region_id = self.state.workflow.decision_region_var.get().strip()
                if can_iterative_refit_region(self.state.workflow.draft, region_id):
                    return (
                        f"{no_eligible} region(s) have no eligible model. Select one; "
                        "rejection is numerical: use Iterative refit (same range)."
                    )
                if can_widen_no_eligible_region(self.state.workflow.draft, region_id):
                    return (
                        f"{no_eligible} region(s) have no eligible model. Select one; "
                        "rejection is structural: Widen range & reassess."
                    )
                return (
                    f"{no_eligible} region(s) have no eligible model. Select one; "
                    "neither recovery applies; review the reasons."
                )
            return (
                f"{unresolved} unresolved region(s). Eligible models only are shown; "
                "check one model, then continue until Run unlocks."
            )
        candidates = self.state.workflow.draft.candidates
        if (
            stage_index == 1
            and candidates is not None
            and not candidates.candidates
        ):
            return (
                "No candidates were found. Enter manual bounds in Analysis Setup, "
                "then Confirm regions."
            )
        hints = (
            "Choose a spectra folder, then discover candidate regions.",
            "Include defensible candidates marked [IN], then confirm regions.",
            "Regions are fixed for this draft. Assess every eligible model family next.",
            "Check one model choice for each unresolved region.",
            "The plan is ready. Run the final analysis when the evidence is satisfactory.",
        )
        return hints[min(stage_index, len(hints) - 1)]

    def _refresh_visual_state(self) -> None:
        workflow_header = getattr(self, "workflow_header", None)
        if workflow_header is None:
            return

        result = self.state.last_result
        independent = isinstance(result, AnalysisResult) and bool(result.voltage_independent_results)
        busy = self._is_busy()
        cc_mode = self._is_cc_mode()
        stage_index = self._workflow_stage_index()
        potential_mode = self._is_potential_response_mode()
        stage_titles = (
            ("REVIEW", "ROLES", "BOUNDS", "SETTINGS", "RUN")
            if potential_mode
            else ("DISCOVER", "SELECT", "ROLES", "SETTINGS", "RUN")
            if cc_mode
            else ("DISCOVER", "SELECT", "ASSESS", "DECIDE", "RUN")
        )
        for index, stage in enumerate(workflow_header.stages):
            stage.title_label.configure(text=stage_titles[index])
            if not cc_mode and not potential_mode and independent and index == 3 and stage_index >= 4:
                number_bg = COLORS["signal"]
                number_fg = COLORS["ink"]
                title_fg = COLORS["ink"]
                state_text = "UNRESOLVED"
                state_fg = COLORS["danger"]
            elif index < stage_index:
                number_bg = COLORS["accent"]
                number_fg = COLORS["white"]
                title_fg = COLORS["accent_dark"]
                state_text = "DONE"
                state_fg = COLORS["accent"]
            elif index == stage_index and stage_index < len(workflow_header.stages):
                number_bg = COLORS["signal"]
                number_fg = COLORS["ink"]
                title_fg = COLORS["ink"]
                state_text = "RUNNING" if busy else "NEXT"
                state_fg = COLORS["danger"] if busy else COLORS["accent_dark"]
            else:
                number_bg = COLORS["surface_alt"]
                number_fg = COLORS["muted"]
                title_fg = COLORS["muted"]
                state_text = "LOCKED"
                state_fg = COLORS["disabled"]
            stage.number_label.configure(
                background=number_bg,
                foreground=number_fg,
                highlightbackground=COLORS["border"],
            )
            stage.title_label.configure(foreground=title_fg)
            stage.state_label.configure(text=state_text, foreground=state_fg)

        hint = self._workflow_hint(stage_index)
        current_label = getattr(workflow_header, "current_label", None)
        if current_label is not None:
            stage_names = (
                ("Review raw source", "Assign roles", "Confirm bounds", "Check settings", "Run potential response")
                if potential_mode else
                ("Discover peaks", "Confirm peaks", "Assign roles", "Check settings", "Run CC comparison")
                if cc_mode else
                ("Discover spectra", "Confirm regions", "Assess models", "Resolve model choices", "Run final analysis")
            )
            current_label.configure(text=(
                "Analysis complete · review and export"
                if stage_index >= len(stage_names)
                else f"{stage_index + 1:02d} / {stage_names[stage_index]}"
            ))
        self._refresh_fitting_summary()
        workflow_header.hint_label.configure(text=hint)
        action_hint_label = getattr(self.controls, "action_hint_label", None)
        if action_hint_label is not None:
            action_hint_label.configure(
                text=(self.potential_status_var.get() if potential_mode else self.cc_readiness_var.get() if cc_mode else hint)
            )

        status = self.state.status_var.get().lower()
        status = re.sub(r"\b0 failed (?:record|region)\(s\)", "", status)
        if "fail" in status:
            status_color = COLORS["danger"]
        elif "cancel" in status or busy:
            status_color = COLORS["signal"]
        else:
            status_color = COLORS["accent"]
        header = getattr(self, "header", None)
        if header is not None:
            header.status_label.configure(background=status_color)
        footer = getattr(self, "footer", None)
        if footer is not None:
            footer.status_dot.configure(foreground=status_color)

        is_uvvis = self.state.analysis_type_var.get() == "uvvis"
        for control_name in ("despike_check", "endpoint_leveling_check"):
            control = getattr(self, control_name, None)
            if control is not None:
                control.configure(
                    state="disabled" if is_uvvis or cc_mode or potential_mode else "normal"
                )
        if is_uvvis:
            discover_text = "Open UV–Vis review"
        elif potential_mode:
            discover_text = "Review source & discover candidates"
        elif cc_mode:
            discover_text = "Discover spectra"
        elif stage_index == 5:
            discover_text = "Start new discovery"
        elif stage_index > 0:
            discover_text = "Restart discovery"
        else:
            discover_text = "1  Discover spectra"
        self.controls.discover_button.configure(text=discover_text)
        self.controls.select_button.configure(
            text=("Assign roles above" if potential_mode
                  else "Confirm peak regions" if cc_mode else "2  Confirm regions")
        )
        self.controls.assess_button.configure(
            text=(
                "3  Roles assigned above"
                if cc_mode or potential_mode
                else "Rebuild independent fits"
                if _independent_rebuild_ready(
                    self.state.workflow.draft,
                    self.state.last_result,
                )
                else "3  Assess global models"
            )
        )
        self.controls.decide_button.configure(
            text=("4  Check potential settings" if potential_mode
                  else "4  Check CC settings" if cc_mode else "4  Save decision")
        )
        self.controls.run_button.configure(
            text=("Run potential response" if potential_mode
                  else "Run CC comparison" if cc_mode else "5  Run final analysis")
        )
        action_buttons = (
            self.controls.discover_button,
            self.controls.select_button,
            self.controls.assess_button,
            self.controls.decide_button,
            self.controls.run_button,
        )
        for index, button in enumerate(action_buttons):
            button.configure(
                style=(
                    "Primary.TButton"
                    if index == stage_index and stage_index < len(action_buttons)
                    else "Secondary.TButton"
                )
            )

        decision_enabled = (
            not busy
            and not is_uvvis
            and not cc_mode
            and self.state.workflow.draft.lifecycle
            in {"assessed", "awaiting_decisions"}
        )
        options = getattr(self, "options", None)
        if options is not None:
            for name in ("decision_region_combo",):
                widget = getattr(options, name, None)
                if widget is not None:
                    widget.configure(state="readonly" if decision_enabled else "disabled")
            for widget in getattr(self, "_decision_choice_check_widgets", []):
                try:
                    widget.configure(state="normal" if decision_enabled else "disabled")
                except tk.TclError:
                    pass

    def browse_source(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.state.data_root_var.get())
        if selected:
            self.state.base_dir_var.set(selected)

    def _recovery_payload(self) -> dict[str, object] | None:
        workflow = self.state.workflow
        active: AnalysisPlanDraft | ResolvedAnalysisPlan | None
        if workflow.resolved_plan is not None:
            active = workflow.resolved_plan
        elif workflow.draft.lifecycle != "needs_discovery" or workflow.spot_combination is not None:
            active = workflow.draft
        else:
            active = None
        if active is None:
            return None
        return {
            "schema_version": "sers-gui-recovery/v1",
            "source": self.state.base_dir_var.get(),
            "ui_mode": self.state.ui_mode_var.get(),
            "analysis_type": self.state.analysis_type_var.get(),
            "analysis_plan": analysis_plan_to_dict(active),
        }

    def _persist_recovery_snapshot(self) -> None:
        path = getattr(self, "_recovery_path", None)
        if path is None:
            return
        payload = self._recovery_payload()
        if payload is None:
            Path(path).unlink(missing_ok=True)
            self._recovery_signature = None
            return
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        signature = canonical_sha256(payload)
        if signature == getattr(self, "_recovery_signature", None):
            return
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(destination)
        self._recovery_signature = signature

    def _offer_recovery_snapshot(self) -> None:
        path = getattr(self, "_recovery_path", None)
        if path is None or not Path(path).is_file():
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("schema_version") != "sers-gui-recovery/v1"
                or not isinstance(payload.get("analysis_plan"), dict)
            ):
                raise ValueError("Unsupported GUI recovery snapshot.")
            active = analysis_plan_from_dict(payload["analysis_plan"])
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.state.last_error_var.set(
                f"Recovery snapshot could not be loaded: {exc}"
            )
            return
        if not messagebox.askyesno(
            "Recover staged analysis?",
            "A validated staged analysis from the previous session is available. "
            "Recover it?",
        ):
            Path(path).unlink(missing_ok=True)
            return
        source = payload.get("source")
        ui_mode = payload.get("ui_mode")
        analysis_type = payload.get("analysis_type")
        if isinstance(source, str):
            self.state.base_dir_var.set(source)
            self._last_source = source
        if ui_mode in {"basic", "advanced"}:
            self.state.ui_mode_var.set(ui_mode)
            self._last_mode = ui_mode
        if analysis_type in {"nir", "uvvis"}:
            self.state.analysis_type_var.set(analysis_type)
            self._last_analysis_type = analysis_type
        self._invalidate_publication_evidence()
        workflow = self.state.workflow
        provenance = dict(active.preprocessing_provenance)
        saved_combination = provenance.get("spot_combination")
        workflow.spot_combination = (
            SpotCombinationSpec.model_validate(dict(saved_combination))
            if saved_combination is not None else None
        )
        despike = dict(provenance.get("despike", ()))
        leveling = dict(provenance.get("endpoint_leveling", ()))
        workflow.despike_enabled_var.set(bool(despike.get("enabled", True)))
        workflow.endpoint_leveling_enabled_var.set(bool(leveling.get("enabled", False)))
        workflow.endpoint_leveling_fraction = float(leveling.get("fraction", 0.02))
        source_kind = provenance.get("profile_source_kind", "workspace")
        if source_kind not in {
            "built_in", "file", "workspace", "cli_override", "ui_override"
        }:
            source_kind = "workspace"
        workflow.profile = active.acquisition_profile
        workflow.profile_source_kind = source_kind
        workflow.profile_base_id = str(
            provenance.get(
                "profile_base_id",
                active.acquisition_profile.profile_id.split("@", 1)[0],
            )
        )
        workflow.profile_sha256 = acquisition_profile_sha256(
            active.acquisition_profile
        )
        workflow.profile_display_var.set(
            f"Profile: {active.acquisition_profile.profile_id} ({source_kind})"
        )
        if isinstance(active, AnalysisPlanDraft):
            workflow.draft = active
            workflow.last_valid_draft = active
            workflow.resolved_plan = None
            workflow.resolved_generation = None
            workflow.resolved_draft_sha256 = None
            workflow.draft_status_var.set(
                f"Recovered draft: {active.lifecycle}"
            )
            self.controller.sync_decision_controls()
        else:
            recovered_draft = build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=active.acquisition_profile,
                candidates=active.candidates,
                selected_regions=active.selected_regions,
                recommendations=active.recommendations,
                partial_decisions=active.final_decisions,
                preprocessing_provenance=active.preprocessing_provenance,
            )
            workflow.draft = recovered_draft
            workflow.last_valid_draft = recovered_draft
            workflow.resolved_plan = active
            workflow.resolved_generation = workflow.generation
            workflow.resolved_draft_sha256 = recovered_draft.content_sha256
            workflow.draft_status_var.set("Recovered resolved plan")
            self.controller.sync_decision_controls()
        self.state.status_var.set("Recovered staged analysis")
        self._recovery_signature = canonical_sha256(payload)

    def _import_source_path(self, title: str, path: str | Path | None) -> Path | None:
        if path is not None:
            return Path(path)
        selected = filedialog.askopenfilename(
            title=title,
            initialdir=self.state.data_root_var.get(),
            filetypes=(("JSON artifact", "*.json"), ("All files", "*.*")),
        )
        return Path(selected) if selected else None

    def _report_import_failure(self, title: str, message: str) -> None:
        self.state.last_error_var.set(message)
        self.state.status_var.set("Failed")
        messagebox.showerror(title, message)

    def load_acquisition_profile(self, path: str | Path | None = None) -> None:
        """Import a validated acquisition profile and invalidate the staged draft."""
        if self._is_busy():
            self._report_import_failure(
                "Acquisition profile",
                "An analysis operation is already running.",
            )
            return
        source = self._import_source_path("Load acquisition profile", path)
        if source is None:
            return
        loader = getattr(self.core, "load_staged_acquisition_profile", None)
        if loader is None:
            self._report_import_failure(
                "Acquisition profile",
                "This build cannot load acquisition profile files.",
            )
            return
        try:
            profile = loader(str(source))
        except (OSError, ValueError, TypeError) as exc:
            self._report_import_failure("Acquisition profile", str(exc))
            return
        self.controller.apply_imported_profile(profile)
        self.state.last_error_var.set("")
        self.state.status_var.set(f"Acquisition profile loaded: {source.name}")
        self._refresh_workflow_controls()
        self._update_buttons()

    def load_analysis_plan(self, path: str | Path | None = None) -> None:
        """Import a saved analysis plan without resetting its validated lifecycle."""
        if self._is_busy():
            self._report_import_failure(
                "Analysis plan",
                "An analysis operation is already running.",
            )
            return
        source = self._import_source_path("Load analysis plan", path)
        if source is None:
            return
        try:
            plan = load_saved_analysis_plan(source)
            self._apply_loaded_analysis_plan(plan, source_path=source)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._report_import_failure("Analysis plan", str(exc))
            return
        self._refresh_workflow_controls()
        self._update_buttons()

    def _apply_loaded_analysis_plan(
        self,
        plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
        *,
        source_path: Path,
    ) -> None:
        """Restore a loaded plan through the recovery contract, never through reset.

        Every value is derived before any state is replaced, so a malformed plan
        leaves the current profile, lifecycle, and decisions untouched.
        """
        workflow = self.state.workflow
        provenance = dict(plan.preprocessing_provenance)
        saved_combination = provenance.get("spot_combination")
        combination = (SpotCombinationSpec.model_validate(dict(saved_combination))
                       if saved_combination is not None else None)
        despike = dict(provenance.get("despike", ()))
        leveling = dict(provenance.get("endpoint_leveling", ()))
        try:
            despike_enabled = bool(
                despike.get("enabled", workflow.despike_enabled_var.get())
            )
            despike_threshold = float(
                despike.get("threshold", workflow.despike_threshold)
            )
            despike_max_passes = int(
                despike.get("max_passes", workflow.despike_max_passes)
            )
            despike_max_width_cm1 = float(
                despike.get("max_width_cm1", workflow.despike_max_width_cm1)
            )
            leveling_enabled = bool(
                leveling.get("enabled", workflow.endpoint_leveling_enabled_var.get())
            )
            leveling_fraction = float(
                leveling.get("fraction", workflow.endpoint_leveling_fraction)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Analysis plan preprocessing provenance is invalid: {exc}"
            ) from exc
        source_kind = provenance.get("profile_source_kind", "file")
        if source_kind not in {
            "built_in", "file", "workspace", "cli_override", "ui_override"
        }:
            source_kind = "file"
        loaded_draft = (
            plan
            if isinstance(plan, AnalysisPlanDraft)
            else build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates,
                selected_regions=plan.selected_regions,
                recommendations=plan.recommendations,
                partial_decisions=plan.final_decisions,
                preprocessing_provenance=plan.preprocessing_provenance,
            )
        )
        workflow.despike_enabled_var.set(despike_enabled)
        workflow.spot_combination = combination
        workflow.despike_threshold = despike_threshold
        workflow.despike_max_passes = despike_max_passes
        workflow.despike_max_width_cm1 = despike_max_width_cm1
        workflow.endpoint_leveling_enabled_var.set(leveling_enabled)
        workflow.endpoint_leveling_fraction = leveling_fraction
        self._sync_preprocessing_number_vars()
        workflow.profile = plan.acquisition_profile
        workflow.profile_source_kind = source_kind
        workflow.profile_base_id = str(
            provenance.get(
                "profile_base_id",
                plan.acquisition_profile.profile_id.split("@", 1)[0],
            )
        )
        workflow.profile_sha256 = acquisition_profile_sha256(plan.acquisition_profile)
        workflow.profile_display_var.set(
            f"Profile: {plan.acquisition_profile.profile_id} ({source_kind})"
        )
        workflow.selected_candidate_ids.clear()
        workflow.merged_candidate_groups.clear()
        workflow.draft = loaded_draft
        workflow.last_valid_draft = loaded_draft
        if isinstance(plan, AnalysisPlanDraft):
            workflow.resolved_plan = None
            workflow.resolved_generation = None
            workflow.resolved_draft_sha256 = None
            workflow.draft_status_var.set(f"Loaded draft: {plan.lifecycle}")
        else:
            workflow.resolved_plan = plan
            workflow.resolved_generation = workflow.generation
            workflow.resolved_draft_sha256 = loaded_draft.content_sha256
            workflow.draft_status_var.set("Loaded resolved plan")
        workflow.loaded_plan_sha256 = plan.content_sha256
        workflow.loaded_plan_var.set(
            f"Plan {plan.content_sha256[:12]} · {source_path.name}"
        )
        self.controller.sync_decision_controls()
        self._clear_stale_analysis_outputs()
        self.state.last_error_var.set("")
        self.state.status_var.set(f"Analysis plan loaded: {source_path.name}")

    def _clear_stale_analysis_outputs(self) -> None:
        """Drop results produced for a different plan without touching the lifecycle."""
        state = self.state
        state.last_result = None
        state.last_config = None
        state.workflow.last_result = None
        if hasattr(state, "last_export"):
            state.last_export = None
        self._invalidate_publication_evidence()
        output = getattr(self, "output", None)
        if output is not None:
            output.clear_output()

    def _session_is_protected(self) -> bool:
        workflow = self.state.workflow
        return bool(
            workflow.resolved_plan is not None
            or workflow.draft.partial_decisions
            or (
                isinstance(self.state.last_result, AnalysisResult)
                and (self.state.last_result.plan is not None or self.state.last_result.voltage_independent_results)
            )
        )

    def _confirm_reset(self, action: str) -> bool:
        if not self._session_is_protected():
            return True
        return messagebox.askyesno(
            "Discard unsaved analysis result?",
            f"{action} clears completed analysis and unsaved results. Continue?",
        )

    def _on_source_changed(self, *_args: object) -> None:
        if getattr(self, "_restoring_source", False):
            return
        source = self.state.base_dir_var.get()
        previous_source = getattr(self, "_last_source", "")
        if source == previous_source:
            return
        if not self._confirm_reset("Changing the source folder"):
            self._restoring_source = True
            try:
                self.state.base_dir_var.set(previous_source)
            finally:
                self._restoring_source = False
            return
        self.controller.invalidate_for_source_change(self.state.base_dir_var.get())
        potential_review = getattr(self, "_potential_review", None)
        potential_result = getattr(self, "_potential_result", None)
        potential_records = getattr(self, "_potential_records", ())
        potential_invalidate = getattr(self, "_potential_invalidate", None)
        if (
            callable(potential_invalidate)
            and (potential_review is not None or potential_result is not None or potential_records)
        ):
            setattr(self, "_potential_source_label", source)
            potential_invalidate(
                "Global source changed; potential-response review is stale.",
                clear_review=True,
            )
        self._last_source = source
        self._refresh_workflow_controls()
        self._update_buttons()

    def _on_mode_changed(self, *_args: object) -> None:
        if getattr(self, "_restoring_mode", False):
            return
        if not self._is_cc_mode():
            if not self._confirm_reset("Changing the acquisition profile"):
                self._restoring_mode = True
                try:
                    self.state.ui_mode_var.set(getattr(self, "_last_mode", "basic"))
                finally:
                    self._restoring_mode = False
                return
            if self.state.ui_mode_var.get() == "basic":
                self.controller.reset_to_basic_profile()
                self._sync_preprocessing_number_vars()
            else:
                self.controller.invalidate_for_source_change(
                    self.state.base_dir_var.get()
                )
        self._last_mode = self.state.ui_mode_var.get()
        self._refresh_workflow_controls()
        self._update_buttons()

    def _on_analysis_type_changed(self, *_args: object) -> None:
        if getattr(self, "_restoring_analysis_type", False):
            return
        if not self._confirm_reset("Changing the analysis type"):
            self._restoring_analysis_type = True
            try:
                self.state.analysis_type_var.set(
                    getattr(self, "_last_analysis_type", "nir")
                )
            finally:
                self._restoring_analysis_type = False
            return
        self._last_analysis_type = self.state.analysis_type_var.get()
        self.controller.invalidate_for_analysis_type_change()
        self.state.status_var.set("Analysis path changed")
        self._refresh_workflow_controls()
        self._update_buttons()

    def _on_analysis_mode_changed(self, *_args: object) -> None:
        if self._is_busy():
            return
        self.state.last_error_var.set("")
        if self._is_cc_mode():
            self.state.status_var.set("CC comparison mode")
        elif self._is_potential_response_mode():
            self.state.status_var.set("Observed potential-response mode · uncalibrated")
        else:
            self.state.status_var.set("Existing peak analysis mode")
        self._refresh_spot_list()
        self._refresh_workflow_controls()
        options = getattr(self, "options", None)
        if (self._is_cc_mode() or self._is_potential_response_mode()) and options is not None:
            options.workspace_notebook.select(options.analysis_host)
        self._update_buttons()

    def _on_cc_input_changed(self, *_args: object) -> None:
        if getattr(self, "_syncing_cc_inputs", False):
            return
        self._refresh_cc_inputs()
        self._refresh_visual_state()
        self._update_buttons()

    def _on_decision_region_changed(self, *_args: object) -> None:
        self.controller.sync_decision_choice()
        self._refresh_workflow_controls()
        self._update_buttons()

    def _on_manual_bounds_changed(self, *_args: object) -> None:
        self.state.workflow.manual_bounds_generation = self.state.workflow.generation
        self._update_buttons()

    def show_candidate_support(self) -> None:
        draft = self.state.workflow.draft
        self.output.append_output_now(_candidate_support_details(
            draft.candidates,
            raw_selection=getattr(self, "_cc_raw_selection", None),
            selected_regions=draft.selected_regions,
        ))

    def select_candidates(self, candidate_listbox: tk.Listbox) -> None:
        visible_ids = getattr(self, "_visible_candidate_ids", ())
        candidate_ids = tuple(
            visible_ids[index]
            if index < len(visible_ids)
            else _candidate_id_from_display(str(candidate_listbox.get(index)))
            for index in candidate_listbox.curselection()
        )
        if not candidate_ids:
            self.state.status_var.set(
                "Include needs highlighted rows; select candidates first"
            )
            return
        self.controller.select_candidate_ids(candidate_ids)
        self.state.status_var.set(f"{len(candidate_ids)} candidate(s) included")
        self._refresh_workflow_controls()
        self._update_buttons()
    def deselect_candidates(self, candidate_listbox: tk.Listbox) -> None:
        visible_ids = getattr(self, "_visible_candidate_ids", ())
        candidate_ids = tuple(
            visible_ids[index]
            if index < len(visible_ids)
            else _candidate_id_from_display(str(candidate_listbox.get(index)))
            for index in candidate_listbox.curselection()
        )
        if not candidate_ids:
            self.state.status_var.set(
                "Exclude needs highlighted rows; select candidates first"
            )
            return
        self.controller.deselect_candidate_ids(candidate_ids)
        self.state.status_var.set(f"{len(candidate_ids)} candidate(s) excluded")
        self._refresh_workflow_controls()
        self._update_buttons()
    def merge_selected_candidates(
        self,
        candidate_listbox: tk.Listbox | None = None,
    ) -> None:
        try:
            if candidate_listbox is None:
                candidate_ids = None
            else:
                visible_ids = getattr(self, "_visible_candidate_ids", ())
                candidate_ids = tuple(
                    visible_ids[index]
                    if index < len(visible_ids)
                    else _candidate_id_from_display(str(candidate_listbox.get(index)))
                    for index in candidate_listbox.curselection()
                )
            self.controller.merge_selected_candidates(candidate_ids)
            count = len(candidate_ids or ())
            message = (
                f"{count} candidate(s) merged into one region"
                if candidate_ids is not None
                else "Candidates merged"
            )
            self.state.status_var.set(message)
        except ValueError as exc:
            messagebox.showerror("Candidate merge", str(exc))
            return
        self._refresh_workflow_controls()
        self._update_buttons()

    def unmerge_candidates(self, merged_listbox: tk.Listbox) -> None:
        selected = tuple(int(index) for index in merged_listbox.curselection())
        if not selected:
            messagebox.showerror(
                "Merged region",
                "Select a merged region to undo.",
            )
            return
        try:
            self.controller.unmerge_candidate_groups(selected)
            self.state.status_var.set("Merged region restored to candidates")
        except ValueError as exc:
            messagebox.showerror("Merged region", str(exc))
        self._refresh_workflow_controls()
        self._update_buttons()

    def apply_advanced_overrides(self) -> None:
        try:
            if self.state.ui_mode_var.get() != "advanced":
                raise ValueError("Switch to Advanced mode before applying overrides.")
            if not self._confirm_reset("Applying a new acquisition profile"):
                return
            overrides = json.loads(self.state.workflow.advanced_overrides_var.get())
            if not isinstance(overrides, dict):
                raise ValueError("Advanced overrides must be a JSON object.")
            self.controller.apply_advanced_overrides(overrides)
            self.state.last_error_var.set("")
            self.state.status_var.set("Advanced profile applied")
        except (TypeError, ValueError) as exc:
            message = str(exc)
            self.state.last_error_var.set(message)
            self.state.status_var.set("Failed")
            messagebox.showerror("Advanced profile", message)
        self._refresh_workflow_controls()
        self._update_buttons()

    def _on_fit_effort_changed(self, _event: Any = None) -> None:
        if (self.state.fit_effort_var is None or self._is_busy()
                or self._is_cc_mode() or self._is_potential_response_mode()
                or self.state.analysis_type_var.get() != "nir"):
            self._refresh_fitting_summary()
            return
        try:
            previous = self.state.workflow.draft
            replacement = self.controller.apply_fitting_effort(self.state.fit_effort_var.get())
            if replacement is not previous:
                self.state.status_var.set("Fitting effort changed · assess confirmed regions again")
                self.state.last_error_var.set("")
        except (RuntimeError, TypeError, ValueError) as exc:
            self.state.last_error_var.set(str(exc))
            self.state.status_var.set("Fitting effort unchanged")
        self._refresh_workflow_controls()
        self._update_buttons()

    def _refresh_fitting_summary(self) -> None:
        effort_var = getattr(self.state, "fit_effort_var", None)
        summary_var = getattr(self.state, "fit_summary_var", None)
        if effort_var is None or summary_var is None:
            return
        provenance: dict[str, Any] = dict(self.state.workflow.draft.preprocessing_provenance)
        fitting = dict(provenance.get("fitting", ()))
        attempts = int(fitting.get("fit_attempts", 6))
        refinement = int(provenance.get("refinement_iterations", 3))
        profiles = getattr(getattr(self, "core", None), "NIR_SPEED_PROFILES", {})
        matched = next((name for name, preset in profiles.items()
                        if preset.fit_attempts == attempts
                        and preset.refinement_iterations == refinement), "custom")
        effort_var.set(matched)
        draft = self.state.workflow.draft
        eligible = sum(assessment.eligible for recommendation in draft.recommendations
                       for assessment in recommendation.assessments)
        models = (f"{eligible} eligible model/count choices · see Decision record"
                  if draft.recommendations else
                  "Pseudo-Voigt + asymmetric pseudo-Voigt · counts assessed after region selection")
        baseline = self.state.workflow.profile.discovery.baseline.method
        normalization = str(provenance.get("normalization", "none"))
        summary_var.set(
            f"Base budget · final: {attempts} starts / {int(fitting.get('fit_maxfev', 6000))} evaluations; "
            f"assess: {int(fitting.get('assessment_fit_attempts', 2))} starts / "
            f"{int(fitting.get('assessment_fit_maxfev', 1200))}. Global rounds may increase these.\n"
            f"{models}.\n"
            f"Baseline {baseline} · normalization {normalization} kept. "
            "Changing effort keeps regions; model assessment must be repeated."
        )

    def _source(self) -> str:
        value = self.state.base_dir_var.get().strip()
        if not value:
            raise ValueError("Choose a source folder first.")
        return str(Path(value))

    def _config(self) -> AnalysisConfig:
        workflow = self.state.workflow
        profile = workflow.profile
        provenance: dict[str, Any] = dict(workflow.draft.preprocessing_provenance)
        inputs = NIRRunInputs(
            source_paths=(self._source(),),
            profile_id=profile.profile_id,
            acquisition_profile=profile,
            profile_source_kind=workflow.profile_source_kind,
            profile_base_id=workflow.profile_base_id,
            plot_scope=self.state.plot_scope_var.get(),
        )
        overrides: dict[str, Any] = {}
        for section, mapping in (
            ("despike", {
                "enabled": "despike_enabled", "threshold": "despike_threshold",
                "max_passes": "despike_max_passes", "max_width_cm1": "despike_max_width_cm1",
            }),
            ("endpoint_leveling", {
                "enabled": "endpoint_leveling_enabled", "fraction": "endpoint_leveling_fraction",
            }),
            ("fitting", {
                name: name for name in ("fit_attempts", "fit_maxfev", "random_seed")
            }),
        ):
            saved = dict(provenance.get(section, ()))
            overrides.update({target: saved[key] for key, target in mapping.items() if key in saved})
        for key, target in (("normalization", "normalization"),
                            ("refinement_iterations", "refinement_iterations")):
            if key in provenance:
                overrides[target] = provenance[key]
        # Missing legacy provenance never opts into a new preprocessing step.
        overrides.setdefault("endpoint_leveling_enabled", False)
        config = nir_run_spec_to_analysis_config(build_run_spec("nir", replace(inputs, **overrides)))
        fitting = dict(provenance.get("fitting", ()))
        return replace(config, **{
            name: fitting[name]
            for name in ("assessment_fit_attempts", "assessment_fit_maxfev", "assessment_fit_tolerance")
            if name in fitting
        })

    def _plan_operation(
        self, plan: AnalysisPlanDraft | ResolvedAnalysisPlan, *, assessment_only: bool = False,
    ) -> Callable[[], _WorkerCompletion]:
        config = self._config()
        generation = self.state.workflow.generation
        acknowledgement = self.state.workflow.admission_acknowledgement
        return lambda: self._run_plan(
            plan, config=config, generation=generation,
            admission_acknowledgement=acknowledgement, assessment_only=assessment_only,
        )

    def _cancel_check(self) -> None:
        if self.cancel_event.is_set():
            raise CancelledError()

    def _is_busy(self) -> bool:
        active_thread = getattr(self, "active_thread", None)
        return self.state.running or (
            active_thread is not None and active_thread.is_alive()
        )

    def _start(self, label: str, operation: Callable[[], Any]) -> None:
        if getattr(self, "_shutting_down", False):
            raise RuntimeError("This analysis window is closed.")
        if self._is_busy():
            raise RuntimeError("An analysis operation is already running.")
        self.cancel_event.clear()
        visualization = getattr(self, "analysis_visualization", None)
        if isinstance(visualization, AnalysisVisualization):
            visualization.invalidate_gallery()
        generation = self.state.workflow.generation
        self._active_generation = generation
        self.state.running = True
        self.state.cancelling = False
        self.state.last_error_var.set("")
        self.state.status_var.set(label)
        self._update_buttons()

        def worker() -> None:
            try:
                value = operation()
                failure = isinstance(value, _WorkerCompletion) and isinstance(value.value, BaseException)
                self.events.put(("error" if failure else "success", generation, value))
            except BaseException as exc:
                self.events.put(("error", generation, exc))

        self.active_thread = threading.Thread(target=worker, daemon=True)
        self.active_thread.start()
        self.root.after(25, self._drain)

    def _publish_final_plot_gallery(
        self, result: AnalysisResult, *, config: AnalysisConfig | None = None,
    ) -> None:
        visualization = getattr(self, "analysis_visualization", None)
        if isinstance(visualization, AnalysisVisualization):
            visualization.present_gallery(result)
            return
        from matplotlib import pyplot as plt

        gallery = result.gallery_result
        if gallery is None:
            config = config if config is not None else self.state.last_config
            if config is None:
                raise ValueError("Final analysis is missing its completed configuration.")
            gallery = build_analysis_gallery_result(
                result,
                max_fit_figures=config.max_plots,
                max_figures=MAX_FINAL_GALLERY_FIGURES,
                cancel_check=self._cancel_check,
            )
            result.gallery_result = gallery
            if gallery.status == "cancelled":
                raise CancelledError()
            if gallery.status == "failed":
                raise RuntimeError("Final analysis gallery generation failed.")
        published = getattr(self, "_published_gallery_results", None)
        if published is None:
            published = self._published_gallery_results = set()
        identity = id(gallery)
        if identity in published:
            return
        figures = [
            ((item.region_id, item.figure_name), gallery.figures[(item.region_id, item.figure_name)])
            for item in gallery.ordered_manifest
            if item.rendered and (item.region_id, item.figure_name) in gallery.figures
        ]
        consumed = 0
        try:
            self.output.clear_output()
            for key, figure in figures:
                self.output.append_figure_output(
                    f"Analysis plot [{key[0]} / {key[1]}]",
                    figure,
                )
                consumed += 1
            published.add(identity)
        finally:
            for index in range(consumed, len(figures)):
                plt.close(figures[index][1])

    def _publish_analysis_completion(
        self, value: AnalysisResult, config: AnalysisConfig | None,
    ) -> None:
        workflow = self.state.workflow
        previous = replace(
            workflow,
            selected_candidate_ids=set(workflow.selected_candidate_ids),
            merged_candidate_groups=list(workflow.merged_candidate_groups),
        )
        variables = [
            (variable, variable.get())
            for item in fields(workflow)
            if isinstance(variable := getattr(workflow, item.name), tk.Variable)
        ]
        prior_result, prior_config, prior_export = (
            self.state.last_result, self.state.last_config, self.state.last_export,
        )
        try:
            self.controller.publish(value)
            if value.plan is not None:
                self._publish_final_plot_gallery(value, config=config)
            if value.plan is not None or value.voltage_independent_finalized:
                self.options.workspace_notebook.select(self.options.analysis_host)
            self.state.last_result = value
            self.state.last_config = config
            if value.voltage_independent_finalized:
                self.state.last_export = None
            self._refresh_analysis_visualization()
        except BaseException:
            self.state.last_result = prior_result
            self.state.last_config = prior_config
            self.state.last_export = prior_export
            for item in fields(workflow):
                setattr(workflow, item.name, getattr(previous, item.name))
            for variable, prior in variables:
                if variable.get() != prior:
                    variable.set(prior)
            raise

    def _publish_publication_evidence(
        self, generation: int,
        value: GeneralSersPublicationEvidence | GeneralSersPublicationError,
    ) -> None:
        self.state.last_publication_evidence_generation = generation
        if isinstance(value, GeneralSersPublicationEvidence):
            self.state.last_publication_evidence = value
            self.state.last_publication_error = None
            quantification = value.quantification
            self.state.publication_review_status_var.set(
                "General SERS publication evidence ready · "
                f"protocol {quantification.protocol_sha256[:12]} · "
                f"corpus {quantification.corpus_manifest_sha256[:12]}"
            )
        else:
            self.state.last_publication_evidence = None
            self.state.last_publication_error = value
            self.state.publication_review_status_var.set(
                "General SERS publication evidence unavailable · "
                f"{value.reason}: {value.detail}"
            )

    def _drain(self) -> None:
        if getattr(self, "_shutting_down", False):
            self._drain_shutdown()
            return
        try:
            event = self.events.get_nowait()
        except queue.Empty:
            if self._is_busy():
                self.root.after(25, self._drain)
            return
        if len(event) == 3:
            kind, generation, value = event
        else:
            kind, value = event
            generation = self.state.workflow.generation - 1
        active_thread = getattr(self, "active_thread", None)
        if (kind in {"success", "error"} and active_thread is not None
                and generation == getattr(self, "_active_generation", generation)):
            if active_thread.is_alive():
                self.events.put(event)
                self.root.after(25, self._drain)
                return
            active_thread.join(timeout=0)
        if kind == "log":
            if self._is_busy() or not self.events.empty():
                self.root.after(25, self._drain)
            return
        if generation != self.state.workflow.generation:
            self._close_unconsumed_gallery(value)
            cc_view = getattr(self, "cc_comparison_view", None)
            if cc_view is not None:
                cc_view.discard_pending(
                    "CC operation discarded because the source or peak selection changed."
                )
            potential_view = getattr(self, "potential_response_view", None)
            if potential_view is not None:
                potential_view.discard_pending(
                    "Potential-response operation discarded because the source or settings changed."
                )
            if kind in {"success", "error"}:
                if getattr(self, "_active_generation", generation) == generation:
                    self.active_thread = None
                    self._active_generation = None
                    self.state.running = False
                    self.state.cancelling = False
            self._update_buttons()
            if self._is_busy() or not self.events.empty():
                self.root.after(25, self._drain)
            return


        if kind == "progress":
            stage, completed, total = value
            label = {
                "prepare": "Preparing spectra",
                "discover": "Discovering candidates",
                "select": "Selecting regions",
                "assess": "Assessing models",
                "final_fit": "Running final fits",
                "finalize": "Finalizing analysis",
                "voltage_independent": "Fitting spectra independently (global model rejected)",
            }.get(stage, "Running analysis")
            self.state.status_var.set(f"{label} {completed}/{total}")
            if self._is_busy() or not self.events.empty():
                self.root.after(25, self._drain)
            return

        if kind == "spot_catalogue":
            if not self.cancel_event.is_set():
                self._publish_spot_catalogue(value)
            if self._is_busy() or not self.events.empty():
                self.root.after(25, self._drain)
            return

        completion = value if isinstance(value, _WorkerCompletion) else _WorkerCompletion(value)
        value = completion.value
        if completion.discarded_result is not None:
            self._close_unconsumed_gallery(completion.discarded_result)
        if (
            kind == "success"
            and ((isinstance(value, tuple) and len(value) == 2 and value[0] == "spots_loaded")
                 or isinstance(value, AnalysisResult)
                 or isinstance(value, (CCRunOutcome, CCExportOutcome, PotentialReviewOutcome, PotentialRunOutcome, PotentialValidationOutcome, PotentialExportOutcome))
                 or (isinstance(value, tuple) and len(value) == 2
                     and value[0] == "publication_export"))
            and self.cancel_event.is_set()
            # A PotentialExportOutcome is emitted only after the report
            # writer's atomic publication commit.  Cancellation arriving
            # after that point must not turn the committed export into an
            # error event.
            and not isinstance(value, PotentialExportOutcome)
        ):
            self._close_unconsumed_gallery(value)
            kind, value = "error", CancelledError()
        self.active_thread = None
        self._active_generation = None
        self.state.running = False
        self.state.cancelling = False
        source_quality = completion.source_quality or getattr(value, "source_quality", None)
        previous_quality = getattr(self.state.workflow, "source_quality", None)
        if source_quality is not None:
            self.state.workflow.source_quality = source_quality
        if kind == "success":
            try:
                if isinstance(value, PotentialReviewOutcome):
                    verify_raw_file_hashes(value.raw_file_hashes)
                    if self._present_potential_review(value):
                        self.options.workspace_notebook.select(self.options.analysis_host)
                        self.state.status_var.set("Potential-response source reviewed; assign explicit roles")
                    else:
                        self.state.status_var.set("Stale potential-response source review discarded")
                elif isinstance(value, (PotentialRunOutcome, PotentialValidationOutcome)):
                    verify_raw_file_hashes(value.request.raw_file_hashes)
                    if self.potential_response_view.present_result(value):
                        self._potential_result = value.result
                        self._potential_result_input_sha256 = value.request.input_sha256
                        self._potential_result_settings_sha256 = value.request.settings_sha256
                        self._potential_result_source_spec = (
                            value.request.source_label, tuple(sorted(set(value.request.raw_file_hashes)))
                        )
                        self.options.workspace_notebook.select(self.options.analysis_host)
                        self.state.status_var.set(self.potential_response_view.status_var.get())
                    else:
                        self.state.status_var.set("Stale potential-response result discarded")
                elif isinstance(value, PotentialExportOutcome):
                    if self.potential_response_view.present_export(value):
                        self.state.last_export = value.report_path
                        self.output.append_output_now(f"Potential-response report:\n{value.report_path}")
                        self.state.status_var.set(f"Potential-response report saved: {value.report_path}")
                    else:
                        self.state.status_var.set("Potential-response export completed for stale evidence; current result unchanged")
                elif isinstance(value, CCRunOutcome):
                    if self.cc_comparison_view.present_result(value):
                        self.options.workspace_notebook.select(
                            self.options.analysis_host
                        )
                        self.state.status_var.set(self.cc_comparison_view.status_var.get())
                    else:
                        self.state.status_var.set(
                            "Stale CC comparison discarded after input selection changed"
                        )
                elif isinstance(value, CCExportOutcome):
                    if self.cc_comparison_view.present_export(value):
                        self.state.status_var.set("CC report saved")
                    else:
                        self.state.status_var.set(
                            "CC export completed for stale evidence; current result unchanged"
                        )
                elif isinstance(value, tuple) and len(value) == 2 and value[0] == "spots_loaded":
                    self._publish_spot_catalogue(value[1])
                    self.state.status_var.set("Spots loaded; choose a cohort and contributors")
                elif isinstance(value, tuple) and len(value) == 2 and value[0] == "publication_export":
                    package = value[1]
                    self.analysis_visualization.present_gallery(
                        package.result, publication_context=package.context)
                    self.state.last_result = package.result
                    self.state.workflow.last_result = package.result
                    self.state.last_export = package
                    self.state.status_var.set(f"Publication figures saved: {package.output_dir}")
                    self.output.append_output_now(f"Publication figures and exact data:\n{package.output_dir}")
                elif (
                    isinstance(value, tuple)
                    and len(value) == 2
                    and value[0] == "export"
                ):
                    self.state.last_export = value[1]
                    recording_status = getattr(value[1], "recording_status", None)
                    recording_message = str(
                        getattr(value[1], "recording_message", "")
                    )
                    if isinstance(value[1], Path):
                        report_path = value[1]
                        self.output.append_output_now(f"Voltage-independent report:\n{report_path}")
                        self.state.status_var.set(f"Independent report saved: {report_path}")
                        import webbrowser

                        webbrowser.open(report_path.resolve().as_uri())
                    elif recording_status == "recorded":
                        self.state.status_var.set("Saved and recorded resolved result")
                    elif recording_status == "failed":
                        self.state.last_error_var.set(recording_message)
                        self.state.status_var.set(
                            f"Report saved, recording failed: {recording_message}"
                        )
                    else:
                        self.state.status_var.set(
                            "Report saved; persistent recording is not configured"
                        )
                elif isinstance(value, AnalysisResult):
                    self._publish_analysis_completion(value, completion.config)
                    if completion.publication_evidence is not None:
                        self._publish_publication_evidence(generation, completion.publication_evidence)
                elif isinstance(value, argparse.Namespace):
                    records = list(getattr(value, "records", ()))
                    if records:
                        figure = plot_uvvis_summary(
                            records,
                            normalize=value.normalize,
                        )
                        self.show_python_figure("UV–Vis review", figure)
                    for warning in getattr(value, "warnings", ()):
                        self.output.append_output_now(f"UV/Vis warning: {warning}")
            except Exception as exc:
                self._close_unconsumed_gallery(value)
                kind = "error"
                value = exc
        if kind != "success":
            if source_quality is not None and not isinstance(value, _AdmissionReviewRequired):
                self.state.workflow.source_quality = previous_quality
            cc_view = getattr(self, "cc_comparison_view", None)
            if cc_view is not None and cc_view.running and isinstance(value, BaseException):
                cc_view.finish_operation(value)
            potential_view = getattr(self, "potential_response_view", None)
            if potential_view is not None and potential_view.running and isinstance(value, BaseException):
                potential_view.finish_operation(value)
            if self._is_potential_response_mode() and isinstance(value, BaseException):
                stale_source = isinstance(value, ValueError) and (
                    "stale" in str(value).casefold()
                    or "raw bytes" in str(value).casefold()
                    or "source specification" in str(value).casefold()
                    or "source review" in str(value).casefold()
                    or "source changed" in str(value).casefold()
                )
                if stale_source and not isinstance(value, CancelledError):
                    self._potential_invalidate(
                        "Potential-response source evidence is stale; review it again before fitting or export.",
                        clear_review=True,
                    )
                self.potential_error_var.set(str(value))
                self.potential_status_var.set(
                    "Potential-response operation cancelled." if isinstance(value, CancelledError)
                    else "Potential-response operation failed; inspect the error and review again."
                )
        if kind == "success":
            if not (
                isinstance(value, tuple)
                and len(value) == 2
                and value[0] == "export"
                and getattr(value[1], "recording_status", None) == "failed"
            ):
                self.state.last_error_var.set("")
            if isinstance(value, AnalysisResult) and value.plan is not None:
                counts = _final_fit_counts(value)
                assert counts is not None
                successful, total, failed_records, failed_regions = counts
                prefix = "Final analysis completed" if successful else "Final analysis failed"
                self.state.status_var.set(
                    f"{prefix}: {successful}/{total} fits; "
                    f"{failed_records} failed record(s), {failed_regions} failed region(s)"
                )
            elif isinstance(value, AnalysisResult) and value.voltage_independent_results:
                self.state.status_var.set(
                    "Final voltage-independent analysis complete · review flags retained; global plan unresolved"
                    if value.voltage_independent_finalized
                    else "Global model rejected · independent fits ready for Run final analysis"
                )
            elif isinstance(value, (CCRunOutcome, CCExportOutcome, PotentialReviewOutcome, PotentialRunOutcome, PotentialValidationOutcome, PotentialExportOutcome)):
                pass
            elif not (
                isinstance(value, tuple)
                and len(value) == 2
                and value[0] in {"export", "publication_export", "spots_loaded"}
            ):
                self.state.status_var.set("Ready")
        elif isinstance(value, CancelledError):
            self._close_unconsumed_gallery(value)
            if self.state.workflow.last_valid_draft is not None:
                self.state.workflow.draft = self.state.workflow.last_valid_draft
            self.state.last_error_var.set("")
            self.state.status_var.set("Cancelled")
        elif isinstance(value, _AdmissionReviewRequired):
            review_message = (
                f"{value}\n\nContinue with the {len(value.admission.records)} "
                "readable spectrum/spectra?"
            )
            if messagebox.askyesno(
                "Review excluded source files",
                review_message,
            ):
                self.state.workflow.admission_acknowledgement = value.signature
                self.state.last_error_var.set("")
                self.state.status_var.set(
                    "Source admission acknowledged. Repeat the requested analysis."
                )
            else:
                self.state.last_error_var.set(str(value))
                self.state.status_var.set("Source admission requires acknowledgement")
        else:
            output = getattr(self, "output", None)
            if isinstance(value, BaseException) and hasattr(output, "append_output_now"):
                output.append_output_now("".join(traceback.format_exception(value)))
            self.state.last_error_var.set(str(value))
            self.state.status_var.set("Failed")
            messagebox.showerror("Analysis error", str(value))
        visualization = getattr(self, "analysis_visualization", None)
        if isinstance(visualization, AnalysisVisualization):
            visualization.resume_gallery()
        self._update_buttons()

    @staticmethod
    def _close_unconsumed_gallery(value: object) -> None:
        from matplotlib import pyplot as plt

        if isinstance(value, _WorkerCompletion):
            if value.discarded_result is not None:
                SersGuiApp._close_unconsumed_gallery(value.discarded_result)
            value = value.value
        if isinstance(value, tuple) and len(value) == 2 and value[0] == "publication_export":
            value = value[1].result
        gallery = getattr(value, "gallery_result", None)
        figures = getattr(gallery, "figures", {})
        seen: set[int] = set()
        for figure in figures.values():
            identity = id(figure)
            if identity not in seen:
                seen.add(identity)
                plt.close(figure)

    def _capture_source_evidence(
        self,
        admission: AdmissionResult,
        config: AnalysisConfig,
        *,
        generation: int,
    ) -> SourceQualitySnapshot:
        """Hash the admitted bytes and retain the QC ledger before any fitting."""
        snapshot = capture_publication_source_snapshot(admission)
        settings: list[tuple[str, Any]] = []
        condition_errors: list[tuple[str, str]] = []
        for entry in admission.loaded:
            self._cancel_check()
            try:
                settings.append(
                    (entry.filepath, parse_acquisition_settings(Path(entry.filepath)))
                )
            except (OSError, ValueError) as exc:
                condition_errors.append((entry.filepath, str(exc)))
        return build_source_quality_snapshot(
            snapshot,
            settings,
            generation=generation,
            base_dir=config.base_dir,
            condition_errors=tuple(condition_errors),
        )

    def _load_current_spectral_records(
        self, config: AnalysisConfig, *, generation: int,
        admission_acknowledgement: tuple[tuple[str, str], ...] | None,
    ) -> tuple[list[SpectralRecord], SourceQualitySnapshot | None]:
        records = load_spectral_data(
            config.base_dir,
            max_workers=config.io_workers,
            cancel_check=self._cancel_check,
        )
        self._cancel_check()
        quality = None
        if isinstance(records, AdmissionResult):
            quality = self._capture_source_evidence(records, config, generation=generation)
            signature = _admission_signature(records)
            acknowledged = admission_acknowledgement == signature
            if records.has_skipped and not acknowledged:
                raise _AdmissionReviewRequired(records, signature, quality)
            records = records.require_complete(acknowledged=acknowledged).records
        return list(records), quality

    def _run_plan(
        self,
        plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
        *,
        config: AnalysisConfig,
        generation: int,
        admission_acknowledgement: tuple[tuple[str, str], ...] | None,
        assessment_only: bool = False,
    ) -> _WorkerCompletion:
        records, quality = self._load_current_spectral_records(
            config, generation=generation, admission_acknowledgement=admission_acknowledgement,
        )
        if records:
            self.events.put(("spot_catalogue", generation, tuple(records)))

        def publish_progress(stage: str, completed: int, total: int) -> None:
            self.events.put(
                ("progress", generation, (stage, completed, total))
            )

        result = None
        try:
            result = run_analysis_on_records(
                records,
                config,
                plan,
                assessment_only=assessment_only,
                progress_callback=publish_progress,
                cancel_check=self._cancel_check,
            )
            evidence = None
            if result.plan is not None:
                try:
                    if quality is None:
                        raise GeneralSersPublicationError(
                            "artifact_unreadable",
                            "No admission-time source snapshot is available for this Final generation.",
                        )
                    evidence = build_general_sers_publication_evidence(
                        result,
                        config,
                        quality.source_snapshot,
                        source_root=config.base_dir,
                        support_envelope_path=GENERAL_SERS_SUPPORT_ENVELOPE_PATH,
                        support_protocol_path=GENERAL_SERS_SUPPORT_PROTOCOL_PATH,
                        corpus_manifest_path=GENERAL_SERS_CORPUS_MANIFEST_PATH,
                    )
                except GeneralSersPublicationError as exc:
                    evidence = exc
                self._cancel_check()
            return _WorkerCompletion(result, config, quality, evidence)
        except BaseException as exc:
            # Transfer any already-built figures to Tk even when final evidence
            # or cancellation fails after fitting; workers never close Tk canvases.
            return _WorkerCompletion(exc, config, quality, discarded_result=result)

    def load_spots(self) -> None:
        """Admit originals without discovery, using the existing review boundary."""
        config = self._config()
        generation = self.state.workflow.generation
        acknowledgement = self.state.workflow.admission_acknowledgement

        def load() -> _WorkerCompletion:
            records, quality = self._load_current_spectral_records(
                config, generation=generation, admission_acknowledgement=acknowledgement,
            )
            return _WorkerCompletion(("spots_loaded", records), source_quality=quality)

        self._start("Loading spots", load)

    def _publish_spot_catalogue(self, records: Sequence[SpectralRecord]) -> None:
        workflow = self.state.workflow
        workflow.spot_records = tuple(records)
        cohorts = sorted({spot_cohort_id(r) for r in records})
        if workflow.spot_cohort_var.get() not in cohorts:
            committed = workflow.spot_combination
            parent = next((spot_cohort_id(r) for r in records
                           if committed and spot_record_id(r) in committed.spot_ids), "")
            workflow.spot_cohort_var.set(parent if parent in cohorts else (cohorts[0] if len(cohorts) == 1 else ""))
        if workflow.spot_combination is not None:
            workflow.pending_spot_ids = set(workflow.spot_combination.spot_ids)
            workflow.spot_mode_var.set(workflow.spot_combination.mode)
        options = getattr(self, "options", None)
        if options is not None and hasattr(options, "spot_cohort_combo"):
            options.spot_cohort_combo.configure(values=cohorts)
        self._refresh_spot_list()

    def _raw_spot_cohort(self) -> tuple[SpectralRecord, ...]:
        workflow = self.state.workflow
        parent = workflow.spot_cohort_var.get()
        cohort = tuple(r for r in workflow.spot_records if spot_cohort_id(r) == parent)
        if not cohort:
            raise ValueError("Load spots and explicitly choose one cohort / parent folder.")
        return cohort

    def _refresh_spot_list(self, _event: object = None) -> None:
        if _event is not None:
            self._close_spot_reviews()
        workflow = self.state.workflow
        parent = workflow.spot_cohort_var.get()
        records = tuple(r for r in workflow.spot_records if spot_cohort_id(r) == parent)
        self._spot_list_ids = sorted({spot_record_id(r) for r in records})
        options = getattr(self, "options", None)
        if options is not None and hasattr(options, "spot_listbox"):
            cohorts = sorted({spot_cohort_id(r) for r in workflow.spot_records})
            options.cc_cohort_combo.configure(values=cohorts)
            labels = tuple(spot_id.rsplit("::", 1)[-1] for spot_id in self._spot_list_ids)
            self._cc_spot_display_to_id = dict(zip(labels, self._spot_list_ids, strict=True))
            selected = next(iter(workflow.pending_spot_ids), "") if len(workflow.pending_spot_ids) == 1 else ""
            self.cc_spot_display_var.set(selected.rsplit("::", 1)[-1] if selected in self._spot_list_ids else "")
            options.cc_spot_combo.configure(values=labels)
            box = options.spot_listbox
            prior_state = str(box.cget("state"))
            box.configure(state="normal")
            options.spot_cohort_combo.configure(values=cohorts)
            box.delete(0, tk.END)
            conditions = {(r.metadata.get("voltage_kind", "applied"), r.voltage) for r in records}
            for index, spot in enumerate(self._spot_list_ids):
                members = [r for r in records if spot_record_id(r) == spot]
                counts = {condition: sum((r.metadata.get("voltage_kind", "applied"), r.voltage) == condition for r in members) for condition in sorted(conditions)}
                box.insert(tk.END, f"{spot} | {counts}")
                if spot in workflow.pending_spot_ids:
                    box.selection_set(index)
            box.configure(state=prior_state)
        spec = workflow.spot_combination
        if self._is_cc_mode():
            workflow.spot_status_var.set(
                "CC uses one selected original spot and all of its applied-voltage "
                "records; OCV/non-applied records are excluded."
            )
        else:
            workflow.spot_status_var.set(
                f"Committed raw {spec.mode}: {len(spec.spot_ids)} spots; before correction."
                if spec
                else "Click spots to add/remove selection, then Combine (at least two). Counts are per condition."
            )
        self._refresh_cc_inputs()

    def _on_spot_selection(self, _event: object = None) -> None:
        self.state.workflow.pending_spot_ids = {
            self._spot_list_ids[int(index)] for index in self.options.spot_listbox.curselection()
        }
        self._refresh_cc_inputs()
        self._update_buttons()

    def combine_selected_spots(self) -> None:
        if self._is_busy():
            return
        try:
            workflow = self.state.workflow
            ids = workflow.pending_spot_ids
            if len(ids) < 2:
                raise ValueError("Select at least two spots in one cohort to Combine.")
            spec = build_spot_combination_spec(self._raw_spot_cohort(), ids, mode=workflow.spot_mode_var.get())
            if spec == workflow.spot_combination:
                return
            workflow.spot_combination = spec
            self.controller.invalidate_for_preprocessing_change()
            self._close_spot_reviews()
            self._refresh_spot_list()
            self._refresh_workflow_controls()
            self._update_buttons()
        except (ValueError, OSError) as exc:
            self._report_import_failure("Spot combination", str(exc))

    def clear_spot_combination(self) -> None:
        if self._is_busy() or self.state.workflow.spot_combination is None:
            return
        self.state.workflow.spot_combination = None
        self.controller.invalidate_for_preprocessing_change()
        self._close_spot_reviews()
        self._refresh_spot_list()
        self._refresh_workflow_controls()
        self._update_buttons()

    def _show_spot_figure(self, title: str, figure: Figure) -> None:
        from .spot_review import SpotReview
        reviews = getattr(self, "_spot_reviews", None)
        if reviews is None:
            reviews = self._spot_reviews = []
        review = SpotReview(self.root, title, figure, reviews)
        reviews.append(review)

    def _close_spot_reviews(self) -> None:
        for review in tuple(getattr(self, "_spot_reviews", ())):
            review.close()

    def open_spot_summary(self) -> None:
        if self._is_busy():
            return
        try:
            from .summary_workspace import SpotSummaryWindow

            reviews = getattr(self, "_spot_reviews", None)
            if reviews is None:
                reviews = self._spot_reviews = []
            reviews.append(SpotSummaryWindow(self, reviews))
        except (ValueError, RuntimeError, ImportError) as exc:
            self._report_import_failure("SPOT summary", str(exc))

    def prepare_padded_selection(self) -> None:
        try:
            from .summary_workspace import apply_padded_selection

            audit = apply_padded_selection(
                self,
                float(self.fit_padding_var.get()),
            )
            self.state.last_error_var.set("")
            self.state.status_var.set(
                f"Padded fit range: {audit['actual_bounds_cm1']}; "
                "assessment reset"
            )
        except (ValueError, RuntimeError, ImportError) as exc:
            self._report_import_failure("Padded fit range", str(exc))

    def preview_total_spot_sum(self) -> None:
        self._preview_spot_sum(selected=False)

    def preview_spot_combination(self) -> None:
        self._preview_spot_sum(selected=True)

    def _preview_spot_sum(self, *, selected: bool) -> None:
        if self._is_busy():
            return
        figure = None
        try:
            records = self._raw_spot_cohort()
            mode = "sum"
            if selected:
                spec = self.state.workflow.spot_combination
                if spec is None:
                    raise ValueError("Combine spots first to preview the committed selection.")
                records = tuple(r for r in records if spot_record_id(r) in spec.spot_ids)
                mode = spec.mode
            figure = build_total_spot_sum_figure(records, mode=mode)
            self._show_spot_figure("Raw selected " + mode if selected else "Raw full-total sum (all cohort spots)", figure)
        except (ValueError, OSError, tk.TclError) as exc:
            if figure is not None:
                figure.clear()
            self._report_import_failure("Raw spot preview", str(exc))

    def save_total_spot_sum(self, destination: str | Path | None = None) -> None:
        if self._is_busy():
            return
        try:
            records = self._raw_spot_cohort()
            if destination is None:
                destination = filedialog.asksaveasfilename(title="New directory for raw full-total export", initialfile="total-spot-sum")
            if not destination:
                return
            if Path(destination).exists():
                raise ValueError("Destination already exists. Choose a NEW directory; no files will be overwritten.")
            saved = export_total_spot_sum(records, destination, mode="sum")
            self.state.last_error_var.set("")
            self.state.status_var.set(f"Raw full-total saved: {saved}")
            self.output.append_output_now(f"Raw full-total PNG/PDF/CSV/provenance:\n{saved}")
        except (ValueError, OSError) as exc:
            self._report_import_failure("Raw total export", str(exc))

    def discover(self) -> None:
        if self.state.analysis_type_var.get() == "uvvis":
            source, normalize = self._source(), self.state.uvvis_normalize_var.get()
            self._start("Loading UV/Vis", lambda: self._run_uvvis(source, normalize=normalize))
            return
        if self._is_potential_response_mode():
            self.review_potential_source()
            return
        if self.state.workflow.draft.lifecycle not in {
            "needs_discovery",
            "needs_baseline_review",
        }:
            if not self._confirm_reset("Starting a new discovery"):
                return
            self.controller.restart_discovery()
            self._refresh_workflow_controls()
        self._start(
            "Discovering candidates",
            self._plan_operation(self.state.workflow.draft),
        )

    def select_regions(self) -> None:
        try:
            self.controller.select_regions()
            self.state.status_var.set("Regions selected")
        except ValueError as exc:
            messagebox.showerror("Region selection", str(exc))
        self._refresh_workflow_controls()
        self._update_buttons()

    def assess(self) -> None:
        rebuilding = _independent_rebuild_ready(
            self.state.workflow.draft,
            self.state.last_result,
        )
        self._start(
            (
                "Rebuilding independent fits from validated assessment"
                if rebuilding
                else "Comparing global peak counts & shapes "
                f"(up to {GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS} optimization rounds)"
            ),
            self._plan_operation(self.state.workflow.draft, assessment_only=True),
        )

    def refit_and_reassess(self) -> None:
        try:
            draft = self.controller.refit_active_region()
            self.state.status_var.set("Iterative refit requested; reassessing models")
            self._refresh_workflow_controls()
            self._update_buttons()
        except (StopIteration, ValueError) as exc:
            messagebox.showerror("Iterative refit", str(exc))
            self._refresh_workflow_controls()
            self._update_buttons()
            return
        self._start(
            "Iterative refit (same range, up to 6 optimization rounds)",
            self._plan_operation(draft, assessment_only=True),
        )

    def widen_and_reassess(self) -> None:
        try:
            self.controller.widen_active_region()
            self.state.status_var.set("Range widened; reassessing models")
            self._refresh_workflow_controls()
            self._update_buttons()
        except (StopIteration, ValueError) as exc:
            messagebox.showerror("Range reassessment", str(exc))
            self._refresh_workflow_controls()
            self._update_buttons()
            return
        self.assess()

    def save_decision(self) -> None:
        try:
            self.controller.save_decision()
            try:
                self.controller.promote()
            except ValueError:
                pass
            self.state.last_error_var.set("")
            self.state.status_var.set("Decision saved")
        except ValueError as exc:
            message = str(exc)
            self.state.last_error_var.set(message)
            self.state.status_var.set(message)
            messagebox.showerror("Decision", message)
        self._refresh_workflow_controls()
        self._update_buttons()

    def run_final(self) -> None:
        if self.state.analysis_type_var.get() == "uvvis":
            source, normalize = self._source(), self.state.uvvis_normalize_var.get()
            self._start("Loading UV/Vis", lambda: self._run_uvvis(source, normalize=normalize))
            return
        if self._is_potential_response_mode():
            self.run_potential_response()
            return
        if self._is_cc_mode():
            self.run_cc_comparison()
            return
        result = self.state.last_result
        if isinstance(result, AnalysisResult) and any(
            item.records for item in result.voltage_independent_results
        ):
            independent_result = replace(result, draft=self.state.workflow.draft)

            def finalize_independent() -> AnalysisResult:
                self._cancel_check()
                finalized = finalize_voltage_independent_analysis(independent_result)
                self._cancel_check()
                return finalized

            self._start("Finalizing voltage-independent analysis", finalize_independent)
            return
        draft = self.state.workflow.draft
        plan = self.state.workflow.resolved_plan
        if plan is None and _can_accept_remaining_assessed_choices(draft):
            self.controller.accept_remaining_assessed_choices()
            plan = self.controller.promote()
        if plan is None or not self.controller.can_run:
            messagebox.showerror(
                "Plan resolution",
                "Save decisions for every selected region before running.",
            )
            return
        self._start("Running final analysis", self._plan_operation(plan))

    def run_cc_comparison(self) -> None:
        """Dispatch CC fitting through the main worker using explicit raw file paths."""
        if self._is_busy() or not self._is_cc_mode():
            return
        view = self.cc_comparison_view
        try:
            request = self._build_cc_run_request()
            view.begin_run(request)
        except (TypeError, ValueError, OSError) as error:
            message = str(error)
            self.state.last_error_var.set(message)
            self.state.status_var.set("CC comparison input is incomplete")
            messagebox.showerror("CC comparison", message)
            self._update_buttons()
            return

        def compare() -> CCRunOutcome:
            self._cancel_check()
            result, _report = self.core.run_cc_comparison(
                request.source_paths,
                request.settings,
                output_dir=None,
                cancel_check=self._cancel_check,
            )
            self._cancel_check()
            payload = result.to_payload()
            payload["gui_selection"] = request.audit_payload()
            from sers_core.cc_mechanism import CCComparisonResult

            result = CCComparisonResult(payload)
            payload = result.to_payload()
            self._cancel_check()
            return CCRunOutcome(request=request, result=result, payload=payload)

        try:
            self._start("Running CC model comparison", compare)
        except BaseException as error:
            view.finish_operation(error)
            raise

    def _run_uvvis(self, source: str, *, normalize: bool) -> object:
        self._cancel_check()
        records, _counts, warnings = self.core.load_uvvis_records_from_paths(
            [Path(source)], cancel_check=self._cancel_check,
        )
        summaries = summarize_uvvis_records(records, cancel_check=self._cancel_check)
        self._cancel_check()
        return argparse.Namespace(
            records=records, summaries=summaries, warnings=warnings, normalize=normalize,
        )

    def save_export(self) -> None:
        if self._is_potential_response_mode():
            self.save_potential_export()
            return
        if self._is_cc_mode():
            self.save_cc_export()
            return
        if not isinstance(self.state.last_result, AnalysisResult) or not (
            self.state.last_result.plan is not None or self.state.last_result.voltage_independent_results
        ):
            messagebox.showerror("Save analysis report", "Assess models or run a resolved final analysis before saving.")
            return
        output_dir = filedialog.askdirectory(initialdir=self._source())
        if not output_dir:
            return
        result = self.state.last_result
        source = self._source()
        if result.draft is not None:
            result = replace(result, draft=self.state.workflow.draft)
        self._start(
            "Saving analysis report",
            lambda: ("export", self.export_result(output_dir, result=result, source=source)),
        )

    def save_cc_export(self) -> None:
        view = self.cc_comparison_view
        if not view.has_current_result or view.result is None:
            messagebox.showerror(
                "Save CC report", "Run a current CC comparison before exporting."
            )
            return
        parent = filedialog.askdirectory(
            title="Choose a parent folder for a new CC report",
            initialdir=self._source(),
        )
        if not parent:
            return
        destination = (
            Path(parent)
            / f"cc-comparison-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        )
        result = view.result
        revision = view.begin_export()

        def export() -> CCExportOutcome:
            from sers_core.cc_mechanism_reporting import save_cc_mechanism_report

            report_path = save_cc_mechanism_report(
                result,
                destination,
                cancel_check=self._cancel_check,
            )
            self._cancel_check()
            return CCExportOutcome(revision, Path(report_path))

        try:
            self._start("Exporting CC comparison report", export)
        except BaseException as error:
            view.finish_operation(error)
            raise

    def save_publication_export(self) -> None:
        result, config = self.state.last_result, self.state.last_config
        if not isinstance(result, AnalysisResult) or result.plan is None or config is None:
            messagebox.showerror("Save publication figures", "Run final analysis before exporting publication figures.")
            return
        parent = filedialog.askdirectory(title="Choose a folder for a new publication package", initialdir=self._source())
        if not parent:
            return
        destination = Path(parent) / f"publication-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        generation = self.state.workflow.generation
        self._start(
            "Preparing publication figures and diagnostics",
            lambda: ("publication_export", self.export_publication_result(
                destination, result=result, config=config, generation=generation)),
        )

    def export_publication_result(
        self, output_dir: str | Path, *, result: AnalysisResult,
        config: AnalysisConfig, generation: int,
    ) -> object:
        from sers_core.stark_publication_run import export_stark_publication_result

        if not isinstance(result, AnalysisResult) or result.plan is None or config is None:
            raise ValueError("A completed analysis and its configuration are required.")
        return export_stark_publication_result(
            result, config, output_dir,
            protocol_path=getattr(self.core, "STARK_PUBLICATION_PROTOCOL_PATH", None),
            input_manifest_path=getattr(self.core, "STARK_PUBLICATION_INPUT_MANIFEST_PATH", None),
            cancel_check=self.cancel_event.is_set,
            progress_callback=lambda stage, completed, total: self.events.put(
                ("progress", generation, (stage, completed, total))),
        )

    def review_completed_publication(self) -> PublicationReviewWindow | None:
        """Open only the exact publication evidence owned by the idle generation."""
        evidence = self.state.last_publication_evidence
        current = self.state.last_publication_evidence_generation
        result = self.state.last_result
        ready = (
            not self._is_busy()
            and self.state.analysis_type_var.get() == "nir"
            and isinstance(evidence, GeneralSersPublicationEvidence)
            and current == self.state.workflow.generation
            and isinstance(result, AnalysisResult)
            and result.plan is not None
        )
        if not ready:
            error = self.state.last_publication_error
            detail = (
                f"Publication evidence is unavailable: {error.reason}: {error.detail}"
                if error is not None and current == self.state.workflow.generation
                else "Publication evidence is not available for the current idle Raman Final analysis."
            )
            messagebox.showerror("Publication review", detail)
            return None
        return self.review_publication_result(
            evidence.quantification,
            evidence=evidence,
        )

    def review_publication_result(
        self,
        result: PublicationQuantificationResult,
        *,
        evidence: GeneralSersPublicationEvidence | None = None,
    ) -> PublicationReviewWindow:
        """Open a scoped review/export window for a completed publication result."""
        self._publication_reviews = [
            review for review in self._publication_reviews if review.is_open
        ]
        review = PublicationReviewWindow(self.root, result, evidence=evidence)
        self._publication_reviews.append(review)
        return review

    def export_result(
        self, output_dir: str | Path, *, result: AnalysisResult, source: str,
    ) -> object:
        if not isinstance(result, AnalysisResult):
            raise ValueError("A completed analysis result is required for export.")
        if result.voltage_independent_results:
            from sers_core.voltage_independent_reporting import write_voltage_independent_report

            exported = write_voltage_independent_report(result, output_dir, cancel_check=self._cancel_check)
            return exported
        if result.plan is None:
            raise ValueError("A resolved analysis result is required for export.")
        exported = export_and_record_nir(
            NIRExportRequest(
                base_dir=source,
                completed_result=result,
                output_dir=output_dir,
                cancel_check=lambda: self.cancel_event.is_set(),
            )
        )
        return exported

    def cancel(self) -> None:
        self.cancel_event.set()
        self.state.cancelling = True
        self.state.status_var.set("Cancelling")
        self._update_buttons()

    def _update_buttons(self) -> None:
        busy = self._is_busy()
        options = getattr(self, "options", None)
        if options is not None and hasattr(options, "spot_controls"):
            for widget in options.spot_controls:
                widget.configure(state="disabled" if busy else "normal")
            options.spot_cohort_combo.configure(state="disabled" if busy else "readonly")
        draft = self.state.workflow.draft
        is_uvvis = self.state.analysis_type_var.get() == "uvvis"
        cc_mode = self._is_cc_mode()
        potential_mode = self._is_potential_response_mode()
        if busy:
            states = {
                "discover": "disabled",
                "select": "disabled",
                "assess": "disabled",
                "decide": "disabled",
                "run": "disabled",
            }
        elif is_uvvis:
            states = {
                "discover": "normal",
                "select": "disabled",
                "assess": "disabled",
                "decide": "disabled",
                "run": "disabled",
            }
        elif cc_mode:
            cc_view = getattr(self, "cc_comparison_view", None)
            states = {
                "discover": "normal",
                "select": (
                    "normal"
                    if draft.lifecycle == "discovered" and draft.candidates is not None
                    else "disabled"
                ),
                "assess": "disabled",
                "decide": "disabled",
                "run": (
                    "normal"
                    if cc_view is not None and cc_view.can_run
                    else "disabled"
                ),
                "export": (
                    "normal"
                    if cc_view is not None and cc_view.has_current_result
                    else "disabled"
                ),
            }
        elif potential_mode:
            potential_view = getattr(self, "potential_response_view", None)
            states = {
                "discover": "normal",
                "select": "disabled",
                "assess": "disabled",
                "decide": "disabled",
                "run": (
                    "normal"
                    if potential_view is not None and potential_view.can_run
                    else "disabled"
                ),
                "export": (
                    "normal"
                    if potential_view is not None and potential_view.has_current_result
                    else "disabled"
                ),
            }
        else:
            states = {
                "discover": "normal",
                "select": (
                    "normal"
                    if draft.lifecycle == "discovered" and draft.candidates is not None
                    else "disabled"
                ),
                "assess": (
                    "normal"
                    if (
                        draft.lifecycle == "regions_selected"
                        or _independent_rebuild_ready(
                            draft,
                            self.state.last_result,
                        )
                    )
                    else "disabled"
                ),
                "decide": (
                    "normal"
                    if (
                        draft.lifecycle in {"assessed", "awaiting_decisions"}
                        and self.state.workflow.resolved_plan is None
                        and bool(
                            self.state.workflow.decision_region_var.get().strip()
                        )
                        and bool(
                            self.state.workflow.decision_choice_var.get().strip()
                        )
                        and self._decision_can_be_saved()
                    )
                    else "disabled"
                ),
                "run": (
                    "normal"
                    if (
                        self.controller.can_run
                        or _can_accept_remaining_assessed_choices(draft)
                    )
                    else "disabled"
                ),
                "export": (
                    "normal"
                    if isinstance(self.state.last_result, AnalysisResult)
                    and (self.state.last_result.plan is not None or self.state.last_result.voltage_independent_results)
                    else "disabled"
                ),
            }
        if busy or is_uvvis:
            states["export"] = "disabled"
        self.controls.discover_button.configure(state=states["discover"])
        self.controls.select_button.configure(state=states["select"])
        self.controls.assess_button.configure(state=states["assess"])
        self.controls.decide_button.configure(state=states["decide"])
        self.controls.run_button.configure(state=states["run"])
        export_button = getattr(self.controls, "export_button", None)
        if export_button is not None:
            export_button.configure(state=states["export"])
            independent = isinstance(self.state.last_result, AnalysisResult) and bool(self.state.last_result.voltage_independent_results)
            export_button.configure(
                text=(
                    "Export CC report…"
                    if cc_mode
                    else "Export potential report…"
                    if potential_mode
                    else "Save independent report…"
                    if independent
                    else "Save resolved result…"
                )
            )
        publication_button = getattr(self, "publication_export_button", None)
        if publication_button is not None:
            publication_button.configure(state=(
                "normal" if not busy and not is_uvvis and not cc_mode
                and isinstance(self.state.last_result, AnalysisResult)
                and self.state.last_result.plan is not None and self.state.last_config is not None
                else "disabled"))
        review_button = getattr(self, "publication_review_button", None)
        if review_button is not None:
            review_button.configure(state=(
                "normal"
                if not busy and not is_uvvis and not cc_mode
                and isinstance(self.state.last_publication_evidence, GeneralSersPublicationEvidence)
                and self.state.last_publication_evidence_generation == self.state.workflow.generation
                and isinstance(self.state.last_result, AnalysisResult)
                and self.state.last_result.plan is not None
                else "disabled"
            ))
        refit_button = getattr(self.controls, "refit_button", None)
        if refit_button is not None:
            region_id = self.state.workflow.decision_region_var.get().strip()
            refit_button.configure(
                state=(
                    "normal"
                    if not busy
                    and not is_uvvis
                    and not cc_mode
                    and self.state.workflow.resolved_plan is None
                    and can_iterative_refit_region(draft, region_id)
                    else "disabled"
                )
            )
        widen_button = getattr(self.controls, "widen_button", None)
        if widen_button is not None:
            region_id = self.state.workflow.decision_region_var.get().strip()
            widen_button.configure(
                state=(
                    "normal"
                    if not busy
                    and not is_uvvis
                    and not cc_mode
                    and self.state.workflow.resolved_plan is None
                    and can_widen_no_eligible_region(draft, region_id)
                    else "disabled"
                )
            )

        candidates = draft.candidates
        candidate_count = 0 if candidates is None else len(candidates.candidates)
        merged_count = len(self.state.workflow.merged_candidate_groups)
        candidate_selection_editable = draft.lifecycle == "discovered"
        candidate_states = {
            "select_candidate_button": (
                "normal"
                if not busy
                and not is_uvvis
                and not potential_mode
                and candidate_selection_editable
                and candidate_count
                else "disabled"
            ),
            "deselect_candidate_button": (
                "normal"
                if not busy
                and not is_uvvis
                and not potential_mode
                and candidate_selection_editable
                and candidate_count
                else "disabled"
            ),
            "merge_candidate_button": (
                "normal"
                if not busy
                and not is_uvvis
                and not potential_mode
                and candidate_selection_editable
                and candidate_count >= 2
                else "disabled"
            ),
            "clear_merge_button": (
                "normal"
                if not busy
                and not is_uvvis
                and not potential_mode
                and candidate_selection_editable
                and merged_count
                else "disabled"
            ),
        }
        for name, state in candidate_states.items():
            button = getattr(self.controls, name, None)
            if button is not None:
                button.configure(state=state)

        paths = getattr(self, "paths", None)
        if paths is not None:
            paths.source_entry.configure(state="disabled" if busy else "normal")
            paths.browse_button.configure(state="disabled" if busy else "normal")
        options = getattr(self, "options", None)
        if options is not None:
            fit_effort_combo = getattr(options, "fit_effort_combo", None)
            if fit_effort_combo is not None:
                fit_effort_combo.configure(
                    state="readonly" if not busy and not is_uvvis and not cc_mode and not potential_mode
                    and getattr(self.core, "NIR_SPEED_PROFILES", {}) else "disabled"
                )
            for button in (
                *getattr(options, "analysis_type_buttons", ()),
                *getattr(options, "mode_buttons", ()),
            ):
                button.configure(state="disabled" if busy else "normal")
            for button in getattr(options, "analysis_mode_buttons", ()):
                button.configure(
                    state="disabled" if busy or is_uvvis else "normal"
                )
            options.cc_spot_combo.configure(
                state="disabled" if busy or not cc_mode else "readonly"
            )
            options.cc_cohort_combo.configure(
                state="disabled" if busy or not cc_mode else "readonly"
            )
            options.cc_load_spots_button.configure(
                state="normal" if cc_mode and not busy else "disabled"
            )
            for entry_name in (
                "cc_instrument_sigma_entry",
                "cc_noise_sigma_entry",
                "cc_advanced_settings_entry",
            ):
                entry = getattr(options, entry_name, None)
                if entry is not None:
                    entry.configure(
                        state="normal" if cc_mode and not busy else "disabled"
                    )
            potential = getattr(options, "potential_widgets", None)
            if potential is not None:
                editable = potential_mode and not busy
                potential.source_entry.configure(state="normal" if editable else "disabled")
                potential.choose_source_button.configure(state="normal" if editable else "disabled")
                potential.metadata_json_entry.configure(state="normal" if editable else "disabled")
                potential.metadata_file_entry.configure(state="normal" if editable else "disabled")
                potential.choose_metadata_file_button.configure(state="normal" if editable else "disabled")
                potential.use_loaded_button.configure(state="normal" if editable else "disabled")
                potential.review_button.configure(state="normal" if editable else "disabled")
                potential.import_settings_button.configure(state="normal" if editable else "disabled")
                role_state = "normal" if editable and self._potential_review is not None else "disabled"
                potential.candidate_listbox.configure(state=role_state)
                for combo in potential.role_combos.values():
                    combo.configure(state=role_state)
                for entry in (*potential.confirmed_entries.values(), *potential.settings_entries.values(), potential.models_entry, potential.advanced_json_entry):
                    entry.configure(state="normal" if editable else "disabled")
                potential.background_combo.configure(state="readonly" if editable else "disabled")
                potential.noise_model_combo.configure(state="readonly" if editable else "disabled")
                try:
                    validation_replicates = int(self.potential_bootstrap_replicates_var.get().strip())
                except (AttributeError, TypeError, ValueError):
                    validation_replicates = 0
                potential_view = getattr(self, "potential_response_view", None)
                potential.validate_button.configure(
                    state=(
                        "normal"
                        if potential_mode and not busy and validation_replicates > 0
                        and potential_view is not None and potential_view.has_current_result
                        and self.potential_bootstrap_model_var.get() in getattr(self._potential_settings, "models", ())
                        else "disabled"
                    )
                )
                potential.bootstrap_replicates_entry.configure(
                    state="normal" if editable else "disabled"
                )
                potential.bootstrap_block_size_entry.configure(
                    state="normal" if editable else "disabled"
                )
                potential.bootstrap_shared_check.configure(
                    state="normal" if editable else "disabled"
                )
                potential.bootstrap_model_combo.configure(
                    values=getattr(self._potential_settings, "models", ()),
                    state="readonly" if editable else "disabled",
                )
                for check in potential.confirm_checks.values():
                    check.configure(state="normal" if editable else "disabled")
        role_combos = getattr(self.controls, "cc_role_combos", {})
        role_values = available_cc_candidate_ids(draft)
        peak_box = getattr(options, "cc_peak_listbox", None)
        if peak_box is not None:
            peak_box.configure(state="normal" if cc_mode and not busy and role_values else "disabled")
        for combo in role_combos.values():
            combo.configure(
                state=(
                    "readonly"
                    if cc_mode and not busy and bool(role_values)
                    else "disabled"
                )
            )
        for intake_name in ("profile_import_button", "plan_import_button"):
            intake_button = getattr(options, intake_name, None)
            if intake_button is not None:
                intake_button.configure(state="disabled" if busy else "normal")
        advanced_apply_button = getattr(
            self.controls, "advanced_apply_button", None
        )
        if advanced_apply_button is not None:
            advanced_apply_button.configure(
                state=(
                    "normal"
                    if not busy and not is_uvvis and not potential_mode
                    and self.state.ui_mode_var.get() == "advanced"
                    else "disabled"
                )
            )
        self.controls.cancel_button.configure(
            state=(
                "normal" if busy and not self.state.cancelling
                else "disabled"
            )
        )
        self._refresh_visual_state()

    def _decision_can_be_saved(self) -> bool:
        region_id = self.state.workflow.decision_region_var.get().strip()
        choice_text = self.state.workflow.decision_choice_var.get().strip()
        recommendation = next(
            (item for item in self.state.workflow.draft.recommendations if item.region_id == region_id),
            None,
        )
        if recommendation is None or "/" not in choice_text:
            return False
        family, count_text = choice_text.split("/", 1)
        choice = ModelChoice(family, int(count_text))
        return (
            recommendation.assessment_operation == "ready"
            and recommendation.assessment_input_sha256 is not None
            and any(
                item.choice == choice and item.eligible and item.fit_status == "fit_success"
                for item in recommendation.assessments
            )
        )

    def show_python_figure(self, title: str, figure: Any) -> None:
        if getattr(figure, "canvas", None) is not None:
            manager = getattr(figure.canvas, "manager", None)
            if manager is not None and hasattr(manager, "set_window_title"):
                manager.set_window_title(title)
        register_figure(self.state, figure)
        figure.show()

    def drain_worker_events(self) -> None:
        prune_closed_figures(self.state)

    def load_manual_qa_scenario(
        self,
        scenario: str,
        state: Mapping[str, object],
        output: str | Path,
    ) -> None:
        if scenario not in _MANUAL_QA_SNAPSHOTS:
            raise ValueError(f"Unknown manual QA scenario: {scenario}")
        destination = Path(output).resolve(strict=True)
        self._manual_qa_scenario = scenario
        self._manual_qa_fixture_state = dict(state)
        self._manual_qa_output = destination
        self._manual_qa_actions: list[str] = []
        self._manual_qa_artifacts: dict[str, str] = {}
        self._manual_qa_owned_artifact_hashes: dict[str, tuple[str, str]] = {}
        self._manual_qa_export_destination: Path | None = None
        spec = _manual_qa_surface_spec(scenario)
        self.state.status_var.set(spec.status)
        self.controls.action_hint_label.configure(
            text=spec.summary
        )
        for name in (
            "discover_button", "select_button", "assess_button", "refit_button",
            "widen_button",
            "decide_button", "run_button", "export_button", "cancel_button",
            "merge_candidate_button",
        ):
            button = getattr(self.controls, name, None)
            if button is None:
                continue
            button.configure(
                command=lambda action=name: self._manual_qa_actions.append(action),
                state="normal",
            )

    def manual_qa_set_export_destination(self, output: str | Path) -> None:
        destination = Path(output).resolve(strict=True)
        if self._manual_qa_output not in destination.parents:
            raise ValueError("Manual QA export destination escaped its scenario output.")
        self._manual_qa_export_destination = destination

    def manual_qa_collision_target(self) -> Path:
        if self._manual_qa_export_destination is None:
            raise ValueError("Manual QA export destination has not been selected.")
        return self._manual_qa_export_destination / "result.json"

    def manual_qa_wait_idle(self) -> None:
        scenario = self._manual_qa_scenario
        spec = _manual_qa_surface_spec(scenario)
        self._project_manual_qa_surface(spec, _MANUAL_QA_FIGURES[scenario])
        desired_pngs: dict[str, bytes] = {}
        for figure_key in _MANUAL_QA_FIGURES[scenario]:
            path = self._manual_qa_output / f"{figure_key}.png"
            artifact_figure = Figure(figsize=(4.8, 2.6), dpi=100)
            image = BytesIO()
            try:
                _draw_manual_qa_canvas(artifact_figure, spec, (figure_key,))
                artifact_figure.savefig(image, format="png", dpi=100)
                desired_pngs[figure_key] = image.getvalue()
            finally:
                artifact_figure.clear()

        owned_artifacts = dict(
            getattr(self, "_manual_qa_owned_artifact_hashes", {})
        )
        desired_paths = {
            figure_key: self._manual_qa_output / f"{figure_key}.png"
            for figure_key in desired_pngs
        }
        desired_hashes = {
            figure_key: hashlib.sha256(png).hexdigest()
            for figure_key, png in desired_pngs.items()
        }
        for figure_key, path in desired_paths.items():
            if not path.exists():
                continue
            recorded = owned_artifacts.get(figure_key)
            if (
                recorded != (str(path), desired_hashes[figure_key])
                or not path.is_file()
                or path.read_bytes() != desired_pngs[figure_key]
            ):
                raise FileExistsError(
                    f"Manual QA fixture artifact is not this instance's matching output: {path}"
                )
        stale_artifacts = {
            figure_key: recorded
            for figure_key, recorded in owned_artifacts.items()
            if figure_key not in desired_paths
        }
        for figure_key, (recorded_path, recorded_hash) in stale_artifacts.items():
            path = Path(recorded_path)
            if (
                path.parent != self._manual_qa_output
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != recorded_hash
            ):
                raise FileExistsError(
                    f"Manual QA stale fixture artifact changed; preserving it: {path}"
                )

        for figure_key, path in desired_paths.items():
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(desired_pngs[figure_key])
        for figure_key, (recorded_path, recorded_hash) in stale_artifacts.items():
            path = Path(recorded_path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded_hash:
                raise FileExistsError(
                    f"Manual QA stale fixture artifact changed; preserving it: {path}"
                )
            path.unlink()
        self._manual_qa_owned_artifact_hashes = {
            figure_key: (str(path), desired_hashes[figure_key])
            for figure_key, path in desired_paths.items()
        }
        self._manual_qa_artifacts = {
            figure_key: path.name for figure_key, path in desired_paths.items()
        }
        enabled = _MANUAL_QA_ENABLED[scenario]
        controls = {
            "discover": self.controls.discover_button,
            "select": self.controls.select_button,
            "assess": self.controls.assess_button,
            "refit": getattr(self.controls, "refit_button", None),
            "widen": self.controls.widen_button,
            "decide": self.controls.decide_button,
            "run": self.controls.run_button,
            "export": self.controls.export_button,
        }
        for name, button in controls.items():
            if button is not None:
                button.configure(state="normal" if name in enabled else "disabled")
        self.controls.cancel_button.configure(state="disabled")
        self.state.status_var.set(spec.status)
        self.header.status_label.configure(
            background=(COLORS["danger"] if "FAILED" in spec.status or "STALE" in spec.status else COLORS["signal"] if "CANCELLED" in spec.status or "COLLISION" in spec.status else COLORS["accent"])
        )
        self.root.update_idletasks()

    def _project_manual_qa_surface(
        self,
        spec: _ManualQASurfaceSpec,
        figure_keys: tuple[str, ...],
    ) -> None:
        for index, stage in enumerate(self.workflow_header.stages):
            complete = index < spec.stage_index
            current = index == spec.stage_index and spec.stage_index < len(self.workflow_header.stages)
            stage.number_label.configure(
                background=COLORS["accent"] if complete else COLORS["signal"] if current else COLORS["surface_alt"],
                foreground=COLORS["white"] if complete else COLORS["ink"] if current else COLORS["muted"],
            )
            stage.title_label.configure(
                foreground=COLORS["accent_dark"] if complete else COLORS["ink"] if current else COLORS["muted"]
            )
            stage.state_label.configure(
                text="DONE" if complete else "NEXT" if current else "LOCKED",
                foreground=COLORS["accent"] if complete else COLORS["accent_dark"] if current else COLORS["disabled"],
            )
        self.workflow_header.hint_label.configure(text=spec.summary)
        self.controls.action_hint_label.configure(text=spec.summary)
        if spec.stage_index == 5:
            discover_text = "Start new discovery"
        elif spec.stage_index > 0:
            discover_text = "Restart discovery"
        else:
            discover_text = "1  Discover spectra"
        self.controls.discover_button.configure(text=discover_text)
        action_buttons = (
            self.controls.discover_button,
            self.controls.select_button,
            self.controls.assess_button,
            self.controls.decide_button,
            self.controls.run_button,
        )
        for index, button in enumerate(action_buttons):
            button.configure(
                style=(
                    "Primary.TButton"
                    if index == spec.stage_index and spec.stage_index < len(action_buttons)
                    else "Secondary.TButton"
                )
            )
        candidate_listbox = self.controls.candidate_listbox
        candidate_listbox.delete(0, tk.END)
        for line in spec.body_lines:
            candidate_listbox.insert(tk.END, line)
        candidate_listbox.configure(height=max(2, min(4, len(spec.body_lines))))
        self.controls.candidate_hint_label.configure(
            text="Fixture QA / not scientific dataset · visible scenario state"
        )
        self.state.workflow.profile_display_var.set("Fixture QA / not scientific dataset")
        self.state.workflow.draft_status_var.set(spec.title)
        self.state.workflow.decision_evidence_var.set(" · ".join(spec.body_lines))
        visualization = self.analysis_visualization
        visualization.title_var.set(spec.title)
        visualization.summary_var.set(spec.summary)
        visualization.evidence_controls.grid_remove()
        layout_width = _manual_qa_layout_width(
            visualization.frame,
            visualization.canvas,
        )
        _draw_manual_qa_canvas(
            visualization.figure,
            spec,
            figure_keys,
            layout_width=layout_width,
        )
        visualization.canvas.draw_idle()

    def manual_qa_snapshot(self) -> Mapping[str, object]:
        snapshot = dict(_MANUAL_QA_SNAPSHOTS[self._manual_qa_scenario])
        snapshot["figure_keys"] = list(_MANUAL_QA_FIGURES[self._manual_qa_scenario])
        snapshot["artifact_paths"] = dict(self._manual_qa_artifacts)
        return snapshot

    def manual_qa_owned_resources(self) -> Mapping[str, int]:
        prune_closed_figures(self.state)
        active_thread = getattr(self, "active_thread", None)
        return {
            "worker_threads": int(active_thread is not None and active_thread.is_alive()),
            "owned_figures": len(self.state.python_figures),
        }

    def _invalidate_publication_evidence(self) -> None:
        """Close stale review surfaces and clear their generation-owned evidence."""
        for review in getattr(self, "_publication_reviews", ()):
            review.close()
        self._publication_reviews = []
        self.state.last_publication_evidence = None
        self.state.last_publication_error = None
        self.state.last_publication_evidence_generation = None
        self.state.publication_review_status_var.set(
            "General SERS publication review · run a resolved Final analysis to build evidence."
        )

    def shutdown(self, *, destroy_root: bool = True) -> None:
        self._destroy_root_requested = getattr(self, "_destroy_root_requested", False) or destroy_root
        if not getattr(self, "_shutting_down", False):
            self._persist_recovery_snapshot()
            self._shutting_down = True
            self.cancel_event.set()
            self.state.cancelling = self._is_busy()
        self._drain_shutdown()

    def _drain_shutdown(self) -> None:
        if getattr(self, "_shutdown_complete", False):
            if self._destroy_root_requested and not getattr(self, "_close_requested", False):
                self._close_requested = True
                self.root.destroy()
            return
        active_thread = getattr(self, "active_thread", None)
        alive = active_thread is not None and active_thread.is_alive()
        if active_thread is not None and not alive:
            active_thread.join(timeout=0)
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self._close_unconsumed_gallery(event[-1])
        if alive:
            self.root.after(25, self._drain)
            return
        self.active_thread = None
        self._active_generation = None
        self.state.running = False
        self.state.cancelling = False
        self._close_spot_reviews()
        cc_view = getattr(self, "cc_comparison_view", None)
        if cc_view is not None:
            cc_view.close()
        potential_view = getattr(self, "potential_response_view", None)
        if potential_view is not None:
            potential_view.close()
        visualization = getattr(self, "analysis_visualization", None)
        if visualization is not None:
            visualization.close()
        for review in getattr(self, "_publication_reviews", ()):
            review.close()
        self._publication_reviews = []
        close_owned_figures(self.state)
        self._shutdown_complete = True
        if self._destroy_root_requested and not getattr(self, "_close_requested", False):
            self._close_requested = True
            self.root.destroy()


def run_gui(core: Any, *, initial_task: str = "peak") -> int:
    matplotlib.use("TkAgg", force=True)
    root = tk.Tk()
    app = SersGuiApp(core, root, initial_task=initial_task)
    root.protocol("WM_DELETE_WINDOW", app.shutdown)
    root.mainloop()
    return 0
