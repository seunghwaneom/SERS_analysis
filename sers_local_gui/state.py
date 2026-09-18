"""Tk state for the staged NIR lifecycle and isolated UV/Vis controls."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Sequence

from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
)
from sers_core.general_sers_publication_types import (
    GeneralSersPublicationError,
    GeneralSersPublicationEvidence,
)
from sers_core.general_sers_source import PublicationSourceSnapshot
from sers_core.nir_publication_conditions import AcquisitionSettings
from sers_core.preprocess import full_range_preprocessing_provenance
from sers_core.types import AcquisitionProfile, AnalysisPlanDraft, ResolvedAnalysisPlan
from sers_core.types import SpectralRecord
from sers_core.spot_combination import SpotCombinationSpec

#: The seven acquisition-condition fields the Source & QC panel always shows.
SOURCE_CONDITION_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("exposure_time", "Exposure time"),
    ("accumulation_count", "Accumulations"),
    ("laser_power", "Laser power"),
    ("objective", "Objective"),
    ("grating", "Grating"),
    ("laser_wavelength", "Laser wavelength"),
    ("slit_width", "Slit width"),
)

#: Shown instead of an inferred instrument value when no evidence exists.
NOT_RECORDED_TEXT: Final = "not recorded"

#: Shown when a discovered file's bytes could not be read for hashing.
DIGEST_UNAVAILABLE_TEXT: Final = "digest unavailable"

#: Shown by the plan chip until a saved analysis plan is imported.
NO_LOADED_PLAN_TEXT: Final = "Plan: none loaded"

#: Shown by the Source & QC panel before any source admission is attempted.
NO_SOURCE_ADMISSION_TEXT: Final = (
    "No source admission recorded yet. Choose a folder and run Discover spectra."
)


def staged_preprocessing_provenance(
    profile: AcquisitionProfile,
    source_kind: Literal[
        "built_in", "file", "workspace", "cli_override", "ui_override"
    ],
    *,
    despike_enabled: bool = True,
    despike_threshold: float = 8.0,
    despike_max_passes: int = 3,
    despike_max_width_cm1: float = 2.0,
    endpoint_leveling_enabled: bool = True,
    endpoint_leveling_fraction: float = 0.02,
) -> dict[str, object]:
    """Return the default AnalysisConfig provenance required by staged runs."""
    return {
        "profile_id": profile.profile_id,
        "profile_sha256": acquisition_profile_sha256(profile),
        "profile_source_kind": source_kind,
        "profile_base_id": profile.profile_id.split("@", 1)[0],
        **full_range_preprocessing_provenance(AnalysisConfig(
            base_dir=".",
            acquisition_profile=profile,
            acquisition_profile_sha256=acquisition_profile_sha256(profile),
            profile_source_kind=source_kind,
            profile_base_id=profile.profile_id.split("@", 1)[0],
            despike_enabled=despike_enabled,
            despike_threshold=despike_threshold,
            despike_max_passes=despike_max_passes,
            despike_max_width_cm1=despike_max_width_cm1,
            endpoint_leveling_enabled=endpoint_leveling_enabled,
            endpoint_leveling_fraction=endpoint_leveling_fraction,
        )),
        "fitting": {
            "assessment_fit_attempts": 2,
            "assessment_fit_maxfev": 1200,
            "assessment_fit_tolerance": 1e-8,
            "fit_attempts": 6,
            "fit_maxfev": 6000,
            "random_seed": 0,
            "likelihood": "estimated_noise_gaussian",
        },
    }


@dataclass(frozen=True, slots=True)
class SourceAdmissionRow:
    """One discovered source file as the Source & QC panel retains it."""

    filename: str
    filepath: str
    admitted: bool
    reason: str | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class SourceConditionRow:
    """One acquisition-condition field with only the evidence that exists."""

    field: str
    label: str
    value_text: str
    recorded: bool
    conflicting: bool


@dataclass(frozen=True, slots=True)
class SourceQualitySnapshot:
    """Retained admission ledger and cohort conditions for one admission attempt."""

    generation: int
    base_dir: str
    rows: tuple[SourceAdmissionRow, ...]
    conditions: tuple[SourceConditionRow, ...]
    conflicting_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    condition_errors: tuple[tuple[str, str], ...]
    source_snapshot: PublicationSourceSnapshot

    @property
    def admitted_count(self) -> int:
        return sum(1 for row in self.rows if row.admitted)

    @property
    def skipped_count(self) -> int:
        return sum(1 for row in self.rows if not row.admitted)


def build_source_quality_snapshot(
    snapshot: PublicationSourceSnapshot,
    settings: Sequence[tuple[str, AcquisitionSettings]],
    *,
    generation: int,
    base_dir: str,
    condition_errors: Sequence[tuple[str, str]] = (),
) -> SourceQualitySnapshot:
    """Project an admission ledger and its parsed conditions without inferring values."""
    admission = snapshot.admission
    reasons = {entry.filepath: entry.reason for entry in admission.skipped}
    admitted = {entry.filepath for entry in admission.loaded}
    rows = tuple(
        SourceAdmissionRow(
            filename=Path(filepath).name,
            filepath=filepath,
            admitted=filepath in admitted,
            reason=reasons.get(filepath),
            sha256=snapshot.digest_for(filepath),
        )
        for filepath in admission.discovered
    )

    parsed = tuple(item for _, item in settings)
    declared_conflicts = {
        field_name for item in parsed for field_name in item.conflicting_fields
    }
    conditions: list[SourceConditionRow] = []
    for field_name, label in SOURCE_CONDITION_FIELDS:
        values = tuple(
            dict.fromkeys(
                str(getattr(item, field_name))
                for item in parsed
                if getattr(item, field_name) is not None
            )
        )
        conflicting = len(values) > 1 or field_name in declared_conflicts
        if not values:
            value_text = NOT_RECORDED_TEXT
        elif len(values) == 1:
            value_text = values[0]
        else:
            value_text = " | ".join(sorted(values))
        conditions.append(
            SourceConditionRow(
                field=field_name,
                label=label,
                value_text=value_text,
                recorded=bool(values),
                conflicting=conflicting,
            )
        )
    return SourceQualitySnapshot(
        generation=generation,
        base_dir=base_dir,
        rows=rows,
        conditions=tuple(conditions),
        conflicting_fields=tuple(
            row.field for row in conditions if row.conflicting
        ),
        missing_fields=tuple(
            row.field for row in conditions if not row.recorded
        ),
        condition_errors=tuple(condition_errors),
        source_snapshot=snapshot,
    )


@dataclass(frozen=True, slots=True)
class CandidateEvidenceCard:
    candidate_id: str
    center_cm1: float
    prominence: float
    width_cm1: float | None
    width_text: str
    support_text: str
    flags: tuple[str, ...]


@dataclass(slots=True)
class TkWorkflowState:
    profile: AcquisitionProfile
    profile_source_kind: Literal[
        "built_in", "file", "workspace", "cli_override", "ui_override"
    ]
    profile_base_id: str
    profile_sha256: str
    draft: AnalysisPlanDraft
    profile_display_var: tk.StringVar
    draft_status_var: tk.StringVar
    evidence_var: tk.StringVar
    manual_bounds_var: tk.StringVar
    decision_region_var: tk.StringVar
    decision_choice_var: tk.StringVar
    decision_evidence_var: tk.StringVar
    decision_choices_var: tk.Variable
    decision_regions_var: tk.Variable
    advanced_overrides_var: tk.StringVar
    despike_enabled_var: tk.BooleanVar
    endpoint_leveling_enabled_var: tk.BooleanVar
    despike_threshold_var: tk.StringVar
    despike_max_passes_var: tk.StringVar
    despike_max_width_var: tk.StringVar
    endpoint_leveling_fraction_var: tk.StringVar
    loaded_plan_var: tk.StringVar
    source_qc_summary_var: tk.StringVar
    spot_cohort_var: tk.StringVar
    spot_mode_var: tk.StringVar
    spot_status_var: tk.StringVar
    spot_records: tuple[SpectralRecord, ...] = ()
    pending_spot_ids: set[str] = field(default_factory=set)
    spot_combination: SpotCombinationSpec | None = None
    endpoint_leveling_fraction: float = 0.02
    despike_threshold: float = 8.0
    despike_max_passes: int = 3
    despike_max_width_cm1: float = 2.0
    loaded_plan_sha256: str | None = None
    source_quality: SourceQualitySnapshot | None = None
    merged_candidate_groups: list[tuple[str, ...]] = field(default_factory=list)
    selected_candidate_ids: set[str] = field(default_factory=set)
    resolved_plan: ResolvedAnalysisPlan | None = None
    resolved_generation: int | None = None
    resolved_draft_sha256: str | None = None
    last_result: Any | None = None
    generation: int = 0
    manual_bounds_generation: int = 0
    last_valid_draft: AnalysisPlanDraft | None = None
    admission_acknowledgement: tuple[tuple[str, str], ...] | None = None


def create_tk_workflow_state(root: tk.Misc) -> TkWorkflowState:
    profile = built_in_acquisition_profile()
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile,
        preprocessing_provenance=staged_preprocessing_provenance(
            profile,
            "built_in",
        ),
    )
    return TkWorkflowState(
        profile=profile,
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        profile_sha256=acquisition_profile_sha256(profile),
        draft=draft,
        profile_display_var=tk.StringVar(root, f"Profile: {profile.profile_id} (built-in)"),
        draft_status_var=tk.StringVar(root, "Draft: needs discovery"),
        evidence_var=tk.StringVar(root, "Discover candidates to view evidence."),
        manual_bounds_var=tk.StringVar(root, ""),
        decision_region_var=tk.StringVar(root, ""),
        decision_choice_var=tk.StringVar(root, "pseudo_voigt/1"),
        decision_evidence_var=tk.StringVar(root, "Assess models to compare evidence."),
        decision_choices_var=tk.Variable(root, ()),
        decision_regions_var=tk.Variable(root, ()),
        advanced_overrides_var=tk.StringVar(root, "{}"),
        despike_enabled_var=tk.BooleanVar(root, True),
        endpoint_leveling_enabled_var=tk.BooleanVar(root, True),
        despike_threshold_var=tk.StringVar(root, "8"),
        despike_max_passes_var=tk.StringVar(root, "3"),
        despike_max_width_var=tk.StringVar(root, "2"),
        endpoint_leveling_fraction_var=tk.StringVar(root, "0.02"),
        loaded_plan_var=tk.StringVar(root, NO_LOADED_PLAN_TEXT),
        source_qc_summary_var=tk.StringVar(root, NO_SOURCE_ADMISSION_TEXT),
        spot_cohort_var=tk.StringVar(root, ""),
        spot_mode_var=tk.StringVar(root, "sum"),
        spot_status_var=tk.StringVar(root, "Load spots to select raw contributors."),
        last_valid_draft=draft,
    )


@dataclass(slots=True)
class GuiState:
    data_root_var: tk.StringVar
    base_dir_var: tk.StringVar
    analysis_type_var: tk.StringVar
    ui_mode_var: tk.StringVar
    plot_scope_var: tk.StringVar
    uvvis_normalize_var: tk.BooleanVar
    uvvis_start_var: tk.StringVar
    uvvis_end_var: tk.StringVar
    status_var: tk.StringVar
    last_error_var: tk.StringVar
    effective_settings_var: tk.StringVar
    fit_effort_var: tk.StringVar | None = field(default=None, kw_only=True)
    fit_summary_var: tk.StringVar | None = field(default=None, kw_only=True)
    workflow: TkWorkflowState
    publication_review_status_var: tk.StringVar = field(kw_only=True)
    analysis_dirs: list[str] = field(default_factory=list)
    last_result: Any | None = None
    last_config: Any | None = None
    last_export: Any | None = None
    last_publication_evidence: GeneralSersPublicationEvidence | None = field(default=None, kw_only=True)
    last_publication_error: GeneralSersPublicationError | None = field(default=None, kw_only=True)
    last_publication_evidence_generation: int | None = field(default=None, kw_only=True)
    python_figures: list[Any] = field(default_factory=list)
    running: bool = False
    cancelling: bool = False


def create_gui_state(root: tk.Tk, default_data_root: str) -> GuiState:
    return GuiState(
        data_root_var=tk.StringVar(root, default_data_root),
        base_dir_var=tk.StringVar(root, ""),
        analysis_type_var=tk.StringVar(root, "nir"),
        ui_mode_var=tk.StringVar(root, "basic"),
        plot_scope_var=tk.StringVar(root, "dashboard"),
        uvvis_normalize_var=tk.BooleanVar(root, False),
        uvvis_start_var=tk.StringVar(root, "300.0"),
        uvvis_end_var=tk.StringVar(root, "900.0"),
        status_var=tk.StringVar(root, "Ready"),
        last_error_var=tk.StringVar(root, ""),
        effective_settings_var=tk.StringVar(root, "nir-cn-v1"),
        fit_effort_var=tk.StringVar(root, "accurate"),
        fit_summary_var=tk.StringVar(root, ""),
        workflow=create_tk_workflow_state(root),
        publication_review_status_var=tk.StringVar(
            root,
            "General SERS publication review · run a resolved Final analysis to build evidence.",
        ),
    )
