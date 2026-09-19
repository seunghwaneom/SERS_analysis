"""Embedded native-spectrum CC comparison for the peak-selection workflow."""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import MISSING, asdict, dataclass, fields
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from sers_core.cc_mechanism import CCFitSettings, CCComparisonResult
from sers_core.config import candidate_region_bounds
from sers_core.gallery_rendering import MATPLOTLIB_LOCK
from sers_core.spot_combination import spot_record_id
from sers_core.types import (
    AnalysisPlanDraft, CandidateSet, PeakCandidate, SelectedRegion, SpectralRecord,
    canonical_sha256,
)

from .analysis_visualization import _SerializedTkCanvas
from .frames import COLORS
from .cc_calibration import CCNoiseEstimate


CC_ROLE_FIELDS = (
    ("lower_cc", "Lower CC"),
    ("upper_cc", "Upper CC"),
    ("cn_nuisance", "CN nuisance"),
)
_REQUIRED_SETTINGS = frozenset(
    ("windows_cm1", "center_bounds_cm1", "instrument_sigma_cm1", "noise_sigma_counts",
     "cc_center_constraint_policy", "component_labels", "cc_ordered_component_indices", "noise_sigma_basis")
)
_BRANCHES = ("Lower CC", "Upper CC", "CN nuisance")
_BRANCH_COLORS = (
    COLORS["accent"], COLORS["signal"], "#79559C", "#4278A4",
    "#687D40", "#A46A9B", "#81634A", "#B54949",
)


@dataclass(frozen=True, slots=True)
class CCPeakRole:
    key: str
    label: str
    candidate_id: str
    candidate_center_cm1: float
    region_id: str
    observed_window_cm1: tuple[float, float]
    center_bounds_cm1: tuple[float, float]


@dataclass(frozen=True, slots=True)
class CCPeakSelection:
    roles: tuple[CCPeakRole, ...]
    windows_cm1: tuple[tuple[float, float], ...]
    center_bounds_cm1: tuple[tuple[float, float], ...]
    confirmed_candidate_ids: tuple[str, ...] = ()
    unassigned_candidate_ids: tuple[str, ...] = ()
    center_constraint_policy: str = "disjoint"
    discovery_snapshot: CandidateSet | None = None
    selected_regions: tuple[SelectedRegion, ...] = ()

    def __post_init__(self) -> None:
        assigned = self.candidate_ids
        confirmed = self.confirmed_candidate_ids or assigned
        if len(set(confirmed)) != len(confirmed) or set(assigned) - set(confirmed):
            raise ValueError("Confirmed CC candidate scope must uniquely contain all assigned roles.")
        object.__setattr__(self, "confirmed_candidate_ids", tuple(confirmed))
        object.__setattr__(
            self,
            "unassigned_candidate_ids",
            tuple(candidate_id for candidate_id in confirmed if candidate_id not in assigned),
        )

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(role.candidate_id for role in self.roles)

    def audit_payload(self) -> dict[str, object]:
        snapshot = (
            None if self.discovery_snapshot is None else
            json.loads(json.dumps(asdict(self.discovery_snapshot), allow_nan=False))
        )
        return {
            "roles": [
                {
                    "role": role.label,
                    "candidate_id": role.candidate_id,
                    "candidate_center_cm1": role.candidate_center_cm1,
                    "selected_region_id": role.region_id,
                    "observed_window_cm1": list(role.observed_window_cm1),
                    "center_bounds_cm1": list(role.center_bounds_cm1),
                }
                for role in self.roles
            ],
            "merged_observed_windows_cm1": [list(window) for window in self.windows_cm1],
            "confirmed_selected_candidate_ids": list(self.confirmed_candidate_ids),
            "assigned_candidate_ids": list(self.candidate_ids),
            "unassigned_selected_candidate_ids": list(self.unassigned_candidate_ids),
            "comparison_pair_candidate_ids": list(self.candidate_ids[:2]),
            "center_constraint_policy": self.center_constraint_policy,
            "candidate_review": {
                "status": "review_required",
                "local_support": {
                    "status": "unavailable",
                    "reason": "not_remeasured",
                    "candidate_ids": list(self.confirmed_candidate_ids),
                },
                "discovery_scope_sha256": None if snapshot is None else canonical_sha256({
                    "record_ids": sorted(snapshot["record_ids"]),
                    "record_digests": sorted(snapshot["record_digests"], key=lambda item: item["record_id"]),
                }),
                "discovery_snapshot": snapshot,
                "selected_regions": [
                    {
                        "region_id": region.region_id,
                        "bounds_cm1": list(region.bounds_cm1),
                        "candidate_ids": list(region.candidate_ids),
                        "selection_origin": region.selection_origin,
                        "rationale": region.rationale,
                    }
                    for region in self.selected_regions
                ],
            },
            "scope_policy": (
                "Only the assigned roles enter the CC parameterization; observed "
                "windows come from their containing selected regions. The first two "
                "roles form the comparison pair; additional selected peaks are jointly "
                "fitted as shared free components."
            ),
        }


@dataclass(frozen=True, slots=True)
class CCRawSelection:
    spot_id: str
    source_paths: tuple[Path, ...]
    voltages: tuple[float, ...]
    distinct_voltages: tuple[float, ...]
    excluded_non_applied_count: int

    @property
    def summary(self) -> str:
        voltage_text = ", ".join(f"{value:g}" for value in self.distinct_voltages)
        spot = self.spot_id.rsplit("::", 1)[-1]
        return (
            f"Raw input: {spot} · {len(self.source_paths)} original record(s) · "
            f"applied voltages [{voltage_text}] V · "
            f"{self.excluded_non_applied_count} OCV/non-applied record(s) excluded."
        )

    def audit_payload(self) -> dict[str, object]:
        return {
            "spot_id": self.spot_id,
            "source_paths": [str(path) for path in self.source_paths],
            "record_count": len(self.source_paths),
            "voltages": list(self.voltages),
            "distinct_applied_voltages": list(self.distinct_voltages),
            "excluded_ocv_or_non_applied_records": self.excluded_non_applied_count,
            "input_basis": "explicit original native ASC files",
        }


@dataclass(frozen=True, slots=True)
class CCRunRequest:
    input_revision: int
    raw: CCRawSelection
    peaks: CCPeakSelection
    settings: CCFitSettings
    noise_estimate: CCNoiseEstimate | None = None

    @property
    def source_paths(self) -> tuple[Path, ...]:
        return self.raw.source_paths

    def audit_payload(self) -> dict[str, object]:
        return {
            "raw_selection": self.raw.audit_payload(),
            "peak_selection": self.peaks.audit_payload(),
            "calibration": {
                "instrument_sigma_cm1": self.settings.instrument_sigma_cm1,
                "instrument_sigma_basis": "caller_declared",
                "noise_sigma_counts": self.settings.noise_sigma_counts,
                "noise_sigma_basis": self.settings.noise_sigma_basis,
                "automatic_noise_estimate": (
                    self.noise_estimate.audit_payload()
                    if self.noise_estimate is not None else None
                ),
            },
        }


@dataclass(frozen=True, slots=True)
class CCRunOutcome:
    request: CCRunRequest
    result: CCComparisonResult
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CCExportOutcome:
    input_revision: int
    report_path: Path


def default_advanced_settings_json() -> str:
    """Return only optional numerical policy fields from ``CCFitSettings``."""
    defaults = {
        field.name: field.default
        for field in fields(CCFitSettings)
        if field.name not in _REQUIRED_SETTINGS and field.default is not MISSING
    }
    return json.dumps(defaults, separators=(",", ":"))


def available_cc_candidate_ids(draft: AnalysisPlanDraft) -> tuple[str, ...]:
    """Return selected peak IDs in discovery order, including grouped peaks."""
    if draft.candidates is None:
        return ()
    selected = {
        candidate_id
        for region in draft.selected_regions
        for candidate_id in region.candidate_ids
    }
    return tuple(
        candidate.candidate_id
        for candidate in draft.candidates.candidates
        if candidate.candidate_id in selected
    )


def cc_candidate_choices(draft: AnalysisPlanDraft) -> tuple[tuple[str, str], ...]:
    """Return confirmed candidate IDs paired with stable discovery labels."""
    if draft.candidates is None:
        return ()
    confirmed = set(available_cc_candidate_ids(draft))
    return tuple(
        (candidate.candidate_id, f"P{index} - {candidate.center_cm1:.1f} cm^-1")
        for index, candidate in enumerate(draft.candidates.candidates, 1)
        if candidate.candidate_id in confirmed
    )


def _candidate_regions(
    draft: AnalysisPlanDraft,
) -> tuple[dict[str, PeakCandidate], dict[str, SelectedRegion]]:
    if draft.candidates is None:
        raise ValueError("Discover and confirm peak regions before assigning CC roles.")
    candidates = {
        candidate.candidate_id: candidate for candidate in draft.candidates.candidates
    }
    regions: dict[str, SelectedRegion] = {}
    for region in draft.selected_regions:
        for candidate_id in region.candidate_ids:
            if candidate_id in regions:
                raise ValueError(f"Selected peak {candidate_id!r} belongs to multiple regions.")
            regions[candidate_id] = region
    return candidates, regions


def _merge_observed_windows(
    windows: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Union overlapping/touching selected regions so native samples occur once."""
    ordered = sorted(set(windows))
    merged: list[tuple[float, float]] = []
    for low, high in ordered:
        if low >= high:
            raise ValueError("Selected observation windows must have increasing endpoints.")
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return tuple(merged)


def build_cc_peak_selection(
    draft: AnalysisPlanDraft,
    assignments: Mapping[str, str],
    *,
    selected_cc_candidate_ids: Sequence[str] | None = None,
    joint_center_order: bool = False,
) -> CCPeakSelection:
    candidates, regions = _candidate_regions(draft)
    selected_ids = available_cc_candidate_ids(draft)
    if len(selected_ids) < 2:
        raise ValueError(
            "CC comparison requires at least two confirmed candidate peaks; "
            f"the current selection contains {len(selected_ids)}."
        )
    unknown_fields = set(assignments) - {key for key, _label in CC_ROLE_FIELDS}
    if unknown_fields:
        raise ValueError(f"Unknown CC role fields: {sorted(unknown_fields)!r}.")
    required_fields = CC_ROLE_FIELDS[:2]
    pair_ids = tuple(assignments.get(key, "").strip() for key, _ in required_fields)
    missing = [label for (_key, label), value in zip(required_fields, pair_ids) if not value]
    if missing:
        raise ValueError("Assign a selected peak to " + ", ".join(missing) + ".")
    selected_cc = tuple(selected_cc_candidate_ids) if selected_cc_candidate_ids is not None else pair_ids
    if set(pair_ids) - set(selected_cc):
        raise ValueError("The comparison pair must belong to the selected CC peaks.")
    if len(set(selected_cc)) != len(selected_cc):
        raise ValueError("Selected CC peaks must be distinct.")
    extra_ids = tuple(candidate_id for candidate_id in selected_cc if candidate_id not in pair_ids)
    role_fields = (*required_fields, *((f"cc_extra_{index}", f"Additional CC {index}") for index, _ in enumerate(extra_ids, 1)))
    assigned_ids = (*pair_ids, *extra_ids)
    cn_id = assignments.get("cn_nuisance", "").strip()
    if cn_id:
        role_fields = (*role_fields, CC_ROLE_FIELDS[2])
        assigned_ids = (*assigned_ids, cn_id)
    if len(set(assigned_ids)) != len(assigned_ids):
        raise ValueError("Every assigned CC/CN role must use a distinct peak.")
    unavailable = set(assigned_ids) - set(selected_ids)
    if unavailable:
        raise ValueError(
            "CC roles reference peaks outside the confirmed selection: "
            + ", ".join(sorted(unavailable))
            + "."
        )

    roles: list[CCPeakRole] = []
    for (key, label), candidate_id in zip(role_fields, assigned_ids, strict=True):
        candidate = candidates[candidate_id]
        region = regions[candidate_id]
        candidate_bounds = candidate_region_bounds(
            draft.acquisition_profile,
            (candidate,),
            draft.candidates.search_range_cm1,
        )
        center_bounds = (
            max(float(candidate_bounds[0]), float(region.bounds_cm1[0])),
            min(float(candidate_bounds[1]), float(region.bounds_cm1[1])),
        )
        if center_bounds[0] >= center_bounds[1]:
            raise ValueError(
                f"{label} peak {candidate_id!r} has no center-bound overlap with "
                f"selected region {region.region_id!r}."
            )
        roles.append(
            CCPeakRole(
                key=key,
                label=label,
                candidate_id=candidate_id,
                candidate_center_cm1=float(candidate.center_cm1),
                region_id=region.region_id,
                observed_window_cm1=(
                    float(region.bounds_cm1[0]), float(region.bounds_cm1[1])
                ),
                center_bounds_cm1=center_bounds,
            )
        )

    lower, upper = roles[0], roles[1]
    if lower.candidate_center_cm1 >= upper.candidate_center_cm1:
        raise ValueError("Lower CC must be assigned to a lower-center peak than Upper CC.")
    if not joint_center_order and lower.center_bounds_cm1[1] > upper.center_bounds_cm1[0]:
        raise ValueError(
            "Lower CC and Upper CC center bounds overlap. Revise the existing peak "
            "selection windows; CC mode does not invent narrower bounds."
        )
    windows = _merge_observed_windows(
        tuple(role.observed_window_cm1 for role in roles)
    )
    center_bounds = tuple(role.center_bounds_cm1 for role in roles)
    return CCPeakSelection(
        roles=tuple(roles),
        windows_cm1=windows,
        center_bounds_cm1=center_bounds,
        center_constraint_policy="ordered" if joint_center_order else "disjoint",
        confirmed_candidate_ids=selected_ids,
        discovery_snapshot=draft.candidates,
        selected_regions=draft.selected_regions,
        unassigned_candidate_ids=tuple(
            candidate_id
            for candidate_id in selected_ids
            if candidate_id not in assigned_ids
        ),
    )


def select_cc_raw_records(
    records: Sequence[SpectralRecord],
    selected_spot_ids: Sequence[str],
) -> CCRawSelection:
    """Select one spot's original applied-voltage records without preprocessing."""
    selected = tuple(dict.fromkeys(selected_spot_ids))
    if len(selected) != 1:
        raise ValueError(
            "Select exactly one raw spot for CC comparison; its applied-voltage "
            "records are reused automatically."
        )
    spot_id = selected[0]
    members = tuple(record for record in records if spot_record_id(record) == spot_id)
    if not members:
        raise ValueError("The selected raw spot is not present in the loaded source catalogue.")
    if any("spot_combination" in record.metadata for record in members):
        raise ValueError("CC comparison accepts original raw spectra, not summed or mean spot records.")

    applied = tuple(
        sorted(
            (
                record
                for record in members
                if record.metadata.get("voltage_kind") == "applied"
                and record.metadata.get("is_voltage_applied") is True
            ),
            key=lambda record: (float(record.voltage), record.suffix, str(record.filepath)),
        )
    )
    excluded = len(members) - len(applied)
    if any(not np.isfinite(float(record.voltage)) for record in applied):
        raise ValueError("Selected applied-voltage records must have finite voltages.")
    if any(
        not isinstance(record.filepath, (str, os.PathLike))
        or not os.fsdecode(record.filepath).strip()
        for record in applied
    ):
        raise ValueError("Selected original records must have nonempty source paths.")
    distinct_voltages = tuple(sorted({float(record.voltage) for record in applied}))
    if len(distinct_voltages) < 3:
        raise ValueError(
            f"Selected spot supplies {len(applied)} original applied record(s) across "
            f"{len(distinct_voltages)} distinct voltage(s); {excluded} OCV/non-applied "
            "record(s) are excluded and at least three applied voltages are required."
        )
    source_paths = tuple(Path(os.fsdecode(record.filepath)) for record in applied)
    normalized_paths = [os.path.normcase(str(path.resolve())) for path in source_paths]
    if len(normalized_paths) != len(set(normalized_paths)):
        raise ValueError("The selected raw spot contains duplicate physical source paths.")
    return CCRawSelection(
        spot_id=spot_id,
        source_paths=source_paths,
        voltages=tuple(float(record.voltage) for record in applied),
        distinct_voltages=distinct_voltages,
        excluded_non_applied_count=excluded,
    )


def build_cc_fit_settings(
    peaks: CCPeakSelection,
    *,
    instrument_sigma_text: str,
    noise_sigma_text: str,
    advanced_json: str,
    estimated_noise_sigma: float | None = None,
) -> CCFitSettings:
    """Combine selection-derived geometry with explicit calibration/settings text."""
    try:
        advanced = json.loads(advanced_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"Remaining CCFitSettings JSON is invalid: {error.msg}.") from error
    if not isinstance(advanced, dict):
        raise ValueError("Remaining CCFitSettings must be a JSON object.")
    overlap = _REQUIRED_SETTINGS.intersection(advanced)
    if overlap:
        raise ValueError(
            "Selection and dedicated calibration fields own: "
            + ", ".join(sorted(overlap))
            + "."
        )
    try:
        instrument_sigma = float(instrument_sigma_text)
    except ValueError as error:
        raise ValueError(
            "Instrument σ requires a calibrated value. Automatic noise estimation does not supply instrument resolution."
        ) from error
    automatic_noise = noise_sigma_text.strip().casefold() in ("", "auto")
    if automatic_noise:
        if estimated_noise_sigma is None:
            raise ValueError("Automatic noise estimation is unavailable for the selected raw data.")
        noise_sigma = estimated_noise_sigma
    else:
        try:
            noise_sigma = float(noise_sigma_text)
        except ValueError as error:
            raise ValueError("Noise sigma must be a number, or blank for automatic estimation.") from error
    return CCFitSettings(
        windows_cm1=peaks.windows_cm1,
        center_bounds_cm1=peaks.center_bounds_cm1,
        cc_center_constraint_policy=peaks.center_constraint_policy,
        component_labels=tuple(role.label for role in peaks.roles),
        cc_ordered_component_indices=tuple(
            index for index, role in sorted(enumerate(peaks.roles), key=lambda item: item[1].candidate_center_cm1)
            if role.key != "cn_nuisance"
        ),
        instrument_sigma_cm1=instrument_sigma,
        noise_sigma_counts=noise_sigma,
        noise_sigma_basis="estimated" if automatic_noise else "known",
        **advanced,
    )


def cc_role_summary(selection: CCPeakSelection) -> str:
    rows = []
    for role in selection.roles:
        rows.append(
            f"{role.label}: {role.candidate_id} ({role.candidate_center_cm1:.2f} cm⁻¹) · "
            f"center {role.center_bounds_cm1[0]:.2f}–{role.center_bounds_cm1[1]:.2f} · "
            f"window {role.observed_window_cm1[0]:.2f}–{role.observed_window_cm1[1]:.2f}"
        )
    windows = ", ".join(f"{low:.2f}–{high:.2f}" for low, high in selection.windows_cm1)
    rows.append(f"Joint observed windows after overlap merge: {windows} cm⁻¹.")
    if selection.unassigned_candidate_ids:
        rows.append(
            "Other confirmed peaks outside the selected components are not parameterized: "
            + ", ".join(selection.unassigned_candidate_ids)
            + "."
        )
    return "\n".join(rows)


def _number_text(value: Any) -> str:
    return "unavailable" if value is None else f"{value:.6g}"


def _text_panel(parent: tk.Misc, *, height: int = 8) -> tk.Text:
    holder = ttk.Frame(parent, style="Card.TFrame")
    holder.pack(fill="both", expand=True)
    holder.rowconfigure(0, weight=1)
    holder.columnconfigure(0, weight=1)
    text = tk.Text(
        holder,
        height=height,
        wrap="word",
        background=COLORS["surface"],
        foreground=COLORS["ink"],
        font=("Consolas", 10),
        relief="flat",
        padx=10,
        pady=8,
    )
    text.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(holder, orient="vertical", command=text.yview)
    scroll.grid(row=0, column=1, sticky="ns")
    text.configure(yscrollcommand=scroll.set)
    return text


def _set_text(widget: tk.Text, text: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", tk.END)
    widget.insert("1.0", text)
    widget.configure(state="disabled")


class CCComparisonView:
    """Render CC evidence inside the main analysis result region."""

    def __init__(self, parent: tk.Misc) -> None:
        self.result: CCComparisonResult | None = None
        self.payload: dict[str, Any] | None = None
        self.report_path: Path | None = None
        self.input_revision = 0
        self.input_ready = False
        self.input_message = "Select at least two CC peaks and choose the comparison pair."
        self.running = False
        self.operation = ""
        self._input_key: object = object()
        self._request: CCRunRequest | None = None
        self._closed = False
        self.frame = ttk.LabelFrame(
            parent, text="  CC MODEL COMPARISON  ", style="Card.TLabelframe"
        )
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(2, weight=1)
        self.status_var = tk.StringVar(parent, self.input_message)
        self.result_status_var = tk.StringVar(parent, "No CC comparison has been run.")
        self.model_var = tk.StringVar(parent)
        self.record_var = tk.StringVar(parent)
        self.full_range_var = tk.BooleanVar(parent, False)
        self.components_var = tk.BooleanVar(parent, True)
        self.baseline_var = tk.BooleanVar(parent, True)
        self.profile_status_var = tk.StringVar(parent, "No profile available.")
        self._build()

    @property
    def can_run(self) -> bool:
        return self.input_ready and not self.running and not self._closed

    @property
    def has_current_result(self) -> bool:
        return self.result is not None and self._request is not None and (
            self._request.input_revision == self.input_revision
        )

    @property
    def focus_controls(self) -> tuple[tk.Misc, ...]:
        return (
            self.notebook,
            self.model_combo,
            self.record_combo,
            self.full_range_check,
            self.components_check,
            self.baseline_check,
        )

    def _build(self) -> None:
        heading = ttk.Frame(self.frame, style="Card.TFrame")
        heading.grid(row=0, column=0, sticky="ew")
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, text="S-free · E-ratio · F-dark", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            heading,
            text="Original native counts · mechanism identification is always withheld",
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky="w")
        self.status_label = ttk.Label(
            self.frame,
            textvariable=self.status_var,
            style="Muted.TLabel",
            wraplength=720,
            justify="left",
        )
        self.status_label.grid(row=1, column=0, sticky="ew", pady=(3, 6))
        self.frame.bind(
            "<Configure>",
            lambda event: self.status_label.configure(wraplength=max(220, event.width - 28)),
            add="+",
        )

        self.notebook = ttk.Notebook(self.frame, style="Evidence.TNotebook")
        self.notebook.grid(row=2, column=0, sticky="nsew")
        self.notebook.enable_traversal()
        self.scores_tab = ttk.Frame(self.notebook, padding=8, style="Card.TFrame")
        self.spectra_tab = ttk.Frame(self.notebook, padding=6, style="Card.TFrame")
        self.trends_tab = ttk.Frame(self.notebook, padding=6, style="Card.TFrame")
        self.profile_tab = ttk.Frame(self.notebook, padding=6, style="Card.TFrame")
        self.audit_tab = ttk.Frame(self.notebook, padding=6, style="Card.TFrame")
        for label, tab in (
            ("Scores", self.scores_tab),
            ("Fits & residuals", self.spectra_tab),
            ("Voltage trends", self.trends_tab),
            ("g / kappa profile", self.profile_tab),
            ("Audit", self.audit_tab),
        ):
            self.notebook.add(tab, text=label)
        self._build_scores()

        selector = ttk.Frame(self.spectra_tab, style="Card.TFrame")
        selector.pack(fill="x")
        ttk.Label(selector, text="Model", style="Label.TLabel").pack(side="left")
        self.model_combo = ttk.Combobox(
            selector, textvariable=self.model_var, state="disabled", width=12
        )
        self.model_combo.pack(side="left", padx=(5, 15))
        self.model_combo.bind("<<ComboboxSelected>>", self._model_changed)
        ttk.Label(selector, text="Record", style="Label.TLabel").pack(side="left")
        self.record_combo = ttk.Combobox(
            selector, textvariable=self.record_var, state="disabled"
        )
        self.record_combo.pack(side="left", padx=5, fill="x", expand=True)
        self.record_combo.bind("<<ComboboxSelected>>", lambda _event: self._draw_spectra())
        toggles = ttk.Frame(self.spectra_tab, style="Card.TFrame")
        toggles.pack(fill="x", pady=3)
        self.full_range_check = ttk.Checkbutton(
            toggles,
            text="Full original source range",
            variable=self.full_range_var,
            command=self._draw_spectra,
        )
        self.components_check = ttk.Checkbutton(
            toggles, text="Components", variable=self.components_var, command=self._draw_spectra
        )
        self.baseline_check = ttk.Checkbutton(
            toggles, text="Baseline", variable=self.baseline_var, command=self._draw_spectra
        )
        for control in (self.full_range_check, self.components_check, self.baseline_check):
            control.pack(side="left", padx=(0, 12))
        self.spectrum_figure, self.spectrum_canvas = self._plot(self.spectra_tab)

        ttk.Label(
            self.trends_tab,
            text=(
                "The selected model follows the joint-fit selector. Points are fitted "
                "records, not interpolated observations."
            ),
            style="Muted.TLabel",
            wraplength=720,
        ).pack(anchor="w")
        self.trend_figure, self.trend_canvas = self._plot(self.trends_tab)
        ttk.Label(
            self.profile_tab,
            textvariable=self.profile_status_var,
            style="Muted.TLabel",
            wraplength=720,
        ).pack(anchor="w")
        self.profile_figure, self.profile_canvas = self._plot(self.profile_tab)
        self.audit_text = _text_panel(self.audit_tab)
        _set_text(
            self.audit_text,
            "The exact raw record, selected-peak geometry and numerical settings will appear here.",
        )
        for tab in (self.scores_tab, self.trends_tab, self.profile_tab):
            for widget in tab.winfo_children():
                if isinstance(widget, ttk.Label):
                    widget.pack_configure(fill="x")
                    tab.bind(
                        "<Configure>",
                        lambda event, label=widget: label.configure(
                            wraplength=max(120, event.width - 28)
                        ),
                        add="+",
                    )

    def _build_scores(self) -> None:
        ttk.Label(
            self.scores_tab,
            textvariable=self.result_status_var,
            style="Label.TLabel",
            wraplength=720,
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            self.scores_tab,
            text=(
                "Scores describe found optima. They do not certify a global optimum or "
                "identify a molecular mechanism."
            ),
            style="Muted.TLabel",
            wraplength=720,
        ).pack(anchor="w", pady=(0, 8))
        table_frame = ttk.Frame(self.scores_tab, style="Card.TFrame")
        table_frame.pack(fill="x")
        columns = ("model", "status", "points", "parameters", "chi2", "aicc", "bic")
        self.score_tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=3, selectmode="browse"
        )
        for key, label, width in zip(
            columns,
            ("Model", "Status", "N", "K", "Chi²", "AICc", "BIC"),
            (90, 160, 65, 65, 110, 110, 110),
            strict=True,
        ):
            self.score_tree.heading(key, text=label)
            self.score_tree.column(key, width=width, minwidth=width, stretch=True)
        self.score_tree.pack(fill="x")
        score_scroll = ttk.Scrollbar(
            table_frame, orient="horizontal", command=self.score_tree.xview
        )
        score_scroll.pack(fill="x")
        self.score_tree.configure(xscrollcommand=score_scroll.set)
        self.score_tree.bind("<<TreeviewSelect>>", self._score_selected)
        self.evidence_text = _text_panel(self.scores_tab)
        _set_text(
            self.evidence_text,
            "Identification remains withheld unless the declared numerical evidence qualifies a descriptive score preference.",
        )

    @staticmethod
    def _plot(parent: tk.Misc) -> tuple[Figure, FigureCanvasTkAgg]:
        holder = ttk.Frame(parent, style="Card.TFrame")
        holder.pack(fill="both", expand=True)
        figure = Figure(
            figsize=(7, 4), dpi=100, facecolor=COLORS["surface"], layout="constrained"
        )
        canvas = _SerializedTkCanvas(figure, master=holder)
        toolbar = NavigationToolbar2Tk(canvas, holder, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return figure, canvas

    def show(self) -> None:
        self.frame.grid(row=0, column=0, sticky="nsew")

    def hide(self) -> None:
        self.frame.grid_remove()

    def set_input_state(self, key: object, *, ready: bool, message: str) -> None:
        changed = key != self._input_key
        self._input_key = key
        self.input_ready = ready
        self.input_message = message
        if changed:
            self.input_revision += 1
            self.report_path = None
            if self.result is not None:
                self._clear_published(
                    "CC inputs changed. The prior result was removed to prevent stale reuse."
                )
        if not self.running and self.result is None:
            self.status_var.set(message)

    def begin_run(self, request: CCRunRequest) -> None:
        if request.input_revision != self.input_revision or not self.can_run:
            raise ValueError("CC selections changed before the run could start.")
        self.running = True
        self.operation = "comparison"
        self._request = request
        self.report_path = None
        self._clear_published("Comparison running — no partial result is published.")
        self.status_var.set(
            request.raw.summary
            + " Comparing S-free, E-ratio and F-dark; cancellation remains available."
        )
        _set_text(
            self.audit_text,
            "Captured run selection:\n"
            + json.dumps(request.audit_payload(), indent=2, ensure_ascii=False),
        )

    def begin_export(self) -> int:
        if not self.has_current_result or self.running:
            raise ValueError("Run a current CC comparison before exporting.")
        self.running = True
        self.operation = "export"
        self.status_var.set("Exporting the displayed immutable CC result…")
        return self.input_revision

    def present_result(self, outcome: CCRunOutcome) -> bool:
        self.running = False
        self.operation = ""
        if outcome.request.input_revision != self.input_revision:
            self._request = None
            self._clear_published(
                "CC result discarded because source, spot, peak roles or settings changed."
            )
            return False
        self._request = outcome.request
        self.result = outcome.result
        self.payload = outcome.payload
        self._show_result()
        self.status_var.set(
            "CC comparison finished. "
            + self._candidate_review_summary()
            + " Score preference is descriptive; mechanism "
            "identification remains WITHHELD."
        )
        self.notebook.select(self.scores_tab)
        return True

    def present_export(self, outcome: CCExportOutcome) -> bool:
        self.running = False
        self.operation = ""
        if outcome.input_revision != self.input_revision or not self.has_current_result:
            self.status_var.set("Export completed for a stale selection and was not attached here.")
            return False
        self.report_path = Path(outcome.report_path)
        self.status_var.set(f"Auditable CC report exported: {self.report_path}")
        return True

    def finish_operation(self, error: BaseException) -> None:
        operation = self.operation
        self.running = False
        self.operation = ""
        if isinstance(error, CancelledError):
            if operation == "comparison":
                self._request = None
                self._clear_published("CC comparison cancelled; no partial result was published.")
            else:
                self.status_var.set("CC export cancelled; the displayed comparison is unchanged.")
            return
        if operation == "comparison":
            self._request = None
            self._clear_published(f"CC comparison failed: {error}")
            _set_text(self.evidence_text, f"{type(error).__name__}: {error}")
        else:
            self.status_var.set(f"CC export failed: {error}")

    def discard_pending(self, reason: str) -> None:
        if self.running:
            operation = self.operation
            self.running = False
            self.operation = ""
            if operation == "comparison":
                self._request = None
                self._clear_published(reason)
            else:
                self.status_var.set(reason)

    def _clear_published(self, status: str) -> None:
        self.status_var.set(status)
        self.result = None
        self.payload = None
        self.score_tree.delete(*self.score_tree.get_children())
        self.model_combo.configure(values=(), state="disabled")
        self.record_combo.configure(values=(), state="disabled")
        self.model_var.set("")
        self.record_var.set("")
        self.result_status_var.set(status)
        self.profile_status_var.set("No current profile available.")
        _set_text(self.evidence_text, status)
        _set_text(self.audit_text, status)
        for figure, canvas in (
            (self.spectrum_figure, self.spectrum_canvas),
            (self.trend_figure, self.trend_canvas),
            (self.profile_figure, self.profile_canvas),
        ):
            figure.clear()
            canvas.draw_idle()

    def _show_result(self) -> None:
        payload = self.payload
        if payload is None:
            return
        preferred = payload["preferred_model"] or "withheld"
        profile = payload["profile"]
        self.result_status_var.set(
            f"{payload['status']} | Score preference: {preferred} | "
            f"g: {profile['g_identification']} | Mechanism identification: WITHHELD | "
            + self._candidate_review_summary()
        )
        evidence = [self._candidate_review_summary(), *payload["notes"]]
        evidence.extend(("", "Model evidence (select a row to inspect the joint fit):"))
        self.score_tree.delete(*self.score_tree.get_children())
        for model in payload["models"]:
            self.score_tree.insert(
                "",
                tk.END,
                iid=model["model_id"],
                values=(
                    model["model_id"],
                    model["status"],
                    model["n_points"],
                    model["n_parameters"],
                    _number_text(model["chi2"]),
                    _number_text(model["aicc"]),
                    _number_text(model["bic"]),
                ),
            )
            evidence.append(
                f"\n{model['model_id']}: {model['status']}\n"
                f"Flags: {', '.join(model['flags']) or 'none'}"
            )
            evidence.append("Parameters: " + json.dumps(model["parameters"], sort_keys=True))
            for index, start in enumerate(model["starts"], start=1):
                evidence.append(
                    f"  Start {index}: success={start['success']}; "
                    f"chi²={_number_text(start['chi2'])}; evaluations={start['nfev']}; "
                    f"{start['message']}"
                )
        evidence.extend(
            (
                "",
                f"Profile: {profile['status']}",
                "Profile flags: " + (", ".join(profile["flags"]) or "none"),
                profile["reference_interpretation"],
                "Physical confidence intervals: not reported. Mechanism identification: WITHHELD.",
            )
        )
        _set_text(self.evidence_text, "\n".join(evidence))
        provenance = {
            key: value for key, value in payload["provenance"].items() if key != "records"
        }
        provenance["records"] = [
            {key: value for key, value in record.items() if key not in ("x", "y")}
            for record in payload["provenance"]["records"]
        ]
        audit = {
            "schema_version": payload["schema_version"],
            "gui_selection": payload.get("gui_selection"),
            "settings": payload["settings"],
            "provenance": provenance,
            "parameter_accounting": payload["parameter_accounting"],
            "numerical_thresholds": payload["numerical_thresholds"],
            "units": payload["units"],
            "identification_status": "withheld",
        }
        _set_text(self.audit_text, json.dumps(audit, indent=2, ensure_ascii=False))
        model_ids = tuple(model["model_id"] for model in payload["models"])
        self.model_combo.configure(values=model_ids, state="readonly")
        self.record_combo.configure(state="readonly")
        if model_ids:
            self.model_var.set(model_ids[0])
        self._model_changed()
        self._draw_profile()

    def _candidate_review_summary(self) -> str:
        audit = (self.payload or {}).get("gui_selection", {})
        review = audit.get("peak_selection", {}).get("candidate_review", {})
        if review.get("status") == "review_required":
            return "Candidate review: required; local support unavailable / not remeasured."
        return "Candidate review: not recorded."

    def _selected_model(self) -> dict[str, Any] | None:
        if self.payload is None:
            return None
        return next(
            (
                model
                for model in self.payload["models"]
                if model["model_id"] == self.model_var.get()
            ),
            None,
        )

    def _score_selected(self, _event: tk.Event | None = None) -> None:
        selection = self.score_tree.selection()
        if selection:
            self.model_var.set(selection[0])
            self._model_changed()

    def _model_changed(self, _event: tk.Event | None = None) -> None:
        if self.payload is None:
            return
        records = self.payload["input_records"]
        labels = tuple(
            f"{record['voltage']:g} V | {record['record_id']}" for record in records
        )
        previous = self.record_combo.current()
        self.record_combo.configure(values=labels, state="readonly")
        if labels:
            self.record_combo.current(previous if 0 <= previous < len(labels) else 0)
        self._draw_spectra()
        self._draw_trends()

    def _draw_spectra(self) -> None:
        if self.payload is None:
            return
        index = self.record_combo.current()
        if index < 0:
            return
        source = self.payload["input_records"][index]
        model = self._selected_model()
        if model is None:
            return
        curve = next(
            (
                record
                for record in model["records"]
                if record["record_id"] == source["record_id"]
            ),
            None,
        )
        self.spectrum_figure.clear()
        spectrum, residual = self.spectrum_figure.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": (3, 1)}
        )
        x = np.asarray(source["x"])
        if self.full_range_var.get():
            full = next(
                record
                for record in self.payload["provenance"]["records"]
                if record["record_id"] == source["record_id"]
            )
            spectrum.plot(
                full["x"],
                full["y"],
                ".",
                color=COLORS["muted"],
                markersize=2,
                label="Full original raw source",
            )
        spectrum.plot(
            x,
            source["y"],
            ".",
            color=COLORS["ink"],
            markersize=3,
            label="Original native window points",
        )
        for window_index, (low, high) in enumerate(
            self.payload["settings"]["windows_cm1"]
        ):
            mask = (x >= low) & (x <= high)
            if curve is not None:
                spectrum.plot(
                    x[mask],
                    np.asarray(curve["fitted"])[mask],
                    color="#C64C48",
                    label="Joint total fit" if window_index == 0 else None,
                )
                if self.baseline_var.get():
                    spectrum.plot(
                        x[mask],
                        np.asarray(curve["baseline"])[mask],
                        "--",
                        color=COLORS["muted"],
                        label="Window baseline" if window_index == 0 else None,
                    )
                if self.components_var.get():
                    for branch, values, color in zip(
                        self.payload.get("component_labels", _BRANCHES),
                        curve["components"],
                        (_BRANCH_COLORS[index % len(_BRANCH_COLORS)] for index in range(len(curve["components"]))),
                        strict=True,
                    ):
                        spectrum.plot(
                            x[mask],
                            np.asarray(values)[mask],
                            color=color,
                            linewidth=1,
                            label=branch if window_index == 0 else None,
                        )
                residual.plot(
                    x[mask],
                    np.asarray(curve["residual"])[mask],
                    ".",
                    color=COLORS["accent"],
                    markersize=3,
                )
        if curve is None:
            residual.text(
                0.5,
                0.5,
                "No converged feasible fit — residual unavailable",
                ha="center",
                transform=residual.transAxes,
            )
        residual.axhline(0, color=COLORS["muted"], linewidth=0.7)
        spectrum.set(
            title=f"{model['model_id']} ({model['status']}) | {source['voltage']:g} V",
            ylabel="Counts",
        )
        spectrum.legend(fontsize=8, loc="best", ncol=3)
        residual.set(xlabel="Raman shift (cm⁻¹)", ylabel="Raw − fit\n(counts)")
        self.spectrum_canvas.draw_idle()

    def _draw_trends(self) -> None:
        model = self._selected_model()
        if model is None:
            return
        self.trend_figure.clear()
        axes = self.trend_figure.subplots(2, 2)
        records = sorted(model["records"], key=lambda record: record["voltage"])
        if not records:
            for axis in axes.flat:
                axis.axis("off")
            axes[0, 0].text(0, 0.5, "No converged feasible fit; voltage trends unavailable.")
        else:
            voltage = [record["voltage"] for record in records]
            for branch_index, (branch, color) in enumerate(
                (branch, _BRANCH_COLORS[index % len(_BRANCH_COLORS)])
                for index, branch in enumerate(self.payload.get("component_labels", _BRANCHES))
            ):
                for axis, key, ylabel in (
                    (axes[0, 0], "centers_cm1", "Center (cm⁻¹)"),
                    (axes[0, 1], "areas", "Full-line area\n(counts·cm⁻¹)"),
                    (axes[1, 0], "fwhm_cm1", "Voigt FWHM (cm⁻¹)"),
                ):
                    axis.plot(
                        voltage,
                        [record[key][branch_index] for record in records],
                        "o",
                        color=color,
                        label=branch,
                    )
                    axis.set(xlabel="Applied voltage (V)", ylabel=ylabel)
            axes[0, 0].legend(fontsize=8)
            axes[1, 1].plot(
                voltage,
                [
                    np.nan
                    if record["upper_to_lower_area_ratio"] is None
                    else record["upper_to_lower_area_ratio"]
                    for record in records
                ],
                "o",
                color=COLORS["accent"],
            )
            axes[1, 1].set(
                xlabel="Applied voltage (V)", ylabel="Upper / lower CC\nfull-line area"
            )
        self.trend_figure.suptitle(
            f"{model['model_id']} | {model['status']}\n"
            "Descriptive fitted trends; identification withheld",
            fontsize=10,
        )
        self.trend_canvas.draw_idle()

    def _draw_profile(self) -> None:
        if self.payload is None:
            return
        profile = self.payload["profile"]
        self.profile_status_var.set(
            f"{profile['status']} | g: {profile['g_identification']}\n"
            f"Flags: {', '.join(profile['flags']) or 'none'}\n"
            f"{profile['reference_interpretation']}\n"
            "No physical confidence interval; identification withheld."
        )
        self.profile_figure.clear()
        axis = self.profile_figure.subplots()
        if profile["g_grid"] and profile["log_kappa_grid"]:
            g = np.asarray(profile["g_grid"])
            log_kappa = np.asarray(profile["log_kappa_grid"])
            delta = np.asarray(profile["delta_chi2"], dtype=float)
            valid = np.asarray(profile["success"], dtype=bool) & np.isfinite(delta)
            gg, kk = np.meshgrid(g, log_kappa, indexing="ij")
            if np.any(valid):
                mesh = axis.pcolormesh(
                    g,
                    log_kappa,
                    np.ma.masked_where(~valid, delta).T,
                    shading="nearest",
                    cmap="viridis",
                )
                self.profile_figure.colorbar(
                    mesh,
                    ax=axis,
                    label="Conditional Δχ² relative to found F-dark optimum",
                )
                accepted = valid & (delta <= profile["reference_delta_chi2"])
                axis.scatter(
                    gg[accepted],
                    kk[accepted],
                    marker="o",
                    facecolors="none",
                    edgecolors="white",
                    label="Within declared nominal Δχ²",
                )
            if np.any(~valid):
                axis.scatter(
                    gg[~valid],
                    kk[~valid],
                    marker="x",
                    color=COLORS["danger"],
                    label="Failed/unavailable node",
                )
            axis.legend(fontsize=8)
            axis.set(
                xlabel="g (cm⁻¹)",
                ylabel="log(kappa)",
                title="Declared profile grid (not calibrated coverage)",
            )
        else:
            axis.axis("off")
            axis.text(
                0.5,
                0.5,
                f"{profile['status']}\ng remains {profile['g_identification']}; "
                "no profile interval reported.",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        self.profile_canvas.draw_idle()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if MATPLOTLIB_LOCK.acquire(blocking=False):
            try:
                for figure in (
                    self.spectrum_figure,
                    self.trend_figure,
                    self.profile_figure,
                ):
                    figure.clear()
            finally:
                MATPLOTLIB_LOCK.release()
        for canvas in (self.spectrum_canvas, self.trend_canvas, self.profile_canvas):
            canvas.cancel_pending()
