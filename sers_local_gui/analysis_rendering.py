"""Pure Matplotlib rendering for staged desktop analysis evidence."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from matplotlib.figure import Figure
import numpy as np

from sers_core.display_formatting import format_measurement
from sers_core.plotting import (
    _result_intensity_units,
    component_curve,
    component_style,
    intensity_axis_label,
    representative_fit,
)
from sers_core.rejection_catalog import describe_rejection
from sers_core.workspace_ux import display_intensity_unit, result_intensity_unit
from sers_core.types import (
    MANDATORY_GALLERY_FIGURE_NAMES,
    OPTIONAL_GALLERY_FIGURE_NAMES,
    AnalysisPlanDraft,
    AnalysisResult,
    ComponentRecommendation,
    RegionAnalysisResult,
)

from .frames import COLORS

ViewMode = Literal["empty", "discovered", "selected", "assessed", "final"]
EvidenceBasis = Literal["working", "raw"]
PRESENTATION_SECTION_KEYS = (
    "workflow-status",
    "voltage-matrix-qc",
    "global-model-evidence",
    "spot-slope-summary",
    "aggregate-slope-summary",
)
PRESENTATION_FIGURE_NAMES = (
    *MANDATORY_GALLERY_FIGURE_NAMES,
    *OPTIONAL_GALLERY_FIGURE_NAMES,
)
EMPTY_TITLE = "Your analysis evidence will appear here"
EMPTY_ACTION = "Choose a spectra folder, then use 1  Discover spectra."
EMPTY_FLOW = "Spectra → candidates → regions → models → fit"


def _finite_number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None

@dataclass(frozen=True, slots=True)
class PresentationItem:
    key: str
    label: str
    status: str
    summary: str
    diagnostics: tuple[str, ...] = ()
    values: tuple[tuple[str, str | int | float | bool | None], ...] = ()


@dataclass(frozen=True, slots=True)
class PresentationSection:
    key: str
    label: str
    items: tuple[PresentationItem, ...]


@dataclass(frozen=True, slots=True)
class RegionPresentation:
    region_id: str
    decision_status: str
    operation_status: str
    decision_summary: str
    assessment_axis_max: float
    exclusion_count: int
    assessment_input_sha256: str | None
    matrix_refs: tuple[tuple[str, str | None], ...]
    figure_keys: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class GlobalPresentationPayload:
    stage: str
    generation: int
    operation_status: str
    status_label: str
    status_summary: str
    sections: tuple[PresentationSection, ...]
    regions: tuple[RegionPresentation, ...]
    figure_names: tuple[str, ...]
    joint_figure_keys: tuple[tuple[str, str], ...] = ()

    @property
    def figure_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(key for region in self.regions for key in region.figure_keys) + self.joint_figure_keys


_STATUS_LABELS = {
    "ready": "Ready",
    "peak_selection_required": "Peak selection required",
    "unsupported_selection": "Unsupported peak selection",
    "running": "Assessment running",
    "failed": "Assessment failed",
    "cancelled": "Assessment cancelled",
    "stale_discarded": "Stale assessment discarded",
    "recommended": "Model recommended",
    "ambiguous": "Analyst review required",
    "fit_failed": "피팅 실패",
    "review_required_no_finite_aicc": "AICc 확인 필요",
}


def _choice_id(assessment: object) -> str:
    choice = getattr(assessment, "choice")
    return f"{choice.family}_{choice.component_count}"


def _recommendations(result: AnalysisResult) -> tuple[ComponentRecommendation, ...]:
    if result.draft is not None:
        return tuple(result.draft.recommendations)
    return tuple(region.recommendation for region in result.region_results)


def _workflow_item(
    stage: str,
    generation: int,
    operation_status: str,
    recommendations: Sequence[ComponentRecommendation],
) -> PresentationItem:
    decision_statuses = tuple(item.status for item in recommendations)
    diagnostics = tuple(
        f"{item.region_id}: {item.rationale.strip()}" for item in recommendations
    )
    return PresentationItem(
        key="workflow",
        label=_STATUS_LABELS.get(operation_status, operation_status.replace("_", " ").title()),
        status=operation_status,
        summary=f"Stage {stage}; generation {generation}; {len(recommendations)} region decision(s).",
        diagnostics=diagnostics,
        values=(("generation", generation), ("decision_statuses", ",".join(decision_statuses))),
    )


def _matrix_items(region: RegionAnalysisResult) -> tuple[PresentationItem, ...]:
    items: list[PresentationItem] = []
    for matrix in region.voltage_matrices:
        statuses = tuple(cell.status for cell in matrix.qc_cells)
        counts = {status: statuses.count(status) for status in sorted(set(statuses))}
        diagnostics = tuple(
            f"{error.record_id}/{error.field}: {error.reason}" for error in matrix.input_errors
        ) + tuple(
            f"excluded {item.reference_id}: {item.reason}" for item in matrix.exclusions
        )
        items.append(
            PresentationItem(
                key=matrix.matrix_id,
                label=f"Voltage matrix {matrix.canonical_parent}",
                status=matrix.status,
                summary=(
                    f"{len(matrix.rows)} row(s), {len(matrix.qc_cells)} QC cell(s), "
                    f"{len(matrix.exclusions)} exclusion(s)."
                ),
                diagnostics=diagnostics,
                values=(
                    ("row_count", len(matrix.rows)),
                    ("exclusion_count", len(matrix.exclusions)),
                    ("observed_count", counts.get("observed", 0)),
                    ("duplicate_count", counts.get("duplicate_replicate", 0)),
                    ("missing_count", counts.get("missing_expected_voltage", 0)),
                    ("input_error_count", len(matrix.input_errors)),
                ),
            )
        )
    return tuple(items)


def _evidence_items(
    recommendation: ComponentRecommendation,
) -> tuple[PresentationItem, ...]:
    raw_aicc = tuple(_finite_number(item.aicc) for item in recommendation.assessments)
    best_aicc = min((value for value in raw_aicc if value is not None), default=0.0)
    items: list[PresentationItem] = []
    for index, (item, aicc) in enumerate(
        zip(recommendation.assessments, raw_aicc), start=1
    ):
        aicc_available = aicc is not None
        delta_aicc = max(0.0, aicc - best_aicc) if aicc is not None else 0.35
        aicc_detail = _aicc_unavailable_detail(item)
        criterion = (
            f"ΔAICc={delta_aicc:.2f}"
            if aicc_available
            else f"AICc unavailable{aicc_detail}"
        )
        bic = "BIC unavailable" if item.bic is None else f"BIC={item.bic:.2f}"
        adequacy = (
            "χ²ν unavailable"
            if item.reduced_chi2 is None
            else f"χ²ν={item.reduced_chi2:.2f}"
        )
        items.append(PresentationItem(
            key=f"{recommendation.region_id}/{_choice_id(item)}",
            label=(
                f"{item.choice.family.replace('_', ' ')} / "
                + (
                    "single peak"
                    if item.choice.component_count == 1
                    else f"multi-peak ({item.choice.component_count} components)"
                )
            ),
            status=(
                "recommended"
                if item.choice == recommendation.recommendation
                else "fitted_warning"
                if item.fit_status == "fit_success" and item.warning_codes
                else "fitted"
                if item.fit_status == "fit_success"
                else "fit_failed"
            ),
            summary=f"{criterion} · {bic} · {adequacy}",
            diagnostics=tuple(
                describe_rejection(code).label_ko
                for code in item.warning_codes
            ),
            values=(
                ("rank", index),
                ("fitted", item.fit_status == "fit_success"),
                ("aicc", aicc),
                ("aicc_available", aicc_available),
                ("delta_aicc", delta_aicc),
                ("bic", _finite_number(item.bic)),
                ("chi2", _finite_number(item.chi2)),
                ("reduced_chi2", _finite_number(item.reduced_chi2)),
                ("covariance_available", any(p.center_covariance is not None for p in item.matrix_fit_provenance)),
            ),
        ))
    return tuple(items)


def _aicc_unavailable_detail(assessment: object) -> str:
    reasons = tuple(getattr(assessment, "warning_codes", ()))
    n_points = getattr(assessment, "n_points", None)
    n_parameters = getattr(assessment, "n_parameters", None)
    if (
        "aicc_undefined" not in reasons
        or not isinstance(n_points, int)
        or not isinstance(n_parameters, int)
        or n_points > n_parameters + 1
    ):
        return ""
    return (
        " (too few ROI points: "
        f"{n_points} used; need at least {n_parameters + 2})"
    )


def _assessment_summary(recommendation: ComponentRecommendation) -> str:
    choice = recommendation.recommendation
    if recommendation.status == "fit_failed":
        return "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요."
    if recommendation.status == "review_required_no_finite_aicc":
        return "피팅 해는 있지만 유한한 AICc가 없습니다. 피팅된 모델을 검토하고 선택하세요."
    if recommendation.status == "no_eligible_model":  # archived v1 evidence only
        if not recommendation.assessments and recommendation.rationale:
            return f"No eligible model · {recommendation.rationale}"
        point_limited_aicc = tuple(
            assessment
            for assessment in recommendation.assessments
            if "aicc_undefined" in assessment.rejection_reasons
            and assessment.n_points <= assessment.n_parameters + 1
        )
        if point_limited_aicc and len(point_limited_aicc) == len(
            recommendation.assessments
        ):
            used = sorted({assessment.n_points for assessment in point_limited_aicc})
            required = sorted(
                {assessment.n_parameters + 2 for assessment in point_limited_aicc}
            )
            used_text = str(used[0]) if len(used) == 1 else f"{used[0]} to {used[-1]}"
            required_text = (
                str(required[0])
                if len(required) == 1
                else f"{required[0]} to {required[-1]}"
            )
            subject = "the region has" if len(used) == 1 else "the models used"
            return (
                "No eligible model · AICc is unavailable because "
                f"{subject} {used_text} valid ROI points; these models need at "
                f"least {required_text}. Widen the region and assess again."
            )
        codes = tuple(
            dict.fromkeys(
                reason
                for assessment in recommendation.assessments
                for reason in assessment.rejection_reasons
            )
        )
        infos = tuple(describe_rejection(code) for code in codes)
        if infos and all(info.category != "unknown" for info in infos):
            reason_text = "; ".join(
                f"{info.label_ko} [{info.code}]" for info in infos
            )
            actions = tuple(dict.fromkeys(info.suggested_action_ko for info in infos))
            return f"No eligible model · {reason_text}. {' '.join(actions)}"
        reasons = sorted({code.replace("_", " ") for code in codes})
        reason_text = "; ".join(reasons) if reasons else "fit diagnostics unavailable"
        return f"No eligible model · {reason_text}. Revise regions and assess again."
    if choice is None:
        return "Multiple models are eligible; analyst review is required."
    peak_class = (
        "single peak"
        if choice.component_count == 1
        else f"multi-peak suspected ({choice.component_count} components)"
    )
    choice_text = f"{choice.family.replace('_', ' ')} / {peak_class}"
    assessment = next(item for item in recommendation.assessments if item.choice == choice)
    adequacy = (
        "χ² unavailable"
        if assessment.reduced_chi2 is None or assessment.chi2_p_value is None
        else f"χ²ν {assessment.reduced_chi2:.2f}, p {assessment.chi2_p_value:.3f}"
    )
    rationale = recommendation.rationale.strip().rstrip(".")
    warnings = ", ".join(
        describe_rejection(code).label_ko for code in recommendation.warning_codes
    )
    warning_text = f" 경고: {warnings}." if warnings else ""
    return f"{rationale}. {choice_text}: {adequacy}.{warning_text}"


def _assessment_axis_max(recommendation: ComponentRecommendation) -> float:
    return max(
        5.5,
        max(
            (
                float(dict(item.values)["delta_aicc"])
                for item in _evidence_items(recommendation)
            ),
            default=0.0,
        )
        * 2.3,
    )


def _format_metric(value: float | None, uncertainty: float | None = None) -> str:
    return format_measurement(value, uncertainty)[0]


def _spot_items(region: RegionAnalysisResult) -> tuple[PresentationItem, ...]:
    return tuple(
        PresentationItem(
            key="/".join((slope.region_id, slope.candidate_id, slope.spot_id)),
            label=f"Spot {slope.spot_id}; {slope.candidate_id}",
            status=slope.status,
            summary=(
                f"{slope.voltage_count} voltage(s); slope {_format_metric(slope.slope, slope.standard_error)} cm⁻¹/V; "
                f"95% interval {_format_interval(slope.interval_95, slope.standard_error)}."
            ),
            diagnostics=(() if slope.uncertainty_unavailable_reason is None else (slope.uncertainty_unavailable_reason,)),
            values=(
                ("voltage_count", slope.voltage_count),
                ("slope", slope.slope),
                ("standard_error", slope.standard_error),
                ("interval_available", slope.interval_95 is not None),
                ("covariance_available", slope.method == "correlated_gls"),
            ),
        )
        for slope in region.spot_slopes
    )


def _aggregate_items(region: RegionAnalysisResult) -> tuple[PresentationItem, ...]:
    return tuple(
        PresentationItem(
            key="/".join((slope.region_id, slope.candidate_id, slope.component_id)),
            label=f"Mean spot slope; {slope.candidate_id}",
            status=slope.status,
            summary=(
                f"{slope.valid_spot_count}/{slope.total_spot_count} valid spot(s); "
                f"mean {_format_metric(slope.mean_slope, slope.standard_error)} cm⁻¹/V; "
                f"95% interval {_format_interval(slope.interval_95, slope.standard_error)}."
            ),
            diagnostics=(() if slope.uncertainty_unavailable_reason is None else (slope.uncertainty_unavailable_reason,)),
            values=(
                ("valid_spot_count", slope.valid_spot_count),
                ("total_spot_count", slope.total_spot_count),
                ("mean_slope", slope.mean_slope),
                ("standard_error", slope.standard_error),
                ("interval_available", slope.interval_95 is not None),
            ),
        )
        for slope in region.aggregate_slopes
    )


def _format_interval(
    value: tuple[float, float] | None, uncertainty: float | None = None,
) -> str:
    if value is None:
        return "unavailable"
    precision_error = uncertainty if uncertainty is not None else (value[1] - value[0]) / 2
    lower = format_measurement(value[0], precision_error)[0]
    upper = format_measurement(value[1], precision_error)[0]
    return f"[{lower}, {upper}]"


def build_global_presentation_payload(
    result: AnalysisResult,
    *,
    generation: int = 0,
) -> GlobalPresentationPayload:
    if generation < 0:
        raise ValueError("generation cannot be negative")
    recommendations = _recommendations(result)
    stage = result.plan.lifecycle if result.plan is not None else result.draft.lifecycle
    operation_status = next(
        (item.assessment_operation for item in recommendations if item.assessment_operation != "ready"),
        "ready",
    )
    region_results = tuple(result.region_results)
    selected_region_ids = (
        tuple(region.region.region_id for region in region_results)
        if region_results
        else tuple(region.region_id for region in result.draft.selected_regions)
    )
    recommendation_by_region = {item.region_id: item for item in recommendations}
    result_by_region = {item.region.region_id: item for item in region_results}
    if result.gallery_result is not None:
        rendered_keys = tuple(
            (item.region_id, item.figure_name)
            for item in result.gallery_result.ordered_manifest
            if item.rendered
            and (item.region_id, item.figure_name) in result.gallery_result.figures
        )
        figure_names = tuple(dict.fromkeys(name for _, name in rendered_keys))
    else:
        figure_names = ()
        rendered_keys = ()
    regions = tuple(
        RegionPresentation(
            region_id=region_id,
            decision_status=recommendation_by_region[region_id].status,
            operation_status=recommendation_by_region[region_id].assessment_operation,
            decision_summary=_assessment_summary(recommendation_by_region[region_id]),
            assessment_axis_max=_assessment_axis_max(recommendation_by_region[region_id]),
            exclusion_count=sum(
                len(matrix.exclusions)
                for matrix in (
                    result_by_region[region_id].voltage_matrices
                    if region_id in result_by_region else ()
                )
            ),
            assessment_input_sha256=recommendation_by_region[region_id].assessment_input_sha256,
            matrix_refs=tuple(
                (matrix.matrix_id, matrix.matrix_input_sha256)
                for matrix in (
                    result_by_region[region_id].voltage_matrices
                    if region_id in result_by_region else ()
                )
            ),
            figure_keys=tuple(key for key in rendered_keys if key[0] == region_id),
        )
        for region_id in selected_region_ids
    )
    matrix_items = tuple(item for region in region_results for item in _matrix_items(region))
    evidence_items = tuple(item for recommendation in recommendations for item in _evidence_items(recommendation))
    spot_items = tuple(item for region in region_results for item in _spot_items(region))
    aggregate_items = tuple(item for region in region_results for item in _aggregate_items(region))
    sections = (
        PresentationSection("workflow-status", "Workflow status", (_workflow_item(stage, generation, operation_status, recommendations),)),
        PresentationSection("voltage-matrix-qc", "Voltage matrix quality control", matrix_items),
        PresentationSection("global-model-evidence", "Pooled global model evidence", evidence_items),
        PresentationSection("spot-slope-summary", "Spot slope summaries", spot_items),
        PresentationSection("aggregate-slope-summary", "Aggregate mean slope summaries", aggregate_items),
    )
    decision_status = recommendations[0].status if len(recommendations) == 1 else operation_status
    status_summary = (
        _assessment_summary(recommendations[0])
        if len(recommendations) == 1
        else _STATUS_LABELS.get(decision_status, decision_status.replace("_", " ").title())
    )
    return GlobalPresentationPayload(
        stage=stage,
        generation=generation,
        operation_status=operation_status,
        status_label=_STATUS_LABELS.get(operation_status, operation_status.replace("_", " ").title()),
        status_summary=status_summary,
        sections=sections,
        regions=regions,
        figure_names=figure_names,
        joint_figure_keys=tuple(
            key for key in rendered_keys
            if key[0] == "all-regions"
            and key[1] in {"joint-component-overlay", "joint-center-voltage"}
        ),
    )


@dataclass(frozen=True, slots=True)
class AnalysisView:
    mode: ViewMode
    title: str
    summary: str
    evidence_basis: EvidenceBasis | None = None
    baseline_sensitive_count: int = 0
    nonconverged_count: int = 0
    presentation: GlobalPresentationPayload | None = None

    @property
    def basis(self) -> EvidenceBasis | None:
        """Short alias for the source selected in discovery evidence."""
        return self.evidence_basis

def voltage_independent_summary(result: AnalysisResult) -> str:
    regions = result.voltage_independent_results
    independent_ids = {item.region.region_id for item in regions if item.records}
    other_regions = tuple(
        item.region_id for item in result.draft.selected_regions
        if item.region_id not in independent_ids
    ) if result.draft is not None else ()
    if result.voltage_independent_finalized:
        status = "Final voltage-independent diagnostic analysis complete for the fitted independent regions only. "
    elif independent_ids:
        status = "Run final analysis to finalize the completed independent diagnostic results. "
    else:
        status = "No completed native fits; independent final analysis remains unavailable. "
    return (
        status
        + "Voltage-independent native fits — not a joint/global fit. "
        "Global rejection and review-required flags are retained; reports can be exported.\n"
        + (
            f"Other global regions remain unresolved / not finalized: {', '.join(other_regions)}.\n"
            if other_regions else ""
        )
        + "\n".join(
            f"{item.region.region_id}: "
            + ("finalized diagnostic fits; " if result.voltage_independent_finalized and item.records else "")
            + f"{len(item.records)} spectra; "
            f"{len(item.record_errors)} record errors. Global rejection: "
            f"{', '.join(item.global_rejection_reasons)}. "
            f"Assessment SHA256: {item.global_assessment_input_sha256}"
            for item in regions
        )
    )


def render_voltage_independent(
    figure: Figure, result: AnalysisResult, region_id: str | None = None,
    record_index: int = 0, model_key: str | None = None, metric: str = "Fit",
) -> AnalysisView:
    """Inspect native independent fits without passing them to global covariance views."""
    region = next(
        (item for item in result.voltage_independent_results if item.region.region_id == region_id),
        result.voltage_independent_results[0],
    )
    summary = voltage_independent_summary(result)
    mode: ViewMode = "final" if result.voltage_independent_finalized and region.records else "assessed"
    title = (
        "Final voltage-independent analysis · diagnostic results"
        if mode == "final"
        else "Voltage-independent assessment · global model rejected"
    )
    axis = figure.subplots()
    if not region.records:
        axis.axis("off")
        axis.text(0.02, 0.95, "\n".join(f"{key}: {error}" for key, error in region.record_errors),
                  va="top", wrap=True, transform=axis.transAxes)
        return AnalysisView(mode, title, summary)
    record = region.records[min(max(record_index, 0), len(region.records) - 1)]
    fit = next((item for item in record.fits if item.key == model_key), record.fits[0])
    units = _result_intensity_units(result) or "units unknown"
    if metric == "Fit":
        axis.plot(fit.x, fit.raw_y, color="black", linewidth=1, label="Native observations")
        axis.plot(fit.x, fit.fitted_y, label="Independent total fit")
        axis.plot(fit.x, fit.baseline, linestyle="--", label="Simultaneous background")
        for index, component in enumerate(fit.components):
            label = fit.component_labels[index] if index < len(fit.component_labels) else f"Untracked component {index + 1}"
            axis.plot(fit.x, fit.baseline + component, linewidth=1, label=label)
        axis.set_xlabel("Raman shift (cm⁻¹)")
        axis.set_ylabel(f"Intensity ({units})")
        axis.set_title(f"{record.spot} · {record.voltage_label or f'{record.voltage:g} V'} · {fit.key}", fontsize=9)
        axis.legend(fontsize=7)
    else:
        attribute, ylabel = {
            "Center": ("centers_cm1", "Center (cm⁻¹)"),
            "Area": ("component_areas", f"Component area ({units} × cm⁻¹)"),
            "FWHM": ("fwhm_cm1", "FWHM (cm⁻¹)"),
        }[metric]
        # Points deliberately remain unjoined: even matching labels cannot bridge
        # a missing/ambiguous spectrum or a count transition.
        labels_seen: set[str] = set()
        for item in region.records:
            if item.spot != record.spot or item.metal != record.metal or not item.is_voltage_applied:
                continue
            candidate = next((entry for entry in item.fits if entry.key == fit.key), None)
            if candidate is None:
                continue
            for index, value in enumerate(getattr(candidate, attribute)):
                label = candidate.component_labels[index] if index < len(candidate.component_labels) else ""
                tracked = bool(label) and candidate.success and candidate.component_identity_status in {
                    "tracked_post_fit", "effective_envelope",
                }
                label = label if tracked else "Unidentified / review only"
                axis.scatter(item.voltage, value, marker="o" if tracked else "x",
                             label=label if label not in labels_seen else None,
                             color=f"C{index % 10}" if tracked else "gray")
                labels_seen.add(label)
        axis.set_xlabel("Applied voltage (V)")
        axis.set_ylabel(ylabel)
        axis.set_title(f"{record.spot} · {fit.key} · independent points, no global GLS", fontsize=9)
        if labels_seen:
            axis.legend(fontsize=7)
    summary += (
        f"\nSelected spectrum: {record.filepath}; {record.status}; "
        f"model {fit.key}; flags: {', '.join(fit.flags) or 'none'}; "
        f"identity: {fit.component_identity_status}. {fit.component_identity_note}"
    )
    figure.tight_layout(pad=1.2)
    return AnalysisView(mode, title, summary)


def render_empty(figure: Figure) -> AnalysisView:
    figure.subplots_adjust(left=0.04, right=0.98, bottom=0.06, top=0.98)
    axis = figure.add_subplot(111)
    axis.set_axis_off()
    x = np.linspace(0.08, 0.92, 160)
    trace = 0.45 + 0.04 * np.sin(x * 34.0) + 0.16 * np.exp(
        -0.5 * ((x - 0.38) / 0.025) ** 2
    ) + 0.24 * np.exp(-0.5 * ((x - 0.68) / 0.035) ** 2)
    for y, text, color, size, weight, family in (
        (0.70, EMPTY_TITLE, COLORS["ink"], 14, "bold", "sans-serif"),
        (0.53, EMPTY_ACTION, COLORS["muted"], 10, "normal", "sans-serif"),
        (0.36, EMPTY_FLOW, COLORS["accent_dark"], 9, "normal", "monospace"),
    ):
        axis.text(
            0.5, y, text, transform=axis.transAxes, ha="center", color=color,
            fontsize=size, fontweight=weight, family=family,
        )
    axis.plot(x, trace, color=COLORS["accent_soft"], linewidth=2.0)
    return AnalysisView(
        "empty", "Analysis canvas", "Choose a spectra folder, then discover candidate regions."
    )

def render_spectra(
    figure: Figure,
    result: AnalysisResult,
    draft: AnalysisPlanDraft,
    selected_candidate_ids: Collection[str],
    merged_candidate_groups: Sequence[Sequence[str]],
    evidence_basis: EvidenceBasis = "working",
) -> AnalysisView:
    """Draw working evidence stacked; raw evidence retains its recorded scale."""
    axis = figure.add_subplot(111)
    all_traces = _discovery_traces(result, evidence_basis)
    traces = all_traces[:8]
    for index, (record_id, x, y) in enumerate(traces):
        if evidence_basis == "working":
            span = float(np.ptp(y))
            displayed_y = (
                (y - float(np.min(y))) / span + index * 0.08
                if span > 0.0
                else np.full_like(y, index * 0.08)
            )
        else:
            displayed_y = y
        axis.plot(
            x, displayed_y, color=COLORS["accent_dark"],
            alpha=max(0.32, 0.82 - index * 0.06), linewidth=1.0,
            label=Path(record_id).name,
        )
    candidates = () if draft.candidates is None else draft.candidates.candidates
    merged_ids = {candidate_id for group in merged_candidate_groups for candidate_id in group}
    for ordinal, candidate in enumerate(candidates, start=1):
        included = candidate.candidate_id in selected_candidate_ids
        emphasized = included or candidate.candidate_id in merged_ids
        color = COLORS["accent"] if emphasized else COLORS["signal"]
        axis.axvline(
            candidate.center_cm1, color=color, linewidth=2.0 if emphasized else 1.2,
            linestyle="-" if emphasized else "--", label=candidate.candidate_id,
        )
        axis.text(
            candidate.center_cm1, 1.02, f"P{ordinal}",
            transform=axis.get_xaxis_transform(), rotation=90, va="bottom",
            ha="center", color=color, fontsize=7,
        )
    candidate_ordinals = {
        candidate.candidate_id: ordinal
        for ordinal, candidate in enumerate(candidates, start=1)
    }
    candidate_centers = {
        candidate.candidate_id: float(candidate.center_cm1)
        for candidate in candidates
    }
    half_width = draft.acquisition_profile.region_search.suggested_region_width_cm1 / 2.0
    for group_index, group in enumerate(merged_candidate_groups, start=1):
        centers = [
            candidate_centers[candidate_id]
            for candidate_id in group
            if candidate_id in candidate_centers
        ]
        if len(centers) < 2:
            continue
        low, high = min(centers) - half_width, max(centers) + half_width
        axis.axvspan(low, high, color=COLORS["signal"], alpha=0.18)
        members = " + ".join(
            f"P{candidate_ordinals[candidate_id]}"
            for candidate_id in group
            if candidate_id in candidate_ordinals
        )
        axis.text(
            (low + high) / 2.0,
            0.90 - (group_index - 1) * 0.07,
            f"multi-peak group M{group_index}: {members}",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            color=COLORS["accent_dark"],
            fontsize=8,
            fontweight="bold",
        )
    for region in draft.selected_regions:
        axis.axvspan(*region.bounds_cm1, color=COLORS["accent_soft"], alpha=0.45)
        if len(region.candidate_ids) > 1:
            members = " + ".join(
                f"P{candidate_ordinals.get(candidate_id, '?')}"
                for candidate_id in region.candidate_ids
            )
            axis.text(
                sum(region.bounds_cm1) / 2.0,
                0.83,
                f"{region.region_id}: {members}",
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                color=COLORS["accent_dark"],
                fontsize=8,
                fontweight="bold",
            )
    raw_units = display_intensity_unit(result_intensity_unit(
        result.raw_records, (record_id for record_id, _x, _y in traces),
    ))
    _style_spectra_axis(axis, evidence_basis, raw_units)
    figure.subplots_adjust(left=0.13, right=0.98, bottom=0.24, top=0.88)
    mode: ViewMode = "selected" if draft.lifecycle == "regions_selected" else "discovered"
    sensitive, nonconverged = _discovery_cautions(draft, candidates)
    summary = _discovery_summary(
        result, draft, evidence_basis, len(candidates), len(selected_candidate_ids),
        traces, all_traces,
        sensitive, nonconverged,
    )
    if merged_candidate_groups:
        summary += f" · Pending multi-peak groups: {len(merged_candidate_groups)}."
    return AnalysisView(
        mode, "Selected analysis regions" if mode == "selected" else "Candidate discovery",
        summary, evidence_basis, sensitive, nonconverged,
    )


def _discovery_traces(
    result: AnalysisResult,
    basis: EvidenceBasis,
) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    payload = result.diagnostics.get("discovery_plot_evidence")
    if payload is None:
        records = result.records if basis == "working" else result.raw_records
        return tuple(
            (
                record.filepath,
                np.asarray(record.wavenumbers, dtype=float),
                np.asarray(record.intensities, dtype=float),
            )
            for record in records
        )

    evidence = tuple(
        (
            str(item["record_id"]),
            np.asarray(item["x"], dtype=float),
            np.asarray(item["corrected"], dtype=float),
        )
        for item in payload
    )
    if basis == "working":
        return evidence

    raw_by_id = {record.filepath: record for record in result.raw_records}
    raw_traces: list[tuple[str, np.ndarray, np.ndarray]] = []
    for record_id, _x, _corrected in evidence:
        raw = raw_by_id[record_id]
        raw_traces.append(
            (
                record_id,
                np.asarray(raw.wavenumbers, dtype=float),
                np.asarray(raw.intensities, dtype=float),
            )
        )
    return tuple(raw_traces)


def _discovery_summary(
    result: AnalysisResult,
    draft: AnalysisPlanDraft,
    basis: EvidenceBasis,
    candidate_count: int,
    included_count: int,
    displayed_traces: Sequence[tuple[str, np.ndarray, np.ndarray]],
    all_traces: Sequence[tuple[str, np.ndarray, np.ndarray]],
    sensitive_count: int,
    nonconverged_count: int,
) -> str:
    candidates = "candidate" if candidate_count == 1 else "candidates"
    regions = "region" if len(draft.selected_regions) == 1 else "regions"
    inventory = (
        f"{len(result.records)} spectra · {candidate_count} {candidates} · "
        f"{included_count} included · {len(draft.selected_regions)} {regions}"
    )
    method = draft.acquisition_profile.discovery.baseline.method
    if basis == "raw":
        explanation = (
            "RAW: original intensities at their recorded scale; no spike removal, endpoint leveling, normalization, or baseline correction. "
            "Markers retain candidates found from WORKING evidence."
        )
    else:
        provenance = _discovery_preprocessing(
            _mapping(draft.preprocessing_provenance),
            tuple(record_id for record_id, _x, _y in displayed_traces),
        )
        explanation = (
            f"WORKING: {_working_preprocessing(provenance)}; local {method} correction; "
            f"first-difference MAD; detection-only smoothing "
            f"({_smoothing_policy(draft)}); prominence >= "
            f"{draft.acquisition_profile.discovery.minimum_prominence_noise_ratio:g}x sigma."
        )
    caution = _caution(
        sensitive_count, candidate_count, nonconverged_count,
        len(draft.candidates.record_ids) if draft.candidates is not None else len(result.records),
        method,
    )
    lines = (inventory, explanation)
    if len(displayed_traces) < len(all_traces):
        omitted = ", ".join(
            Path(record_id).name for record_id, _x, _y in all_traces[8:]
        )
        lines = (
            *lines,
            f"Showing {len(displayed_traces)} of {len(all_traces)} spectra. "
            f"Omitted from canvas: {omitted}.",
        )
    return "\n".join((*lines, caution) if caution else lines)

def _mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, tuple) and all(
        isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
        for item in value
    ):
        return dict(value)
    return {}

def _discovery_preprocessing(
    provenance: Mapping[str, object], record_ids: Collection[str],
) -> Mapping[str, object]:
    if "discovery_execution" not in provenance:
        return provenance
    execution = _mapping(provenance.get("discovery_execution"))
    primary_records = execution.get("primary_records", ())
    records = (
        [_mapping(record) for record in primary_records]
        if isinstance(primary_records, (tuple, list)) else []
    )
    expected_ids = set(record_ids)
    matching = [record for record in records if record.get("record_id") in expected_ids]
    complete = (
        bool(expected_ids)
        and len(matching) == len(expected_ids)
        and {record.get("record_id") for record in matching} == expected_ids
    )
    normalization = execution.get("normalization")
    if normalization not in ("none", "minmax", "background_match"):
        kinds = {
            "none": "none",
            "none_native_intensity": "none",
            "minmax_full_raw_wavenumber_range": "minmax",
            "minmax_full_wavenumber_range_before_analysis_crop": "minmax",
            "background_match_major_peak_excluded_safe": "background_match",
        }
        modes = [
            kinds.get(str(_mapping(record.get("normalization")).get("kind")))
            for record in matching
        ]
        normalization = modes[0] if complete and len(set(modes)) == 1 else None
    despike: Mapping[str, object] = {}
    if not records or complete and all("despike" not in record for record in matching):
        despike = _mapping(provenance.get("despike"))
    elif complete:
        enabled = [_mapping(record.get("despike")).get("enabled") for record in matching]
        if all(isinstance(value, bool) for value in enabled) and len(set(enabled)) == 1:
            despike = {"enabled": enabled[0]}
    leveling: Mapping[str, object] = {}
    if not records or complete and all("endpoint_leveling" not in record for record in matching):
        leveling = _mapping(provenance.get("endpoint_leveling"))
    elif complete:
        enabled = [_mapping(record.get("endpoint_leveling")).get("enabled") for record in matching]
        if all(isinstance(value, bool) for value in enabled) and len(set(enabled)) == 1:
            leveling = {"enabled": enabled[0]}
    return {"normalization": normalization, "despike": despike, "endpoint_leveling": leveling}


def _working_preprocessing(provenance: Mapping[str, object]) -> str:
    despike = _mapping(provenance.get("despike"))
    leveling = _mapping(provenance.get("endpoint_leveling"))
    normalization = provenance.get("normalization")
    if not provenance:
        return "working-processing provenance unavailable"
    despike_enabled = despike.get("enabled")
    despike_text = (
        "despiked" if despike_enabled is True
        else "not despiked" if despike_enabled is False
        else "despike provenance unavailable"
    )
    leveling_text = (
        "full-range endpoints leveled" if leveling.get("enabled") is True
        else "endpoints not leveled" if leveling.get("enabled") is False
        else "endpoint-leveling provenance unavailable"
    )
    normalization_text = {
        "none": (
            "native intensity (no scaling)" if leveling.get("enabled") is True
            else "native intensity (no normalization)"
        ),
        "background_match": "background-matched",
        "minmax": "full-range normalized",
    }.get(normalization, "normalization provenance unavailable")
    return f"{despike_text} + {normalization_text}; {leveling_text}"

def _smoothing_policy(draft: AnalysisPlanDraft) -> str:
    execution = _mapping(_mapping(draft.preprocessing_provenance).get("discovery_execution"))
    if execution.get("signal_policy") in {
        "background_only/v1", "full_range_despike_endpoint_level_then_background/v2",
    }:
        return "none"
    window = draft.acquisition_profile.discovery.smoothing_window_cm1
    return "none" if window is None else f"Savitzky-Golay, {window:g} cm-1"

def _discovery_cautions(
    draft: AnalysisPlanDraft, candidates: Sequence[object]
) -> tuple[int, int]:
    candidate_set = draft.candidates
    if candidate_set is None:
        return 0, 0
    sensitive = sum("baseline_sensitive" in candidate.flags for candidate in candidates)
    method = draft.acquisition_profile.discovery.baseline.method
    nonconverged = sum(
        warning.startswith(f"baseline:{method}:") and ":nonconverged:" in warning
        for warning in candidate_set.warnings
    )
    return sensitive, nonconverged

def _caution(
    sensitive: int, candidate_count: int, nonconverged: int, total_records: int, method: str
) -> str:
    clauses = []
    if sensitive:
        clauses.append(f"{sensitive}/{candidate_count} candidates baseline-sensitive")
    if nonconverged:
        clauses.append(f"{nonconverged}/{total_records} {method} nonconverged")
    return "CAUTION - " + " - ".join(clauses) if clauses else ""

def render_final(
    figure: Figure,
    result: AnalysisResult,
    presentation: GlobalPresentationPayload | None = None,
) -> AnalysisView:
    fit = representative_fit(result)
    successful, total, failed_records, failed_regions = _fit_counts(result)
    outcome = (
        f"{successful}/{total} successful fits · "
        f"{failed_records} failed record(s) · {failed_regions} failed region(s)"
    )
    if fit is None:
        axis = figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(
            0.5, 0.55, "Final analysis has no successful displayable fit.",
            transform=axis.transAxes, ha="center", color=COLORS["muted"],
        )
        axis.text(
            0.5, 0.43, outcome,
            transform=axis.transAxes, ha="center", color=COLORS["danger"],
        )
        return AnalysisView("final", "Final analysis failed", outcome, presentation=presentation)
    overlay, residual = figure.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": (2.5, 1.0)},
    )
    x, observed, fitted = (
        np.asarray(fit.x_roi, dtype=float), np.asarray(fit.y_roi, dtype=float),
        np.asarray(fit.fitted_y, dtype=float),
    )
    overlay.plot(x, observed, color=COLORS["ink"], linewidth=1.0, label="observed")
    for index, component in enumerate(fit.components):
        curve = component_curve(fit, component, x)
        overlay.plot(
            x,
            curve,
            linewidth=1.1,
            alpha=0.82,
            **component_style(index),
        )
    overlay.plot(x, fitted, color=COLORS["accent"], linewidth=1.7, label="total fit")
    residual.plot(x, observed - fitted, color=COLORS["danger"], linewidth=1.0)
    residual.axhline(0.0, color=COLORS["muted"], linewidth=0.7, linestyle=":")
    overlay.legend(frameon=False, fontsize=7, loc="best", ncols=3)
    overlay.set_ylabel(intensity_axis_label(result), fontsize=8, labelpad=3)
    residual.set_ylabel(intensity_axis_label(result, "Residual"), fontsize=8, labelpad=3)
    residual.set_xlabel("Raman shift (cm⁻¹)", fontsize=8, labelpad=0)
    residual.locator_params(axis="y", nbins=3)
    for axis in (overlay, residual):
        axis.grid(color=COLORS["border"], alpha=0.4, linewidth=0.6)
        axis.tick_params(colors=COLORS["ink"], labelsize=8)
        axis.set_facecolor(COLORS["surface"])
    figure.subplots_adjust(left=0.11, right=0.985, bottom=0.16, top=0.96, hspace=0.24)
    rmse = _finite_number(fit.rmse)
    representative = Path(fit.filepath).name
    metric_parts = []
    if rmse is not None:
        metric_parts.append(f"RMSE {rmse:g}")
    r2_like = _finite_number(fit.r2_like)
    if r2_like is not None:
        metric_parts.append(f"R²-like {r2_like:.3f}")
    reduced_chi2 = _finite_number(fit.reduced_chi2)
    if reduced_chi2 is not None:
        metric_parts.append(f"χ²ν {reduced_chi2:.3g}")
    aicc = _finite_number(fit.aicc)
    if aicc is not None:
        metric_parts.append(f"AICc {aicc:.3g}")
    bic = _finite_number(fit.bic)
    if bic is not None:
        metric_parts.append(f"BIC {bic:.3g}")
    if metric_parts:
        representative = f"{representative} · {' · '.join(metric_parts)}"
    model = f"{fit.model_family.replace('_', ' ')} · {len(fit.components)} component(s)"
    summary = f"{outcome}\nRepresentative: {representative}\nModel: {model}"
    summary += "\n" + "\n".join(
        f"P{index + 1}: {component.center_cm1:.1f} cm⁻¹, "
        f"FWHM {component.fwhm_cm1:.1f}; "
        f"{component.component_id} · {component.candidate_id or 'unassigned'}"
        for index, component in enumerate(fit.components)
    )
    return AnalysisView(
        "final", f"Final fit · {fit.region_id}", summary, presentation=presentation
    )


def _fit_counts(result: AnalysisResult) -> tuple[int, int, int, int]:
    fits = tuple(fit for region in result.region_results for fit in region.fits)
    successful = sum(fit.success for fit in fits)
    failed_records = {fit.filepath for fit in fits if not fit.success}
    failed_regions = {
        region.region_id
        for region in result.region_results
        if not any(fit.success for fit in region.fits)
    }
    return successful, len(fits), len(failed_records), len(failed_regions)

def _style_spectra_axis(axis, basis: EvidenceBasis, raw_units: str) -> None:
    x_label = "Raman shift (cm⁻¹)"
    y_label = "Display-normalized intensity + offset" if basis == "working" else f"Raw intensity ({raw_units})"
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.xaxis.label.set_visible(False)
    axis.yaxis.label.set_visible(False)
    axis.text(
        0.99, 0.03, x_label, transform=axis.transAxes,
        ha="right", va="bottom", color=COLORS["muted"], fontsize=7,
    )
    axis.text(
        0.01, 0.97, y_label, transform=axis.transAxes,
        ha="left", va="top", color=COLORS["muted"], fontsize=7,
    )
    axis.grid(color=COLORS["border"], alpha=0.45, linewidth=0.6)
    axis.tick_params(colors=COLORS["ink"], labelsize=8)
    axis.set_facecolor(COLORS["surface"])
    for spine in axis.spines.values():
        spine.set_color(COLORS["border"])
