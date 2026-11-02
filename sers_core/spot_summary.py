"""Scientifically guarded descriptive summaries across acquisition SPOTs.

Repeats are averaged within each SPOT and condition before SPOTs receive equal
weight. The band is between-SPOT sample SD, not SEM or a confidence interval.
This module never creates fitting inputs or changes native records.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import csv
import json
from pathlib import Path
import re
import zipfile

from matplotlib import colormaps
from matplotlib.figure import Figure
import numpy as np

from .spot_combination import _condition, spot_record_id
from .types import BaselineSpec, SpectralRecord, canonical_sha256
from .ui_text import tr
from .visuals import PublicationStyle, publication_rc_context


_SHARED_KEYS = (
    "experiment_id", "electrode_id", "batch_id", "sam_compound", "compound",
    "metal_group_path", "method", "geometry", "nm_value", "um_value",
    "wavelength", "excitation_wavelength_nm", "laser_power_mw", "laser_power",
    "integration_time_s", "exposure_time_s", "accumulations", "intensity_units",
    "reference_electrode", "sweep_direction", "scan_direction", "cycle", "cycle_id",
)
_PUBLICATION_SHARED_KEYS = (
    "experiment_id", "electrode_id", "batch_id", "reference_scale",
    "ir_convention", "calibration_id", "potential_unit",
)
_UNVERIFIED_KEYS = (
    "electrode_id", "laser_power_mw", "integration_time_s", "intensity_units",
    "reference_electrode",
)


def navigational_folder(filepath: str) -> str:
    """The folder a source path is grouped under, from its path alone.

    Explicit sibling directories named ``Spot A``, ``spot-B``, and similar are
    grouped under their parent; any other subdirectory is its own folder.
    """
    parent = Path(filepath).resolve().parent
    if re.fullmatch(r"spot[\s_-]*[a-z0-9]+", parent.name, flags=re.IGNORECASE):
        parent = parent.parent
    return str(parent)


def summary_cohort_id(record: SpectralRecord) -> str:
    """Return a navigational acquisition cohort, not comparability evidence.

    Explicit sibling directories named ``Spot A``, ``spot-B``, and similar are
    grouped under their parent. All acquisition metadata is still checked when
    a summary is built.
    """
    return navigational_folder(record.filepath)


def _cohort_key(record: SpectralRecord) -> str:
    return summary_cohort_id(record).casefold()


def _arrays(record: SpectralRecord) -> tuple[np.ndarray, np.ndarray, str]:
    native_x = np.asarray(record.wavenumbers, dtype=float)
    native_y = np.asarray(record.intensities, dtype=float)
    if (
        native_x.ndim != 1
        or native_y.ndim != 1
        or native_x.size != native_y.size
        or native_x.size < 2
        or not np.isfinite(native_x).all()
        or not np.isfinite(native_y).all()
    ):
        raise ValueError(f"Invalid finite native arrays: {record.filepath}")
    differences = np.diff(native_x)
    if np.all(differences > 0):
        order_name = "increasing"
        x, y = native_x.copy(), native_y.copy()
    elif np.all(differences < 0):
        order_name = "decreasing"
        x, y = native_x[::-1].copy(), native_y[::-1].copy()
    else:
        order = np.argsort(native_x, kind="stable")
        x, y = native_x[order].copy(), native_y[order].copy()
        order_name = "unsorted"
    if np.any(np.diff(x) <= 0):
        raise ValueError(f"Duplicate wavenumbers: {record.filepath}")
    spacing = np.diff(x)
    if float(np.max(spacing)) > 5.0 * float(np.median(spacing)):
        raise ValueError(f"Large spectral gap; select a continuous domain: {record.filepath}")
    return x, y, order_name


def _array_digest(values: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _physical_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_value(record: SpectralRecord, key: str) -> object:
    direct = record.metadata.get(key)
    publication = record.metadata.get("publication_metadata")
    if key in _PUBLICATION_SHARED_KEYS and isinstance(publication, Mapping):
        declared = publication.get(key)
        if direct is not None and declared is not None and canonical_sha256(direct) != canonical_sha256(declared):
            raise ValueError(f"Conflicting direct and publication metadata: {key}.")
        return declared if declared is not None else direct
    return direct


def _check_acquisition_metadata(records: Sequence[SpectralRecord]) -> None:
    for key in (*_SHARED_KEYS, *_PUBLICATION_SHARED_KEYS):
        values = {canonical_sha256(_metadata_value(record, key)) for record in records}
        if len(values) > 1:
            raise ValueError(f"Conflicting acquisition metadata: {key}. Split the cohort first.")


def match_endpoint_intensities(
    x: np.ndarray,
    y: np.ndarray,
    targets: tuple[float, float],
    *,
    bounds: tuple[float, float] | None = None,
    window_cm1: float = 5.0,
    relative_tolerance: float = 0.05,
    record_label: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Match low/high endpoint intensities with one positive display scale.

    A disagreement between endpoint ratios is rejected rather than hidden with
    a wavenumber-dependent transform. This is not axis calibration, baseline
    correction, or an inference transform. ``record_label`` names the record in
    the error message; without one the record reads as unknown.
    """
    if record_label is None:
        record_label = tr("unknown record", "알 수 없는 기록")
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    target_values = np.asarray(targets, dtype=float)
    if (
        x_values.ndim != 1
        or y_values.shape != x_values.shape
        or x_values.size < 2
        or not np.isfinite(x_values).all()
        or not np.isfinite(y_values).all()
        or np.any(np.diff(x_values) <= 0)
        or target_values.shape != (2,)
        or not np.isfinite(target_values).all()
        or np.any(target_values <= 0)
    ):
        raise ValueError("Require increasing finite x/y and two positive target intensities.")
    if bounds is None:
        low, high = float(x_values[0]), float(x_values[-1])
    else:
        try:
            low, high = float(bounds[0]), float(bounds[1])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("bounds must contain two finite wavenumbers.") from exc
    if not np.isfinite((low, high)).all() or not x_values[0] <= low < high <= x_values[-1]:
        raise ValueError("Endpoint windows must lie within native coverage.")
    if (
        isinstance(window_cm1, bool)
        or not np.isfinite(window_cm1)
        or not 0 <= window_cm1 < (high - low) / 2
    ):
        raise ValueError("Endpoint window must be nonnegative and smaller than half the range.")
    if (
        isinstance(relative_tolerance, bool)
        or not np.isfinite(relative_tolerance)
        or not 0 <= relative_tolerance < 1
    ):
        raise ValueError("relative_tolerance must be in [0, 1).")
    if window_cm1 == 0:
        levels = np.interp((low, high), x_values, y_values)
    else:
        masks = (
            (x_values >= low) & (x_values <= low + window_cm1),
            (x_values >= high - window_cm1) & (x_values <= high),
        )
        if min(np.count_nonzero(mask) for mask in masks) < 3:
            raise ValueError("Each endpoint window needs at least 3 native samples.")
        levels = np.asarray([np.median(y_values[mask]) for mask in masks])
    if not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("Positive nonzero endpoint levels are required for scale matching.")

    # Ordinary least squares through the origin minimizes
    # sum((scale * observed_level - target_level) ** 2). Normalizing levels
    # first keeps the arithmetic explicit without changing that objective.
    normalization = float(np.max(np.abs(levels)))
    normalized_levels = levels / normalization
    scale = float(
        np.dot(normalized_levels, target_values)
        / np.dot(normalized_levels, normalized_levels)
        / normalization
    )
    achieved = scale * levels
    relative_errors = np.abs(achieved / target_values - 1.0)
    if (
        not np.isfinite(scale)
        or scale <= 0
        or not np.all(relative_errors <= relative_tolerance)
    ):
        endpoint_ratios = target_values / levels
        raise ValueError(tr(
            f"Endpoint ratios do not agree: {record_label} "
            f"(low end observed {levels[0]:g} counts -> target {target_values[0]:g}, "
            f"ratio {endpoint_ratios[0]:g}; high end observed {levels[1]:g} counts -> "
            f"target {target_values[1]:g}, ratio {endpoint_ratios[1]:g}). "
            "No single positive scale matches both targets. Check the background. "
            "The spectrum is never bent to make it fit.",
            f"끝점 비율이 서로 맞지 않습니다: {record_label} "
            f"(낮은 끝 관측 {levels[0]:g} counts -> 목표 {target_values[0]:g}, "
            f"비율 {endpoint_ratios[0]:g}; 높은 끝 관측 {levels[1]:g} counts -> "
            f"목표 {target_values[1]:g}, 비율 {endpoint_ratios[1]:g}). "
            "하나의 양의 배율로 두 목표를 맞출 수 없습니다. 배경을 확인하세요. "
            "스펙트럼을 휘게 만들어 맞추지 않습니다.",
        ))
    output = scale * y_values
    if not np.isfinite(output).all():
        raise ValueError("Scaled intensities overflow.")
    return output, {
        "method": "positive_constant_scale_display_only",
        "scale_fit_objective": "ordinary_least_squares_intensity_residuals_through_origin",
        "scale": scale,
        "bounds_cm1": [low, high],
        "window_cm1": float(window_cm1),
        "input_levels": levels.tolist(),
        "targets": target_values.tolist(),
        "achieved_levels": achieved.tolist(),
        "relative_errors": relative_errors.tolist(),
        "relative_tolerance": float(relative_tolerance),
        "axis_changed": False,
        "used_for_inference": False,
    }


@dataclass(frozen=True, slots=True)
class SpotMean:
    condition: tuple[str, bool, float]
    x: np.ndarray
    mean: np.ndarray
    sd: np.ndarray | None
    spot_means: np.ndarray
    spot_ids: tuple[str, ...]
    replicate_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("x", "mean", "sd", "spot_means"):
            value = getattr(self, name)
            if value is not None:
                frozen = np.ascontiguousarray(np.asarray(value, dtype=float)).copy()
                frozen.flags.writeable = False
                object.__setattr__(self, name, frozen)
        object.__setattr__(self, "spot_ids", tuple(self.spot_ids))
        object.__setattr__(self, "replicate_counts", tuple(self.replicate_counts))


@dataclass(frozen=True, slots=True)
class SpotSummary:
    curves: tuple[SpotMean, ...]
    provenance: dict

    def __post_init__(self) -> None:
        object.__setattr__(self, "curves", tuple(self.curves))


def _summary_condition(record: SpectralRecord) -> tuple[str, bool, float]:
    """Retain an explicit unknown label when deriving a display condition.

    Intake uses ``none`` with label ``unknown`` when no potential token exists;
    this is different from a declared non-applied condition. Native metadata and
    conditions used by fitting/combination are not changed by this projection.
    """
    kind, applied, voltage = _condition(record)
    label = str(record.metadata.get("voltage_label", "")).strip().casefold()
    if not applied and label in {"unknown", "ambiguous"}:
        kind = "unknown"
    return kind, applied, voltage


def summarize_spots(
    records: Sequence[SpectralRecord],
    spot_ids: Collection[str] | None = None,
    *,
    baseline: BaselineSpec | None = None,
    endpoint_targets: tuple[float, float] | None = None,
    endpoint_window_cm1: float = 5.0,
) -> SpotSummary:
    """Summarize one complete, comparable SPOT-by-condition block."""
    supplied = tuple(records)
    if not supplied or any(not isinstance(record, SpectralRecord) for record in supplied):
        raise ValueError("At least one acquired SpectralRecord is required.")
    if baseline is not None and endpoint_targets is not None:
        raise ValueError("Choose either baseline-corrected or endpoint-matched display, not both.")
    global_catalogue = {spot_record_id(record) for record in supplied}
    requested = tuple(global_catalogue) if spot_ids is None else tuple(spot_ids)
    if (
        not requested
        or any(not isinstance(spot, str) or not spot for spot in requested)
        or len(requested) != len(set(requested))
        or set(requested) - global_catalogue
    ):
        raise ValueError("Select at least one known, unique SPOT.")
    selected = tuple(sorted(requested))
    selected_members = [record for record in supplied if spot_record_id(record) in selected]
    cohort_keys = {_cohort_key(record) for record in selected_members}
    if len(cohort_keys) != 1:
        raise ValueError("Select one acquisition cohort; unrelated experiments cannot be pooled.")
    cohort_key = next(iter(cohort_keys))
    cohort_records = [record for record in supplied if _cohort_key(record) == cohort_key]
    cohort_catalogue = {spot_record_id(record) for record in cohort_records}
    if set(selected) - cohort_catalogue:
        raise ValueError("Selected SPOT identities do not belong to one acquisition cohort.")

    normalized_paths = [str(Path(record.filepath).resolve()).casefold() for record in cohort_records]
    if len(normalized_paths) != len(set(normalized_paths)):
        raise ValueError("Duplicate physical source path; one acquired spectrum cannot count twice.")
    if any(
        "spot_combination" in record.metadata or "spot_summary" in record.metadata
        for record in selected_members
    ):
        raise ValueError("Use acquired spectra, not synthetic combined inputs.")
    _check_acquisition_metadata(selected_members)

    native: list[tuple[SpectralRecord, np.ndarray, np.ndarray, str]] = []
    members_audit = []
    for record in sorted(cohort_records, key=lambda row: (spot_record_id(row), row.filepath)):
        x_values, y_values, native_order = _arrays(record)
        native.append((record, x_values, y_values, native_order))
        path = Path(record.filepath).resolve()
        members_audit.append({
            "filepath": record.filepath,
            "resolved_filepath": str(path),
            "spot_id": spot_record_id(record),
            "selection": "selected" if spot_record_id(record) in selected else "excluded",
            "condition": list(_summary_condition(record)),
            "native_order": native_order,
            "native_sample_count": int(x_values.size),
            "native_bounds_cm1": [float(x_values[0]), float(x_values[-1])],
            "native_x_sha256": _array_digest(x_values),
            "native_y_sha256": _array_digest(y_values),
            "native_xy_sha256": _array_digest(np.column_stack((x_values, y_values))),
            "source_file_sha256": _physical_digest(path),
            "metadata_sha256": canonical_sha256(record.metadata),
            "processing": None,
        })
    selected_native = [entry for entry in native if spot_record_id(entry[0]) in selected]
    low = max(float(x_values[0]) for _, x_values, _, _ in selected_native)
    high = min(float(x_values[-1]) for _, x_values, _, _ in selected_native)
    if low >= high:
        raise ValueError("No common wavenumber interval; extrapolation is not permitted.")
    first_x = selected_native[0][1]
    equal = all(np.array_equal(first_x, x_values) for _, x_values, _, _ in selected_native)
    if equal:
        grid = first_x.copy()
        grid_rule = "equal_native"
    else:
        spacing = max(float(np.median(np.diff(x_values))) for _, x_values, _, _ in selected_native)
        size = int(np.floor((high - low) / spacing)) + 1
        if not 2 <= size <= 1_000_000:
            raise ValueError("Insufficient or excessive common-grid samples.")
        grid = low + spacing * np.arange(size, dtype=float)
        grid = grid[grid <= high]
        grid_rule = "common_overlap_coarsest_median_spacing_linear_display_only"

    groups: dict[tuple[str, bool, float], dict[str, list[np.ndarray]]] = {}
    audit_by_path = {entry["resolved_filepath"].casefold(): entry for entry in members_audit}
    for record, x_values, raw_values, _ in selected_native:
        displayed_native = raw_values.copy()
        processing: dict = {"mode": "raw", "used_for_inference": False}
        if baseline is not None:
            from .preprocess import estimate_baseline

            correction = estimate_baseline(x_values, displayed_native, baseline)
            if correction.converged is False:
                raise ValueError(tr(
                    f"Baseline correction did not converge: {record.filepath}",
                    f"배경 보정이 수렴하지 않았습니다: {record.filepath}",
                ))
            displayed_native = np.asarray(correction.corrected, dtype=float).copy()
            processing = {
                "mode": "baseline_corrected",
                "spec": asdict(baseline),
                "termination": correction.termination,
                "converged": correction.converged,
                "used_for_inference": False,
            }
        elif endpoint_targets is not None:
            displayed_native, processing = match_endpoint_intensities(
                x_values,
                displayed_native,
                endpoint_targets,
                bounds=(low, high),
                window_cm1=endpoint_window_cm1,
                record_label=record.filepath,
            )
        displayed = displayed_native.copy() if equal else np.interp(grid, x_values, displayed_native)
        condition = _summary_condition(record)
        groups.setdefault(condition, {}).setdefault(spot_record_id(record), []).append(displayed)
        audit = audit_by_path[str(Path(record.filepath).resolve()).casefold()]
        audit["processing"] = processing
        audit["displayed_native_y_sha256"] = _array_digest(displayed_native)

    curves = []
    selected_set = set(selected)
    for condition, group in sorted(groups.items()):
        if set(group) != selected_set:
            missing = sorted(selected_set - set(group))
            raise ValueError(
                f"Incomplete SPOT coverage at {condition}: {missing}. "
                "Contributors cannot silently change across conditions."
            )
        spot_matrix = np.stack([
            np.mean(np.stack(group[spot]), axis=0) for spot in selected
        ])
        curves.append(SpotMean(
            condition=condition,
            x=grid,
            mean=np.mean(spot_matrix, axis=0),
            sd=np.std(spot_matrix, axis=0, ddof=1) if len(selected) > 1 else None,
            spot_means=spot_matrix,
            spot_ids=selected,
            replicate_counts=tuple(len(group[spot]) for spot in selected),
        ))

    unverified = sorted({
        key for key in _UNVERIFIED_KEYS
        if any(_metadata_value(record, key) in (None, "", "Unknown", "None") for record in selected_members)
    })
    provenance = {
        "schema": "descriptive-spot-summary/v1",
        "used_for_inference": False,
        "cohort": summary_cohort_id(selected_members[0]),
        "selected_spot_ids": list(selected),
        "excluded_spot_ids": sorted(cohort_catalogue - selected_set),
        "averaging": "replicate_mean_within_spot_then_equal_spot_mean",
        "uncertainty": "between_spot_sample_SD_ddof_1_not_SEM_or_CI",
        "n_spots": len(selected),
        "n_selected_records": len(selected_members),
        "n_cohort_records": len(cohort_records),
        "grid_rule": grid_rule,
        "coverage_cm1": [float(grid[0]), float(grid[-1])],
        "grid_sha256": _array_digest(grid),
        "axis_calibration": "none; native Raman-shift values retained",
        "display_mode": "baseline_corrected" if baseline is not None else (
            "endpoint_matched" if endpoint_targets is not None else "raw"
        ),
        "intensity_units": _metadata_value(selected_members[0], "intensity_units") or "units unknown",
        "unverified_metadata": unverified,
        "caveat": (
            "SPOTs need not be independent electrodes. SD is descriptive spatial spread, "
            "not population uncertainty. Inspect endpoint windows and acquisition comparability."
        ),
        "members": members_audit,
        "conditions": [
            {"condition": list(curve.condition), "replicate_counts": list(curve.replicate_counts)}
            for curve in curves
        ],
    }
    provenance["summary_sha256"] = canonical_sha256(provenance)
    return SpotSummary(tuple(curves), provenance)


def _condition_label(condition: tuple[str, bool, float]) -> str:
    kind, applied, voltage = condition
    if applied:
        return f"{voltage:g} V"
    return {
        "ocv": "OCV",
        "none": "No applied potential",
        "unknown": "Unknown potential",
    }[kind]


def build_spot_mean_figure(summary: SpotSummary) -> Figure:
    """Build condition means and descriptive between-SPOT SD bands."""
    style = PublicationStyle(column="double")
    with publication_rc_context(style):
        figure = Figure(figsize=style.figsize, layout="constrained")
        axis = figure.add_subplot(111)
        line_styles = ("-", "--", "-.", ":")
        # Three or more applied potentials are an ordered series: colour them along
        # a sequential map (capped before viridis' pale yellow) so no two potentials
        # share a colour once the categorical palette would wrap.
        applied = sorted({curve.condition[2] for curve in summary.curves if curve.condition[1]})
        ramp = colormaps["viridis"]
        for index, curve in enumerate(summary.curves):
            color = style.palette[index % len(style.palette)]
            if len(applied) >= 3 and curve.condition[1]:
                color = ramp(0.85 * applied.index(curve.condition[2]) / (len(applied) - 1))
            axis.plot(
                curve.x,
                curve.mean,
                label=_condition_label(curve.condition),
                linewidth=1.4,
                linestyle=line_styles[index % len(line_styles)],
                color=color,
            )
            if curve.sd is not None:
                axis.fill_between(
                    curve.x,
                    curve.mean - curve.sd,
                    curve.mean + curve.sd,
                    color=color,
                    alpha=0.16,
                    linewidth=0,
                )
        mode = str(summary.provenance["display_mode"]).replace("_", " ")
        n_spots = int(summary.provenance["n_spots"])
        band = "mean ± between-spot SD" if n_spots > 1 else "mean; SD unavailable (n=1)"
        axis.set_title(f"SPOT summary: {mode}\n{band}; n = {n_spots} spots")
        axis.set_xlabel("Raman shift (cm$^{-1}$)")
        units = "display-scaled units" if mode == "endpoint matched" else summary.provenance["intensity_units"]
        axis.set_ylabel(f"Intensity ({units})")
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
        axis.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        return figure


def _summary_ko_number(value: float, places: int) -> str:
    numeric = float(value)
    if not np.isfinite(numeric):
        return "계산 불가"
    rounded = round(numeric, places)
    return f"{0.0 if rounded == 0 else rounded:.{places}f}"


def _summary_ko_csv(summary: SpotSummary) -> bytes:
    """Return the display-only Korean table without changing machine artifacts."""
    intensity_units = str(summary.provenance["intensity_units"])
    text = StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow([
        "조건", "전위 (V)", "라만 이동 (cm⁻¹)", f"평균 세기 ({intensity_units})",
        f"SPOT 간 SD ({intensity_units})", "SPOT 수 (개)",
    ])
    for curve in summary.curves:
        kind, _, voltage = curve.condition
        condition, potential = {
            "applied": ("인가 전위", _summary_ko_number(voltage, 3)),
            "ocv": ("개방 회로", "해당 없음"),
            "none": ("인가 전위 없음", "해당 없음"),
            "unknown": ("전위 미상", "미상"),
        }[kind]
        writer.writerows(
            (
                condition,
                potential,
                _summary_ko_number(x_value, 2),
                _summary_ko_number(mean, 3),
                "계산 불가" if curve.sd is None else _summary_ko_number(curve.sd[index], 3),
                len(curve.spot_ids),
            )
            for index, (x_value, mean) in enumerate(zip(curve.x, curve.mean, strict=True))
        )
    return text.getvalue().encode("utf-8-sig")


def _spot_summary_files(summary: SpotSummary) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with publication_rc_context(PublicationStyle(column="double")):
        figure = build_spot_mean_figure(summary)
        try:
            for extension in ("png", "pdf", "svg"):
                buffer = BytesIO()
                figure.savefig(buffer, format=extension, dpi=600, facecolor="white")
                files[f"spot_mean.{extension}"] = buffer.getvalue()
        finally:
            figure.clear()
    text = StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow([
        "condition_kind", "is_voltage_applied", "voltage_V", "wavenumber_cm-1",
        "mean", "between_spot_SD", "n_spots",
    ])
    for curve in summary.curves:
        writer.writerows(
            (
                curve.condition[0],
                curve.condition[1],
                curve.condition[2],
                float(x_value),
                float(mean),
                "" if curve.sd is None else float(curve.sd[index]),
                len(curve.spot_ids),
            )
            for index, (x_value, mean) in enumerate(zip(curve.x, curve.mean, strict=True))
        )
    files["spot_mean.csv"] = text.getvalue().encode("utf-8")
    files["summary_ko.csv"] = _summary_ko_csv(summary)
    files["provenance.json"] = json.dumps(
        summary.provenance,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return files


def spot_summary_zip(summary: SpotSummary) -> bytes:
    """Return a complete in-memory export bundle."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in _spot_summary_files(summary).items():
            archive.writestr(name, data)
    return buffer.getvalue()


def export_spot_summary(summary: SpotSummary, destination: str | Path) -> Path:
    """Write a new immutable summary directory; never replace existing output."""
    output = Path(destination)
    files = _spot_summary_files(summary)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output / name).write_bytes(data)
    return output
