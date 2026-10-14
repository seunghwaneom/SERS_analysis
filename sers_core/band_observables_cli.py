"""Write the frozen model-independent native-band observable report."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from .background_sensitivity import (
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from .background_sensitivity_reporting import write_csv
from .band_observables import (
    BACKGROUNDS,
    FRACTIONS,
    WINDOWS,
    common_record_comparison_rows,
    comparison_rows,
    evaluate_records,
    peak_failure_rows,
    slope_rows,
    supplementary_observables,
)


PROTOCOL_PATH = (
    Path(__file__).resolve().parent.parent
    / ".omc/state/band-observables-20261013/PROTOCOL.md"
)
V2_PROTOCOL_PATH = Path(__file__).resolve().parent.parent / "docs/protocols/band-descriptor-v2.md"
V2_1_PROTOCOL_PATH = Path(__file__).resolve().parent.parent / "docs/protocols/band-descriptor-v2.1.md"
DECISION_PATH = Path(__file__).resolve().parent.parent / "docs/decisions/2026-10-13-band-descriptor.md"
SCOPE_SENTENCE = (
    "These are model-independent band descriptors; no Stark tuning rate or significance is claimed."
)
Row = dict[str, Any]


def _output_directory(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output directory must not exist or must be empty; never overwrite.")
    return output


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _metric(value: Any, se: Any = None, reason: Any = None) -> str:
    if value is None:
        return f"not evaluable ({reason})"
    number = f"{value:.8g}"
    if se is not None:
        return f"{number} (SE {se:.5g})"
    return number if reason is None else f"{number} (SE unavailable: {reason})"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    def line(values: Sequence[Any]) -> str:
        return "| " + " | ".join(
            str(value).replace("|", "\\|").replace("\n", " ") for value in values
        ) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def render_summary_markdown(payload: Mapping[str, Any]) -> str:
    """English descriptive tables without categories, decisions or inference."""
    if payload.get("protocol_version") in ("v2", "v2.1"):
        return _render_v2_summary(payload)
    lines = [
        "# Model-independent band observables", "", SCOPE_SENTENCE, "",
        *_table(("Protocol item", "Definition"), [
            ("Windows (cm-1)", json.dumps(WINDOWS, sort_keys=True)),
            ("Backgrounds", ", ".join(BACKGROUNDS)),
            ("Area units", "native intensity * cm-1"),
            ("C, C_half, P units", "cm-1"),
            ("Potential units", "V, as recorded"),
            ("Uncertainty", "Conditional on independent native-point noise; correlated noise is not modelled."),
            ("Endpoint uncertainty", "Propagates the noise in both five-point endpoint means."),
            ("C_half uncertainty", "Delta method with the contiguous point set held fixed."),
            ("P uncertainty", "Five-point parabola covariance from supplied noise sigma."),
            ("Slope uncertainty", "WLS: supplied SE; OLS: residual variance with n-2 degrees of freedom."),
            ("WLS records", "Finite positive SE only; zero SE has no finite 1/SE^2 weight."),
        ]),
        "## Records", "",
    ]
    lines.extend(_table(
        ("SPOT", "Potential (V)", "Record", "Window", "Background", "Native n",
         "A (native intensity * cm-1)", "C (cm-1)", "C_half (cm-1)", "P (cm-1)"),
        [
            [
                row["spot_id"], row["potential_v"], row["record_id"],
                row["window"], row["background"], row["n_points"],
                *[
                    _metric(row[name], row[f"{name}_se"], row[f"{name}_reason"])
                    for name in ("A", "C", "C_half", "P")
                ],
            ]
            for row in payload["records"]
        ],
    ))
    lines.extend(("## Slopes versus potential", ""))
    lines.extend(_table(
        ("SPOT", "Window", "Background", "Observable", "Units", "WLS n", "WLS slope",
         "OLS n", "OLS slope"),
        [
            [
                row["spot_id"], row["window"], row["background"], row["observable"],
                row["units"], row["n_wls"],
                _metric(row["weighted_slope"], row["weighted_se"],
                        row["weighted_reason"] or row["weighted_se_reason"]),
                row["n_ols"], _metric(row["ols_slope"], row["ols_se"],
                                     row["ols_reason"] or row["ols_se_reason"]),
            ]
            for row in payload["slopes"]
        ],
    ))
    lines.extend(("## Shape-center comparison (different quantities)", ""))
    lines.extend(_table(
        ("SPOT", "Window", "Background", "Family", "Variant", "C WLS (cm-1/V)",
         "P WLS (cm-1/V)", "Shared center (cm-1/V)", "Variant center (cm-1/V)", "Label"),
        [
            [
                row["spot_id"], row["window"], row["background"], row["family"],
                row["variant"],
                _metric(row["C_weighted_slope"], row["C_weighted_se"], row["C_weighted_reason"]),
                _metric(row["P_weighted_slope"], row["P_weighted_se"], row["P_weighted_reason"]),
                _metric(row["shape_shared_center_slope_cm1_per_v"],
                        reason=row["shape_shared_reason"]),
                _metric(row["shape_variant_center_slope_cm1_per_v"],
                        reason=row["shape_variant_reason"]),
                row["comparison_label"],
            ]
            for row in payload["comparison"]
        ],
    ))
    return "\n".join(lines)


def _render_v2_summary(payload: Mapping[str, Any]) -> str:
    lines = [
        f'# Native band descriptors - protocol {payload["protocol_version"]}', "", SCOPE_SENTENCE, "",
        "Primary: Fixed-window CN-envelope centroid (signed arPLS-corrected intensity, "
        "2200.0-2251.2 cm-1; no additional endpoint subtraction).",
        "The centroid describes the intensity distribution, not an individual vibrational frequency.",
        "4AB is exploratory; the primary choice applies prospectively to new datasets only.", "",
        *_table(("Binding", "Path", "SHA-256"), [
            ("Protocol", payload["protocol_path"], payload["protocol_sha256"]),
            ("Decision", payload["decision_path"], payload["decision_sha256"]),
        ]),
        "OLS with an intercept is the default per-SPOT summary. WLS with 1/SE^2 weights is "
        "sensitivity conditional on the supplied independent-native-noise SE model.",
        "OLS SE is residual-based. Fraction selections are held fixed for conditional SEs; "
        "arPLS estimation uncertainty, general correlation, calibration and between-sample "
        "variation are not propagated. No total-uncertainty or significance claim is made.",
        "C_f_0_50 is exactly C_half, not another independent observation.", "",
        "## Record values and actual support", "",
    ]
    lines.extend(_table(
        ("SPOT", "Potential (V)", "Record", "Window", "Background", "Nominal bounds",
         "Sampled bounds", "Expected/admitted n", "Support reason", "A (intensity * cm-1)",
         "C (cm-1)", "C_half (cm-1)", "P (cm-1)", "Centroid flag"),
        [
            [row["spot_id"], row["potential_v"], row["record_id"], row["window"],
             row["background"], [row["window_lower_cm1"], row["window_upper_cm1"]],
             [row["sampled_lower_cm1"], row["sampled_upper_cm1"]],
             f'{row["n_expected_points"]}/{row["n_points"]}', row["support_reason"],
             *[_metric(row[name], row[f"{name}_se"], row[f"{name}_reason"])
               for name in ("A", "C", "C_half", "P")], row["C_flag"]]
            for row in payload["records"]
        ],
    ))
    if payload["protocol_version"] == "v2.1":
        lines.extend((
            "## Supplementary signed descriptors", "",
            "M2_signed is a signed second central moment in (cm-1)^2, never a width. "
            "R_core is the signed inner/full area ratio, not clipped to [0, 1]. "
            "Both are post-hoc exploratory for 4AB and prospective supplementary descriptors "
            "for data acquired after the v2.1 protocol commit.", "",
        ))
        lines.extend(_table(
            ("SPOT", "Potential (V)", "Record", "Background", "Descriptor", "Value",
             "Units", "Negative M2 flag", "Ratio outside [0, 1] flag"),
            [
                [row["spot_id"], row["potential_v"], row["record_id"], row["background"], name,
                 _metric(row[name], row[f"{name}_se"], row[f"{name}_reason"]),
                 "(cm-1)^2" if name == "M2_signed" else "dimensionless",
                 row.get("negative_M2_flag"), row.get("ratio_outside_unit_interval_flag")]
                for row in payload["records"]
                for name in supplementary_observables(row["window"], row["background"])
            ],
        ))
        lines.extend((
            "Conditional M2 SE uses the same native-point noise and complete endpoint "
            "transformation as C. R_core SE includes the covariance of the two native "
            "trapezoid areas from their shared samples.", "",
            "## Interpretations", "",
            "R_core is attached to W_full/B_none; both its full and inner areas must be "
            "available. Negative inner area is allowed; non-positive full area is refused. "
            "Supplementary common-record summaries use the primary-C eligible population, "
            "but cross-unit slope and record differences are withheld as dimensionally "
            "incompatible.", "",
        ))
    lines.extend(("## Fraction curves and native selection diagnostics", ""))
    lines.extend(_table(
        ("SPOT", "Potential (V)", "Record", "Window", "Background", "Descriptor",
         "Value (cm-1)", "First/last native index", "First/last x (cm-1)", "Run n",
         "Maximum x (cm-1)", "Maximum ties", "Boundary contact", "Flag"),
        [
            [row["spot_id"], row["potential_v"], row["record_id"], row["window"],
             row["background"], name,
             _metric(row[name], row[f"{name}_se"], row[f"{name}_reason"]),
             [row[f"{name}_first_native_index"], row[f"{name}_last_native_index"]],
             [row[f"{name}_first_x_cm1"], row[f"{name}_last_x_cm1"]],
             row[f"{name}_n_points"], row[f"{name}_maximum_x_cm1"],
             row[f"{name}_maximum_tie_count"], row[f"{name}_boundary_contact"],
             row[f"{name}_flag"]]
            for row in payload["records"]
            for name in (FRACTIONS if row["window"] == "W_full" else ("C_half",))
        ],
    ))
    lines.extend(("## Endpoint anchors", ""))
    lines.extend(_table(
        ("SPOT", "Potential (V)", "Record", "Window", "Left native indices",
         "Right native indices", "Overlap", "Mean-coordinate/intensity anchors"),
        [
            [row["spot_id"], row["potential_v"], row["record_id"], row["window"],
             row["endpoint_left_native_indices"], row["endpoint_right_native_indices"],
             row["endpoint_anchor_overlap"], row["endpoint_line_cm1_intensity"]]
            for row in payload["records"] if row["background"] == "B_endpoint"
        ],
    ))
    lines.extend(("## All-eligible slopes versus potential (OLS first)", ""))
    lines.extend(_table(
        ("SPOT", "Window", "Background", "Observable", "Units", "OLS n", "OLS slope",
         "OLS potential range", "OLS exclusions", "WLS n", "Conditional WLS slope", "WLS exclusions"),
        [
            [row["spot_id"], row["window"], row["background"], row["observable"],
             row["units"], row["n_ols"],
             _metric(row["ols_slope"], row["ols_se"], row["ols_reason"] or row["ols_se_reason"]),
             [row["ols_potential_min_v"], row["ols_potential_max_v"]], row["ols_exclusions"],
             row["n_wls"], _metric(row["weighted_slope"], row["weighted_se"],
                                  row["weighted_reason"] or row["weighted_se_reason"]),
             row["weighted_exclusions"]]
            for row in payload["slopes"]
        ],
    ))
    lines.extend(("## Common-record-set OLS comparisons with primary C", ""))
    lines.extend(_table(
        ("SPOT", "Window", "Background", "Observable", "Common n", "Primary OLS",
         "Descriptor OLS", "Slope difference", "Exclusions", "Per-record differences versus potential"),
        [
            [row["spot_id"], row["window"], row["background"], row["observable"],
             row["n_common"], _metric(row["reference_ols"]["slope"], row["reference_ols"]["se"],
                                      row["reference_ols"]["reason"]),
             _metric(row["descriptor_ols"]["slope"], row["descriptor_ols"]["se"],
                     row["descriptor_ols"]["reason"]),
             row["slope_difference"], row["exclusions"], row["record_differences"]]
            for row in payload["common_record_comparison"]
        ],
    ))
    lines.extend(("No difference SE is calculated: paired descriptors are correlated.", "",
                  "## Local-top P failures by condition", ""))
    lines.extend(_table(
        ("Window", "Background", "Failures/records", "Reasons", "Failed records"),
        [[row["window"], row["background"],
          f'{row["failure_numerator"]}/{row["failure_denominator"]}',
          row["failures_by_reason"], row["failed_record_ids"]]
         for row in payload["peak_failures"]],
    ))
    lines.extend(("## K=1 shape-center comparison (different quantity)", ""))
    lines.extend(_table(
        ("SPOT", "Window", "Background", "Family", "Variant", "C OLS", "P OLS",
         "Shared center", "Variant center", "Label"),
        [[row["spot_id"], row["window"], row["background"], row["family"], row["variant"],
          _metric(row["C_ols_slope"], row["C_ols_se"], row["C_ols_reason"]),
          _metric(row["P_ols_slope"], row["P_ols_se"], row["P_ols_reason"]),
          _metric(row["shape_shared_center_slope_cm1_per_v"], reason=row["shape_shared_reason"]),
          _metric(row["shape_variant_center_slope_cm1_per_v"], reason=row["shape_variant_reason"]),
          row["comparison_label"]] for row in payload["comparison"]],
    ))
    return "\n".join(lines)


def write_figure(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    window: str = "W_full",
    background: str = "B_none",
    protocol_version: str = "v1",
) -> None:
    """Object-oriented Agg under the shared lock, without changing the backend."""
    if protocol_version in ("v2", "v2.1"):
        _write_v2_figure(path, records, window, background)
        return
    if protocol_version != "v1":
        raise ValueError("Protocol version must be v1, v2 or v2.1.")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .plotting import MATPLOTLIB_LOCK

    spots = sorted({row["spot_id"] for row in records})
    if not spots:
        raise ValueError("No SPOT records are available for the band-observable figure.")
    columns = min(2, len(spots))
    nrows = (len(spots) + columns - 1) // columns
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(6.0 * columns, 3.6 * nrows), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(nrows, columns, squeeze=False)
        for index, spot in enumerate(spots):
            axis = axes.flat[index]
            primary = [
                row for row in records
                if row["spot_id"] == spot and row["window"] == window
                and row["background"] == background and row["potential_v"] is not None
            ]
            for name, color, marker in (("C", "#0072B2", "o"), ("P", "#D55E00", "s")):
                valid = [row for row in primary if row[name] is not None]
                axis.errorbar(
                    [row["potential_v"] for row in valid], [row[name] for row in valid],
                    yerr=[row[f"{name}_se"] for row in valid], fmt=marker,
                    color=color, capsize=3, label=f"{name} ({background}, {window})",
                )
            axis.set_title(f"SPOT {spot}")
            axis.set_xlabel("Recorded potential (V)")
            axis.set_ylabel("Band position descriptor (cm-1)")
            axis.legend()
            axis.grid(alpha=0.2)
        for index in range(len(spots), nrows * columns):
            axes.flat[index].set_visible(False)
        canvas.print_png(str(path))
        figure.clear()


def _write_v2_figure(
    path: Path, records: Sequence[Mapping[str, Any]], window: str, background: str,
    *, supplementary: bool = False,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .plotting import MATPLOTLIB_LOCK

    spots = sorted({row["spot_id"] for row in records})
    if not spots:
        raise ValueError("No SPOT records are available for the band-observable figure.")
    descriptors = [
        ("C", "Centroid (cm-1)", "#0072B2", background),
        ("A", "Area (native intensity * cm-1)", "#D55E00", background),
    ] if not supplementary else [
        ("M2_signed", "Signed second moment ((cm-1)^2)", "#0072B2", "B_none"),
        ("M2_signed", "Signed second moment ((cm-1)^2)", "#D55E00", "B_endpoint"),
        ("R_core", "Inner/full signed area ratio", "#009E73", "B_none"),
    ]
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=(5.5 * len(descriptors), 3.4 * len(spots)), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(len(spots), len(descriptors), squeeze=False)
        for index, spot in enumerate(spots):
            for column, (name, units, color, column_background) in enumerate(descriptors):
                primary = [
                    row for row in records if row["spot_id"] == spot and row["window"] == window
                    and row["background"] == column_background and row["potential_v"] is not None
                ]
                axis = axes[index, column]
                valid = [row for row in primary if row[name] is not None]
                with_se = [row for row in valid if row[f"{name}_se"] is not None]
                without_se = [row for row in valid if row[f"{name}_se"] is None]
                axis.errorbar(
                    [row["potential_v"] for row in with_se], [row[name] for row in with_se],
                    yerr=[row[f"{name}_se"] for row in with_se], fmt="o", color=color, capsize=3,
                )
                axis.plot(
                    [row["potential_v"] for row in without_se], [row[name] for row in without_se],
                    "o", color=color,
                )
                failed = [row for row in primary if row[name] is None]
                axis.set_title(f"SPOT {spot}: {name} ({column_background}, {window}); unavailable {len(failed)}/{len(primary)}")
                if failed:
                    axis.text(
                        0.02, 0.02,
                        "\n".join(f'{row["potential_v"]:g} V: {row[f"{name}_reason"]}' for row in failed),
                        transform=axis.transAxes, fontsize=8, va="bottom",
                    )
                axis.set_xlabel("Recorded potential (V)")
                axis.set_ylabel(units)
                axis.grid(alpha=0.2)
        canvas.print_png(str(path))
        figure.clear()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--analysis-type", required=True, choices=("nir",))
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--shape-sidecar-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--protocol-version", choices=("v1", "v2", "v2.1"), default="v1")
    args = parser.parse_args(argv)
    published: list[Path] = []
    try:
        output = _output_directory(args.output_dir)
        parent = Path(args.analysis_plan).expanduser().resolve(strict=True)
        parent_before = file_sha256(parent)
        try:
            context = load_sensitivity_inputs(parent, args.base_dir, args.analysis_type, args.region_id)
            if context.parent_plan_file_sha256 != parent_before:
                raise ValueError("Loader parent plan hash differs from the CLI input hash.")
            shape_path = (
                Path(args.shape_sidecar_dir).expanduser().resolve(strict=True)
                / "shape_sensitivity.json"
            )
            shape_hash = file_sha256(shape_path)
            shape = json.loads(shape_path.read_text(encoding="utf-8"))
            records = (
                evaluate_records(context, protocol_version=args.protocol_version)
                if args.protocol_version in ("v2", "v2.1") else evaluate_records(context)
            )
            slopes = (
                slope_rows(records, protocol_version=args.protocol_version)
                if args.protocol_version in ("v2", "v2.1") else slope_rows(records)
            )
            payload: Row = {
                "schema": "model_independent_band_observables", "schema_version": 1,
                "windows_cm1": WINDOWS, "backgrounds": BACKGROUNDS,
                "uncertainty_model": "independent native-point noise; conditional propagation",
                "correlated_noise_modelled": False, "half_height_point_set_held_fixed": True,
                "inference_allowed": False, "records": records, "slopes": slopes,
                "comparison": comparison_rows(slopes, shape),
            }
            if args.protocol_version in ("v2", "v2.1"):
                from .pipeline import _thaw_staged_json

                plan = getattr(context, "plan", None)
                mask_records = []
                for record_id, x, mask in zip(
                    context.inputs.record_ids, context.inputs.x_values,
                    context.inputs.fit_masks, strict=True,
                ):
                    members = [row for row in records if row["record_id"] == record_id]
                    source = context.records_by_id.get(record_id)
                    native = (
                        np.searchsorted(np.sort(np.asarray(source.wavenumbers, dtype=float)), x)
                        if source is not None else np.arange(x.size)
                    )
                    mask_records.append({
                        "record_id": record_id,
                        **{key: members[0][key] for key in (
                            "acquisition_grid_sha256", "native_indices_sha256", "active_mask_sha256",
                        )},
                        "masked_indices": native[~mask].tolist(),
                        "missing_indices": sorted({
                            index for row in members for index in row["missing_indices"]
                        }),
                        "support_status": {
                            row["window"]: row["support_status"] for row in members
                        },
                        "withholding_reasons": [
                            {"window": row["window"], "background": row["background"],
                             "observable": name, "reason": row[f"{name}_reason"]}
                            for row in members
                            for name in ("A", "C", "C_half", "P", *(
                                FRACTIONS if row["window"] == "W_full" else ()
                            ), *(supplementary_observables(row["window"], row["background"])
                                 if args.protocol_version == "v2.1" else ()))
                            if row[f"{name}_reason"] is not None
                        ],
                    })
                generator_sha256 = file_sha256(Path(__file__).resolve().parent / "pipeline.py")
                payload.update({
                    "schema_version": 2, "protocol_version": args.protocol_version,
                    "protocol_path": str(V2_PROTOCOL_PATH),
                    "protocol_sha256": (
                        file_sha256(V2_PROTOCOL_PATH) if V2_PROTOCOL_PATH.is_file() else "pending"
                    ),
                    "decision_path": str(DECISION_PATH), "decision_sha256": file_sha256(DECISION_PATH),
                    "fractions": FRACTIONS, "fraction_0_50_alias": "C_half",
                    "primary_descriptor": {"window": "W_full", "background": "B_none", "observable": "C"},
                    "default_slope_summary": "OLS with intercept",
                    "sensitivity_slope_summary": "WLS with intercept; conditional on supplied SE model",
                    "common_record_comparison": common_record_comparison_rows(
                        records, protocol_version=args.protocol_version,
                    ),
                    "peak_failures": peak_failure_rows(records),
                    "preprocessing_provenance": (
                        _thaw_staged_json(plan.preprocessing_provenance) if plan is not None else None
                    ),
                    "baseline_provenance": _thaw_staged_json(
                        getattr(context.inputs, "baseline_provenance", {})
                    ),
                    "noise_estimation": "first_difference_mad_sigma(corrected[fit_mask])",
                    "mask_policy": {
                        "mask_policy_id": "staged_region_inclusive_bounds_min_points",
                        "mask_policy_version": 1,
                        "mask_parameters": {
                            "region_id": context.region.region_id,
                            "region_bounds_cm1": list(context.region.bounds_cm1),
                            "minimum_region_points":
                            context.plan.acquisition_profile.region_search.minimum_region_points,
                            "minimum_region_points_source":
                            "$.acquisition_profile.region_search.minimum_region_points",
                        },
                        "mask_generator": {
                            "module": "sers_core.pipeline", "function": "_build_staged_region_input",
                            "rule_source_commit": "6bc1cb1", "code_sha256": generator_sha256,
                        },
                        "mask_generator_code_sha256": generator_sha256,
                        "parent_plan_mask_policy": "absent_as_explicit_serialized_field",
                        "descriptor_support_policy": {
                            "complete_nominal_window_required": True,
                            "masked_or_missing_in_window": "withhold_window_observables",
                            "acquisition_grid_unbound": "withhold_window_observables",
                            "no_gap_bridging": True, "no_primary_fallback": True,
                        },
                        "array_hash_encoding": {
                            "acquisition_grid_sha256": "ascending native grid; little-endian float64 bytes",
                            "native_indices_sha256": "context-to-acquisition indices; little-endian int64 bytes",
                            "active_mask_sha256": "context mask; uint8 bytes (0=False, 1=True)",
                        },
                        "masked_indices_scope": "context samples on the acquisition grid",
                        "missing_indices_scope": "reporting windows; absent samples or non-finite admitted intensity",
                        "records": mask_records,
                    },
                })
                if args.protocol_version == "v2.1":
                    payload.update({
                        "base_protocol_path": str(V2_PROTOCOL_PATH),
                        "base_protocol_sha256": file_sha256(V2_PROTOCOL_PATH),
                        "protocol_path": str(V2_1_PROTOCOL_PATH),
                        "protocol_sha256": file_sha256(V2_1_PROTOCOL_PATH),
                        "supplementary_descriptors": [
                            {"window": window, "background": background, "observable": name,
                             "units": "(cm-1)^2" if name == "M2_signed" else "dimensionless"}
                            for window in WINDOWS for background in BACKGROUNDS
                            for name in supplementary_observables(window, background)
                        ],
                        "supplementary_4ab_status": "post-hoc exploratory",
                        "core_ratio_covariance": "shared native-point trapezoid area gradients",
                    })
            json.dumps(payload, allow_nan=False, sort_keys=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".band-observables-", dir=output.parent) as temporary:
                staging = Path(temporary)
                _write_json(staging / "band_observables.json", payload)
                write_csv(staging / "records.csv", records)
                write_csv(staging / "slopes.csv", slopes)
                write_csv(
                    staging / "comparison.csv",
                    [*payload["comparison"], *payload["common_record_comparison"]]
                    if args.protocol_version in ("v2", "v2.1") else payload["comparison"],
                )
                figure_options = (
                    {"protocol_version": args.protocol_version}
                    if args.protocol_version in ("v2", "v2.1") else {}
                )
                write_figure(staging / "band_observables.png", records, **figure_options)
                write_figure(
                    staging / "band_observables_inner_endpoint.png", records,
                    window="W_inner", background="B_endpoint",
                    **figure_options,
                )
                if args.protocol_version == "v2.1":
                    _write_v2_figure(
                        staging / "band_observables_supplementary.png", records,
                        "W_full", "B_none", supplementary=True,
                    )
                with (staging / "band_observables_summary.md").open(
                    "x", encoding="utf-8", newline="\n",
                ) as stream:
                    stream.write(render_summary_markdown(payload))
                assert_parent_plan_unchanged(parent, parent_before)
                if file_sha256(shape_path) != shape_hash:
                    raise ValueError("Shape sidecar JSON bytes changed during report generation.")
                manifest: Row = {
                    "schema": payload["schema"], "schema_version": 1,
                    "protocol_path": str(PROTOCOL_PATH), "protocol_sha256": file_sha256(PROTOCOL_PATH),
                    "parent_plan_path": str(parent),
                    "parent_plan_sha256_before": parent_before,
                    "parent_plan_sha256_after": file_sha256(parent),
                    "shape_sidecar_json_path": str(shape_path),
                    "shape_sidecar_json_sha256": shape_hash,
                    "code_commit": subprocess.run(
                        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                        cwd=Path(__file__).resolve().parent.parent,
                    ).stdout.strip(),
                    "library_versions": {
                        "python": platform.python_version(),
                        **{name: version(name) for name in ("numpy", "scipy", "pybaselines", "matplotlib")},
                    },
                    "analysis_type": args.analysis_type, "base_dir": str(Path(args.base_dir).resolve()),
                    "region_id": args.region_id,
                    "record_ids": list(context.inputs.record_ids),
                }
                if args.protocol_version in ("v2", "v2.1"):
                    manifest.update({
                        "schema_version": 2, "protocol_version": args.protocol_version,
                        **{key: payload[key] for key in (
                            "protocol_path", "protocol_sha256", "decision_path", "decision_sha256",
                            "mask_policy",
                        )},
                        "code_sha256": {
                            name: file_sha256(Path(__file__).resolve().parent / name)
                            for name in ("band_observables.py", "band_observables_cli.py")
                        },
                    })
                    if args.protocol_version == "v2.1":
                        manifest.update({
                            key: payload[key] for key in (
                                "base_protocol_path", "base_protocol_sha256",
                                "supplementary_descriptors", "supplementary_4ab_status",
                                "core_ratio_covariance",
                            )
                        })
                _write_json(staging / "manifest.json", manifest)
                assert_parent_plan_unchanged(parent, parent_before)
                output.mkdir(exist_ok=True)
                _output_directory(output)
                for asset in sorted(staging.iterdir()):
                    destination = output / asset.name
                    asset.rename(destination)
                    published.append(destination)
        finally:
            assert_parent_plan_unchanged(parent, parent_before)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        for asset in published:
            asset.unlink()
        print(f"band observables: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
