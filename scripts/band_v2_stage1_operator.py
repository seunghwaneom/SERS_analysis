#!/usr/bin/env python3
"""Run the frozen noise-free Stage 1 band-descriptor characterization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sers_core import band_observables as band
from sers_core.background_sensitivity import (
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from sers_core.fitters import _component_fwhm_cm1
from sers_core.models import composite_pseudo_voigt

PREREGISTRATION = ROOT / "docs/protocols/band-descriptor-v2-characterization.md"
CENTER = 2225.5
HEIGHT = 1000.0
FWHM = 15.0
ETA = 0.3
DELTAS = (-3.0, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 3.0)
PHASES = (0.0, 0.25, 0.5, 0.75)
Row = dict[str, Any]


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    parameters: Row
    y: np.ndarray
    mask: np.ndarray
    phase: float = 0.0
    delta: float | None = None
    diagnostic: str | None = None


def signal(
    x: np.ndarray, sigma: float, *, center: float = CENTER,
    height: float = HEIGHT, asymmetry: float = 0.0, eta: float = ETA,
) -> np.ndarray:
    return composite_pseudo_voigt(
        x, np.asarray([height, center, sigma, eta, asymmetry]),
        family="asymmetric_pseudo_voigt", component_count=1,
    )


def native_spacing(x: np.ndarray) -> tuple[float, tuple[float, float]]:
    """Use the actual native interval that brackets the unphased center."""
    right = int(np.searchsorted(x, CENTER, side="right"))
    if not 0 < right < x.size:
        raise ValueError("The Stage 1 native grid must bracket the base center.")
    return float(x[right] - x[right - 1]), (float(x[right - 1]), float(x[right]))


def cases(x: np.ndarray, mask: np.ndarray, sigma: float, spacing: float) -> list[Case]:
    result = []
    for phase in PHASES:
        for delta in DELTAS:
            result.append(Case(
                f"translation_phase_{phase:g}_delta_{delta:+g}", "translation",
                {"delta_cm1": delta, "phase_native_spacings": phase},
                signal(x, sigma, center=CENTER + phase * spacing + delta),
                mask, phase=phase, delta=delta,
            ))
    for factor in (0.8, 0.9, 1.1, 1.25):
        for constraint in ("fixed_height", "fixed_area"):
            height = HEIGHT if constraint == "fixed_height" else HEIGHT / factor
            result.append(Case(
                f"width_{constraint}_{factor:g}", "width",
                {"fwhm_factor": factor, "constraint": constraint, "height": height},
                signal(x, sigma * factor, height=height), mask,
            ))
    for asymmetry in (-0.3, -0.15, 0.15, 0.3):
        result.append(Case(
            f"asymmetry_{asymmetry:+g}", "asymmetry", {"asymmetry": asymmetry},
            signal(x, sigma, asymmetry=asymmetry), mask,
        ))
    for separation in (3.0, 6.0, 10.0):
        for fraction in (0.2, 0.35, 0.5, 0.65, 0.8):
            parameters = np.asarray([
                HEIGHT * (1.0 - fraction), CENTER - separation / 2, sigma, ETA, 0.0,
                HEIGHT * fraction, CENTER + separation / 2, sigma, ETA, 0.0,
            ])
            result.append(Case(
                f"two_components_s_{separation:g}_r_{fraction:g}", "two_components",
                {"separation_cm1": separation, "high_component_area_fraction": fraction},
                composite_pseudo_voigt(
                    x, parameters, family="asymmetric_pseudo_voigt", component_count=2,
                ), mask,
            ))
    base = signal(x, sigma)
    for fraction in (-0.05, -0.02, 0.02, 0.05):
        result.append(Case(
            f"constant_background_{fraction:+g}", "constant_background",
            {"height_fraction": fraction}, base + HEIGHT * fraction, mask,
        ))
    lower, upper = band.WINDOWS["W_full"]
    for fraction in (-0.05, -0.02, 0.02, 0.05):
        background = HEIGHT * fraction * (x - (lower + upper) / 2) / (upper - lower)
        result.append(Case(
            f"linear_background_{fraction:+g}", "linear_background",
            {"end_to_end_height_fraction": fraction},
            base + background, mask,
        ))
    for factor in (0.5, 2.0):
        for background in (0.0, 0.05):
            result.append(Case(
                f"scaling_{factor:g}_constant_{background:g}", "scaling",
                {"intensity_factor": factor, "fixed_background_height_fraction": background},
                factor * base + HEIGHT * background, mask,
            ))
    result.extend([
        Case(
            "interaction_translation_width", "interaction",
            {"delta_cm1": 1.0, "fwhm_factor": 1.1},
            signal(x, sigma * 1.1, center=CENTER + 1.0), mask,
        ),
        Case(
            "interaction_translation_asymmetry", "interaction",
            {"delta_cm1": 1.0, "asymmetry": 0.15},
            signal(x, sigma, center=CENTER + 1.0, asymmetry=0.15), mask,
        ),
        Case(
            "interaction_scaling_background", "interaction",
            {"intensity_factor": 2.0, "fixed_background_height_fraction": 0.05},
            2.0 * base + HEIGHT * 0.05, mask,
        ),
    ])
    middle = int(np.argmin(abs(x - CENTER)))
    middle_mask = mask.copy()
    middle_mask[middle] = False
    result.append(Case(
        "degenerate_masked_middle", "degenerate", {"masked_x_cm1": float(x[middle])},
        base, middle_mask, diagnostic="One in-window native point is masked.",
    ))
    spike = np.zeros(x.size)
    spike[middle] = HEIGHT
    result.append(Case(
        "degenerate_one_point_run", "degenerate", {"maximum_x_cm1": float(x[middle])},
        spike, mask, diagnostic="Only the maximum is above each fraction threshold.",
    ))
    left = int(np.argmin(abs(x - (CENTER - 5.0))))
    right = int(np.argmin(abs(x - (CENTER + 5.0))))
    if left < 1 or right + 1 >= x.size or right - left < 4:
        raise ValueError("The native grid cannot express the registered disconnected-run diagnostic.")
    for tied in (False, True):
        y = np.zeros(x.size)
        y[left - 1:left + 2] = (800.0, 1000.0, 800.0)
        y[right - 1:right + 2] = (800.0, 1000.0, 800.0) if tied else (800.0, 900.0, 800.0)
        result.append(Case(
            "degenerate_exact_maximum_ties" if tied else "degenerate_disconnected_runs",
            "degenerate", {"left_maximum_x_cm1": float(x[left]),
                           "right_maximum_x_cm1": float(x[right])},
            y, mask, diagnostic=(
                "Two exact global maxima: v2 selects the first ascending native coordinate."
                if tied else "Two disconnected above-threshold runs: only the global-maximum run is selected."
            ),
        ))
    result.append(Case(
        "degenerate_near_zero_positive_area", "degenerate",
        {"peak_height": 1e-200}, base * (1e-200 / HEIGHT), mask,
        diagnostic="Positive area at peak height 1e-200; no new area cutoff is introduced.",
    ))
    return result


def descriptors(
    x: np.ndarray, y: np.ndarray, mask: np.ndarray,
    native_indices: np.ndarray, acquisition_grid: np.ndarray,
) -> dict[tuple[str, str, str], Row]:
    result = {}
    for row in band.evaluate_record(
        x, y, 0.0, mask, protocol_version="v2",
        native_indices=native_indices, acquisition_grid=acquisition_grid,
    ):
        names = ("A", "C", "P", *(band.FRACTIONS if row["window"] == "W_full" else ()))
        for name in names:
            result[row["window"], row["background"], name] = {
                "value": row[name], "refusal_reason": row[f"{name}_reason"],
                "value_se": row[f"{name}_se"], "se_reason": row[f"{name}_se_reason"],
                "flag": row[f"{name}_flag"],
                "n_window_points": row["n_points"],
                "n_expected_points": row["n_expected_points"],
                "n_masked_points": row["n_masked_points"],
                "n_missing_points": row["n_missing_points"],
                "complete_window_support": row["complete_window_support"],
                "support_reason": row["support_reason"],
                "sampled_lower_cm1": row["sampled_lower_cm1"],
                "sampled_upper_cm1": row["sampled_upper_cm1"],
                "endpoint_left_native_indices": row["endpoint_left_native_indices"],
                "endpoint_right_native_indices": row["endpoint_right_native_indices"],
                "endpoint_line_cm1_intensity": row["endpoint_line_cm1_intensity"],
                **{
                    f"selected_{field}": row.get(f"{name}_{field}")
                    for field in (
                        "fraction", "first_native_index", "last_native_index",
                        "first_x_cm1", "last_x_cm1", "n_points",
                        "maximum_x_cm1", "maximum_native_index", "maximum_tie_count",
                        "maximum_tied", "boundary_contact",
                        "left_boundary_contact", "right_boundary_contact",
                    )
                },
            }
    return result


def characterize(
    x: np.ndarray, fit_mask: np.ndarray | None = None, *,
    native_indices: np.ndarray | None = None,
    acquisition_grid: np.ndarray | None = None,
) -> tuple[list[Row], Row]:
    """Evaluate exactly the registered families; no real intensities are used."""
    x = np.asarray(x, dtype=float)
    mask = np.ones(x.size, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    native = np.arange(x.size) if native_indices is None else native_indices
    grid = x if acquisition_grid is None else acquisition_grid
    sigma = FWHM / _component_fwhm_cm1(1.0, ETA, 0.0)
    spacing, interval = native_spacing(x)
    baselines = {
        phase: descriptors(
            x, signal(x, sigma, center=CENTER + phase * spacing), mask, native, grid,
        )
        for phase in PHASES
    }
    rows = []
    all_cases = cases(x, mask, sigma, spacing)
    for case in all_cases:
        for (window, background, name), measurement in descriptors(
            x, case.y, case.mask, native, grid,
        ).items():
            reference = baselines[case.phase][window, background, name]
            value, base_value = measurement["value"], reference["value"]
            change = None if value is None or base_value is None else value - base_value
            coefficient = (
                change / case.delta
                if change is not None and case.delta is not None and case.delta != 0.0
                else None
            )
            rows.append({
                "case_id": case.case_id, "family": case.family,
                "parameters": case.parameters, "phase_native_spacings": case.phase,
                "phase_shift_cm1": case.phase * spacing, "delta_cm1": case.delta,
                "window": window, "background": background, "descriptor": name,
                "alias": "C_half" if name == "C_f_0_50" else None,
                "units": "native intensity * cm-1" if name == "A" else "cm-1",
                **measurement, "base_value": base_value,
                "base_refusal_reason": reference["refusal_reason"],
                "change": change,
                "change_reason": measurement["refusal_reason"] or reference["refusal_reason"],
                "response_coefficient": coefficient,
                "response_reason": (
                    "undefined_at_zero_delta" if case.delta == 0.0
                    else measurement["refusal_reason"] or reference["refusal_reason"]
                    if case.delta is not None else "not_a_translation"
                ),
                "diagnostic": case.diagnostic,
            })
    return rows, {
        "base_height": HEIGHT, "base_center_cm1": CENTER, "base_fwhm_cm1": FWHM,
        "base_eta": ETA, "base_asymmetry": 0.0, "base_sigma_cm1": sigma,
        "fwhm_helper": "sers_core.fitters._component_fwhm_cm1",
        "verified_base_fwhm_cm1": _component_fwhm_cm1(sigma, ETA, 0.0),
        "phase_spacing_cm1": spacing, "phase_spacing_interval_cm1": list(interval),
        "case_count": len(all_cases), "descriptor_row_count": len(rows),
        "noise_sigma": 0.0, "random_seeds": [], "replicates": 1,
    }


def software_checks(rows: Sequence[Row]) -> Row:
    """Only the two correctness tolerances specified in the pre-registration."""
    zero = [row for row in rows if row["family"] == "translation" and row["delta_cm1"] == 0]
    evaluable = [row for row in zero if row["change"] is not None]
    zero_max = max((abs(row["change"]) for row in evaluable), default=None)
    zero_pass = zero_max is not None and zero_max <= 1e-9
    # A pseudo-Voigt with eta=0 is Gaussian. At +/-1000 cm-1 its tails
    # underflow to zero, so it is numerically fully contained on this grid.
    wide = CENTER + np.arange(-4000, 4001, dtype=float) * 0.25
    sigma = FWHM / _component_fwhm_cm1(1.0, 0.0, 0.0)
    indices = np.arange(wide.size)
    noise = np.zeros(wide.size)
    base = band._centroid_v2(wide, signal(wide, sigma, eta=0.0), noise, indices, None)
    translations = []
    for delta in DELTAS:
        measured = band._centroid_v2(
            wide, signal(wide, sigma, center=CENTER + delta, eta=0.0),
            noise, indices, None,
        )
        change = (
            measured.value - base.value
            if measured.value is not None and base.value is not None else None
        )
        error = abs(change - delta) if change is not None else None
        translations.append({
            "delta_cm1": delta, "change_cm1": change, "absolute_error_cm1": error,
            "refusal_reason": measured.reason or base.reason,
            "passed": error is not None and error <= 1e-6,
        })
    wide_max = max(
        (row["absolute_error_cm1"] for row in translations if row["absolute_error_cm1"] is not None),
        default=None,
    )
    wide_pass = all(row["passed"] for row in translations)
    return {
        "passed": zero_pass and wide_pass,
        "zero_perturbation": {
            "passed": zero_pass, "tolerance": 1e-9,
            "n_rows": len(zero), "n_evaluable": len(evaluable),
            "maximum_absolute_change": zero_max,
            "refusals": [
                {key: row[key] for key in (
                    "phase_native_spacings", "window", "background", "descriptor",
                    "refusal_reason", "base_refusal_reason",
                )}
                for row in zero if row["change"] is None
            ],
        },
        "contained_symmetric_translation": {
            "passed": wide_pass, "tolerance_cm1": 1e-6,
            "maximum_absolute_error_cm1": wide_max,
            "kernel": "sers_core.band_observables._centroid_v2 (same kernel as protocol_version=v2)",
            "grid_bounds_cm1": [float(wide[0]), float(wide[-1])],
            "grid_spacing_cm1": 0.25, "grid_point_count": wide.size,
            "signal_family": "asymmetric_pseudo_voigt", "eta": 0.0, "asymmetry": 0.0,
            "fwhm_cm1": FWHM, "sigma_cm1": sigma,
            "containment": "Gaussian tails are numerically zero at both grid endpoints for every delta.",
            "translations": translations,
        },
    }


def _table(headers: Sequence[Any], values: Sequence[Sequence[Any]]) -> list[str]:
    def line(items: Sequence[Any]) -> str:
        return "| " + " | ".join(str(item).replace("|", "\\|") for item in items) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in values), ""]


def _number(value: Any, reason: Any = None) -> str:
    return f"{value:.10g}" if value is not None else f"unavailable ({reason})"


def summary(rows: Sequence[Row], metadata: Row, checks: Row) -> str:
    lines = [
        "# Stage 1 - native-grid operator characterization", "",
        "Descriptive only. No scientific acceptance criteria, correction, descriptor selection, "
        "mechanism inference, or holdout access.", "",
        f"Grid source: `{metadata['grid_source_record_id']}`.",
        f"Grid: {metadata['grid_point_count']} points inside [2195, 2256] cm-1; "
        f"{metadata['grid_masked_point_count']} masked.",
        f"Base sigma: {metadata['base_sigma_cm1']:.16g} cm-1; "
        f"FWHM: {metadata['verified_base_fwhm_cm1']:.16g} cm-1.",
        f"Phase spacing: {metadata['phase_spacing_cm1']:.16g} cm-1.",
        f"{metadata['case_count']} cases; {len(rows)} descriptor rows.", "",
        "## Translation response coefficients (change / delta)", "",
        "Finite-response curves at every registered phase. Delta=0 has zero change; "
        "its coefficient is undefined. Area coefficients have native intensity * cm-1 / cm-1 units; "
        "position coefficients have cm-1 / cm-1 units.", "",
    ]
    keys = list(dict.fromkeys((row["window"], row["background"], row["descriptor"]) for row in rows))
    translation = {
        (row["window"], row["background"], row["descriptor"],
         row["phase_native_spacings"], row["delta_cm1"]): row
        for row in rows if row["family"] == "translation"
    }
    for window, background, descriptor in keys:
        lines.extend((f"### {descriptor} / {window} / {background}", ""))
        lines.extend(_table(
            ["Phase (native spacings)", *[f"{delta:+g}" for delta in DELTAS]],
            [
                [phase, *[
                    _number(
                        translation[window, background, descriptor, phase, delta]["response_coefficient"],
                        translation[window, background, descriptor, phase, delta]["response_reason"],
                    )
                    for delta in DELTAS
                ]]
                for phase in PHASES
            ],
        ))
    for family in ("width", "asymmetry", "two_components", "constant_background",
                   "linear_background", "scaling", "interaction"):
        members = [row for row in rows if row["family"] == family]
        lines.extend((f"## {family} - change versus clean unperturbed base", ""))
        for window in band.WINDOWS:
            names = ("A", "C", "P", *(band.FRACTIONS if window == "W_full" else ()))
            for background in band.BACKGROUNDS:
                selected = [
                    row for row in members if row["window"] == window and row["background"] == background
                ]
                case_ids = list(dict.fromkeys(row["case_id"] for row in selected))
                by_key = {(row["case_id"], row["descriptor"]): row for row in selected}
                lines.extend((f"### {window} / {background}", ""))
                lines.extend(_table(
                    ("Case", *names),
                    [
                        [case_id, *[
                            _number(by_key[case_id, name]["change"], by_key[case_id, name]["change_reason"])
                            for name in names
                        ]]
                        for case_id in case_ids
                    ],
                ))
    lines.extend(("## Degenerate-case refusals and diagnostics", ""))
    lines.extend(_table(
        ("Case", "Window", "Background", "Descriptor", "Value", "Refusal / flag",
         "Selected bounds (cm-1)", "Run n", "Maximum ties"),
        [
            [
                row["case_id"], row["window"], row["background"], row["descriptor"],
                _number(row["value"], row["refusal_reason"]),
                row["refusal_reason"] or row["flag"] or "none",
                f"{row['selected_first_x_cm1']} .. {row['selected_last_x_cm1']}",
                row["selected_n_points"], row["selected_maximum_tie_count"],
            ]
            for row in rows if row["family"] == "degenerate"
        ],
    ))
    lines.extend((
        "## Software checks", "",
        f"Software checks passed: {checks['passed']}. "
        f"Zero-perturbation maximum |change|: {checks['zero_perturbation']['maximum_absolute_change']}. "
        "Contained symmetric translation maximum error: "
        f"{checks['contained_symmetric_translation']['maximum_absolute_error_cm1']} cm-1.", "",
        "Every value, change, refusal, run membership diagnostic and endpoint anchor is in "
        "`stage1_values.csv`. Interpretations are recorded in `README.md`.", "",
    ))
    return "\n".join(lines)


def readme(metadata: Row) -> str:
    return f"""# Stage 1 operator characterization

The frozen pre-registration is `{PREREGISTRATION.relative_to(ROOT).as_posix()}`.
`stage1_values.csv` contains {metadata['descriptor_row_count']} rows for
{metadata['case_count']} cases. `stage1_summary.md` contains every translation
response curve and all other perturbation changes.

## Interpretations

1. Stage 1 is deterministic and noise-free: one analytic evaluation per case,
   noise sigma 0, no noise realizations and no random seed. R=50 and the seeds
   in the pre-registration belong only to Stage 2, which is not run here.
2. "First 4AB record (SPOT A, -0.6 V)" means the first matching record in the
   frozen loader's record order. Grid source: `{metadata['grid_source_record_id']}`.
   Native coordinates and the fit mask are sliced to inclusive [2195, 2256].
   Full sorted acquisition coordinates and their native indices are passed to
   the v2 support checker; no missing or masked sample is dropped or repaired.
3. Native spacing for pixel phase means the actual interval bracketing 2225.5:
   {metadata['phase_spacing_interval_cm1']}, spacing
   {metadata['phase_spacing_cm1']:.16g} cm-1. Each phase shifts the base center
   by that spacing times 0, 0.25, 0.5 or 0.75. All other families use phase 0.
4. The asymmetric model parameter order is [height, center, sigma, eta, a].
   `_component_fwhm_cm1(1, 0.3, 0)` gives the scale factor; sigma is
   15 divided by it: {metadata['base_sigma_cm1']:.16g} cm-1.
   Width factors multiply sigma, with eta 0.3 and a 0 held fixed.
5. "Fixed area" means full-real-axis analytic component area, not a
   window-dependent renormalization. Symmetric pseudo-Voigt area is
   height * sigma * ((1-eta)*sqrt(2*pi) + eta*pi). Fixed-area width
   changes divide height by the width factor. Two components retain base
   sigma, eta and a; heights are 1000*(1-r) and 1000*r at low/high centers.
   Thus r is the high-wavenumber component's area fraction, and total area
   equals the unperturbed base's full-real-axis area.
6. Asymmetry changes only a: center, height, sigma and eta remain at base
   values. No compensating adjustment of FWHM or finite-window area is made.
7. A linear background has zero at the W_full midpoint 2225.6, and equals
   fraction*1000*(x-2225.6)/51.2. Thus its nominal W_full end-to-end change
   is exactly the registered fraction of base height, with no extra offset.
   Constant background is fraction*1000.
8. Scaling multiplies only the base signal. The +0.05 constant background
   is a fixed +50 added after scaling. Changes always use the clean
   unperturbed base on the same grid and phase, including cases with a
   background. The x2/+0.05 case is retained both in scaling and interactions
   as separately registered rows; no case is deduplicated.
9. The requested descriptors are A, C and P on both windows/backgrounds,
   plus C_f 0.25/0.50/0.75 on W_full/backgrounds: 18 per case. C_f_0_50 is
   labelled as the C_half alias. C_half on W_inner is not an additional
   requested descriptor. Endpoint means and fraction runs are recomputed
   for every case by the v2 implementation. Signed intensities are retained.
10. Translation response coefficient is change/delta only for nonzero
    registered translation deltas. At delta=0 it is unavailable with
    `undefined_at_zero_delta`; no derivative is inferred or fitted.
11. Degenerate-case signals are not specified numerically by the protocol.
    The masked middle point is the native coordinate closest to 2225.5.
    The one-point run is a single height-1000 sample there, zero elsewhere.
    Disconnected runs are three points nearest 2220.5 and 2230.5, with
    intensities [800,1000,800] and [800,900,800], zero elsewhere.
    Exact ties use [800,1000,800] for both runs. The near-zero case is the
    base signal rescaled to peak height 1e-200. The original fit mask is
    retained for every diagnostic, with one additional mask for the
    masked-middle case. Refusals and diagnostics are reported unchanged,
    including evaluable tiny positive area; no new tolerance is added.
12. A nonzero-Lorentzian-tail pseudo-Voigt cannot be fully contained on
    any finite grid. The software-only containment check therefore uses
    the same analytic model with eta=0, a=0 and FWHM=15 (a Gaussian),
    on 8001 points from 1225.5 to 3225.5 at spacing 0.25. Its tails
    numerically underflow to zero for every registered delta. The v2
    centroid kernel is called directly because the public v2 record
    evaluator fixes W_full/W_inner rather than accepting a wide window.
    This is only the pre-registered software sanity check, not an added
    characterization scenario or a claim about W_full.

## Status and scope

- software_status: see `software_checks.json`; the CLI returns success only
  if the two pre-registered software tolerances pass.
- scientific_status: DESCRIPTIVE_ONLY, noise-free Stage 1; no scientific
  acceptance criterion or correction is applied.
- native_gui_status: NOT_EXERCISED; this deliverable is a CLI characterization.
- Open user decisions: none for Stage 1.
- Do not run Stage 2, open holdout, change the frozen protocol, change v2
  descriptor code, or interpret software PASS as scientific acceptance.
- Next-cycle candidates: none authorized by this Stage 1 task.
- The global session_handoff and graph index are not updated because the
  task explicitly forbids editing any existing repository file.
"""


def _write_json(path: Path, data: Row) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: Sequence[Row]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, sort_keys=True, allow_nan=False)
                if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        parser.error("Output directory must be NEW; never overwrite.")
    code_paths = {
        "sers_core/band_observables.py": ROOT / "sers_core/band_observables.py",
        "sers_core/background_sensitivity.py": ROOT / "sers_core/background_sensitivity.py",
        "sers_core/models.py": ROOT / "sers_core/models.py",
        "sers_core/fitters.py": ROOT / "sers_core/fitters.py",
        "scripts/band_v2_stage1_operator.py": Path(__file__).resolve(),
    }
    code_hashes = {name: file_sha256(path) for name, path in code_paths.items()}
    preregistration_hash = file_sha256(PREREGISTRATION)
    context = load_sensitivity_inputs(args.analysis_plan, args.base_dir, "nir", args.region_id)
    identities = {
        row.record_id: (row.spot_id, row.voltage)
        for matrix in context.matrices for row in matrix.rows
    }
    matching = [
        index for index, record_id in enumerate(context.inputs.record_ids)
        if identities.get(record_id) == ("A", -0.6)
    ]
    if not matching:
        parser.error("The frozen loader has no SPOT A, -0.6 V record.")
    index = matching[0]
    record_id = context.inputs.record_ids[index]
    full_x = np.asarray(context.inputs.x_values[index])
    selected = (full_x >= 2195.0) & (full_x <= 2256.0)
    x = full_x[selected]
    mask = np.asarray(context.inputs.fit_masks[index])[selected]
    acquisition = np.sort(np.asarray(context.records_by_id[record_id].wavenumbers, dtype=float))
    native = np.searchsorted(acquisition, x)
    rows, metadata = characterize(x, mask, native_indices=native, acquisition_grid=acquisition)
    metadata.update({
        "grid_source_record_id": record_id,
        "grid_point_count": x.size, "grid_masked_point_count": int(np.count_nonzero(~mask)),
        "region_id": args.region_id,
    })
    checks = software_checks(rows)
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    if file_sha256(PREREGISTRATION) != preregistration_hash:
        raise ValueError("Frozen pre-registration changed during characterization.")
    if any(file_sha256(code_paths[name]) != digest for name, digest in code_hashes.items()):
        raise ValueError("Characterization code changed during the run.")
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "stage1_values.csv", rows)
    _write_json(output / "software_checks.json", checks)
    _write_json(output / "native_grid.json", {
        "record_id": record_id, "region_id": args.region_id,
        "native_x_cm1": x.tolist(), "fit_mask": mask.tolist(),
        "native_indices": native.tolist(), "acquisition_grid_cm1": acquisition.tolist(),
    })
    (output / "stage1_summary.md").write_text(summary(rows, metadata, checks), encoding="utf-8")
    (output / "README.md").write_text(readme(metadata), encoding="utf-8")
    _write_json(output / "manifest.json", {
        "stage": 1, "protocol_version": "v2",
        "pre_registration_path": PREREGISTRATION.relative_to(ROOT).as_posix(),
        "pre_registration_sha256": preregistration_hash,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        ).strip(),
        "code_file_sha256s": code_hashes,
        "analysis_plan_path": str(context.parent_plan_path),
        "analysis_plan_sha256": context.parent_plan_file_sha256,
        "base_dir": str(Path(args.base_dir).resolve()),
        **metadata,
        "software_status": "PASS" if checks["passed"] else "FAIL",
        "scientific_status": "DESCRIPTIVE_ONLY",
        "native_gui_status": "NOT_EXERCISED",
        "artifacts_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.iterdir())
        },
    })
    print(json.dumps({
        "output_dir": str(output), "case_count": metadata["case_count"],
        "descriptor_row_count": len(rows), "software_checks": checks,
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
