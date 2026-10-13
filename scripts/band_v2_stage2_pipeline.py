#!/usr/bin/env python3
"""Run the frozen band-descriptor v2 Stage 2 characterization, report only."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sers_core.background_sensitivity import (
    SensitivityInputs,
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from sers_core.background_sensitivity_reporting import write_csv
from sers_core.band_observables import evaluate_record, slope_rows
from sers_core.fitters import _component_fwhm_cm1
from sers_core.models import composite_pseudo_voigt
from sers_core.pipeline import (
    _build_staged_region_input,
    _prepare_staged_working_records,
    _thaw_staged_json,
)
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.types import SpectralRecord

PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2-characterization.md"
POTENTIALS = np.asarray([-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0])
SCENARIOS = {
    1: "null",
    2: "translation",
    3: "asymmetry",
    4: "two_component_ratio",
    5: "intensity",
}
REPLICATES = 50
BASE_SIGMA = 15.0 / _component_fwhm_cm1(1.0, 0.3, 0.0)
Row = dict[str, Any]
INTERPRETATIONS = (
    "The assessed 4AB parent plan is supplied through the loader CLI. The source "
    "is its first SPOT A record at -0.6 V in candidate-record order; no other "
    "record supplies a simulated background or noise level.",
    "The plan's context range means selected-region bounds expanded by the frozen "
    "baseline context_pad_cm1 on each side. Raw native coordinates in that range "
    "are retained exactly; analytical signals and Gaussian draws use those "
    "coordinates, never a display/interpolated signal grid.",
    "The fixed background and input Gaussian sigma are respectively baseline_values "
    "and sigma_values for that record returned by load_sensitivity_inputs. This "
    "uses full-raw-range staged despiking and endpoint leveling, then context arPLS "
    "and first_difference_mad_sigma on the corrected region fit mask; it does not "
    "use the discovery-wide baseline or discovery-wide noise estimate.",
    "The synthetic raw record contains the context range only, as requested. The "
    "unchanged staged preprocessing therefore despikes and endpoint-levels that "
    "range before arPLS; the plan's enabled endpoint leveling is not omitted just "
    "because the abbreviated Stage 2 list mentions despike/arPLS/masks/noise. "
    "Its noise sigma is re-estimated independently at every potential.",
    "Translation is anchored to the base center at the first potential: "
    "center = 2225.5 + 1.5 * (V + 0.6). Asymmetry, ratio and height ramps are "
    "linear in (V + 0.6)/0.6, including both stated endpoints. Asymmetry varies "
    "only a, holding sigma, eta, height and center parameters fixed.",
    "The two-component high fraction refers to the higher-wavenumber component "
    "(2228.5 cm-1); the lower component is 2222.5 cm-1. Identical sigma/eta/a "
    "give heights 1000*(1-r) and 1000*r, preserving the analytic whole-profile "
    "area of the Stage 1 base. Truncated-window areas are not renormalized.",
    "Replicates are zero-indexed 0..49. One default_rng(20261013 + 1000*scenario "
    "+ replicate) is created per seven-potential series and consumed in ascending "
    "potential order, drawing one length-n_context Gaussian vector per record.",
    "C_f_0_50 is reported under its exact alias C_half. The preregistered fraction "
    "descriptors are evaluated only on W_full. A/C/P cover all four window and "
    "background combinations, giving 18 distinct descriptor conditions; the "
    "implementation's extra W_inner C_half output is not an extra scenario or "
    "reported descriptor condition.",
    "OLS and WLS use the unchanged v2 slope_rows all-eligible record policy. "
    "Refused values and nonpositive/unavailable SEs are excluded with reasons; "
    "an unavailable slope is not substituted by zero. No replicate is rerun.",
    "Across-replicate SD uses ddof=1. Means and RMSE use available slopes, and "
    "mean reported SE uses available SEs. RMSE uses translation slope 1.5 for "
    "scenario 2 and 0 otherwise for every descriptor, including A exactly as "
    "requested; A's intensity*cm-1/V units differ from that numerical reference. "
    "This is a reported numerical comparison, not a physical area-slope bias claim.",
    "The compact primary table uses W_full/B_none for C_half and A, beside primary "
    "C(W_full,B_none) and C(W_inner,B_endpoint). All preregistered conditions "
    "remain in the full tables and CSVs.",
    "Full-pipeline means preprocessing plus model-independent descriptors and "
    "OLS/WLS, not shape fitting or rediscovery. Only the in-memory candidate "
    "record identifiers/digests are replaced to route synthetic records through "
    "the exact _build_staged_region_input path; the frozen on-disk plan is unchanged.",
    "The script accepts the loader's --analysis-plan, --base-dir, --analysis-type "
    "and --region-id plus --output-dir NEW. Protocol v2 and R=50 are fixed for "
    "the real CLI run; R=2 is an injectable Python test seam, not a scientific CLI option.",
    "The project graph and shared session_handoff are not refreshed because the "
    "task forbids edits to existing repository files. The three statuses and "
    "next-action handoff are recorded in this new README instead.",
)


def scenario_signal(x: np.ndarray, scenario: int, potential: float) -> np.ndarray:
    """Analytical native-grid generator, with only the stated scenario change."""
    fraction = (float(potential) + 0.6) / 0.6
    height, center, asymmetry = 1000.0, 2225.5, 0.0
    if scenario == 2:
        center += 1.5 * (float(potential) + 0.6)
    elif scenario == 3:
        asymmetry = -0.15 + 0.30 * fraction
    elif scenario == 4:
        ratio = 0.3 + 0.4 * fraction
        return composite_pseudo_voigt(
            x, np.asarray([
                1000.0 * (1.0 - ratio), 2222.5, BASE_SIGMA, 0.3, 0.0,
                1000.0 * ratio, 2228.5, BASE_SIGMA, 0.3, 0.0,
            ]), family="asymmetric_pseudo_voigt", component_count=2,
        )
    elif scenario == 5:
        height *= 0.5 + fraction
    elif scenario != 1:
        raise ValueError("Only the five preregistered scenarios are defined.")
    return composite_pseudo_voigt(
        x, np.asarray([height, center, BASE_SIGMA, 0.3, asymmetry]),
        family="asymmetric_pseudo_voigt", component_count=1,
    )


def source_setup(context: SensitivityInputs) -> tuple[SpectralRecord, np.ndarray, np.ndarray, float]:
    record_id = next(
        record_id for record_id in context.inputs.record_ids
        if context.records_by_id[record_id].spot_letter == "A"
        and context.records_by_id[record_id].voltage == -0.6
    )
    source = context.records_by_id[record_id]
    index = context.inputs.record_ids.index(record_id)
    pad = context.plan.acquisition_profile.discovery.baseline.context_pad_cm1
    grid = np.sort(np.asarray(source.wavenumbers, dtype=float))
    grid = grid[
        (grid >= context.region.bounds_cm1[0] - pad)
        & (grid <= context.region.bounds_cm1[1] + pad)
    ]
    if not np.array_equal(grid, context.inputs.x_values[index]):
        raise ValueError("The staged baseline did not retain the raw native context grid.")
    background = np.asarray(context.inputs.baseline_values[index], dtype=float).copy()
    sigma = float(context.inputs.sigma_values[index][0])
    if background.shape != grid.shape or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("The source background and estimated noise must be finite and matching.")
    return source, grid, background, sigma


def run_characterization(
    context: SensitivityInputs, *, replicates: int = REPLICATES, progress: bool = False,
) -> tuple[list[Row], list[Row], list[Row]]:
    """Injectable fast-test seam; production calls always use the fixed R=50."""
    _, grid, background, sigma = source_setup(context)
    plan, config, region = context.plan, context.config, context.region
    assert plan.candidates is not None
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=plan.acquisition_profile.discovery.maximum_spacing_ratio,
    )
    all_slopes, all_records, preprocessing = [], [], []
    for scenario, scenario_name in SCENARIOS.items():
        for replicate in range(replicates):
            seed = 20261013 + 1000 * scenario + replicate
            rng = np.random.default_rng(seed)
            raw_records = [
                SpectralRecord(
                    filepath=f"synthetic/scenario-{scenario}/replicate-{replicate}/potential-{i}",
                    datetime=None, voltage=float(potential), suffix=i,
                    spot_folder="SPOTA1", spot_letter="A", wavenumbers=grid.copy(),
                    intensities=background + scenario_signal(grid, scenario, float(potential))
                    + rng.normal(0.0, sigma, grid.size),
                    metadata={"is_voltage_applied": True, "synthetic": True},
                )
                for i, potential in enumerate(POTENTIALS)
            ]
            synthetic_plan = replace(
                plan, candidates=replace(
                    plan.candidates, record_ids=tuple(record.filepath for record in raw_records),
                    record_digests=(),
                ),
            )
            working = _prepare_staged_working_records(
                raw_records, config, plan.acquisition_profile, cancel_check=None,
            )
            inputs = _build_staged_region_input(
                working, region, synthetic_plan, provider, cancel_check=None,
            )
            runs = cast(dict[str, Any], _thaw_staged_json(inputs.baseline_provenance))["records"]
            rows = []
            for i, raw in enumerate(raw_records):
                x = inputs.x_values[i]
                sigma_i = inputs.sigma_values[i]
                preprocessing.append({
                    "scenario": scenario, "scenario_name": scenario_name,
                    "replicate": replicate, "seed": seed, "potential_v": raw.voltage,
                    "record_id": raw.filepath, "raw_n": int(grid.size),
                    "context_n": int(x.size), "fit_n": int(inputs.fit_masks[i].sum()),
                    "estimated_noise_sigma": float(sigma_i[0]),
                    "despike_corrected_n": len(working[i].metadata["despike"]["corrected_indices"]),
                    "despike_input_sha256": working[i].metadata["despike"]["input_sha256"],
                    "despike_output_sha256": working[i].metadata["despike"]["output_sha256"],
                    "endpoint_leveling": working[i].metadata["endpoint_leveling"],
                    "baseline_run": runs[i],
                })
                for values in evaluate_record(
                    x, inputs.corrected_y_values[i], sigma_i, inputs.fit_masks[i],
                    protocol_version="v2", native_indices=np.searchsorted(grid, x),
                    acquisition_grid=grid,
                ):
                    row = {
                        "region_id": region.region_id, "spot_id": "A",
                        "record_id": raw.filepath, "potential_v": raw.voltage, **values,
                    }
                    rows.append(row)
                    names = ["A", "C", "P"]
                    if values["window"] == "W_full":
                        names += ["C_f_0_25", "C_half", "C_f_0_75"]
                    for name in names:
                        record_row = {
                            "scenario": scenario, "scenario_name": scenario_name,
                            "replicate": replicate, "seed": seed, "potential_v": raw.voltage,
                            "window": values["window"], "background": values["background"],
                            "descriptor": name, "value": values[name],
                            "se": values[f"{name}_se"], "reason": values[f"{name}_reason"],
                            "se_reason": values[f"{name}_se_reason"],
                            "flag": values[f"{name}_flag"],
                            "n_points": values["n_points"],
                            "n_expected_points": values["n_expected_points"],
                            "support_reason": values["support_reason"],
                            "estimated_noise_sigma": float(sigma_i[0]),
                            "endpoint_left_native_indices": values["endpoint_left_native_indices"],
                            "endpoint_right_native_indices": values["endpoint_right_native_indices"],
                            "endpoint_line_cm1_intensity": values["endpoint_line_cm1_intensity"],
                        }
                        if name.startswith("C_f") or name == "C_half":
                            for field in (
                                "first_native_index", "last_native_index", "first_x_cm1",
                                "last_x_cm1", "n_points", "maximum_x_cm1",
                                "maximum_tie_count", "boundary_contact",
                            ):
                                record_row[f"run_{field}"] = values[f"{name}_{field}"]
                        all_records.append(record_row)
            for slope in slope_rows(rows, protocol_version="v2"):
                name = slope["observable"]
                if not (name in ("A", "C", "P") or (
                    slope["window"] == "W_full" and name in ("C_half", "C_f_0_25", "C_f_0_75")
                )):
                    continue
                all_slopes.append({
                    "scenario": scenario, "scenario_name": scenario_name,
                    "replicate": replicate, "seed": seed, "descriptor": name,
                    "window": slope["window"], "background": slope["background"],
                    "units": slope["units"], "translation_slope": 1.5 if scenario == 2 else 0.0,
                    "ols_slope": slope["ols_slope"], "ols_se": slope["ols_se"],
                    "ols_reason": slope["ols_reason"], "ols_se_reason": slope["ols_se_reason"],
                    "wls_slope": slope["weighted_slope"], "wls_se": slope["weighted_se"],
                    "wls_reason": slope["weighted_reason"],
                    "wls_se_reason": slope["weighted_se_reason"],
                    "n_records": slope["n_records"], "n_ols": slope["n_ols"], "n_wls": slope["n_wls"],
                    "ols_record_refusals": slope["n_records"] - slope["n_ols"],
                    "wls_record_refusals": slope["n_records"] - slope["n_wls"],
                    "ols_exclusions": slope["ols_exclusions"],
                    "wls_exclusions": slope["weighted_exclusions"],
                })
            if progress and (replicate == 0 or (replicate + 1) % 10 == 0):
                print(f"PROGRESS scenario={scenario} replicate={replicate + 1}/{replicates}", flush=True)
    return all_slopes, all_records, preprocessing


def summarize(slopes: list[Row]) -> list[Row]:
    summaries = []
    keys = sorted({(r["scenario"], r["window"], r["background"], r["descriptor"]) for r in slopes})
    for scenario, window, background, name in keys:
        members = [r for r in slopes if (
            r["scenario"], r["window"], r["background"], r["descriptor"]
        ) == (scenario, window, background, name)]
        row: Row = {
            "scenario": scenario, "scenario_name": SCENARIOS[scenario],
            "window": window, "background": background, "descriptor": name,
            "replicates": len(members), "translation_slope": members[0]["translation_slope"],
        }
        for estimator in ("ols", "wls"):
            values = np.asarray([
                r[f"{estimator}_slope"] for r in members if r[f"{estimator}_slope"] is not None
            ])
            errors = np.asarray([
                r[f"{estimator}_se"] for r in members if r[f"{estimator}_se"] is not None
            ])
            sd = float(values.std(ddof=1)) if values.size > 1 else None
            mean_se = float(errors.mean()) if errors.size else None
            row.update({
                f"{estimator}_n": int(values.size),
                f"{estimator}_mean": float(values.mean()) if values.size else None,
                f"{estimator}_sd": sd,
                f"{estimator}_rmse": float(np.sqrt(np.mean(
                    (values - row["translation_slope"])**2
                ))) if values.size else None,
                f"{estimator}_mean_se": mean_se,
                f"{estimator}_mean_se_over_sd": mean_se / sd
                if mean_se is not None and sd is not None and sd > 0 else None,
                f"{estimator}_slope_refusals": sum(r[f"{estimator}_slope"] is None for r in members),
                f"{estimator}_se_refusals": sum(r[f"{estimator}_se"] is None for r in members),
                f"{estimator}_record_refusals": sum(r[f"{estimator}_record_refusals"] for r in members),
                f"{estimator}_record_refusal_reasons": dict(Counter(
                    exclusion["reason"] for r in members for exclusion in r[f"{estimator}_exclusions"]
                )),
            })
        summaries.append(row)
    return summaries


def primary_rows(summaries: list[Row]) -> list[Row]:
    return [r for r in summaries if (
        r["window"] == "W_full" and r["background"] == "B_none"
        and r["descriptor"] in ("C", "C_half", "A")
    ) or (r["window"], r["background"], r["descriptor"]) == ("W_inner", "B_endpoint", "C")]


def summary_table(rows: list[Row]) -> str:
    lines = [
        "| Scenario | Descriptor (window, background) | OLS mean | SD | RMSE | mean SE | WLS mean | SD | RMSE | mean SE | OLS/WLS record refusals |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        values = [
            r[f"{estimator}_{stat}"] for estimator in ("ols", "wls")
            for stat in ("mean", "sd", "rmse", "mean_se")
        ]
        lines.append(
            f"| {r['scenario_name']} | {r['descriptor']} ({r['window']}, {r['background']}) | "
            + " | ".join("unavailable" if v is None else f"{v:.8g}" for v in values)
            + f" | {r['ols_record_refusals']}/{r['wls_record_refusals']} |"
        )
    return "\n".join(lines)


def write_outputs(output: Path, context: SensitivityInputs, results: tuple, manifest: Row) -> None:
    slopes, records, preprocessing = results
    summaries = summarize(slopes)
    source, grid, background, _ = source_setup(context)
    for name, rows in (
        ("stage2_slopes.csv", slopes), ("stage2_records.csv", records),
        ("stage2_preprocessing.csv", preprocessing), ("stage2_summary.csv", summaries),
        ("source_context.csv", [
            {"raw_native_index": i, "x_cm1": float(x), "fixed_background": float(y)}
            for i, (x, y) in enumerate(zip(grid, background, strict=True))
        ]),
    ):
        write_csv(output / name, rows)
    summary = (
        "# Stage 2 full-pipeline characterization\n\nReport only; no acceptance criteria.\n\n"
        "A slopes have units native intensity * cm-1 / V; all other slopes cm-1 / V.\n"
        "SD is empirical across replicates; mean SE is the mean reported slope SE.\n\n"
        "## Primary conditions\n\n" + summary_table(primary_rows(summaries))
        + "\n\n## All preregistered descriptor conditions\n\n" + summary_table(summaries)
        + "\n\n## Refusals and SE comparison\n\n"
        "| Scenario | Descriptor | Window | Background | OLS/WLS slope refusals | OLS/WLS SE refusals | OLS/WLS mean SE / empirical SD | Record refusal reasons (OLS; WLS) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    for r in summaries:
        summary += (
            f"| {r['scenario_name']} | {r['descriptor']} | {r['window']} | {r['background']} | "
            f"{r['ols_slope_refusals']}/{r['wls_slope_refusals']} | "
            f"{r['ols_se_refusals']}/{r['wls_se_refusals']} | "
            f"{r['ols_mean_se_over_sd']}/{r['wls_mean_se_over_sd']} | "
            f"{json.dumps(r['ols_record_refusal_reasons'], sort_keys=True)}; "
            f"{json.dumps(r['wls_record_refusal_reasons'], sort_keys=True)} |\n"
        )
    with (output / "stage2_summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(summary)
    readme = (
        "# Band descriptor v2 - Stage 2\n\n"
        f"Source: `{source.filepath}`.\n\n"
        f"Completed {len(preprocessing)} raw synthetic records, {len(slopes)} slope rows, "
        f"and {len(records)} descriptor-value rows. Base sigma = {BASE_SIGMA:.17g} cm-1; "
        "the project FWHM helper gives 15 cm-1 for eta=0.3, a=0.\n\n"
        "Direct staged-function reuse was chosen over duplicating the preprocessing "
        "or writing synthetic ASC files and rereading them: it retains exact functions, "
        "native samples, masks and noise estimates without pretending synthetic records "
        "have the parent's immutable raw-byte bindings.\n\n"
        "## Interpretations\n\n"
        + "\n".join(f"{i}. {text}" for i, text in enumerate(INTERPRETATIONS, 1))
        + "\n\n## Artifacts\n\n"
        "`stage2_slopes.csv`: OLS/WLS slopes, SEs, counts and refusal reasons.\n\n"
        "`stage2_summary.md` and `stage2_summary.csv`: every preregistered condition.\n\n"
        "`stage2_records.csv`: every descriptor value, SE, refusal, adaptive run and anchors.\n\n"
        "`stage2_preprocessing.csv`: every run's re-estimated noise, despike/leveling/baseline audit.\n\n"
        "`source_context.csv`: native context grid and the fixed source baseline.\n\n"
        "`manifest.json`: frozen protocol, plan, code/source hashes, preprocessing and seeds.\n\n"
        "## Status and handoff\n\n"
        "software_status: COMPLETE_RUN; full CLI output is the real-surface receipt. "
        "Scoped test/Ruff receipts are supplied by the invoking task separately.\n\n"
        "scientific_status: CHARACTERIZATION_REPORTED_ONLY; no validation or descriptor "
        "selection, acceptance criteria, corrected 4AB slopes, or holdout access.\n\n"
        "native_gui_status: NOT_EXERCISED; this deliverable is a command-line characterization.\n\n"
        "Open user decisions: none within Stage 2. Next action: none; report the completed run. "
        "Do not tune, add scenarios, alter preprocessing, or revisit the holdout.\n"
    )
    with (output / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(readme)
    manifest["outputs_sha256"] = {
        path.name: file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()
    }
    manifest["counts"] = {
        "raw_records": len(preprocessing), "descriptor_values": len(records),
        "slope_rows": len(slopes), "summary_rows": len(summaries),
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--analysis-type", required=True, choices=("nir",))
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        parser.error("--output-dir must be NEW; an existing destination is never replaced.")
    code_paths = [
        Path(__file__), ROOT / "tests/test_band_v2_stage2_script.py",
        *[ROOT / "sers_core" / f"{module}.py" for module in (
            "band_observables", "background_sensitivity", "background_sensitivity_reporting",
            "pipeline", "preprocess", "fitters", "models", "types", "config", "io", "scenarios",
        )],
    ]
    code_hashes = {str(p.relative_to(ROOT)): file_sha256(p) for p in code_paths}
    started = perf_counter()
    protocol_hash = file_sha256(PROTOCOL)
    context = load_sensitivity_inputs(
        args.analysis_plan, args.base_dir, args.analysis_type, args.region_id,
    )
    source, grid, _, noise = source_setup(context)
    source_hashes = {record_id: file_sha256(record_id) for record_id in context.records_by_id}
    print(f"START native_n={grid.size} input_noise_sigma={noise:.17g} sigma={BASE_SIGMA:.17g}", flush=True)
    results = run_characterization(context, progress=True)
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    if file_sha256(PROTOCOL) != protocol_hash:
        raise ValueError("Frozen pre-registration bytes changed during the run.")
    if any(file_sha256(ROOT / path) != digest for path, digest in code_hashes.items()):
        raise ValueError("Runtime code bytes changed during the run.")
    if any(file_sha256(path) != digest for path, digest in source_hashes.items()):
        raise ValueError("Source raw bytes changed during the run.")
    provenance = cast(dict[str, Any], _thaw_staged_json(context.plan.preprocessing_provenance))
    baseline = context.plan.acquisition_profile.discovery.baseline
    pad = baseline.context_pad_cm1
    manifest: Row = {
        "stage": 2, "report_only": True, "replicates": REPLICATES,
        "pre_registration": {"path": str(PROTOCOL), "sha256": protocol_hash},
        "git_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "code_sha256": code_hashes, "source_sha256": source_hashes,
        "source_record_id": source.filepath,
        "parent_plan": {
            "path": str(context.parent_plan_path), "sha256": context.parent_plan_file_sha256,
            "region_id": context.region.region_id, "region_bounds_cm1": context.region.bounds_cm1,
        },
        "preprocessing": {
            **{name: provenance[name] for name in (
                "despike", "endpoint_leveling", "normalization", "processing_order", "profile_sha256",
            )},
            "baseline": {
                "method": baseline.method, "provider": baseline.provider,
                "provider_version": baseline.provider_version,
                "parameters": _thaw_staged_json(baseline.parameters),
                "context_pad_cm1": pad, "irregular_grid_policy": baseline.irregular_grid_policy,
                "maximum_spacing_ratio": context.plan.acquisition_profile.discovery.maximum_spacing_ratio,
            },
            "context_range_cm1": [
                context.region.bounds_cm1[0] - pad, context.region.bounds_cm1[1] + pad,
            ],
            "sampled_raw_context_range_cm1": [float(grid[0]), float(grid[-1])],
            "raw_native_context_n": int(grid.size), "gaussian_input_noise_sigma": noise,
            "noise_estimator": "sers_core.preprocess.first_difference_mad_sigma",
            "minimum_region_points": context.plan.acquisition_profile.region_search.minimum_region_points,
        },
        "base_signal": {
            "family": "asymmetric_pseudo_voigt", "height": 1000.0, "center_cm1": 2225.5,
            "fwhm_cm1": 15.0, "sigma_cm1": BASE_SIGMA, "eta": 0.3, "a": 0.0,
            "sigma_method": "15 / sers_core.fitters._component_fwhm_cm1(1, 0.3, 0)",
            "computed_fwhm_cm1": _component_fwhm_cm1(BASE_SIGMA, 0.3, 0.0),
        },
        "potentials_v": POTENTIALS.tolist(), "scenario_names": SCENARIOS,
        "rng": {
            "kind": "numpy.default_rng", "replicate_indices": list(range(REPLICATES)),
            "formula": "20261013 + 1000*scenario + replicate",
            "seeds": {str(s): [20261013 + 1000*s + r for r in range(REPLICATES)] for s in SCENARIOS},
            "draw_order": "ascending potential, then sorted native context x",
        },
        "interpretations": list(INTERPRETATIONS),
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "pybaselines")},
        },
        "elapsed_seconds": perf_counter() - started,
        "command": [sys.executable, str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
    }
    output.mkdir(parents=True)
    write_outputs(output, context, results, manifest)
    print(summary_table(primary_rows(summarize(results[0]))), flush=True)
    print(f"COMPLETE output={output} elapsed_seconds={perf_counter() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
