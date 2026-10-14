#!/usr/bin/env python3
"""Run frozen band-descriptor v2.1 characterization extension 1, report only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts import band_v2_stage2_correction as correction
from scripts import band_v2_stage2_pipeline as stage2
from sers_core.background_sensitivity import (
    SensitivityInputs,
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from sers_core.background_sensitivity_reporting import write_csv
from sers_core.band_observables import WINDOWS, evaluate_record, slope_rows
from sers_core.fitters import _component_fwhm_cm1
from sers_core.models import composite_pseudo_voigt
from sers_core.pipeline import _build_staged_region_input, _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.types import SpectralRecord

PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2-characterization-extension-1.md"
DESCRIPTOR_PROTOCOL = ROOT / "docs/protocols/band-descriptor-v2.1.md"
REPLICATES = 50
Row = dict[str, Any]
SCENARIOS = {
    1: "null", 2: "translation", 3: "asymmetry", 4: "two_component_ratio",
    5: "intensity", 6: "translation_negative", 7: "asymmetry_reversed",
    8: "ratio_reversed", 9: "background_offset_ramp",
    10: "background_tilt_ramp", 11: "combined",
}
INTERPRETATIONS = (
    "Conditions are indexed separately within each block, 1-based: SPOT, then base, "
    "then scenario, then noise. Block counts are P=5, S=24, L=15, D=6, N=4. "
    "Block N crosses null/translation with AR(1)/drift in that order; drift retains "
    "the default independent Gaussian noise.",
    "The first -0.6 V record for each SPOT in load_sensitivity_inputs record order "
    "supplies the full raw acquisition grid/intensities, the context arPLS baseline, "
    "and the staged region first-difference MAD noise sigma. Other records do not "
    "supply simulated signals or backgrounds.",
    "full_range retains the source raw coordinates and their order, replacing only "
    "context intensities with fixed context baseline + signal + noise + any raw "
    "background ramp. Outside context, real raw intensities are unchanged at every "
    "potential. The unchanged staged path sorts/despikes/endpoint-levels the full "
    "record and runs context arPLS, masks and noise estimation. No interpolation.",
    "B1 uses the imported Stage-2 generator for its original five scenarios. B2/B3 "
    "hold their symmetric FWHM-10/20 sigma parameters fixed as asymmetry changes. "
    "B4 keeps two FWHM-10 components at 2222.5/2228.5, each height 500 except for "
    "the stated changes; asymmetry applies equally to both components and translation "
    "moves both. Ratio ramps use heights 1000*(1-r),1000*r, preserving whole-profile "
    "area, not a renormalized truncated-window area.",
    "Translation is anchored at -0.6 V: displacement = +/-1.5*(V+0.6). Reversed "
    "asymmetry is +0.15 to -0.15; combined adds positive translation to that "
    "reversed asymmetry. Intensity multiplies all base component heights by "
    "0.5+(V+0.6)/0.6.",
    "Background ramps are added only to raw context intensities, before preprocessing, "
    "not to post-arPLS descriptors. Offset = 50*(V+0.6)/0.6. Tilt has end-to-end "
    "change 50*(V+0.6)/0.6 over W_full and is zero at its midpoint 2225.6 cm-1; "
    "the same line continues across the entire context range.",
    "One RNG uses 20261014+100000*block+1000*condition_index+replicate per series "
    "and is consumed in ascending potential and sorted native context-coordinate "
    "order. AR(1) restarts as a stationary spatial process at each potential: "
    "e[0]~N(0,sigma^2), e[i]=0.5*e[i-1]+sqrt(1-0.5^2)*z[i], "
    "z[i]~N(0,sigma^2). It has the same marginal sigma as independent noise.",
    "Drift is a positive signal-axis displacement d_i=0.1*i/6 cm-1, implemented "
    "as signal(x-d_i). Raw coordinate labels, fixed baseline and noise are not "
    "shifted. Deterministic clean/native and noise-free pipeline references "
    "include this drift; imposed_translation_slope records only scenario translation.",
    "The reporting grid has the 18 distinct registered v2 descriptor conditions "
    "plus M2_signed on W_full with both backgrounds and R_core on W_full/B_none "
    "(21 total). C_f_0_50 is represented exactly once as C_half; fractions remain "
    "W_full-only as in the characterization. Extra W_inner C_half is not a "
    "registered characterization condition.",
    "Clean-native references evaluate the analytical signal alone on the source "
    "context grid and its source fit mask, supplying the source sigma for conditional "
    "SEs without adding noise. Raw background ramps are excluded from clean signals. "
    "Noise-free pipeline references include the fixed background, raw ramps and "
    "unchanged real intensities outside context, but no random noise; their sigma "
    "is independently re-estimated. Both reference regressions use the v2.1 "
    "OLS/WLS with-intercept policy and the same complete native support rules.",
    "Imposed translation is +/-1.5 for the corresponding translation scenarios "
    "(+1.5 for combined), zero otherwise, and is dimensionally invalid for A, "
    "M2_signed and R_core. Bias/RMSE against unavailable or dimensionally invalid "
    "references is withheld. Shape-scenario disagreement with imposed translation "
    "is not descriptor error or a physical correction.",
    "Summary MCSEs reuse the Stage-2 correction: SD uses ddof=1, mean MCSE is "
    "SD/sqrt(n_valid), and SD MCSE is SD/sqrt(2*(n_valid-1)), a normal-sampling "
    "approximation. Mean/RMS reported SE and SE/SD comparisons use paired valid "
    "slope/SE replicates. Refused slopes and SEs are never imputed.",
    "Joint vectors/covariance are OLS-primary, reusing the correction's complete-case "
    "ddof=1 covariance and Pearson correlation on the same replicate set. Every "
    "condition retains refused coordinates/reasons and its descriptor order; "
    "fewer than two complete vectors withholds covariance.",
    "Block 1 comparisons use the immutable registered context_only Stage-2 slopes "
    "for its original five scenarios and 18 v2 descriptor conditions. Seeds differ "
    "by pre-registration, so differences of means/SDs/SE summaries are descriptive, "
    "not paired replicate differences. No context_only M2/R_core result is fabricated.",
    "R=50 and all conditions are fixed for the CLI. An injectable Python R=2 and "
    "condition subset are software-test seams only. No scientific acceptance "
    "criteria, response inversion, 4AB correction, or holdout access.",
    "No graph refresh or shared session_handoff edit is made because write scope "
    "is limited to this script, its tests and its new output directory. This README "
    "records software/scientific/native statuses and the completed handoff instead.",
)


@dataclass(frozen=True, slots=True)
class Condition:
    block: int
    block_name: str
    condition_index: int
    spot: str
    base: str
    scenario: int
    noise: str

    @property
    def condition_id(self) -> str:
        return f"block-{self.block}/condition-{self.condition_index:02d}"

    def fields(self) -> Row:
        return {
            "block": self.block, "block_name": self.block_name,
            "condition_index": self.condition_index, "condition_id": self.condition_id,
            "spot_id": self.spot, "base": self.base, "scenario": self.scenario,
            "scenario_name": SCENARIOS[self.scenario], "noise": self.noise,
            "input_range": "full_range",
        }


def registered_conditions() -> tuple[Condition, ...]:
    conditions = []
    tables = (
        (1, "P", "A", ("B1",), (1, 2, 3, 4, 5), ("independent",)),
        (2, "S", "BCDEFG", ("B1",), (1, 2, 3, 4), ("independent",)),
        (3, "L", "A", ("B2", "B3", "B4"), (1, 2, 3, 4, 5), ("independent",)),
        (4, "D", "A", ("B1",), (6, 7, 8, 9, 10, 11), ("independent",)),
        (5, "N", "A", ("B1",), (1, 2), ("ar1", "drift")),
    )
    for block, name, spots, bases, scenarios, noises in tables:
        index = 0
        for spot in spots:
            for base in bases:
                for scenario in scenarios:
                    for noise in noises:
                        index += 1
                        conditions.append(Condition(block, name, index, spot, base, scenario, noise))
    return tuple(conditions)


def series_seed(condition: Condition, replicate: int) -> int:
    return 20261014 + 100000 * condition.block + 1000 * condition.condition_index + replicate


def draw_noise(rng: np.random.Generator, sigma: float, size: int, noise: str) -> np.ndarray:
    draws = rng.normal(0.0, sigma, size)
    if noise == "ar1":
        for i in range(1, size):
            draws[i] = 0.5 * draws[i - 1] + np.sqrt(0.75) * draws[i]
    elif noise not in ("independent", "drift"):
        raise ValueError("Only registered noise conditions are defined.")
    return draws


def drift_offset(noise: str, potential_index: int) -> float:
    return 0.1 * potential_index / (len(stage2.POTENTIALS) - 1) if noise == "drift" else 0.0


def signal(x: np.ndarray, condition: Condition, potential: float, potential_index: int) -> np.ndarray:
    shifted_x = x - drift_offset(condition.noise, potential_index)
    scenario = condition.scenario
    if condition.base == "B1" and scenario in stage2.SCENARIOS:
        return stage2.scenario_signal(shifted_x, scenario, potential)
    fraction = (potential + 0.6) / 0.6
    displacement = (
        1.5 * (potential + 0.6) if scenario in (2, 11) else
        -1.5 * (potential + 0.6) if scenario == 6 else 0.0
    )
    asymmetry = (
        -0.15 + 0.3 * fraction if scenario == 3 else
        0.15 - 0.3 * fraction if scenario in (7, 11) else 0.0
    )
    fwhm = {"B1": 15.0, "B2": 10.0, "B3": 20.0, "B4": 10.0}[condition.base]
    sigma = fwhm / _component_fwhm_cm1(1.0, 0.3, 0.0)
    scale = 0.5 + fraction if scenario == 5 else 1.0
    doublet = condition.base == "B4" or scenario in (4, 8)
    if doublet:
        ratio = (
            0.3 + 0.4 * fraction if scenario == 4 else
            0.7 - 0.4 * fraction if scenario == 8 else 0.5
        )
        parameters = [
            1000.0 * scale * (1 - ratio), 2222.5 + displacement, sigma, 0.3, asymmetry,
            1000.0 * scale * ratio, 2228.5 + displacement, sigma, 0.3, asymmetry,
        ]
    else:
        parameters = [1000.0 * scale, 2225.5 + displacement, sigma, 0.3, asymmetry]
    return composite_pseudo_voigt(
        shifted_x, np.asarray(parameters), family="asymmetric_pseudo_voigt",
        component_count=2 if doublet else 1,
    )


def background_ramp(x: np.ndarray, condition: Condition, potential: float) -> np.ndarray:
    amplitude = 50.0 * (potential + 0.6) / 0.6
    if condition.scenario == 9:
        return np.full(x.shape, amplitude)
    if condition.scenario == 10:
        lower, upper = WINDOWS["W_full"]
        return amplitude * (x - (lower + upper) / 2) / (upper - lower)
    return np.zeros(x.shape)


def source_setup(
    context: SensitivityInputs, spot: str,
) -> tuple[SpectralRecord, np.ndarray, np.ndarray, float]:
    if spot == "A":
        return stage2.source_setup(context)
    record_id = next(
        record_id for record_id in context.inputs.record_ids
        if context.records_by_id[record_id].spot_letter == spot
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
        raise ValueError("The staged source grid must equal the native raw context grid.")
    background = np.asarray(context.inputs.baseline_values[index], dtype=float).copy()
    sigma = float(context.inputs.sigma_values[index][0])
    if background.shape != grid.shape or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("The source background and positive noise sigma must match.")
    return source, grid, background, sigma


def construct_raw_record(
    source: SpectralRecord, grid: np.ndarray, context_intensities: np.ndarray,
    condition: Condition, potential_index: int, series_id: str,
) -> SpectralRecord:
    """Keep every source coordinate and every intensity outside context unchanged."""
    raw_x = np.asarray(source.wavenumbers, dtype=float).copy()
    raw_y = np.asarray(source.intensities, dtype=float).copy()
    order = np.argsort(raw_x)
    context_indices = order[
        (raw_x[order] >= grid[0]) & (raw_x[order] <= grid[-1])
    ]
    if not np.array_equal(raw_x[context_indices], grid):
        raise ValueError("Context replacement requires the exact source native grid.")
    raw_y[context_indices] = context_intensities
    return SpectralRecord(
        filepath=f"synthetic/{condition.condition_id}/{series_id}/potential-{potential_index}",
        datetime=None, voltage=float(stage2.POTENTIALS[potential_index]),
        suffix=potential_index, spot_folder=source.spot_folder, spot_letter=condition.spot,
        wavenumbers=raw_x, intensities=raw_y,
        metadata={"is_voltage_applied": True, "synthetic": True},
    )


def descriptor_is_registered(row: Row) -> bool:
    name = row["observable"]
    return name in ("A", "C", "P") or (
        row["window"] == "W_full"
        and name in ("C_half", "C_f_0_25", "C_f_0_75", "M2_signed", "R_core")
    )


def series_slopes(
    context: SensitivityInputs, condition: Condition,
    setup: tuple[SpectralRecord, np.ndarray, np.ndarray, float],
    provider: ProjectBaselineProvider, *, replicate: int | None,
) -> tuple[list[Row], list[Row]]:
    source, grid, background, sigma = setup
    rng = np.random.default_rng(series_seed(condition, replicate)) if replicate is not None else None
    series_id = f"replicate-{replicate}" if replicate is not None else "noise-free"
    raw_records = []
    clean_signals = []
    for i, potential in enumerate(stage2.POTENTIALS):
        clean = signal(grid, condition, float(potential), i)
        noise = draw_noise(rng, sigma, grid.size, condition.noise) if rng is not None else 0.0
        raw_records.append(construct_raw_record(
            source, grid, background + clean + noise + background_ramp(grid, condition, float(potential)),
            condition, i, series_id,
        ))
        clean_signals.append(clean)
    plan = context.plan
    assert plan.candidates is not None
    synthetic_plan = replace(plan, candidates=replace(
        plan.candidates, record_ids=tuple(record.filepath for record in raw_records), record_digests=(),
    ))
    working = _prepare_staged_working_records(
        raw_records, context.config, plan.acquisition_profile, cancel_check=None,
    )
    inputs = _build_staged_region_input(
        working, context.region, synthetic_plan, provider, cancel_check=None,
    )
    full_grid = np.sort(np.asarray(source.wavenumbers, dtype=float))
    source_mask = context.inputs.fit_masks[context.inputs.record_ids.index(source.filepath)]
    pipeline_rows, clean_rows = [], []
    for i, raw in enumerate(raw_records):
        x, mask = inputs.x_values[i], inputs.fit_masks[i]
        if not np.array_equal(x, grid) or not np.array_equal(mask, source_mask):
            raise ValueError("Pipeline and clean references must retain the source grid and fit mask.")
        for reference, y, noise_sigma, target in (
            ("pipeline", inputs.corrected_y_values[i], inputs.sigma_values[i], pipeline_rows),
            ("clean", clean_signals[i], sigma, clean_rows),
        ):
            if reference == "clean" and replicate is not None:
                continue
            for values in evaluate_record(
                x, y, noise_sigma, mask, protocol_version="v2.1",
                native_indices=np.searchsorted(full_grid, x), acquisition_grid=full_grid,
            ):
                target.append({
                    "region_id": context.region.region_id, "spot_id": condition.spot,
                    "record_id": raw.filepath, "potential_v": raw.voltage, **values,
                })
    pipeline_slopes = [
        row for row in slope_rows(pipeline_rows, protocol_version="v2.1")
        if descriptor_is_registered(row)
    ]
    for row in pipeline_slopes:
        flag_name = {
            "M2_signed": "negative_M2_flag", "R_core": "ratio_outside_unit_interval_flag",
        }.get(row["observable"])
        row["descriptor_flag_name"] = flag_name
        row["descriptor_record_flags"] = [
            {"record_id": member["record_id"], "potential_v": member["potential_v"],
             "flag": member[flag_name]}
            for member in pipeline_rows if flag_name is not None
            and (member["window"], member["background"]) == (row["window"], row["background"])
        ]
    return (
        pipeline_slopes,
        [row for row in slope_rows(clean_rows, protocol_version="v2.1")
         if descriptor_is_registered(row)],
    )


def run_characterization(
    context: SensitivityInputs, *, replicates: int = REPLICATES,
    conditions: tuple[Condition, ...] | None = None, progress: bool = False,
) -> tuple[list[Row], list[Row]]:
    """Fixed real study; bounded subset/R seams are for software tests only."""
    conditions = registered_conditions() if conditions is None else conditions
    setups = {spot: source_setup(context, spot) for spot in dict.fromkeys(c.spot for c in conditions)}
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=context.plan.acquisition_profile.discovery.maximum_spacing_ratio,
    )
    all_slopes, references = [], []
    for condition in conditions:
        setup = setups[condition.spot]
        deterministic, clean = series_slopes(context, condition, setup, provider, replicate=None)
        clean_index = {(r["window"], r["background"], r["observable"]): r for r in clean}
        for row in deterministic:
            name = row["observable"]
            clean_row = clean_index[(row["window"], row["background"], name)]
            translation = 1.5 if condition.scenario in (2, 11) else (
                -1.5 if condition.scenario == 6 else 0.0
            )
            incompatible = name in ("A", "M2_signed", "R_core")
            for estimator, prefix in (("ols", "ols"), ("wls", "weighted")):
                references.append({
                    **condition.fields(), "scope_label": "full-range raw synthetic pipeline",
                    "window": row["window"], "background": row["background"],
                    "descriptor": name, "estimator": estimator, "units": row["units"],
                    "imposed_translation_slope": None if incompatible else translation,
                    "imposed_translation_slope_reason": (
                        "dimensionally_invalid_reference" if incompatible else None
                    ),
                    "clean_native_descriptor_slope": clean_row[f"{prefix}_slope"],
                    "clean_native_descriptor_slope_reason": clean_row[f"{prefix}_reason"],
                    "clean_native_descriptor_slope_n_records": clean_row[f"n_{estimator}"],
                    "noise_free_pipeline_descriptor_slope": row[f"{prefix}_slope"],
                    "noise_free_pipeline_descriptor_slope_reason": row[f"{prefix}_reason"],
                    "noise_free_pipeline_descriptor_slope_n_records": row[f"n_{estimator}"],
                })
        for replicate in range(replicates):
            slopes, _ = series_slopes(context, condition, setup, provider, replicate=replicate)
            for row in slopes:
                record: Row = {
                    **condition.fields(), "replicate": replicate,
                    "seed": series_seed(condition, replicate),
                    "descriptor": row["observable"], "window": row["window"],
                    "background": row["background"], "units": row["units"],
                    "n_records": row["n_records"], "n_ols": row["n_ols"], "n_wls": row["n_wls"],
                    "descriptor_flag_name": row["descriptor_flag_name"],
                    "descriptor_record_flags": row["descriptor_record_flags"],
                }
                for estimator, prefix in (("ols", "ols"), ("wls", "weighted")):
                    for field in ("slope", "se", "reason", "se_reason", "intercept", "exclusions"):
                        record[f"{estimator}_{field}"] = row[f"{prefix}_{field}"]
                    record[f"{estimator}_record_refusals"] = row["n_records"] - row[f"n_{estimator}"]
                all_slopes.append(record)
            if progress and (replicate == 0 or (replicate + 1) % 10 == 0):
                print(
                    f"PROGRESS {condition.condition_id} spot={condition.spot} base={condition.base} "
                    f"scenario={SCENARIOS[condition.scenario]} noise={condition.noise} "
                    f"replicate={replicate + 1}/{replicates}", flush=True,
                )
    return all_slopes, references


def summarize(slopes: list[Row], references: list[Row], replicates: int) -> list[Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    reference_groups: dict[str, list[Row]] = defaultdict(list)
    for row in slopes:
        groups[row["condition_id"]].append(row)
    for row in references:
        reference_groups[row["condition_id"]].append(row)
    summaries = []
    for condition_id, members in groups.items():
        rows = correction.summarize_correction(
            members, reference_groups[condition_id], n_requested=replicates,
        )
        for row in rows:
            group = [r for r in members if (
                r["window"], r["background"], r["descriptor"]
            ) == (row["window"], row["background"], row["descriptor"])]
            estimator = row["estimator"]
            row.update({
                "slope_refusals": sum(r[f"{estimator}_slope"] is None for r in group),
                "se_refusals": sum(r[f"{estimator}_se"] is None for r in group),
                "record_refusals": sum(r[f"{estimator}_record_refusals"] for r in group),
                "slope_refusal_reasons": dict(Counter(
                    r[f"{estimator}_reason"] or "unavailable_slope"
                    for r in group if r[f"{estimator}_slope"] is None
                )),
                "se_refusal_reasons": dict(Counter(
                    r[f"{estimator}_se_reason"] or "unavailable_se"
                    for r in group if r[f"{estimator}_se"] is None
                )),
                "record_refusal_reasons": dict(Counter(
                    exclusion["reason"] for r in group for exclusion in r[f"{estimator}_exclusions"]
                )),
                "descriptor_flag_name": group[0]["descriptor_flag_name"],
                "descriptor_flag_count": sum(
                    flag["flag"] for r in group for flag in r["descriptor_record_flags"]
                ),
            })
        summaries.extend(rows)
    return summaries


def joint_outputs(slopes: list[Row]) -> tuple[list[Row], Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in slopes:
        groups[row["condition_id"]].append(row)
    vectors, covariance = [], {}
    for condition_id, members in groups.items():
        fields = {name: members[0][name] for name in (
            "block", "block_name", "condition_index", "condition_id", "spot_id",
            "base", "scenario", "scenario_name", "noise", "input_range",
        )}
        joint = correction.build_joint_descriptor_vectors(members)
        estimate = correction.estimate_joint_descriptor_covariance(joint)
        estimate["scope_label"] = "full-range raw synthetic pipeline"
        covariance[condition_id] = {**fields, **estimate}
        for replicate, values, reasons in zip(
            joint["replicate_ids"], joint["values"], joint["unavailable_reasons"], strict=True,
        ):
            condition = next(c for c in registered_conditions() if c.condition_id == condition_id)
            vectors.append({
                **fields, "replicate": replicate, "seed": series_seed(condition, replicate),
                "record_id": f"{condition_id}/replicate-{replicate}",
                "unavailable_reasons": reasons,
                **dict(zip(joint["descriptor_order"], values, strict=True)),
            })
    return vectors, covariance


def compare_stage2(summaries: list[Row], registered_slopes: list[Row]) -> list[Row]:
    # The correction reader decodes slopes/SEs, leaving these CSV fields as text.
    normalized = []
    for stored in registered_slopes:
        row = {**stored, "translation_slope": float(stored["translation_slope"])}
        for estimator in ("ols", "wls"):
            row[f"{estimator}_record_refusals"] = int(stored[f"{estimator}_record_refusals"])
            row[f"{estimator}_exclusions"] = json.loads(stored[f"{estimator}_exclusions"])
        normalized.append(row)
    old = stage2.summarize(normalized)
    lookup = {(r["scenario"], r["window"], r["background"], r["descriptor"]): r for r in old}
    comparisons = []
    for row in summaries:
        if row["block"] != 1:
            continue
        key = (row["scenario"], row["window"], row["background"], row["descriptor"])
        previous = lookup.get(key)
        estimator = row["estimator"]
        comparison = {name: row[name] for name in (
            "block", "condition_index", "condition_id", "scenario", "scenario_name",
            "window", "background", "descriptor", "estimator", "units",
        )}
        comparison.update({
            "full_range_n_valid": row["n_valid_slopes"],
            "context_only_n_valid": previous[f"{estimator}_n"] if previous else None,
            "comparison_reason": None if previous else "not_in_registered_v2_stage2",
            "comparison_policy": "descriptive_unpaired_different_registered_seeds",
        })
        for stat, new_field, old_field in (
            ("mean", "mean_slope", "mean"), ("sd", "sd", "sd"),
            ("mean_se", "mean_reported_se", "mean_se"),
        ):
            new_value = row[new_field]
            old_value = previous[f"{estimator}_{old_field}"] if previous else None
            comparison[f"full_range_{stat}"] = new_value
            comparison[f"context_only_{stat}"] = old_value
            comparison[f"full_range_minus_context_only_{stat}"] = (
                new_value - old_value if new_value is not None and old_value is not None else None
            )
        comparisons.append(comparison)
    return comparisons


def summary_markdown(summaries: list[Row]) -> str:
    lines = [
        "# Band v2.1 characterization extension 1", "",
        "Report only; no acceptance criteria. OLS primary; WLS sensitivity.", "",
        "Position slopes: cm-1/V; A: native intensity*cm-1/V; M2_signed: (cm-1)^2/V; "
        "R_core: 1/V. References and uncertainty populations are explained in README.md.", "",
        "| Condition | SPOT/base/scenario/noise | Descriptor (window, background) | Estimator | "
        "Mean | SD | MCSE mean | MCSE SD | n valid/paired | Mean/RMS SE | "
        "Imposed | Clean native | Noise-free pipeline | Slope/SE/record refusals |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    def number(value: Any) -> str:
        return "unavailable" if value is None else f"{value:.9g}"
    for row in summaries:
        lines.append(
            f"| {row['condition_id']} | {row['spot_id']}/{row['base']}/{row['scenario_name']}/"
            f"{row['noise']} | {row['descriptor']} ({row['window']},{row['background']}) | "
            f"{row['estimator'].upper()} | "
            + " | ".join(number(row[name]) for name in ("mean_slope", "sd", "mean_slope_mcse", "sd_mcse"))
            + f" | {row['n_valid_slopes']}/{row['paired_n_for_se_sd_comparison']} | "
            + f"{number(row['mean_reported_se'])}/{number(row['rms_reported_se'])} | "
            + " | ".join(number(row[name]) for name in correction.REFERENCES)
            + f" | {row['slope_refusals']}/{row['se_refusals']}/{row['record_refusals']} |"
        )
    lines += ["", "All references, bias/RMSE and refusal reasons are in extension1_summary.csv."]
    return "\n".join(lines) + "\n"


def write_outputs(
    output: Path, results: tuple[list[Row], list[Row]], registered_slopes: list[Row],
    manifest: Row, *, replicates: int = REPLICATES,
) -> None:
    slopes, references = results
    summaries = summarize(slopes, references, replicates)
    vectors, covariance = joint_outputs(slopes)
    comparisons = compare_stage2(summaries, registered_slopes)
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("extension1_slopes.csv", slopes), ("extension1_summary.csv", summaries),
        ("reference_slopes.csv", references), ("joint_vectors.csv", vectors),
        ("block1_vs_stage2.csv", comparisons),
    ):
        write_csv(output / filename, rows)
    with (output / "joint_covariance.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(covariance, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    with (output / "extension1_summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(summary_markdown(summaries))
    with (output / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "# Band descriptor v2.1 characterization extension 1\n\n"
            f"Completed {len(covariance)} conditions, R={replicates}, "
            f"{len(slopes)} descriptor slope rows; report only, no acceptance criteria.\n\n"
            "## Interpretations\n\n"
            + "\n\n".join(f"{i}. {text}" for i, text in enumerate(INTERPRETATIONS, 1))
            + "\n\n## Reuse and handoff\n\n"
            "Importing the registered Stage-2 B1 generator/preprocessing and correction "
            "summary/covariance helpers was chosen over copying them: one numerical path "
            "remains authoritative, while new raw construction and conditions stay local.\n\n"
            "software_status: COMPLETE_RUN; manifest.json binds all outputs and runtime inputs. "
            "The invoking session supplies pytest/Ruff/Pyright verification receipts.\n\n"
            "scientific_status: DESCRIPTIVE_CHARACTERIZATION_ONLY; see extension1_summary.csv/.md. "
            "No scientific acceptance, correction, validation or holdout access.\n\n"
            "native_gui_status: NOT_EXERCISED; the exercised surface is the study CLI.\n\n"
            "Open user decisions: none. Next action: none within this task. "
            "Do not tune the frozen protocol, replace registered outputs, or interpret "
            "conditional SEs as calibrated uncertainty.\n"
        )
    manifest.update({
        "counts": {
            "conditions": len(covariance), "replicates_per_condition": replicates,
            "descriptor_conditions": len(slopes) // (len(covariance) * replicates),
            "slope_rows": len(slopes), "summary_rows": len(summaries),
            "reference_rows": len(references), "joint_vectors": len(vectors),
            "raw_records": len(covariance) * replicates * len(stage2.POTENTIALS),
            "noise_free_raw_records": len(covariance) * len(stage2.POTENTIALS),
        },
        "outputs_sha256": correction.registered_hashes(output),
    })
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--analysis-type", choices=("nir",), default="nir")
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--stage2-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        parser.error("--output-dir must be NEW; an existing destination is never replaced.")
    registered = Path(args.stage2_dir).expanduser().resolve()
    protected = ROOT / ".omc/state/band-v2-20261013"
    if any(path == output or path in output.parents for path in (
        registered, protected / "stage1", protected / "stage2", protected / "stage2-correction",
    )):
        parser.error("--output-dir cannot be inside a registered output directory.")
    started = perf_counter()
    before = correction.registered_hashes(registered)
    registered_manifest = json.loads((registered / "manifest.json").read_text(encoding="utf-8"))
    if any(before.get(name) != digest for name, digest in registered_manifest["outputs_sha256"].items()):
        raise ValueError("Registered Stage-2 output bytes do not match its manifest.")
    code_paths = [
        Path(__file__), Path(stage2.__file__), Path(correction.__file__),
        ROOT / "scripts/band_v2_stage1_operator.py", ROOT / "tests/test_band_v2_extension1.py",
        *[ROOT / path for path in registered_manifest["code_sha256"]],
    ]
    code_hashes = {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in code_paths}
    protocol_hashes = {path: file_sha256(path) for path in (
        PROTOCOL, DESCRIPTOR_PROTOCOL, stage2.PROTOCOL,
        ROOT / "docs/protocols/band-descriptor-v2.md",
    )}
    context = load_sensitivity_inputs(
        args.analysis_plan, args.base_dir, args.analysis_type, args.region_id,
    )
    source, grid, background, _ = source_setup(context, "A")
    if (
        context.parent_plan_file_sha256 != registered_manifest["parent_plan"]["sha256"]
        or context.region.region_id != registered_manifest["parent_plan"]["region_id"]
        or source.filepath != registered_manifest["source_record_id"]
    ):
        raise ValueError("Block 1 must use the registered Stage-2 parent plan, region and source.")
    import csv
    with (registered / "source_context.csv").open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if not np.array_equal(grid, [float(row["x_cm1"]) for row in source_rows]) or not np.array_equal(
        background, [float(row["fixed_background"]) for row in source_rows],
    ):
        raise ValueError("Block 1 source grid and baseline must match registered Stage 2.")
    source_hashes = {record_id: file_sha256(record_id) for record_id in context.records_by_id}
    setups = {spot: source_setup(context, spot) for spot in "ABCDEFG"}
    old_slopes = correction.read_registered_slopes(registered / "stage2_slopes.csv")
    conditions = registered_conditions()
    print(f"START conditions={len(conditions)} replicates={REPLICATES}", flush=True)
    results = run_characterization(context, progress=True)
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    after = correction.registered_hashes(registered)
    if before != after:
        raise ValueError("Registered Stage-2 output bytes changed during the run.")
    if any(file_sha256(path) != digest for path, digest in protocol_hashes.items()) or any(
        file_sha256(ROOT / path) != digest for path, digest in code_hashes.items()
    ) or any(file_sha256(path) != digest for path, digest in source_hashes.items()):
        raise ValueError("Frozen protocols, runtime code or raw source bytes changed during the run.")
    counts = Counter((row["condition_id"], row["replicate"]) for row in results[0])
    if len(counts) != len(conditions) * REPLICATES or set(counts.values()) != {21}:
        raise ValueError("The registered study must retain all 21 descriptors for every replicate.")
    manifest: Row = {
        "report_only": True, "protocol_version": "v2.1", "replicates": REPLICATES,
        "pre_registration": {"path": str(PROTOCOL), "sha256": protocol_hashes[PROTOCOL]},
        "v2_1_doc": {"path": str(DESCRIPTOR_PROTOCOL), "sha256": protocol_hashes[DESCRIPTOR_PROTOCOL]},
        "protocol_sha256": {str(path): digest for path, digest in protocol_hashes.items()},
        "code_sha256": code_hashes, "source_sha256": source_hashes,
        "git_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "parent_plan": {
            "path": str(context.parent_plan_path), "sha256": context.parent_plan_file_sha256,
            "region_id": context.region.region_id, "region_bounds_cm1": context.region.bounds_cm1,
        },
        "source_records": {
            spot: {
                "record_id": setup[0].filepath, "raw_n": int(setup[0].wavenumbers.size),
                "context_n": int(setup[1].size), "input_noise_sigma": setup[3],
            } for spot, setup in setups.items()
        },
        "registered_stage2_sha256_before": before, "registered_stage2_sha256_after": after,
        "registered_stage2_unchanged": before == after, "stage2_dir": str(registered),
        "conditions": [condition.fields() for condition in conditions],
        "potentials_v": stage2.POTENTIALS.tolist(),
        "rng": {
            "kind": "numpy.default_rng", "formula": "20261014 + 100000*block + 1000*condition_index + replicate",
            "replicate_indices": list(range(REPLICATES)),
            "seeds": {c.condition_id: [series_seed(c, r) for r in range(REPLICATES)] for c in conditions},
            "draw_order": "ascending potential, then sorted native context coordinate",
        },
        "interpretations": list(INTERPRETATIONS),
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "pybaselines")},
        },
        "elapsed_seconds": perf_counter() - started,
        "command": [sys.executable, str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
    }
    write_outputs(output, results, old_slopes, manifest)
    print(
        f"COMPLETE output={output} conditions={len(conditions)} "
        f"replicates_per_condition={REPLICATES} slope_rows={len(results[0])} "
        f"elapsed_seconds={perf_counter() - started:.3f}", flush=True,
    )
    for block in range(1, 6):
        print(f"COUNTS block={block} conditions={sum(c.block == block for c in conditions)} "
              f"replicates_per_condition={REPLICATES}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
