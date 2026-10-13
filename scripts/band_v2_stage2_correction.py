#!/usr/bin/env python3
"""Correct the context-only raw synthetic pipeline report without changing Stage 2."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts import band_v2_stage2_pipeline as stage2
from sers_core.background_sensitivity import (
    SensitivityInputs,
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from sers_core.background_sensitivity_reporting import write_csv
from sers_core.band_observables import evaluate_record, slope_rows
from sers_core.pipeline import _build_staged_region_input, _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.types import SpectralRecord

Row = dict[str, Any]
SCOPE_LABEL = "context-only raw synthetic pipeline"
REFERENCES = (
    "imposed_translation_slope",
    "clean_native_descriptor_slope",
    "noise_free_pipeline_descriptor_slope",
)


def compute_reference_slopes(context: SensitivityInputs) -> list[Row]:
    """Use the registered generator, native support, descriptors and regressions."""
    source, grid, background, input_sigma = stage2.source_setup(context)
    source_index = context.inputs.record_ids.index(source.filepath)
    clean_mask = context.inputs.fit_masks[source_index]
    plan = context.plan
    assert plan.candidates is not None
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=plan.acquisition_profile.discovery.maximum_spacing_ratio,
    )
    references: dict[tuple[int, str, str, str, str], Row] = {}
    for scenario, scenario_name in stage2.SCENARIOS.items():
        raw_records = [
            SpectralRecord(
                filepath=f"synthetic/scenario-{scenario}/noise-free/potential-{i}",
                datetime=None, voltage=float(potential), suffix=i,
                spot_folder="SPOTA1", spot_letter="A", wavenumbers=grid.copy(),
                intensities=background + stage2.scenario_signal(grid, scenario, float(potential)),
                metadata={"is_voltage_applied": True, "synthetic": True},
            )
            for i, potential in enumerate(stage2.POTENTIALS)
        ]
        synthetic_plan = replace(
            plan, candidates=replace(
                plan.candidates, record_ids=tuple(record.filepath for record in raw_records),
                record_digests=(),
            ),
        )
        working = _prepare_staged_working_records(
            raw_records, context.config, plan.acquisition_profile, cancel_check=None,
        )
        inputs = _build_staged_region_input(
            working, context.region, synthetic_plan, provider, cancel_check=None,
        )
        for reference in REFERENCES[1:]:
            records = []
            for i, raw in enumerate(raw_records):
                clean = reference == "clean_native_descriptor_slope"
                x = grid if clean else inputs.x_values[i]
                y = stage2.scenario_signal(grid, scenario, float(raw.voltage)) if clean else (
                    inputs.corrected_y_values[i]
                )
                sigma = input_sigma if clean else inputs.sigma_values[i]
                mask = clean_mask if clean else inputs.fit_masks[i]
                if not np.array_equal(x, grid) or not np.array_equal(mask, clean_mask):
                    raise ValueError("Noise-free references must retain the registered grid and fit mask.")
                for values in evaluate_record(
                    x, y, sigma, mask, protocol_version="v2",
                    native_indices=np.searchsorted(grid, x), acquisition_grid=grid,
                ):
                    records.append({
                        "region_id": context.region.region_id, "spot_id": "A",
                        "record_id": raw.filepath, "potential_v": raw.voltage, **values,
                    })
            for slope in slope_rows(records, protocol_version="v2"):
                name, window = slope["observable"], slope["window"]
                if not (name in ("A", "C", "P") or (
                    window == "W_full" and name in ("C_half", "C_f_0_25", "C_f_0_75")
                )):
                    continue
                for estimator, prefix in (("ols", "ols"), ("wls", "weighted")):
                    key = (scenario, window, slope["background"], name, estimator)
                    if key not in references:
                        area = name == "A"
                        references[key] = {
                            "scope_label": SCOPE_LABEL, "scenario": scenario,
                            "scenario_name": scenario_name, "window": window,
                            "background": slope["background"], "descriptor": name,
                            "estimator": estimator, "units": slope["units"],
                            "imposed_translation_slope": None if area else (
                                1.5 if scenario == 2 else 0.0
                            ),
                            "imposed_translation_slope_reason": (
                                "dimensionally_invalid_reference" if area else None
                            ),
                        }
                    references[key].update({
                        reference: slope[f"{prefix}_slope"],
                        f"{reference}_reason": slope[f"{prefix}_reason"],
                        f"{reference}_n_records": slope[f"n_{estimator}"],
                    })
    return [references[key] for key in sorted(references)]


def summarize_correction(
    slopes: list[Row], references: list[Row], *, n_requested: int = stage2.REPLICATES,
) -> list[Row]:
    """Report finite-replicate error, retaining separate slope and SE eligibility."""
    members: dict[tuple[int, str, str, str], list[Row]] = defaultdict(list)
    for row in slopes:
        members[(row["scenario"], row["window"], row["background"], row["descriptor"])].append(row)
    summaries = []
    for reference in references:
        key = tuple(reference[field] for field in ("scenario", "window", "background", "descriptor"))
        estimator = reference["estimator"]
        group = members[key]
        valid_slopes = [
            row for row in group if row[f"{estimator}_slope"] is not None
            and np.isfinite(row[f"{estimator}_slope"])
        ]
        valid_se = [
            row for row in group if row[f"{estimator}_se"] is not None
            and np.isfinite(row[f"{estimator}_se"]) and row[f"{estimator}_se"] >= 0
        ]
        paired = [row for row in valid_slopes if row in valid_se]
        values = np.asarray([row[f"{estimator}_slope"] for row in valid_slopes], dtype=float)
        errors = np.asarray([row[f"{estimator}_se"] for row in paired], dtype=float)
        paired_values = np.asarray([row[f"{estimator}_slope"] for row in paired], dtype=float)
        n = values.size
        mean = float(values.mean()) if n else None
        sd = float(values.std(ddof=1)) if n > 1 else None
        mean_se = float(errors.mean()) if errors.size else None
        rms_se = float(np.sqrt(np.mean(errors**2))) if errors.size else None
        paired_sd = float(paired_values.std(ddof=1)) if paired_values.size > 1 else None
        summary = {
            **reference, "n_requested": n_requested, "n_valid_slopes": int(n),
            "n_valid_se": len(valid_se), "paired_n_for_se_sd_comparison": len(paired),
            "mean_slope": mean, "mean_slope_mcse": sd / np.sqrt(n) if sd is not None else None,
            "sd": sd, "sd_mcse": sd / np.sqrt(2 * (n - 1)) if sd is not None else None,
            "mean_reported_se": mean_se, "rms_reported_se": rms_se,
            "reported_se_summary_population": "paired_valid_slope_and_se",
            "paired_slope_sd": paired_sd,
            "mean_reported_se_over_paired_sd": mean_se / paired_sd
            if mean_se is not None and paired_sd is not None and paired_sd > 0 else None,
            "rms_reported_se_over_paired_sd": rms_se / paired_sd
            if rms_se is not None and paired_sd is not None and paired_sd > 0 else None,
        }
        for name in REFERENCES:
            target = reference[name]
            summary[f"bias_against_{name}"] = mean - target if mean is not None and target is not None else None
            summary[f"rmse_against_{name}"] = float(np.sqrt(np.mean((values - target)**2))) if n and target is not None else None
        summaries.append(summary)
    return summaries


def build_joint_descriptor_vectors(slopes: list[Row]) -> Row:
    """Build OLS vectors on registered replicate IDs; withhold, never impute."""
    conditions = sorted({(row["window"], row["background"], row["descriptor"]) for row in slopes})
    aliases = [condition for condition in conditions if condition[2] == "C_f_0_50"
               and (*condition[:2], "C_half") in conditions]
    conditions = [condition for condition in conditions if condition not in aliases]
    order = [f"{name}({window},{background})" for window, background, name in conditions]
    replicate_ids = sorted({row["replicate"] for row in slopes})
    lookup = {
        (row["replicate"], row["window"], row["background"], row["descriptor"]): row
        for row in slopes
    }
    if len(lookup) != len(slopes):
        raise ValueError("Joint vectors require one registered row per replicate and condition.")
    values, unavailable = [], []
    for replicate in replicate_ids:
        vector, reasons = [], {}
        for condition, label in zip(conditions, order, strict=True):
            row = lookup.get((replicate, *condition))
            value = None if row is None else row["ols_slope"]
            if value is None or not np.isfinite(value):
                value = None
                reasons[label] = "missing_registered_row" if row is None else (
                    row["ols_reason"] or "unavailable_ols_slope"
                )
            vector.append(value)
        values.append(vector)
        unavailable.append(reasons)
    return {
        "values": values, "record_ids": [f"replicate-{r}" for r in replicate_ids],
        "replicate_ids": replicate_ids, "descriptor_order": order,
        "unavailable_reasons": unavailable,
        "dropped_aliases": [f"{name}({window},{background})" for window, background, name in aliases],
        "alias_policy": "Drop C_f_0_50 exactly once per condition when C_half is present.",
        "registered_alias_already_omitted": not any(c[2] == "C_f_0_50" for c in conditions + aliases),
    }


def estimate_joint_descriptor_covariance(joint: Row) -> Row:
    """Sample covariance/correlation from the same complete-case replicate set."""
    complete = [i for i, vector in enumerate(joint["values"]) if all(v is not None for v in vector)]
    size = len(joint["descriptor_order"])
    covariance: list[list[float | None]] = [[None] * size for _ in range(size)]
    correlation: list[list[float | None]] = [[None] * size for _ in range(size)]
    if len(complete) >= 2:
        matrix = np.asarray([joint["values"][i] for i in complete], dtype=float)
        cov = np.atleast_2d(np.cov(matrix, rowvar=False, ddof=1))
        covariance = cov.tolist()
        scales = np.sqrt(np.diag(cov))
        for i in range(size):
            for j in range(size):
                if scales[i] > 0 and scales[j] > 0:
                    correlation[i][j] = float(cov[i, j] / (scales[i] * scales[j]))
    return {
        "scope_label": SCOPE_LABEL, "descriptor_order": joint["descriptor_order"],
        "covariance": covariance, "correlation": correlation,
        "replicate_ids": [joint["replicate_ids"][i] for i in complete],
        "record_ids": [joint["record_ids"][i] for i in complete],
        "estimation_method": "complete_case_sample_covariance_ddof_1; Pearson correlation",
        "diagnostics": {
            "n_requested": len(joint["values"]), "n_complete": len(complete),
            "unavailable_reason": "fewer_than_two_complete_replicates" if len(complete) < 2 else None,
            "excluded_replicates": [
                {"replicate": r, "reasons": reasons} for i, (r, reasons) in enumerate(zip(
                    joint["replicate_ids"], joint["unavailable_reasons"], strict=True,
                )) if i not in complete
            ],
            "constant_descriptor_correlation_policy": "unavailable, not zero",
        },
        "dropped_aliases": joint["dropped_aliases"],
        "alias_policy": joint["alias_policy"],
        "registered_alias_already_omitted": joint["registered_alias_already_omitted"],
    }


def summary_markdown(summaries: list[Row]) -> str:
    lines = [
        "# Stage-2 correction: context-only raw synthetic pipeline",
        "",
        "Report only. Registered Stage-2 files, scenarios, replicates, native grids, "
        "descriptor definitions and acceptance criteria are unchanged.",
        "",
        "## Reference meanings and uncertainty",
        "",
        "- imposed_translation_slope is the generator's rigid translation: 1.5 for "
        "translation and 0 otherwise. For A it is dimensionally_invalid_reference; "
        "no area bias or RMSE against a position-unit reference is calculated.",
        "- clean_native_descriptor_slope evaluates the signal alone on the registered "
        "native context grid and fit mask, without background or preprocessing.",
        "- noise_free_pipeline_descriptor_slope evaluates signal plus the same fixed "
        "background, without random noise, through the registered staged preprocessing.",
        "- Both deterministic references use the same v2 OLS/WLS with-intercept policy. "
        "Clean-native WLS supplies the source's fixed input noise sigma for conditional "
        "descriptor SEs, without adding noise to the signal. Pipeline WLS uses its "
        "independently re-estimated sigma at each potential, exactly as Stage 2 does. "
        "Zero/unavailable SEs remain ineligible for WLS; no substitute weights are used.",
        "- SD uses ddof=1; mean_slope_mcse = SD/sqrt(n_valid_slopes); sd_mcse = "
        "SD/sqrt(2*(n_valid_slopes-1)), a normal-sampling approximation. Unavailable "
        "slopes are not zero. SE summaries and SE/SD comparisons use the same paired "
        "valid-slope/valid-SE replicates; separate eligibility counts are retained.",
        "",
        "For shape scenarios, RMSE versus imposed translation is **disagreement with a "
        "rigid-shift reading**, not descriptor error. A descriptor can correctly respond "
        "to changing shape or component intensity at fixed component centers. Conditional "
        "SE/SD agreement does not validate 4AB uncertainty or confidence-interval coverage.",
        "",
        "This is a context-only raw synthetic pipeline: despiking and endpoint leveling "
        "act on the synthetic context range, not the full acquisition range. B_none "
        "means no additional descriptor-stage background subtraction after staged "
        "preprocessing/arPLS, not raw-signal processing with arPLS alone.",
        "",
        "## Primary conditions (OLS and WLS kept separate)",
        "",
        "| Scenario | Descriptor (window, background) | Estimator | Imposed | Clean native | Noise-free pipeline | Mean slope | SD | Mean MCSE |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in stage2.primary_rows(summaries):
        values = [row[name] for name in (*REFERENCES, "mean_slope", "sd", "mean_slope_mcse")]
        formatted = ["dimensionally_invalid_reference" if value is None and i == 0
                     and row["descriptor"] == "A" else
                     "unavailable" if value is None else f"{value:.9g}"
                     for i, value in enumerate(values)]
        lines.append(
            f"| {row['scenario_name']} | {row['descriptor']} ({row['window']}, "
            f"{row['background']}) | {row['estimator'].upper()} | " + " | ".join(formatted) + " |"
        )
    lines.extend([
        "", "Area slopes retain native intensity * cm-1 / V; position slopes use cm-1 / V.",
        "", "## Joint vectors and provenance", "",
        "joint_vectors.csv contains OLS slopes from the stored replicate CSV, one vector "
        "per scenario and replicate. Exact C_f_0_50 aliases are omitted when C_half is "
        "present, with the policy and actual omissions recorded in joint_covariance.json. "
        "Covariance uses complete-case replicate vectors with ddof=1; correlation shares "
        "that set. Missing slopes are retained with reasons and are never imputed.",
        "",
        "correction_summary.csv and reference_slopes.csv contain all 18 registered "
        "descriptor conditions under both regressions for all five scenarios. manifest.json "
        "binds inputs, scripts, source bytes, git HEAD and all outputs, including before/after "
        "hashes for every registered Stage-2 file.",
        "",
        "software_status: COMPLETE_RUN; see manifest.json and the invoking verification receipts.",
        "scientific_status: CHARACTERIZATION_CORRECTION_ONLY; no validation, inversion, "
        "new thresholds, altered 4AB slopes, or holdout access.",
        "native_gui_status: NOT_EXERCISED; the real surface is the correction CLI.",
        "",
        "Open user decisions: none within this correction. Next action: none. "
        "Do not tune scenarios, change registered outputs or treat these conditional "
        "references as a physical frequency-shift correction.",
    ])
    return "\n".join(lines) + "\n"


def registered_hashes(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): file_sha256(p)
            for p in sorted(directory.rglob("*")) if p.is_file()}


def read_registered_slopes(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows: list[Row] = list(csv.DictReader(stream))
    for row in rows:
        for field in ("scenario", "replicate"):
            row[field] = int(row[field])
        for field in ("ols_slope", "ols_se", "wls_slope", "wls_se"):
            row[field] = float(row[field]) if row[field] else None
    expected = set(range(stage2.REPLICATES))
    groups: dict[tuple[int, str, str, str], set[int]] = defaultdict(set)
    for row in rows:
        groups[(row["scenario"], row["window"], row["background"], row["descriptor"])].add(row["replicate"])
    if len(rows) != 5 * 18 * stage2.REPLICATES or len(groups) != 5 * 18 or any(
        replicate_ids != expected for replicate_ids in groups.values()
    ) or {key[0] for key in groups} != set(stage2.SCENARIOS):
        raise ValueError("The registered slope CSV must contain five scenarios, 18 conditions and R=50.")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--analysis-type", required=True, choices=("nir",))
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--stage2-dir", default=str(ROOT / ".omc/state/band-v2-20261013/stage2"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        parser.error("--output-dir must be NEW; an existing destination is never replaced.")
    registered = Path(args.stage2_dir).expanduser().resolve()
    if registered == output or registered in output.parents:
        parser.error("--output-dir cannot be inside the registered Stage-2 directory.")
    started = perf_counter()
    before = registered_hashes(registered)
    registered_manifest = json.loads((registered / "manifest.json").read_text(encoding="utf-8"))
    if any(before.get(name) != digest for name, digest in registered_manifest["outputs_sha256"].items()):
        raise ValueError("A registered Stage-2 output no longer matches its manifest.")
    input_paths = [
        *sorted(p for p in registered.rglob("*") if p.is_file()), Path(args.analysis_plan).resolve(),
        stage2.PROTOCOL, ROOT / "docs/decisions/2026-10-13-band-descriptor.md",
        ROOT / ".omc/state/pro-v2-review-20261014/pro-answer.txt",
        Path(__file__), ROOT / "scripts/band_v2_stage1_operator.py", Path(stage2.__file__),
        ROOT / "tests/test_band_v2_stage2_correction.py",
        *[ROOT / path for path in registered_manifest["code_sha256"]],
    ]
    input_hashes = {str(path.resolve()): file_sha256(path) for path in input_paths}
    context = load_sensitivity_inputs(
        args.analysis_plan, args.base_dir, args.analysis_type, args.region_id,
    )
    source, grid, background, _ = stage2.source_setup(context)
    with (registered / "source_context.csv").open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if not np.array_equal(grid, np.asarray([float(r["x_cm1"]) for r in source_rows])) or not (
        np.array_equal(background, np.asarray([float(r["fixed_background"]) for r in source_rows]))
    ):
        raise ValueError("The loaded source grid/background differs from registered Stage 2.")
    if context.parent_plan_file_sha256 != registered_manifest["parent_plan"]["sha256"] or (
        context.region.region_id != registered_manifest["parent_plan"]["region_id"]
        or source.filepath != registered_manifest["source_record_id"]
    ):
        raise ValueError("The correction must use the registered parent plan, region and source.")
    source_hashes = {record_id: file_sha256(record_id) for record_id in context.records_by_id}
    slopes = read_registered_slopes(registered / "stage2_slopes.csv")
    references = compute_reference_slopes(context)
    summaries = summarize_correction(slopes, references)
    vectors, covariance = [], {}
    for scenario, scenario_name in stage2.SCENARIOS.items():
        joint = build_joint_descriptor_vectors([r for r in slopes if r["scenario"] == scenario])
        covariance[str(scenario)] = {"scenario_name": scenario_name, **estimate_joint_descriptor_covariance(joint)}
        for replicate, values, reasons in zip(
            joint["replicate_ids"], joint["values"], joint["unavailable_reasons"], strict=True,
        ):
            vectors.append({
                "scope_label": SCOPE_LABEL, "scenario": scenario, "scenario_name": scenario_name,
                "replicate": replicate, "record_id": f"scenario-{scenario}/replicate-{replicate}",
                "unavailable_reasons": reasons,
                **dict(zip(joint["descriptor_order"], values, strict=True)),
            })
    assert_parent_plan_unchanged(context.parent_plan_path, context.parent_plan_file_sha256)
    after = registered_hashes(registered)
    if before != after or any(file_sha256(path) != digest for path, digest in input_hashes.items()):
        raise ValueError("Registered Stage-2 files or correction inputs changed during the run.")
    if any(file_sha256(path) != digest for path, digest in source_hashes.items()):
        raise ValueError("Source raw bytes changed during the run.")
    output.mkdir(parents=True)
    for name, rows in (
        ("reference_slopes.csv", references), ("correction_summary.csv", summaries),
        ("joint_vectors.csv", vectors),
    ):
        write_csv(output / name, rows)
    with (output / "joint_covariance.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(covariance, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    with (output / "correction_summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(summary_markdown(summaries))
    manifest = {
        "report_only": True, "scope_label": SCOPE_LABEL, "correction_of_stage": 2,
        "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "inputs_sha256": input_hashes, "source_sha256": source_hashes,
        "registered_stage2_sha256_before": before, "registered_stage2_sha256_after": after,
        "registered_stage2_unchanged": before == after,
        "registered_runtime_code_sha256": registered_manifest["code_sha256"],
        "outputs_sha256": registered_hashes(output),
        "counts": {"reference_rows": len(references), "summary_rows": len(summaries),
                   "joint_vectors": len(vectors), "scenarios": len(covariance),
                   "descriptor_conditions": 18, "replicates_per_scenario": stage2.REPLICATES},
        "command": [sys.executable, str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
        "elapsed_seconds": perf_counter() - started,
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"COMPLETE scope={SCOPE_LABEL} output={output} reference_rows={len(references)} "
          f"summary_rows={len(summaries)} joint_vectors={len(vectors)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
