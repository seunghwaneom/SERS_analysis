"""CLI for the frozen native-grid center/asymmetry injection-recovery study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .background_sensitivity import (
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from .background_sensitivity_cli import _output_directory, _write_json, build_manifest
from .background_sensitivity_reporting import write_csv
from .background_sensitivity_types import SensitivitySpec
from .shape_identifiability import (
    DEFAULT_REPLICATES,
    IDENTIFIABILITY_SCHEMA,
    read_shape_sidecar,
    run_shape_identifiability,
)

PROTOCOL_PATH = Path(__file__).resolve().parent.parent / ".omc/state/identifiability-20261013/PROTOCOL.md"
INPUT_FILES = ("shape_sensitivity.json", "manifest.json")


def _sidecar_hashes(directory: Path) -> dict[str, str]:
    return {name: file_sha256(directory / name) for name in INPUT_FILES}


def _assert_sidecar_unchanged(directory: Path, before: dict[str, str]) -> dict[str, str]:
    after = _sidecar_hashes(directory)
    if after != before:
        changed = ", ".join(name for name in INPUT_FILES if before[name] != after[name])
        raise ValueError(f"Input shape sidecar file bytes changed during identifiability study: {changed}.")
    return after


def render_identifiability_summary(payload: dict[str, Any]) -> str:
    """Describe recovery counts without thresholds or inferential claims."""
    def number(value: float | None) -> str:
        return "not evaluable" if value is None else f"{value:.6g}"

    lines = [
        "# Center shift and asymmetry identifiability",
        "",
        f"Noisy replicates per SPOT and truth: {payload['replicates']}. Replicate 0 is zero noise and excluded below.",
        "Selection uses the smaller AICc; an exact tie selects neither model.",
        "Rates, Delta categories and simulated fractions exclude failed or non-evaluable comparisons.",
        "Slope statistics use each model's successful fitted slopes, with sample SD (ddof=1).",
        "All slopes are in cm-1/V. No pass/fail thresholds are applied.",
        "",
        "| SPOT | Truth | Generating model selected / attempted | Eligible comparisons | Selection rate | Truth slope | M_shared slope mean +/- SD | M_asym slope mean +/- SD | Real Delta | Simulated Delta >= real | Failed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["summary_rows"]:
        means = [
            f"{number(row[f'{model}_slope_mean'])} +/- {number(row[f'{model}_slope_sd'])}"
            for model in ("M_shared", "M_asym")
        ]
        lines.append(
            f"| {row['spot_id']} | {row['truth']} | {row['selection_count']}/{row['replicates']} "
            f"| {row['eligible_count']} | {number(row['selection_rate'])} "
            f"| {number(row['truth_slope_cm1_per_v'])} | {means[0]} | {means[1]} "
            f"| {number(row['real_delta_aicc'])} "
            f"| {row['simulated_delta_at_least_real_count']}/{row['eligible_count']} "
            f"({number(row['simulated_delta_at_least_real_fraction'])}) | {row['failed_count']} |"
        )
    lines.extend((
        "",
        "Delta = AICc(M_shared) - AICc(M_asym). Local identifiability and slope RMSE are recorded in identifiability.json.",
        "No calibrated probability or p-value is claimed.",
        "",
    ))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape-sidecar-dir", required=True)
    parser.add_argument("--analysis-plan")
    parser.add_argument("--base-dir")
    parser.add_argument("--analysis-type", choices=("nir",), default="nir")
    parser.add_argument("--region-id")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--replicates", type=int, default=DEFAULT_REPLICATES,
        help="Noisy replicates per truth (protocol: 20); an explicit override is recorded.",
    )
    args = parser.parse_args(argv)
    try:
        output = _output_directory(args.output_dir)
        if args.replicates < 1:
            raise ValueError("Replicates must be a positive integer; protocol default is 20.")
        sidecar = Path(args.shape_sidecar_dir).expanduser().resolve(strict=True)
        before = _sidecar_hashes(sidecar)
        payload, source_manifest = read_shape_sidecar(sidecar)
        parent = Path(args.analysis_plan or source_manifest["parent_plan_path"]).expanduser().resolve(strict=True)
        parent_hash = file_sha256(parent)
        if parent_hash != source_manifest["parent_plan_file_sha256"]:
            raise ValueError("Sidecar parent plan SHA-256 mismatch.")
        region_id = args.region_id
        if region_id is None:
            regions = source_manifest["region_ids"]
            if len(regions) != 1:
                raise ValueError("Specify --region-id for a sidecar with multiple regions.")
            region_id = regions[0]
        protocol_hash = file_sha256(PROTOCOL_PATH)
        try:
            context = load_sensitivity_inputs(
                parent, args.base_dir or source_manifest["base_dir"], args.analysis_type, region_id,
            )
            result = run_shape_identifiability(
                context, payload, source_manifest, replicates=args.replicates,
            )
            after = _assert_sidecar_unchanged(sidecar, before)
            assert_parent_plan_unchanged(parent, parent_hash)
            if file_sha256(PROTOCOL_PATH) != protocol_hash:
                raise ValueError("Frozen identifiability protocol bytes changed during study.")
            native_manifest = build_manifest(context, SensitivitySpec())
            manifest = {
                "schema": IDENTIFIABILITY_SCHEMA,
                "protocol_path": str(PROTOCOL_PATH),
                "protocol_sha256": protocol_hash,
                "shape_sidecar_dir": str(sidecar),
                "input_sidecar_sha256_before": before,
                "input_sidecar_sha256_after": after,
                "parent_plan_path": str(parent),
                "parent_plan_file_sha256": parent_hash,
                "code_commit": native_manifest["code_commit"],
                "library_versions": native_manifest["library_versions"],
                "base_dir": context.config.base_dir,
                "analysis_type": args.analysis_type,
                "region_id": region_id,
                "base_input_sha256": native_manifest["base_input_sha256"],
                "replicates": args.replicates,
                "protocol_default_replicates": DEFAULT_REPLICATES,
                "replicates_explicitly_changed": args.replicates != DEFAULT_REPLICATES,
                "execution": {
                    **source_manifest["execution"],
                    "incumbent_policy": "generating_truth_shared_projection_or_asymmetry_expansion",
                    "shared_asymmetry_projection": "arithmetic_mean_of_record_asymmetries",
                    "noise_seed_fields": ["spot_id", "truth", "replicate"],
                    "noise_seed_encoding": "compact_utf8_json_sha256_first_8_bytes_little_endian",
                    "noise_generator": "numpy.default_rng",
                    "local_correlation": "Pearson_on_record_native_masked_weighted_Jacobian_columns",
                    "condition_scaling": "Jacobian_columns_divided_by_Euclidean_norm",
                },
            }
            result["provenance"] = manifest
            json.dumps(result, allow_nan=False, sort_keys=True)
            output.mkdir(parents=True, exist_ok=True)
            _output_directory(str(output))
            _write_json(output / "manifest.json", manifest)
            _write_json(output / "identifiability.json", result)
            write_csv(output / "replicates.csv", result["replicate_rows"])
            write_csv(output / "summary.csv", result["summary_rows"])
            with (output / "identifiability_summary.md").open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(render_identifiability_summary(result))
        finally:
            assert_parent_plan_unchanged(parent, parent_hash)
            _assert_sidecar_unchanged(sidecar, before)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"shape identifiability: {exc}", file=sys.stderr)
        return 2
    print(output)
    print(f"replicate rows: {len(result['replicate_rows'])}")
    print(f"failed noisy comparisons: {sum(row['failed_count'] for row in result['summary_rows'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
