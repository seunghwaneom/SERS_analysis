"""CLI for the immutable-parent shared-shape relaxation sensitivity sidecar."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

from .background_sensitivity import (
    SensitivityInputs,
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
)
from .background_sensitivity_cli import (
    _output_directory,
    _write_json,
    build_manifest as build_background_manifest,
)
from .background_sensitivity_types import SensitivitySpec
from .shape_sensitivity import run_shape_sensitivity
from .shape_sensitivity_types import (
    SHAPE_SENSITIVITY_POLICY_VERSION,
    SHAPE_SENSITIVITY_SCHEMA,
    ShapeSensitivitySpec,
)


def build_manifest(context: SensitivityInputs, spec: ShapeSensitivitySpec) -> dict[str, Any]:
    """Reuse the frozen native input fingerprint and declare the shape policy."""
    manifest = build_background_manifest(context, SensitivitySpec())
    execution = manifest["execution"]
    execution.pop("incumbent_reason")
    execution.pop("background_order")
    execution.update({
        "fit_attempts": max(spec.minimum_starts, context.fitter_options["fit_attempts"]),
        "incumbent_policy": "expanded_shared_optimum_plus_independent_starts",
        "background_mode": "none",
        "variant_order": list(spec.variants),
        "relaxed_solver": {"method": "trf", "loss": "linear", "tr_solver": "exact"},
        "relaxed_width_parametrization": "sigma",
        "independent_start_seed_fields": [
            "parent_random_seed", "spot_id", "family", "component_count", "variant", "start_index",
        ],
        "bounds_source": "StagedRegionFitter._sigma_bounds_and_voltage_matrix_physical_bounds",
    })
    manifest.update({
        "schema": SHAPE_SENSITIVITY_SCHEMA,
        "policy_version": SHAPE_SENSITIVITY_POLICY_VERSION,
        "spec": asdict(spec),
    })
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--analysis-type", required=True, choices=("nir",))
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        output = _output_directory(args.output_dir)
        parent_path = Path(args.analysis_plan).expanduser().resolve(strict=True)
        parent_hash = file_sha256(parent_path)
        try:
            context = load_sensitivity_inputs(
                parent_path, args.base_dir, args.analysis_type, args.region_id,
            )
            spec = ShapeSensitivitySpec()
            manifest = build_manifest(context, spec)
            output.mkdir(parents=True, exist_ok=True)
            _output_directory(str(output))
            _write_json(output / "manifest.json", manifest)
            trials = run_shape_sensitivity(
                context.inputs, context.region, context.plan.acquisition_profile,
                context.records_by_id, spec=spec, **context.fitter_options,
            )
            from .shape_sensitivity_reporting import (
                build_shape_sensitivity_payload,
                render_shape_summary_markdown,
                write_csv,
            )

            payload = build_shape_sensitivity_payload(trials, spec=spec, provenance=manifest)
            assert_parent_plan_unchanged(parent_path, parent_hash)
            _write_json(output / "shape_sensitivity.json", payload)
            write_csv(output / "model_comparison.csv", payload["model_comparison"])
            write_csv(output / "record_diagnostics.csv", payload["record_diagnostics"])
            with (output / "shape_sensitivity_summary.md").open(
                "x", encoding="utf-8", newline="\n",
            ) as stream:
                stream.write(render_shape_summary_markdown(payload))
        finally:
            assert_parent_plan_unchanged(parent_path, parent_hash)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"shape sensitivity: {exc}", file=sys.stderr)
        return 2
    print(output)
    print(f"sensitivity_observation: {payload['sensitivity_observation']}")
    print(f"assessment_completeness: {payload['assessment_completeness']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
