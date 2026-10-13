"""CLI for the immutable-parent residual-background sensitivity sidecar."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np

from .background_sensitivity import (
    SensitivityInputs,
    assert_parent_plan_unchanged,
    file_sha256,
    load_sensitivity_inputs,
    run_background_sensitivity,
)
from .background_sensitivity_types import (
    BACKGROUND_SENSITIVITY_POLICY_VERSION,
    BACKGROUND_SENSITIVITY_SCHEMA,
    SensitivitySpec,
)
from .pipeline import _thaw_staged_json
from .types import canonical_sha256


def _array_sha256(values: np.ndarray, dtype: str) -> str:
    return sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def build_manifest(context: SensitivityInputs, spec: SensitivitySpec) -> dict[str, Any]:
    record_inputs = [
        {
            "record_id": record_id,
            "n_points": int(np.count_nonzero(mask)),
            "x_sha256": _array_sha256(x[mask], "<f8"),
            "y_sha256": _array_sha256(y[mask], "<f8"),
            "sigma_sha256": _array_sha256(sigma[mask], "<f8"),
            "fit_mask_sha256": _array_sha256(mask, "|b1"),
            "baseline_sha256": _array_sha256(baseline, "<f8"),
            "native_context_point_count": int(x.size),
        }
        for record_id, x, y, sigma, mask, baseline in zip(
            context.inputs.record_ids, context.inputs.x_values,
            context.inputs.corrected_y_values, context.inputs.sigma_values,
            context.inputs.fit_masks, context.inputs.baseline_values,
            strict=True,
        )
    ]
    scientific_input = {
        "region_id": context.region.region_id,
        "bounds_cm1": list(context.region.bounds_cm1),
        "candidate_ids": list(context.region.candidate_ids),
        "records": record_inputs,
        "matrices": [
            {
                "matrix_id": matrix.matrix_id,
                "matrix_input_sha256": matrix.matrix_input_sha256,
                "spot_ids": list(dict.fromkeys(row.spot_id for row in matrix.rows)),
                "record_ids": [row.record_id for row in matrix.rows],
                "row_statuses": [row.row_status for row in matrix.rows],
                "status": matrix.status,
            }
            for matrix in context.matrices
        ],
        "baseline_provenance": _thaw_staged_json(context.inputs.baseline_provenance),
        "profile_sha256": context.config.acquisition_profile_sha256,
        "likelihood": context.inputs.likelihood,
        "shared_structure": "record_local_height_center_spot_shared_width_eta_asymmetry",
        "width_parametrization": context.fitter_options["width_parametrization"],
    }
    try:
        code_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        code_commit = None
    return {
        "schema": BACKGROUND_SENSITIVITY_SCHEMA,
        "schema_version": 1,
        "policy_version": BACKGROUND_SENSITIVITY_POLICY_VERSION,
        "spec": asdict(spec),
        "parent_plan_path": str(context.parent_plan_path),
        "parent_plan_file_sha256": context.parent_plan_file_sha256,
        "parent_plan_content_sha256": context.plan.content_sha256,
        "code_commit": code_commit,
        "library_versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "pybaselines")},
        },
        "analysis_type": "nir",
        "base_dir": context.config.base_dir,
        "base_input_sha256": canonical_sha256(scientific_input),
        "input": scientific_input,
        "region_ids": [context.region.region_id],
        "spot_ids": list(dict.fromkeys(
            row.spot_id for matrix in context.matrices for row in matrix.rows
        )),
        "record_ids": list(context.inputs.record_ids),
        "component_count_scope": list(spec.component_counts),
        "higher_counts_not_tested": len(context.region.candidate_ids) > 2,
        "execution": {
            **dict(context.fitter_options),
            "fit_attempts": max(
                spec.minimum_starts, context.fitter_options["fit_attempts"],
            ),
            "assessment_max_rounds": 1,
            "seed_source": "reconstructed",
            "incumbent_policy": "independent_starts_only",
            "incumbent_reason": "fit_voltage_matrix_has_no_initial_vector_argument",
            "background_order": list(spec.background_modes),
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _output_directory(path: str) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output directory must not exist or must be empty; never overwrite.")
    return output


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
            spec = SensitivitySpec()
            manifest = build_manifest(context, spec)
            output.mkdir(parents=True, exist_ok=True)
            _output_directory(str(output))
            _write_json(output / "manifest.json", manifest)
            trials = run_background_sensitivity(
                context.inputs, context.region, context.plan.acquisition_profile,
                context.records_by_id, spec=spec, **context.fitter_options,
            )
            from .background_sensitivity_reporting import (
                build_sensitivity_payload,
                render_summary_markdown,
                write_csv,
            )

            payload = build_sensitivity_payload(trials, spec=spec, provenance=manifest)
            assert_parent_plan_unchanged(parent_path, parent_hash)
            _write_json(output / "background_sensitivity.json", payload)
            write_csv(output / "model_comparison.csv", payload["model_comparison"])
            write_csv(output / "record_diagnostics.csv", payload["record_diagnostics"])
            with (output / "sensitivity_summary.md").open(
                "x", encoding="utf-8", newline="\n",
            ) as stream:
                stream.write(render_summary_markdown(payload))
        finally:
            assert_parent_plan_unchanged(parent_path, parent_hash)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"background sensitivity: {exc}", file=sys.stderr)
        return 2
    print(output)
    print(f"sensitivity_observation: {payload['sensitivity_observation']}")
    print(f"assessment_completeness: {payload['assessment_completeness']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
