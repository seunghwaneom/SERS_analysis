"""Execute an explicitly declared, bounded synthetic CC model-confusion protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import voigt_profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sers_core.cc_mechanism import CCFitSettings, NUMERICS, compare_cc_models, profile_cc_point
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
from sers_core.types import SpectralRecord

_GENERATING_FAMILIES = ("E-ratio", "F-dark")


def generate_series(protocol: dict[str, Any], scenario: dict[str, Any], seed: int, root: Path) -> list[SpectralRecord]:
    """Independent generative equations, not the fitted implementation."""
    if scenario.get("family") not in _GENERATING_FAMILIES:
        raise ValueError(f"Unsupported generating family: {scenario.get('family')!r}")
    rng = np.random.default_rng(seed)
    windows = protocol["windows_cm1"]
    step = protocol["native_step_cm1"]
    x = np.concatenate([np.arange(low, high + step * 0.1, step) for low, high in windows])
    records = []
    for u in protocol["voltages_V"]:
        if scenario["family"] == "F-dark":
            hamiltonian = np.array([[scenario["f0"] + scenario["mf"] * u, scenario["g"]],
                                    [scenario["g"], scenario["b0"] + scenario["mb"] * u]])
            centers, vectors = np.linalg.eigh(hamiltonian)
            weights = vectors[0] ** 2 * np.array([1.0, scenario["kappa"]])
        else:
            centers = np.array([scenario["low0"] + scenario["low_slope"] * u,
                                scenario["high0"] + scenario["high_slope"] * u])
            ratio = scenario["ratio0"] * np.exp(scenario["log_ratio_slope"] * u)
            weights = np.array([1.0, ratio]) / (1 + ratio)
        areas = protocol["total_cc_area_at_zero"] * (1 + 0.15 * u) * weights
        widths = protocol["lorentz_hwhm_cm1"]
        signal = sum(areas[j] * voigt_profile(x - centers[j], protocol["instrument_sigma_cm1"], widths[j]) for j in range(2))
        cn_center = protocol["cn_center_cm1"] + protocol["cn_slope_cm1_per_V"] * u
        signal += protocol["cn_area_at_zero"] * (1 - 0.1 * u) * voigt_profile(x - cn_center, protocol["instrument_sigma_cm1"], widths[2])
        for j, (low, high) in enumerate(windows):
            mask = (x >= low) & (x <= high)
            signal[mask] += 2.0 + j + (0.4 if j == 0 else -0.5) * (x[mask] - (low + high) / 2) / ((high - low) / 2)
        y = signal + rng.normal(0.0, protocol["noise_sigma_counts"], x.size)
        filepath = root / "Au" / "CPA" / "SPOTA1" / f"CPA_{u:+.17g}V.asc"
        records.append(SpectralRecord(
            filepath=str(filepath.resolve()), datetime=None, voltage=float(u), suffix=0,
            spot_folder="SPOTA1", spot_letter="A", wavenumbers=x.copy(), intensities=y,
            metadata={"metal_group_path": "Au", "is_voltage_applied": True,
                      "voltage_kind": "applied", "voltage_type": "V",
                      "voltage_label": f"{u:+.17g} V", "sam_compound": "CPA", "synthetic": True},
        ))
    return records


def _settings(protocol: dict[str, Any], seed: int) -> CCFitSettings:
    values = dict(protocol["model_settings"])
    values.update({key: protocol[key] for key in ("windows_cm1", "center_bounds_cm1", "instrument_sigma_cm1", "noise_sigma_counts")})
    values["random_seed"] = seed
    return CCFitSettings(**values)


def _dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run_protocol(protocol_path: Path, output: Path) -> dict[str, Any]:
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    if protocol.get("schema_version") != "sers-cc-synthetic-protocol/v1":
        raise ValueError("Unsupported synthetic verification protocol.")
    repeats = protocol["replicates_per_scenario"]
    scenarios = protocol.get("scenarios")
    if type(repeats) is not int or repeats < 1 or not isinstance(scenarios, list) or not scenarios:
        raise ValueError("A protocol requires positive replicates and an explicit scenario list.")
    for scenario in scenarios:
        if not isinstance(scenario, dict) or scenario.get("family") not in _GENERATING_FAMILIES:
            raise ValueError(f"Unsupported generating scenario: {scenario!r}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(raw)
    protocol_sha256 = hashlib.sha256(raw).hexdigest()
    source_root = Path(__file__).resolve().parents[1]
    source_files = ("sers_core/cc_mechanism.py", "sers_core/cc_mechanism_reporting.py",
                    "scripts/run_cc_mechanism.py", "scripts/run_cc_mechanism_validation.py")
    _dump(output / "run-provenance.json", {"protocol_sha256": protocol_sha256,
          "source_sha256": {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                            for name in source_files},
          "scope": protocol["scope"], "holdout_access": False})
    outcomes: list[dict[str, Any]] = []
    demo_written = False
    for scenario_index, scenario in enumerate(protocol["scenarios"]):
        for repetition in range(repeats):
            seed = int(protocol["seed"]) + 1000 * scenario_index + repetition
            case_id = f"{scenario['name']}-{repetition + 1}"
            case_dir = output / case_id
            case_dir.mkdir()
            records = generate_series(protocol, scenario, seed, case_dir / "inputs")
            originals = [(record.wavenumbers.copy(), record.intensities.copy()) for record in records]
            settings = _settings(protocol, seed)
            print(f"Fitting {case_id}", flush=True)
            result = compare_cc_models(records, settings)
            payload = result.to_payload()
            if any(not np.array_equal(record.wavenumbers, x) or not np.array_equal(record.intensities, y)
                   for record, (x, y) in zip(records, originals)):
                raise AssertionError("The fitting API modified native input arrays.")
            _dump(case_dir / "comparison.json", payload)
            selected = payload.get("preferred_model")
            outcome: dict[str, Any] = {
                "case_id": case_id, "generating_family": scenario["family"], "seed": seed,
                "status": payload["status"], "selected_candidate": selected,
                "profile_status": payload.get("profile", {}).get("status"),
                "profile_flags": payload.get("profile", {}).get("flags", []),
                "model_statuses": {m["model_id"]: m["status"] for m in payload["models"]},
                "wrong_family_selection": (scenario["family"] == "E-ratio" and selected == "F-dark") or
                                          (scenario["family"] == "F-dark" and selected == "E-ratio"),
                "selection_abstained": selected is None,
                "truth_profile": None,
            }
            if scenario["family"] == "F-dark":
                # Evaluate the exact generating point, not the nearest sampled grid
                # node or a bounding box pretending to be a confidence region.
                fitted_f = next(m for m in payload["models"] if m["model_id"] == "F-dark")
                truth = profile_cc_point(records, settings, g=scenario["g"],
                                         log_kappa=float(np.log(scenario["kappa"])),
                                         initial_parameters=fitted_f["parameters"] or None)
                chi2 = truth.get("chi2")
                best = fitted_f.get("chi2")
                valid = bool(truth.get("success")) and chi2 is not None and best is not None
                delta = float(chi2 - best) if valid else None
                outcome["truth_profile"] = {
                    "refit": truth, "delta_chi2": delta,
                    "nominal_contour_contains_truth": bool(delta <= settings.profile_delta_chi2) if valid else None,
                    "global_optimum_challenged": bool(delta < -NUMERICS["profile_lower_objective_tolerance_chi2"]) if valid else None,
                    "numerically_qualified": valid and fitted_f["status"] == "converged" and not truth["flags"],
                    "interpretation": "Nominal conditional profile membership; not calibrated confidence coverage.",
                }
            outcomes.append(outcome)
            _dump(case_dir / "outcome.json", outcome)
            if not demo_written and any(model.get("records") for model in payload["models"]):
                save_cc_mechanism_report(result, output / "report")
                files = []
                for record in records:
                    path = Path(record.filepath)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("w", encoding="utf-8") as stream:
                        stream.write("Raman shift\tIntensity\n")
                        for x, y in zip(record.wavenumbers, record.intensities):
                            stream.write(f"{x:.17g}\t{y:.17g}\n")
                    files.append(str(path.relative_to(output.resolve())))
                _dump(output / "demo-manifest.json", {"schema_version": "sers-cc-input/v1",
                      "settings": payload["settings"], "files": files})
                demo_written = True
    by_family = {}
    for family in sorted({row["generating_family"] for row in outcomes}):
        rows = [row for row in outcomes if row["generating_family"] == family]
        coverage = [row["truth_profile"] for row in rows if row["truth_profile"] is not None]
        evaluable = [row for row in coverage if row["numerically_qualified"] and not row["global_optimum_challenged"]]
        by_family[family] = {
            "replicates": len(rows),
            "candidate_counts": dict(Counter(row["selected_candidate"] or "abstained" for row in rows)),
            "wrong_family_selections": sum(row["wrong_family_selection"] for row in rows),
            "selection_abstentions": sum(row["selection_abstained"] for row in rows),
            "nominal_coverage_numerator": sum(row["nominal_contour_contains_truth"] for row in evaluable),
            "nominal_coverage_denominator": len(evaluable),
            "coverage_unavailable_or_optimum_challenged": len(coverage) - len(evaluable),
        }
    summary = {"schema_version": "sers-cc-synthetic-results/v1", "protocol_sha256": protocol_sha256,
               "scope": protocol["scope"], "families": by_family, "cases": outcomes,
               "coverage_caution": protocol["coverage_caution"], "holdout_access": False,
               "report": str((output / "report" / "index.html").resolve()) if demo_written else None}
    _dump(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run_protocol(args.protocol, args.output.resolve())
    print(json.dumps({"summary": str(args.output / "summary.json"), "families": summary["families"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
