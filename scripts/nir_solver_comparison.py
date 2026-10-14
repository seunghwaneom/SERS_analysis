"""Execute the frozen exploratory 4AB solver comparison, without production edits.

Instrumentation observes existing CLI calls. Cross-starts use the existing
optimization-state seam, never a replacement objective or a retained incumbent
as evidence of solver reproduction.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import copy
import ctypes
from hashlib import sha256
from importlib.metadata import version
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / ".omc/state/nir-redteam-20261011/plan-4ab-all.json"
OUTPUT = ROOT / ".omc/state/nir-solver-comparison-20261014"
DATA = Path("D:/Google/KAIST/_CCM/SERS/NIR/20260826/Ag/4AB")
REGION = (2200.0, 2251.2197)
TOLERANCE = 0.1
PROTECTED = ("sers_core", "sers_local_gui", "sers_panel",
             "SERS data analysis local.py", "SERS data analysis panel.py", "docs")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def save(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(plain(payload), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, check=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    return result.stdout.strip()


def threadpools() -> list[dict[str, Any]]:
    """Query the loaded Windows OpenBLAS builds without adding dependencies."""
    import scipy
    pools = []
    for module in (np, scipy):
        filename = module.__file__
        if filename is None:
            raise RuntimeError(f"No installed package location for {module.__name__}")
        libs = Path(filename).resolve().parent.parent / f"{module.__name__}.libs"
        for path in libs.glob("*openblas*.dll"):
            library = ctypes.CDLL(str(path))
            symbols = ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads",
                       "openblas_get_num_threads64_", "openblas_get_num_threads")
            for symbol in symbols:
                try:
                    function = getattr(library, symbol)
                except AttributeError:
                    continue
                function.restype = ctypes.c_int
                function.argtypes = []
                pools.append({"library": str(path), "symbol": symbol,
                              "num_threads": int(function()), "sha256": digest(path)})
                break
            else:
                pools.append({"library": str(path), "num_threads": None,
                              "reason": "OpenBLAS thread-query symbol unavailable"})
    return pools


def protected_snapshot(root: Path, paths: list[str]) -> dict[str, str]:
    return {p: digest(root / p) for p in paths}


def assert_unchanged(before: dict[str, str], after: dict[str, str]) -> None:
    if before != after:
        raise RuntimeError("Protected production files changed")


def slopes(centers: Any, potentials: Any) -> np.ndarray:
    x = np.asarray(potentials, dtype=float)
    y = np.asarray(centers, dtype=float)
    centered = x - x.mean()
    if not np.isfinite(y).all() or float(centered @ centered) == 0:
        raise ValueError("Center slope unavailable")
    return centered @ y / (centered @ centered)


def match_components(left: Any, right: Any, potentials: Any,
                     identity_warning: bool = False) -> dict[str, Any]:
    l = np.asarray(left, dtype=float)
    d = np.asarray(right, dtype=float)
    if l.ndim != 2 or l.shape != d.shape or not np.isfinite(l).all() or not np.isfinite(d).all():
        raise ValueError("Raw center matrices unavailable")
    options = []
    for perm in permutations(range(l.shape[1])):
        matched = d[:, perm]
        options.append({
            "permutation": list(perm),
            "cost": float(np.abs(l - matched).sum()),
            "max_delta_center": float(np.max(np.abs(l - matched))),
            "delta_slopes": (slopes(matched, potentials) - slopes(l, potentials)).tolist(),
            "max_delta_slope": float(np.max(np.abs(slopes(matched, potentials) - slopes(l, potentials)))),
        })
    options.sort(key=lambda row: row["cost"])
    ambiguous = identity_warning or sum(
        row["max_delta_center"] <= TOLERANCE for row in options
    ) > 1
    return {**options[0], "alternatives": options,
            "best_cost": options[0]["cost"],
            "second_cost": options[1]["cost"] if len(options) > 1 else None,
            "matching_ambiguous": ambiguous,
            "component_equivalence_withheld": ambiguous}


def cross_start_required(delta_objective: float, delta_center: float,
                         delta_slope: float) -> bool:
    return any(abs(v) > TOLERANCE for v in (delta_objective, delta_center, delta_slope))


def reproduction(actual: dict[str, Any] | None, target: dict[str, Any],
                 potentials: Any) -> bool:
    if actual is None:
        return False
    match = match_components(target["centers"], actual["centers"], potentials)
    return not cross_start_required(actual["objective"] - target["objective"],
                                    match["max_delta_center"], match["max_delta_slope"])


def classify(left: dict[str, Any], right: dict[str, Any],
             matching: dict[str, Any], restarts: dict[str, Any] | None,
             potentials: Any, status: str = "complete") -> dict[str, Any]:
    result: dict[str, Any] = {"comparison_status": status, "classification": None,
                              "extra_budget_also_resolved_difference": False}
    if status != "complete":
        return result
    delta = right["objective"] - left["objective"]
    required = cross_start_required(delta, matching["max_delta_center"],
                                    matching["max_delta_slope"])
    if matching["matching_ambiguous"]:
        result["comparison_status"] = "matching_unavailable"
        return result
    if not required:
        result["classification"] = "equivalent_on_registered_metrics"
        return result
    names = ("L<-L0", "L<-D0", "D<-L0", "D<-D0")
    if restarts is None or any(
        restarts.get(name, {}).get("actual_solver_final") is None for name in names
    ):
        result["comparison_status"] = "cross_start_unavailable"
        return result
    lower = right if delta < 0 else left
    lower_name = "D0" if delta < 0 else "L0"
    third = any(
        restarts[name]["actual_solver_final"]["objective"] < lower["objective"] - TOLERANCE
        for name in names
    )
    reproduced = all(reproduction(restarts[f"{solver}<-{lower_name}"]["actual_solver_final"],
                                  lower, potentials) for solver in ("L", "D"))
    result["classification"] = (
        ("dense_better" if delta < 0 else "lsmr_better")
        if abs(delta) > TOLERANCE and reproduced and not third else "unstable"
    )
    if result["classification"] in ("dense_better", "lsmr_better"):
        own = "L<-L0" if delta < 0 else "D<-D0"
        result["extra_budget_also_resolved_difference"] = reproduction(
            restarts[own]["actual_solver_final"], lower, potentials)
    return result


def contract(fitter: Any, inputs: Any, choice: Any,
             indices: tuple[int, ...], key: str) -> dict[str, Any]:
    count = choice.component_count
    shape = 3 if choice.family == "asymmetric_pseudo_voigt" else 2
    rows = []
    for i in indices:
        rows.append({
            "record_id": inputs.record_ids[i], "filepath": inputs.filepaths[i],
            **{field: plain(getattr(inputs, field)[i]) for field in
               ("x_values", "corrected_y_values", "sigma_values", "fit_masks")},
        })
    return {
        "rows": rows, "set_key": key, "family": choice.family, "component_count": count,
        "local_parameter_structure": [len(indices), count, ["height", "center"]],
        "shared_parameter_structure": [count, ["width", "eta", "a"][:shape]],
        "region": list(fitter.region.bounds_cm1),
        "candidate_ids": list(fitter.region.candidate_ids),
        "selected_candidate_ids": [p.candidate_id for p in inputs.selected_candidates],
        **{field: getattr(fitter, field) for field in
           ("width_parametrization", "residual_background", "fit_attempts", "fit_maxfev",
            "fit_tolerance", "random_seed", "policy", "covariance_conditioning",
            "assessment_max_rounds", "_voltage_jacobian_mode")},
        "likelihood": inputs.likelihood,
    }


def voltage(path: str) -> float:
    found = re.search(r"(-?\d+)[_.](\d+)V", path)
    if found is None:
        raise ValueError(f"No potential in {path}")
    return float(f"{found[1]}.{found[2]}")


def raw_quantities(frame: dict[str, Any], parameters: Any) -> dict[str, Any]:
    import sers_core.fitters as fitters
    from sers_core.models import composite_pseudo_voigt
    from scipy.integrate import quad

    vector = np.asarray(parameters, dtype=float)
    inputs, choice, indices = frame["inputs"], frame["choice"], frame["indices"]
    n, k = len(indices), choice.component_count
    shared_size = 3 if choice.family == "asymmetric_pseudo_voigt" else 2
    local = vector[:n * k * 2].reshape(n, k, 2)
    shared = vector[n * k * 2:].reshape(k, shared_size)
    centers = local[:, :, 1]
    potentials = [voltage(inputs.filepaths[i]) for i in indices]
    prediction, sigma, observed, components = [], [], [], []
    for row, i in enumerate(indices):
        mask = np.asarray(inputs.fit_masks[i], dtype=bool)
        x = np.asarray(inputs.x_values[i])[mask]
        y = np.asarray(inputs.corrected_y_values[i])[mask]
        s = np.asarray(inputs.sigma_values[i])[mask]
        p = np.concatenate([np.concatenate((local[row, c], shared[c])) for c in range(k)])
        pred = composite_pseudo_voigt(x, p, family=choice.family, component_count=k)
        # This protocol's frozen path has no residual-background nuisance fit.
        if frame["contract"]["residual_background"] != "none":
            raise ValueError("Native prediction unavailable for residual-background mode")
        prediction.append(pred)
        sigma.append(s)
        observed.append(y)
        row_components = []
        for c in range(k):
            height, center = local[row, c]
            width, eta = shared[c, :2]
            asymmetry = float(shared[c, 2]) if shared_size == 3 else None
            cp = np.concatenate((local[row, c], shared[c]))
            area = quad(
                lambda xx: float(composite_pseudo_voigt(
                    np.asarray([xx]), cp, family=choice.family, component_count=1)[0]),
                *REGION,
            )[0]
            row_components.append({
                "center": float(center), "height": float(height), "sigma": float(width),
                "fwhm": fitters._component_fwhm_cm1(float(width), float(eta), asymmetry),
                "eta": float(eta), "a": asymmetry, "fixed_roi_area": float(area),
                "center_status": ("not_physically_quantifiable"
                                  if height <= float(np.median(s)) else "numerical_center"),
            })
        components.append(row_components)
    yy, pp, ss = np.concatenate(observed), np.concatenate(prediction), np.concatenate(sigma)
    objective, _, aicc, _ = fitters.estimated_noise_information_criteria(
        yy, pp, ss, int(vector.size))
    return {"parameters": vector.tolist(), "objective": objective, "aicc": aicc,
            "native_sse": float(np.sum(((yy - pp) / ss)**2)),
            "centers": centers.tolist(), "slopes": slopes(centers, potentials).tolist(),
            "potentials": potentials, "components": components,
            "prediction": pp.tolist(), "sigma": ss.tolist()}


class Observer:
    """Observe solver boundaries while preserving every production argument."""

    def __init__(self) -> None:
        import sers_core.fitters as fitters
        self.fitters: Any = fitters
        self.original_fit: Any = fitters.StagedRegionFitter._fit_voltage_set
        self.original_solve: Any = fitters.least_squares
        self.frames: list[dict[str, Any]] = []
        self.active: dict[str, Any] | None = None
        self.label = ""
        self.references: dict[tuple[str, str], dict[str, Any]] = {}

    def install(self) -> None:
        observer = self

        def observed_fit(fitter: Any, inputs: Any, choice: Any, indices: tuple[int, ...],
                         set_key: str, **kwargs: Any) -> Any:
            spot = Path(inputs.filepaths[indices[0]]).parent.name
            model = f"{choice.family}_{choice.component_count}"
            frame = {
                "label": observer.label, "spot": spot, "model": model,
                "fitter": copy(fitter), "inputs": inputs, "choice": choice,
                "indices": indices, "key": set_key, "calls": [],
                "contract": contract(fitter, inputs, choice, indices, set_key),
            }
            if tuple(fitter.region.bounds_cm1) != REGION:
                raise ValueError("Plan and CLI effective region mismatch")
            observer.active = frame
            try:
                result = observer.original_fit(fitter, inputs, choice, indices, set_key, **kwargs)
                frame["results"] = result
                # Keep this dictionary: fit_voltage_matrix adds identity warnings.
                frame["diagnostics"] = fitter._last_voltage_fit_diagnostics
                observer.frames.append(frame)
                return result
            finally:
                observer.active = None

        self.fitters.StagedRegionFitter._fit_voltage_set = observed_fit
        self.fitters.least_squares = self.solve

    def restore(self) -> None:
        self.fitters.StagedRegionFitter._fit_voltage_set = self.original_fit
        self.fitters.least_squares = self.original_solve

    def solve(self, fun: Any, x0: Any, *args: Any, **kwargs: Any) -> Any:
        frame = self.active
        if frame is None:
            return self.original_solve(fun, x0, *args, **kwargs)
        bounds = plain(kwargs["bounds"])
        options = {name: kwargs.get(name) for name in
                   ("max_nfev", "ftol", "xtol", "gtol", "x_scale")}
        if not frame["calls"]:
            frame["contract"]["optimizer_bounds"] = bounds
            frame["contract"]["solver_options"] = options
            frame["contract"]["initial_start"] = plain(x0)
            ref = self.references.get((frame["spot"], frame["model"]))
            if self.label.startswith("D") and not self.label.startswith("cross") and ref is not None:
                if frame["contract"] != ref["contract"]:
                    frame["input_mismatch"] = True
        start = np.asarray(x0, dtype=float).copy()
        start_residual = fun(start)
        started = time.perf_counter()
        result = self.original_solve(fun, x0, *args, **kwargs)
        frame["calls"].append({
            "effective_start_optimizer_coordinates": start,
            "effective_start_objective_sse": float(start_residual @ start_residual),
            "actual_solver_final_optimizer_coordinates": np.asarray(result.x).copy(),
            "objective_sse": float(2 * result.cost),
            "success": bool(result.success), "status": int(result.status),
            "termination_reason": str(result.message), "optimality": float(result.optimality),
            "active_mask": np.asarray(result.active_mask).copy(), "nfev": int(result.nfev),
            "max_nfev": kwargs["max_nfev"], "bounds": bounds, "options": options,
            "applied_solver": "dense_exact" if kwargs.get("tr_solver") == "exact" else "lsmr",
            "wall_seconds": time.perf_counter() - started,
        })
        return result


def summarize(frame: dict[str, Any]) -> dict[str, Any]:
    diagnostics = frame["diagnostics"]
    audit = diagnostics.get("optimization_audit", {})
    frame["contract"]["rng"] = audit.get("rng")
    params = diagnostics.get("parameters")
    quantities = raw_quantities(frame, params) if params is not None else None
    warnings = sorted({code for fit in frame["results"] for code in fit.warnings})
    calls = frame["calls"]
    return {
        "spot": frame["spot"], "model": frame["model"], "stage": frame["label"],
        "success": all(fit.success for fit in frame["results"]),
        "solution_description": "best-found finite solution, not a verified optimum",
        "solution": quantities, "warning_codes": warnings, "contract": frame["contract"],
        "calls": calls, "solver_call_count": len(calls),
        "total_nfev": sum(call["nfev"] for call in calls),
        "audit": audit,
        "active_bounds": diagnostics.get("active_bounds"),
        "stationarity_not_confirmed": not any(
            call["optimality"] <= frame["contract"]["fit_tolerance"]
            and params is not None
            and np.array_equal(call["actual_solver_final_optimizer_coordinates"], params)
            for call in calls
        ),
        "identity_warning": bool(diagnostics.get("component_identity_ambiguous")
                                 or diagnostics.get("component_order_inconsistent")
                                 or "component_identity_ambiguous" in warnings),
    }


def cross_start(observer: Observer, source: dict[str, Any],
                target_frame: dict[str, Any], name: str) -> dict[str, Any]:
    fitters = observer.fitters
    fitter = copy(target_frame["fitter"])
    fitter.fit_attempts = 1
    params = np.asarray(source["parameters"], dtype=float)
    choice = target_frame["choice"]
    k, n = choice.component_count, len(target_frame["indices"])
    shared_size = 3 if choice.family == "asymmetric_pseudo_voigt" else 2
    width_indices = tuple(n * k * 2 + c * shared_size for c in range(k))
    optimizer_params = (
        fitters._sigma_to_fwhm_parameters(params, choice, width_indices)
        if fitter.width_parametrization == "fwhm" else params.copy()
    )
    state = fitters._VoltageOptimizationState()
    state.iterates[0] = (source["native_sse"], optimizer_params.copy())
    observer.label = "cross:" + name
    started = time.perf_counter()
    fitter._fit_voltage_set(
        target_frame["inputs"], choice, target_frame["indices"], target_frame["key"],
        cancel_check=None, optimization_state=state,
    )
    frame = observer.frames[-1]
    events = state.audit_rounds[-1]["events"]
    final_values = events[-1]["final_parameters"]["values"] if events else None
    effective = events[0]["initial_parameters"]["values"] if events else None
    retained = fitter._last_voltage_fit_diagnostics.get("parameters")
    actual = raw_quantities(frame, final_values) if final_values is not None else None
    effective_quantities = raw_quantities(frame, effective) if effective is not None else None
    return {
        "name": name, "requested_start": params,
        "effective_start_after_bounds_and_coordinate_mapping": effective,
        "effective_start_native_objective": effective_quantities["objective"] if effective_quantities else None,
        "max_clipping_model_coordinates": float(np.max(np.abs(np.asarray(effective) - params)))
        if effective is not None else None,
        "actual_solver_final_parameters": final_values,
        "retained_best_parameters": retained,
        "actual_solver_final": actual, "calls": frame["calls"],
        "audit": fitter._last_voltage_fit_diagnostics.get("optimization_audit"),
        "wall_seconds": time.perf_counter() - started,
        "single_start_count": len(events),
        "original_single_start_budget": fitter.fit_maxfev,
    }


def compare(observer: Observer, lframes: list[dict[str, Any]],
            dframes: list[dict[str, Any]], output: Path, stage: str) -> list[dict[str, Any]]:
    rows = []
    ld = {(f["spot"], f["model"]): f for f in lframes}
    dd = {(f["spot"], f["model"]): f for f in dframes}
    same_scope = ld.keys() == dd.keys()
    for key in sorted(ld.keys() | dd.keys()):
        row: dict[str, Any] = {"stage": stage, "spot": key[0], "model": key[1],
                                "comparison_status": "not_executed", "classification": None}
        if key not in ld or key not in dd:
            row["comparison_status"] = "input_mismatch"
            rows.append(row)
            continue
        lf, df = ld[key], dd[key]
        l, d = summarize(lf), summarize(df)
        save(output / f"{stage}-{key[0]}-{key[1]}-L.json", l)
        save(output / f"{stage}-{key[0]}-{key[1]}-D.json", d)
        status = "complete"
        if not same_scope or l["contract"] != d["contract"] or any(
            c["applied_solver"] != "dense_exact" for c in d["calls"]
        ) or not d["calls"]:
            status = "input_mismatch"
        elif not l["success"] or not d["success"] or l["solution"] is None or d["solution"] is None:
            status = "fit_failed"
        row.update({"comparison_status": status, "cross_starts": None})
        if status != "complete":
            rows.append(row)
            continue
        ls, ds = l["solution"], d["solution"]
        if ls is None or ds is None:
            row["comparison_status"] = "fit_failed"
            rows.append(row)
            continue
        try:
            matching = match_components(ls["centers"], ds["centers"], ls["potentials"],
                                        l["identity_warning"] or d["identity_warning"])
            delta = ds["objective"] - ls["objective"]
            residual = np.asarray(ls["prediction"]) - np.asarray(ds["prediction"])
            required = cross_start_required(delta, matching["max_delta_center"],
                                            matching["max_delta_slope"])
            restarts = None
            if required:
                restarts = {}
                for target_label, tf in (("L", lf), ("D", df)):
                    for start_label, solution in (("L0", ls), ("D0", ds)):
                        name = f"{target_label}<-{start_label}"
                        try:
                            restarts[name] = cross_start(observer, solution, tf, name)
                        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                            restarts[name] = {
                                "actual_solver_final": None,
                                "reason": f"{type(exc).__name__}: {exc}",
                                "requested_start": solution["parameters"],
                            }
            perm = matching["permutation"]
            # A single matrix-wide assignment is applied to every quantity.
            matched_components = [[components[c] for c in perm] for components in ds["components"]]
            component_deltas = [
                [{field: (dc[field] - lc[field]) if dc[field] is not None else None
                  for field in ("center", "height", "fwhm", "eta", "a", "fixed_roi_area")}
                 for lc, dc in zip(lrow, drow, strict=True)]
                for lrow, drow in zip(ls["components"], matched_components, strict=True)
            ]
            row.update({
                "delta_neg2logL_D_minus_L": delta, "delta_aicc_D_minus_L": ds["aicc"] - ls["aicc"],
                "matching": matching, "cross_start_required": required,
                "cross_starts": restarts,
                "rms_prediction_difference_over_sigma": float(np.sqrt(np.mean(
                    (residual / np.asarray(ls["sigma"]))**2))),
                "max_prediction_difference": float(np.max(np.abs(residual))),
                "centers_L_raw": ls["centers"], "centers_D_raw": ds["centers"],
                "slopes_L_raw": ls["slopes"], "slopes_D_raw": ds["slopes"],
                "potentials": ls["potentials"],
                "components_D_under_single_permutation": matched_components,
                "component_deltas_under_single_permutation": component_deltas,
                "slopes_D_under_single_permutation": [ds["slopes"][c] for c in perm],
                "component_assignment_note": (
                    "Numerical minimum-cost assignment only; component equivalence withheld"
                    if matching["matching_ambiguous"] else "SPOT-wide assignment"
                ),
                "stationarity_not_confirmed_L": l["stationarity_not_confirmed"],
                "stationarity_not_confirmed_D": d["stationarity_not_confirmed"],
            })
            row.update(classify(ls, ds, matching, restarts, ls["potentials"]))
            if restarts:
                for restart in restarts.values():
                    restart["reproduces_L0_actual_final_only"] = reproduction(
                        restart["actual_solver_final"], ls, ls["potentials"])
                    restart["reproduces_D0_actual_final_only"] = reproduction(
                        restart["actual_solver_final"], ds, ls["potentials"])
        except (ValueError, KeyError, TypeError) as exc:
            row.update({"comparison_status": "comparison_metric_unavailable",
                        "classification": None, "reason": f"{type(exc).__name__}: {exc}"})
        rows.append(plain(row))
        save(output / f"comparison-{stage}-{key[0]}-{key[1]}.json", row)
        print(f"{stage} {key[0]} {key[1]} {row['comparison_status']} {row['classification']}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--final-from", type=Path,
                        help="Complete only missing finals from a prior frozen assessment; output must be new")
    args = parser.parse_args()
    output: Path = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing output: {output}")
    if git("status", "--short", "--", *PROTECTED):
        raise RuntimeError("Tracked production/docs tree must be clean")
    sha_before = digest(PLAN)
    main_sha = git("rev-parse", "main")
    head_sha = git("rev-parse", "HEAD")
    if main_sha != head_sha:
        raise RuntimeError("Run checkout must equal main")
    protected_paths = git("ls-files", "--", *PROTECTED).splitlines()
    before = protected_snapshot(ROOT, protected_paths)
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "main_sha_before_runs": main_sha, "head_sha": head_sha,
        "plan_sha256_before": sha_before, "protocol_sha256": digest(
            ROOT / "docs/protocols/nir-4ab-voltage-solver-comparison-1.md"),
        "platform": platform.platform(), "python": sys.version,
        "packages": {p: version(p) for p in
                     ("numpy", "scipy", "pybaselines", "matplotlib")},
        "thread_environment": {p: os.environ.get(p) for p in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "threadpools": threadpools(), "run_order": ["L", "D"], "commands": [],
        "region": REGION, "data_root": str(DATA), "protected_before": before,
    }
    # Record code and plan identities before entering any fitting code.
    save(output / "prerun-manifest.json", manifest)
    cli = runpy.run_path(str(ROOT / "SERS data analysis local.py"))
    observer = Observer()
    observer.install()
    started = time.perf_counter()
    captures: dict[str, list[dict[str, Any]]] = {}
    fixed_choices: list[dict[str, Any]] = []
    final_from: Path | None = args.final_from
    if final_from is not None:
        final_from = final_from.resolve()
        prior_manifest = json.loads((final_from / "manifest.json").read_text(encoding="utf-8"))
        if (prior_manifest["main_sha_before_runs"] != main_sha
                or prior_manifest["plan_sha256_before"] != sha_before):
            raise ValueError("Prior assessment code/plan identities differ")
        fixed_choices = json.loads(
            (final_from / "fixed-final-model-before-D.json").read_text(encoding="utf-8"))
        manifest["assessment_continuation"] = {
            "directory": str(final_from), "manifest_sha256": digest(final_from / "manifest.json"),
            "reason": "Complete missing explicit final fits without repeating assessment search",
        }
    wall: dict[str, float] = {}

    def run(label: str, solver: str, plan: Path, decisions: bool = False) -> int:
        observer.label = label
        argv = ["--base-dir", str(DATA), "--analysis-plan", str(plan),
                "--voltage-solver", solver, "--write-analysis-plan", str(output / f"{label}-plan.json"),
                "--save-diagnostics", str(output / f"{label}-diagnostics.json"), "--plot-scope", "none"]
        if not decisions:
            argv += ["--region", *map(str, REGION)]
        else:
            for item in fixed_choices:
                argv += ["--decide", item["region_id"], item["family"], str(item["component_count"])]
            decision_plan = json.loads(plan.read_text(encoding="utf-8"))
            recommendations = {r["region_id"]: r for r in decision_plan["recommendations"]}
            if any(
                recommendations[item["region_id"]]["status"] != "recommended"
                or recommendations[item["region_id"]]["recommendation"]
                != {"family": item["family"], "component_count": item["component_count"]}
                for item in fixed_choices
            ):
                argv += ["--decision-reason", "Frozen exploratory solver comparison; not scientific approval"]
            argv += ["--decided-by", "nir-solver-comparison-1"]
        initial = len(observer.frames)
        t0 = time.perf_counter()
        with (output / f"{label}.log").open("x", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                code = cli["main"](argv)
        captures[label] = observer.frames[initial:]
        elapsed = time.perf_counter() - t0
        manifest["commands"].append({"argv": ["CLI main", *argv], "exit_code": code,
                                     "wall_seconds": elapsed, "label": label})
        print(f"{label} exit={code} seconds={elapsed:.3f} matrices={len(captures[label])}", flush=True)
        return code

    try:
        if final_from is None:
            t0 = time.perf_counter()
            run("L-assessment", "lsmr", PLAN)
            # Freeze from L's written assessment before D is run or compared.
            lplan = json.loads((output / "L-assessment-plan.json").read_text(encoding="utf-8"))
            for rec in lplan["recommendations"]:
                finite = [a for a in rec["assessments"] if a["aicc"] is not None and np.isfinite(a["aicc"])]
                winner = min(finite, key=lambda a: a["aicc"])
                fixed_choices.append({"region_id": rec["region_id"], **winner["choice"],
                                      "L_assessment_aicc": winner["aicc"]})
            save(output / "fixed-final-model-before-D.json", fixed_choices)
        else:
            t0 = time.perf_counter()
        run("L-final", "lsmr", (final_from or output) / "L-assessment-plan.json", True)
        wall["L"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if final_from is None:
            observer.references = {(f["spot"], f["model"]): f for f in captures["L-assessment"]}
            run("D-assessment", "dense-exact", PLAN)
        observer.references = {(f["spot"], f["model"]): f for f in captures["L-final"]}
        run("D-final", "dense-exact", (final_from or output) / "D-assessment-plan.json", True)
        wall["D"] = time.perf_counter() - t0
        manifest["threadpools_after_imports"] = threadpools()
        all_rows = []
        for stage in (("final",) if final_from is not None else ("assessment", "final")):
            all_rows.extend(compare(observer, captures[f"L-{stage}"], captures[f"D-{stage}"],
                                    output, stage))
        save(output / "comparisons.json", all_rows)
        manifest["candidate_model_lists"] = {
            label: sorted({f["model"] for f in frames}) for label, frames in captures.items()
        }
        manifest["solver_counts"] = {
            label: {"calls": sum(len(f["calls"]) for f in frames),
                    "nfev": sum(c["nfev"] for f in frames for c in f["calls"])}
            for label, frames in captures.items()
        }
        manifest["wall_seconds"] = wall
        manifest["observed_single_pair_wall_time_ratio"] = wall["L"] / wall["D"]
        manifest["timing_note"] = "L/D, sequential L then D; not a performance ranking; includes CLI I/O and observation"
        manifest["fixed_final_choices"] = fixed_choices
        manifest["plan_sha256_after"] = digest(PLAN)
        manifest["protected_after"] = protected_snapshot(ROOT, protected_paths)
        assert_unchanged(before, manifest["protected_after"])
        if sha_before != manifest["plan_sha256_after"]:
            raise RuntimeError("Read-only plan changed")
        manifest["protected_git_status_after"] = git("status", "--short", "--", *PROTECTED)
        manifest["total_wall_seconds"] = time.perf_counter() - started
        save(output / "manifest.json", manifest)
        lines = [
            "# Frozen NIR solver comparison 1", "",
            "software_status: RUN_COMPLETED; verification results are in NODE_REPORT.md.",
            "scientific_status: EXPLORATORY, ONE COHORT; no scientific acceptance or verified optima.",
            "native_gui_status: NOT_APPLICABLE (CLI only).", "",
            "The model choice was fixed from L assessment before D. All component arrays use raw matrix labels.",
            "Matching ambiguity withholds component equivalence; objective and total predictions remain reported.",
            "Centers at or below the estimated noise amplitude are marked not_physically_quantifiable, not dropped.",
            "Actual solver finals, effective starts, clipping, and retained parameters are separate in comparison JSON.",
            "Per-fit JSON records all calls, termination, optimality, active bounds, nfev, raw component quantities,",
            "and full input contracts. No holdout, archive replay, threshold/default change, or new seed search.", "",
            f"Observed L/D single-pair wall-time ratio: {wall['L'] / wall['D']:.6g}; not a performance ranking.",
            "Manifest records package versions, thread pools, commit, and immutable plan/production hashes.", "",
            "| Stage | SPOT | Model | Status | Class | D-L -2logL | Max center | Max slope |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in all_rows:
            match = row.get("matching", {})
            lines.append(f"| {row['stage']} | {row['spot']} | {row['model']} | "
                         f"{row['comparison_status']} | {row['classification']} | "
                         f"{row.get('delta_neg2logL_D_minus_L')} | "
                         f"{match.get('max_delta_center')} | {match.get('max_delta_slope')} |")
        with (output / "README.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
        return 0
    finally:
        observer.restore()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
