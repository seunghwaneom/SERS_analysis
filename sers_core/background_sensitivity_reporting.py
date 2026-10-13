"""Pure scoring and frozen-policy reporting for residual-background trials."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .background_sensitivity_types import (
    BACKGROUND_SENSITIVITY_POLICY_VERSION,
    BACKGROUND_SENSITIVITY_SCHEMA,
    RecordTrialResult,
    SensitivitySpec,
    SpotTrial,
)

Row = dict[str, Any]
TrialKey = tuple[str, str, str | None, int, str]
DEFAULT_SPEC = SensitivitySpec()
SCOPE_SENTENCE = "Shared-shape relaxation was not tested."


def _models(spec: SensitivitySpec) -> list[tuple[str | None, int]]:
    return [
        (family, count)
        for count in spec.component_counts
        for family in ((None,) if count == 0 else spec.families)
    ]


def _key(trial: SpotTrial) -> TrialKey:
    choice = trial.choice
    return (
        trial.region_id, trial.spot_id, choice.family,
        choice.component_count, choice.background_mode,
    )


def _index(trials: Sequence[SpotTrial]) -> dict[TrialKey, SpotTrial]:
    indexed = {_key(trial): trial for trial in trials}
    if len(indexed) != len(trials):
        raise ValueError("Duplicate SPOT/model/background trial.")
    return indexed


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _score(
    members: Sequence[SpotTrial | None],
    spot_ids: Sequence[str],
    context: Row,
) -> Row:
    failing = [
        spot_id for spot_id, trial in zip(spot_ids, members)
        if trial is None or trial.status != "ok"
    ]
    row = {
        **context, "status": "incomplete" if failing else "ok",
        "reason": "incomplete_trial" if failing else None,
        "failing_spot_ids": failing,
        **dict.fromkeys((
            "n_points", "k_peak_local", "k_peak_shared", "k_background",
            "k_total", "chi2", "neg2_log_likelihood", "aic", "aicc", "bic",
        )),
        "aicc_reason": "incomplete_trial" if failing else None,
    }
    if failing:
        return row
    present = [trial for trial in members if trial is not None]
    if not present:
        row.update(status="not_evaluable", reason="no_trials", aicc_reason="no_trials")
        return row
    for name in ("n_points", "k_peak_local", "k_peak_shared", "k_background", "k_total"):
        row[name] = sum(getattr(trial, name) for trial in present)
    if not all(_finite(trial.neg2_log_likelihood) for trial in present):
        row.update(
            status="not_evaluable", reason="non_finite_likelihood",
            aicc_reason="non_finite_likelihood",
        )
        return row
    d = sum(
        trial.neg2_log_likelihood for trial in present
        if trial.neg2_log_likelihood is not None
    )
    n, k = row["n_points"], row["k_total"]
    if n <= 0:
        row.update(status="not_evaluable", reason="no_native_points", aicc_reason="no_native_points")
        return row
    aic = d + 2.0 * k
    row.update(
        neg2_log_likelihood=d, aic=aic, bic=d + k * math.log(n),
        aicc=None if n <= k + 1 else aic + 2.0 * k * (k + 1) / (n - k - 1),
        aicc_reason="n_not_greater_than_k_plus_one" if n <= k + 1 else None,
    )
    if all(_finite(trial.chi2) for trial in present):
        row["chi2"] = sum(trial.chi2 for trial in present if trial.chi2 is not None)
    return row


def spot_scores(
    trials: Sequence[SpotTrial], spec: SensitivitySpec = DEFAULT_SPEC,
) -> list[Row]:
    """Score the full frozen model grid separately for each observed SPOT."""
    indexed = _index(trials)
    rows = []
    for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials}):
        for family, count in _models(spec):
            for mode in spec.background_modes:
                rows.append(_score(
                    [indexed.get((region, spot, family, count, mode))], [spot],
                    {
                        "scope": "spot", "region_id": region, "spot_id": spot,
                        "family": family, "component_count": count, "background_mode": mode,
                    },
                ))
    return rows


def region_scores(
    trials: Sequence[SpotTrial], spec: SensitivitySpec = DEFAULT_SPEC,
) -> list[Row]:
    """Pool D, n and nominal k, never SPOT AICc or a successful subset."""
    indexed = _index(trials)
    rows = []
    for region in sorted({trial.region_id for trial in trials}):
        spots = sorted({trial.spot_id for trial in trials if trial.region_id == region})
        for family, count in _models(spec):
            for mode in spec.background_modes:
                rows.append(_score(
                    [indexed.get((region, spot, family, count, mode)) for spot in spots],
                    spots,
                    {
                        "scope": "region", "region_id": region, "spot_id": None,
                        "family": family, "component_count": count, "background_mode": mode,
                    },
                ))
    return rows


def delta_category(
    value: float | None,
    spec: SensitivitySpec = DEFAULT_SPEC,
    *,
    negative: str = "K1",
    positive: str = "K2",
) -> str | None:
    """Classify a finite delta with the frozen inclusive boundary rules."""
    if value is None or not math.isfinite(value):
        return None
    low_strong, low_favor, high_favor, high_strong = spec.delta_edges
    if value <= low_strong:
        return f"strong_{negative}"
    if value <= low_favor:
        return f"favor_{negative}"
    if value < high_favor:
        return "unresolved"
    if value < high_strong:
        return f"favor_{positive}"
    return f"strong_{positive}"


def _quantity(
    value: float | None, reason: str | None = None, *, flag: bool = False,
    category: str | None = None,
) -> Row:
    return {
        "value": value, "status": "ok" if reason is None else "not_evaluable",
        "reason": reason, "flag": flag, "category": category,
    }


def _difference(left: Row, right: Row) -> tuple[float | None, str | None]:
    for score in (left, right):
        if score["status"] != "ok" or not _finite(score["aicc"]):
            return None, score["reason"] or score["aicc_reason"] or "missing_score"
    return left["aicc"] - right["aicc"], None


def _deltas(scores: Sequence[Row], spec: SensitivitySpec) -> Row:
    scopes: dict[tuple[str, str, str | None], list[Row]] = {}
    for score in scores:
        scopes.setdefault(
            (score["scope"], score["region_id"], score["spot_id"]), [],
        ).append(score)
    by_background, background_deltas, changes = [], [], []
    for (scope, region, spot), members in scopes.items():
        context = {"scope": scope, "region_id": region, "spot_id": spot}
        indexed = {
            (row["family"], row["component_count"], row["background_mode"]): row
            for row in members
        }
        count_values, categories = [], []
        missing = False
        for mode in spec.background_modes:
            minima = {}
            for count in spec.component_counts:
                candidates = [
                    indexed[(family, count, mode)]
                    for family, model_count in _models(spec) if model_count == count
                ]
                invalid = [
                    row for row in candidates
                    if row["status"] != "ok" or not _finite(row["aicc"])
                ]
                reason = (
                    invalid[0]["reason"] or invalid[0]["aicc_reason"] or "missing_score"
                    if invalid else None
                )
                minima[str(count)] = _quantity(
                    None if invalid else min(row["aicc"] for row in candidates), reason,
                )
            a0, a1, a2 = (minima[str(count)] for count in (0, 1, 2))
            count_reason = a1["reason"] or a2["reason"]
            presence_reason = a0["reason"] or count_reason
            count_delta = None if count_reason else a1["value"] - a2["value"]
            presence_delta = (
                None if presence_reason else a0["value"] - min(a1["value"], a2["value"])
            )
            category = delta_category(count_delta, spec)
            by_background.append({
                **context, "background_mode": mode, "a_by_k": minima,
                "delta_count": _quantity(count_delta, count_reason, category=category),
                "delta_presence": _quantity(
                    presence_delta, presence_reason,
                    category=delta_category(
                        presence_delta, spec, negative="K0", positive="nonzero",
                    ),
                ),
            })
            if count_delta is not None:
                count_values.append(count_delta)
                categories.append(category)
            else:
                missing = True
            for family, count in _models(spec):
                value, reason = _difference(
                    indexed[(family, count, "none")], indexed[(family, count, mode)],
                )
                background_deltas.append({
                    **context, "family": family, "component_count": count,
                    "background_mode": mode,
                    "delta_background": _quantity(
                        value, reason, category=delta_category(
                            value, spec, negative="none", positive="background",
                        ),
                    ),
                })
        delta_range = max(count_values) - min(count_values) if count_values else None
        changes.append({
            **context, "status": "not_evaluable" if missing else "ok",
            "reason": "missing_score" if missing else None,
            "count_category_change": len(set(categories)) > 1,
            "delta_count_range": delta_range,
            "count_range_flag": (
                delta_range is not None and delta_range >= spec.delta_range_flag
            ),
        })
    return {
        "by_background": by_background, "background": background_deltas,
        "count_changes": changes,
    }


def _record_changes(
    left: RecordTrialResult | None,
    right: RecordTrialResult | None,
    count: int,
    identity_verified: bool,
    spec: SensitivitySpec,
    *,
    components: bool,
) -> Row:
    reason = "incomplete_trial" if left is None or right is None else None
    component_rows = []
    if components:
        component_reason = reason
        if reason is None and left is not None and right is not None:
            if (
                not identity_verified
                or len(left.centers_cm1) != count or len(right.centers_cm1) != count
                or len(left.heights) != count or len(right.heights) != count
            ):
                component_reason = "identity_unverified"
        for index in range(count):
            gated = component_reason
            center_change, height_change = None, None
            if gated is None and left is not None and right is not None:
                c0, cb = left.centers_cm1[index], right.centers_cm1[index]
                h0, hb = left.heights[index], right.heights[index]
                if (
                    not all(_finite(value) for value in (c0, cb, h0, hb, left.noise_sigma, right.noise_sigma))
                    or left.noise_sigma <= 0 or right.noise_sigma <= 0
                    or h0 / left.noise_sigma < spec.minimum_signal_to_noise
                    or hb / right.noise_sigma < spec.minimum_signal_to_noise
                ):
                    gated = "weak_signal"
                else:
                    center_change = abs(cb - c0)
                    height_change = abs(hb - h0) / h0
            component_rows.append({
                "component_index": index,
                "center_change_cm1": _quantity(
                    center_change, gated,
                    flag=center_change is not None and center_change >= spec.center_change_cm1,
                ),
                "height_relative_change": _quantity(
                    height_change, gated,
                    flag=height_change is not None and height_change >= spec.height_relative_change,
                ),
            })
    area_change, centroid_change = None, None
    area_reason, centroid_reason = reason, reason
    if reason is None and left is not None and right is not None:
        a0, ab = left.band_area, right.band_area
        if a0 is None or not math.isfinite(a0) or a0 <= 0:
            area_reason = "weak_signal"
        elif ab is None or not math.isfinite(ab):
            area_reason = "missing_band_area"
        else:
            area_change = abs(ab - a0) / a0
        if (
            not _finite(a0) or not _finite(ab) or a0 is None or ab is None
            or a0 <= 0 or ab <= 0
            or not _finite(left.peak_max_over_sigma) or not _finite(right.peak_max_over_sigma)
            or left.peak_max_over_sigma is None or right.peak_max_over_sigma is None
            or left.peak_max_over_sigma < spec.minimum_signal_to_noise
            or right.peak_max_over_sigma < spec.minimum_signal_to_noise
        ):
            centroid_reason = "weak_signal"
        elif not _finite(left.band_centroid_cm1) or not _finite(right.band_centroid_cm1):
            centroid_reason = "missing_band_centroid"
        elif left.band_centroid_cm1 is not None and right.band_centroid_cm1 is not None:
            centroid_change = abs(right.band_centroid_cm1 - left.band_centroid_cm1)
    return {
        "components": component_rows,
        "band_area_relative_change": _quantity(
            area_change, area_reason,
            flag=area_change is not None and area_change >= spec.area_relative_change,
        ),
        "band_centroid_change_cm1": _quantity(
            centroid_change, centroid_reason,
            flag=centroid_change is not None and centroid_change >= spec.centroid_change_cm1,
        ),
    }


def _compare_pair(
    left: SpotTrial | None, right: SpotTrial | None,
    context: Row, count: int, spec: SensitivitySpec, *, components: bool,
) -> list[Row]:
    complete = (
        left is not None and right is not None and left.status == right.status == "ok"
    )
    left_records = {record.record_id: record for record in left.records} if left else {}
    right_records = {record.record_id: record for record in right.records} if right else {}
    record_ids: Sequence[str | None] = sorted(left_records.keys() | right_records.keys())
    if not record_ids:
        record_ids = [None]
    identity_verified = (
        left is not None and right is not None
        and left.choice.component_count == right.choice.component_count
        and not left.identity_ambiguous and not right.identity_ambiguous
    )
    return [
        {
            **context, "record_id": record_id,
            **_record_changes(
                left_records.get(record_id) if complete and record_id is not None else None,
                right_records.get(record_id) if complete and record_id is not None else None,
                count, identity_verified, spec, components=components,
            ),
        }
        for record_id in record_ids
    ]


def _comparisons(trials: Sequence[SpotTrial], scores: Sequence[Row], spec: SensitivitySpec) -> list[Row]:
    indexed = _index(trials)
    rows = []
    for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials}):
        for mode in spec.background_modes:
            if mode == "none":
                continue
            context = {"region_id": region, "spot_id": spot, "background_mode": mode}
            for family, count in _models(spec):
                if count == 0:
                    continue
                rows.extend(_compare_pair(
                    indexed.get((region, spot, family, count, "none")),
                    indexed.get((region, spot, family, count, mode)),
                    {
                        **context, "comparison_kind": "same_model",
                        "family": family, "component_count": count,
                    },
                    count, spec, components=True,
                ))
            winners = []
            for background in ("none", mode):
                candidates = [
                    score for score in scores
                    if score["region_id"] == region and score["spot_id"] == spot
                    and score["background_mode"] == background and score["component_count"] > 0
                ]
                if all(row["status"] == "ok" and _finite(row["aicc"]) for row in candidates):
                    winner = min(candidates, key=lambda row: row["aicc"])
                    winners.append(indexed[
                        (region, spot, winner["family"], winner["component_count"], background)
                    ])
                else:
                    winners.append(None)
            rows.extend(_compare_pair(
                winners[0], winners[1],
                {
                    **context, "comparison_kind": "best_nonzero",
                    "family": None, "component_count": None,
                    "control_choice": asdict(winners[0].choice) if winners[0] else None,
                    "alternative_choice": asdict(winners[1].choice) if winners[1] else None,
                },
                0, spec, components=False,
            ))
    return rows


def _diagnostics(trials: Sequence[SpotTrial], spec: SensitivitySpec) -> tuple[list[Row], list[Row]]:
    coupling_rows, magnitude_rows = [], []
    for trial in trials:
        context = {
            "region_id": trial.region_id, "spot_id": trial.spot_id,
            **asdict(trial.choice),
        }
        diagnostics = trial.coupling
        codes = []
        if trial.status == "ok":
            if diagnostics.rank_deficient is True:
                codes.append("rank_deficient")
            if diagnostics.scaled_condition is not None and diagnostics.scaled_condition > spec.coupling_scaled_condition:
                codes.append("peak_background_ill_conditioned")
            if (
                diagnostics.minimum_retained_sensitivity is not None
                and diagnostics.minimum_retained_sensitivity < spec.coupling_retained_sensitivity
            ):
                codes.append("background_confounding")
        required = trial.choice.component_count > 0 and trial.choice.background_mode != "none"
        missing = (
            diagnostics.rank_deficient is None
            or not _finite(diagnostics.scaled_condition)
            or not _finite(diagnostics.minimum_retained_sensitivity)
        )
        reason = (
            "incomplete_trial" if trial.status != "ok"
            else "missing_coupling_diagnostics" if required and missing and not codes else None
        )
        coupling_rows.append({
            **context, **asdict(diagnostics),
            "status": "not_evaluable" if reason else "ok",
            "reason": reason, "flag": bool(codes), "flag_codes": codes,
        })
        for record in trial.records:
            appreciable = trial.status == "ok" and (
                (_finite(record.background_z_rms) and record.background_z_rms is not None
                 and record.background_z_rms >= spec.background_z_rms)
                or (_finite(record.background_z_span) and record.background_z_span is not None
                    and record.background_z_span >= spec.background_z_span)
            )
            magnitude_rows.append({
                **context, "record_id": record.record_id,
                "z_rms": record.background_z_rms, "z_span": record.background_z_span,
                "appreciable_fitted_background": appreciable, "diagnostic_only": True,
            })
    return coupling_rows, magnitude_rows


def _nested_audit(trials: Sequence[SpotTrial], spec: SensitivitySpec) -> list[Row]:
    indexed = _index(trials)
    rows = []
    for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials}):
        for family, count in _models(spec):
            for simpler, complex_mode in (("none", "constant"), ("constant", "linear")):
                left = indexed.get((region, spot, family, count, simpler))
                right = indexed.get((region, spot, family, count, complex_mode))
                reason, tolerance, excess = None, None, None
                if left is None or right is None or left.status != "ok" or right.status != "ok":
                    reason = "incomplete_trial"
                elif not _finite(left.chi2) or not _finite(right.chi2):
                    reason = "missing_chi2"
                elif left.chi2 is not None and right.chi2 is not None:
                    tolerance = spec.nested_chi2_relative_tolerance * max(1.0, left.chi2)
                    excess = right.chi2 - left.chi2
                rows.append({
                    "region_id": region, "spot_id": spot, "family": family,
                    "component_count": count, "simpler_background": simpler,
                    "background_mode": complex_mode, "tolerance": tolerance,
                    "chi2_increase": excess, "status": "not_evaluable" if reason else "ok",
                    "reason": reason,
                    "nested_objective_violation": (
                        excess is not None and tolerance is not None and excess > tolerance
                    ),
                })
    return rows


def score_and_compare_trials(
    trials: Sequence[SpotTrial], spec: SensitivitySpec = DEFAULT_SPEC,
) -> Row:
    """Evaluate both status axes without changing trials, models or policy."""
    spots, regions = spot_scores(trials, spec), region_scores(trials, spec)
    deltas = _deltas(spots + regions, spec)
    comparisons = _comparisons(trials, spots, spec)
    coupling, magnitude = _diagnostics(trials, spec)
    nested = _nested_audit(trials, spec)
    flags: list[Row] = []
    required = []
    for row in deltas["by_background"]:
        required.extend((row["delta_count"], row["delta_presence"]))
    for row in deltas["background"]:
        required.append(row["delta_background"])
    for row in deltas["count_changes"]:
        required.append(row)
        for name in ("count_category_change", "count_range_flag"):
            if row[name]:
                flags.append({"code": name, **row})
    for row in comparisons:
        context = {key: value for key, value in row.items() if key != "components"}
        for component in row["components"]:
            for name in ("center_change_cm1", "height_relative_change"):
                metric = component[name]
                required.append(metric)
                if metric["flag"]:
                    flags.append({
                        "code": name, **context, "component_index": component["component_index"],
                    })
        for name in ("band_area_relative_change", "band_centroid_change_cm1"):
            metric = row[name]
            required.append(metric)
            if metric["flag"]:
                flags.append({"code": name, **context})
    for row in coupling:
        required.append(row)
        if row["flag"]:
            flags.append({"code": "peak_background_coupling", **row})
    for row in nested:
        required.append(row)
        if row["nested_objective_violation"]:
            flags.append({"code": "nested_objective_violation", **row})
    missing = not trials or any(row["status"] != "ok" for row in required)
    observation = (
        "flagged" if flags else "not_evaluable" if missing
        else "no_flag_on_computable_quantities"
    )
    completeness = (
        "partial_failure"
        if not trials or any(trial.status != "ok" for trial in trials)
        or any(row["status"] == "incomplete" for row in spots)
        else "provisional_optimization"
        if any(trial.repeat_convergence_confirmed is False for trial in trials)
        else "complete"
    )
    return {
        "spot_scores": spots, "region_scores": regions, "deltas": deltas,
        "comparisons": comparisons, "coupling": coupling,
        "background_magnitude": magnitude, "nested_audit": nested, "flags": flags,
        "sensitivity_observation": observation, "assessment_completeness": completeness,
    }


def _finite_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            normalized[key] = _finite_json(item)
            if isinstance(item, float) and not math.isfinite(item):
                normalized[f"{key}_reason"] = "non_finite"
        return dict(sorted(normalized.items()))
    if isinstance(value, (tuple, list)):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_sensitivity_payload(
    trials: Sequence[SpotTrial],
    spec: SensitivitySpec = DEFAULT_SPEC,
    *,
    provenance: Mapping[str, Any] | None = None,
) -> Row:
    """Build deterministic finite JSON and both CSV row sets from frozen trials."""
    result = score_and_compare_trials(trials, spec)
    model_rows = []
    delta_index = {
        tuple(row[key] for key in (
            "scope", "region_id", "spot_id", "family", "component_count", "background_mode",
        )): row["delta_background"]
        for row in result["deltas"]["background"]
    }
    for score in result["spot_scores"] + result["region_scores"]:
        background_delta = delta_index[tuple(score[key] for key in (
            "scope", "region_id", "spot_id", "family", "component_count", "background_mode",
        ))]
        scope_delta = next(
            row for row in result["deltas"]["by_background"]
            if all(row[key] == score[key] for key in ("scope", "region_id", "spot_id", "background_mode"))
        )
        model_rows.append({
            **score,
            **{
                name: scope_delta[name]["value"]
                for name in ("delta_count", "delta_presence")
            },
            "delta_count_category": scope_delta["delta_count"]["category"],
            "delta_count_reason": scope_delta["delta_count"]["reason"],
            "delta_presence_category": scope_delta["delta_presence"]["category"],
            "delta_presence_reason": scope_delta["delta_presence"]["reason"],
            "delta_background": background_delta["value"],
            "delta_background_reason": background_delta["reason"],
        })
    record_rows = [
        {
            "region_id": trial.region_id, "spot_id": trial.spot_id,
            **asdict(trial.choice), "trial_status": trial.status,
            "trial_reason": trial.reason, **asdict(record),
        }
        for trial in trials for record in trial.records
    ]
    payload = _finite_json({
        "schema_version": BACKGROUND_SENSITIVITY_SCHEMA,
        "policy_version": BACKGROUND_SENSITIVITY_POLICY_VERSION,
        "spec": asdict(spec), "provenance": dict(provenance or {}),
        "inference_allowed": False, "center_quantification": "not_assessed_in_sidecar",
        "shared_shape_relaxation_tested": False,
        "likelihood_interpretation": spec.likelihood_interpretation,
        "trials": [{**asdict(trial), "k_total": trial.k_total} for trial in trials],
        **result, "model_comparison": model_rows, "record_diagnostics": record_rows,
    })
    json.dumps(payload, allow_nan=False, sort_keys=True)
    return payload


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write one CSV row set to a fresh path; nested fields use finite JSON."""
    destination = Path(path)
    normalized = [_finite_json(row) for row in rows]
    fieldnames = sorted({key for row in normalized for key in row})
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in normalized:
            writer.writerow({
                key: json.dumps(value, allow_nan=False, sort_keys=True)
                if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })
    return destination


def render_summary_markdown(payload: Mapping[str, Any]) -> str:
    """Describe observed sensitivity without granting inferential permission."""
    observation = payload["sensitivity_observation"]
    completeness = payload["assessment_completeness"]
    if observation == "flagged":
        interpretation = "Sensitivity flags were observed in the tested background variants."
    elif observation == "not_evaluable":
        interpretation = "Required sensitivity comparisons were not evaluable."
    elif completeness == "complete":
        interpretation = "No sensitivity flag was detected for the tested background variants."
    else:
        interpretation = (
            "No flag was observed on computable quantities; the assessment is incomplete."
        )
    return "\n".join((
        "# Residual background sensitivity",
        "",
        f"- Sensitivity observation: `{observation}`",
        f"- Assessment completeness: `{completeness}`",
        f"- Trial rows: {len(payload['trials'])}",
        f"- Observed flags: {len(payload['flags'])}",
        "",
        interpretation,
        "The parent model is unchanged. Center quantification was not assessed in this sidecar.",
        SCOPE_SENTENCE,
        "",
    ))
