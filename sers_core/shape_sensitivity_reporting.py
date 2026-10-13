"""Pure scoring and frozen-policy reporting for shared-shape relaxation trials."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from .background_sensitivity_reporting import _finite_json, write_csv
from .shape_sensitivity_types import (
    SHAPE_SENSITIVITY_POLICY_VERSION,
    SHAPE_SENSITIVITY_SCHEMA,
    ShapeSensitivitySpec,
    ShapeTrial,
)

Row = dict[str, Any]
TrialKey = tuple[str, str, str, int, str]
DEFAULT_SPEC = ShapeSensitivitySpec()
SCOPE_SENTENCE = "Eta relaxation and combined relaxations were not tested."


def _applicable(family: str, variant: str) -> bool:
    return variant != "asymmetry_free" or family == "asymmetric_pseudo_voigt"


def _index(trials: Sequence[ShapeTrial]) -> dict[TrialKey, ShapeTrial]:
    indexed = {
        (
            trial.region_id, trial.spot_id, trial.choice.family,
            trial.choice.component_count, trial.choice.variant,
        ): trial
        for trial in trials
    }
    if len(indexed) != len(trials):
        raise ValueError("Duplicate SPOT/family/component/variant trial.")
    return indexed


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _score(
    members: Sequence[ShapeTrial | None], spot_ids: Sequence[str], context: Row,
) -> Row:
    applicable = _applicable(context["family"], context["variant"])
    failing = [
        spot for spot, trial in zip(spot_ids, members, strict=True)
        if (trial is None and applicable)
        or (trial is not None and trial.status != "ok"
            and not (not applicable and trial.status == "not_applicable"))
    ]
    row = {
        **context, "status": "incomplete" if failing else "ok",
        "reason": "incomplete_trial" if failing else None,
        "failing_spot_ids": failing,
        **dict.fromkeys((
            "n_points", "k_total", "chi2", "neg2_log_likelihood", "aic", "aicc", "bic",
        )),
        "aicc_reason": "incomplete_trial" if failing else None,
    }
    if failing:
        return row
    if not applicable:
        row.update(
            status="not_applicable", reason="variant_not_applicable_to_family",
            aicc_reason="variant_not_applicable_to_family",
        )
        return row
    present = [trial for trial in members if trial is not None]
    if not present:
        row.update(status="not_evaluable", reason="no_trials", aicc_reason="no_trials")
        return row
    n = sum(trial.n_points for trial in present)
    k = sum(trial.k_total for trial in present)
    row.update(n_points=n, k_total=k)
    if not all(_finite(trial.neg2_log_likelihood) for trial in present):
        row.update(
            status="not_evaluable", reason="non_finite_likelihood",
            aicc_reason="non_finite_likelihood",
        )
        return row
    if n <= 0:
        row.update(
            status="not_evaluable", reason="no_native_points", aicc_reason="no_native_points",
        )
        return row
    d = sum(
        trial.neg2_log_likelihood for trial in present
        if trial.neg2_log_likelihood is not None
    )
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
    trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec = DEFAULT_SPEC,
) -> list[Row]:
    """Score the frozen family/K/variant grid for every observed SPOT."""
    indexed = _index(trials)
    return [
        _score(
            [indexed.get((region, spot, family, count, variant))], [spot],
            {
                "scope": "spot", "region_id": region, "spot_id": spot,
                "family": family, "component_count": count, "variant": variant,
            },
        )
        for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials})
        for family in spec.families for count in spec.component_counts
        for variant in spec.variants
    ]


def region_scores(
    trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec = DEFAULT_SPEC,
) -> list[Row]:
    """Pool D, native n and nominal k before recomputing information criteria."""
    indexed = _index(trials)
    rows = []
    for region in sorted({trial.region_id for trial in trials}):
        spots = sorted({trial.spot_id for trial in trials if trial.region_id == region})
        for family in spec.families:
            for count in spec.component_counts:
                for variant in spec.variants:
                    rows.append(_score(
                        [indexed.get((region, spot, family, count, variant)) for spot in spots],
                        spots,
                        {
                            "scope": "region", "region_id": region, "spot_id": None,
                            "family": family, "component_count": count, "variant": variant,
                        },
                    ))
    return rows


def delta_category(
    value: float | None, spec: ShapeSensitivitySpec = DEFAULT_SPEC, *,
    negative: str = "shared", positive: str = "relaxed",
) -> str | None:
    """Classify a finite delta using the inclusive frozen edges."""
    if not _finite(value):
        return None
    assert value is not None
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
    value: float | None, reason: str | None = None, *,
    flag: bool = False, category: str | None = None,
) -> Row:
    return {
        "value": value, "status": "not_evaluable" if reason else "ok",
        "reason": reason, "flag": flag, "category": category,
    }


def _score_reason(score: Row) -> str | None:
    if score["status"] != "ok" or not _finite(score["aicc"]):
        return score["reason"] or score["aicc_reason"] or "missing_score"
    return None


def _count_delta(
    indexed: Mapping[tuple[str, int, str], Row],
    families: Sequence[str], variant: str, spec: ShapeSensitivitySpec,
) -> Row:
    minima = {}
    for count in (1, 2):
        candidates = [indexed[(family, count, variant)] for family in families]
        reason = next((reason for row in candidates if (reason := _score_reason(row))), None)
        if not candidates:
            reason = "missing_score"
        minima[str(count)] = _quantity(
            None if reason else min(row["aicc"] for row in candidates), reason,
        )
    reason = minima["1"]["reason"] or minima["2"]["reason"]
    value = None if reason else minima["1"]["value"] - minima["2"]["value"]
    return {
        "a_by_k": minima,
        "delta_count": _quantity(
            value, reason, category=delta_category(value, spec, negative="K1", positive="K2"),
        ),
    }


def _deltas(scores: Sequence[Row], spec: ShapeSensitivitySpec) -> Row:
    scopes: dict[tuple[str, str, str | None], list[Row]] = {}
    for score in scores:
        scopes.setdefault(
            (score["scope"], score["region_id"], score["spot_id"]), [],
        ).append(score)
    shapes, by_variant, changes = [], [], []
    for (scope, region, spot), members in scopes.items():
        context = {"scope": scope, "region_id": region, "spot_id": spot}
        indexed = {
            (row["family"], row["component_count"], row["variant"]): row
            for row in members
        }
        for variant in spec.variants:
            families = (
                tuple(family for family in spec.families if family == "asymmetric_pseudo_voigt")
                if variant == "asymmetry_free" else spec.families
            )
            count = _count_delta(indexed, families, variant, spec)
            control = _count_delta(indexed, families, "shared", spec)
            family_scope = "asymmetric_only" if variant == "asymmetry_free" else "both_families"
            by_variant.append({
                **context, "variant": variant, "family_scope": family_scope,
                **count, "shared_delta_count": control["delta_count"],
                "shared_a_by_k": control["a_by_k"],
            })
            if variant != "shared":
                relaxed, shared = count["delta_count"], control["delta_count"]
                reason = relaxed["reason"] or shared["reason"]
                difference = None if reason else relaxed["value"] - shared["value"]
                changes.append({
                    **context, "variant": variant, "family_scope": family_scope,
                    "status": "not_evaluable" if reason else "ok", "reason": reason,
                    "delta_count": relaxed["value"], "shared_delta_count": shared["value"],
                    "delta_count_change": difference,
                    "count_category_change": (
                        reason is None and relaxed["category"] != shared["category"]
                    ),
                    "count_change_flag": (
                        difference is not None and abs(difference) >= spec.delta_count_change_flag
                    ),
                })
                for family in spec.families:
                    if not _applicable(family, variant):
                        continue
                    for k in spec.component_counts:
                        left, right = indexed[(family, k, "shared")], indexed[(family, k, variant)]
                        reason = _score_reason(left) or _score_reason(right)
                        value = None if reason else left["aicc"] - right["aicc"]
                        shapes.append({
                            **context, "family": family, "component_count": k,
                            "variant": variant,
                            "delta_shape": _quantity(
                                value, reason, category=delta_category(value, spec),
                            ),
                        })
    return {"shape": shapes, "by_variant": by_variant, "count_changes": changes}


def _comparisons(trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec) -> list[Row]:
    from .background_sensitivity_reporting import _record_changes
    from .background_sensitivity_types import SensitivitySpec

    # The existing sidecar owns these identical signal and identity use conditions.
    comparison_spec = SensitivitySpec(
        center_change_cm1=spec.center_change_cm1,
        height_relative_change=spec.height_relative_change,
        centroid_change_cm1=spec.centroid_change_cm1,
        area_relative_change=spec.area_relative_change,
        minimum_signal_to_noise=spec.minimum_signal_to_noise,
    )
    indexed = _index(trials)
    rows = []
    for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials}):
        for family in spec.families:
            for count in spec.component_counts:
                left = indexed.get((region, spot, family, count, "shared"))
                for variant in spec.variants:
                    if variant == "shared" or not _applicable(family, variant):
                        continue
                    right = indexed.get((region, spot, family, count, variant))
                    complete = (
                        left is not None and right is not None
                        and left.status == right.status == "ok"
                    )
                    identity_verified = (
                        left is not None and right is not None
                        and not left.identity_ambiguous and not right.identity_ambiguous
                    )
                    left_records = {record.record_id: record for record in left.records} if left else {}
                    right_records = {record.record_id: record for record in right.records} if right else {}
                    record_ids: Sequence[str | None] = sorted(left_records.keys() | right_records.keys())
                    if not record_ids:
                        record_ids = [None]
                    for record_id in record_ids:
                        changes = _record_changes(
                            left_records.get(record_id) if complete and record_id is not None else None,
                            right_records.get(record_id) if complete and record_id is not None else None,
                            count, identity_verified, comparison_spec, components=True,
                        )
                        for name in ("band_area_relative_change", "band_centroid_change_cm1"):
                            if changes[name]["reason"] in ("missing_band_area", "missing_band_centroid"):
                                changes[name]["reason"] = "incomplete_trial"
                        rows.append({
                            "region_id": region, "spot_id": spot, "family": family,
                            "component_count": count, "variant": variant,
                            "comparison_kind": "same_model", "record_id": record_id,
                            **changes,
                        })
    return rows


def _slopes_and_nested(
    trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec,
) -> tuple[list[Row], list[Row]]:
    indexed = _index(trials)
    slopes, nested = [], []
    for region, spot in sorted({(trial.region_id, trial.spot_id) for trial in trials}):
        for family in spec.families:
            for count in spec.component_counts:
                left = indexed.get((region, spot, family, count, "shared"))
                for variant in spec.variants:
                    if variant == "shared" or not _applicable(family, variant):
                        continue
                    right = indexed.get((region, spot, family, count, variant))
                    context = {
                        "region_id": region, "spot_id": spot, "family": family,
                        "component_count": count, "variant": variant,
                    }
                    complete = (
                        left is not None and right is not None
                        and left.status == right.status == "ok"
                    )
                    reason, tolerance, excess = None, None, None
                    if not complete:
                        reason = "incomplete_trial"
                    elif left is not None and right is not None:
                        if not _finite(left.chi2) or not _finite(right.chi2):
                            reason = "missing_chi2"
                        elif left.chi2 is not None and right.chi2 is not None:
                            tolerance = spec.nested_chi2_relative_tolerance * max(1.0, left.chi2)
                            excess = right.chi2 - left.chi2
                    nested.append({
                        **context, "shared_variant": "shared",
                        "shared_chi2": left.chi2 if left is not None else None,
                        "variant_chi2": right.chi2 if right is not None else None,
                        "tolerance": tolerance, "chi2_increase": excess,
                        "status": "not_evaluable" if reason else "ok", "reason": reason,
                        "nested_objective_violation": (
                            excess is not None and tolerance is not None and excess > tolerance
                        ),
                    })
                    left_slopes = {item.component_index: item for item in left.center_slopes} if left else {}
                    right_slopes = {item.component_index: item for item in right.center_slopes} if right else {}
                    for component in range(count):
                        shared, relaxed = left_slopes.get(component), right_slopes.get(component)
                        shared_value = shared.slope_cm1_per_v if shared and left and left.status == "ok" else None
                        relaxed_value = relaxed.slope_cm1_per_v if relaxed and right and right.status == "ok" else None
                        slope_reason = None
                        if not complete:
                            slope_reason = "incomplete_trial"
                        elif left and right and (left.identity_ambiguous or right.identity_ambiguous):
                            slope_reason = "identity_unverified"
                        elif not _finite(shared_value) or not _finite(relaxed_value):
                            slope_reason = (
                                (shared.reason if shared else None)
                                or (relaxed.reason if relaxed else None) or "missing_center_slope"
                            )
                        slopes.append({
                            **context, "component_index": component,
                            "shared_slope_cm1_per_v": shared_value,
                            "variant_slope_cm1_per_v": relaxed_value,
                            "difference_cm1_per_v": (
                                relaxed_value - shared_value
                                if slope_reason is None and shared_value is not None
                                and relaxed_value is not None else None
                            ),
                            "status": "not_evaluable" if slope_reason else "ok",
                            "reason": slope_reason, "diagnostic_only": True,
                        })
    return slopes, nested


def score_and_compare_shape_trials(
    trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec = DEFAULT_SPEC,
) -> Row:
    """Apply the frozen policy without refitting or changing the parent model."""
    spots, regions = spot_scores(trials, spec), region_scores(trials, spec)
    deltas = _deltas(spots + regions, spec)
    comparisons = _comparisons(trials, spec)
    slopes, nested = _slopes_and_nested(trials, spec)
    flags: list[Row] = []
    required = [row["delta_shape"] for row in deltas["shape"]]
    for row in deltas["by_variant"]:
        required.extend((row["delta_count"], row["shared_delta_count"]))
    for row in deltas["count_changes"]:
        required.append(row)
        for name in ("count_category_change", "count_change_flag"):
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
    for row in nested:
        required.append(row)
        if row["nested_objective_violation"]:
            flags.append({"code": "nested_objective_violation", **row})
    missing = not trials or any(row["status"] != "ok" for row in required)
    applicable_trials = [
        trial for trial in trials if _applicable(trial.choice.family, trial.choice.variant)
    ]
    completeness = (
        "partial_failure"
        if not applicable_trials or any(row["status"] == "incomplete" for row in spots)
        or any(
            trial.status != "ok"
            and not (trial.status == "not_applicable"
                     and not _applicable(trial.choice.family, trial.choice.variant))
            for trial in trials
        )
        else "provisional_optimization"
        if any(trial.repeat_convergence_confirmed is False for trial in applicable_trials)
        else "complete"
    )
    return {
        "spot_scores": spots, "region_scores": regions, "deltas": deltas,
        "comparisons": comparisons, "slopes": slopes, "nested_audit": nested,
        "flags": flags, "background_mode": "none", "eta_relaxation_tested": False,
        "sensitivity_observation": (
            "flagged" if flags else "not_evaluable" if missing
            else "no_flag_on_computable_quantities"
        ),
        "assessment_completeness": completeness,
    }


def build_shape_sensitivity_payload(
    trials: Sequence[ShapeTrial], spec: ShapeSensitivitySpec = DEFAULT_SPEC, *,
    provenance: Mapping[str, Any] | None = None,
) -> Row:
    """Serialize all trials and comparisons as deterministic finite JSON."""
    result = score_and_compare_shape_trials(trials, spec)
    delta_index = {
        tuple(row[key] for key in (
            "scope", "region_id", "spot_id", "family", "component_count", "variant",
        )): row["delta_shape"]
        for row in result["deltas"]["shape"]
    }
    count_index = {
        tuple(row[key] for key in ("scope", "region_id", "spot_id", "variant")): row
        for row in result["deltas"]["by_variant"]
    }
    model_rows = []
    for score in result["spot_scores"] + result["region_scores"]:
        shape = delta_index.get(tuple(score[key] for key in (
            "scope", "region_id", "spot_id", "family", "component_count", "variant",
        )))
        count = count_index[tuple(score[key] for key in (
            "scope", "region_id", "spot_id", "variant",
        ))]
        model_rows.append({
            **score, "delta_shape": shape["value"] if shape else None,
            "delta_shape_category": shape["category"] if shape else None,
            "delta_shape_reason": shape["reason"] if shape else score["reason"],
            "delta_count": count["delta_count"]["value"],
            "delta_count_category": count["delta_count"]["category"],
            "delta_count_reason": count["delta_count"]["reason"],
            "shared_delta_count": count["shared_delta_count"]["value"],
            "count_family_scope": count["family_scope"],
        })
    payload = _finite_json({
        "schema_version": SHAPE_SENSITIVITY_SCHEMA,
        "policy_version": SHAPE_SENSITIVITY_POLICY_VERSION,
        "spec": asdict(spec), "provenance": dict(provenance or {}),
        "inference_allowed": False, "center_quantification": "not_assessed_in_sidecar",
        "likelihood_interpretation": spec.likelihood_interpretation,
        "trials": [asdict(trial) for trial in trials], **result,
        "model_comparison": model_rows,
        "record_diagnostics": [
            {
                "region_id": trial.region_id, "spot_id": trial.spot_id,
                **asdict(trial.choice), "trial_status": trial.status,
                "trial_reason": trial.reason, **asdict(record),
            }
            for trial in trials for record in trial.records
        ],
    })
    json.dumps(payload, allow_nan=False, sort_keys=True)
    return payload


def render_shape_summary_markdown(payload: Mapping[str, Any]) -> str:
    """Describe observed shape sensitivity without claiming model robustness."""
    observation = payload["sensitivity_observation"]
    completeness = payload["assessment_completeness"]
    if observation == "flagged":
        interpretation = "Sensitivity flags were observed in the tested shape variants."
    elif observation == "not_evaluable":
        interpretation = "Required sensitivity comparisons were not evaluable."
    elif completeness == "complete":
        interpretation = "No sensitivity flag was detected for the tested shape variants."
    else:
        interpretation = "No flag was observed on computable quantities; the assessment is incomplete."
    lines = [
        "# Shared-shape relaxation sensitivity", "",
        f"- Sensitivity observation: `{observation}`",
        f"- Assessment completeness: `{completeness}`",
        f"- Trial rows: {len(payload['trials'])}",
        f"- Observed flags: {len(payload['flags'])}", "",
        interpretation,
        "The parent model is unchanged. Center quantification was not assessed in this sidecar.",
        SCOPE_SENTENCE, "",
        "| Region | Variant | Family | K | Delta_shape | Category | Delta_count | Shared Delta_count | Count family scope |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["model_comparison"]:
        if row["scope"] != "region":
            continue
        values = [
            row["region_id"], row["variant"], row["family"], row["component_count"],
            row["delta_shape"], row["delta_shape_category"], row["delta_count"],
            row["shared_delta_count"], row["count_family_scope"],
        ]
        lines.append("| " + " | ".join(
            "not_evaluable" if value is None else str(value).replace("|", "\\|")
            for value in values
        ) + " |")
    return "\n".join((*lines, ""))
