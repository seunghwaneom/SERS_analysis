"""Closed, source-free run-header parser for CPA checkpoints."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, assert_never

from ._cpa_checkpoint_ledger import ledger_from_dict
from ._cpa_checkpoint_bindings import validate_source_bindings
from ._cpa_checkpoint_schema import (
    RUN_SCHEMA, ParsedHeader, digest, frozen, number, strings, text,
    validate_revision,
)
from ._cpa_evidence_schema import (
    JsonValue, _bool, _closed, _fail, _int, _plain_frozen, _sequence,
)
from .config import AnalysisConfig
from .cpa_band import CPABandSettings
from .cpa_batch_evidence import CPAExecutionSpec
from .cpa_batch_cache import cc_execution_spec, cn_execution_spec
from .scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from .types import (
    AcquisitionProfileSourceKind, AnalysisPlanDraft, ResolvedAnalysisPlan,
    canonical_json_bytes,
)


_HEADER_FIELDS: Final = {
    "schema_version", "origin_ledger", "execution_specs", "source_bindings",
    "resolved_cn_plan", "log", "provenance",
}
_SPEC_FIELDS: Final = {
    "band", "effective_settings", "numerical_revision",
    "numerical_revision_sha256", "execution_sha256",
}
_CC_SETTING_FIELDS: Final = {
    "bounds_cm1", "maximum_fwhm_cm1", "starts", "asymmetric_starts",
    "max_nfev", "random_seed", "check_sensitivity",
    "center_drift_limit_cm1", "max_optimization_rounds",
}
_CN_CONFIG_FIELDS: Final = {
    "acquisition_profile", "acquisition_profile_sha256", "profile_source_kind",
    "profile_base_id", "fit_maxfev", "assessment_fit_maxfev",
    "assessment_fit_attempts", "assessment_fit_tolerance", "fit_attempts",
    "refinement_iterations", "center_max_deviation", "spectrum_normalization",
    "endpoint_leveling_enabled", "endpoint_leveling_fraction",
    "despike_enabled", "despike_threshold", "despike_max_passes",
    "despike_max_width_cm1", "group_kinds", "random_seed",
}


def _resolved_plan(value: JsonValue) -> ResolvedAnalysisPlan | None:
    if value is None:
        return None
    payload = _plain_frozen(frozen(value, "run header.resolved_cn_plan"))
    restored = analysis_plan_from_dict(payload)
    if isinstance(restored, AnalysisPlanDraft):
        _fail("run header.resolved_cn_plan", "reset to a draft plan")
    if not isinstance(restored, ResolvedAnalysisPlan):
        _fail("run header.resolved_cn_plan", "is not a resolved analysis plan")
    if canonical_json_bytes(analysis_plan_to_dict(restored)) != canonical_json_bytes(payload):
        _fail("run header.resolved_cn_plan", "does not roundtrip exactly")
    return restored


def _cc_settings(value: JsonValue) -> CPABandSettings:
    data = _closed(value, "CC effective settings.cc_settings", _CC_SETTING_FIELDS)
    bounds = tuple(
        number(item, f"CC effective settings.cc_settings.bounds_cm1[{index}]")
        for index, item in enumerate(_sequence(
            data["bounds_cm1"], "CC effective settings.cc_settings.bounds_cm1",
        ))
    )
    if len(bounds) != 2:
        _fail("CC effective settings.cc_settings.bounds_cm1", "must contain two values")
    return CPABandSettings(
        bounds_cm1=(bounds[0], bounds[1]),
        maximum_fwhm_cm1=number(data["maximum_fwhm_cm1"], "CC maximum_fwhm_cm1"),
        starts=_int(data["starts"], "CC starts"),
        asymmetric_starts=_int(data["asymmetric_starts"], "CC asymmetric_starts"),
        max_nfev=_int(data["max_nfev"], "CC max_nfev"),
        random_seed=_int(data["random_seed"], "CC random_seed", minimum=0),
        check_sensitivity=_bool(data["check_sensitivity"], "CC check_sensitivity"),
        center_drift_limit_cm1=number(data["center_drift_limit_cm1"], "CC center_drift_limit_cm1"),
        max_optimization_rounds=_int(data["max_optimization_rounds"], "CC max_optimization_rounds"),
    )


def _cn_config(value: JsonValue, resolved_plan: ResolvedAnalysisPlan) -> AnalysisConfig:
    data = _closed(value, "CN effective settings.analysis_config", _CN_CONFIG_FIELDS)
    profile = resolved_plan.acquisition_profile
    source_kind = text(data["profile_source_kind"], "CN profile_source_kind")
    normalization = text(data["spectrum_normalization"], "CN spectrum_normalization")
    groups = strings(data["group_kinds"], "CN group_kinds")
    if any(group not in {"folder", "letter", "all"} for group in groups):
        _fail("CN group_kinds", "contains an unsupported grouping")
    match source_kind:
        case "built_in" | "file" | "workspace" | "cli_override" | "ui_override": pass
        case _: _fail("CN profile_source_kind", "Unsupported source kind")
    match normalization:
        case "none" | "minmax" | "background_match": pass
        case _: _fail("CN spectrum_normalization", "Unsupported normalization")
    parsed_groups: list[Literal["folder", "letter", "all"]] = []
    for group in groups:
        match group:
            case "folder" | "letter" | "all": parsed_groups.append(group)
            case _: _fail("CN group_kinds", "Unsupported grouping")
    return AnalysisConfig(
        base_dir=".",
        acquisition_profile=profile,
        acquisition_profile_sha256=digest(
            data["acquisition_profile_sha256"], "CN acquisition_profile_sha256",
        ),
        profile_source_kind=source_kind,
        profile_base_id=text(data["profile_base_id"], "CN profile_base_id"),
        fit_maxfev=_int(data["fit_maxfev"], "CN fit_maxfev", minimum=1),
        assessment_fit_maxfev=_int(
            data["assessment_fit_maxfev"], "CN assessment_fit_maxfev", minimum=1,
        ),
        assessment_fit_attempts=_int(
            data["assessment_fit_attempts"], "CN assessment_fit_attempts", minimum=1,
        ),
        assessment_fit_tolerance=number(
            data["assessment_fit_tolerance"], "CN assessment_fit_tolerance",
        ),
        fit_attempts=_int(data["fit_attempts"], "CN fit_attempts", minimum=1),
        refinement_iterations=_int(
            data["refinement_iterations"], "CN refinement_iterations", minimum=1,
        ),
        center_max_deviation=number(data["center_max_deviation"], "CN center_max_deviation"),
        spectrum_normalization=normalization,
        endpoint_leveling_enabled=_bool(
            data["endpoint_leveling_enabled"], "CN endpoint_leveling_enabled",
        ),
        endpoint_leveling_fraction=number(
            data["endpoint_leveling_fraction"], "CN endpoint_leveling_fraction",
        ),
        despike_enabled=_bool(data["despike_enabled"], "CN despike_enabled"),
        despike_threshold=number(data["despike_threshold"], "CN despike_threshold"),
        despike_max_passes=_int(
            data["despike_max_passes"], "CN despike_max_passes", minimum=1,
        ),
        despike_max_width_cm1=number(
            data["despike_max_width_cm1"], "CN despike_max_width_cm1",
        ),
        group_kinds=tuple(parsed_groups),
        random_seed=_int(data["random_seed"], "CN random_seed", minimum=0),
        plot_scope="core",
        verbose=False,
        max_plots=1,
        io_workers=1,
    )


def _spec(
    value: JsonValue, resolved_plan: ResolvedAnalysisPlan | None,
) -> CPAExecutionSpec:
    data = _closed(value, "run header execution spec", _SPEC_FIELDS)
    raw_band = text(data["band"], "execution spec.band")
    if raw_band not in {"CC", "CN"}:
        _fail("execution spec.band", "must be CC or CN")
    match raw_band:
        case "CC": band: Literal["CC", "CN"] = "CC"
        case "CN": band = "CN"
        case _: _fail("execution spec.band", "Unsupported band")
    effective = frozen(data["effective_settings"], f"{band} effective settings")
    revision = validate_revision(data["numerical_revision"], band)
    spec = CPAExecutionSpec(
        band=band,
        effective_settings=effective,
        numerical_revision=revision,
        numerical_revision_sha256=digest(
            data["numerical_revision_sha256"], "execution spec.numerical_revision_sha256",
        ),
        execution_sha256=digest(data["execution_sha256"], "execution spec.execution_sha256"),
    )
    effective_data = _plain_frozen(effective)
    if band == "CC":
        settings = _cc_settings(effective_data.get("cc_settings"))
        expected = cc_execution_spec(settings, numerical_revision=revision)
    else:
        if resolved_plan is None:
            _fail("CN execution spec", "requires a resolved CN plan")
        config = _cn_config(effective_data.get("analysis_config"), resolved_plan)
        expected = cn_execution_spec(config, resolved_plan, numerical_revision=revision)
    if spec != expected:
        _fail(f"{band} execution spec", "does not match its closed numerical inputs")
    return spec


def parse_header(value: JsonValue) -> ParsedHeader:
    payload = frozen(value, "CPA run header")
    data = _closed(_plain_frozen(payload), "CPA run header", _HEADER_FIELDS)
    if data["schema_version"] != RUN_SCHEMA:
        _fail("CPA run header.schema_version", "is unsupported")
    ledger = ledger_from_dict(data["origin_ledger"])
    resolved_plan = _resolved_plan(data["resolved_cn_plan"])
    specs = tuple(
        _spec(item, resolved_plan)
        for item in _sequence(data["execution_specs"], "CPA run header.execution_specs")
    )
    spec_bands = tuple(spec.band for spec in specs)
    if len(spec_bands) != len(set(spec_bands)):
        _fail("CPA run header.execution_specs", "contains duplicate bands")
    required_bands = set(ledger.selected_bands)
    if resolved_plan is None:
        required_bands.discard("CN")
    if set(spec_bands) != required_bands:
        _fail("CPA run header.execution_specs", "does not exactly cover selected bands")
    if (resolved_plan is None) != (ledger.staged_plan_sha256 is None):
        _fail("CPA run header.resolved_cn_plan", "disagrees with staged_plan_sha256")
    if (
        resolved_plan is not None
        and resolved_plan.content_sha256 != ledger.staged_plan_sha256
    ):
        _fail("CPA run header.resolved_cn_plan", "hash disagrees with the origin ledger")
    if any(not isinstance(line, str) for line in _sequence(data["log"], "CPA run header.log")):
        _fail("CPA run header.log", "Must contain strings in original order")
    frozen(data["provenance"], "CPA run header.provenance")
    cc_spec = next((spec for spec in specs if spec.band == "CC"), None)
    if cc_spec is None:
        sensitivity = None
    else:
        effective = _plain_frozen(cc_spec.effective_settings)
        settings = effective["cc_settings"]
        if not isinstance(settings, Mapping):
            _fail("CC effective settings.cc_settings", "must be an object")
        sensitivity = _bool(settings["check_sensitivity"], "CC check_sensitivity")
    validate_source_bindings(data["source_bindings"], ledger, sensitivity)
    return ParsedHeader(payload, ledger, specs, resolved_plan)
