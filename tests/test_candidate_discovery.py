from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import datetime
import hashlib
import inspect

import numpy as np
import pytest
from scipy.signal import find_peaks, peak_prominences, peak_widths

from sers_core.candidate_discovery import (
    discover_peak_candidates,
    record_content_digests,
)
from sers_core.config import built_in_acquisition_profile, validate_acquisition_profile
from sers_core.preprocess import ProjectBaselineProvider, first_difference_mad_sigma
from sers_core.types import (
    BaselineChallengeSpec,
    BaselineResult,
    BaselineSpec,
    CandidateSet,
    PeakCandidate,
    PeakObservation,
    ProducerAdmissionBinding,
    SPECTRAL_RECORD_CONTENT_SCHEMA,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
    native_record_content_sha256,
    verify_record_admission_binding,
)


def _record(
    name: str, x: np.ndarray, y: np.ndarray, *, ceiling: float | None = None
) -> SpectralRecord:
    metadata: dict[str, float] = {}
    if ceiling is not None:
        metadata["instrument_ceiling"] = ceiling
    return SpectralRecord(
        filepath=f"/synthetic/{name}.asc",
        datetime=datetime(2026, 1, 1),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=np.asarray(x, dtype=float),
        intensities=np.asarray(y, dtype=float),
        metadata=metadata,
    )


def test_shared_background_matches_legacy_candidates_and_detection_input(monkeypatch) -> None:
    from sers_core import candidate_discovery
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256
    from sers_core.discovery_background import prepare_discovery_background

    x = np.linspace(2175.0, 2305.0, 521)
    records = [
        _record(f"shared-{index}", x[::-1], (
            7 + 0.025 * (x - x[0])
            + _gaussian(x, 2218 + shift, 1.1, 2)
            + _gaussian(x, 2250 + shift, 1.5, 1.4)
        )[::-1])
        for index, shift in enumerate((0.0, 0.25, -0.25))
    ]
    profile = _endpoint_profile(minimum_width_cm1=0.1)
    config = AnalysisConfig(
        base_dir="/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        spectrum_normalization="none", verbose=False,
    )
    provider = _SyntheticProvider()
    # This provider returns the input as corrected and records every primary call.
    from sers_core.discovery_background import discover_peak_candidates_from_background
    background = prepare_discovery_background(records, config, provider=provider)
    assert provider.calls == ["endpoint"] * len(records)
    assert background.profile_sha256 == config.acquisition_profile_sha256
    assert background.record_digests == record_content_digests(records)
    assert all(not trace.corrected_context.flags.writeable for trace in background.traces)

    # Compare the same provider policy on both routes, including all flags and widths.
    expected = discover_peak_candidates(list(background.working_records), profile, _SyntheticProvider())
    inputs = []
    original_find_peaks = candidate_discovery.find_peaks

    def observed_find_peaks(values, *args, **kwargs):
        inputs.append(np.asarray(values).copy())
        return original_find_peaks(values, *args, **kwargs)

    monkeypatch.setattr(candidate_discovery, "find_peaks", observed_find_peaks)
    actual = discover_peak_candidates_from_background(background, profile)
    assert provider.calls == ["endpoint"] * len(records)
    assert len(inputs) == len(records)
    for values, trace in zip(inputs, background.traces, strict=True):
        np.testing.assert_array_equal(values, trace.corrected_context[trace.search_mask])
    assert actual.candidates == expected.candidates
    assert [(c.candidate_id, c.center_cm1, c.width_cm1,
             c.support_record_count, c.flags) for c in actual.candidates] == [
        (c.candidate_id, c.center_cm1, c.width_cm1, c.support_record_count, c.flags)
        for c in expected.candidates
    ]
    assert len(actual.candidates) >= 2


def test_background_challenger_path_preserves_candidate_flags() -> None:
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256
    from sers_core.candidate_discovery import discover_peak_candidates_from_background
    from sers_core.discovery_background import prepare_discovery_background

    x = np.linspace(2200.0, 2280.0, 801)
    record = _record("challenged", x, _gaussian(x, 2240, 0.8))
    profile = _arpls_profile(
        challengers=BaselineChallengeSpec(enabled=True, methods=("iarpls",),
                                         center_drift_cm1=1.0, width_relative_drift=0.25,
                                         count_mismatch_is_sensitive=True),
        minimum_width_cm1=0.1,
    )
    config = AnalysisConfig(base_dir="/synthetic", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            spectrum_normalization="none", verbose=False)
    challenger = _gaussian(x, 2242.0, 0.8)
    provider = _SyntheticProvider(challenger)
    background = prepare_discovery_background([record], config, provider=provider)
    assert provider.calls == ["arpls"]
    expected = discover_peak_candidates(list(background.working_records), profile,
                                        _SyntheticProvider(challenger))
    actual = discover_peak_candidates_from_background(background, profile)
    assert provider.calls == ["arpls", "iarpls"]
    assert actual.candidates == expected.candidates
    assert actual.warnings == expected.warnings
    assert "baseline_sensitive" in actual.candidates[0].flags


def test_background_keeps_nonconverged_and_unavailable_records() -> None:
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256
    from sers_core.discovery_background import (
        discover_peak_candidates_from_background, prepare_discovery_background,
        summarize_discovery_background,
    )

    x = np.linspace(2200, 2280, 321)
    records = [_record(name, x, _gaussian(x, 2240, 1.5)) for name in ("finite", "invalid")]
    records[0] = replace(records[0], filepath="/synthetic/Spot A/finite.asc")
    records[1] = replace(records[1], filepath="/synthetic/Spot B/invalid.asc",
                         spot_folder="SPOT B", spot_letter="B")
    profile = _endpoint_profile(minimum_width_cm1=0.1)
    config = AnalysisConfig(base_dir="/synthetic", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            verbose=False)

    class PartialProvider:
        def estimate(self, x, y, spec, *, cancel_check=None):
            corrected = np.asarray(y, dtype=float).copy()
            if len(self.calls) == 1:
                corrected[4] = np.nan
            self.calls.append(spec.method)
            return BaselineResult(x=x, baseline=np.zeros_like(x), corrected=corrected,
                                  diagnostics={}, converged=False, iterations=1,
                                  termination="iteration_limit")

        def __init__(self):
            self.calls = []

    background = prepare_discovery_background(records, config, provider=PartialProvider())
    assert tuple(trace.record_id for trace in background.traces) == tuple(sorted(r.filepath for r in records))
    assert background.traces[0].reason is None
    assert background.traces[1].reason == "nonfinite_corrected_trace"
    assert any("nonconverged" in warning for warning in background.warnings)
    assert any("unavailable" in warning for warning in background.warnings)
    summary = summarize_discovery_background(background, [background.traces[0].spot_id])
    assert summary.provenance["contributor_record_ids"] == [records[0].filepath]
    assert summary.provenance["warnings"]
    with pytest.raises(ValueError, match="unavailable"):
        summarize_discovery_background(background, [background.traces[1].spot_id])
    result = discover_peak_candidates_from_background(background, profile)
    assert result.record_ids == (records[0].filepath,)
    assert result.candidates


def test_record_content_digest_keeps_the_existing_native_projection() -> None:
    x = np.asarray([2200.0, 2201.0], dtype=float)
    y = np.asarray([10.0, 11.5], dtype=float)
    record = _record("digest", x, y, ceiling=4095.0)
    record.metadata.update(
        {
            "is_voltage_applied": True,
            "metal_group_path": "Au",
            "sam_compound": "4-MBA",
            "voltage_label": "0.00V",
        }
    )
    expected = canonical_sha256(
        {
            "schema": "spectral-record-content/v1",
            "record_id": record.filepath,
            "datetime": record.datetime.isoformat() if record.datetime else None,
            "voltage": float(record.voltage),
            "suffix": int(record.suffix),
            "spot_folder": record.spot_folder,
            "spot_letter": record.spot_letter,
            "metadata": {
                "instrument_ceiling": 4095.0,
                "is_voltage_applied": True,
                "metal_group_path": "Au",
                "sam_compound": "4-MBA",
                "voltage_label": "0.00V",
            },
            "x_float64_le_hex": x.astype("<f8", copy=False).tobytes().hex(),
            "y_float64_le_hex": y.astype("<f8", copy=False).tobytes().hex(),
        }
    )

    digest = record_content_digests([record])
    assert digest[0].record_id == record.filepath
    assert digest[0].sha256 == expected
    assert digest[0].sha256 == native_record_content_sha256(record)


def test_admission_binding_is_strict_and_verification_is_source_free() -> None:
    record = _record(
        "bound",
        np.asarray([2200.0, 2201.0]),
        np.asarray([10.0, 11.0]),
    )
    raw = b"2200 10\n2201 11\n"
    record.admission_binding = ProducerAdmissionBinding(
        record_id=record.filepath,
        raw_bytes_sha256=hashlib.sha256(raw).hexdigest(),
        raw_byte_length=len(raw),
        native_content_schema=SPECTRAL_RECORD_CONTENT_SCHEMA,
        native_content_sha256=native_record_content_sha256(record),
    )
    verify_record_admission_binding(record)

    original_filepath = record.filepath
    record.filepath = "/synthetic/changed.asc"
    with pytest.raises(ValueError, match="filepath"):
        verify_record_admission_binding(record)
    record.filepath = original_filepath
    record.intensities[0] = 12.0
    with pytest.raises(ValueError, match="native content"):
        verify_record_admission_binding(record)

    with pytest.raises(ValueError, match="required"):
        verify_record_admission_binding(
            _record(
                "unbound",
                np.asarray([2200.0, 2201.0]),
                np.asarray([10.0, 11.0]),
            )
        )

    valid_hash = "0" * 64
    with pytest.raises(ValueError, match="non-blank"):
        ProducerAdmissionBinding(
            record_id=" ",
            raw_bytes_sha256=valid_hash,
            raw_byte_length=0,
            native_content_schema=SPECTRAL_RECORD_CONTENT_SCHEMA,
            native_content_sha256=valid_hash,
        )
    with pytest.raises(ValueError, match="non-negative"):
        ProducerAdmissionBinding(
            record_id="record",
            raw_bytes_sha256=valid_hash,
            raw_byte_length=True,
            native_content_schema=SPECTRAL_RECORD_CONTENT_SCHEMA,
            native_content_sha256=valid_hash,
        )
    with pytest.raises(ValueError, match="unknown"):
        ProducerAdmissionBinding(
            record_id="record",
            raw_bytes_sha256=valid_hash,
            raw_byte_length=0,
            native_content_schema="spectral-record-content/v0",
            native_content_sha256=valid_hash,
        )


def _endpoint_profile(**discovery_overrides: object):
    base = built_in_acquisition_profile()
    endpoint = BaselineSpec(
        method="endpoint",
        parameters=freeze_json_mapping({}),
        context_pad_cm1=0.0,
        provider="project_endpoint",
        provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    discovery = replace(
        base.discovery,
        baseline=endpoint,
        challengers=BaselineChallengeSpec(
            enabled=False,
            methods=(),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=True,
        ),
        smoothing_window_cm1=None,
        **discovery_overrides,
    )
    return validate_acquisition_profile(
        replace(base, discovery=discovery)
    )


def _arpls_profile(*, challengers: BaselineChallengeSpec, **discovery_overrides: object):
    base = built_in_acquisition_profile()
    return validate_acquisition_profile(
        replace(
            base,
            discovery=replace(
                base.discovery,
                challengers=challengers,
                smoothing_window_cm1=None,
                **discovery_overrides,
            ),
        )
    )


def _gaussian(x: np.ndarray, center: float, sigma: float, height: float = 1.0) -> np.ndarray:
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


class _SyntheticProvider:
    """A deterministic baseline double used only for challenger sensitivity cases."""

    def __init__(self, challenger_trace: np.ndarray | None = None) -> None:
        self.challenger_trace = challenger_trace
        self.calls: list[str] = []

    def estimate(self, x, y, spec, *, cancel_check=None) -> BaselineResult:
        if cancel_check is not None:
            cancel_check()
        self.calls.append(spec.method)
        corrected = (
            np.asarray(self.challenger_trace, dtype=float)
            if spec.method != "arpls" and self.challenger_trace is not None
            else np.asarray(y, dtype=float)
        )
        return BaselineResult(
            x=np.asarray(x, dtype=float),
            baseline=np.asarray(y, dtype=float) - corrected,
            corrected=corrected,
            diagnostics={"method": spec.method},
            converged=True,
            iterations=1,
            termination="synthetic",
        )


def _candidate_by_center(result, center: float):
    return min(result.candidates, key=lambda item: abs(item.center_cm1 - center))


def test_public_api_is_count_independent_and_retains_three_candidates_stably() -> None:
    signature = inspect.signature(discover_peak_candidates)
    assert tuple(signature.parameters) == ("records", "profile", "provider", "cancel_check")
    assert signature.parameters["provider"].default is None
    assert signature.parameters["cancel_check"].kind is inspect.Parameter.KEYWORD_ONLY

    x = np.linspace(2200.0, 2280.0, 801)
    records = [
        _record(
            f"three-{index}",
            x,
            sum(_gaussian(x, center + shift, 0.8) for center in (2212.0, 2240.0, 2268.0)),
        )
        for index, shift in enumerate((0.0, 0.15, -0.15))
    ]
    original = [(record.wavenumbers.copy(), record.intensities.copy()) for record in records]
    profile = _endpoint_profile(minimum_width_cm1=0.1)

    forward = discover_peak_candidates(records, profile, ProjectBaselineProvider())
    reverse = discover_peak_candidates(list(reversed(records)), profile, ProjectBaselineProvider())

    assert len(forward.candidates) == 3
    assert [candidate.candidate_id for candidate in forward.candidates] == [
        candidate.candidate_id for candidate in reverse.candidates
    ]
    assert [candidate.center_cm1 for candidate in forward.candidates] == pytest.approx(
        [candidate.center_cm1 for candidate in reverse.candidates]
    )
    assert forward.record_ids == tuple(sorted(record.filepath for record in records))
    for record, (x_before, y_before) in zip(records, original):
        np.testing.assert_array_equal(record.wavenumbers, x_before)
        np.testing.assert_array_equal(record.intensities, y_before)


def test_explicit_relative_prominence_filter_rejects_repeated_ripples() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    records = []
    for index, shift in enumerate((0.0, 0.1, -0.1, 0.05, -0.05)):
        major = _gaussian(x, 2226.0 + shift, 7.0)
        ripple = np.where(
            x >= 2238.0,
            0.075 * np.sin(2.0 * np.pi * (x - 2238.0) / 7.0),
            0.0,
        )
        records.append(_record(f"single-major-{index}", x, major + ripple))

    result = discover_peak_candidates(
        records,
        _endpoint_profile(minimum_width_cm1=0.5),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    major = result.candidates[0]
    assert major.center_cm1 == pytest.approx(2226.0, abs=0.2)
    assert major.support_fraction == 1.0
    assert any(
        warning.startswith("relative_prominence_filter_applied:")
        for warning in result.warnings
    )


@pytest.mark.parametrize("scales", [(1.0, 1.0, 1.0), (0.01, 2.0, 100.0)])
def test_unanimous_resolved_secondary_survives_relative_filter(scales) -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    records = [
        _record(
            f"secondary-{index}", x,
            scale * (_gaussian(x, 2220.0, 3.0)
                     + _gaussian(x, 2255.0, 3.0, 0.15)),
        )
        for index, scale in enumerate(scales)
    ]
    profile = _endpoint_profile(minimum_width_cm1=0.5)

    result = discover_peak_candidates(records, profile, ProjectBaselineProvider())
    reverse = discover_peak_candidates(list(reversed(records)), profile, ProjectBaselineProvider())

    assert [item.center_cm1 for item in result.candidates] == pytest.approx([2220.0, 2255.0])
    assert result.candidates == reverse.candidates
    assert result.candidates[1].support_record_count == len(records)
    assert result.candidates[1].width_cm1 >= profile.discovery.minimum_separation_cm1
    assert any(warning.startswith("unanimous_resolved_candidate_retained:") for warning in result.warnings)


def test_partial_support_does_not_exempt_weak_resolved_secondary() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    records = [
        _record(
            f"partial-{index}", x,
            _gaussian(x, 2220.0, 3.0)
            + (_gaussian(x, 2255.0, 3.0, 0.15) if index < 2 else 0.0),
        )
        for index in range(3)
    ]

    result = discover_peak_candidates(
        records, _endpoint_profile(minimum_width_cm1=0.5), ProjectBaselineProvider(),
    )

    assert [item.center_cm1 for item in result.candidates] == pytest.approx([2220.0])


def test_single_record_does_not_exempt_weak_resolved_secondary() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    record = _record(
        "singleton-secondary", x,
        _gaussian(x, 2220.0, 3.0) + _gaussian(x, 2255.0, 3.0, 0.15),
    )

    result = discover_peak_candidates(
        [record], _endpoint_profile(minimum_width_cm1=0.5), ProjectBaselineProvider(),
    )

    assert [item.center_cm1 for item in result.candidates] == pytest.approx([2220.0])


def test_broad_overlapping_envelope_is_split_into_supported_overlap_candidates() -> None:
    x = np.linspace(1800.0, 2200.0, 4001)
    records = []
    for index, shift in enumerate((0.0, 0.15, -0.15)):
        y = _gaussian(x, 1993.0 + shift, 12.0) + _gaussian(
            x, 2017.0 + shift, 12.0, 0.8
        )
        records.append(_record(f"overlap-{index}", x, y))

    reference = records[0].intensities
    ordinary_maxima = find_peaks(reference)[0]
    ordinary_maxima = ordinary_maxima[
        (x[ordinary_maxima] > 1900.0) & (x[ordinary_maxima] < 2100.0)
    ]
    assert len(ordinary_maxima) == 1
    _, _, half_height_left_ips, half_height_right_ips = peak_widths(
        reference, ordinary_maxima, rel_height=0.5
    )
    assert (half_height_right_ips[0] - half_height_left_ips[0]) * np.diff(x).mean() > 40.0
    half_height_left = float(np.interp(half_height_left_ips[0], np.arange(x.size), x))
    half_height_right = float(np.interp(half_height_right_ips[0], np.arange(x.size), x))
    curvature = -np.gradient(np.gradient(reference, x), x)
    curvature_maxima = find_peaks(curvature, distance=20, prominence=2e-4)[0]
    curvature_maxima = curvature_maxima[
        (x[curvature_maxima] > 1900.0) & (x[curvature_maxima] < 2100.0)
    ]
    assert [x[index] for index in curvature_maxima] == pytest.approx(
        [1993.0, 2017.0], abs=2.0
    )

    profile = _endpoint_profile(
        minimum_width_cm1=0.5,
        maximum_width_cm1=40.0,
        minimum_relative_prominence=0.1,
        minimum_separation_cm1=5.0,
    )
    result = discover_peak_candidates(records, profile, ProjectBaselineProvider())

    candidates = sorted(result.candidates, key=lambda candidate: candidate.center_cm1)
    assert [candidate.center_cm1 for candidate in candidates] == pytest.approx(
        [1993.0, 2017.0], abs=2.0
    )
    assert all(candidate.support_record_count == 3 for candidate in candidates)
    assert all("suspected_overlap" in candidate.flags for candidate in candidates)
    # Curvature locations remain hypotheses within the measured broad envelope.
    assert all("broad_unresolved" in candidate.flags for candidate in candidates)
    assert all(
        {"broad_unresolved", "suspected_overlap"} <= set(observation.flags)
        for candidate in candidates
        for observation in candidate.observations
    )
    assert all(candidate.width_cm1 < 40.0 for candidate in candidates)
    from sers_core.config import build_analysis_plan_draft, candidate_region_bounds
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

    # Inheriting source-envelope evidence must not enlarge overlap windows.
    without_broad = tuple(replace(
        candidate, flags=tuple(flag for flag in candidate.flags if flag != "broad_unresolved")
    ) for candidate in candidates)
    assert candidate_region_bounds(profile, tuple(candidates), result.search_range_cm1) == (
        candidate_region_bounds(profile, without_broad, result.search_range_cm1)
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered", acquisition_profile=profile, candidates=result,
    )
    assert analysis_plan_from_dict(analysis_plan_to_dict(draft)) == draft
    assert all(
        observation.left_base_cm1 is not None
        and observation.left_base_cm1 < half_height_left
        and observation.right_base_cm1 is not None
        and observation.right_base_cm1 > half_height_right
        for candidate in candidates
        for observation in candidate.observations
    )


@pytest.mark.parametrize("limit_offset, expected_broad", [(None, False), (0, False), (-1, True)])
def test_broad_flag_uses_strict_measured_width_boundary(limit_offset, expected_broad) -> None:
    x = np.linspace(1800.0, 2200.0, 4001)
    record = _record("width-boundary", x, _gaussian(x, 2005.0, 20.0))
    profile = _endpoint_profile(maximum_width_cm1=None)
    uncapped = discover_peak_candidates([record], profile, ProjectBaselineProvider())
    width = uncapped.candidates[0].width_cm1
    limit = None if limit_offset is None else (width if limit_offset == 0 else np.nextafter(width, -np.inf))
    capped = discover_peak_candidates(
        [record], replace(profile, discovery=replace(profile.discovery, maximum_width_cm1=limit)),
        ProjectBaselineProvider(),
    )
    assert len(capped.candidates) == 1
    candidate = capped.candidates[0]
    assert ("broad_unresolved" in candidate.flags) is expected_broad
    assert ("broad_unresolved" in candidate.observations[0].flags) is expected_broad
    assert candidate.candidate_id == uncapped.candidates[0].candidate_id
    assert candidate.width_cm1 == width
    assert candidate.center_cm1 == uncapped.candidates[0].center_cm1


def test_broad_single_gaussian_is_retained_without_an_overlap_split() -> None:
    x = np.linspace(1800.0, 2200.0, 4001)
    y = _gaussian(x, 2005.0, 20.0)
    maxima = find_peaks(y)[0]
    maxima = maxima[(x[maxima] > 1900.0) & (x[maxima] < 2100.0)]
    assert len(maxima) == 1
    assert peak_widths(y, maxima, rel_height=0.5)[0][0] * np.diff(x).mean() > 40.0

    result = discover_peak_candidates(
        [_record("single-broad", x, y)],
        _endpoint_profile(
            minimum_width_cm1=0.5,
            maximum_width_cm1=40.0,
            minimum_relative_prominence=0.1,
            minimum_separation_cm1=5.0,
        ),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.center_cm1 == pytest.approx(2005.0)
    assert candidate.width_cm1 == pytest.approx(2.0 * np.sqrt(2.0 * np.log(2.0)) * 20.0, rel=1e-4)
    assert "broad_unresolved" in candidate.flags
    assert "suspected_overlap" not in candidate.flags
    assert "possible_saturation" not in candidate.flags
    assert candidate.observations[0].width_cm1 == candidate.width_cm1
    assert "broad_unresolved" in candidate.observations[0].flags


@pytest.mark.parametrize("ceiling", [None, 1.0])
def test_broad_saturated_plateau_is_retained_without_curvature_splitting(monkeypatch, ceiling) -> None:
    from sers_core import candidate_discovery

    def unexpected_split(**kwargs):
        pytest.fail("A saturated plateau must not create overlap components.")

    monkeypatch.setattr(candidate_discovery, "_overlap_component_observations", unexpected_split)
    x = np.linspace(1800.0, 2200.0, 4001)
    y = np.minimum(_gaussian(x, 2005.0, 30.0, 2.0), 1.0)
    result = discover_peak_candidates(
        [_record("broad-saturated", x, y, ceiling=ceiling)],
        _endpoint_profile(maximum_width_cm1=40.0),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.width_cm1 > 40.0
    assert {"broad_unresolved", "plateau", "possible_saturation"} <= set(candidate.flags)
    assert "suspected_overlap" not in candidate.flags
    assert candidate.observations[0].plateau_width_cm1 > 40.0


def test_broad_candidate_region_contains_measured_band_and_respects_native_domain() -> None:
    from sers_core.config import build_analysis_plan_draft, candidate_region_bounds
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

    profile = _endpoint_profile(maximum_width_cm1=40.0)
    x = np.linspace(1800.0, 2200.0, 4001)
    result = discover_peak_candidates(
        [_record("broad-region", x, _gaussian(x, 2005.0, 20.0))],
        profile,
        ProjectBaselineProvider(),
    )
    candidate = result.candidates[0]
    bounds = candidate_region_bounds(profile, (candidate,), result.search_range_cm1)
    assert bounds == pytest.approx((
        candidate.center_cm1 - candidate.width_cm1,
        candidate.center_cm1 + candidate.width_cm1,
    ))
    bounded = candidate_region_bounds(profile, (candidate,), (1980.0, 2030.0))
    assert bounded == (1980.0, 2030.0)
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=result,
    )
    assert analysis_plan_from_dict(analysis_plan_to_dict(draft)) == draft


def test_discovery_uses_full_common_record_domain() -> None:
    x = np.linspace(1700.0, 2600.0, 1801)
    records = [
        _record(
            f"full-domain-{index}",
            x,
            _gaussian(x, 1800.0 + shift, 2.0, 0.8)
            + _gaussian(x, 2225.0 + shift, 3.0, 1.0)
            + _gaussian(x, 2500.0 + shift, 2.5, 0.7),
        )
        for index, shift in enumerate((0.0, 0.2, -0.2))
    ]

    result = discover_peak_candidates(
        records,
        _endpoint_profile(minimum_width_cm1=0.5),
        ProjectBaselineProvider(),
    )

    assert result.search_range_cm1 == (1700.0, 2600.0)
    assert [candidate.center_cm1 for candidate in result.candidates] == pytest.approx(
        [1800.0, 2225.0, 2500.0],
        abs=0.3,
    )


def test_discovery_limits_full_domain_to_record_overlap() -> None:
    first_x = np.linspace(1700.0, 2600.0, 1801)
    second_x = np.linspace(1800.0, 2500.0, 1401)
    records = [
        _record(
            "wide-domain",
            first_x,
            _gaussian(first_x, 1750.0, 2.0)
            + _gaussian(first_x, 1900.0, 2.0)
            + _gaussian(first_x, 2450.0, 2.0),
        ),
        _record(
            "narrow-domain",
            second_x,
            _gaussian(second_x, 1900.0, 2.0)
            + _gaussian(second_x, 2450.0, 2.0),
        ),
    ]

    result = discover_peak_candidates(
        records,
        _endpoint_profile(minimum_width_cm1=0.5),
        ProjectBaselineProvider(),
    )

    assert result.search_range_cm1 == (1800.0, 2500.0)
    assert [candidate.center_cm1 for candidate in result.candidates] == pytest.approx(
        [1900.0, 2450.0],
        abs=0.3,
    )


@pytest.mark.parametrize(
    ("x", "expected_width", "irregular"),
    [
        (np.array([2200.0, 2202.0, 2204.0, 2206.0, 2208.0]), 4.0, False),
        (np.array([2200.0, 2201.0, 2203.0, 2206.0, 2210.0]), 5.0, True),
    ],
)
def test_fractional_peak_intersections_use_physical_x_widths(
    x: np.ndarray, expected_width: float, irregular: bool
) -> None:
    result = discover_peak_candidates(
        [_record("width", x, np.array([0.0, 0.5, 1.0, 0.5, 0.0]))],
        _endpoint_profile(
            minimum_prominence_noise_ratio=0.1,
            minimum_separation_cm1=0.1,
            minimum_width_cm1=0.1,
        ),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.width_cm1 == pytest.approx(expected_width)
    assert ("irregular_grid" in candidate.flags) is irregular


def test_spacing_ratio_at_boundary_uses_regular_path_and_above_it_is_flagged() -> None:
    profile = _endpoint_profile(
        minimum_prominence_noise_ratio=0.1,
        minimum_separation_cm1=0.1,
        minimum_width_cm1=0.1,
        maximum_width_cm1=None,
    )
    regular_x = np.array([2200.0, 2220.0, 2241.0, 2262.0, 2283.0])
    irregular_x = np.array([2200.0, 2220.0, 2241.1, 2262.2, 2283.3])

    regular = discover_peak_candidates(
        [_record("regular", regular_x, np.array([0.0, 0.5, 1.0, 0.5, 0.0]))],
        profile,
        ProjectBaselineProvider(maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio),
    )
    irregular = discover_peak_candidates(
        [_record("irregular", irregular_x, np.array([0.0, 0.5, 1.0, 0.5, 0.0]))],
        profile,
        ProjectBaselineProvider(maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio),
    )

    assert "irregular_grid" not in regular.candidates[0].flags
    assert "irregular_grid" in irregular.candidates[0].flags


def test_noise_ratio_boundary_uses_first_difference_mad() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    rng = np.random.default_rng(719)
    y = _gaussian(x, 2240.0, 0.9) + rng.normal(0.0, 0.002, x.size)
    y[[0, -1]] = 0.0
    peak_index = find_peaks(y, distance=20)[0]
    peak_index = peak_index[np.argmax(y[peak_index])]
    prominence = float(peak_prominences(y, [peak_index])[0][0])
    noise = first_difference_mad_sigma(y)
    ratio = min(prominence, float(y[peak_index])) / noise
    record = _record("noise-boundary", x, y)

    accepted = discover_peak_candidates(
        [record],
        _endpoint_profile(
            minimum_prominence_noise_ratio=ratio,
            minimum_separation_cm1=0.5,
            minimum_width_cm1=0.1,
        ),
        ProjectBaselineProvider(),
    )
    rejected = discover_peak_candidates(
        [record],
        _endpoint_profile(
            minimum_prominence_noise_ratio=np.nextafter(ratio, np.inf),
            minimum_separation_cm1=0.5,
            minimum_width_cm1=0.1,
        ),
        ProjectBaselineProvider(),
    )

    assert any(abs(candidate.center_cm1 - 2240.0) < 0.2 for candidate in accepted.candidates)
    assert not any(abs(candidate.center_cm1 - 2240.0) < 0.2 for candidate in rejected.candidates)


def test_clustering_uses_highest_same_record_observation_and_medians() -> None:
    x = np.linspace(2200.0, 2280.0, 1601)
    records = [
        _record("cluster-a", x, _gaussian(x, 2239.8, 0.55, 1.0) + _gaussian(x, 2241.1, 0.35, 0.5)),
        _record("cluster-b", x, _gaussian(x, 2240.3, 0.55, 0.9)),
        _record("cluster-c", x, _gaussian(x, 2240.7, 0.55, 0.8)),
    ]
    result = discover_peak_candidates(
        records,
        _endpoint_profile(minimum_width_cm1=0.1, aggregation_tolerance_cm1=2.5),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.support_record_count == 3
    assert candidate.support_fraction == pytest.approx(1.0)
    assert len(candidate.observations) == 3
    assert candidate.center_cm1 == pytest.approx(
        np.median([observation.center_cm1 for observation in candidate.observations])
    )
    assert candidate.prominence == pytest.approx(
        np.median([observation.prominence for observation in candidate.observations])
    )
    assert candidate.width_cm1 == pytest.approx(
        np.median([observation.width_cm1 for observation in candidate.observations if observation.width_cm1])
    )


def test_support_filter_precedes_compute_guard_and_empty_or_noise_only_is_valid() -> None:
    x = np.linspace(2200.0, 2280.0, 1601)
    shared = sum(_gaussian(x, center, 0.45) for center in (2210.0, 2230.0, 2250.0, 2270.0))
    records = [
        _record("guard-a", x, shared + _gaussian(x, 2217.0, 0.3)),
        _record("guard-b", x, shared + _gaussian(x, 2262.0, 0.3)),
    ]
    guarded = discover_peak_candidates(
        records,
        _endpoint_profile(maximum_candidates=3, minimum_width_cm1=0.1),
        ProjectBaselineProvider(),
    )
    empty = discover_peak_candidates([], _endpoint_profile(), ProjectBaselineProvider())
    noise = discover_peak_candidates(
        [_record("noise", x, np.zeros_like(x))],
        _endpoint_profile(),
        ProjectBaselineProvider(),
    )

    assert len(guarded.candidates) == 3
    assert all(candidate.support_record_count == 2 for candidate in guarded.candidates)
    assert empty.candidates == () and empty.record_ids == ()
    assert noise.candidates == ()


def test_plateau_saturation_and_edge_flags_are_observable() -> None:
    x = np.linspace(2200.0, 2280.0, 161)
    y = np.zeros_like(x)
    y[:4] = [0.0, 0.7, 1.0, 1.0]
    y[4] = 1.0
    result = discover_peak_candidates(
        [_record("saturated-edge", x, y, ceiling=1.0)],
        _endpoint_profile(
            minimum_prominence_noise_ratio=0.1,
            minimum_separation_cm1=0.1,
            minimum_width_cm1=0.1,
            plateau_minimum_samples=3,
        ),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    assert {"plateau", "possible_saturation", "edge"} <= set(result.candidates[0].flags)


def test_invalid_widths_become_unavailable_without_nonpositive_measurements(monkeypatch) -> None:
    import sers_core.candidate_discovery as candidate_discovery

    real_peak_widths = candidate_discovery.peak_widths

    def invalid_widths(*args, **kwargs):
        widths, heights, left_ips, right_ips = real_peak_widths(*args, **kwargs)
        return np.full_like(widths, np.nan), heights, left_ips, right_ips

    monkeypatch.setattr(candidate_discovery, "peak_widths", invalid_widths)
    x = np.linspace(2200.0, 2280.0, 801)
    result = discover_peak_candidates(
        [_record("invalid-width", x, _gaussian(x, 2240.0, 0.8))],
        _endpoint_profile(minimum_width_cm1=0.1),
        ProjectBaselineProvider(),
    )

    assert len(result.candidates) == 1
    assert result.candidates[0].width_cm1 is None
    assert "width_unavailable" in result.candidates[0].flags
    assert result.candidates[0].observations[0].width_cm1 is None


@pytest.mark.parametrize(
    ("challenger_trace", "expected_flag"),
    [
        (_gaussian(np.linspace(2200.0, 2280.0, 801), 2240.0, 0.8) + _gaussian(np.linspace(2200.0, 2280.0, 801), 2260.0, 0.8), "count"),
        (_gaussian(np.linspace(2200.0, 2280.0, 801), 2241.5, 0.8), "center"),
        (_gaussian(np.linspace(2200.0, 2280.0, 801), 2240.0, 1.6), "width"),
    ],
)
def test_arpls_challengers_mark_count_center_and_width_sensitivity(
    challenger_trace: np.ndarray, expected_flag: str
) -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    profile = _arpls_profile(
        challengers=BaselineChallengeSpec(
            enabled=True,
            methods=("iarpls",),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=True,
        ),
        minimum_width_cm1=0.1,
    )
    provider = _SyntheticProvider(challenger_trace)
    result = discover_peak_candidates(
        [_record("primary", x, _gaussian(x, 2240.0, 0.8))], profile, provider
    )

    primary = _candidate_by_center(result, 2240.0)
    assert "baseline_sensitive" in primary.flags, expected_flag
    assert provider.calls.count("arpls") == 1
    assert provider.calls.count("iarpls") == 1


@pytest.mark.parametrize(
    ("invalid_call", "invalid_width"),
    [(1, np.nan), (2, 0.0)],
)
def test_missing_primary_or_invalid_challenger_width_forces_sensitivity(
    monkeypatch, invalid_call: int, invalid_width: float
) -> None:
    import sers_core.candidate_discovery as candidate_discovery

    real_peak_widths = candidate_discovery.peak_widths
    width_calls = 0

    def unavailable_width(*args, **kwargs):
        nonlocal width_calls
        width_calls += 1
        widths, heights, left_ips, right_ips = real_peak_widths(*args, **kwargs)
        if width_calls == invalid_call:
            widths = np.full_like(widths, invalid_width)
        return widths, heights, left_ips, right_ips

    monkeypatch.setattr(candidate_discovery, "peak_widths", unavailable_width)
    x = np.linspace(2200.0, 2280.0, 801)
    profile = _arpls_profile(
        challengers=BaselineChallengeSpec(
            enabled=True,
            methods=("iarpls",),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=True,
        ),
        minimum_width_cm1=0.1,
    )
    result = discover_peak_candidates(
        [_record("missing-width", x, _gaussian(x, 2240.0, 0.8))],
        profile,
        _SyntheticProvider(_gaussian(x, 2240.0, 0.8)),
    )

    candidate = _candidate_by_center(result, 2240.0)
    assert "width_unavailable" in candidate.flags
    assert "baseline_sensitive" in candidate.flags

def test_disabled_challengers_do_not_claim_stability_or_sensitivity_and_provider_is_injected() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    provider = _SyntheticProvider()
    profile = _arpls_profile(
        challengers=BaselineChallengeSpec(
            enabled=False,
            methods=(),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=True,
        ),
        minimum_width_cm1=0.1,
    )

    result = discover_peak_candidates(
        [_record("injected", x, _gaussian(x, 2240.0, 0.8))], profile, provider
    )

    assert provider.calls == ["arpls"]
    assert "baseline_sensitive" not in result.candidates[0].flags
    assert not any("stable" in warning.lower() for warning in result.warnings)


def test_invalid_profile_rejects_before_provider_and_nonfinite_data_never_falls_back() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    provider = _SyntheticProvider()
    invalid_profile = replace(
        _endpoint_profile(),
        discovery=replace(_endpoint_profile().discovery, minimum_width_cm1=float("nan")),
    )

    with pytest.raises(ValueError):
        discover_peak_candidates([_record("valid", x, _gaussian(x, 2240.0, 0.8))], invalid_profile, provider)
    assert provider.calls == []
    with pytest.raises(ValueError):
        discover_peak_candidates(
            [_record("nonfinite", x, np.where(np.arange(x.size) == 200, np.nan, 0.0))],
            _endpoint_profile(),
            ProjectBaselineProvider(),
        )


def test_candidate_detection_is_invariant_to_intensity_units() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    y = _gaussian(x, 2240.0, 0.9) + np.random.default_rng(719).normal(0.0, 0.002, x.size)
    reference = discover_peak_candidates([_record("scale", x, y)], _endpoint_profile())
    assert len(reference.candidates) == 1
    for scale in (1e-9, 1e-20):
        actual = discover_peak_candidates([_record("scale", x, y * scale)], _endpoint_profile())
        assert [(c.candidate_id, c.center_cm1, c.support_record_count) for c in actual.candidates] == [
            (c.candidate_id, c.center_cm1, c.support_record_count) for c in reference.candidates
        ]


def test_discovery_rejects_records_without_a_spectral_domain() -> None:
    with pytest.raises(ValueError):
        discover_peak_candidates(
            [_record("empty", np.array([]), np.array([]))],
            _endpoint_profile(),
        )


def test_cancellation_propagates_before_or_after_provider_boundary() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    record = _record("cancel", x, _gaussian(x, 2240.0, 0.8))
    calls = 0

    def cancel_after_provider_boundary() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CancelledError()

    with pytest.raises(CancelledError):
        discover_peak_candidates(
            [record],
            _endpoint_profile(minimum_width_cm1=0.1),
            ProjectBaselineProvider(),
            cancel_check=cancel_after_provider_boundary,
        )
    assert calls >= 2


@pytest.mark.parametrize('seed', [91, 92, 93])
def test_stochastic_noise_does_not_acquire_false_replicate_support(seed: int) -> None:
    x = np.linspace(1800.0, 2800.0, 1650)
    rng = np.random.default_rng(seed)
    records = [_record(f'noise-{index}', x, rng.normal(0.0, 1.0, x.size))
               for index in range(45)]
    profile = _arpls_profile(challengers=replace(
        built_in_acquisition_profile().discovery.challengers, enabled=False))
    result = discover_peak_candidates(records, profile, _SyntheticProvider())
    assert result.candidates == ()
    assert not any('candidate_limit_applied' in warning for warning in result.warnings)


def test_candidate_evidence_is_invariant_to_independent_record_count_scales() -> None:
    x = np.linspace(2200.0, 2280.0, 801)
    rng = np.random.default_rng(514)
    records = []
    for index in range(12):
        y = _gaussian(x, 2220.0, 1.0) + rng.normal(0.0, 0.001, x.size)
        if index < 4:
            y += _gaussian(x, 2260.0, 1.0, 0.1)
        records.append(_record(f'scale-{index}', x, y))
    scaled = [replace(record, intensities=record.intensities * (100.0 if i < 4 else 1.0))
              for i, record in enumerate(records)]
    profile = _arpls_profile(challengers=replace(
        built_in_acquisition_profile().discovery.challengers, enabled=False))
    before = discover_peak_candidates(records, profile, _SyntheticProvider())
    after = discover_peak_candidates(scaled, profile, _SyntheticProvider())
    assert [c.center_cm1 for c in before.candidates] == pytest.approx([2220.0], abs=0.1)
    assert [c.candidate_id for c in after.candidates] == [c.candidate_id for c in before.candidates]
    assert after.candidates[0].support_record_count == 12


def test_weak_broad_peak_survives_native_noise_height_gate() -> None:
    x = np.linspace(1800.0, 2400.0, 960)
    rng = np.random.default_rng(820)
    records = [
        _record(f'weak-broad-{index}', x,
                _gaussian(x, 2000.0, 3.0, 1.0)
                + _gaussian(x, 2225.0 + shift, 8.0, 0.3)
                + rng.normal(0.0, 0.02, x.size))
        for index, shift in enumerate(np.linspace(-1.0, 1.0, 15))
    ]
    profile = _arpls_profile(challengers=replace(
        built_in_acquisition_profile().discovery.challengers, enabled=False))
    result = discover_peak_candidates(records, profile, _SyntheticProvider())
    broad = _candidate_by_center(result, 2225.0)
    assert broad.center_cm1 == pytest.approx(2225.0, abs=2.0)
    assert broad.width_cm1 > 15.0
    assert broad.support_record_count >= 5


def test_broad_voltage_shift_clusters_merge_without_merging_resolved_neighbors() -> None:
    x = np.linspace(2190.0, 2270.0, 801)
    profile = _endpoint_profile(minimum_width_cm1=0.1)
    shifted = [_record(f'shift-{index}', x, _gaussian(x, center, 4.0))
               for index, center in enumerate(np.linspace(2222.0, 2228.0, 12))]
    merged = discover_peak_candidates(shifted, profile, ProjectBaselineProvider())
    assert len(merged.candidates) == 1
    assert merged.candidates[0].support_record_count == 12
    resolved = [_record(f'resolved-{index}', x,
                        _gaussian(x, 2223.0 + shift, 0.7)
                        + _gaussian(x, 2229.0 + shift, 0.7, 0.8))
                for index, shift in enumerate((-0.1, 0.0, 0.1))]
    separate = discover_peak_candidates(resolved, profile, ProjectBaselineProvider())
    assert [c.center_cm1 for c in separate.candidates] == pytest.approx([2223.0, 2229.0], abs=0.2)
    assert all(c.support_record_count == 3 for c in separate.candidates)


def _tied_candidate(
    candidate_id: str, root: str, width: float | None, offset: float
) -> PeakCandidate:
    """A candidate at the shared tie centre; ``root`` only reaches labels."""
    return PeakCandidate(
        candidate_id=candidate_id,
        center_cm1=2240.0,
        prominence=5.0,
        width_cm1=width,
        support_record_count=2,
        total_record_count=2,
        support_fraction=1.0,
        observations=tuple(
            PeakObservation(
                f"{root}/record-{index}.asc", 400 + index, 2240.0 + offset * (index + 1),
                5.0, width, 2230.0, 2250.0, None,
            )
            for index in range(2)
        ),
    )


def test_peak_candidate_content_key_ignores_paths_and_handles_missing_widths() -> None:
    from sers_core.types import peak_candidate_content_key

    here = _tied_candidate("peak-1", "C:/data/run", 4.0, -0.2)
    moved = _tied_candidate("peak-9", "E:/moved elsewhere/renamed run", 4.0, -0.2)
    assert peak_candidate_content_key(here) == peak_candidate_content_key(moved)

    unavailable = replace(
        here,
        width_cm1=None,
        observations=tuple(replace(item, width_cm1=None) for item in here.observations),
    )
    keys = [
        peak_candidate_content_key(item)
        for item in (
            here,
            unavailable,
            replace(here, observations=()),
            replace(unavailable, observations=()),
            _tied_candidate("peak-5", "C:/data/run", 8.0, 0.2),
        )
    ]
    assert len(set(keys)) == len(keys)
    assert sorted(keys) == sorted(reversed(keys))

    def leaves(value: object) -> list[object]:
        return [leaf for item in value for leaf in leaves(item)] if isinstance(value, tuple) else [value]

    assert all(isinstance(leaf, (int, float)) for key in keys for leaf in leaves(key))


def test_equal_centre_challenger_match_ignores_candidate_ids() -> None:
    from sers_core.candidate_discovery import _apply_challenger_evidence

    profile = _arpls_profile(
        challengers=BaselineChallengeSpec(
            enabled=True,
            methods=("iarpls",),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=False,
        ),
    )
    primary = (_tied_candidate("primary", "C:/data/run", 4.0, 0.0),)
    outcomes = []
    for matching_id, wide_id in (("challenger-1", "challenger-9"), ("challenger-9", "challenger-1")):
        challenger = (
            _tied_candidate(matching_id, "C:/data/run", 4.0, -0.2),
            _tied_candidate(wide_id, "C:/data/run", 12.0, 0.2),
        )
        warnings: list[str] = []
        flagged = _apply_challenger_evidence(primary, challenger, "iarpls", profile, warnings)
        outcomes.append(([item.flags for item in flagged], warnings))
    assert outcomes[0] == outcomes[1]


def test_equal_centre_region_members_follow_content_not_candidate_ids() -> None:
    from sers_core.config import group_candidates_for_regions
    from sers_core.pipeline import _suggest_staged_regions

    profile = built_in_acquisition_profile()
    search_range = profile.region_search.search_range_cm1
    orders = []
    for root, narrow_id, broad_id in (
        ("C:/data/run", "peak-1a", "peak-9b"),
        ("E:/moved/run", "peak-9a", "peak-1b"),
    ):
        narrow = _tied_candidate(narrow_id, root, 4.0, -0.2)
        broad = _tied_candidate(broad_id, root, 8.0, 0.2)
        content = {narrow_id: "narrow", broad_id: "broad"}
        groups = group_candidates_for_regions(profile, (broad, narrow), search_range)
        regions = _suggest_staged_regions(
            profile, CandidateSet(search_range, (broad, narrow), profile.discovery, ()),
        )
        orders.append((
            [[content[item] for item in group] for group in groups],
            [[content[item] for item in region.candidate_ids] for region in regions],
        ))
    assert orders[0] == orders[1]
    assert orders[0][0] == orders[0][1] and len(orders[0][0]) == 1


def test_candidate_filter_applies_before_relative_prominence_and_candidate_limit() -> None:
    x = np.linspace(1000.0, 2300.0, 2601)
    y = (
        _gaussian(x, 1100.0, 3.0, 10.0)
        + _gaussian(x, 1200.0, 3.0, 9.0)
        + _gaussian(x, 2220.0, 3.0, 1.0)
        + _gaussian(x, 2255.0, 3.0, 0.5)
    )
    single_record = _record("window-order-single", x, y)
    multi_records = [_record(f"window-order-{i}", x, y) for i in range(2)]

    base = _endpoint_profile(
        minimum_width_cm1=0.5,
        minimum_relative_prominence=0.25,
        maximum_candidates=2,
    )
    filtered_profile = validate_acquisition_profile(
        replace(
            base,
            region_search=replace(base.region_search, candidate_filter_cm1=(2200.0, 2280.0)),
        )
    )

    single_result = discover_peak_candidates(
        [single_record], filtered_profile, ProjectBaselineProvider(),
    )
    multi_result = discover_peak_candidates(
        multi_records, filtered_profile, ProjectBaselineProvider(),
    )

    assert [item.center_cm1 for item in single_result.candidates] == pytest.approx([2220.0, 2255.0])
    assert [item.center_cm1 for item in multi_result.candidates] == pytest.approx([2220.0, 2255.0])
    assert any(
        warning == "candidate_filter_applied:lower=2200:upper=2280:retained=2:discovered=4"
        for warning in multi_result.warnings
    )
