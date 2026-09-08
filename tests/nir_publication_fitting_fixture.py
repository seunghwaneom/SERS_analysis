from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    built_in_acquisition_profile,
    validate_acquisition_profile,
)
from sers_core.models import pseudo_voigt
from sers_core.nir_publication_conditions import AcquisitionSettings
if TYPE_CHECKING:
    from sers_core.nir_publication_fitting import PublicationRegionFitRequest
from sers_core.nir_publication_identity import AcquisitionIdentity
from sers_core.nir_publication_quantity_types import PublicationQuantities
from sers_core.types import (
    BaselineChallengeSpec,
    CandidateSet,
    FitResult,
    ModelAssessment,
    PeakCandidate,
    PeakObservation,
    SelectedRegion,
    SpectralRecord,
)


def build_fitting_request() -> PublicationRegionFitRequest:
    from sers_core.nir_publication_fitting import PublicationRegionFitRequest

    # Given: one truth-free SpectralRecord with two supplied peak candidates.
    x = np.linspace(2200.0, 2280.0, 201)
    baseline = 30.0 + 0.015 * (x - 2200.0)
    signal = (
        pseudo_voigt(x, 100.0, 2230.0, 2.2, 0.35)
        + pseudo_voigt(x, 75.0, 2250.0, 2.6, 0.55)
    )
    y = baseline + signal + 0.08 * np.sin(np.arange(x.size))
    filepath = "/synthetic/cohort/SPOTA1/record.asc"
    record = SpectralRecord(
        filepath=filepath,
        datetime=None,
        voltage=0.0,
        suffix=0,
        spot_folder="SPOTA1",
        spot_letter="A",
        wavenumbers=x,
        intensities=y,
        metadata={"intensity_units": "counts"},
    )
    identity = AcquisitionIdentity(
        archive_relative_path="cohort/SPOTA1/record.asc",
        experiment="synthetic",
        acquisition="cohort/SPOTA1",
        condition="cohort",
        molecule="fixture",
        date="2026-09-07",
        physical_spot="A",
        repeated_scan="1",
        filename_replicate=0,
        potential_kind="applied",
        potential_value_v=0.0,
        potential_label="0 V",
        spectral_domain_cm1=(2200.0, 2280.0, x.size),
        acquisition_settings=AcquisitionSettings(
            exposure_time="1 s",
            accumulation_count=1,
            laser_power="10 mW",
            objective="x50",
            grating="1200",
            laser_wavelength="785 nm",
            slit_width="100 um",
            evidence=(),
            conflicting_fields=(),
            missing_fields=(),
        ),
    )
    profile = built_in_acquisition_profile()
    profile = validate_acquisition_profile(
        replace(
            profile,
            discovery=replace(
                profile.discovery,
                challengers=BaselineChallengeSpec(
                    enabled=True,
                    methods=("iarpls",),
                    center_drift_cm1=1.0,
                    width_relative_drift=0.25,
                    count_mismatch_is_sensitive=True,
                ),
            ),
        )
    )
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        fit_attempts=2,
        fit_maxfev=2500,
        assessment_fit_tolerance=1e-8,
        despike_enabled=False,
        spectrum_normalization="none",
        verbose=False,
    )
    observations = (
        PeakObservation(
            record_id=filepath,
            sample_index=75,
            center_cm1=2230.0,
            prominence=100.0,
            width_cm1=5.2,
            left_base_cm1=2222.0,
            right_base_cm1=2238.0,
            plateau_width_cm1=None,
        ),
        PeakObservation(
            record_id=filepath,
            sample_index=125,
            center_cm1=2250.0,
            prominence=75.0,
            width_cm1=6.1,
            left_base_cm1=2242.0,
            right_base_cm1=2258.0,
            plateau_width_cm1=None,
        ),
    )
    candidates = CandidateSet(
        search_range_cm1=(2200.0, 2280.0),
        candidates=(
            PeakCandidate(
                candidate_id="candidate-0",
                center_cm1=2230.0,
                prominence=100.0,
                width_cm1=5.2,
                support_record_count=1,
                total_record_count=1,
                support_fraction=1.0,
                observations=(observations[0],),
            ),
            PeakCandidate(
                candidate_id="candidate-1",
                center_cm1=2250.0,
                prominence=75.0,
                width_cm1=6.1,
                support_record_count=1,
                total_record_count=1,
                support_fraction=1.0,
                observations=(observations[1],),
            ),
        ),
        config=profile.discovery,
        record_ids=(filepath,),
    )
    region = SelectedRegion(
        region_id="region-doublet",
        bounds_cm1=(2215.0, 2265.0),
        candidate_ids=("candidate-0", "candidate-1"),
        selection_origin="automatic",
        rationale="Supplied two-peak fixture.",
    )
    request = PublicationRegionFitRequest(
        cohort_id="cohort-fixture",
        records=(record,),
        identities=(identity,),
        region=region,
        candidates=candidates,
        config=config,
    )

    return request
