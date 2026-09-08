from __future__ import annotations

from pathlib import Path

from sers_core.io import load_spectral_data
from sers_core.nir_publication_identity import (
    AcquisitionIdentity,
    acquisition_identity,
    cohort_id,
    identity_projection,
)


def _write_asc(path: Path, *, headers: tuple[str, ...] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join((*headers, "2200 1", "2201 2", "2202 1")) + "\n",
        encoding="utf-8",
    )


def _identities(root: Path) -> dict[str, AcquisitionIdentity]:
    admission = load_spectral_data(str(root), max_workers=1).require_complete()
    return {
        Path(record.filepath).name: acquisition_identity(root, record)
        for record in admission.records
    }


def test_settings_are_projected_and_separate_same_folder_exposure_cohorts(tmp_path: Path) -> None:
    # Given: spectra loaded by the production reader with explicit filename and ASC-header settings.
    root = tmp_path / "archive"
    folder = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTA3"
    common_headers = (
        "Number of Accumulations: 2",
        "Laser Power: 5 mW",
        "Objective: x20",
        "Grating: 600",
        "Input Side Slit Width (um): 100",
    )
    for exposure in (10, 20):
        _write_asc(
            folder / f"4AB 785nm {exposure}s 2acc 5mW x20 grating600 100um -0.1V.asc",
            headers=(f"Exposure Time: {exposure} s", *common_headers),
        )
        _write_asc(
            folder / f"4AB 785nm {exposure}s 2acc 5mW x20 grating600 100um +0.1V.asc",
            headers=(f"Exposure Time: {exposure} s", *common_headers),
        )

    # When: publication identities and cohorts are produced.
    identities = _identities(root)
    projections = [identity_projection(identity) for identity in identities.values()]

    # Then: machine-readable settings retain source evidence and prevent mixed exposures.
    settings = [projection["acquisition_settings"] for projection in projections]
    assert {item["exposure_time"] for item in settings} == {"10 s", "20 s"}
    assert {item["accumulation_count"] for item in settings} == {2}
    assert {item["laser_power"] for item in settings} == {"5 mW"}
    assert {item["objective"] for item in settings} == {"x20"}
    assert {item["grating"] for item in settings} == {"600"}
    assert {item["laser_wavelength"] for item in settings} == {"785 nm"}
    assert {item["slit_width"] for item in settings} == {"100 um"}
    assert all(item["conflicting_fields"] == [] for item in settings)
    assert all(
        {evidence["source"] for evidence in item["evidence"]} >= {"filename", "asc_header"}
        for item in settings
    )
    by_exposure = {
        item["exposure_time"]: cohort_id(identity)
        for identity, item in zip(identities.values(), settings, strict=True)
    }
    assert len(set(by_exposure.values())) == 2


def test_settings_report_conflicting_and_missing_evidence_without_invention(tmp_path: Path) -> None:
    # Given: one loaded record whose filename and header disagree, and one with no explicit settings.
    root = tmp_path / "archive"
    folder = root / "Experiment" / "2024 02 03" / "SPOTA1"
    _write_asc(
        folder / "sample 633nm 10s -0.1V.asc",
        headers=("Exposure Time (secs): 20",),
    )
    _write_asc(folder / "sample +0.1V.asc")

    # When: identities are projected.
    projections = {
        name: identity_projection(identity)
        for name, identity in _identities(root).items()
    }

    # Then: disagreement and absent fields remain explicit rather than being calibrated or guessed.
    conflict = projections["sample 633nm 10s -0.1V.asc"]["acquisition_settings"]
    missing = projections["sample +0.1V.asc"]["acquisition_settings"]
    assert conflict["exposure_time"] == "20 s"
    assert conflict["conflicting_fields"] == ["exposure_time"]
    assert "laser_power" in conflict["missing_fields"]
    assert missing["laser_wavelength"] is None
    assert "laser_wavelength" in missing["missing_fields"]


def test_compact_archive_filename_retains_distinct_condition_evidence(tmp_path: Path) -> None:
    # Given: a production-shaped compact filename with settings and a reference window.
    root = tmp_path / "archive"
    path = root / "20250212" / "Ag" / "SPOT B1" / (
        "AgPhCN EG 633nm 5mW 50Xlense 100um grating2 5sx10 cell "
        "2200_2 -0_10V_sig.asc"
    )
    _write_asc(
        path,
        headers=(
            "Exposure Time (secs): 5",
            "Number of Accumulations: 10",
            "Wavelength (nm): 736.015",
            "Grating Groove Density (l/mm): 1199.84",
            "Input Side Slit Width (um): 100",
        ),
    )

    # When: the loaded record is projected into publication identity.
    projection = identity_projection(next(iter(_identities(root).values())))
    settings = projection["acquisition_settings"]

    # Then: filename conditions are parsed while spectrograph and window claims stay distinct.
    assert settings["exposure_time"] == "5 s"
    assert settings["accumulation_count"] == 10
    assert settings["laser_power"] == "5 mW"
    assert settings["objective"] == "x50"
    assert settings["grating"] == "2"
    assert settings["laser_wavelength"] == "633 nm"
    assert settings["slit_width"] == "100 um"
    evidence = {(item["field"], item["value"]) for item in settings["evidence"]}
    assert ("reference_window", "2200_2") in evidence
    assert ("spectrograph_wavelength", "736.015 nm") in evidence
    assert ("grating_groove_density", "1199.84 l/mm") in evidence


def test_filename_replicates_do_not_consume_scan_or_reference_digits(tmp_path: Path) -> None:
    # Given: immediate/spaced voltage repeats, a reference-window suffix, and a folder scan digit.
    root = tmp_path / "archive"
    folder = root / "Experiment" / "2024 02 03" / "SPOTA2"
    for filename in (
        "sample 2200 0_10V2.asc",
        "sample 2200 0_10V 2_sig.asc",
        "sample 2200_2 -0_10V_sig.asc",
    ):
        _write_asc(folder / filename)

    # When: identities are derived from production-loaded records.
    identities = _identities(root)

    # Then: only digits attached to the voltage token are filename replicates.
    assert identities["sample 2200 0_10V2.asc"].filename_replicate == 2
    assert identities["sample 2200 0_10V 2_sig.asc"].filename_replicate == 2
    reference = identities["sample 2200_2 -0_10V_sig.asc"]
    assert reference.filename_replicate == 0
    assert reference.repeated_scan == "2"


def test_unknown_spots_do_not_pool_unrelated_filename_groups(tmp_path: Path) -> None:
    # Given: two voltage series with the same parsed molecule in one non-SPOT folder.
    root = tmp_path / "archive"
    folder = root / "Experiment" / "2024 02 03" / "unlabelled"
    for run in ("runAlpha", "runBeta"):
        for voltage in ("-0.1V", "+0.1V"):
            _write_asc(folder / f"sample 785nm {run} {voltage}.asc")

    # When: unknown physical spots/scans are partitioned.
    identities = _identities(root)
    alpha = [cohort_id(identity) for name, identity in identities.items() if "runAlpha" in name]
    beta = [cohort_id(identity) for name, identity in identities.items() if "runBeta" in name]

    # Then: each voltage series stays together, but unrelated source groups do not collapse as Unknown.
    assert {identity.physical_spot for identity in identities.values()} == {"Unknown"}
    assert {identity.repeated_scan for identity in identities.values()} == {"Unknown"}
    assert len(set(alpha)) == 1
    assert len(set(beta)) == 1
    assert alpha[0] != beta[0]


def test_known_spot_with_unknown_scan_does_not_pool_unrelated_groups(tmp_path: Path) -> None:
    # Given: two source series in a physical-spot folder with no explicit scan number.
    root = tmp_path / "archive"
    folder = root / "Experiment" / "20240203" / "SPOTA"
    for run in ("runAlpha", "runBeta"):
        for voltage in ("-0.1V", "+0.1V"):
            _write_asc(folder / f"sample 785nm {run} {voltage}.asc")

    # When: cohorts are derived with the scan identity unresolved.
    identities = _identities(root)
    alpha = {cohort_id(identity) for name, identity in identities.items() if "runAlpha" in name}
    beta = {cohort_id(identity) for name, identity in identities.items() if "runBeta" in name}

    # Then: Unknown scan does not become the sole reason unrelated source groups pool.
    assert {identity.physical_spot for identity in identities.values()} == {"A"}
    assert {identity.repeated_scan for identity in identities.values()} == {"Unknown"}
    assert len(alpha) == 1
    assert len(beta) == 1
    assert alpha.isdisjoint(beta)


def test_spot_scan_date_experiment_and_potential_states_remain_distinct(tmp_path: Path) -> None:
    # Given: A1/A2 scans, another date/experiment, and unknown/applied-zero/OCV potentials.
    root = tmp_path / "archive"
    fixtures = (
        "Experiment One/20240102/SPOTA1/sample 0V.asc",
        "Experiment One/20240102/SPOTA1/sample OCV.asc",
        "Experiment One/20240102/SPOTA1/sample reference.asc",
        "Experiment One/20240102/SPOTA2/sample +0.1V.asc",
        "Experiment One/20240103/SPOTA1/sample +0.1V.asc",
        "Experiment Two/20240102/SPOTA1/sample +0.1V.asc",
    )
    for relative in fixtures:
        _write_asc(root / relative)

    # When: publication identities are built.
    admission = load_spectral_data(str(root), max_workers=1).require_complete()
    identities = [acquisition_identity(root, record) for record in admission.records]

    # Then: A is the physical spot, scans stay distinct, and path/potential semantics survive.
    first_date = [
        identity
        for identity in identities
        if identity.date == "20240102" and identity.experiment == "Experiment One"
    ]
    assert {identity.physical_spot for identity in first_date} == {"A"}
    assert {identity.repeated_scan for identity in first_date} == {"1", "2"}
    assert {identity.potential_kind for identity in first_date} == {"applied", "ocv", "unknown"}
    zero = next(identity for identity in first_date if identity.potential_value_v == 0.0)
    assert zero.potential_kind == "applied"
    scan_one = next(identity for identity in first_date if identity.repeated_scan == "1")
    scan_two = next(identity for identity in first_date if identity.repeated_scan == "2")
    cross_date = next(identity for identity in identities if identity.date == "20240103")
    cross_experiment = next(identity for identity in identities if identity.experiment == "Experiment Two")
    assert len({cohort_id(scan_one), cohort_id(scan_two), cohort_id(cross_date), cohort_id(cross_experiment)}) == 4
