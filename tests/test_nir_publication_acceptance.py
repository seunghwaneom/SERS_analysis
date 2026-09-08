from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from nir_publication_quantification_checks import verify_full_quantification

LAUNCHER = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"


def _spectrum(*, center: float, timestamp: str, headers: tuple[str, ...] = ()) -> bytes:
    x = np.linspace(2200.0, 2280.0, 161)
    y = 30.0 + 0.02 * (x - 2200.0) + 140.0 * np.exp(
        -0.5 * ((x - center) / 2.4) ** 2
    )
    rows = [f"Date and Time: {timestamp}", *headers]
    rows.extend(f"{x_value:.3f} {y_value:.9f}" for x_value, y_value in zip(x, y, strict=True))
    return ("\n".join(rows) + "\n").encode()


def _write_fixture(root: Path) -> dict[str, str]:
    first = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTA1"
    repeated = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTA2"
    other_spot = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTB1"
    later = root / "Experiment One" / "2024 01 03" / "4AB" / "acid" / "SPOTA1"
    sig_only = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTC1"
    settings = root / "Experiment One" / "2024 01 02" / "4AB" / "acid" / "SPOTA3"
    second = root / "Experiment Two" / "2024 01 03" / "CPA" / "base" / "SPOTA2"
    for directory in (first, repeated, other_spot, later, sig_only, settings, second):
        directory.mkdir(parents=True)
    timestamp = "Thu Sep 12 14:10:11.123 2024"
    shared = _spectrum(center=2240.0, timestamp=timestamp)
    files = {
        first / "4AB 785nm 0V.asc": shared,
        first / "4AB 785nm OCV.asc": _spectrum(center=2240.3, timestamp=timestamp),
        first / "4AB 785nm reference.asc": _spectrum(center=2239.7, timestamp=timestamp),
        first / "4AB 785nm 0V.sif": b"SIF fixture bytes\x00\x01",
        first / "4AB 785nm 0V_sig.ASC": b"2200 1\n2280 1\n",
        first / "operator notes.txt": b"fixture auxiliary\n",
        first / "unsupported.bin": b"unsupported fixture\n",
        repeated / "4AB 785nm -0.1V.asc": _spectrum(center=2239.8, timestamp=timestamp),
        repeated / "4AB 785nm +0.1V.asc": _spectrum(center=2240.2, timestamp=timestamp),
        other_spot / "4AB 785nm -0.1V.asc": _spectrum(center=2241.0, timestamp=timestamp),
        other_spot / "4AB 785nm +0.1V.asc": _spectrum(center=2241.4, timestamp=timestamp),
        later / "4AB 785nm 0V.asc": shared,
        later / "4AB 785nm +0.1V.asc": _spectrum(center=2240.4, timestamp=timestamp),
        sig_only / "4AB 785nm -0.2V_sig.ASC": _spectrum(center=2242.0, timestamp=timestamp),
        sig_only / "4AB 785nm -0.2V.sif": b"sig-only paired SIF\x00",
        settings / "4AB 785nm 10s 2acc 5mW x20 grating600 -0.1V.asc": _spectrum(
            center=2240.0,
            timestamp=timestamp,
            headers=("Exposure Time: 10 s", "Accumulations: 2", "Laser Power: 5 mW", "Objective: x20", "Grating: 600"),
        ),
        settings / "4AB 785nm 10s 2acc 5mW x20 grating600 +0.1V.asc": _spectrum(
            center=2240.2,
            timestamp=timestamp,
            headers=("Exposure Time: 10 s", "Accumulations: 2", "Laser Power: 5 mW", "Objective: x20", "Grating: 600"),
        ),
        settings / "4AB 785nm 20s 2acc 5mW x20 grating600 -0.1V.asc": _spectrum(
            center=2240.1,
            timestamp=timestamp,
            headers=("Exposure Time: 20 s", "Accumulations: 2", "Laser Power: 5 mW", "Objective: x20", "Grating: 600"),
        ),
        settings / "4AB 785nm 20s 2acc 5mW x20 grating600 +0.1V.asc": _spectrum(
            center=2240.3,
            timestamp=timestamp,
            headers=("Exposure Time: 20 s", "Accumulations: 2", "Laser Power: 5 mW", "Objective: x20", "Grating: 600"),
        ),
        second / "CPA 785nm 0V.asc": shared,
        second / "CPA 785nm OCV.asc": _spectrum(center=2244.2, timestamp=timestamp),
        second / "CPA 785nm reference.asc": _spectrum(center=2243.8, timestamp=timestamp),
        second / "malformed 0.2V.asc": b"2200 nan\n2201 inf\n",
    }
    for path, content in files.items():
        path.write_bytes(content)
    return {
        path.relative_to(root).as_posix(): sha256(content).hexdigest()
        for path, content in files.items()
    }


def test_diagnostics_cli_accounts_for_archive_and_runs_original_fits(tmp_path: Path) -> None:
    # Given: a heterogeneous archive with alternative representations and distinct scans.
    archive = tmp_path / "archive"
    output = tmp_path / "publication"
    before = _write_fixture(archive)

    # When: diagnosis is invoked through the existing launcher.
    completed = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            "--analysis-type", "nir",
            "--base-dir", str(archive),
            "--publication-phase", "diagnose",
            "--publication-output", str(output),
            "--speed-profile", "fast",
            "--baseline-method", "endpoint",
            "--normalization", "none",
            "--no-despike",
            "--io-workers", "1",
            "--plot-scope", "none",
            "--matplotlib-backend", "Agg",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    # Then: all files and admitted records reconcile, with real current-method evidence.
    assert completed.returncode == 0, completed.stderr
    payload = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    assert payload["phase"] == "diagnose"
    assert payload["method"] == "ORIGINAL"
    assert payload["inventory"]["denominator"]["total_files"] == len(before)
    assert sum(payload["inventory"]["counts_by_classification"].values()) == len(before)
    inventory_by_path = {item["path"]: item for item in payload["inventory"]["files"]}
    primary_path = "Experiment One/2024 01 02/4AB/acid/SPOTA1/4AB 785nm 0V.asc"
    assert inventory_by_path[primary_path]["classification"] == "analysis_asc"
    paired_sif = "Experiment One/2024 01 02/4AB/acid/SPOTA1/4AB 785nm 0V.sif"
    alternate_asc = "Experiment One/2024 01 02/4AB/acid/SPOTA1/4AB 785nm 0V_sig.ASC"
    assert set(inventory_by_path[primary_path]["linked_paths"]) == {paired_sif, alternate_asc}
    assert set(inventory_by_path[paired_sif]["linked_paths"]) == {primary_path, alternate_asc}
    assert set(inventory_by_path[alternate_asc]["linked_paths"]) == {primary_path, paired_sif}
    assert inventory_by_path[
        "Experiment One/2024 01 02/4AB/acid/SPOTA1/unsupported.bin"
    ]["classification"] == "unsupported_file"
    sig_source = "Experiment One/2024 01 02/4AB/acid/SPOTC1/4AB 785nm -0.2V_sig.ASC"
    sig_sif = "Experiment One/2024 01 02/4AB/acid/SPOTC1/4AB 785nm -0.2V.sif"
    assert inventory_by_path[sig_source]["classification"] == "analysis_asc"
    assert inventory_by_path[sig_source]["linked_paths"] == [sig_sif]
    assert inventory_by_path[sig_sif]["linked_paths"] == [sig_source]
    assert payload["records"]["denominator"] == {
        "analysis_sources": 18,
        "loaded": 17,
        "malformed": 1,
        "accounted": 18,
    }
    states = [record["diagnostic_state"] for record in payload["records"]["items"]]
    assert states.count("malformed") == 1
    fitted = [record for record in payload["records"]["items"] if record["diagnostic_state"] == "fit_evidence"]
    assert len(fitted) == 17
    assert all(record["candidates"] and record["fits"] for record in fitted)
    assert all(
        any(fit["success"] and fit["components"] and fit["rmse"] is not None for fit in record["fits"])
        for record in fitted
    )
    assert {record["identity"]["potential_kind"] for record in fitted} >= {
        "unknown", "applied", "ocv",
    }
    zero = next(record for record in fitted if record["identity"]["potential_kind"] == "applied")
    assert zero["identity"]["potential_value_v"] == 0.0
    same_acquisition_spot_a = [
        record for record in fitted
        if record["identity"]["experiment"] == "Experiment One"
        and record["identity"]["condition"].endswith("2024 01 02/4AB/acid")
        and record["identity"]["physical_spot"] == "A"
    ]
    assert {record["identity"]["repeated_scan"] for record in same_acquisition_spot_a} == {"1", "2", "3"}
    scan_cohorts = {
        record["identity"]["repeated_scan"]: record["cohort_id"]
        for record in same_acquisition_spot_a
    }
    assert scan_cohorts["1"] != scan_cohorts["2"]
    same_date_spot_b = next(
        record for record in fitted
        if record["identity"]["experiment"] == "Experiment One"
        and record["identity"]["condition"].endswith("2024 01 02/4AB/acid")
        and record["identity"]["physical_spot"] == "B"
    )
    assert same_date_spot_b["cohort_id"] not in set(scan_cohorts.values())
    cross_date_a1 = next(
        record for record in fitted
        if record["identity"]["experiment"] == "Experiment One"
        and record["identity"]["condition"].endswith("2024 01 03/4AB/acid")
        and record["identity"]["physical_spot"] == "A"
        and record["identity"]["repeated_scan"] == "1"
    )
    assert cross_date_a1["cohort_id"] != scan_cohorts["1"]
    setting_records = [
        record for record in same_acquisition_spot_a
        if record["identity"]["repeated_scan"] == "3"
    ]
    assert {record["identity"]["acquisition_settings"]["exposure_time"] for record in setting_records} == {"10 s", "20 s"}
    assert all(record["identity"]["acquisition_settings"]["accumulation_count"] == 2 for record in setting_records)
    assert all(record["identity"]["acquisition_settings"]["laser_power"] == "5 mW" for record in setting_records)
    assert len({record["cohort_id"] for record in setting_records}) == 2
    assert len({record["cohort_id"] for record in fitted}) == 8
    shared_copy_group = next(
        group for group in payload["inventory"]["content_copy_groups"]
        if primary_path in group["paths"]
    )
    assert "Experiment One/2024 01 03/4AB/acid/SPOTA1/4AB 785nm 0V.asc" in shared_copy_group["paths"]
    assert shared_copy_group["merge_policy"] == "evidence_only_no_identity_merge"
    assert before == {
        path.relative_to(archive).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in archive.rglob("*")
        if path.is_file()
    }
    assert payload["provenance"]["random_seed"] == 0
    assert payload["provenance"]["numerical_source_sha256_before"] == payload["provenance"]["numerical_source_sha256_after"]
    assert payload["provenance"]["numerical_sources_unchanged"] is True
    primary_record = next(record for record in fitted if record["path"] == primary_path)
    primary_fit = next(fit for fit in primary_record["fits"] if fit["success"])
    primary_component = min(primary_fit["components"], key=lambda item: abs(item["center_cm1"] - 2240.0))
    assert abs(primary_component["center_cm1"] - 2240.0) < 0.05
    assert abs(primary_component["sigma_cm1"] - 2.4) < 0.05
    successful_fit = next(fit for record in fitted for fit in record["fits"] if fit["success"])
    assert successful_fit["covariance"]
    assert successful_fit["arrays"]["raw_wavenumbers_cm1"]
    assert successful_fit["arrays"]["raw_intensities"]
    assert successful_fit["arrays"]["corrected_intensities"]
    assert successful_fit["arrays"]["fitted_intensities"]
    assert successful_fit["arrays"]["baseline"]
    assert successful_fit["arrays"]["noise_sigma"]
    assert successful_fit["baseline_provenance"]
    assert successful_fit["profile_provenance"]["profile_sha256"]
    assert payload["provenance"]["source_tree_sha256"]
    assert payload["provenance"]["configuration_sha256"]
    assert payload["provenance"]["runtime"]


def test_quantification_cli_processes_complete_frozen_archive() -> None:
    # Given the sealed archive/protocol/corpus, when the real CLI quantifies it,
    # then every frozen numerical criterion and publication-row rule must pass.
    verify_full_quantification(LAUNCHER)
