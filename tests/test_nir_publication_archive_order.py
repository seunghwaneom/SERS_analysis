from __future__ import annotations

from pathlib import Path

from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.io import load_spectral_record
from sers_core.nir_publication_archive_cohorts import prepare_archive_cohorts
from sers_core.nir_publication_archive_evidence import ArchiveEvidence
from sers_core.nir_publication_corpus_types import FrozenCorpusProtocol
from sers_core.nir_publication_identity import acquisition_identity, cohort_id, identity_projection
from sers_core.nir_publication_original import _candidate_projection
from sers_core.nir_publication_types import JsonObject
from nir_publication_archive_fixture import _write_spectrum


def test_archive_aligns_records_and_identities_with_discovery_order(tmp_path: Path) -> None:
    # Given: frozen display order differs from deterministic discovery ID order.
    prefix = "PhCN 633nm 100mW 50Xlense 100um grating2 2sx60 cell 2200"
    first = tmp_path / "experiment" / "SPOTA1" / f"{prefix} 0_1V.asc"
    second = first.with_name(f"{prefix} 0V.asc")
    _write_spectrum(first, 701.0)
    second.write_bytes(first.read_bytes())
    records = tuple(load_spectral_record(str(path)) for path in (first, second))
    identities = tuple(acquisition_identity(tmp_path, record) for record in records)
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir=str(tmp_path), acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        despike_enabled=False, spectrum_normalization="none",
    )
    from sers_core.candidate_discovery import discover_peak_candidates
    candidates = discover_peak_candidates(list(records), profile)
    assert candidates.record_ids != tuple(record.filepath for record in records)
    group_id = cohort_id(identities[0])
    assert group_id == cohort_id(identities[1])
    rows: tuple[JsonObject, ...] = tuple(
        {
            "path": identity.archive_relative_path,
            "cohort_id": group_id,
            "identity": identity_projection(identity),
            "candidates": [_candidate_projection(candidate, record.filepath) for candidate in candidates.candidates],
            "fits": [],
            "diagnostic_state": "fit_evidence",
            "reason": None,
        }
        for record, identity in zip(records, identities, strict=True)
    )
    evidence = ArchiveEvidence(
        "a" * 64, FrozenCorpusProtocol({}, "b" * 64, ()), "c" * 64,
        "d" * 64, config, rows,
        ({"cohort_id": group_id, "record_paths": [identity.archive_relative_path for identity in identities], "warnings": list(candidates.warnings)},),
    )

    # When: exact frozen evidence is reconstructed for fitting.
    prepared = prepare_archive_cohorts(tmp_path, evidence)

    # Then: values retain their source identities in the discovery's fitting order.
    assert prepared.requests
    for request in prepared.requests:
        assert tuple(record.filepath for record in request.records) == candidates.record_ids
        assert tuple(identity.archive_relative_path for identity in request.identities) == tuple(
            Path(record_id).relative_to(tmp_path).as_posix() for record_id in candidates.record_ids
        )
