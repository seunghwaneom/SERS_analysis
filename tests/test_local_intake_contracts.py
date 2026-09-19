from concurrent.futures import CancelledError
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core import io
from sers_core.config import AnalysisConfig, built_in_acquisition_profile
from sers_core.session_workflow import SessionWorkflow
from sers_core.nir_publication_conditions import parse_acquisition_settings
from sers_core import nir_publication_diagnostics as diagnostics
from sers_core.nir_publication_identity import acquisition_identity, identity_projection
from sers_core.nir_publication_original import CohortEvidence, RecordEvidence
from sers_core.run_spec import (
    NIRRunInputs,
    NIRRunSpec,
    RunSpecValidationError,
    build_run_spec,
    nir_run_spec_to_analysis_config,
)
from sers_core.types import SpectralRecord


def _write(path: Path, *, header: str = "", loss: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(2200.0, 2280.0, 161)
    y = 30.0 + 120.0 * np.exp(-0.5 * ((x - 2240.0) / 2.4) ** 2)
    rows = [header, *(f"{a:.3f} {b:.9f}" for a, b in zip(x, y, strict=True))]
    if loss:
        rows[2:2] = ["2200.1 broken", "2200.2", "2200.3 nan", "inf 12"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("loss", [False, True])
def test_successful_intake_preserves_exact_row_counts_and_native_arrays(tmp_path: Path, loss: bool) -> None:
    path = _write(tmp_path / "sample 0V.asc")
    pristine = io.load_spectral_record(str(path))
    _write(path, loss=loss)
    record = io.load_spectral_record(str(path))
    assert record.metadata["asc_parse"] == {
        "data_rows": 165 if loss else 161,
        "valid_points": 161,
        "malformed_rows": 2 if loss else 0,
        "non_finite_rows": 2 if loss else 0,
    }
    np.testing.assert_array_equal(record.wavenumbers, pristine.wavenumbers)
    np.testing.assert_array_equal(record.intensities, pristine.intensities)


def test_shared_loss_warning_has_complete_bounded_structured_previews(tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"sample-{index} 0V.asc", loss=True) for index in range(5)]
    records = [io.load_spectral_record(str(path)) for path in reversed(paths)]
    warnings = io.partial_parse_warnings(records)
    assert len(warnings) == 4
    assert json.loads(warnings[0].split(": ", 1)[1]) == {
        "affected_records": 5, "shown_records": 3, "omitted_records": 2,
    }
    rows = [json.loads(warning.split(": ", 1)[1]) for warning in warnings[1:]]
    assert [row["filepath"] for row in rows] == sorted(str(path) for path in paths)[:3]
    for row in rows:
        assert {key: row[key] for key in ("data_rows", "valid_points", "malformed_rows", "non_finite_rows")} == {
            "data_rows": 165, "valid_points": 161, "malformed_rows": 2, "non_finite_rows": 2,
        }


def test_shared_loss_warning_omits_clean_and_legacy_records(tmp_path: Path) -> None:
    record = io.load_spectral_record(str(_write(tmp_path / "clean.asc")))
    legacy = replace(record, metadata={})
    assert io.partial_parse_warnings((record, legacy)) == ()


@pytest.mark.parametrize("source_is_file", [False, True])
def test_real_workflow_intake_receives_shared_loss_evidence(tmp_path: Path, source_is_file: bool) -> None:
    path = _write(tmp_path / "sample 0V.asc", loss=True)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(path if source_is_file else tmp_path), 2200.0, 2280.0, baseline="endpoint")
        workflow.discover()
        expected = io.partial_parse_warnings(workflow.records)
        assert expected
        assert workflow.admission_warnings[:len(expected)] == expected
        assert len(workflow.records) == 1
    finally:
        workflow.close()


@pytest.mark.parametrize("raw", ["2.5", "unavailable", "", "NaN", "2.0000001"])
def test_invalid_preferred_accumulation_is_typed_missing_without_filename_fallback(tmp_path: Path, raw: str) -> None:
    header = f"Number of Accumulations: {raw}"
    path = _write(tmp_path / "sample 5sx10 0V.asc", header=header)
    settings = parse_acquisition_settings(path)
    assert settings.accumulation_count is None
    assert "accumulation_count" in settings.missing_fields
    assert "accumulation_count" in settings.conflicting_fields
    evidence = [item for item in settings.evidence if item.field == "accumulation_count"]
    assert [(item.source, item.raw) for item in evidence] == [
        ("filename", "5sx10"), ("asc_header", header.strip()),
    ]
    assert evidence[0].value == 10
    assert evidence[1].value == raw


@pytest.mark.parametrize("raw", ["10", "10.0"])
def test_integral_accumulation_projection_is_preserved(tmp_path: Path, raw: str) -> None:
    path = _write(tmp_path / "sample 5sx10 0V.asc", header=f"Accumulations: {raw}")
    settings = parse_acquisition_settings(path)
    assert settings.accumulation_count == 10
    assert "accumulation_count" not in settings.missing_fields
    assert "accumulation_count" not in settings.conflicting_fields


def _diagnosis_fixture(tmp_path: Path) -> tuple[Path, list[Path]]:
    root = tmp_path / "archive"
    paths = [_write(root / "SPOTA1" / f"sample 5sx10 {value}V.asc") for value in (0, 1, 2)]
    return root, paths


def _no_candidate_evidence(records: list[SpectralRecord], _config: AnalysisConfig, **_kwargs: object) -> CohortEvidence:
    return CohortEvidence(tuple(RecordEvidence(record.filepath, "no_candidate", None, (), ()) for record in records), ())


def test_diagnosis_typed_missing_header_retains_every_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, paths = _diagnosis_fixture(tmp_path)
    _write(paths[0], header="Accumulations: 2.5")
    monkeypatch.setattr(diagnostics, "diagnose_original_cohort", _no_candidate_evidence)
    result = diagnostics.run_publication_diagnosis(root, tmp_path / "output", _config(root))
    payload = json.loads(result.output_path.read_text(encoding="utf-8"))
    assert payload["records"]["denominator"] == {"analysis_sources": 3, "loaded": 3, "malformed": 0, "accounted": 3}
    row = next(row for row in payload["records"]["items"] if row["path"] == paths[0].relative_to(root).as_posix())
    settings = row["identity"]["acquisition_settings"]
    assert settings["accumulation_count"] is None
    assert "accumulation_count" in settings["missing_fields"]


@pytest.mark.parametrize("stage", ["source_load", "identity"])
def test_diagnosis_isolates_load_and_real_identity_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    root, paths = _diagnosis_fixture(tmp_path)
    before_hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}
    siblings = {path.relative_to(root).as_posix(): identity_projection(acquisition_identity(root, io.load_spectral_record(str(path)))) for path in paths[1:]}
    real_load = diagnostics.load_spectral_record

    def load_with_one_fault(filepath: str) -> SpectralRecord:
        if Path(filepath) == paths[0] and stage == "source_load":
            raise OSError("fixture unreadable source")
        record = real_load(filepath)
        if Path(filepath) == paths[0]:
            record.metadata["publication_metadata"] = {"observed_potential_v": 9.0}
        return record

    attempted: list[str] = []

    def record_cohort(records: list[SpectralRecord], config: AnalysisConfig, **kwargs: object) -> CohortEvidence:
        attempted.extend(record.filepath for record in records)
        return _no_candidate_evidence(records, config, **kwargs)

    monkeypatch.setattr(diagnostics, "load_spectral_record", load_with_one_fault)
    monkeypatch.setattr(diagnostics, "diagnose_original_cohort", record_cohort)
    result = diagnostics.run_publication_diagnosis(root, tmp_path / "output", _config(root))
    payload = json.loads(result.output_path.read_text(encoding="utf-8"))
    assert payload["records"]["denominator"] == {"analysis_sources": 3, "loaded": 2, "malformed": 1, "accounted": 3}
    rows = payload["records"]["items"]
    assert len({row["path"] for row in rows}) == len(paths)
    failed = [row for row in rows if row["diagnostic_state"] == "malformed"]
    assert len(failed) == 1
    assert failed[0]["reason"].startswith(f"{stage}_failed:")
    assert ("OSError:fixture unreadable source" if stage == "source_load" else "ValueError:explicit observed_potential_v conflicts") in failed[0]["reason"]
    assert failed[0]["cohort_id"] is None and failed[0]["identity"] is None
    assert set(attempted) == {str(path) for path in paths[1:]}
    assert {row["path"]: row["identity"] for row in rows if row["identity"] is not None} == siblings
    assert {str(path): sha256(path.read_bytes()).hexdigest() for path in paths} == before_hashes


def test_diagnosis_does_not_swallow_cancellation_or_unexpected_numerical_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _diagnosis_fixture(tmp_path)

    def fail(*_args: object, **_kwargs: object) -> CohortEvidence:
        raise KeyError("unexpected numerical failure")

    monkeypatch.setattr(diagnostics, "diagnose_original_cohort", fail)
    with pytest.raises(KeyError, match="unexpected numerical failure"):
        diagnostics.run_publication_diagnosis(root, tmp_path / "output", _config(root))

    def cancel_load(_path: str) -> SpectralRecord:
        raise CancelledError()

    monkeypatch.setattr(diagnostics, "load_spectral_record", cancel_load)
    with pytest.raises(CancelledError):
        diagnostics.run_publication_diagnosis(root, tmp_path / "cancelled", _config(root))
    assert not (tmp_path / "output" / "diagnostic.json").exists()
    assert not (tmp_path / "cancelled" / "diagnostic.json").exists()


def _spec(paths: tuple[str, ...]) -> NIRRunSpec:
    profile = built_in_acquisition_profile()
    result = build_run_spec("nir", NIRRunInputs(paths, profile.profile_id, profile))
    assert isinstance(result, NIRRunSpec)
    return result


def _config(root: Path) -> AnalysisConfig:
    return nir_run_spec_to_analysis_config(_spec((str(root),)))


def test_multisource_translation_requires_an_explicit_execution_base() -> None:
    spec = _spec(("C:/data/first", "C:/data/second"))
    with pytest.raises(RunSpecValidationError) as raised:
        nir_run_spec_to_analysis_config(spec)
    assert list(raised.value.field_errors) == ["source_paths"]
    assert "2" in str(raised.value)
    assert spec.source_paths == ("C:/data/first", "C:/data/second")
    assert nir_run_spec_to_analysis_config(spec, base_dir="C:/explicit").base_dir == "C:/explicit"


def test_single_source_translation_and_case_insensitive_dedupe_stay_valid() -> None:
    spec = _spec((" C:/data/first ", "c:/DATA/FIRST"))
    assert spec.source_paths == ("C:/data/first",)
    assert nir_run_spec_to_analysis_config(spec).base_dir == "C:/data/first"
    with pytest.raises(RunSpecValidationError):
        _spec(())
