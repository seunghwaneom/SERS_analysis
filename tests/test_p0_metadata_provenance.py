"""P0 AC-3: metadata provenance — SPOT×potential matrix shows each target's
metadata with its source, leaves unconfirmed fields unconfirmed, and never
infers or auto-confirms a value.

Covers:
- metal_group_path extracted from directory path is marked unconfirmed
- reference_electrode is None by default (never guessed from filename)
- field_sources dict tracks the origin of each provenance-tracked field
- unconfirmed_fields list is populated for metal_group_path and reference_electrode
- No field is auto-confirmed during load or any downstream pipeline step
- Field-level provenance persists through AdmissionResult / load_spectral_data
- A 5×7 batch (35 targets) all carry identical provenance structure
- workspace_ux._metadata_note surfaces unconfirmed field names in the ledger note
- No unsupported electrode-reference conversion (reference_electrode stays None)
- Metal groups are kept separate and never compared across types
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sers_core.io import load_spectral_data, load_spectral_record

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)

assert len(_SPOTS) == 5
assert len(_VOLTAGES) == 7

_REQUIRED_UNCONFIRMED = {"metal_group_path", "reference_electrode"}
_REQUIRED_FIELD_SOURCES = {"metal_group_path", "reference_electrode"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nonuniform_x() -> np.ndarray:
    base = np.linspace(1900.0, 2300.0, 80)
    base[1::2] += 1.3
    return base


def _asc_content(spot: str, voltage: float) -> str:
    x = _nonuniform_x()
    offset = (ord(spot) - ord("A")) * 5.0 + voltage * 10.0
    y = 200.0 + offset + 80.0 * np.exp(-0.5 * ((x - 2100.0) / 4.0) ** 2)
    header = (
        f"Date and Time:   Mon Jan 06 12:00:00 2026\n"
        f"Accumulations: 5\n"
        f"Exposure Time: 10\n"
    )
    rows = "\n".join(f"{xi:.4f} {yi:.6f}" for xi, yi in zip(x, y, strict=True))
    return header + rows + "\n"


def _voltage_token(v: float) -> str:
    if v == 0.0:
        return "0.0V"
    return f"{v:+.1f}V".replace("+", "").replace("-", "-")


def _build_5x7_tree(root: Path) -> list[Path]:
    date_dir = root / "2026-01-15"
    paths: list[Path] = []
    for spot in _SPOTS:
        spot_dir = date_dir / f"SPOT{spot}"
        spot_dir.mkdir(parents=True, exist_ok=True)
        for voltage in _VOLTAGES:
            token = _voltage_token(voltage)
            name = f"sample_SPOT{spot}_{token}.asc"
            p = spot_dir / name
            p.write_text(_asc_content(spot, voltage), encoding="utf-8")
            paths.append(p)
    return paths


def _build_5x7_tree_with_metal(root: Path, metal: str) -> list[Path]:
    """Build tree under root/{metal}/date/SPOT{X}/... so metal is in the path."""
    metal_dir = root / metal
    date_dir = metal_dir / "2026-01-15"
    paths: list[Path] = []
    for spot in _SPOTS:
        spot_dir = date_dir / f"SPOT{spot}"
        spot_dir.mkdir(parents=True, exist_ok=True)
        for voltage in _VOLTAGES:
            token = _voltage_token(voltage)
            name = f"sample_SPOT{spot}_{token}.asc"
            p = spot_dir / name
            p.write_text(_asc_content(spot, voltage), encoding="utf-8")
            paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Tests: provenance fields present on single-file load
# ---------------------------------------------------------------------------


def test_metal_from_au_path_extracted_but_unconfirmed(tmp_path: Path) -> None:
    """metal_group_path is extracted from a gold directory but stays unconfirmed."""
    metal_dir = tmp_path / "Au"
    spot_dir = metal_dir / "SPOTA"
    spot_dir.mkdir(parents=True)
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert record.metadata["metal_group_path"] == "Au"
    assert "metal_group_path" in record.metadata["unconfirmed_fields"], (
        "metal_group_path extracted from path must remain unconfirmed"
    )


def test_metal_unknown_when_no_metal_dir_still_unconfirmed(tmp_path: Path) -> None:
    """When no metal directory is found, metal_group_path='Unknown' but still unconfirmed."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert record.metadata["metal_group_path"] == "Unknown"
    assert "metal_group_path" in record.metadata["unconfirmed_fields"], (
        "Unknown metal must still be listed as unconfirmed"
    )


def test_reference_electrode_none_by_default(tmp_path: Path) -> None:
    """reference_electrode must be None — never inferred from the filename."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert record.metadata["reference_electrode"] is None, (
        "reference_electrode must not be guessed; it must remain None"
    )


def test_reference_electrode_in_unconfirmed_fields(tmp_path: Path) -> None:
    """reference_electrode is listed in unconfirmed_fields regardless of path."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert "reference_electrode" in record.metadata["unconfirmed_fields"], (
        "reference_electrode must always be listed as unconfirmed"
    )


def test_field_sources_tracks_metal_as_directory_path(tmp_path: Path) -> None:
    """field_sources['metal_group_path'] must be 'directory_path'."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    sources = record.metadata.get("field_sources", {})
    assert sources.get("metal_group_path") == "directory_path", (
        "metal_group_path must declare its source as 'directory_path'"
    )


def test_field_sources_tracks_reference_electrode_as_none(tmp_path: Path) -> None:
    """field_sources['reference_electrode'] must be 'none' (never auto-detected)."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    sources = record.metadata.get("field_sources", {})
    assert sources.get("reference_electrode") == "none", (
        "reference_electrode source must be 'none' — it is never detected automatically"
    )


def test_required_provenance_fields_present(tmp_path: Path) -> None:
    """unconfirmed_fields and field_sources must both be present after load."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert "unconfirmed_fields" in record.metadata, (
        "unconfirmed_fields must be present in metadata after load"
    )
    assert "field_sources" in record.metadata, (
        "field_sources must be present in metadata after load"
    )
    assert isinstance(record.metadata["unconfirmed_fields"], list)
    assert isinstance(record.metadata["field_sources"], dict)


def test_all_required_fields_in_unconfirmed(tmp_path: Path) -> None:
    """Both metal_group_path and reference_electrode appear in unconfirmed_fields."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    actual = set(record.metadata["unconfirmed_fields"])
    missing = _REQUIRED_UNCONFIRMED - actual
    assert not missing, (
        f"These fields must always be unconfirmed: {missing}; "
        f"got: {actual}"
    )


def test_all_required_fields_in_field_sources(tmp_path: Path) -> None:
    """field_sources must contain entries for metal_group_path and reference_electrode."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    sources = record.metadata.get("field_sources", {})
    missing = _REQUIRED_FIELD_SOURCES - set(sources)
    assert not missing, (
        f"field_sources must include these keys: {missing}; got: {set(sources)}"
    )


# ---------------------------------------------------------------------------
# Tests: no auto-confirmation or inference
# ---------------------------------------------------------------------------


def test_reference_electrode_not_inferred_from_electrode_filename_pattern(
    tmp_path: Path,
) -> None:
    """Even a filename hinting at an electrode must not set reference_electrode."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    # Filename with "SCE" (standard calomel electrode) pattern
    asc = spot_dir / "sample_SCE_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert record.metadata["reference_electrode"] is None, (
        "reference_electrode must not be inferred from filename even if an electrode "
        "acronym appears; explicit user confirmation is always required"
    )
    assert "reference_electrode" in record.metadata["unconfirmed_fields"]


def test_unconfirmed_fields_not_mutated_after_load(tmp_path: Path) -> None:
    """Loading does not reduce or clear unconfirmed_fields."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))
    before = list(record.metadata["unconfirmed_fields"])

    # Simulate downstream read (no mutation allowed)
    _ = record.metadata["unconfirmed_fields"]

    assert record.metadata["unconfirmed_fields"] == before, (
        "unconfirmed_fields must not be mutated after the initial load"
    )


def test_metal_and_reference_electrode_unconfirmed_even_with_au_path(
    tmp_path: Path,
) -> None:
    """Au in the directory path still means both fields remain unconfirmed."""
    au_dir = tmp_path / "Au"
    spot_dir = au_dir / "SPOTA"
    spot_dir.mkdir(parents=True)
    asc = spot_dir / "sample_-0.4V.asc"
    asc.write_text(_asc_content("A", -0.4), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert record.metadata["metal_group_path"] == "Au"
    assert "metal_group_path" in record.metadata["unconfirmed_fields"], (
        "Directory-path 'Au' must not auto-confirm metal_group_path"
    )
    assert record.metadata["reference_electrode"] is None
    assert "reference_electrode" in record.metadata["unconfirmed_fields"]


# ---------------------------------------------------------------------------
# Tests: provenance persists through batch admission
# ---------------------------------------------------------------------------


def test_batch_35_targets_all_carry_unconfirmed_fields(tmp_path: Path) -> None:
    """Every admitted target in a 5×7 batch must carry unconfirmed_fields."""
    _build_5x7_tree(tmp_path)
    result = load_spectral_data(str(tmp_path))

    assert len(result.loaded) == 35
    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        assert "unconfirmed_fields" in rec.metadata, (
            f"{entry.filepath}: unconfirmed_fields missing after batch admission"
        )
        assert "field_sources" in rec.metadata, (
            f"{entry.filepath}: field_sources missing after batch admission"
        )
        actual = set(rec.metadata["unconfirmed_fields"])
        missing = _REQUIRED_UNCONFIRMED - actual
        assert not missing, (
            f"{entry.filepath}: required unconfirmed fields missing: {missing}"
        )


def test_batch_35_targets_reference_electrode_all_none(tmp_path: Path) -> None:
    """Every admitted target in a 5×7 batch must have reference_electrode=None."""
    _build_5x7_tree(tmp_path)
    result = load_spectral_data(str(tmp_path))

    assert len(result.loaded) == 35
    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        assert rec.metadata.get("reference_electrode") is None, (
            f"{entry.filepath}: reference_electrode must be None for all batch targets"
        )


def test_batch_with_metal_path_all_unconfirmed(tmp_path: Path) -> None:
    """Even when all 35 targets share an Au directory, metal stays unconfirmed."""
    _build_5x7_tree_with_metal(tmp_path, "Au")
    result = load_spectral_data(str(tmp_path))

    assert len(result.loaded) == 35
    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        assert rec.metadata.get("metal_group_path") == "Au"
        assert "metal_group_path" in rec.metadata.get("unconfirmed_fields", []), (
            f"{entry.filepath}: metal_group_path from Au dir must still be unconfirmed"
        )


# ---------------------------------------------------------------------------
# Tests: workspace_ux._metadata_note surfaces unconfirmed state
# ---------------------------------------------------------------------------


def test_metadata_note_includes_unconfirmed_field_names(tmp_path: Path) -> None:
    """_metadata_note in workspace_ux must name the unconfirmed fields."""
    from sers_core.workspace_ux import _metadata_note

    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))
    note = _metadata_note(record)

    assert "unconfirmed" in note.lower(), (
        "_metadata_note must mention 'unconfirmed' when fields are unconfirmed"
    )
    assert "metal_group_path" in note or "reference_electrode" in note, (
        "_metadata_note must name at least one unconfirmed field"
    )


def test_metadata_note_with_no_unconfirmed_fields(tmp_path: Path) -> None:
    """_metadata_note must not crash when unconfirmed_fields is absent or empty."""
    from sers_core.workspace_ux import _metadata_note

    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")

    record = load_spectral_record(str(asc))

    # Simulate a record without the provenance fields (legacy or partial load)
    record.metadata.pop("unconfirmed_fields", None)
    note = _metadata_note(record)
    assert isinstance(note, str)


# ---------------------------------------------------------------------------
# Tests: no unsupported electrode-reference conversion or metal comparison
# ---------------------------------------------------------------------------


def test_reference_electrode_stays_none_not_converted(tmp_path: Path) -> None:
    """reference_electrode must not be converted to any value by any code path."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    # Accessing the field must not trigger any conversion
    value = record.metadata.get("reference_electrode")
    assert value is None, (
        "reference_electrode must stay None; converting to a default reference "
        "is forbidden without explicit user confirmation"
    )


def test_metal_groups_kept_separate_not_pooled(tmp_path: Path) -> None:
    """workspace_ux.metal_groups keeps Au and Ag separate; never pools them."""
    from sers_core.workspace_ux import metal_groups

    au_dir = tmp_path / "Au" / "SPOTA"
    ag_dir = tmp_path / "Ag" / "SPOTB"
    au_dir.mkdir(parents=True)
    ag_dir.mkdir(parents=True)

    au_asc = au_dir / "sample_-0.2V.asc"
    ag_asc = ag_dir / "sample_-0.3V.asc"
    au_asc.write_text(_asc_content("A", -0.2), encoding="utf-8")
    ag_asc.write_text(_asc_content("B", -0.3), encoding="utf-8")

    au_record = load_spectral_record(str(au_asc))
    ag_record = load_spectral_record(str(ag_asc))

    groups = metal_groups([au_record, ag_record])

    metals = {g["metal"] for g in groups}
    assert "Au" in metals, "Au records must form their own group"
    assert "Ag" in metals, "Ag records must form their own group"
    assert len(groups) == 2, (
        f"Au and Ag must never be pooled into a single group; got {groups}"
    )


def test_field_sources_immutable_across_records(tmp_path: Path) -> None:
    """Two records must not share a mutable field_sources dict."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc1 = spot_dir / "sample_-0.2V.asc"
    asc2 = spot_dir / "sample_-0.3V.asc"
    asc1.write_text(_asc_content("A", -0.2), encoding="utf-8")
    asc2.write_text(_asc_content("A", -0.3), encoding="utf-8")

    r1 = load_spectral_record(str(asc1))
    r2 = load_spectral_record(str(asc2))

    # Mutating one record's field_sources must not affect the other
    r1.metadata["field_sources"]["metal_group_path"] = "mutated"
    assert r2.metadata["field_sources"]["metal_group_path"] == "directory_path", (
        "field_sources dicts must not be shared across records"
    )


# ---------------------------------------------------------------------------
# Tests: SessionWorkflow integration
# ---------------------------------------------------------------------------


def test_session_workflow_records_carry_provenance(tmp_path: Path) -> None:
    """SessionWorkflow.load_native_records must surface unconfirmed_fields on all records."""
    from sers_core.io import AdmissionResult
    from sers_core.session_workflow import SessionWorkflow

    _build_5x7_tree(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path), 2000.0, 2300.0, baseline="endpoint")
        admission = workflow.load_native_records()
        assert isinstance(admission, AdmissionResult)
        assert len(admission.loaded) == 35
        for entry in admission.loaded:
            rec = entry.record
            assert rec is not None
            assert set(rec.metadata.get("unconfirmed_fields", [])) >= _REQUIRED_UNCONFIRMED, (
                f"{entry.filepath}: SessionWorkflow must preserve unconfirmed_fields"
            )
            assert rec.metadata.get("reference_electrode") is None, (
                f"{entry.filepath}: SessionWorkflow must not auto-confirm reference_electrode"
            )
    finally:
        workflow.close()
