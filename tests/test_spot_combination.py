from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sers_core.types import SpectralRecord


def spot_records() -> list[SpectralRecord]:
    return [SpectralRecord(
        str(Path("C:/fixture/common") / f"{spot}_{voltage}.asc"), None,
        voltage, 0, "common", spot, np.array([0., 1., 2.]),
        np.array([1., 2., 3.]) + offset,
        {"is_voltage_applied": True, "voltage_kind": "applied", "sha256": "a" * 64},
    ) for voltage in (-1., 0., 1.) for spot, offset in (("A", 0), ("B", 3))]


def test_sum_and_mean_preserve_native_samples() -> None:
    # Given
    import importlib.util
    assert importlib.util.find_spec("sers_core.spot_combination") is not None, "spot combination API is missing"
    from sers_core import spot_combination as core
    records = spot_records()
    snapshot = deepcopy(records)
    ids = tuple(sorted({core.spot_record_id(r) for r in records}))
    # When
    summed = core.combine_spot_records(records, ids)
    averaged = core.combine_spot_records(records, ids, mode="mean")
    permuted = core.combine_spot_records(records[::-1], ids[::-1])
    # Then
    assert len(summed) == 3
    for total, mean, other in zip(summed, averaged, permuted, strict=True):
        np.testing.assert_array_equal(total.wavenumbers, [0, 1, 2])
        np.testing.assert_array_equal(total.intensities, [5, 7, 9])
        np.testing.assert_array_equal(mean.intensities, [2.5, 3.5, 4.5])
        assert total.spot_letter == "SUM[A+B]"
        assert mean.spot_letter == "MEAN[A+B]"
        assert total.filepath == other.filepath
        assert total.metadata == other.metadata
        assert all(not np.shares_memory(total.intensities, r.intensities) for r in records)
    for original, saved in zip(records, snapshot, strict=True):
        np.testing.assert_array_equal(original.intensities, saved.intensities)
        assert original.metadata == saved.metadata


def test_interpolation_uses_overlap_without_extrapolation() -> None:
    # Given
    from sers_core import spot_combination as core
    records = spot_records()[:2]
    records[0] = replace(records[0], intensities=np.array([0., 2., 4.]))
    records[1] = replace(records[1], wavenumbers=np.array([.5, 1.5, 2.5]), intensities=np.array([10., 30., 50.]))
    # When
    result, = core.combine_spot_records(records, [core.spot_record_id(r) for r in records])
    # Then
    np.testing.assert_array_equal(result.wavenumbers, [.5, 1., 1.5, 2.])
    np.testing.assert_array_equal(result.intensities, [11, 22, 33, 44])


@pytest.mark.parametrize("problem", ["duplicate", "missing", "parent", "unknown", "nested", "disjoint", "grid", "mode"])
def test_rejects_ambiguous_cohorts(problem: str) -> None:
    # Given
    from sers_core import spot_combination as core
    records = spot_records()
    ids = sorted({core.spot_record_id(r) for r in records})
    mode = "sum"
    if problem == "duplicate":
        records.append(replace(records[0], filepath=records[0].filepath + "repeat"))
    if problem == "missing":
        records.pop()
    if problem == "parent":
        records[0] = replace(records[0], filepath="C:/other/A.asc")
        ids.append(core.spot_record_id(records[0]))
    if problem == "unknown":
        ids.append("missing")
    if problem == "nested":
        records[0].metadata["spot_combination"] = {}
    if problem == "disjoint":
        records[0] = replace(records[0], wavenumbers=np.array([10., 11., 12.]))
    if problem == "grid":
        records[0] = replace(records[0], wavenumbers=np.array([0., 0., 1.]))
    if problem == "mode":
        mode = "median"
    # When / Then
    with pytest.raises(ValueError):
        core.combine_spot_records(records, ids, mode=mode)


def test_applied_zero_ocv_and_unknown_remain_separate() -> None:
    # Given
    from sers_core import spot_combination as core
    records = [replace(r, voltage=0., filepath=r.filepath + kind,
                       metadata={"voltage_kind": kind, "is_voltage_applied": kind == "applied"})
               for kind in ("applied", "ocv", "none") for r in spot_records()[:2]]
    # When
    combined = core.combine_spot_records(records, sorted({core.spot_record_id(r) for r in records}))
    # Then
    assert len(combined) == 3
    assert {r.metadata["voltage_kind"] for r in combined} == {"applied", "ocv", "none"}
    assert {
        (r.metadata["voltage_kind"], r.metadata["voltage_label"], r.metadata["voltage_type"])
        for r in combined
    } == {
        ("applied", "0.00V", "V"),
        ("ocv", "OCV", "OCV"),
        ("none", "unknown", "unknown"),
    }


def test_rejects_ambiguous_contributor_before_grouping() -> None:
    from sers_core import spot_combination as core
    records = spot_records()[:2]
    records[0].metadata.update(
        voltage_kind="none",
        voltage_label="ambiguous",
        voltage_type="ambiguous",
        is_voltage_applied=False,
        potential_tokens=["OCV", "0_10V"],
    )

    with pytest.raises(ValueError, match="Ambiguous potential"):
        _ = core.combine_spot_records(records, [core.spot_record_id(record) for record in records])


def test_rejects_same_physical_path_under_two_spot_names() -> None:
    # Given
    from sers_core import spot_combination as core
    records = spot_records()[:2]
    records[1] = replace(records[1], filepath=records[0].filepath)
    # When / Then
    with pytest.raises(ValueError, match="path"):
        core.combine_spot_records(records, [core.spot_record_id(r) for r in records])


def test_source_attestation_uses_physical_bytes_when_available(tmp_path: Path) -> None:
    # Given
    from hashlib import sha256
    from sers_core import spot_combination as core
    path = tmp_path / "source.asc"
    path.write_bytes(b"physical source bytes")
    source = replace(spot_records()[0], filepath=str(path),
                     wavenumbers=np.array([2., 1., 0.]), intensities=np.array([3., 2., 1.]))
    # When
    combined, = core.combine_spot_records([source], [core.spot_record_id(source)])
    # Then
    member, = combined.metadata["spot_combination"]["members"]
    assert member["sha256"] == sha256(b"physical source bytes").hexdigest()
    np.testing.assert_array_equal(combined.wavenumbers, [0, 1, 2])
    np.testing.assert_array_equal(combined.intensities, [1, 2, 3])


def test_rejects_conflicting_acquisition_metadata() -> None:
    # Given
    from sers_core import spot_combination as core
    records = spot_records()[:2]
    records[0].metadata["sam_compound"] = "compound-a"
    records[1].metadata["sam_compound"] = "compound-b"
    # When / Then
    with pytest.raises(ValueError, match="metadata"):
        core.combine_spot_records(records, [core.spot_record_id(r) for r in records])


def test_spec_roundtrips_json_and_is_immutable() -> None:
    import json
    from dataclasses import FrozenInstanceError
    from sers_core import spot_combination as core

    records = spot_records()
    spec = core.build_spot_combination_spec(records, sorted({core.spot_record_id(r) for r in records}))
    assert core.SpotCombinationSpec.model_validate(json.loads(json.dumps(spec.model_dump(mode="json")))) == spec
    assert core.SpotCombinationSpec.model_validate(spec) == spec
    with pytest.raises(FrozenInstanceError):
        spec.mode = "mean"


@pytest.mark.parametrize("changes", [
    {"schema_version": True}, {"schema_version": 2}, {"schema_version": 1.0},
    {"mode": "median"}, {"spot_ids": []}, {"spot_ids": "A"},
    {"spot_ids": ["A", "A"]}, {"spot_ids": [1]}, {"spot_ids": [""]},
    {"source_sha256": "A" * 64}, {"source_sha256": "a" * 64 + "\n"},
    {"unexpected": 1},
])
def test_spec_rejects_invalid_boundary_fields(changes) -> None:
    from sers_core.spot_combination import SpotCombinationSpec

    payload = {"spot_ids": ["A"], "source_sha256": "a" * 64, **changes}
    with pytest.raises(ValueError):
        SpotCombinationSpec.model_validate(payload)


def test_pipeline_revalidates_typed_spec_before_processing() -> None:
    from unittest.mock import patch
    from sers_core import pipeline
    from sers_core.spot_combination import SpotCombinationSpec
    from sers_core.config import AnalysisConfig, built_in_acquisition_profile, acquisition_profile_sha256

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir=".", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id)
    spec = SpotCombinationSpec(spot_ids=("A",), source_sha256="a" * 64)
    object.__setattr__(spec, "schema_version", True)
    with patch.object(pipeline, "_run_analysis_on_records", side_effect=AssertionError("processing started")):
        with pytest.raises(ValueError, match="schema_version"):
            pipeline.run_analysis_on_records(spot_records(), config, spot_combination=spec)
