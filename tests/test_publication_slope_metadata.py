from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
from pathlib import Path

import pytest

from sers_core.io import load_spectral_data
from sers_core.nir_publication_identity import acquisition_identity, cohort_id, identity_projection
from sers_core.publication_metadata import ExperimentalMetadata, validate_independent_electrodes


def _record(tmp_path: Path):
    folder = tmp_path / "electrode-looking-folder" / "SPOTA1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sample 0V.asc").write_text("2200 1\n2201 2\n2202 1\n", encoding="utf-8")
    return load_spectral_data(str(tmp_path), max_workers=1).require_complete().records[0]


def test_missing_experimental_metadata_is_explicit_and_not_inferred_from_folders(tmp_path: Path) -> None:
    record = _record(tmp_path)

    projection = identity_projection(acquisition_identity(tmp_path, record))

    metadata = projection.get("experimental_metadata")
    assert isinstance(metadata, dict), "publication identity must expose explicit experimental unknowns"
    assert metadata["electrode_id"] is None
    assert metadata["reference_scale"] is None
    assert metadata["planned_potentials_v"] is None
    assert metadata["observed_potential_v"] == 0.0


def test_explicit_metadata_preserves_generic_metadata_and_legacy_cohort(tmp_path: Path) -> None:
    record = _record(tmp_path)
    before = acquisition_identity(tmp_path, record)
    record.metadata["unrelated_user_field"] = {"notes": ["keep"]}
    record.metadata["publication_metadata"] = {
        "experiment_id": "experiment-one", "electrode_id": "electrode-one",
        "batch_id": "batch-one", "spot_id": "A", "scan_id": "scan-one",
        "sweep_id": "sweep-one", "reference_scale": "RHE",
        "ir_convention": "not corrected", "planned_potentials_v": [-0.2, 0.0, 0.2],
        "acquisition_time": "2026-09-08T09:00:00+09:00", "calibration_id": "cal-one",
        "potential_unit": "V",
    }
    original_metadata = deepcopy(record.metadata)
    after = acquisition_identity(tmp_path, record)
    projected = identity_projection(after).get("experimental_metadata")

    assert isinstance(projected, dict), "explicit publication metadata must be preserved"
    assert {key: projected[key] for key in original_metadata["publication_metadata"]} == original_metadata["publication_metadata"]
    assert projected["observed_potential_v"] == 0.0
    assert cohort_id(before) == cohort_id(after)
    assert record.metadata == original_metadata


@pytest.mark.parametrize("supplied", [
    {"potential_unit": "mV"}, {"reference_scale": "unregistered-reference"},
    {"planned_potentials_v": ["-200 mV", 0.0]}, {"planned_potentials_v": [float("nan")]},
    {"planned_potentials_v": [True]}, {"observed_potential_v": 0.1},
    {"electrode_id": 4}, {"acquisition_time": "yesterday"}, {"extra_field": "unsupported"},
])
def test_invalid_explicit_metadata_is_rejected_without_mutating_record(tmp_path: Path, supplied: dict) -> None:
    record = _record(tmp_path)
    record.metadata["publication_metadata"] = supplied
    original_bytes = Path(record.filepath).read_bytes()
    with pytest.raises(ValueError):
        acquisition_identity(tmp_path, record)
    assert record.metadata["publication_metadata"] is supplied
    assert Path(record.filepath).read_bytes() == original_bytes


def test_known_scoped_spots_round_trip_and_are_frozen(tmp_path: Path) -> None:
    record = _record(tmp_path)
    values = []
    for electrode in ("electrode-one", "electrode-two"):
        record.metadata["publication_metadata"] = {
            "experiment_id": "experiment-one", "electrode_id": electrode,
            "spot_id": "A", "planned_potentials_v": [0.2, 0.0, -0.2, 0.0],
        }
        metadata = getattr(acquisition_identity(tmp_path, record), "experimental_metadata", None)
        assert metadata is not None, "a typed metadata value is required for scoped spot identity"
        restored = type(metadata).from_dict(json.loads(json.dumps(metadata.to_dict(), allow_nan=False)))
        assert restored == metadata
        assert restored.spot_key == ("experiment-one", electrode, "A")
        assert restored.planned_potentials_v == (0.2, 0.0, -0.2, 0.0)
        assert restored.observed_potential_v == 0.0
        with pytest.raises(FrozenInstanceError):
            restored.electrode_id = "changed"
        values.append(restored)
    assert values[0].spot_key != values[1].spot_key


def test_unknown_round_trip_has_no_scoped_spot_identity(tmp_path: Path) -> None:
    record = _record(tmp_path)
    record.metadata["publication_metadata"] = {"spot_id": "A", "reference_scale": "unknown"}
    metadata = getattr(acquisition_identity(tmp_path, record), "experimental_metadata", None)
    assert metadata is not None, "unknown fields must be representable in typed metadata"
    assert metadata.reference_scale is None
    assert metadata.spot_key is None
    assert type(metadata).from_dict(json.loads(json.dumps(metadata.to_dict()))) == metadata


@pytest.mark.parametrize("mutation", ["missing_field", "extra_field", "version", "units", "nonfinite", "wrong_list_type"])
def test_serialized_metadata_schema_rejects_tampering(tmp_path: Path, mutation: str) -> None:
    metadata = getattr(acquisition_identity(tmp_path, _record(tmp_path)), "experimental_metadata", None)
    assert metadata is not None, "round-trip validation requires explicit metadata"
    payload = metadata.to_dict()
    if mutation == "missing_field":
        del payload["electrode_id"]
    elif mutation == "extra_field":
        payload["inferred_electrode"] = "not allowed"
    elif mutation == "version":
        payload["schema_version"] = True
    elif mutation == "units":
        payload["potential_unit"] = "mV"
    elif mutation == "nonfinite":
        payload["observed_potential_v"] = float("inf")
    else:
        payload["planned_potentials_v"] = (0.0,)
    with pytest.raises(ValueError):
        type(metadata).from_dict(payload)


def _declared(electrode: str, *, experiment: str = "experiment-one", batch: str | None = None) -> ExperimentalMetadata:
    return ExperimentalMetadata(experiment_id=experiment, electrode_id=electrode, batch_id=batch, spot_id="A")


def test_repeated_rows_do_not_increase_declared_electrode_count() -> None:
    rows = [_declared("electrode-one"), _declared("electrode-one"), _declared("electrode-two")]
    hashes = [sha256(b"raw-one").hexdigest(), sha256(b"raw-two").hexdigest(), sha256(b"raw-three").hexdigest()]
    assert validate_independent_electrodes(rows, hashes, claimed_n=2) == 2
    with pytest.raises(ValueError, match="claimed_n"):
        validate_independent_electrodes(rows, hashes, claimed_n=3)
    assert len(rows) == 3


def test_raw_file_copies_cannot_be_counted_as_independent_electrodes(tmp_path: Path) -> None:
    record = _record(tmp_path)
    source = Path(record.filepath)
    copied = tmp_path / "copied.asc"
    copied.write_bytes(source.read_bytes())
    rows = [_declared("electrode-one"), _declared("electrode-two")]
    hashes = [sha256(path.read_bytes()).hexdigest() for path in (source, copied)]
    with pytest.raises(ValueError, match="raw.*independent"):
        validate_independent_electrodes(rows, hashes, claimed_n=2)
    assert source.read_bytes() == copied.read_bytes()
    assert len(rows) == 2


@pytest.mark.parametrize("rows", [
    [_declared("same-id"), _declared("same-id", experiment="experiment-two")],
    [_declared("same-id", batch="batch-one"), _declared("same-id", batch="batch-two")],
])
def test_electrode_scope_collisions_are_rejected(rows: list[ExperimentalMetadata]) -> None:
    with pytest.raises(ValueError, match="electrode.*scope"):
        validate_independent_electrodes(rows, [sha256(b"one").hexdigest(), sha256(b"two").hexdigest()], claimed_n=2)


@pytest.mark.parametrize("rows, hashes, claimed_n", [
    ([ExperimentalMetadata()], [sha256(b"one").hexdigest()], 1),
    ([_declared("e1")], [], 1),
    ([_declared("e1")], ["invalid hash"], 1),
    ([_declared("e1")], [sha256(b"one").hexdigest()], True),
    ([_declared("e1")], [sha256(b"one").hexdigest()], -1),
])
def test_unknown_or_invalid_independence_input_is_rejected(rows, hashes, claimed_n) -> None:
    with pytest.raises(ValueError):
        validate_independent_electrodes(rows, hashes, claimed_n=claimed_n)


def test_copies_within_one_electrode_do_not_claim_additional_units() -> None:
    rows = [_declared("electrode-one"), _declared("electrode-one")]
    digest = sha256(b"copied raw").hexdigest()
    assert validate_independent_electrodes(rows, [digest, digest], claimed_n=1) == 1
