"""Authenticate and load only observable sealed-corpus prediction inputs."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Final, assert_never

import numpy as np

from .nir_publication_benchmark_types import (
    BenchmarkIdentity,
    BenchmarkKind,
    PublicationBenchmarkError,
    PublicationBenchmarkFitRequest,
)
from .nir_publication_protocol_fields import (
    array,
    integer,
    mapping,
    required,
    text,
)
from .nir_publication_types import JsonObject, JsonValue


_ASSETS: Final = (
    "observations.npz",
    "truth.npz",
    "records.json",
    "design.json",
)


@dataclass(frozen=True, slots=True)
class BenchmarkObservation:
    identity: BenchmarkIdentity
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True, slots=True)
class LoadedBenchmark:
    protocol_sha256: str
    point_count: int
    observations: tuple[BenchmarkObservation, ...]


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> JsonValue:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_integer(row: JsonObject, name: str) -> int | None:
    value = row.get(name)
    return None if value is None else integer(value, name)


def _optional_number(row: JsonObject, name: str) -> float | None:
    value = row.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublicationBenchmarkError(
            "invalid_records",
            f"{name} must be numeric.",
        )
    result = float(value)
    if not np.isfinite(result):
        raise PublicationBenchmarkError(
            "invalid_records",
            f"{name} must be finite.",
        )
    return result


def _identity(value: JsonValue, index: int) -> BenchmarkIdentity:
    row = mapping(value, f"records[{index}]")
    raw_kind = text(required(row, "kind", "record"), "record.kind")
    kinds: dict[str, BenchmarkKind] = {
        "synthetic_recovery_and_intervals": "synthetic_recovery_and_intervals",
        "null_voltage_effect": "null_voltage_effect",
        "known_voltage_change_recovery": "known_voltage_change_recovery",
    }
    parsed_kind = kinds.get(raw_kind)
    if parsed_kind is None:
        raise PublicationBenchmarkError("invalid_records", f"Unsupported benchmark kind {raw_kind!r}.")
    match parsed_kind:
        case "synthetic_recovery_and_intervals":
            kind: BenchmarkKind = parsed_kind
            cell = integer(required(row, "cell_index", "record"), "cell_index")
            replicate = integer(
                required(row, "replicate_index", "record"),
                "replicate_index",
            )
            cohort = spot = scan = None
            voltage = None
        case "null_voltage_effect" | "known_voltage_change_recovery":
            kind = parsed_kind
            cell = replicate = None
            cohort = integer(
                required(row, "cohort_index", "record"),
                "cohort_index",
            )
            spot = integer(
                required(row, "physical_spot_index", "record"),
                "physical_spot_index",
            )
            scan = integer(
                required(row, "scan_index", "record"),
                "scan_index",
            )
            voltage = _optional_number(row, "voltage_v")
            if voltage is None:
                raise PublicationBenchmarkError(
                    "invalid_records",
                    "Voltage-cohort records require voltage_v.",
                )
        case unreachable:
            assert_never(unreachable)
    return BenchmarkIdentity(
        record_id=text(
            required(row, "record_id", "record"),
            "record.record_id",
        ),
        case_id=text(
            required(row, "case_id", "record"),
            "record.case_id",
        ),
        kind=kind,
        cell_index=cell,
        replicate_index=replicate,
        cohort_index=cohort,
        physical_spot_index=spot,
        scan_index=scan,
        voltage_v=voltage,
    )


def load_benchmark_corpus(
    request: PublicationBenchmarkFitRequest,
) -> LoadedBenchmark:
    """Verify the complete seal without loading truth values or design factors."""
    root = request.corpus_root.expanduser().resolve()
    manifest_path = root / "manifest.json"
    if _sha256(manifest_path) != request.corpus_manifest_sha256:
        raise PublicationBenchmarkError(
            "invalid_manifest_hash",
            "The corpus manifest hash does not match.",
        )
    manifest = mapping(_json(manifest_path), "manifest")
    asset_hashes = mapping(
        required(manifest, "asset_sha256", "manifest"),
        "manifest.asset_sha256",
    )
    for name in _ASSETS:
        expected = text(
            required(asset_hashes, name, "asset_sha256"),
            f"asset_sha256.{name}",
        )
        if _sha256(root / name) != expected:
            raise PublicationBenchmarkError(
                "invalid_asset_hash",
                f"The sealed asset hash differs for {name}.",
            )

    record_values = array(_json(root / "records.json"), "records")
    identities = tuple(
        _identity(value, index)
        for index, value in enumerate(record_values)
    )
    if len({item.record_id for item in identities}) != len(identities):
        raise PublicationBenchmarkError(
            "invalid_records",
            "Benchmark record IDs must be unique.",
        )
    with np.load(root / "observations.npz", allow_pickle=False) as source:
        if set(source.files) != {"offsets", "x", "y"}:
            raise PublicationBenchmarkError(
                "invalid_observations",
                "observations.npz must contain only offsets, x, and y.",
            )
        offsets = np.array(source["offsets"], dtype=np.int64, copy=True)
        x = np.array(source["x"], dtype=np.float64, copy=True)
        y = np.array(source["y"], dtype=np.float64, copy=True)
    valid_offsets = (
        offsets.ndim == 1
        and offsets.size == len(identities) + 1
        and offsets[0] == 0
        and offsets[-1] == x.size == y.size
        and np.all(np.diff(offsets) > 0)
    )
    if (
        x.ndim != 1
        or y.ndim != 1
        or not valid_offsets
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise PublicationBenchmarkError(
            "invalid_observations",
            "Observation arrays do not form a finite complete partition.",
        )

    expected_counts = dict(request.seal.case_record_counts)
    actual_counts = {case_id: 0 for case_id in expected_counts}
    for identity in identities:
        if identity.case_id not in actual_counts:
            raise PublicationBenchmarkError(
                "seal_mismatch",
                f"Unexpected case ID {identity.case_id!r}.",
            )
        actual_counts[identity.case_id] += 1
    manifest_counts = mapping(
        required(manifest, "case_record_counts", "manifest"),
        "manifest.case_record_counts",
    )
    declared_counts = {
        key: integer(value, f"case_record_counts.{key}")
        for key, value in manifest_counts.items()
    }
    if (
        len(identities) != request.seal.record_count
        or x.size != request.seal.point_count
        or actual_counts != expected_counts
        or declared_counts != expected_counts
        or integer(
            required(manifest, "record_count", "manifest"),
            "record_count",
        ) != request.seal.record_count
    ):
        raise PublicationBenchmarkError(
            "seal_mismatch",
            "Record, point, case, or offset accounting differs from the seal.",
        )
    observations = tuple(
        BenchmarkObservation(
            identity,
            x[offsets[index] : offsets[index + 1]].copy(),
            y[offsets[index] : offsets[index + 1]].copy(),
        )
        for index, identity in enumerate(identities)
    )
    return LoadedBenchmark(
        protocol_sha256=text(
            required(manifest, "protocol_sha256", "manifest"),
            "manifest.protocol_sha256",
        ),
        point_count=x.size,
        observations=observations,
    )
