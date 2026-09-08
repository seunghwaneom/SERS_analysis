"""Deterministically materialize and immutably publish validation corpora."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import TypeAlias
import zipfile

import numpy as np
from numpy.typing import NDArray

from .nir_publication_corpus_generate import generate_records
from .nir_publication_corpus_types import (
    CASE_KINDS,
    CORPUS_SCHEMA_VERSION,
    GENERATOR_VERSION,
    GeneratedRecord,
    PublicationCorpusError,
    load_frozen_corpus_protocol,
)
from .nir_publication_types import JsonObject
from .nir_publication_protocol_fields import PublicationProtocolError


NumericArray: TypeAlias = NDArray[np.float64] | NDArray[np.int64]
NumericArrays: TypeAlias = dict[str, NumericArray]
ASSET_NAMES = (
    "observations.npz",
    "truth.npz",
    "records.json",
    "design.json",
)


@dataclass(frozen=True, slots=True)
class PublicationCorpusResult:
    output_path: Path
    record_count: int


def _json_bytes(payload: JsonObject | list[JsonObject]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _deterministic_npz(arrays: NumericArrays) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(
        output,
        "w",
        compression=zipfile.ZIP_STORED,
    ) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(
                member,
                arrays[name],
                allow_pickle=False,
            )
            info = zipfile.ZipInfo(
                f"{name}.npy",
                date_time=(1980, 1, 1, 0, 0, 0),
            )
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.external_attr = 0o600 << 16
            archive.writestr(info, member.getvalue())
    return output.getvalue()


def _observation_arrays(
    records: list[GeneratedRecord],
) -> NumericArrays:
    offsets = np.zeros(len(records) + 1, dtype=np.int64)
    for index, record in enumerate(records, start=1):
        offsets[index] = offsets[index - 1] + record.x.size
    return {
        "offsets": offsets,
        "x": np.concatenate(
            [record.x for record in records]
        ).astype(np.float64, copy=False),
        "y": np.concatenate(
            [record.y for record in records]
        ).astype(np.float64, copy=False),
    }


def _truth_arrays(records: list[GeneratedRecord]) -> NumericArrays:
    width = max(len(record.components) for record in records)
    count = np.array(
        [len(record.components) for record in records],
        dtype=np.int64,
    )
    center = np.full((len(records), width), np.nan, dtype=np.float64)
    fwhm = np.full_like(center, np.nan)
    height = np.full_like(center, np.nan)
    area = np.full_like(center, np.nan)
    for row, record in enumerate(records):
        for column, component in enumerate(record.components):
            center[row, column] = component.center_cm1
            fwhm[row, column] = component.fwhm_cm1
            height[row, column] = component.height
            area[row, column] = record.areas[column]
    return {
        "area": area,
        "center_cm1": center,
        "component_count": count,
        "fwhm_cm1": fwhm,
        "height": height,
    }


def _case_counts(records: list[GeneratedRecord]) -> dict[str, int]:
    counts = {case_id: 0 for case_id in CASE_KINDS}
    for record in records:
        case_id = str(record.identity["case_id"])
        counts[case_id] += 1
    return counts


def _publish_corpus(temporary: Path, target: Path) -> None:
    """Publish immutable files with the manifest as the final commit marker."""
    try:
        target.mkdir()
    except FileExistsError as exc:
        raise PublicationCorpusError(f"Validation corpus already exists: {target}") from exc
    try:
        for name in ASSET_NAMES:
            os.link(temporary / name, target / name)
        os.link(temporary / "manifest.json", target / "manifest.json")
    except OSError as exc:
        shutil.rmtree(target)
        raise PublicationCorpusError(f"Could not publish validation corpus: {exc}") from exc


def prepare_validation_corpus(
    output_dir: Path,
    frozen_protocol: Path,
) -> PublicationCorpusResult:
    """Generate in an owned temporary directory and publish without replacement."""
    destination = output_dir.expanduser().resolve()
    target = destination / "validation-corpus"
    if os.path.lexists(target):
        raise PublicationCorpusError(
            f"Validation corpus already exists: {target}"
        )
    try:
        protocol = load_frozen_corpus_protocol(frozen_protocol)
        records, selected_design = generate_records(protocol)
    except PublicationCorpusError:
        raise
    except PublicationProtocolError as exc:
        raise PublicationCorpusError(str(exc)) from exc
    destination.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=".validation-corpus.",
            dir=destination,
        )
    )
    try:
        identities = [record.identity for record in records]
        design: JsonObject = {
            "schema_version": CORPUS_SCHEMA_VERSION,
            "generator_version": GENERATOR_VERSION,
            "protocol_sha256": protocol.protocol_sha256,
            "selected_factor_design": selected_design,
        }
        assets = {
            "observations.npz": _deterministic_npz(
                _observation_arrays(records)
            ),
            "truth.npz": _deterministic_npz(_truth_arrays(records)),
            "records.json": _json_bytes(identities),
            "design.json": _json_bytes(design),
        }
        for name, encoded in assets.items():
            (temporary / name).write_bytes(encoded)
        manifest: JsonObject = {
            "schema_version": CORPUS_SCHEMA_VERSION,
            "generator_version": GENERATOR_VERSION,
            "protocol_sha256": protocol.protocol_sha256,
            "record_count": len(records),
            "case_record_counts": _case_counts(records),
            "asset_sha256": {
                name: sha256(encoded).hexdigest()
                for name, encoded in assets.items()
            },
        }
        (temporary / "manifest.json").write_bytes(
            _json_bytes(manifest)
        )
        _publish_corpus(temporary, target)
    except PublicationCorpusError:
        raise
    except OSError as exc:
        raise PublicationCorpusError(
            f"Could not write validation corpus: {exc}"
        ) from exc
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return PublicationCorpusResult(target, len(records))
