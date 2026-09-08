"""Conservative acquisition identities for publication diagnosis."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .nir_publication_conditions import (
    AcquisitionSettings,
    acquisition_settings_projection,
    parse_acquisition_settings,
)
from .nir_publication_types import JsonObject
from .publication_metadata import ExperimentalMetadata, parse_experimental_metadata
from .types import SpectralRecord


_SPOT_RE = re.compile(r"(?i)SPOT\s*([A-Z])(?P<scan>\d+)?")
_FILENAME_REPLICATE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])[+-]?\d+(?:[._]\d+)?\s*V"
    r"(?P<immediate>\d*)(?:\s+(?P<spaced>\d+))?"
    r"(?=(?:[ _-]+(?:sig|bgd))?$)"
)
_VOLTAGE_GROUP_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])[+-]?\d+(?:[._]\d+)?\s*V\d*(?:\s+\d+)?"
)
_NON_APPLIED_GROUP_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(?:OCV|reference)(?![A-Za-z0-9])")
_SUFFIX_GROUP_RE = re.compile(r"(?i)[ _-]+(?:sig|bgd)$")


@dataclass(frozen=True, slots=True)
class AcquisitionIdentity:
    archive_relative_path: str
    experiment: str
    acquisition: str
    condition: str
    molecule: str
    date: str
    physical_spot: str
    repeated_scan: str
    filename_replicate: int
    potential_kind: str
    potential_value_v: float | None
    potential_label: str
    spectral_domain_cm1: tuple[float, float, int]
    acquisition_settings: AcquisitionSettings
    experimental_metadata: ExperimentalMetadata | None = None


def _filename_replicate(path: Path) -> int:
    match = _FILENAME_REPLICATE_RE.search(path.stem)
    if match is None:
        return 0
    raw = match.group("immediate") or match.group("spaced")
    return int(raw) if raw else 0


def _unknown_source_group(identity: AcquisitionIdentity) -> str | None:
    if identity.physical_spot != "Unknown" and identity.repeated_scan != "Unknown":
        return None
    stem = Path(identity.archive_relative_path).stem
    stem = _SUFFIX_GROUP_RE.sub("", stem)
    stem = _VOLTAGE_GROUP_RE.sub("", stem)
    stem = _NON_APPLIED_GROUP_RE.sub("", stem)
    normalized = " ".join(stem.casefold().replace("_", " ").split())
    return normalized or Path(identity.acquisition).name.casefold()


def acquisition_identity(root: Path, record: SpectralRecord) -> AcquisitionIdentity:
    path = Path(record.filepath).resolve()
    relative = path.relative_to(root.resolve()).as_posix()
    parent_parts = Path(relative).parent.parts
    spot_match = _SPOT_RE.search(record.spot_folder)
    physical_spot = spot_match.group(1).upper() if spot_match else (record.spot_letter or "Unknown")
    repeated_scan = spot_match.group("scan") if spot_match and spot_match.group("scan") else "Unknown"
    raw_kind = str(record.metadata.get("voltage_kind", "none"))
    potential_kind = "unknown" if raw_kind == "none" else raw_kind
    value = float(record.voltage) if potential_kind == "applied" else None
    acquisition = Path(relative).parent.as_posix()
    condition_parts = parent_parts[:-1] if spot_match else parent_parts
    return AcquisitionIdentity(
        archive_relative_path=relative,
        experiment=parent_parts[0] if parent_parts else "Unknown",
        acquisition=acquisition,
        condition="/".join(condition_parts) if condition_parts else "Unknown",
        molecule=str(record.metadata.get("sam_compound", "Unknown")),
        date=str(record.metadata.get("date_dir", "Unknown")),
        physical_spot=physical_spot,
        repeated_scan=repeated_scan,
        filename_replicate=_filename_replicate(path),
        potential_kind=potential_kind,
        potential_value_v=value,
        potential_label=str(record.metadata.get("voltage_label", "Unknown")),
        spectral_domain_cm1=(float(record.wavenumbers.min()), float(record.wavenumbers.max()), int(record.wavenumbers.size)),
        acquisition_settings=parse_acquisition_settings(path),
        experimental_metadata=parse_experimental_metadata(
            record.metadata.get("publication_metadata"), observed_potential_v=value,
        ),
    )


def cohort_id(identity: AcquisitionIdentity) -> str:
    payload = {
        "experiment": identity.experiment,
        "acquisition": identity.acquisition,
        "condition": identity.condition,
        "molecule": identity.molecule,
        "physical_spot": identity.physical_spot,
        "repeated_scan": identity.repeated_scan,
        "unknown_source_group": _unknown_source_group(identity),
        "acquisition_settings": identity.acquisition_settings.cohort_signature(),
        "spectral_domain_cm1": identity.spectral_domain_cm1,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return f"cohort-{sha256(canonical).hexdigest()[:16]}"


def identity_projection(identity: AcquisitionIdentity) -> JsonObject:
    return {
        "archive_relative_path": identity.archive_relative_path,
        "experiment": identity.experiment,
        "acquisition": identity.acquisition,
        "condition": identity.condition,
        "molecule": identity.molecule,
        "date": identity.date,
        "physical_spot": identity.physical_spot,
        "repeated_scan": identity.repeated_scan,
        "filename_replicate": identity.filename_replicate,
        "potential_kind": identity.potential_kind,
        "potential_value_v": identity.potential_value_v,
        "potential_label": identity.potential_label,
        "spectral_domain_cm1": list(identity.spectral_domain_cm1),
        "acquisition_settings": acquisition_settings_projection(identity.acquisition_settings),
        "experimental_metadata": (
            identity.experimental_metadata
            if identity.experimental_metadata is not None
            else ExperimentalMetadata(observed_potential_v=identity.potential_value_v)
        ).to_dict(),
    }
