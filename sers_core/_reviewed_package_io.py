"""Source-free strict reading primitives for published reviewed packages.

The reviewed A and C package readers share these domain-neutral checks:
strict JSON decoding, canonical-byte comparison, closed-object and scalar
validation, safe asset names, and an exact filesystem inventory whose bytes
are verified against the manifest.  Nothing here writes, moves, or deletes a
file, and nothing follows a symlink or Windows reparse point.

Every helper takes an ``error`` factory so each domain keeps its own exception
convention (``ValueError`` for A, ``PotentialResponseReportError`` for C).
The only filesystem calls are ``Path.lstat``, ``Path.read_bytes`` and
``os.scandir`` on the package root and the files directly inside it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Final, Generic, NoReturn, TypeVar

from .types import canonical_json_bytes


ErrorFactory = Callable[[str], Exception]
ReferenceT = TypeVar("ReferenceT")

MANIFEST_NAME: Final = "manifest.json"
_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z")
_REPARSE_POINT: Final = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


@dataclass(frozen=True, slots=True)
class ReviewedPackageAsset:
    """One verified package file: its recorded digest and byte length."""

    path: str
    sha256: str
    byte_length: int


@dataclass(frozen=True, slots=True)
class ReviewedPackageReferences(Generic[ReferenceT]):
    """Revalidated result and evidence references embedded in one package."""

    result: ReferenceT
    evidence: ReferenceT


class _DecodeRejected(Exception):
    """Private signal raised inside ``json.loads`` hooks."""


def _raise(error: ErrorFactory, message: str) -> NoReturn:
    raise error(message)


def _is_reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & _REPARSE_POINT)


def _ordinary_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and not _is_reparse(info)


def require_package_root(path: str | Path, *, error: ErrorFactory) -> Path:
    """Return the package root when it is an ordinary, non-linked directory."""
    root = Path(path)
    try:
        info = root.lstat()
    except OSError as exc:
        raise error(f"Reviewed package root is not readable: {root}") from exc
    if not stat.S_ISDIR(info.st_mode) or _is_reparse(info):
        _raise(error, f"Reviewed package root must be an ordinary directory: {root}")
    return root


def read_package_file(root: Path, name: str, *, error: ErrorFactory) -> bytes:
    """Read one ordinary file directly inside ``root`` without following links."""
    target = root / name
    try:
        before = target.lstat()
    except FileNotFoundError as exc:
        raise error(f"Reviewed package file is missing: {name}") from exc
    except OSError as exc:
        raise error(f"Reviewed package file is not readable: {name}") from exc
    if not _ordinary_file(before):
        _raise(error, f"Reviewed package file {name} must be an ordinary file, not a link.")
    try:
        payload = target.read_bytes()
        after = target.lstat()
    except OSError as exc:
        raise error(f"Reviewed package file is not readable: {name}") from exc
    if (
        not _ordinary_file(after)
        or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        or len(payload) != after.st_size
    ):
        _raise(error, f"Reviewed package file {name} changed while it was read.")
    return payload


def _reject_duplicate_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise _DecodeRejected(f"Reviewed package manifest contains duplicate key: {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise _DecodeRejected(f"Reviewed package manifest contains non-finite number: {value}.")


def _reject_non_finite_float(text: str) -> float:
    # Out-of-range literals such as 1e400 parse to inf without reaching parse_constant.
    value = float(text)
    if not math.isfinite(value):
        raise _DecodeRejected(f"Reviewed package manifest contains non-finite number: {text}.")
    return value


def decode_manifest(raw: bytes, *, error: ErrorFactory) -> dict[str, object]:
    """Decode UTF-8 JSON, rejecting duplicate keys and non-finite numbers."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error("Reviewed package manifest is not UTF-8.") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_reject_non_finite_float,
        )
    except _DecodeRejected as exc:
        raise error(str(exc)) from exc
    except (ValueError, RecursionError) as exc:
        raise error("Reviewed package manifest is not valid JSON.") from exc
    if type(value) is not dict:
        _raise(error, "Reviewed package manifest must contain a JSON object.")
    return value


def require_canonical(value: object, raw: bytes, *, error: ErrorFactory) -> None:
    """Require ``raw`` to be exactly the canonical JSON encoding of ``value``."""
    try:
        encoded = canonical_json_bytes(value)
    except (TypeError, ValueError) as exc:
        raise error("Reviewed package manifest cannot be canonically encoded.") from exc
    if encoded != raw:
        _raise(error, "Reviewed package manifest bytes are not canonical JSON.")


def canonical_equal(left: object, right: object) -> bool:
    """Compare JSON values by canonical bytes, so int/float and order differences count.

    Values that cannot be canonically encoded never compare equal, so callers
    reject them with their own domain error.
    """
    try:
        return canonical_json_bytes(left) == canonical_json_bytes(right)
    except (TypeError, ValueError):
        return False


def require_closed(
    value: object,
    keys: Iterable[str],
    location: str,
    *,
    error: ErrorFactory,
) -> dict[str, object]:
    """Require a JSON object whose key set is exactly ``keys``."""
    if type(value) is not dict:
        _raise(error, f"Reviewed package {location} must be an object.")
    expected = frozenset(keys)
    unknown = set(value) - expected
    if unknown:
        _raise(error, f"Reviewed package {location} contains unknown fields: {sorted(unknown)}.")
    missing = expected - set(value)
    if missing:
        _raise(error, f"Reviewed package {location} is missing fields: {sorted(missing)}.")
    return value


def require_list(value: object, location: str, *, error: ErrorFactory) -> list[object]:
    if type(value) is not list:
        _raise(error, f"Reviewed package {location} must be an array.")
    return value


def require_int(
    value: object,
    location: str,
    *,
    error: ErrorFactory,
    minimum: int = 0,
) -> int:
    """Require an exact JSON integer; ``bool`` and integral floats are rejected."""
    if type(value) is not int or value < minimum:
        _raise(error, f"Reviewed package {location} must be an integer >= {minimum}.")
    return value


def require_number(value: object, location: str, *, error: ErrorFactory) -> float:
    """Require a finite JSON number; ``bool`` is rejected."""
    if type(value) not in (int, float) or not math.isfinite(value):
        _raise(error, f"Reviewed package {location} must be a finite number.")
    return float(value)


def require_sha256(value: object, location: str, *, error: ErrorFactory) -> str:
    if type(value) is not str or _SHA256.match(value) is None:
        _raise(error, f"Reviewed package {location} must be a lowercase SHA-256 digest.")
    return value


def require_text(
    value: object,
    location: str,
    *,
    error: ErrorFactory,
    nonblank: bool = True,
) -> str:
    if type(value) is not str or (nonblank and not value.strip()):
        _raise(error, f"Reviewed package {location} must be non-empty text.")
    return value


def require_literal(value: object, expected: str, location: str, *, error: ErrorFactory) -> str:
    if type(value) is not str or value != expected:
        _raise(error, f"Reviewed package {location} must be {expected!r}.")
    return value


def require_asset_name(
    value: object,
    allowed: frozenset[str],
    location: str,
    *,
    error: ErrorFactory,
) -> str:
    """Accept only an exact allowed basename; separators, drives and dot parts are unsafe."""
    if type(value) is not str:
        _raise(error, f"Reviewed package {location} must be text.")
    if (
        value in {"", ".", ".."}
        or any(character in value for character in ("/", "\\", ":", "\x00"))
    ):
        _raise(error, f"Reviewed package {location} is an unsafe path: {value!r}.")
    if value not in allowed:
        _raise(error, f"Reviewed package {location} is not a supported asset name: {value!r}.")
    return value


def asset_descriptors(
    value: object,
    keys: Iterable[str],
    allowed: frozenset[str],
    location: str,
    *,
    error: ErrorFactory,
) -> dict[str, ReviewedPackageAsset]:
    """Map each listed asset path to its descriptor, independent of list order."""
    entries = require_list(value, location, error=error)
    closed = frozenset(keys)
    descriptors: dict[str, ReviewedPackageAsset] = {}
    for index, entry in enumerate(entries):
        where = f"{location}[{index}]"
        row = require_closed(entry, closed, where, error=error)
        name = require_asset_name(row["path"], allowed, f"{where}.path", error=error)
        if name in descriptors:
            _raise(error, f"Reviewed package {location} lists {name} more than once.")
        descriptors[name] = ReviewedPackageAsset(
            path=name,
            sha256=require_sha256(row["sha256"], f"{where}.sha256", error=error),
            byte_length=require_int(row["byte_length"], f"{where}.byte_length", error=error),
        )
    return descriptors


def verify_inventory(
    root: Path,
    descriptors: Mapping[str, ReviewedPackageAsset],
    *,
    error: ErrorFactory,
) -> None:
    """Require exactly the manifest plus listed assets, each with matching bytes."""
    try:
        with os.scandir(root) as iterator:
            present = {entry.name for entry in iterator}
    except OSError as exc:
        raise error(f"Reviewed package root is not readable: {root}") from exc
    expected = {MANIFEST_NAME, *descriptors}
    unlisted = present - expected
    if unlisted:
        _raise(error, f"Reviewed package contains unlisted entries: {sorted(unlisted)}.")
    missing = expected - present
    if missing:
        _raise(error, f"Reviewed package is missing listed assets: {sorted(missing)}.")
    for name, descriptor in descriptors.items():
        payload = read_package_file(root, name, error=error)
        if len(payload) != descriptor.byte_length:
            _raise(error, f"Reviewed package asset {name} byte length does not match the manifest.")
        if sha256(payload).hexdigest() != descriptor.sha256:
            _raise(error, f"Reviewed package asset {name} SHA-256 does not match the manifest.")


def verify_csv_header(
    root: Path,
    name: str,
    columns: Iterable[str],
    digest: str,
    *,
    error: ErrorFactory,
) -> None:
    """Require the closed CSV header line to equal the descriptor ``columns``.

    The reviewed writers emit UTF-8 ``csv.writer`` bytes whose header is the
    plain comma-joined column tuple, so a descriptor version cannot be paired
    with bytes written under a different column contract.
    """
    payload = read_package_file(root, name, error=error)
    if sha256(payload).hexdigest() != digest:
        _raise(error, f"Reviewed package asset {name} SHA-256 does not match the manifest.")
    header, separator, _rest = payload.partition(b"\r\n")
    if not separator or header != ",".join(columns).encode("utf-8"):
        _raise(error, f"Reviewed package {name} header differs from data.columns.")
