"""Byte-exact source evidence captured at the actual admission boundary.

The snapshot is taken immediately after :func:`sers_core.io.load_spectral_data`
and before any numerical work, so a later projection can prove that the fitted
records came from exactly these bytes.  A discovered file whose bytes cannot be
read keeps its admission entry and is reported as an unavailable digest; a
digest is never invented, and one unreadable file never removes the evidence of
the healthy records beside it.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from .io import AdmissionResult

#: Bytes read per hashing step, so a large spectrum is never fully buffered.
HASH_CHUNK_BYTES = 1 << 20

_SHA256_HEX_LENGTH = 64
_SHA256_HEX_ALPHABET = frozenset("0123456789abcdef")


def _normalized_path(filepath: str) -> str:
    return os.path.normcase(os.path.abspath(filepath))


def source_file_sha256(filepath: str | Path) -> str:
    """Return the lowercase SHA-256 of the file's exact bytes."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class PublicationSourceSnapshot:
    """Admission ledger plus the original digest of every readable source file."""

    admission: AdmissionResult
    source_sha256s: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        paths = [filepath for filepath, _ in self.source_sha256s]
        if len(paths) != len(set(paths)):
            raise ValueError(
                "Publication source snapshot must not repeat a discovered path."
            )
        if not set(self.admission.discovered).issuperset(paths):
            raise ValueError(
                "Publication source snapshot digests must reference discovered files."
            )
        if paths != sorted(paths, key=_normalized_path):
            raise ValueError(
                "Publication source snapshot digests must be ordered by normalized path."
            )
        for filepath, digest in self.source_sha256s:
            if (
                not isinstance(digest, str)
                or len(digest) != _SHA256_HEX_LENGTH
                or not _SHA256_HEX_ALPHABET.issuperset(digest)
            ):
                raise ValueError(
                    f"Publication source digest for {filepath!r} is not a lowercase "
                    "SHA-256 hex string."
                )

    @property
    def digest_unavailable_paths(self) -> tuple[str, ...]:
        """Discovered files whose bytes could not be read when the snapshot was taken."""
        recorded = {filepath for filepath, _ in self.source_sha256s}
        return tuple(
            filepath
            for filepath in self.admission.discovered
            if filepath not in recorded
        )

    def digest_for(self, filepath: str) -> str | None:
        """Return the recorded digest, or ``None`` when it is explicitly unavailable."""
        for candidate, digest in self.source_sha256s:
            if candidate == filepath:
                return digest
        return None


def capture_publication_source_snapshot(
    admission: AdmissionResult,
) -> PublicationSourceSnapshot:
    """Hash every discovered source file, including readable skipped ones."""
    digests: list[tuple[str, str]] = []
    for filepath in sorted(admission.discovered, key=_normalized_path):
        try:
            digests.append((filepath, source_file_sha256(filepath)))
        except OSError:
            continue
    return PublicationSourceSnapshot(
        admission=admission,
        source_sha256s=tuple(digests),
    )
