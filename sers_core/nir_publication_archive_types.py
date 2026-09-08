"""Typed boundaries for full-archive publication fitting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

from .types import BaselineSpec


PublicationArchiveErrorReason = Literal[
    "invalid_hash",
    "diagnostic_protocol_mismatch",
    "diagnostic_configuration_mismatch",
    "source_tree_mismatch",
    "invalid_diagnostic",
    "identity_mismatch",
    "candidate_mismatch",
    "invalid_worker_count",
]


class PublicationArchiveError(ValueError):
    """Frozen archive evidence cannot be reconstructed faithfully."""

    def __init__(
        self,
        reason: PublicationArchiveErrorReason,
        detail: str,
    ) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class PublicationArchiveFitRequest:
    """Inputs identifying one frozen diagnostic-bound archive fit."""

    source_root: Path
    diagnostic_path: Path
    protocol_path: Path
    corpus_manifest_sha256: str
    baseline_specs: tuple[BaselineSpec, ...] | None = None
    max_workers: int = 1

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise PublicationArchiveError("invalid_worker_count", "max_workers must be positive.")
        if re.fullmatch(r"[0-9a-f]{64}", self.corpus_manifest_sha256) is None:
            raise PublicationArchiveError(
                "invalid_hash",
                "corpus_manifest_sha256 must be a lowercase SHA-256 digest.",
            )
