"""Parse and bind frozen archive evidence without reconstructing numerics."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

from .config import AnalysisConfig
from .nir_publication_archive_config import _analysis_config, _profile_from_fit_evidence
from .nir_publication_archive_types import (
    PublicationArchiveError,
    PublicationArchiveFitRequest,
)
from .nir_publication_corpus_types import (
    FrozenCorpusProtocol,
    load_frozen_corpus_protocol,
)
from .nir_publication_diagnostics import _digest_json
from .nir_publication_inventory import inventory_archive
from .nir_publication_protocol import read_protocol_json
from .nir_publication_protocol_fields import (
    array,
    integer,
    mapping,
    required,
    text,
)
from .nir_publication_types import JsonObject, JsonValue
from .scenarios import _profile_from_dict
from .types import AcquisitionProfile, CancelCheck


@dataclass(frozen=True, slots=True)
class ArchiveEvidence:
    diagnostic_sha256: str
    protocol: FrozenCorpusProtocol
    configuration_sha256: str
    source_tree_sha256: str
    config: AnalysisConfig
    record_rows: tuple[JsonObject, ...]
    cohorts: tuple[JsonObject, ...]


def _validate_record_accounting(
    records: JsonObject,
    rows: tuple[JsonObject, ...],
) -> None:
    denominator = mapping(
        required(records, "denominator", "records"),
        "records.denominator",
    )
    accounted = integer(
        required(denominator, "accounted", "records.denominator"),
        "records.denominator.accounted",
    )
    if accounted != len(rows):
        raise PublicationArchiveError(
            "invalid_diagnostic",
            "records.denominator.accounted does not match records.items.",
        )
    actual: dict[str, int] = {}
    paths: set[str] = set()
    for row in rows:
        path = text(required(row, "path", "record"), "record.path")
        state = text(
            required(row, "diagnostic_state", "record"),
            "record.diagnostic_state",
        )
        if path in paths:
            raise PublicationArchiveError(
                "invalid_diagnostic",
                f"Diagnostic record path is duplicated: {path!r}.",
            )
        paths.add(path)
        actual[state] = actual.get(state, 0) + 1
    declared = mapping(
        required(records, "counts_by_state", "records"),
        "records.counts_by_state",
    )
    parsed = {
        key: integer(value, f"records.counts_by_state.{key}")
        for key, value in declared.items()
    }
    if parsed != actual:
        raise PublicationArchiveError(
            "invalid_diagnostic",
            "records.counts_by_state does not reconcile with records.items.",
        )


def read_archive_evidence(
    request: PublicationArchiveFitRequest,
    *,
    cancel_check: CancelCheck | None = None,
) -> ArchiveEvidence:
    """Read exact evidence and reject protocol, configuration, or source drift."""
    diagnostic, diagnostic_bytes = read_protocol_json(
        request.diagnostic_path.expanduser().resolve(),
        "diagnostic",
    )
    diagnostic_sha256 = sha256(diagnostic_bytes).hexdigest()
    protocol = load_frozen_corpus_protocol(request.protocol_path)
    if protocol.payload["diagnostic_sha256"] != diagnostic_sha256:
        raise PublicationArchiveError(
            "diagnostic_protocol_mismatch",
            "Frozen protocol does not reference the exact diagnostic bytes.",
        )

    if (
        integer(
            required(diagnostic, "schema_version", "diagnostic"),
            "diagnostic.schema_version",
        )
        != 1
        or required(diagnostic, "phase", "diagnostic") != "diagnose"
        or required(diagnostic, "method", "diagnostic") != "ORIGINAL"
        or required(diagnostic, "status", "diagnostic") != "complete"
    ):
        raise PublicationArchiveError(
            "invalid_diagnostic",
            "Archive fitting requires a complete schema-v1 ORIGINAL diagnosis.",
        )

    source_root = request.source_root.expanduser().resolve()
    inventory = inventory_archive(source_root, cancel_check=cancel_check)
    provenance = mapping(
        required(diagnostic, "provenance", "diagnostic"),
        "diagnostic.provenance",
    )
    source_tree_sha256 = text(
        required(provenance, "source_tree_sha256", "provenance"),
        "provenance.source_tree_sha256",
    )
    if inventory.source_tree_sha256 != source_tree_sha256:
        raise PublicationArchiveError(
            "source_tree_mismatch",
            "Current archive bytes do not match the frozen diagnostic source tree.",
        )

    configuration = mapping(
        required(provenance, "configuration", "provenance"),
        "provenance.configuration",
    )
    configuration_sha256 = text(
        required(provenance, "configuration_sha256", "provenance"),
        "provenance.configuration_sha256",
    )
    if _digest_json(configuration) != configuration_sha256:
        raise PublicationArchiveError(
            "diagnostic_configuration_mismatch",
            "Diagnostic configuration hash does not match its content.",
        )

    records = mapping(
        required(diagnostic, "records", "diagnostic"),
        "diagnostic.records",
    )
    rows = tuple(
        mapping(value, f"records.items[{index}]")
        for index, value in enumerate(
            array(required(records, "items", "records"), "records.items")
        )
    )
    _validate_record_accounting(records, rows)
    profile_sha256 = text(
        required(configuration, "profile_sha256", "configuration"),
        "configuration.profile_sha256",
    )
    profile = _profile_from_fit_evidence(rows, profile_sha256)
    cohorts = tuple(
        mapping(value, f"cohorts[{index}]")
        for index, value in enumerate(
            array(required(diagnostic, "cohorts", "diagnostic"), "cohorts")
        )
    )
    return ArchiveEvidence(
        diagnostic_sha256=diagnostic_sha256,
        protocol=protocol,
        configuration_sha256=configuration_sha256,
        source_tree_sha256=source_tree_sha256,
        config=_analysis_config(request, configuration, profile),
        record_rows=rows,
        cohorts=cohorts,
    )
