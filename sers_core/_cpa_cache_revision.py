"""Closed working-code and runtime snapshots for CPA numerical execution."""
from __future__ import annotations

from pathlib import Path
from typing import Final, Literal

from ._cpa_cache_revision_sources import source_revision
from ._cpa_cache_runtime import runtime_revision
from ._cpa_evidence_schema import (
    _CC_SCHEMA,
    _CN_SCHEMA,
    _EXECUTION_SCHEMA,
    _IDENTITY_SCHEMA,
    _fail,
)
from .types import FrozenJsonMap, freeze_json_mapping


_REVISION_SCHEMA: Final = "sers-cpa-numerical-revision/v1"


def snapshot_numerical_revision(
    band: Literal["CC", "CN"],
    *,
    workspace: Path | None = None,
) -> FrozenJsonMap:
    """Freeze the complete declared current source and runtime revision."""
    if band not in ("CC", "CN"):
        _fail("numerical_revision.band", "must be CC or CN")
    root = Path(__file__).resolve().parents[1] if workspace is None else Path(workspace)
    runtime = runtime_revision()
    evidence_schema = _CC_SCHEMA if band == "CC" else _CN_SCHEMA
    return freeze_json_mapping({
        "schema_version": _REVISION_SCHEMA,
        "band": band,
        "sources": source_revision(band, root),
        "codec": {
            "execution_schema": _EXECUTION_SCHEMA,
            "identity_schema": _IDENTITY_SCHEMA,
            "evidence_schema": evidence_schema,
        },
        "python": runtime.python,
        "dependencies": runtime.dependencies,
        "optional_backends": runtime.optional_backends,
        "thread_environment": runtime.thread_environment,
    })
