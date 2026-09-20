"""Closed primitives and public values for CPA checkpoints."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Final, Literal

from ._cpa_evidence_schema import (
    JsonValue, _CC_SCHEMA, _CN_SCHEMA, _EXECUTION_SCHEMA, _IDENTITY_SCHEMA,
    _bool, _closed, _fail, _frozen_map, _int, _parse_canonical_json, _plain_frozen, _sequence, _sha,
)
from .batch_plan import FrozenBatchPlan
from .cpa_batch_evidence import CPAExecutionSpec, CompletedCPAUnit
from .types import (
    FrozenJsonMap, ResolvedAnalysisPlan, canonical_json_bytes, canonical_sha256,
)


RUN_SCHEMA: Final = "sers-cpa-run/v1"
CHECKPOINT_SCHEMA: Final = "sers-cpa-checkpoint/v1"
MARKER: Final = b"sers-cpa-checkpoint/v1\n"

_DEPENDENCIES: Final = frozenset({
    "numpy", "scipy", "pybaselines", "numba", "llvmlite", "pentapy",
})
_REQUIRED_DEPENDENCIES: Final = frozenset({"numpy", "scipy", "pybaselines"})
_THREAD_PREFIXES: Final = (
    "OMP_", "OPENBLAS_", "MKL_", "BLIS_", "VECLIB_", "NUMEXPR_", "NUMBA_",
)


@dataclass(frozen=True, slots=True)
class CPAResumeCandidate:
    checkpoint_root: Path
    checkpoint_id: str
    checkpoint_sha256: str
    header: FrozenJsonMap
    ledger: FrozenJsonMap
    completed_units: tuple[CompletedCPAUnit, ...]
    resolved_cn_plan: ResolvedAnalysisPlan | None


@dataclass(frozen=True, slots=True)
class ParsedHeader:
    payload: FrozenJsonMap
    ledger: FrozenBatchPlan
    specs: tuple[CPAExecutionSpec, ...]
    resolved_plan: ResolvedAnalysisPlan | None


class CheckpointWriterPoisoned(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = text(reason, "checkpoint writer poison reason")
        super().__init__(self.reason)


def text(value: JsonValue, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(location, "must be nonblank text")
    return value


def digest(value: JsonValue, location: str) -> str:
    result = text(value, location)
    _sha(result, location)
    return result


def optional_text(value: JsonValue, location: str) -> str | None:
    if value is None:
        return None
    return text(value, location)


def optional_digest(value: JsonValue, location: str) -> str | None:
    if value is None:
        return None
    return digest(value, location)


def number(value: JsonValue, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(location, "must be a finite number")
    return float(value)


def strings(value: JsonValue, location: str) -> tuple[str, ...]:
    result = tuple(
        text(item, f"{location}[{index}]")
        for index, item in enumerate(_sequence(value, location))
    )
    if len(result) != len(set(result)):
        _fail(location, "cannot contain duplicates")
    return result


def _finite_json(value: JsonValue, location: str) -> None:
    if value is None or type(value) in (bool, int) or isinstance(value, str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(location, "contains a nonfinite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(location, "contains a non-string object key")
            _finite_json(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite_json(item, f"{location}[{index}]")
        return
    _fail(location, "contains a non-JSON value")


def frozen(value: JsonValue, location: str) -> FrozenJsonMap:
    _finite_json(value, location)
    return _frozen_map(_parse_canonical_json(canonical_json_bytes(value), location), location)


def lexical_path(value: JsonValue, location: str) -> str:
    raw = text(value, location)
    if not os.path.isabs(raw):
        _fail(location, "must be an absolute historical path")
    return os.path.abspath(os.path.normpath(raw)).replace("\\", "/").casefold()


def validate_revision(
    value: JsonValue, band: Literal["CC", "CN"],
) -> FrozenJsonMap:
    revision = frozen(value, "execution spec numerical_revision")
    data = _closed(
        _plain_frozen(revision),
        "execution spec numerical_revision",
        {
            "schema_version", "band", "sources", "codec", "python",
            "dependencies", "optional_backends", "thread_environment",
        },
    )
    if data["schema_version"] != "sers-cpa-numerical-revision/v1" or data["band"] != band:
        _fail("execution spec numerical_revision", "has the wrong schema or band")
    identities: list[tuple[str, str]] = []
    for index, item in enumerate(_sequence(data["sources"], "numerical_revision.sources")):
        location = f"numerical_revision.sources[{index}]"
        source = _closed(item, location, {"path", "symbol", "sha256"})
        path = text(source["path"], f"{location}.path")
        parts = path.split("/")
        if (
            path.startswith("/") or "\\" in path or ":" in path
            or any(part in {"", ".", ".."} for part in parts)
            or parts[0] != "sers_core" or not path.endswith(".py")
        ):
            _fail(f"{location}.path", "must be a normalized sers_core Python path")
        symbol = optional_text(source["symbol"], f"{location}.symbol")
        digest(source["sha256"], f"{location}.sha256")
        identities.append((path, symbol or ""))
    if identities != sorted(set(identities)):
        _fail("numerical_revision.sources", "must be unique and canonically ordered")
    codec = _closed(
        data["codec"], "numerical_revision.codec",
        {"execution_schema", "identity_schema", "evidence_schema"},
    )
    expected_codec = {
        "execution_schema": _EXECUTION_SCHEMA,
        "identity_schema": _IDENTITY_SCHEMA,
        "evidence_schema": _CC_SCHEMA if band == "CC" else _CN_SCHEMA,
    }
    if codec != expected_codec:
        _fail("numerical_revision.codec", "does not name the exact evidence schemas")
    python = _closed(
        data["python"], "numerical_revision.python",
        {"implementation", "version", "cache_tag", "compiler", "platform", "machine"},
    )
    for name, item in python.items():
        text(item, f"numerical_revision.python.{name}")
    dependencies = data["dependencies"]
    if not isinstance(dependencies, Mapping) or set(dependencies) != _DEPENDENCIES:
        _fail("numerical_revision.dependencies", "must contain the exact dependency set")
    versions: dict[str, str | None] = {}
    for name in sorted(_DEPENDENCIES):
        row = _closed(
            dependencies[name], f"numerical_revision.dependencies.{name}",
            {"version", "build"},
        )
        versions[name] = optional_text(
            row["version"], f"numerical_revision.dependencies.{name}.version",
        )
        if name in _REQUIRED_DEPENDENCIES and versions[name] is None:
            _fail(f"numerical_revision.dependencies.{name}", "is required")
    backends = _closed(
        data["optional_backends"], "numerical_revision.optional_backends",
        {"numba", "pentapy"},
    )
    numba = _bool(backends["numba"], "numerical_revision.optional_backends.numba")
    pentapy = _bool(backends["pentapy"], "numerical_revision.optional_backends.pentapy")
    if numba and (versions["numba"] is None or versions["llvmlite"] is None):
        _fail("numerical_revision.optional_backends.numba", "lacks dependency metadata")
    if pentapy and versions["pentapy"] is None:
        _fail("numerical_revision.optional_backends.pentapy", "lacks dependency metadata")
    threads = data["thread_environment"]
    if not isinstance(threads, Mapping):
        _fail("numerical_revision.thread_environment", "must be an object")
    for key, item in threads.items():
        if key != "GOTO_NUM_THREADS" and not key.startswith(_THREAD_PREFIXES):
            _fail("numerical_revision.thread_environment", f"contains unknown key {key!r}")
        if not isinstance(item, str):
            _fail(f"numerical_revision.thread_environment.{key}", "must be a string")
    return revision
