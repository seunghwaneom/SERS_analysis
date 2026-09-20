"""Runtime and installed dependency observations for CPA revisions."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module, metadata, util
from importlib.machinery import ModuleSpec
import inspect
import json
import os
import platform
import sys
from types import ModuleType
from typing import Final

from ._cpa_evidence_schema import JsonValue, _fail
from .types import canonical_json_bytes


_DEPENDENCIES: Final = ("numpy", "scipy", "pybaselines", "numba", "llvmlite", "pentapy")
_REQUIRED: Final = frozenset(("numpy", "scipy", "pybaselines"))
_THREAD_PREFIXES: Final = (
    "OMP_", "OPENBLAS_", "MKL_", "BLIS_", "VECLIB_", "NUMEXPR_", "NUMBA_",
)


@dataclass(frozen=True, slots=True)
class RuntimeRevision:
    python: dict[str, JsonValue]
    dependencies: dict[str, JsonValue]
    optional_backends: dict[str, JsonValue]
    thread_environment: dict[str, JsonValue]


def _find_spec(name: str) -> ModuleSpec | None:
    return util.find_spec(name)


def _metadata_version(name: str) -> str:
    return metadata.version(name)


def _required_module(name: str) -> ModuleType:
    try:
        return import_module(name)
    except (ImportError, OSError) as exc:
        _fail("numerical_revision.dependencies", f"required dependency {name} cannot import: {exc}")


def _build_information(module: ModuleType) -> JsonValue:
    show_config = getattr(module, "show_config", None)
    if not callable(show_config):
        return None
    try:
        parameters = inspect.signature(show_config).parameters
    except (TypeError, ValueError):
        return None
    if "mode" not in parameters:
        return None
    value = show_config(mode="dicts")
    try:
        return json.loads(canonical_json_bytes(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        _fail(
            "numerical_revision.dependencies",
            f"{module.__name__} build information is not finite JSON: {exc}",
        )


def _dependency_observations() -> dict[str, JsonValue]:
    observations: dict[str, JsonValue] = {}
    for name in _DEPENDENCIES:
        present = _find_spec(name) is not None
        if not present:
            if name in _REQUIRED:
                _fail("numerical_revision.dependencies", f"required dependency {name} is absent")
            observations[name] = {"version": None, "build": None}
            continue
        module = _required_module(name) if name in _REQUIRED else None
        try:
            version = _metadata_version(name)
        except metadata.PackageNotFoundError:
            _fail(
                "numerical_revision.dependencies",
                f"installed dependency {name} has no distribution metadata",
            )
        if not isinstance(version, str) or not version.strip():
            _fail("numerical_revision.dependencies", f"dependency {name} has no version")
        build = _build_information(module) if name in ("numpy", "scipy") and module is not None else None
        observations[name] = {"version": version, "build": build}
    return observations


def _optional_backend_observations(
    dependencies: dict[str, JsonValue],
) -> dict[str, JsonValue]:
    compat = _required_module("pybaselines._compat")
    numba = getattr(compat, "_HAS_NUMBA", None)
    pentapy = getattr(compat, "_HAS_PENTAPY", None)
    if type(numba) is not bool or type(pentapy) is not bool:
        _fail("numerical_revision.optional_backends", "pybaselines backend flags are invalid")
    for active, names in ((numba, ("numba", "llvmlite")), (pentapy, ("pentapy",))):
        if active:
            for name in names:
                dependency = dependencies[name]
                if not isinstance(dependency, dict) or dependency["version"] is None:
                    _fail(
                        "numerical_revision.optional_backends",
                        f"active backend requires installed {name}",
                    )
                _required_module(name)
    return {"numba": numba, "pentapy": pentapy}


def _thread_environment() -> dict[str, JsonValue]:
    return {
        key: value
        for key, value in os.environ.items()
        if key == "GOTO_NUM_THREADS" or key.startswith(_THREAD_PREFIXES)
    }


def runtime_revision() -> RuntimeRevision:
    """Acquire exact current runtime, package, backend, and threading state."""
    dependencies = _dependency_observations()
    cache_tag = sys.implementation.cache_tag
    if not isinstance(cache_tag, str) or not cache_tag:
        _fail("numerical_revision.python.cache_tag", "is unavailable")
    return RuntimeRevision(
        python={
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "cache_tag": cache_tag,
            "compiler": platform.python_compiler(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        dependencies=dependencies,
        optional_backends=_optional_backend_observations(dependencies),
        thread_environment=_thread_environment(),
    )
