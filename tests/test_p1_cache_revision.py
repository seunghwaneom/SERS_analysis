from __future__ import annotations

from hashlib import sha256
from importlib import import_module, metadata, util
from importlib.machinery import ModuleSpec
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from types import ModuleType

import pytest

from sers_core.types import canonical_json_bytes


_COMMON_FILES = (
    "types", "config", "models", "preprocess", "fitters", "io", "constants",
    "nir_publication_types", "publication_aggregation", "publication_inference",
    "cpa_band", "cpa_batch_evidence", "_cpa_evidence_schema",
    "_cpa_evidence_values", "_cpa_evidence_band", "_cpa_cache_identity",
    "_cpa_cache_sources", "_cpa_cache_execution", "_cpa_cache_revision",
    "_cpa_cache_revision_sources", "_cpa_cache_runtime",
)
_CC_FILES = ("_cpa_evidence_cc", "_cpa_evidence_cc_fit")
_CN_FILES = (
    "pipeline", "candidate_discovery", "analysis", "_cpa_evidence_cn_fit",
    "_cpa_evidence_cn_inference", "_cpa_evidence_cn_matrix",
    "_cpa_evidence_cn_result", "_cpa_evidence_cn_validation",
)
_COMMON_SYMBOLS = {
    "batch_plan": ("_canonical_path", "_target_id", "_file_sha256"),
    "_cpa_statistics_bindings": ("_binding", "_native_array"),
    "_cpa_statistics_types": ("CPAStatisticsError", "fail"),
    "spot_combination": ("spot_record_id", "spot_cohort_id", "_condition"),
    "frozen_export": ("BandResultPayload", "_freeze_value", "_finite_or_none", "_thaw_value"),
}
_CN_SYMBOLS = {
    "spot_combination": (
        "SpotCombinationSpec", "combine_spot_records", "build_spot_combination_spec",
    ),
    "explorer_redesign": ("_analysis_config", "_runtime_provenance"),
    "session_workflow": ("SessionWorkflow._run_pipeline",),
    "scenarios": (
        "_staged_plain", "analysis_plan_to_dict", "_required", "_mapping",
        "_closed_mapping", "_boolean", "_sequence", "_string", "_integer",
        "_number", "_optional_number", "_pair", "_strings", "_baseline_from_dict",
        "_challengers_from_dict", "_region_search_from_dict", "_discovery_from_dict",
        "_profile_from_dict", "_observation_from_dict", "_candidate_from_dict",
        "_candidate_set_from_dict", "_record_content_digest_from_dict",
        "_region_from_dict", "_choice_from_dict", "_residual_from_dict",
        "_center_covariance_order_entry_from_dict", "_center_covariance_from_dict",
        "_matrix_fit_provenance_from_dict", "_assessment_from_dict",
        "_recommendation_from_dict", "_decision_from_dict",
        "_deserialize_analysis_plan", "analysis_plan_from_dict",
    ),
}


def _factory():
    try:
        module = import_module("sers_core._cpa_cache_revision")
    except ModuleNotFoundError:
        module = None
    factory = None if module is None else getattr(module, "snapshot_numerical_revision", None)
    assert callable(factory), "snapshot_numerical_revision production callable is absent"
    return factory


def _plain(value):
    return json.loads(canonical_json_bytes(value))


def _expected_entries(band: str) -> set[tuple[str, str | None]]:
    files = _COMMON_FILES + (_CC_FILES if band == "CC" else _CN_FILES)
    entries = {(f"sers_core/{name}.py", None) for name in files}
    symbols = dict(_COMMON_SYMBOLS)
    if band == "CN":
        symbols = {name: values + _CN_SYMBOLS.get(name, ()) for name, values in symbols.items()}
        symbols.update({name: values for name, values in _CN_SYMBOLS.items() if name not in symbols})
    entries.update(
        (f"sers_core/{module}.py", symbol)
        for module, names in symbols.items()
        for symbol in names
    )
    return entries


def _copy_declared_workspace(root: Path, destination: Path, snapshots) -> Path:
    paths = {
        item["path"]
        for snapshot in snapshots
        for item in _plain(snapshot)["sources"]
    }
    for relative in paths:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    return destination


def test_working_bytes_and_private_codecs_change_revision(tmp_path: Path) -> None:
    # Given: actual current source bytes, runtime, and private evidence constants.
    snapshot = _factory()
    root = Path(__file__).resolve().parents[1]
    cc = snapshot("CC")
    cn = snapshot("CN")
    cc_plain = _plain(cc)
    codecs = import_module("sers_core._cpa_evidence_schema")
    source_rows = cc_plain["sources"]
    whole = next(row for row in source_rows if row["path"] == "sers_core/cpa_band.py" and row["symbol"] is None)

    # When: copied working and private-codec bytes change independently.
    copied = _copy_declared_workspace(root, tmp_path / "working-copy", (cc, cn))
    before = snapshot("CC", workspace=copied)
    changed_path = copied / "sers_core/cpa_band.py"
    original_bytes = changed_path.read_bytes()
    changed_path.write_bytes(original_bytes + b"\n# c3 copied-byte probe\n")
    after = snapshot("CC", workspace=copied)
    changed_path.write_bytes(original_bytes)
    schema_path = copied / "sers_core/_cpa_evidence_schema.py"
    schema_bytes = schema_path.read_bytes()
    assert schema_bytes.count(b"sers-cpa-cc-evidence/v1") == 1
    schema_path.write_bytes(schema_bytes.replace(b"sers-cpa-cc-evidence/v1", b"sers-cpa-cc-evidence/v2"))
    codec_changed = snapshot("CC", workspace=copied)

    # Then: bytes are independently hashed, codecs are actual, and both changes invalidate.
    assert whole["sha256"] == sha256((root / whole["path"]).read_bytes()).hexdigest()
    assert cc_plain["codec"] == {
        "execution_schema": codecs._EXECUTION_SCHEMA,
        "identity_schema": codecs._IDENTITY_SCHEMA,
        "evidence_schema": codecs._CC_SCHEMA,
    }
    assert _plain(cn)["codec"]["evidence_schema"] == codecs._CN_SCHEMA
    assert before != after
    assert before != codec_changed


def test_current_adapters_and_input_factories_are_bound(tmp_path: Path) -> None:
    # Given: both actual per-band manifests and a copied complete declared closure.
    snapshot = _factory()
    root = Path(__file__).resolve().parents[1]
    cc = snapshot("CC")
    cn = snapshot("CN")
    copied = _copy_declared_workspace(root, tmp_path / "adapter-copy", (cc, cn))

    # When: a relevant imported binding for a named raw-byte symbol changes.
    binding_file = copied / "sers_core/batch_plan.py"
    raw = binding_file.read_bytes()
    assert raw.count(b"import hashlib\n") == 1
    binding_file.write_bytes(raw.replace(b"import hashlib\n", b"import hashlib as hashlib\n"))
    changed = snapshot("CC", workspace=copied)

    # Then: the exact closed adapters/factories exist once and import bytes are bound.
    for band, revision in (("CC", cc), ("CN", cn)):
        rows = _plain(revision)["sources"]
        pairs = [(row["path"], row["symbol"]) for row in rows]
        assert set(pairs) == _expected_entries(band)
        assert pairs == sorted(set(pairs), key=lambda item: (item[0], item[1] or ""))
    before_rows = {(row["path"], row["symbol"]): row["sha256"] for row in _plain(cc)["sources"]}
    after_rows = {(row["path"], row["symbol"]): row["sha256"] for row in _plain(changed)["sources"]}
    assert after_rows[("sers_core/batch_plan.py", "_file_sha256")] != before_rows[("sers_core/batch_plan.py", "_file_sha256")]


def test_runtime_versions_builds_and_threads_change_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: the actual interpreter, package metadata, build APIs, backend flags, and environment.
    snapshot = _factory()
    runtime = import_module("sers_core._cpa_cache_runtime")
    baseline = _plain(snapshot("CC"))
    dependencies = baseline["dependencies"]
    prefixes = ("OMP_", "OPENBLAS_", "MKL_", "BLIS_", "VECLIB_", "NUMEXPR_", "NUMBA_")

    # When: each runtime acquisition seam independently observes a changed value.
    original_version = runtime._metadata_version
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_metadata_version", lambda name: "c3-version" if name == "numpy" else original_version(name))
        version_changed = snapshot("CC")
    original_build = runtime._build_information
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_build_information", lambda module: {"c3": "build"} if module.__name__ == "scipy" else original_build(module))
        build_changed = snapshot("CC")
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_thread_environment", lambda: {"OMP_C3_REVISION_PROBE": "7"})
        thread_changed = snapshot("CC")

    # Then: actual observations are complete and every changed observation invalidates.
    for name in ("numpy", "scipy", "pybaselines", "numba", "llvmlite", "pentapy"):
        assert set(dependencies[name]) == {"version", "build"}
        expected = metadata.version(name) if util.find_spec(name) is not None else None
        assert dependencies[name]["version"] == expected
    assert dependencies["numpy"]["build"] is not None
    assert dependencies["scipy"]["build"] is not None
    compat = import_module("pybaselines._compat")
    assert baseline["optional_backends"] == {
        "numba": compat._HAS_NUMBA, "pentapy": compat._HAS_PENTAPY,
    }
    if compat._HAS_NUMBA:
        assert dependencies["llvmlite"]["version"] is not None
    assert baseline["python"] == {
        "implementation": platform.python_implementation(), "version": platform.python_version(),
        "cache_tag": sys.implementation.cache_tag, "compiler": platform.python_compiler(),
        "platform": platform.platform(), "machine": platform.machine(),
    }
    assert baseline["thread_environment"] == {
        key: value for key, value in os.environ.items()
        if key == "GOTO_NUM_THREADS" or key.startswith(prefixes)
    }
    assert len({canonical_json_bytes(item) for item in (baseline, version_changed, build_changed, thread_changed)}) == 4


def test_missing_dependencies_refuse_and_renderers_do_not_invalidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid copied closure plus one explicitly excluded renderer file.
    snapshot = _factory()
    runtime = import_module("sers_core._cpa_cache_runtime")
    root = Path(__file__).resolve().parents[1]
    cc = snapshot("CC")
    cn = snapshot("CN")
    copied = _copy_declared_workspace(root, tmp_path / "refusal-copy", (cc, cn))
    renderer = copied / "sers_core/plotting.py"
    shutil.copy2(root / "sers_core/plotting.py", renderer)
    stable = snapshot("CN", workspace=copied)

    # When: excluded bytes change, then required source/symbol/dependency evidence is removed.
    renderer.write_bytes(renderer.read_bytes() + b"\n# excluded renderer probe\n")
    missing_path = copied / "sers_core/types.py"
    missing_bytes = missing_path.read_bytes()
    missing_path.unlink()
    with pytest.raises(ValueError):
        snapshot("CC", workspace=copied)
    missing_path.write_bytes(missing_bytes)
    batch_path = copied / "sers_core/batch_plan.py"
    batch_bytes = batch_path.read_bytes()
    batch_path.write_bytes(batch_bytes + b"\ndef _target_id(path):\n    return path\n")
    with pytest.raises(ValueError):
        snapshot("CC", workspace=copied)
    batch_path.write_bytes(batch_bytes)
    original_find = runtime._find_spec
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_find_spec", lambda name: None if name == "numpy" else original_find(name))
        with pytest.raises(ValueError):
            snapshot("CC")
    original_version = runtime._metadata_version

    def missing_optional_metadata(name: str) -> str:
        if name == "numba":
            raise metadata.PackageNotFoundError(name)
        return original_version(name)

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_metadata_version", missing_optional_metadata)
        with pytest.raises(ValueError):
            snapshot("CC")

    # Then: renderer-only changes are stable while absent required evidence refuses.
    assert snapshot("CN", workspace=copied) == stable


@pytest.mark.parametrize(("active", "version"), ((False, "99.0-c3-policy"), (True, "99.0-c3-policy"), (True, None)))
def test_optional_backend_policy(monkeypatch: pytest.MonkeyPatch, active: bool, version: str | None) -> None:
    snapshot = _factory()
    runtime = import_module("sers_core._cpa_cache_runtime")
    compat = import_module("pybaselines._compat")
    original_find = runtime._find_spec
    original_version = runtime._metadata_version
    original_import = runtime.import_module

    def dependency_import(name: str) -> ModuleType:
        if name == "pentapy":
            raise ImportError("c3 selected optional backend cannot import")
        return original_import(name)

    # Given: observed inactive/active state and an absent or broken optional package.
    monkeypatch.setattr(compat, "_HAS_NUMBA", False)
    monkeypatch.setattr(compat, "_HAS_PENTAPY", active)
    monkeypatch.setattr(runtime, "_find_spec", lambda name: (ModuleSpec(name, loader=None) if version is not None else None) if name == "pentapy" else original_find(name))
    monkeypatch.setattr(runtime, "_metadata_version", lambda name: version if name == "pentapy" else original_version(name))
    monkeypatch.setattr(runtime, "import_module", dependency_import)
    # When / Then: active failures refuse; inactive metadata remains recorded.
    if active:
        with pytest.raises(ValueError, match="pentapy"):
            snapshot("CC")
    else:
        revision = _plain(snapshot("CC"))
        assert revision["optional_backends"]["pentapy"] is False
        assert revision["dependencies"]["pentapy"]["version"] == version


def test_public_factories_are_available() -> None:
    # Given: the only supported CPA cache facade.
    facade = import_module("sers_core.cpa_batch_cache")
    names = (
        "snapshot_numerical_revision", "cc_execution_spec", "cn_execution_spec",
        "cc_unit_identity", "cn_unit_identity",
    )

    # When: callers resolve all five factories through that facade.
    missing = tuple(name for name in names if not callable(getattr(facade, name, None)))

    # Then: no caller needs a private producer import.
    assert not missing, f"public CPA cache factories are absent: {missing}"
