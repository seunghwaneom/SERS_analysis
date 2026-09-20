"""Raw working-source closure for CPA numerical revisions."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal, assert_never

from ._cpa_evidence_schema import JsonValue, _fail


type SourceEntry = dict[str, JsonValue]

_COMMON_FILES: Final = (
    "types", "config", "models", "preprocess", "fitters", "io", "constants",
    "nir_publication_types", "publication_aggregation", "publication_inference",
    "cpa_band", "cpa_batch_evidence", "_cpa_evidence_schema",
    "_cpa_evidence_values", "_cpa_evidence_band", "_cpa_cache_identity",
    "_cpa_cache_sources", "_cpa_cache_execution", "_cpa_cache_revision",
    "_cpa_cache_revision_sources", "_cpa_cache_runtime",
)
_CC_FILES: Final = ("_cpa_evidence_cc", "_cpa_evidence_cc_fit")
_CN_FILES: Final = (
    "pipeline", "candidate_discovery", "analysis", "_cpa_evidence_cn_fit",
    "_cpa_evidence_cn_inference", "_cpa_evidence_cn_matrix",
    "_cpa_evidence_cn_result", "_cpa_evidence_cn_validation",
)
_COMMON_SYMBOLS: Final = (
    ("batch_plan", ("_canonical_path", "_target_id", "_file_sha256")),
    ("_cpa_statistics_bindings", ("_binding", "_native_array")),
    ("_cpa_statistics_types", ("CPAStatisticsError", "fail")),
    ("spot_combination", ("spot_record_id", "spot_cohort_id", "_condition")),
    ("frozen_export", (
        "BandResultPayload", "_freeze_value", "_finite_or_none", "_thaw_value",
    )),
)
_CN_SYMBOLS: Final = (
    ("spot_combination", (
        "SpotCombinationSpec", "combine_spot_records", "build_spot_combination_spec",
    )),
    ("explorer_redesign", ("_analysis_config", "_runtime_provenance")),
    ("session_workflow", ("SessionWorkflow._run_pipeline",)),
    ("scenarios", (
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
    )),
)
_DEFINITIONS: Final = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _source_file(root: Path, module: str) -> tuple[str, bytes]:
    relative = f"sers_core/{module}.py"
    path = root / relative
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or not resolved.is_relative_to(root):
            _fail("numerical_revision.sources", f"{relative} is outside the workspace")
        return relative, resolved.read_bytes()
    except OSError as exc:
        _fail("numerical_revision.sources", f"required source {relative} is unavailable: {exc}")


def _definition(tree: ast.Module, symbol: str, relative: str) -> ast.AST:
    scope = tree.body
    selected: ast.AST | None = None
    parts = symbol.split(".")
    for index, part in enumerate(parts):
        matches = tuple(
            node for node in scope
            if isinstance(node, _DEFINITIONS) and node.name == part
        )
        if len(matches) != 1:
            _fail(
                "numerical_revision.sources",
                f"{relative}:{symbol} must resolve to exactly one definition",
            )
        selected = matches[0]
        if index < len(parts) - 1:
            if not isinstance(selected, ast.ClassDef):
                _fail("numerical_revision.sources", f"{relative}:{symbol} is not nested in a class")
            scope = selected.body
    if selected is None:
        _fail("numerical_revision.sources", f"{relative}:{symbol} is empty")
    return selected


def _line_offsets(payload: bytes) -> tuple[int, ...]:
    offsets = [0]
    for line in payload.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return tuple(offsets)


def _span(node: ast.AST, payload: bytes, offsets: tuple[int, ...]) -> tuple[int, int]:
    if not all(hasattr(node, name) for name in ("lineno", "col_offset", "end_lineno", "end_col_offset")):
        _fail("numerical_revision.sources", "required AST node has no exact source span")
    start = offsets[node.lineno - 1] + node.col_offset
    decorators = getattr(node, "decorator_list", ())
    if decorators:
        first = min(decorators, key=lambda item: (item.lineno, item.col_offset))
        decorator_start = offsets[first.lineno - 1] + first.col_offset
        if decorator_start == 0 or payload[decorator_start - 1:decorator_start] != b"@":
            _fail("numerical_revision.sources", "decorator span does not begin with raw @ bytes")
        start = decorator_start - 1
    end = offsets[node.end_lineno - 1] + node.end_col_offset
    return start, end


def _import_bindings(tree: ast.Module, definition: ast.AST) -> tuple[ast.AST, ...]:
    loaded = {
        node.id for node in ast.walk(definition)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    bindings: list[ast.AST] = []
    imports: tuple[ast.Import | ast.ImportFrom, ...] = tuple(
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    for node in imports:
        match node:
            case ast.Import():
                names = {alias.asname or alias.name.split(".", 1)[0] for alias in node.names}
            case ast.ImportFrom():
                names = {alias.asname or alias.name for alias in node.names if alias.name != "*"}
            case unreachable:
                assert_never(unreachable)
        if loaded & names:
            bindings.append(node)
    return tuple(bindings)


def _symbol_sha256(payload: bytes, relative: str, symbol: str) -> str:
    try:
        tree = ast.parse(payload, filename=relative)
    except (SyntaxError, ValueError) as exc:
        _fail("numerical_revision.sources", f"cannot parse {relative}: {exc}")
    definition = _definition(tree, symbol, relative)
    offsets = _line_offsets(payload)
    spans = {_span(definition, payload, offsets)}
    spans.update(_span(node, payload, offsets) for node in _import_bindings(tree, definition))
    digest = sha256()
    for start, end in sorted(spans):
        raw = payload[start:end]
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def source_revision(
    band: Literal["CC", "CN"],
    workspace: Path,
) -> list[SourceEntry]:
    """Hash the exact closed current-file closure for one numerical band."""
    try:
        root = workspace.expanduser().resolve(strict=True)
    except OSError as exc:
        _fail("numerical_revision.workspace", f"is unavailable: {exc}")
    if not root.is_dir():
        _fail("numerical_revision.workspace", "must be a directory")
    files = _COMMON_FILES + (_CC_FILES if band == "CC" else _CN_FILES)
    symbols = _COMMON_SYMBOLS + (_CN_SYMBOLS if band == "CN" else ())
    modules = dict.fromkeys((*files, *(module for module, _names in symbols)))
    loaded = {module: _source_file(root, module) for module in modules}
    entries: list[SourceEntry] = []
    for module in files:
        relative, payload = loaded[module]
        entries.append({"path": relative, "symbol": None, "sha256": sha256(payload).hexdigest()})
    for module, names in symbols:
        relative, payload = loaded[module]
        entries.extend(
            {"path": relative, "symbol": symbol, "sha256": _symbol_sha256(payload, relative, symbol)}
            for symbol in names
        )
    entries.sort(key=lambda item: (str(item["path"]), str(item["symbol"] or "")))
    identities = tuple((item["path"], item["symbol"]) for item in entries)
    if len(identities) != len(set(identities)):
        _fail("numerical_revision.sources", "declared source entries are not unique")
    return entries
