from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import ntpath
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
import secrets
import shutil
import struct
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping
from urllib.parse import unquote, urlsplit
import zlib

from .reporting import (
    REPORT_MANIFEST_SCHEMA_VERSION,
    ReportManifestView,
    all_data_summary_to_png,
    load_report_manifest,
    resolve_report_output_path,
)
from .types import AnalysisResult

FIXED_SERS_ROOT = Path(r"D:\Google\KAIST\_CCM\SERS")
DEFAULT_RUNS_FOLDER = "SERS/Analyses/NIR"
BUNDLE_TYPE = "sers-analysis-record-bundle"
RECORD_TYPE = "sers-analysis-record"
CONTENT_SCHEMA_VERSION = "sers-recording-content/v2"
BUNDLE_SCHEMA_VERSION = "sers-recording-bundle/v2"
RECORD_SCHEMA_VERSION = "sers-analysis-record/v2"
_LEGACY_CONTENT_SCHEMA_VERSION = "sers-recording-content/v1"
_LEGACY_BUNDLE_SCHEMA_VERSION = "sers-recording-bundle/v1"
_LEGACY_RECORD_SCHEMA_VERSION = "sers-analysis-record/v1"
CONTENT_TYPE = "sers-recording-content"
REDACTION_SENTINEL = "[REDACTED_OUTSIDE_SERS_ROOT]"
MANAGED_ASSET_DIRS = ("folder_spectra", "spot_voltage", "metal_voltage", "compound_voltage")
RecordingStatus = Literal["recorded", "not_configured", "failed"]

_WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_PATH_FIELD_NAMES = {"base_dir", "output_dir", "filepath", "filepaths", "path", "paths", "source_path", "source_paths"}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_FORBIDDEN_NOTEBOOK_CALLS = ("all_data_summary_to_png", "export_and_record_nir", "publish_completed_export", "run_analysis")
_PATH_START_RE = re.compile(
    r"(?P<http>(?i:https?://)\S+)"
    r"|(?P<path>(?<!\w)(?i:file://)"
    r"|(?<!:)(?:\\\\|//)(?=\S)"
    r"|(?<!\w)[A-Za-z]:(?=[^\s\x00]*[\\/])"
    r"|(?<![\w.])(?:\.\.[\\/])+(?=\S)"
    r"|(?<![\w\\.])\\(?=[^\W_])"
    r"|(?<![\w:/.])/(?!/)(?=\S))"
)
_MAX_PNG_BYTES = 64 * 1024 * 1024
_MAX_PNG_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_PNG_TEXT_BYTES = 1024 * 1024
_MAX_PNG_AGGREGATE_TEXT_BYTES = 2 * 1024 * 1024
_MAX_PNG_TEXT_FIELDS = 128
_HASH_BLOCK_BYTES = 64 * 1024
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_OBSIDIAN_LINK_RE = re.compile(r"!?\[\[([^\]]+)\]\]")


class ReportDestinationError(ValueError):
    """Raised before reporting when the resolved output is protected."""


class RecordingError(RuntimeError):
    """Location-only publication failure safe to surface to callers."""

    def __init__(self, code: str, location: str) -> None:
        self.code = code
        self.location = location
        super().__init__(f"{code} at {location}")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _random_event_token() -> str:
    return secrets.token_hex(8)


def _canonicalize_path(path: Path) -> Path:
    return path.resolve(strict=False)


def _volume_identity(path: Path) -> str:
    canonical = path.resolve(strict=False)
    if canonical.drive:
        return os.path.normcase(canonical.drive)
    probe = canonical
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return f"device:{probe.stat().st_dev}"


def _promote_directory(source: Path, destination: Path) -> None:
    os.rename(source, destination)


@dataclass(frozen=True, slots=True)
class RecordingContext:
    """Stateless recording inputs and injectable filesystem/time probes."""

    environment: Mapping[str, str] | None = None
    privacy_root: str | Path = FIXED_SERS_ROOT
    clock: Callable[[], datetime] = _utc_now
    event_token_factory: Callable[[], str] = _random_event_token
    canonicalize: Callable[[Path], Path] = _canonicalize_path
    volume_identity: Callable[[Path], str] = _volume_identity
    promote_directory: Callable[[Path, Path], None] = _promote_directory


@dataclass(frozen=True, slots=True)
class NIRExportRequest:
    """One report/record operation for an already completed resolved analysis."""

    base_dir: str
    completed_result: AnalysisResult
    output_dir: str | Path | None = None
    output_root: str | Path | None = None
    save_scope: str = "selected"
    group: str = "all"
    generated_at: str | None = None
    cancel_check: Callable[[], bool] | None = None


@dataclass(frozen=True, slots=True)
class NIRExportOutcome:
    report_manifest: dict[str, Any]
    recording_status: RecordingStatus
    recording_path: str | None
    recording_message: str


@dataclass(frozen=True, slots=True)
class RecordingTarget:
    vault_root: Path
    runs_root: Path
    runs_relative: PurePosixPath


@dataclass(frozen=True, slots=True)
class PublishedExportRecord:
    final_path: Path
    vault_relative_path: str
    run_id: str
    content_id: str
    recorded_at: str


@dataclass(frozen=True, slots=True)
class _RecordingResolution:
    target: RecordingTarget | None
    vault_root: Path | None
    runs_root: Path | None
    message: str


@dataclass(frozen=True, slots=True)
class _Asset:
    kind: str
    source_path: Path
    relative_path: PurePosixPath
    byte_size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    manifest_path: Path
    manifest_sha256: str
    assets: tuple[_Asset, ...]


def _context(context: RecordingContext | None) -> RecordingContext:
    return context if context is not None else RecordingContext()


def _canonical(path: str | Path, context: RecordingContext) -> Path:
    return Path(context.canonicalize(Path(path)))


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _same_path(left: Path, right: Path) -> bool:
    return _path_key(left) == _path_key(right)


def _is_descendant(path: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((_path_key(path), _path_key(parent))) == _path_key(parent)
    except ValueError:
        return False


def _is_local_path(path: Path) -> bool:
    text = str(path)
    return not text.startswith(("\\\\", "//")) and not PureWindowsPath(text).drive.startswith("\\\\")


def _windows_path_within(path_text: str, root_text: str) -> str | None:
    path = ntpath.normpath(path_text.replace("/", "\\"))
    root = ntpath.normpath(root_text.replace("/", "\\"))
    try:
        if ntpath.commonpath((ntpath.normcase(path), ntpath.normcase(root))) != ntpath.normcase(root):
            return None
    except ValueError:
        return None
    relative = ntpath.relpath(path, root)
    return "" if relative == "." else relative.replace("\\", "/")


def _posix_path_within(path_text: str, root_text: str) -> str | None:
    path = posixpath.normpath(path_text)
    root = posixpath.normpath(root_text)
    try:
        if posixpath.commonpath((path, root)) != root:
            return None
    except ValueError:
        return None
    relative = posixpath.relpath(path, root)
    return "" if relative == "." else relative


def _decode_file_uri(value: str) -> str:
    parsed = urlsplit(value)
    path = unquote(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return "\\\\" + parsed.netloc + path.replace("/", "\\")
    if re.match(r"^/[A-Za-z]:/", path):
        path = path[1:]
    return path


def sanitize_path_value(value: str | Path, privacy_root: str | Path = FIXED_SERS_ROOT) -> str:
    """Normalize a typed path, retaining only safe report-relative values."""

    text = str(value).strip()
    if not text or text == REDACTION_SENTINEL or text.lower().startswith(("http://", "https://")):
        return text
    candidate = _decode_file_uri(text) if text.lower().startswith("file://") else text
    if not candidate.startswith("\\\\"):
        candidate = candidate.replace("\\\\", "\\")
    root_text = str(privacy_root)
    candidate_is_windows = bool(re.match(r"^[A-Za-z]:[\\/]", candidate)) or candidate.startswith(("\\\\", "//"))
    root_is_windows = bool(re.match(r"^[A-Za-z]:[\\/]", root_text)) or root_text.startswith(("\\\\", "//"))
    if candidate_is_windows:
        if root_is_windows:
            relative = _windows_path_within(candidate, root_text)
            if relative is not None:
                return relative or "."
        return REDACTION_SENTINEL
    if posixpath.isabs(candidate):
        if not root_is_windows:
            relative = _posix_path_within(candidate, root_text.replace("\\", "/"))
            if relative is not None:
                return relative or "."
        return REDACTION_SENTINEL
    windows_candidate = PureWindowsPath(candidate)
    if windows_candidate.drive or windows_candidate.root:
        return REDACTION_SENTINEL
    relative_candidate = candidate.replace("\\", "/")
    if ".." in PurePosixPath(relative_candidate).parts:
        return REDACTION_SENTINEL
    normalized = posixpath.normpath(relative_candidate)
    return "." if normalized == "." else normalized


def sanitize_free_text(value: str, privacy_root: str | Path = FIXED_SERS_ROOT) -> str:
    """Fail closed from the first recognized filesystem path start."""

    if not value or value == REDACTION_SENTINEL:
        return value
    offset = 0
    while match := _PATH_START_RE.search(value, offset):
        if match.lastgroup == "path":
            return value[:match.start()] + REDACTION_SENTINEL
        offset = match.end()
    return value


def _is_path_field(name: str) -> bool:
    lowered = name.lower()
    return lowered in _PATH_FIELD_NAMES or lowered.endswith(("_path", "_paths", "_dir"))


def _sanitize_structure(value: Any, privacy_root: str | Path, *, path_field: bool = False) -> Any:
    if isinstance(value, Mapping):
        return {
            sanitize_free_text(str(key), privacy_root): _sanitize_structure(child, privacy_root, path_field=_is_path_field(str(key)))
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_structure(item, privacy_root, path_field=path_field) for item in value]
    if isinstance(value, Path):
        return sanitize_path_value(value, privacy_root)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return sanitize_path_value(value, privacy_root) if path_field else sanitize_free_text(value, privacy_root)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _sanitize_structure(item(), privacy_root, path_field=path_field)
        except (TypeError, ValueError):
            pass
    return sanitize_free_text(str(value), privacy_root)


def _strict_json_loads(text: str, location: str) -> Any:
    def reject_constant(_: str) -> None:
        raise ValueError
    try:
        return json.loads(text, parse_constant=reject_constant)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RecordingError("invalid_json", location) from exc


def _json_text(value: Any, *, compact: bool = False) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":") if compact else None, indent=None if compact else 2, allow_nan=False)


def _sha256_file(path: Path, location: str, *, max_bytes: int | None = None) -> tuple[int, str]:
    digest = hashlib.sha256()
    byte_size = 0
    try:
        with path.open("rb") as source:
            while block := source.read(_HASH_BLOCK_BYTES):
                byte_size += len(block)
                if max_bytes is not None and byte_size > max_bytes:
                    raise RecordingError("png_too_large", location)
                digest.update(block)
    except RecordingError:
        raise
    except OSError as exc:
        raise RecordingError("unreadable_artifact", location) from exc
    if byte_size == 0:
        raise RecordingError("empty_artifact", location)
    return byte_size, digest.hexdigest()


def _normalized_runs_folder(raw_value: str) -> PurePosixPath | None:
    value = raw_value.strip().replace("\\", "/")
    if not value or value.startswith("/") or value.endswith("/") or "//" in value:
        return None
    if PureWindowsPath(value).is_absolute() or PureWindowsPath(value).drive or PurePosixPath(value).is_absolute():
        return None
    parts = value.split("/")
    for component in parts:
        if component in {"", ".", ".."} or component != component.rstrip(" ."):
            return None
        if any(ord(character) < 32 or character in '<>:"/\\|?*' for character in component):
            return None
        if component.rstrip(" .").split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
            return None
    return PurePosixPath(*parts)


def _resolve_recording(source_path: str | Path, context: RecordingContext) -> _RecordingResolution:
    environment = os.environ if context.environment is None else context.environment
    explicit_vault = environment.get("SERS_OBSIDIAN_VAULT")
    vault_root: Path | None = None
    if explicit_vault is not None:
        explicit_vault = explicit_vault.strip()
        if not explicit_vault:
            return _RecordingResolution(None, None, None, "Recording is not configured: the explicit vault value is empty.")
        candidate = _canonical(explicit_vault, context)
        if not candidate.is_dir() or not (candidate / ".obsidian").is_dir():
            return _RecordingResolution(None, None, None, "Recording is not configured: the explicit vault must be an existing directory containing .obsidian.")
        vault_root = candidate
    else:
        privacy_root = _canonical(context.privacy_root, context)
        source = _canonical(source_path, context)
        start = source if _is_descendant(source, privacy_root) and not source.is_file() else privacy_root
        if _is_descendant(source, privacy_root) and source.is_file():
            start = source.parent
        current = start
        while current.parent != current:
            if current.is_dir() and (current / ".obsidian").is_dir():
                vault_root = current
                break
            current = current.parent
        if vault_root is None:
            return _RecordingResolution(None, None, None, "Recording is not configured: set SERS_OBSIDIAN_VAULT to a vault containing .obsidian.")
    explicit_runs = environment.get("SERS_OBSIDIAN_RUNS_FOLDER")
    runs_relative = _normalized_runs_folder(explicit_runs if explicit_runs is not None else DEFAULT_RUNS_FOLDER)
    if runs_relative is None:
        return _RecordingResolution(None, vault_root, None, "Recording is not configured: SERS_OBSIDIAN_RUNS_FOLDER must be a safe relative path.")
    runs_root = _canonical(vault_root.joinpath(*runs_relative.parts), context)
    if not _is_descendant(runs_root, vault_root) or _same_path(runs_root, vault_root):
        return _RecordingResolution(None, vault_root, runs_root, "Recording is not configured: the runs folder must remain inside the vault.")
    return _RecordingResolution(RecordingTarget(vault_root, runs_root, runs_relative), vault_root, runs_root, "Recording target resolved.")


def _has_supported_marker(directory: str | Path) -> bool:
    """Return whether a directory contains a fully valid explicit v2 bundle marker."""

    try:
        view = load_recording_bundle(Path(directory) / "bundle_manifest.json")
    except (OSError, UnicodeError, RecordingError):
        return False
    return not view.is_legacy and view["type"] == BUNDLE_TYPE


def preflight_report_destination(
    resolved_output: str | Path,
    *,
    vault_root: str | Path | None = None,
    runs_root: str | Path | None = None,
    context: RecordingContext | None = None,
) -> Path:
    """Canonicalize and reject only protected exact destinations/ancestors."""

    active_context = _context(context)
    output = _canonical(resolved_output, active_context)
    canonical_vault = _canonical(vault_root, active_context) if vault_root is not None else None
    canonical_runs = _canonical(runs_root, active_context) if runs_root is not None else None
    if output.is_dir() and (output / ".obsidian").is_dir():
        raise ReportDestinationError("The resolved report destination is a protected vault root.")
    if canonical_vault is not None and _same_path(output, canonical_vault):
        raise ReportDestinationError("The resolved report destination is a protected vault root.")
    if canonical_runs is not None and _same_path(output, canonical_runs):
        raise ReportDestinationError("The resolved report destination is the protected recording runs root.")
    bound = canonical_vault if canonical_vault is not None and _is_descendant(output, canonical_vault) else None
    current = output
    while True:
        if current.is_dir() and _has_supported_marker(current):
            raise ReportDestinationError("The resolved report destination is inside a supported published recording.")
        if (bound is not None and _same_path(current, bound)) or current.parent == current:
            break
        current = current.parent
    return output


def _bounded_png_payload(path: Path, location: str) -> bytes:
    try:
        if path.stat().st_size > _MAX_PNG_BYTES:
            raise RecordingError("png_too_large", location)
        with path.open("rb") as source:
            payload = source.read(_MAX_PNG_BYTES + 1)
    except RecordingError:
        raise
    except OSError as exc:
        raise RecordingError("unreadable_png", location) from exc
    if len(payload) > _MAX_PNG_BYTES:
        raise RecordingError("png_too_large", location)
    return payload


def _bounded_png_text_decompress(payload: bytes, location: str) -> bytes:
    decompressor = zlib.decompressobj()
    text = decompressor.decompress(payload, _MAX_PNG_TEXT_BYTES + 1)
    if len(text) > _MAX_PNG_TEXT_BYTES or decompressor.unconsumed_tail:
        raise RecordingError("png_text_too_large", location)
    text += decompressor.flush(_MAX_PNG_TEXT_BYTES - len(text) + 1)
    if len(text) > _MAX_PNG_TEXT_BYTES:
        raise RecordingError("png_text_too_large", location)
    if not decompressor.eof or decompressor.unused_data:
        raise ValueError
    return text


def _read_png_text_fields(path: Path, location: str) -> list[tuple[str, str]]:
    payload = _bounded_png_payload(path, location)
    if not payload.startswith(_PNG_SIGNATURE):
        raise RecordingError("malformed_png", location)
    fields: list[tuple[str, str]] = []
    aggregate_metadata_bytes = 0
    offset = len(_PNG_SIGNATURE)
    saw_end = False
    while offset < len(payload):
        if offset + 12 > len(payload):
            raise RecordingError("malformed_png", location)
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        if length > _MAX_PNG_CHUNK_BYTES:
            raise RecordingError("png_chunk_too_large", location)
        data_start, data_end = offset + 8, offset + 8 + length
        chunk_end = data_end + 4
        if chunk_end > len(payload):
            raise RecordingError("malformed_png", location)
        chunk_data = payload[data_start:data_end]
        if (zlib.crc32(chunk_data, zlib.crc32(chunk_type)) & 0xFFFFFFFF) != struct.unpack(">I", payload[data_end:chunk_end])[0]:
            raise RecordingError("malformed_png", location)
        chunk_name = chunk_type.decode("ascii", errors="replace")
        field: tuple[str, str] | None = None
        field_size = 0
        try:
            if chunk_type in {b"tEXt", b"zTXt", b"iTXt"} and len(fields) >= _MAX_PNG_TEXT_FIELDS:
                raise RecordingError("png_text_field_limit", f"{location}/{chunk_name}")
            if chunk_type == b"tEXt":
                keyword, text_bytes = chunk_data.split(b"\x00", 1)
                if len(text_bytes) > _MAX_PNG_TEXT_BYTES:
                    raise RecordingError("png_text_too_large", f"{location}/{chunk_name}")
                field_size = len(keyword) + len(text_bytes)
                if aggregate_metadata_bytes + field_size > _MAX_PNG_AGGREGATE_TEXT_BYTES:
                    raise RecordingError("png_text_aggregate_too_large", f"{location}/{chunk_name}")
                field = keyword.decode("latin-1"), text_bytes.decode("latin-1")
            elif chunk_type == b"zTXt":
                keyword, remainder = chunk_data.split(b"\x00", 1)
                if not remainder or remainder[0] != 0:
                    raise ValueError
                text_bytes = _bounded_png_text_decompress(remainder[1:], f"{location}/{chunk_name}")
                field_size = len(keyword) + len(text_bytes)
                if aggregate_metadata_bytes + field_size > _MAX_PNG_AGGREGATE_TEXT_BYTES:
                    raise RecordingError("png_text_aggregate_too_large", f"{location}/{chunk_name}")
                field = keyword.decode("latin-1"), text_bytes.decode("latin-1")
            elif chunk_type == b"iTXt":
                keyword, remainder = chunk_data.split(b"\x00", 1)
                if len(remainder) < 2:
                    raise ValueError
                compressed, method = remainder[0], remainder[1]
                if compressed not in {0, 1} or method != 0:
                    raise ValueError
                language, remainder = remainder[2:].split(b"\x00", 1)
                translated, text_bytes = remainder.split(b"\x00", 1)
                if compressed:
                    text_bytes = _bounded_png_text_decompress(text_bytes, f"{location}/{chunk_name}")
                elif len(text_bytes) > _MAX_PNG_TEXT_BYTES:
                    raise RecordingError("png_text_too_large", f"{location}/{chunk_name}")
                field_size = len(keyword) + len(language) + len(translated) + len(text_bytes)
                if aggregate_metadata_bytes + field_size > _MAX_PNG_AGGREGATE_TEXT_BYTES:
                    raise RecordingError("png_text_aggregate_too_large", f"{location}/{chunk_name}")
                language.decode("ascii")
                translated.decode("utf-8")
                field = keyword.decode("latin-1"), text_bytes.decode("utf-8")
            if field is not None:
                aggregate_metadata_bytes += field_size
                fields.append(field)
        except RecordingError:
            raise
        except (UnicodeError, ValueError, zlib.error) as exc:
            raise RecordingError("malformed_png_text", f"{location}/{chunk_name}") from exc
        offset = chunk_end
        if chunk_type == b"IEND":
            saw_end = True
            if offset != len(payload):
                raise RecordingError("malformed_png", location)
            break
    if not saw_end:
        raise RecordingError("malformed_png", location)
    return fields


def inspect_png_text_privacy(path: str | Path, *, privacy_root: str | Path = FIXED_SERS_ROOT, location: str = "png") -> None:
    """Reject malformed PNG text chunks and any embedded filesystem path token."""

    for index, (keyword, text) in enumerate(_read_png_text_fields(Path(path), location)):
        if sanitize_free_text(keyword, privacy_root) != keyword or sanitize_free_text(text, privacy_root) != text:
            raise RecordingError("absolute_path_in_png_text", f"{location}/text[{index}]")


def _published_asset_name(source_name: str, digest: str, privacy_root: str | Path) -> str:
    sanitized = sanitize_free_text(source_name, privacy_root)
    if sanitized != source_name or sanitized in {"", ".", ".."} or "/" in sanitized or "\\" in sanitized:
        return f"redacted-{digest[:16]}.png"
    return sanitized


def _dataset_slug(base_dir: Any, privacy_root: str | Path) -> str:
    sanitized_source = sanitize_path_value(str(base_dir), privacy_root)
    if sanitized_source == REDACTION_SENTINEL:
        return "redacted-source"
    name = PurePosixPath(sanitized_source.replace("\\", "/")).name or "dataset"
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.casefold()).strip("-.") or "dataset"
    if slug.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        slug = f"dataset-{slug}"
    return slug[:32].rstrip("-.") or "dataset"


def _indented_json(value: Any) -> str:
    return "\n".join(f"    {line}" for line in _json_text(value).splitlines())


def _plain_markdown_text(value: Any, fallback: str) -> str:
    text = " ".join(str(value).split()) or fallback
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "".join("\\" + character if character in r"\`*_{}[]()#+-.!|" else character for character in text)


def _has_path_token(value: str, privacy_root: str | Path) -> bool:
    return sanitize_free_text(value, privacy_root) != value


def _validate_structure_privacy(value: Any, root: str | Path, location: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if _has_path_token(str(key), root):
                raise RecordingError("absolute_path_in_text", f"{location}/key")
            _validate_structure_privacy(child, root, f"{location}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_structure_privacy(child, root, f"{location}[{index}]")
    elif isinstance(value, str) and _has_path_token(value, root):
        raise RecordingError("absolute_path_in_text", location)


def _validate_relative_link(target: str, stage: Path, context: RecordingContext, location: str) -> None:
    target = target.strip().split("|", 1)[0]
    if not target or target.startswith("#") or target == REDACTION_SENTINEL or target.lower().startswith(("http://", "https://")):
        return
    target = unquote(target.split("#", 1)[0])
    if _has_path_token(target, context.privacy_root):
        raise RecordingError("absolute_link", location)
    relative = PurePosixPath(target.replace("\\", "/"))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise RecordingError("unsafe_relative_link", location)
    linked = _canonical(stage.joinpath(*relative.parts), context)
    if not _is_descendant(linked, _canonical(stage, context)) or not linked.exists():
        raise RecordingError("broken_relative_link", location)


def _validate_markdown(text: str, stage: Path, context: RecordingContext) -> None:
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise RecordingError("invalid_frontmatter", "index.md/frontmatter")
    if _has_path_token(text, context.privacy_root):
        raise RecordingError("absolute_path_in_text", "index.md")
    for index, match in enumerate(_MARKDOWN_LINK_RE.finditer(text)):
        _validate_relative_link(match.group(1), stage, context, f"index.md/link[{index}]")
    for index, match in enumerate(_OBSIDIAN_LINK_RE.finditer(text)):
        _validate_relative_link(match.group(1), stage, context, f"index.md/embed[{index}]")


def _validate_notebook(text: str, stage: Path, context: RecordingContext) -> None:
    try:
        import nbformat
        notebook = nbformat.reads(text, as_version=4)
        nbformat.validate(notebook)
    except Exception as exc:
        raise RecordingError("invalid_notebook", "analysis.ipynb") from exc
    if notebook.nbformat != 4:
        raise RecordingError("invalid_notebook_version", "analysis.ipynb")
    for cell_index, cell in enumerate(notebook.cells):
        source = str(cell.get("source", ""))
        if _has_path_token(source, context.privacy_root):
            raise RecordingError("absolute_path_in_text", f"analysis.ipynb/cells[{cell_index}]")
        if any(forbidden in source for forbidden in _FORBIDDEN_NOTEBOOK_CALLS):
            raise RecordingError("forbidden_notebook_call", f"analysis.ipynb/cells[{cell_index}]")
        if cell.get("cell_type") == "code" and (cell.get("execution_count") is not None or cell.get("outputs")):
            raise RecordingError("executed_notebook_cell", f"analysis.ipynb/cells[{cell_index}]")
        if cell.get("cell_type") == "markdown":
            for link_index, match in enumerate(_MARKDOWN_LINK_RE.finditer(source)):
                _validate_relative_link(match.group(1), stage, context, f"analysis.ipynb/cells[{cell_index}]/link[{link_index}]")


def _inventory(stage: Path) -> list[dict[str, Any]]:
    files = sorted((item for item in stage.rglob("*") if item.is_file() and item.name != "bundle_manifest.json"), key=lambda item: item.relative_to(stage).as_posix())
    inventory = []
    for path in files:
        relative = path.relative_to(stage).as_posix()
        size, digest = _sha256_file(path, relative, max_bytes=_MAX_PNG_BYTES if path.suffix.lower() == ".png" else None)
        inventory.append({"path": relative, "byte_size": size, "sha256": digest})
    return inventory


def _assert_publication_target(target: RecordingTarget, final_path: Path, context: RecordingContext) -> None:
    vault, runs, final = _canonical(target.vault_root, context), _canonical(target.runs_root, context), _canonical(final_path, context)
    if not _is_local_path(vault):
        raise RecordingError("non_local_vault", "recording_target")
    if not _is_descendant(runs, vault) or _same_path(runs, vault):
        raise RecordingError("runs_folder_escape", "recording_target")
    if not _is_descendant(final, runs) or _same_path(final, runs):
        raise RecordingError("run_path_escape", "recording_target")
    try:
        if context.volume_identity(vault) != context.volume_identity(final):
            raise RecordingError("cross_volume_publication", "recording_target")
    except OSError as exc:
        raise RecordingError("volume_probe_failed", "recording_target") from exc
    if final.exists():
        raise RecordingError("run_collision", "recording_target")


def _sanitize_error_location(location: str, root: str | Path) -> str:
    if (
        re.fullmatch(r"[A-Za-z0-9_.\-/\[\]]+", location)
        and not location.startswith("/")
        and "//" not in location
        and ".." not in PurePosixPath(location).parts
    ):
        return location
    return sanitize_free_text(location, root)


def _failure_message(error: Exception, root: str | Path) -> str:
    if isinstance(error, RecordingError):
        location = _sanitize_error_location(error.location, root)
        return f"Report export succeeded, but recording failed during {location} ({error.code})."
    return "Report export succeeded, but recording failed during bundle publication."


class RecordingArtifactView(Mapping[str, object]):
    """Immutable validated recording artifact."""

    __slots__ = ("_payload",)
    is_legacy = False
    publishable = True

    def __init__(self, payload: Mapping[str, object]) -> None:
        self._payload = MappingProxyType(
            {str(key): _recording_readonly(value) for key, value in payload.items()}
        )

    def __getitem__(self, key: str) -> object:
        return self._payload[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._payload)

    def __len__(self) -> int:
        return len(self._payload)


class LegacyRecordingArtifactView(RecordingArtifactView):
    """Static inspection view for a v1 artifact."""

    is_legacy = True
    publishable = False


def _recording_readonly(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _recording_readonly(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_recording_readonly(item) for item in value)
    return value


def _recording_plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _recording_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_recording_plain(item) for item in value]
    return value


def _recording_closed(
    value: object,
    location: str,
    allowed: set[str],
    *,
    required: set[str] | None = None,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise RecordingError("invalid_object", location)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise RecordingError("unknown_field", f"{location}/{unknown[0]}")
    missing = sorted((required or allowed) - set(value))
    if missing:
        raise RecordingError("missing_field", f"{location}/{missing[0]}")
    return value


def _recording_array(value: object, location: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, (list, tuple)):
        raise RecordingError("invalid_array", location)
    return tuple(value)


_CONTENT_V2_KEYS = {
    "schema_version",
    "type",
    "report_schema_version",
    "plan_content_sha256",
    "baseline_provenance",
    "preprocessing_provenance",
    "selected_regions",
    "recommendations",
    "final_decisions",
    "source_identity",
    "region_results",
    "diagnostics",
    "assets",
    "plot_manifest",
}
_CONTENT_V2_REQUIRED_KEYS = _CONTENT_V2_KEYS - {"plot_manifest"}
_BUNDLE_V2_KEYS = {
    "schema_version",
    "type",
    "run_id",
    "content_id",
    "recorded_at",
    "inventory",
}
_RECORD_V2_KEYS = {
    "schema_version",
    "type",
    "modality",
    "run_id",
    "content_id",
    "recorded_at",
    "plan_content_sha256",
    "recording_status",
}


def _validate_sha256(value: object, location: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RecordingError("invalid_sha256", location)


def validate_recording_content_v2(
    value: Mapping[str, object],
) -> RecordingArtifactView:
    data = _recording_closed(
        value,
        "recording_content",
        _CONTENT_V2_KEYS,
        required=_CONTENT_V2_REQUIRED_KEYS,
    )
    if data["schema_version"] != CONTENT_SCHEMA_VERSION:
        raise RecordingError("unsupported_content_version", "recording_content/schema_version")
    if data["type"] != CONTENT_TYPE:
        raise RecordingError("unsupported_content_type", "recording_content/type")
    if data["report_schema_version"] != REPORT_MANIFEST_SCHEMA_VERSION:
        raise RecordingError(
            "unsupported_report_version",
            "recording_content/report_schema_version",
        )
    _validate_sha256(data["plan_content_sha256"], "recording_content/plan_content_sha256")
    baseline = _recording_closed(
        data["baseline_provenance"],
        "recording_content/baseline_provenance",
        {"primary", "challengers"},
    )
    _recording_closed(
        baseline["primary"],
        "recording_content/baseline_provenance/primary",
        {
            "method",
            "parameters",
            "context_pad_cm1",
            "provider",
            "provider_version",
            "irregular_grid_policy",
        },
    )
    _recording_closed(
        baseline["challengers"],
        "recording_content/baseline_provenance/challengers",
        {
            "enabled",
            "methods",
            "center_drift_cm1",
            "width_relative_drift",
            "count_mismatch_is_sensitive",
        },
    )
    fit_keys = {
        "source_id",
        "region_id",
        "region_bounds_cm1",
        "model_family",
        "components",
        "parameter_order",
        "success",
        "error",
        "voltage",
        "voltage_label",
        "is_voltage_applied",
        "spot_folder",
        "spot_letter",
        "metal_group",
        "compound",
        "metrics",
        "background_method",
        "baseline_provenance",
        "likelihood",
        "fit_strategy",
        "global_fit_id",
        "global_shared_parameters",
        "numeric_evidence",
    }
    fit_required_keys = fit_keys - {
        "fit_strategy",
        "global_fit_id",
        "global_shared_parameters",
    }
    for index, region_result in enumerate(
        _recording_array(data["region_results"], "recording_content/region_results")
    ):
        region_data = _recording_closed(
            region_result,
            f"recording_content/region_results[{index}]",
            {
                "region_id", "summaries", "fits", "voltage_matrices",
                "global_assessment", "spot_slopes", "slope_covariance",
                "aggregate_slopes",
            },
            required={"region_id", "summaries", "fits"},
        )
        additive = {
            "voltage_matrices", "global_assessment", "spot_slopes",
            "slope_covariance", "aggregate_slopes",
        }
        if additive.intersection(region_data) and not additive.issubset(region_data):
            raise RecordingError(
                "missing_field",
                f"recording_content/region_results[{index}]/global_analysis",
            )
        if additive.issubset(region_data):
            from .reporting import _validate_global_region_payload
            try:
                _validate_global_region_payload(
                    region_data,
                    f"recording_content/region_results[{index}]",
                )
            except ValueError as exc:
                raise RecordingError(
                    "invalid_global_analysis",
                    f"recording_content/region_results[{index}]",
                ) from exc
        for fit_index, fit in enumerate(
            _recording_array(
                region_data["fits"],
                f"recording_content/region_results[{index}]/fits",
            )
        ):
            fit_data = _recording_closed(
                fit,
                f"recording_content/region_results[{index}]/fits[{fit_index}]",
                fit_keys,
                required=fit_required_keys,
            )
            for component_index, component in enumerate(
                _recording_array(
                    fit_data["components"],
                    "recording_content/"
                    f"region_results[{index}]/fits[{fit_index}]/components",
                )
            ):
                _recording_closed(
                    component,
                    "recording_content/"
                    f"region_results[{index}]/fits[{fit_index}]/components[{component_index}]",
                    {
                        "component_id",
                        "candidate_id",
                        "height",
                        "center_cm1",
                        "sigma_cm1",
                        "eta",
                        "asymmetry",
                        "fwhm_cm1",
                        "standard_errors",
                    },
                )
    for index, asset in enumerate(
        _recording_array(data["assets"], "recording_content/assets")
    ):
        asset_data = _recording_closed(
            asset,
            f"recording_content/assets[{index}]",
            {"kind", "path", "byte_size", "sha256"},
        )
        _validate_sha256(asset_data["sha256"], f"recording_content/assets[{index}]/sha256")
        path_value = asset_data["path"]
        if not isinstance(path_value, str):
            raise RecordingError(
                "unsafe_relative_path",
                f"recording_content/assets[{index}]/path",
            )
        relative = PurePosixPath(path_value)
        if (
            not path_value
            or "\\" in path_value
            or path_value.endswith("/")
            or relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative.as_posix() != path_value
        ):
            raise RecordingError(
                "unsafe_relative_path",
                f"recording_content/assets[{index}]/path",
            )
        if type(asset_data["byte_size"]) is not int or asset_data["byte_size"] < 0:
            raise RecordingError(
                "invalid_byte_size",
                f"recording_content/assets[{index}]/byte_size",
            )
    if "plot_manifest" in data:
        from .reporting import _validate_plot_manifest
        try:
            _validate_plot_manifest(
                data["plot_manifest"],
                data["assets"],
                "recording_content/plot_manifest",
            )
        except ValueError as exc:
            raise RecordingError(
                "invalid_plot_manifest",
                "recording_content/plot_manifest",
            ) from exc
    view = value if isinstance(value, RecordingArtifactView) else RecordingArtifactView(data)
    return view


def validate_recording_bundle_v2(
    value: Mapping[str, object],
) -> RecordingArtifactView:
    data = _recording_closed(value, "bundle_manifest", _BUNDLE_V2_KEYS)
    if data["schema_version"] != BUNDLE_SCHEMA_VERSION:
        raise RecordingError("unsupported_bundle_version", "bundle_manifest/schema_version")
    if data["type"] != BUNDLE_TYPE:
        raise RecordingError("unsupported_bundle_type", "bundle_manifest/type")
    _validate_sha256(data["content_id"], "bundle_manifest/content_id")
    for index, item in enumerate(
        _recording_array(data["inventory"], "bundle_manifest/inventory")
    ):
        inventory = _recording_closed(
            item,
            f"bundle_manifest/inventory[{index}]",
            {"path", "byte_size", "sha256"},
        )
        _validate_sha256(
            inventory["sha256"],
            f"bundle_manifest/inventory[{index}]/sha256",
        )
    return value if isinstance(value, RecordingArtifactView) else RecordingArtifactView(data)


def validate_analysis_record_v2(
    value: Mapping[str, object],
) -> RecordingArtifactView:
    data = _recording_closed(value, "analysis_record", _RECORD_V2_KEYS)
    if data["schema_version"] != RECORD_SCHEMA_VERSION:
        raise RecordingError("unsupported_record_version", "analysis_record/schema_version")
    if data["type"] != RECORD_TYPE:
        raise RecordingError("unsupported_record_type", "analysis_record/type")
    _validate_sha256(data["content_id"], "analysis_record/content_id")
    _validate_sha256(
        data["plan_content_sha256"],
        "analysis_record/plan_content_sha256",
    )
    return value if isinstance(value, RecordingArtifactView) else RecordingArtifactView(data)


def _load_recording_json(
    source: str | Path | Mapping[str, object],
    location: str,
) -> Mapping[str, object]:
    if isinstance(source, Mapping):
        return source
    payload = _strict_json_loads(Path(source).read_text(encoding="utf-8"), location)
    if not isinstance(payload, Mapping):
        raise RecordingError("invalid_object", location)
    return payload


def load_recording_content(
    source: str | Path | Mapping[str, object],
) -> RecordingArtifactView:
    data = _load_recording_json(source, "recording_content")
    version = data.get("schema_version")
    if version == _LEGACY_CONTENT_SCHEMA_VERSION:
        return LegacyRecordingArtifactView(data)
    if version != CONTENT_SCHEMA_VERSION:
        raise RecordingError("unsupported_content_version", "recording_content/schema_version")
    return validate_recording_content_v2(data)


def load_recording_bundle(
    source: str | Path | Mapping[str, object],
) -> RecordingArtifactView:
    data = _load_recording_json(source, "bundle_manifest")
    version = data.get("schema_version")
    if version == _LEGACY_BUNDLE_SCHEMA_VERSION:
        return LegacyRecordingArtifactView(data)
    if version != BUNDLE_SCHEMA_VERSION:
        raise RecordingError("unsupported_bundle_version", "bundle_manifest/schema_version")
    return validate_recording_bundle_v2(data)


def _record_frontmatter(text: str) -> Mapping[str, object]:
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise RecordingError("invalid_frontmatter", "analysis_record")
    try:
        end = lines.index("---", 1)
    except ValueError as exc:
        raise RecordingError("invalid_frontmatter", "analysis_record") from exc
    payload: dict[str, object] = {}
    for index, line in enumerate(lines[1:end], start=1):
        if not line or ":" not in line:
            raise RecordingError("invalid_frontmatter", f"analysis_record/line[{index}]")
        key, raw_value = line.split(":", 1)
        if key in payload:
            raise RecordingError("duplicate_key", f"analysis_record/{key}")
        try:
            payload[key] = json.loads(raw_value.strip())
        except json.JSONDecodeError as exc:
            raise RecordingError("invalid_frontmatter", f"analysis_record/{key}") from exc
    return payload


def load_analysis_record(
    source: str | Path | Mapping[str, object],
) -> RecordingArtifactView:
    data = source if isinstance(source, Mapping) else _record_frontmatter(
        Path(source).read_text(encoding="utf-8")
    )
    version = data.get("schema_version")
    if version == _LEGACY_RECORD_SCHEMA_VERSION:
        return LegacyRecordingArtifactView(data)
    if version != RECORD_SCHEMA_VERSION:
        raise RecordingError("unsupported_record_version", "analysis_record/schema_version")
    return validate_analysis_record_v2(data)


def _collect_source_snapshot_v2(
    report_manifest: Mapping[str, object],
    report_directory: Path,
    context: RecordingContext,
) -> tuple[ReportManifestView, _SourceSnapshot]:
    try:
        view = (
            report_manifest
            if isinstance(report_manifest, ReportManifestView)
            else load_report_manifest(report_manifest)
        )
    except (TypeError, ValueError) as exc:
        raise RecordingError(
            "invalid_report_manifest",
            "summary_manifest",
        ) from exc
    if not view.publishable:
        raise RecordingError("unsupported_report_version", "summary_manifest/schema_version")
    canonical_report = _canonical(report_directory, context)
    manifest_path = canonical_report / "summary_manifest.json"
    _, manifest_sha = _sha256_file(manifest_path, "summary_manifest")
    try:
        disk_view = load_report_manifest(manifest_path)
    except (TypeError, ValueError) as exc:
        raise RecordingError(
            "invalid_report_manifest",
            "summary_manifest",
        ) from exc
    if _recording_plain(view) != _recording_plain(disk_view):
        raise RecordingError("manifest_content_mismatch", "summary_manifest")
    assets: list[_Asset] = []
    for index, descriptor in enumerate(view["assets"]):
        assert isinstance(descriptor, Mapping)
        relative = PurePosixPath(str(descriptor["path"]))
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise RecordingError("asset_escape", f"assets[{index}]")
        source = _canonical(canonical_report.joinpath(*relative.parts), context)
        if not _is_descendant(source, canonical_report):
            raise RecordingError("asset_escape", f"assets[{index}]")
        size, digest = _sha256_file(
            source,
            f"assets[{index}]",
            max_bytes=_MAX_PNG_BYTES,
        )
        if size != descriptor["byte_size"] or digest != descriptor["sha256"]:
            raise RecordingError("asset_hash_mismatch", f"assets[{index}]")
        if source.suffix.lower() == ".png":
            inspect_png_text_privacy(
                source,
                privacy_root=context.privacy_root,
                location=f"assets[{index}]",
            )
        assets.append(_Asset(str(descriptor["kind"]), source, relative, size, digest))
    return view, _SourceSnapshot(manifest_path, manifest_sha, tuple(assets))


def _without_ephemeral(value: object) -> object:
    if isinstance(value, Mapping):
        omitted = {
            "generated_at",
            "recorded_at",
            "output_dir",
            "output_path",
            "output_paths",
        }
        return {
            str(key): _without_ephemeral(item)
            for key, item in value.items()
            if str(key).lower() not in omitted
        }
    if isinstance(value, (list, tuple)):
        return [_without_ephemeral(item) for item in value]
    return value


def _semantic_projection_v2(
    report_manifest: Mapping[str, object],
    assets: tuple[_Asset, ...],
    privacy_root: str | Path,
) -> dict[str, object]:
    plan = report_manifest["plan"]
    assert isinstance(plan, Mapping)
    profile = plan["acquisition_profile"]
    assert isinstance(profile, Mapping)
    discovery = profile["discovery"]
    assert isinstance(discovery, Mapping)
    records = report_manifest["records"]
    source_identity = sorted(
        {
            str(record["source_id"])
            for record in records
            if isinstance(record, Mapping)
        }
    )
    region_results: list[dict[str, object]] = []
    for item in report_manifest["regions"]:
        assert isinstance(item, Mapping)
        region = item["region"]
        assert isinstance(region, Mapping)
        region_results.append(
            {
                "region_id": region["region_id"],
                "summaries": _sanitize_structure(
                    _without_ephemeral(item["summaries"]),
                    privacy_root,
                ),
                "fits": _sanitize_structure(
                    _without_ephemeral(item["fits"]),
                    privacy_root,
                ),
                **{
                    key: _sanitize_structure(
                        _without_ephemeral(item[key]),
                        privacy_root,
                    )
                    for key in (
                        "voltage_matrices", "global_assessment", "spot_slopes",
                        "slope_covariance", "aggregate_slopes",
                    )
                    if key in item
                },
            }
        )
    content = {
        "schema_version": CONTENT_SCHEMA_VERSION,
        "type": CONTENT_TYPE,
        "report_schema_version": REPORT_MANIFEST_SCHEMA_VERSION,
        "plan_content_sha256": plan["content_sha256"],
        "baseline_provenance": {
            "primary": _recording_plain(discovery["baseline"]),
            "challengers": _recording_plain(discovery["challengers"]),
        },
        "preprocessing_provenance": _recording_plain(
            plan["preprocessing_provenance"]
        ),
        "selected_regions": _recording_plain(plan["selected_regions"]),
        "recommendations": _recording_plain(plan["recommendations"]),
        "final_decisions": _recording_plain(plan["final_decisions"]),
        "source_identity": source_identity,
        "region_results": region_results,
        "diagnostics": _sanitize_structure(
            _without_ephemeral(report_manifest["diagnostics"]),
            privacy_root,
        ),
        "assets": [
            {
                "kind": asset.kind,
                "path": asset.relative_path.as_posix(),
                "byte_size": asset.byte_size,
                "sha256": asset.sha256,
            }
            for asset in sorted(assets, key=lambda item: item.relative_path.as_posix())
        ],
        **(
            {
                "plot_manifest": _recording_plain(report_manifest["plot_manifest"])
            }
            if "plot_manifest" in report_manifest
            else {}
        ),
    }
    sanitized = _sanitize_structure(content, privacy_root)
    assert isinstance(sanitized, dict)
    validate_recording_content_v2(sanitized)
    return sanitized


def _identity_v2(
    report_manifest: Mapping[str, object],
    content: Mapping[str, object],
    context: RecordingContext,
) -> tuple[datetime, str, str, str]:
    plain_content = _recording_plain(content)
    assert isinstance(plain_content, dict)
    identity_projection = {
        key: plain_content[key]
        for key in (
            "schema_version",
            "type",
            "report_schema_version",
            "plan_content_sha256",
            "baseline_provenance",
            "preprocessing_provenance",
            "selected_regions",
            "recommendations",
            "final_decisions",
            "source_identity",
        )
    }
    identity_projection["region_results"] = [
        {
            key: region[key]
            for key in (
                "region_id", "fits", "voltage_matrices", "global_assessment",
                "spot_slopes", "slope_covariance", "aggregate_slopes",
            )
            if key in region
        }
        for region in plain_content["region_results"]
    ]
    if "plot_manifest" in plain_content:
        identity_projection["plot_manifest"] = [
            {
                "order": item["order"],
                "kind": item["kind"],
                "sha256": item["sha256"],
            }
            for item in plain_content["plot_manifest"]
        ]
    identity_projection["assets"] = sorted(
        (
            {"kind": asset["kind"], "sha256": asset["sha256"]}
            for asset in plain_content["assets"]
            if asset["kind"] != "analysis_report"
        ),
        key=lambda item: (str(item["kind"]), str(item["sha256"])),
    )
    content_id = hashlib.sha256(
        _json_text(identity_projection, compact=True).encode("utf-8")
    ).hexdigest()
    instant = context.clock()
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    instant = instant.astimezone(timezone.utc)
    token = context.event_token_factory()
    if not re.fullmatch(r"[0-9a-f]{16,}", token):
        raise RecordingError("invalid_event_token", "run_id")
    recorded_at = instant.isoformat(timespec="microseconds").replace("+00:00", "Z")
    records = report_manifest.get("records")
    source = "dataset"
    if isinstance(records, (list, tuple)) and records and isinstance(records[0], Mapping):
        source = str(records[0].get("source_id", source))
    run_id = (
        f"{instant.strftime('%Y%m%dT%H%M%S%fZ')}--"
        f"{_dataset_slug(source, context.privacy_root)}--{content_id}--{token}"
    )
    return instant, recorded_at, run_id, content_id


def _render_index_v2(
    content: Mapping[str, object],
    assets: tuple[_Asset, ...],
    *,
    run_id: str,
    content_id: str,
    recorded_at: str,
) -> str:
    properties = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "type": RECORD_TYPE,
        "modality": "NIR",
        "run_id": run_id,
        "content_id": content_id,
        "recorded_at": recorded_at,
        "plan_content_sha256": content["plan_content_sha256"],
        "recording_status": "recorded",
    }
    lines = [
        "---",
        *(
            f"{key}: {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
            for key, value in properties.items()
        ),
        "---",
        "",
        "# Staged NIR analysis record",
        "",
        "> Static archival record. This bundle cannot rerun or republish analysis.",
        "",
        "## Canonical scientific content",
        "",
        _indented_json(content),
        "",
        "## Methodology report",
        "",
    ]
    methodology_reports = sorted(
        (asset for asset in assets if asset.kind == "analysis_report"),
        key=lambda item: item.relative_path.as_posix(),
    )
    lines.extend(
        (
            f"- [Methodology report]({asset.relative_path.as_posix()})"
            for asset in methodology_reports
        )
        if methodology_reports
        else ["No methodology report was produced."]
    )
    figures = sorted(
        (asset for asset in assets if asset.kind != "analysis_report"),
        key=lambda item: item.relative_path.as_posix(),
    )
    lines.extend(["", "## Figures", ""])
    lines.extend(
        (f"![[{asset.relative_path.as_posix()}]]" for asset in figures)
        if figures
        else ["No managed figures were produced."]
    )
    lines.extend(
        [
            "",
            "## Bundle files",
            "",
            "- [Static notebook](analysis.ipynb)",
            "- [Canonical recording content](recording_content.json)",
            "- [Sanitized report manifest](summary_manifest.json)",
            "- [Integrity manifest](bundle_manifest.json)",
            "",
        ]
    )
    return "\n".join(lines)


def _render_notebook_v2(
    content: Mapping[str, object],
    assets: tuple[_Asset, ...],
    *,
    run_id: str,
    content_id: str,
    recorded_at: str,
) -> str:
    try:
        import nbformat
    except ImportError as exc:
        raise RecordingError("nbformat_unavailable", "analysis.ipynb") from exc
    overview = "\n".join(
        [
            "# Static staged NIR analysis record",
            "",
            "This notebook is an unexecuted archival companion and cannot rerun analysis.",
            "",
            f"- Run ID: `{run_id}`",
            f"- Content ID: `{content_id}`",
            f"- Recorded at: `{recorded_at}`",
            f"- Plan: `{content['plan_content_sha256']}`",
        ]
    )
    provenance = "## Canonical scientific content\n\n" + _indented_json(content)
    methodology_reports = sorted(
        (asset for asset in assets if asset.kind == "analysis_report"),
        key=lambda item: item.relative_path.as_posix(),
    )
    methodology = [
        "## Methodology report",
        "",
        *(
            f"- [Methodology report]({asset.relative_path.as_posix()})"
            for asset in methodology_reports
        ),
    ]
    if not methodology_reports:
        methodology.append("No methodology report was produced.")
    figures = [
        "## Figures",
        "",
        *(
            f"![{asset.relative_path.name}]({asset.relative_path.as_posix()})"
            for asset in sorted(
                (asset for asset in assets if asset.kind != "analysis_report"),
                key=lambda item: item.relative_path.as_posix(),
            )
        ),
    ]
    if len(figures) == 2:
        figures.append("No managed figures were produced.")
    links = "\n".join(
        [
            "## Bundle files",
            "",
            "- [Authoritative Markdown record](index.md)",
            "- [Canonical recording content](recording_content.json)",
            "- [Sanitized report manifest](summary_manifest.json)",
            "- [Integrity manifest](bundle_manifest.json)",
        ]
    )
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(overview),
            nbformat.v4.new_markdown_cell(provenance),
            nbformat.v4.new_markdown_cell("\n".join(methodology)),
            nbformat.v4.new_markdown_cell("\n".join(figures)),
            nbformat.v4.new_markdown_cell(links),
        ],
        metadata={"language_info": {"name": "python"}},
    )
    nbformat.validate(notebook)
    return nbformat.writes(notebook, version=4)


def _cancel_recording(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise RecordingError("cancelled", "bundle")


def _validate_staged_bundle_v2(
    stage: Path,
    bundle: Mapping[str, object],
    content: Mapping[str, object],
    snapshot: _SourceSnapshot,
    context: RecordingContext,
) -> None:
    loaded_content = load_recording_content(stage / "recording_content.json")
    if _recording_plain(loaded_content) != _recording_plain(content):
        raise RecordingError("content_mismatch", "recording_content.json")
    loaded_record = load_analysis_record(stage / "index.md")
    if loaded_record["content_id"] != bundle["content_id"]:
        raise RecordingError("content_id_mismatch", "index.md")
    _validate_structure_privacy(content, context.privacy_root, "recording_content.json")
    _validate_markdown((stage / "index.md").read_text(encoding="utf-8"), stage, context)
    _validate_notebook(
        (stage / "analysis.ipynb").read_text(encoding="utf-8"),
        stage,
        context,
    )
    loaded_bundle = load_recording_bundle(stage / "bundle_manifest.json")
    if _recording_plain(loaded_bundle) != _recording_plain(bundle):
        raise RecordingError("bundle_mismatch", "bundle_manifest.json")
    if _recording_plain(loaded_bundle["inventory"]) != _inventory(stage):
        raise RecordingError("inventory_mismatch", "bundle_manifest.json/inventory")
    if _sha256_file(snapshot.manifest_path, "source/summary_manifest")[1] != snapshot.manifest_sha256:
        raise RecordingError("source_changed", "source/summary_manifest")
    for index, asset in enumerate(snapshot.assets):
        copied = stage.joinpath(*asset.relative_path.parts)
        size, digest = _sha256_file(copied, f"assets[{index}]", max_bytes=_MAX_PNG_BYTES)
        if size != asset.byte_size or digest != asset.sha256:
            raise RecordingError("copied_asset_mismatch", f"assets[{index}]")
        source_size, source_digest = _sha256_file(
            asset.source_path,
            f"source/assets[{index}]",
            max_bytes=_MAX_PNG_BYTES,
        )
        if source_size != asset.byte_size or source_digest != asset.sha256:
            raise RecordingError("source_changed", f"source/assets[{index}]")


def publish_completed_export(
    report_manifest: Mapping[str, object],
    report_artifact_dir: str | Path,
    recording_target: RecordingTarget,
    *,
    context: RecordingContext | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> PublishedExportRecord:
    """Atomically publish one explicit v2 report as a static v2 record bundle."""

    active = _context(context)
    report_directory = _canonical(report_artifact_dir, active)
    view, snapshot = _collect_source_snapshot_v2(
        report_manifest,
        report_directory,
        active,
    )
    content = _semantic_projection_v2(view, snapshot.assets, active.privacy_root)
    instant, recorded_at, run_id, content_id = _identity_v2(view, content, active)
    final_path = (
        recording_target.runs_root
        / instant.strftime("%Y")
        / instant.strftime("%m")
        / run_id
    )
    _assert_publication_target(recording_target, final_path, active)
    try:
        final_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RecordingError("cannot_create_run_parent", "recording_target") from exc
    final_parent = _canonical(final_path.parent, active)
    final_path = final_parent / run_id
    _assert_publication_target(recording_target, final_path, active)
    stage = final_parent / f".{run_id}.staging"
    if stage.exists():
        raise RecordingError("staging_collision", "recording_target")
    created_stage = False
    try:
        _cancel_recording(cancel_check)
        stage.mkdir(exist_ok=False)
        created_stage = True
        _cancel_recording(cancel_check)
        summary = _sanitize_structure(_recording_plain(view), active.privacy_root)
        (stage / "summary_manifest.json").write_text(
            _json_text(summary) + "\n",
            encoding="utf-8",
        )
        (stage / "recording_content.json").write_text(
            _json_text(content) + "\n",
            encoding="utf-8",
        )
        for asset in snapshot.assets:
            _cancel_recording(cancel_check)
            destination = stage.joinpath(*asset.relative_path.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset.source_path, destination)
        (stage / "index.md").write_text(
            _render_index_v2(
                content,
                snapshot.assets,
                run_id=run_id,
                content_id=content_id,
                recorded_at=recorded_at,
            ),
            encoding="utf-8",
        )
        (stage / "analysis.ipynb").write_text(
            _render_notebook_v2(
                content,
                snapshot.assets,
                run_id=run_id,
                content_id=content_id,
                recorded_at=recorded_at,
            ),
            encoding="utf-8",
        )
        bundle: dict[str, object] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "type": BUNDLE_TYPE,
            "run_id": run_id,
            "content_id": content_id,
            "recorded_at": recorded_at,
            "inventory": _inventory(stage),
        }
        (stage / "bundle_manifest.json").write_text(
            _json_text(bundle) + "\n",
            encoding="utf-8",
        )
        _cancel_recording(cancel_check)
        _validate_staged_bundle_v2(stage, bundle, content, snapshot, active)
        _cancel_recording(cancel_check)
        _assert_publication_target(recording_target, final_path, active)
        relative = final_path.relative_to(
            _canonical(recording_target.vault_root, active)
        ).as_posix()
        active.promote_directory(stage, final_path)
        created_stage = False
        return PublishedExportRecord(
            final_path,
            relative,
            run_id,
            content_id,
            recorded_at,
        )
    except RecordingError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise RecordingError("publication_failed", "bundle") from exc
    finally:
        if created_stage:
            try:
                shutil.rmtree(stage)
            except OSError:
                pass

def export_and_record_nir(
    request: NIRExportRequest,
    recording_context: RecordingContext | None = None,
) -> NIRExportOutcome:
    """Export one resolved result and best-effort publish its v2 static bundle."""
    active = _context(recording_context)
    resolved = resolve_report_output_path(
        request.base_dir,
        request.output_dir,
        request.output_root,
        request.save_scope,
    )
    recording = _resolve_recording(request.base_dir, active)
    canonical_output = preflight_report_destination(
        resolved,
        vault_root=recording.vault_root,
        runs_root=recording.runs_root,
        context=active,
    )
    manifest = all_data_summary_to_png(
        request.completed_result,
        canonical_output,
        group=request.group,
        generated_at=request.generated_at,
        cancel_check=request.cancel_check,
    )
    if recording.target is None:
        return NIRExportOutcome(
            manifest,
            "not_configured",
            None,
            sanitize_free_text(recording.message, active.privacy_root),
        )
    try:
        published = publish_completed_export(
            manifest,
            canonical_output,
            recording.target,
            context=active,
            cancel_check=request.cancel_check,
        )
    except Exception as error:
        return NIRExportOutcome(
            manifest,
            "failed",
            None,
            _failure_message(error, active.privacy_root),
        )
    message = sanitize_free_text(
        f"Recorded analysis bundle at {published.vault_relative_path}.",
        active.privacy_root,
    )
    return NIRExportOutcome(
        manifest,
        "recorded",
        published.vault_relative_path,
        message,
    )

