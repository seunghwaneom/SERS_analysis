"""Safe immutable checkpoint file publication and inspection."""
from __future__ import annotations

from collections.abc import Mapping
import errno
from hashlib import sha256
import os
from pathlib import Path
import re
import secrets
import stat
from typing import Final

from ._cpa_evidence_schema import JsonValue, _fail


_UNIT_KEY: Final = re.compile(r"[0-9a-f]{64}\Z")
_CHECKPOINT_NAME: Final = re.compile(r"[0-9]{6}-[0-9a-f]{64}\.json\Z")
_REPARSE_POINT: Final = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _parts(relative: str) -> tuple[str, ...]:
    if (
        type(relative) is not str
        or not relative
        or relative.startswith("/")
        or "\\" in relative
        or ":" in relative
        or "\x00" in relative
    ):
        _fail("checkpoint.path", f"Unsafe checkpoint path: {relative!r}")
    parts = tuple(relative.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        _fail("checkpoint.path", f"Unsafe checkpoint path: {relative!r}")
    return parts


def _is_reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & _REPARSE_POINT)


def _require_directory(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or _is_reparse(info):
        raise OSError(errno.ELOOP, "Checkpoint directory is not ordinary", str(path))
    return info


def _require_regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _is_reparse(info):
        raise OSError(errno.ELOOP, "Checkpoint file is not ordinary", str(path))
    return info


def _parent(root: Path, parts: tuple[str, ...]) -> Path:
    current = root
    _require_directory(current)
    for part in parts[:-1]:
        current = current / part
        _require_directory(current)
    return current


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        stat.S_IFMT(info.st_mode),
        info.st_size,
        info.st_mtime_ns,
    )


def read_file(root: Path, relative: str) -> bytes:
    """Read one explicit ordinary file without following checkpoint links."""
    parts = _parts(relative)
    try:
        parent = _parent(root, parts)
        target = parent / parts[-1]
        before = _require_regular(target)
        with target.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if _identity(before) != _identity(opened):
                _fail("checkpoint.path", f"File identity changed: {relative}")
            payload = stream.read()
            after_read = os.fstat(stream.fileno())
            if _identity(opened) != _identity(after_read):
                _fail("checkpoint.path", f"File changed while reading: {relative}")
        after = _require_regular(target)
    except OSError as error:
        if error.errno == errno.ELOOP:
            _fail("checkpoint.path", f"Unsafe filesystem entry: {relative}")
        raise
    if _identity(before) != _identity(after):
        _fail("checkpoint.path", f"File identity changed: {relative}")
    return payload


def publish_file(root: Path, relative: str, payload: bytes) -> None:
    """Fsync and publish one immutable file through a no-clobber hardlink."""
    if type(payload) is not bytes:
        _fail("checkpoint.payload", "Payload must be immutable bytes")
    parts = _parts(relative)
    parent = _parent(root, parts)
    target = parent / parts[-1]
    stage = parent / f".staging-{secrets.token_hex(16)}"
    created = False
    try:
        with stage.open("xb") as stream:
            created = True
            written = stream.write(payload)
            if written != len(payload):
                raise OSError(errno.EIO, "Incomplete checkpoint staging write", str(stage))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(stage, target)
    finally:
        if created:
            os.unlink(stage)


def asset(path: str, payload: bytes) -> Mapping[str, JsonValue]:
    """Build one exact immutable inventory descriptor."""
    _parts(path)
    if type(payload) is not bytes:
        _fail("checkpoint.asset", "Payload must be immutable bytes")
    return {
        "path": path,
        "sha256": sha256(payload).hexdigest(),
        "byte_size": len(payload),
    }


def _entries(path: Path) -> tuple[Path, ...]:
    return tuple(path.iterdir())


def _is_stage(name: str) -> bool:
    return name.startswith(".staging-") and len(name) > len(".staging-")


def validate_contents(root: Path, unit_keys: tuple[str, ...]) -> None:
    """Validate collection structure without opening unselected artifacts."""
    if len(unit_keys) != len(set(unit_keys)) or any(
        _UNIT_KEY.fullmatch(key) is None for key in unit_keys
    ):
        _fail("checkpoint.units", "Unit keys must be unique lowercase SHA-256 values")
    units = root / "units"
    checkpoints = root / "checkpoints"
    try:
        _require_directory(root)
        _require_directory(units)
        _require_directory(checkpoints)
        root_entries = _entries(root)
        names = {entry.name for entry in root_entries}
        required = {".sers_run_output", "run.json", "units", "checkpoints"}
        if not required <= names:
            _fail("checkpoint.root", "Missing required content")
        for entry in root_entries:
            if entry.name in {".sers_run_output", "run.json"}:
                _require_regular(entry)
            elif entry.name in {"units", "checkpoints"}:
                _require_directory(entry)
            elif _is_stage(entry.name):
                continue
            else:
                _fail("checkpoint.root", f"Unexpected entry: {entry.name}")
        for entry in _entries(units):
            if _is_stage(entry.name):
                continue
            elif _UNIT_KEY.fullmatch(entry.name) is None:
                _fail("checkpoint.units", f"Unexpected entry: {entry.name}")
        for entry in _entries(checkpoints):
            if _is_stage(entry.name):
                continue
            elif _CHECKPOINT_NAME.fullmatch(entry.name) is None:
                _fail("checkpoint.manifests", f"Unexpected entry: {entry.name}")
        for key in unit_keys:
            directory = units / key
            _require_directory(directory)
            entries = _entries(directory)
            if "evidence.json" not in {entry.name for entry in entries}:
                raise FileNotFoundError(errno.ENOENT, "Missing checkpoint evidence", str(directory / "evidence.json"))
            for entry in entries:
                if entry.name == "evidence.json":
                    _require_regular(entry)
                else:
                    _fail("checkpoint.unit", f"Unexpected asset: {entry.name}")
    except OSError as error:
        if error.errno == errno.ELOOP:
            _fail("checkpoint.path", "Collection contains an unsafe filesystem entry")
        raise
