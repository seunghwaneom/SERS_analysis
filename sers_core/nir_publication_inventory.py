"""Byte-preserving source inventory for NIR publication diagnosis."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
from typing import Callable

from .nir_publication_types import JsonObject


_ALTERNATIVE_RE = re.compile(r"(?i)[ _-]+(?P<kind>sig|bgd)$")
_AUXILIARY_SUFFIXES = frozenset(
    {
        ".csv", ".doc", ".docx", ".html", ".jpeg", ".jpg", ".json", ".md",
        ".mgr", ".mpr", ".mps", ".npz", ".pdf", ".pkl", ".png", ".tif",
        ".tiff", ".txt", ".xls", ".xlsx",
    }
)


@dataclass(frozen=True, slots=True)
class InventoryReadFailure:
    kind: str
    message: str


@dataclass(frozen=True, slots=True)
class InventoryFile:
    path: Path
    relative_path: str
    size_bytes: int | None
    sha256: str | None
    classification: str
    representation_key: str
    linked_paths: tuple[str, ...]
    reason: str | None = None
    read_failure: InventoryReadFailure | None = None


@dataclass(frozen=True, slots=True)
class Inventory:
    root: Path
    files: tuple[InventoryFile, ...]
    source_tree_sha256: str

    @property
    def analysis_sources(self) -> tuple[InventoryFile, ...]:
        return tuple(item for item in self.files if item.classification == "analysis_asc")


def _representation(path: Path) -> tuple[str, str]:
    match = _ALTERNATIVE_RE.search(path.stem)
    base = path.stem[: match.start()].strip() if match else path.stem
    key = f"{path.parent.as_posix().casefold()}/{base.casefold()}"
    return key, match.group("kind").lower() if match else "primary"


def _classification(path: Path, representation_kind: str) -> str:
    suffix = path.suffix.casefold()
    if suffix == ".asc":
        return "analysis_asc" if representation_kind == "primary" else f"auxiliary_{representation_kind}_asc"
    if suffix == ".sif":
        return "raw_sif_representation"
    if suffix in _AUXILIARY_SUFFIXES:
        return "auxiliary_file"
    return "unsupported_file"


def inventory_archive(root: Path, cancel_check: Callable[[], None] | None = None) -> Inventory:
    """Hash and classify every file without reading or writing it as text."""
    resolved = root.expanduser().resolve()
    paths = sorted(
        (path for path in resolved.rglob("*") if path.is_file()),
        key=lambda item: (
            item.relative_to(resolved).as_posix().casefold(),
            item.relative_to(resolved).as_posix(),
        ),
    )
    staged: list[InventoryFile] = []
    groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        if cancel_check is not None:
            cancel_check()
        relative = path.relative_to(resolved).as_posix()
        failure = None
        size = None
        digest = None
        try:
            payload = path.read_bytes()
            size = len(payload)
            digest = sha256(payload).hexdigest()
        except OSError as exc:
            failure = InventoryReadFailure(type(exc).__name__, str(exc))
        key, kind = _representation(path)
        classification = _classification(path, kind)
        staged.append(
            InventoryFile(path, relative, size, digest, classification, key, (), read_failure=failure)
        )
        if path.suffix.casefold() in {".asc", ".sif"}:
            groups[key].append(relative)

    signals = sorted(
        (item for item in staged if item.classification in {"analysis_asc", "auxiliary_sig_asc"}),
        key=lambda item: (
            item.read_failure is not None,
            item.classification != "analysis_asc",
            item.relative_path.casefold(),
            item.relative_path,
        ),
    )
    selected: dict[str, Path] = {}
    for item in signals:
        selected.setdefault(item.representation_key, item.path)

    classified: list[InventoryFile] = []
    for item in staged:
        classification = item.classification
        reason = None
        if classification in {"analysis_asc", "auxiliary_sig_asc"}:
            if selected[item.representation_key] == item.path:
                classification = "analysis_asc"
            elif classification == "analysis_asc":
                classification = "auxiliary_duplicate_asc"
        if classification == "raw_sif_representation" and item.representation_key not in selected:
            classification = "unsupported_native_sif"
            reason = "native_sif_without_asc"
        classified.append(
            replace(
                item,
                classification=classification,
                linked_paths=tuple(sorted(
                    path for path in groups.get(item.representation_key, ())
                    if path != item.relative_path
                )),
                reason=reason,
            )
        )
    files = tuple(classified)
    tree_payload = "\n".join(f"{item.relative_path}\0{item.size_bytes}\0{item.sha256}" for item in files).encode("utf-8")
    return Inventory(resolved, files, sha256(tree_payload).hexdigest())


def inventory_projection(inventory: Inventory) -> JsonObject:
    counts = Counter(item.classification for item in inventory.files)
    copies: dict[str, list[str]] = defaultdict(list)
    for item in inventory.files:
        if item.sha256 is not None:
            copies[item.sha256].append(item.relative_path)
    return {
        "root": str(inventory.root),
        "denominator": {"total_files": len(inventory.files), "classified_files": sum(counts.values())},
        "counts_by_classification": dict(sorted(counts.items())),
        "files": [
            {
                "path": item.relative_path,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
                "classification": item.classification,
                "linked_paths": list(item.linked_paths),
                "reason": item.reason,
                "read_failure": None if item.read_failure is None else {
                    "kind": item.read_failure.kind,
                    "message": item.read_failure.message,
                },
            }
            for item in inventory.files
        ],
        "content_copy_groups": [
            {"sha256": digest, "paths": sorted(paths), "merge_policy": "evidence_only_no_identity_merge"}
            for digest, paths in sorted(copies.items())
            if len(paths) > 1
        ],
    }
