"""Resolve explicit folders and infer a single unambiguous ASC source."""
from __future__ import annotations

import argparse
import os
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path
from typing import Mapping

from sers_core.run_spec import normalize_analysis_modality

from .contracts import CLIUsageError


def _asc_parents(
    root: Path, max_scan: int, *, skip_outputs: bool, require_complete: bool = False,
) -> Iterator[Path]:
    if not root.exists() or max_scan <= 0:
        return
    marker = None
    if skip_outputs:
        from sers_core.io import P0_OUTPUT_MARKER

        marker = P0_OUTPUT_MARKER
        if (root / marker).exists():
            if require_complete:
                raise CLIUsageError(f"Cannot use a prior run output as --data-root: {root}")
            return
    pending = deque([root])
    scanned = 0
    while pending:
        directory = pending.popleft()
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name.casefold())
        except OSError as exc:
            if require_complete:
                raise CLIUsageError(
                    f"Cannot determine implicit input scope under {directory}. "
                    "Pass --base-dir <folder> to choose a source folder."
                ) from exc
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                child = Path(entry.path)
                if marker is None or not (child / marker).exists():
                    pending.append(child)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            # A complete scan accepts exactly max_scan files, failing only on the next file.
            if scanned >= max_scan:
                raise CLIUsageError(
                    f"Implicit input scan exceeded {max_scan} files. "
                    "Pass --base-dir <folder> to choose a source folder."
                )
            scanned += 1
            if entry.name.lower().endswith(".asc"):
                yield Path(entry.path).parent
            if not require_complete and scanned >= max_scan:
                return


def find_first_asc_parent(root: Path, max_scan: int = 20000) -> Path | None:
    """Return the first ASC parent while bounding all inspected files."""
    return next(_asc_parents(root, max_scan, skip_outputs=False), None)


def find_asc_parent_counts(
    root: Path, max_scan: int = 20000, *, require_complete: bool = False,
) -> dict[Path, int]:
    """Count direct ASC parents, excluding folders that hold previous runs."""
    parents = _asc_parents(root, max_scan, skip_outputs=True, require_complete=require_complete)
    return dict(Counter(parents))


def resolve_base_dir(base_dir: str | None, data_root: Path) -> Path:
    if base_dir:
        return Path(base_dir).expanduser().resolve()
    root = data_root.resolve()
    counts = find_asc_parent_counts(root, require_complete=True)
    if len(counts) > 1:
        _raise_for_implicit_nested_asc_scope(root, counts)
    return next(iter(counts), root)


def normalize_dir_path(path_text: str) -> str:
    return str(Path(path_text).expanduser().resolve())


def make_dir_label(path_text: str) -> str:
    path = Path(path_text)
    parent = path.parent.name
    return f"{path.name} [{parent}]" if parent else path.name


def normalize_analysis_type(value: str | None) -> str:
    """Compatibility name for the shared modality alias normalization."""
    return normalize_analysis_modality(value)


def dedupe_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path).casefold()
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def selected_base_dirs(args: argparse.Namespace) -> list[Path]:
    return [
        Path(path_text).expanduser().resolve()
        for path_text in getattr(args, "base_dirs", []) or []
        if str(path_text).strip()
    ]


def _raise_for_implicit_nested_asc_scope(root: Path, counts: Mapping[Path, int]) -> None:
    folders = sorted(
        counts.items(),
        key=lambda item: str(item[0]).casefold(),
    )
    listed = [
        f"{folder.relative_to(root).as_posix()} ({count} .asc)"
        for folder, count in folders[:20]
    ]
    if len(folders) > 20:
        listed.append(f"... ({len(folders) - 20} more folders)")
    raise CLIUsageError(
        "Detected nested .asc folders under --data-root: "
        + "; ".join(listed)
        + ". Pass --base-dir <folder> to choose a source folder, or pass "
        "--base-dir <data_root> to analyze the whole tree recursively."
    )


def resolve_analysis_dirs(args: argparse.Namespace, data_root: Path) -> list[Path]:
    selected = selected_base_dirs(args)
    if not selected:
        base_dir = getattr(args, "base_dir", None)
        selected = [resolve_base_dir(base_dir, data_root)]
    return dedupe_paths(selected)


def resolve_analysis_paths(args: argparse.Namespace, data_root: Path) -> list[Path]:
    selected = selected_base_dirs(args)
    if not selected and getattr(args, "base_dir", None):
        selected = [Path(args.base_dir).expanduser().resolve()]
    if not selected:
        selected = [data_root.resolve()]
    return dedupe_paths(selected)


def _staged_candidate_source_paths(
    args: argparse.Namespace,
    data_root: Path,
) -> tuple[str, ...]:
    selected = selected_base_dirs(args)
    if selected:
        return tuple(str(path) for path in selected)
    if args.base_dir:
        return (str(Path(args.base_dir).expanduser().resolve()),)
    return (str(data_root),)
