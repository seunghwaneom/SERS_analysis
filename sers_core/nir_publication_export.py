"""No-replace publication of exact NIR figures and numerical tables."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import stat
import tempfile
from typing import TypeAlias

from .nir_publication_export_data import (
    NIR_PUBLICATION_MANIFEST_FILENAME, NIR_PUBLICATION_EXPORT_SCHEMA_VERSION,
    _asset_stem, _export_asset,
)
from .nir_publication_plot_types import PublicationFigureAsset
from .nir_publication_types import JsonObject

PublishedLink: TypeAlias = tuple[Path, Path]


class PublicationFigureExportError(RuntimeError):
    """Publication failed, with explicit cleanup outcomes."""

    def __init__(self, reason: str, cleanup_failures: tuple[str, ...] = ()) -> None:
        self.reason = reason
        self.cleanup_failures = cleanup_failures
        detail = reason if not cleanup_failures else f"{reason} Cleanup failures: {'; '.join(cleanup_failures)}"
        super().__init__(detail)


def _rollback_links(
    published: list[PublishedLink],
    destination: Path,
    directory_identity: os.stat_result,
) -> tuple[str, ...]:
    failures: list[str] = []
    for source, target in reversed(published):
        try:
            if os.path.samestat(source.stat(), target.stat()):
                target.unlink()
            else:
                failures.append(f"preserved non-owned file: {target}")
        except FileNotFoundError:
            continue
        except OSError as cleanup_error:
            failures.append(f"{target}: {cleanup_error}")
    try:
        if os.path.samestat(directory_identity, destination.stat()):
            destination.rmdir()
        else:
            failures.append(f"preserved non-owned directory: {destination}")
    except FileNotFoundError:
        return tuple(failures)
    except OSError as cleanup_error:
        failures.append(f"{destination}: {cleanup_error}")
    return tuple(failures)


def _publish_files(
    temporary: Path,
    destination: Path,
    asset_names: tuple[str, ...],
) -> None:
    try:
        destination.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"NIR publication destination already exists: {destination}"
        ) from exc

    directory_identity = destination.stat()
    published: list[PublishedLink] = []
    try:
        for name in asset_names:
            source = temporary / name
            target = destination / name
            os.link(source, target)
            published.append((source, target))
        manifest_source = temporary / NIR_PUBLICATION_MANIFEST_FILENAME
        manifest_target = destination / NIR_PUBLICATION_MANIFEST_FILENAME
        os.link(manifest_source, manifest_target)
    except OSError as exc:
        cleanup_failures = _rollback_links(
            published,
            destination,
            directory_identity,
        )
        raise PublicationFigureExportError(
            f"Could not publish NIR publication export: {exc}",
            cleanup_failures,
        ) from exc


def export_nir_publication_figures(
    assets: tuple[PublicationFigureAsset, ...],
    output_dir: str | Path,
) -> Path:
    """Publish figures, exact tables, hashes, and manifest without replacement."""
    destination = Path(output_dir).expanduser().resolve(strict=False)
    if os.path.lexists(destination):
        raise FileExistsError(
            f"NIR publication destination already exists: {destination}"
        )

    stems = tuple(_asset_stem(asset) for asset in assets)
    if len({stem.casefold() for stem in stems}) != len(stems):
        raise PublicationFigureExportError("NIR publication asset filename collision.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.nir-publication-{secrets.token_hex(4)}-",
            dir=destination.parent,
        )
    )
    try:
        exported_assets: list[JsonObject] = []
        exported_files: list[JsonObject] = []
        for asset, stem in zip(assets, stems, strict=True):
            exported, files = _export_asset(asset, temporary, stem)
            exported_assets.append(exported)
            exported_files.extend(files)

        manifest: JsonObject = {
            "schema_version": NIR_PUBLICATION_EXPORT_SCHEMA_VERSION,
            "type": "nir_publication_figure_export",
            "figure_count": len(exported_assets),
            "file_count": len(exported_files),
            "figures": exported_assets,
            "assets": sorted(
                exported_files,
                key=lambda item: str(item["path"]),
            ),
        }
        (temporary / NIR_PUBLICATION_MANIFEST_FILENAME).write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        _publish_files(
            temporary,
            destination,
            tuple(str(item["path"]) for item in manifest["assets"]),
        )
    finally:
        if temporary.exists():
            temporary.chmod(temporary.stat().st_mode | stat.S_IWRITE)
            for staged_file in temporary.iterdir():
                staged_file.unlink()
            temporary.chmod(temporary.stat().st_mode | stat.S_IWRITE)
            temporary.rmdir()
    return destination / NIR_PUBLICATION_MANIFEST_FILENAME
