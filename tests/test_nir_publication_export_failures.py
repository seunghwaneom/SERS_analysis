from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import pytest

from sers_core import plotting
from sers_core.nir_publication_plot_types import PublicationFigureAsset
from test_nir_publication_exports import _manifest, publication_assets


def test_existing_destination_is_preserved_without_ready_manifest(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
) -> None:
    destination = tmp_path / "exports"
    destination.mkdir()
    prior = destination / "prior.bin"
    prior_bytes = b"pre-existing publication bytes\x00\xff"
    prior.write_bytes(prior_bytes)

    with pytest.raises(FileExistsError):
        plotting.export_nir_publication_figures(
            publication_assets,
            destination,
        )

    assert prior.read_bytes() == prior_bytes
    assert list(destination.iterdir()) == [prior]
    assert not (destination / "manifest.json").exists()


def test_file_publication_failure_rolls_back_only_owned_files(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "exports"
    export_figures = plotting.export_nir_publication_figures
    from sers_core.nir_publication_export import PublicationFigureExportError
    raced_bytes = b"raced-in existing bytes\x00\xff"
    real_link = os.link
    asset_links = 0

    def fail_second_asset_link(source: Path, target: Path) -> None:
        nonlocal asset_links
        if source.name != "manifest.json":
            asset_links += 1
            if asset_links == 2:
                (target.parent / "raced.bin").write_bytes(raced_bytes)
                raise PermissionError(5, "Injected publication denial", str(target))
        real_link(source, target)

    monkeypatch.setattr(os, "link", fail_second_asset_link)

    with pytest.raises(PublicationFigureExportError):
        plotting.export_nir_publication_figures(
            publication_assets,
            destination,
        )

    assert destination.is_dir()
    assert {path.name for path in destination.iterdir()} == {"raced.bin"}
    assert (destination / "raced.bin").read_bytes() == raced_bytes
    assert not (destination / "manifest.json").exists()
    assert list(tmp_path.glob(".exports.nir-publication-*")) == []


def test_export_succeeds_when_directory_rename_is_denied(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_rename = Path.rename

    def deny_directory_rename(path: Path, target: Path) -> Path:
        if path.is_dir():
            raise PermissionError(5, "Directory rename denied", str(path))
        return real_rename(path, target)

    monkeypatch.setattr(Path, "rename", deny_directory_rename)
    real_replace = os.replace

    def deny_directory_replace(source: str | Path, target: str | Path) -> None:
        if Path(source).is_dir():
            raise PermissionError(5, "Directory replacement denied", str(source))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", deny_directory_replace)

    manifest_path = plotting.export_nir_publication_figures(
        publication_assets,
        tmp_path / "exports",
    )

    manifest = _manifest(manifest_path)
    assert manifest_path.name == "manifest.json"
    assert manifest["file_count"] == len(publication_assets) * 4


def test_readonly_staging_directory_is_removed_after_publication(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the filesystem marks the owned staging directory read-only.
    from sers_core import nir_publication_export as exporter
    publish = exporter._publish_files

    def mark_readonly(temporary: Path, destination: Path, names: tuple[str, ...]) -> None:
        publish(temporary, destination, names)
        temporary.chmod(temporary.stat().st_mode & ~stat.S_IWRITE)

    monkeypatch.setattr(exporter, "_publish_files", mark_readonly)
    try:
        # When: real assets are exported through the public surface.
        manifest = plotting.export_nir_publication_figures(
            publication_assets[:1], tmp_path / "readonly-export",
        )
        # Then: completed publication leaves no staging directory behind.
        assert manifest.is_file()
        assert list(tmp_path.glob(".readonly-export.nir-publication-*")) == []
    finally:
        for temporary in tmp_path.glob(".readonly-export.nir-publication-*"):
            temporary.chmod(temporary.stat().st_mode | stat.S_IWRITE)
            shutil.rmtree(temporary)


def test_readonly_attribute_restored_during_cleanup_is_handled(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: deleting the last staged file restores the cloud directory attribute.
    original_unlink = os.unlink
    marked: list[Path] = []

    def restore_directory_attribute(path: str | Path, *, dir_fd: int | None = None) -> None:
        original_unlink(path, dir_fd=dir_fd)
        parent = Path(path).parent
        if parent.name.startswith(".cloud-export.nir-publication-") and not any(parent.iterdir()):
            parent.chmod(parent.stat().st_mode & ~stat.S_IWRITE)
            marked.append(parent)

    monkeypatch.setattr(os, "unlink", restore_directory_attribute)
    try:
        # When: the real exporter publishes and cleans its owned staging files.
        manifest = plotting.export_nir_publication_figures(
            publication_assets[:1], tmp_path / "cloud-export",
        )
        # Then: the commit remains valid and no read-only directory leaks.
        assert manifest.is_file()
        assert marked
        assert all(not path.exists() for path in marked)
    finally:
        monkeypatch.setattr(os, "unlink", original_unlink)
        for temporary in tmp_path.glob(".cloud-export.nir-publication-*"):
            temporary.chmod(temporary.stat().st_mode | stat.S_IWRITE)
            shutil.rmtree(temporary)
