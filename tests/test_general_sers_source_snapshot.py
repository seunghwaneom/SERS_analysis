"""Byte-exact source admission snapshot captured at the GUI intake boundary."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path

import pytest

from sers_core.io import AdmissionEntry, AdmissionResult, load_spectral_data


_MODULE_NAME = "sers_core.general_sers_source"


def _source_module():
    """Import the P0-B source seam, failing on absence instead of at collection."""
    spec = importlib.util.find_spec(_MODULE_NAME)
    assert spec is not None, (
        f"{_MODULE_NAME} is absent; the P0-B publication source snapshot seam "
        "does not exist yet."
    )
    module = importlib.import_module(_MODULE_NAME)
    for name in ("PublicationSourceSnapshot", "capture_publication_source_snapshot"):
        assert hasattr(module, name), f"{_MODULE_NAME} does not expose {name}."
    return module


def _spectrum_text(offset: float) -> str:
    rows = "\n".join(
        f"{2200.0 + index * 10.0:.1f}\t{100.0 + offset + index:.1f}"
        for index in range(6)
    )
    return (
        "Date and Time:   Mon Jan 06 10:00:00 2026\n"
        "Exposure Time: 5\n"
        "Accumulations: 3\n"
        f"{rows}\n"
    )


def _cohort(root: Path) -> Path:
    source = root / "cohort"
    source.mkdir()
    (source / "alpha.asc").write_text(_spectrum_text(0.0), encoding="utf-8")
    (source / "beta.asc").write_text(_spectrum_text(4.0), encoding="utf-8")
    (source / "broken.asc").write_text("2200.0\n", encoding="utf-8")
    return source


def test_capture_hashes_every_discovered_file_including_readable_skipped(
    tmp_path: Path,
) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    admission = load_spectral_data(str(source))
    assert len(admission.discovered) == 3
    assert len(admission.skipped) == 1

    snapshot = module.capture_publication_source_snapshot(admission)

    assert snapshot.admission is admission
    digests = dict(snapshot.source_sha256s)
    assert set(digests) == set(admission.discovered)
    for filepath, digest in snapshot.source_sha256s:
        assert digest == hashlib.sha256(Path(filepath).read_bytes()).hexdigest()
    assert snapshot.digest_unavailable_paths == ()
    assert snapshot.digest_for(admission.skipped[0].filepath) == digests[
        admission.skipped[0].filepath
    ]


def test_capture_orders_digests_by_normalized_path(tmp_path: Path) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    (source / "Zeta.asc").write_text(_spectrum_text(9.0), encoding="utf-8")
    admission = load_spectral_data(str(source))

    snapshot = module.capture_publication_source_snapshot(admission)

    paths = [filepath for filepath, _ in snapshot.source_sha256s]
    assert paths == sorted(paths, key=lambda value: value.casefold())


def test_unreadable_source_keeps_healthy_digests_without_inventing_one(
    tmp_path: Path,
) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    admission = load_spectral_data(str(source))
    removed = str(source / "beta.asc")
    Path(removed).unlink()

    snapshot = module.capture_publication_source_snapshot(admission)

    assert snapshot.digest_unavailable_paths == (removed,)
    assert snapshot.digest_for(removed) is None
    assert len(snapshot.source_sha256s) == 2
    assert snapshot.admission.records
    assert [entry.reason for entry in snapshot.admission.skipped] == [
        entry.reason for entry in admission.skipped
    ]


def test_snapshot_rejects_foreign_paths_and_invented_digests(tmp_path: Path) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    admission = load_spectral_data(str(source))
    real = module.capture_publication_source_snapshot(admission)
    known = real.source_sha256s[0][0]

    with pytest.raises(ValueError):
        module.PublicationSourceSnapshot(
            admission=admission,
            source_sha256s=((str(tmp_path / "absent.asc"), "0" * 64),),
        )
    with pytest.raises(ValueError):
        module.PublicationSourceSnapshot(
            admission=admission,
            source_sha256s=((known, "not-a-digest"),),
        )
    with pytest.raises(ValueError):
        module.PublicationSourceSnapshot(
            admission=admission,
            source_sha256s=((known, "A" * 64),),
        )
    with pytest.raises(ValueError):
        module.PublicationSourceSnapshot(
            admission=admission,
            source_sha256s=((known, "0" * 64), (known, "1" * 64)),
        )


def test_empty_admission_snapshot_is_representable(tmp_path: Path) -> None:
    module = _source_module()
    empty = AdmissionResult((), (), ())

    snapshot = module.capture_publication_source_snapshot(empty)

    assert snapshot.source_sha256s == ()
    assert snapshot.digest_unavailable_paths == ()


def test_snapshot_requires_admission_ordering_of_digests(tmp_path: Path) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    admission = load_spectral_data(str(source))
    snapshot = module.capture_publication_source_snapshot(admission)
    reversed_digests = tuple(reversed(snapshot.source_sha256s))

    with pytest.raises(ValueError):
        module.PublicationSourceSnapshot(
            admission=admission,
            source_sha256s=reversed_digests,
        )


def test_skipped_entry_reason_survives_capture(tmp_path: Path) -> None:
    module = _source_module()
    source = _cohort(tmp_path)
    admission = load_spectral_data(str(source))
    broken = str(source / "broken.asc")

    snapshot = module.capture_publication_source_snapshot(admission)

    skipped = {entry.filepath: entry for entry in snapshot.admission.skipped}
    assert broken in skipped
    assert "broken.asc" in (skipped[broken].reason or "")
    assert isinstance(skipped[broken], AdmissionEntry)
