"""Domain-neutral strict reading primitives for reviewed publication packages.

The snapshot/rewrite/spy helpers here are also used by the A and C reader
tests (``tests.test_reviewed_a_package_reader`` and
``tests.test_reviewed_potential_package_reader``).
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
from hashlib import sha256
import io
import json
import os
from pathlib import Path

import pytest

from sers_core import _reviewed_package_io as package_io
from sers_core.types import canonical_json_bytes


class _PackageError(ValueError):
    """Distinct error type proving helpers use the injected factory."""


def snapshot(root: Path) -> dict[str, tuple[object, ...]]:
    """Entry names, kinds, bytes and mtimes, without following links."""
    state: dict[str, tuple[object, ...]] = {}
    with os.scandir(root) as iterator:
        for entry in iterator:
            info = entry.stat(follow_symlinks=False)
            if entry.is_symlink():
                state[entry.name] = ("link", os.readlink(entry.path), info.st_mtime_ns)
            elif entry.is_dir(follow_symlinks=False):
                state[entry.name] = ("dir", tuple(sorted(os.listdir(entry.path))), info.st_mtime_ns)
            else:
                state[entry.name] = ("file", Path(entry.path).read_bytes(), info.st_mtime_ns)
    return state


def rewrite_manifest(root: Path, mutate) -> None:
    """Apply ``mutate`` to the decoded manifest and store canonical bytes again."""
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    mutate(manifest)
    path.write_bytes(canonical_json_bytes(manifest))


def assert_rejected(reader, root: Path, error_type: type[Exception], match: str) -> None:
    """The reader rejects the package and leaves every entry and byte unchanged."""
    before = snapshot(root)
    with pytest.raises(error_type, match=match):
        reader(root)
    assert snapshot(root) == before


@contextmanager
def file_access_spy(monkeypatch):
    """Record every path opened, read or listed through the common file APIs."""
    seen: list[Path] = []

    def record(target) -> None:
        if isinstance(target, (str, os.PathLike)):
            seen.append(Path(os.fspath(target)))

    def wrap(patch, owner, name) -> None:
        original = getattr(owner, name)

        def spy(*args, **kwargs):
            if args:
                record(args[0])
            return original(*args, **kwargs)

        patch.setattr(owner, name, spy)

    with monkeypatch.context() as patch:
        for owner, name in (
            (builtins, "open"),
            (io, "open"),
            (os, "open"),
            (os, "scandir"),
            (os, "listdir"),
            (Path, "open"),
            (Path, "read_bytes"),
            (Path, "read_text"),
        ):
            wrap(patch, owner, name)
        yield seen


def assert_inside(seen: list[Path], root: Path) -> None:
    base = os.path.normcase(os.path.abspath(root))
    assert seen, "The reader must read the package it validates."
    for path in seen:
        target = os.path.normcase(os.path.abspath(path))
        assert os.path.commonpath((base, target)) == base, path


def _package(tmp_path: Path) -> Path:
    root = tmp_path / "package"
    root.mkdir()
    (root / "figure.png").write_bytes(b"png-bytes")
    (root / "plotted-data.csv").write_bytes(b"a,b\n1,2\n")
    (root / "manifest.json").write_bytes(b"{}")
    return root


def _descriptors(root: Path) -> dict[str, package_io.ReviewedPackageAsset]:
    return {
        name: package_io.ReviewedPackageAsset(
            name,
            sha256((root / name).read_bytes()).hexdigest(),
            len((root / name).read_bytes()),
        )
        for name in ("figure.png", "plotted-data.csv")
    }


def test_decode_manifest_accepts_one_json_object():
    assert package_io.decode_manifest(b'{"a":[1,2.5,null]}', error=_PackageError) == {
        "a": [1, 2.5, None],
    }


@pytest.mark.parametrize(("raw", "match"), [
    (b'{"a":1,"a":2}', "duplicate key"),
    (b'{"a":NaN}', "non-finite"),
    (b'{"a":Infinity}', "non-finite"),
    (b'{"a":-Infinity}', "non-finite"),
    (b'{"a":1e400}', "non-finite"),
    (b'{"a":[-1e400]}', "non-finite"),
    (b"\xff\xfe", "not UTF-8"),
    (b'{"a":', "not valid JSON"),
    (b"[1]", "JSON object"),
])
def test_decode_manifest_rejects_duplicates_non_finite_and_non_objects(raw, match):
    with pytest.raises(_PackageError, match=match):
        package_io.decode_manifest(raw, error=_PackageError)


def test_canonical_bytes_are_required_exactly():
    value = {"b": 1, "a": [1.0]}
    package_io.require_canonical(value, canonical_json_bytes(value), error=_PackageError)
    for raw in (json.dumps(value).encode(), json.dumps(value, indent=2).encode()):
        with pytest.raises(_PackageError, match="not canonical"):
            package_io.require_canonical(value, raw, error=_PackageError)
    assert not package_io.canonical_equal({"x": 1}, {"x": 1.0})
    assert package_io.canonical_equal({"x": 1, "y": 2}, {"y": 2, "x": 1})


def test_closed_objects_reject_unknown_and_missing_fields():
    assert package_io.require_closed({"a": 1}, {"a"}, "row", error=_PackageError) == {"a": 1}
    with pytest.raises(_PackageError, match=r"row contains unknown fields: \['extra'\]"):
        package_io.require_closed({"a": 1, "extra": None}, {"a"}, "row", error=_PackageError)
    with pytest.raises(_PackageError, match=r"row is missing fields: \['b'\]"):
        package_io.require_closed({"a": 1}, {"a", "b"}, "row", error=_PackageError)
    with pytest.raises(_PackageError, match="must be an object"):
        package_io.require_closed([], {"a"}, "row", error=_PackageError)
    with pytest.raises(_PackageError, match="must be an array"):
        package_io.require_list({}, "rows", error=_PackageError)


@pytest.mark.parametrize("value", [True, False, 1.0, -1, "1", None])
def test_integers_reject_bool_float_negative_and_text(value):
    with pytest.raises(_PackageError, match="integer"):
        package_io.require_int(value, "count", error=_PackageError)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "1.0", None])
def test_numbers_reject_bool_and_non_finite(value):
    with pytest.raises(_PackageError, match="finite number"):
        package_io.require_number(value, "width", error=_PackageError)


def test_scalar_helpers_accept_valid_values():
    assert package_io.require_int(3, "count", error=_PackageError) == 3
    assert package_io.require_number(2, "width", error=_PackageError) == 2.0
    assert package_io.require_sha256("a" * 64, "digest", error=_PackageError) == "a" * 64
    assert package_io.require_text(" x ", "name", error=_PackageError) == " x "
    assert package_io.require_text("", "name", error=_PackageError, nonblank=False) == ""
    assert package_io.require_literal("v1", "v1", "schema", error=_PackageError) == "v1"


@pytest.mark.parametrize("value", ["A" * 64, "a" * 63, "a" * 65, "g" * 64, "a" * 64 + "\n", None])
def test_sha256_requires_lowercase_hex(value):
    with pytest.raises(_PackageError, match="SHA-256"):
        package_io.require_sha256(value, "digest", error=_PackageError)


def test_text_and_literal_rejections():
    with pytest.raises(_PackageError, match="non-empty text"):
        package_io.require_text("  ", "name", error=_PackageError)
    with pytest.raises(_PackageError, match="non-empty text"):
        package_io.require_text(1, "name", error=_PackageError)
    with pytest.raises(_PackageError, match="must be 'v1'"):
        package_io.require_literal(" v1", "v1", "schema", error=_PackageError)


@pytest.mark.parametrize(("name", "match"), [
    ("../figure.png", "unsafe path"),
    ("sub/figure.png", "unsafe path"),
    ("C:\\x\\figure.png", "unsafe path"),
    ("C:figure.png", "unsafe path"),
    ("..", "unsafe path"),
    ("", "unsafe path"),
    ("FIGURE.png", "not a supported asset name"),
    ("notes.txt", "not a supported asset name"),
    (1, "must be text"),
])
def test_asset_names_are_exact_allowed_basenames(name, match):
    with pytest.raises(_PackageError, match=match):
        package_io.require_asset_name(name, frozenset({"figure.png"}), "path", error=_PackageError)


def test_asset_descriptors_map_by_path_and_reject_duplicates():
    rows = [
        {"path": "plotted-data.csv", "sha256": "b" * 64, "byte_length": 2},
        {"path": "figure.png", "sha256": "a" * 64, "byte_length": 1},
    ]
    allowed = frozenset({"figure.png", "plotted-data.csv"})
    keys = {"path", "sha256", "byte_length"}
    mapped = package_io.asset_descriptors(rows, keys, allowed, "assets", error=_PackageError)
    assert mapped == {
        "figure.png": package_io.ReviewedPackageAsset("figure.png", "a" * 64, 1),
        "plotted-data.csv": package_io.ReviewedPackageAsset("plotted-data.csv", "b" * 64, 2),
    }
    with pytest.raises(_PackageError, match="more than once"):
        package_io.asset_descriptors(rows + rows[:1], keys, allowed, "assets", error=_PackageError)


def test_inventory_accepts_exact_listed_bytes(tmp_path):
    root = _package(tmp_path)
    assert package_io.require_package_root(root, error=_PackageError) == root
    package_io.verify_inventory(root, _descriptors(root), error=_PackageError)
    assert package_io.read_package_file(root, "figure.png", error=_PackageError) == b"png-bytes"


@pytest.mark.parametrize(("change", "match"), [
    (lambda root: (root / "notes.txt").write_bytes(b"x"), "unlisted entries"),
    (lambda root: (root / ".staging-x").mkdir(), "unlisted entries"),
    (lambda root: (root / "plotted-data.csv").unlink(), "missing listed assets"),
    (lambda root: (root / "figure.png").write_bytes(b"png-bytez"), "figure.png SHA-256"),
    (lambda root: (root / "figure.png").write_bytes(b"png"), "figure.png byte length"),
])
def test_inventory_rejects_unlisted_missing_and_changed_entries(tmp_path, change, match):
    root = _package(tmp_path)
    descriptors = _descriptors(root)
    change(root)
    with pytest.raises(_PackageError, match=match):
        package_io.verify_inventory(root, descriptors, error=_PackageError)


def test_listed_directory_is_not_an_ordinary_file(tmp_path):
    root = _package(tmp_path)
    descriptors = _descriptors(root)
    (root / "figure.png").unlink()
    (root / "figure.png").mkdir()
    with pytest.raises(_PackageError, match="ordinary file"):
        package_io.verify_inventory(root, descriptors, error=_PackageError)


def test_root_must_exist_and_be_a_directory(tmp_path):
    with pytest.raises(_PackageError, match="not readable"):
        package_io.require_package_root(tmp_path / "missing", error=_PackageError)
    (tmp_path / "file").write_bytes(b"x")
    with pytest.raises(_PackageError, match="ordinary directory"):
        package_io.require_package_root(tmp_path / "file", error=_PackageError)
    with pytest.raises(_PackageError, match="missing"):
        package_io.read_package_file(tmp_path, "absent.json", error=_PackageError)


def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"NOT RUN: symlink creation is unavailable here ({error}).")


def test_symlinked_root_and_files_are_not_followed(tmp_path):
    root = _package(tmp_path)
    linked_root = tmp_path / "linked-root"
    _symlink(linked_root, root, directory=True)
    with pytest.raises(_PackageError, match="ordinary directory"):
        package_io.require_package_root(linked_root, error=_PackageError)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"png-bytes")
    descriptors = _descriptors(root)
    (root / "figure.png").unlink()
    _symlink(root / "figure.png", outside)
    with pytest.raises(_PackageError, match="not a link"):
        package_io.verify_inventory(root, descriptors, error=_PackageError)


def test_unencodable_values_are_reported_through_the_error_factory():
    with pytest.raises(_PackageError, match="cannot be canonically encoded"):
        package_io.require_canonical({"a": float("inf")}, b"{}", error=_PackageError)
    assert package_io.canonical_equal({"a": float("nan")}, {"a": float("nan")}) is False
