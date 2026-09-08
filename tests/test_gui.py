from pathlib import Path
import tempfile
import unittest

from sers_core.gui import (
    _iter_selected_asc_paths,
    count_asc_files,
    find_metal_directories,
    list_available_dates,
)


class GUITests(unittest.TestCase):
    def test_list_available_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "20250212").mkdir()
            (root / "20250308").mkdir()
            (root / "not-a-date").mkdir()
            self.assertEqual(list_available_dates(str(root)), ["20250308", "20250212"])

    def test_find_metal_directories_and_recursive_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spot = root / "20250212" / "DL1" / "Au" / "SPOT A1"
            spot.mkdir(parents=True)
            (spot / "a.asc").write_text("2200 1\n2201 2\n", encoding="utf-8")
            (spot / "b.asc").write_text("2200 1\n2201 2\n", encoding="utf-8")
            found = find_metal_directories(str(root), "20250212", "Au", group_level="metal")
            self.assertEqual(len(found), 1)
            self.assertEqual(count_asc_files(found[0]), 2)

    def test_iter_selected_paths_supports_file_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            nested = root / "nested"
            nested.mkdir()
            first = root / "a.asc"
            second = nested / "b.asc"
            first.write_text("2200 1\n", encoding="utf-8")
            second.write_text("2200 1\n", encoding="utf-8")
            self.assertEqual(_iter_selected_asc_paths(str(first)), [str(first)])
            self.assertEqual(set(_iter_selected_asc_paths(str(root))), {str(first), str(second)})


if __name__ == "__main__":
    unittest.main()
