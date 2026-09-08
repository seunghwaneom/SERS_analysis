import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from sers_core.io import load_spectral_data, load_spectral_record
from sers_core.uvvis import UVVisRecord, summarize_uvvis_record
from sers_core.visuals import build_status_badge_html


def _load_local_runner_module():
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location("sers_data_analysis_local_review", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ReviewRegressionTests(unittest.TestCase):
    def test_fwhm_stays_with_the_dominant_contiguous_peak(self) -> None:
        wavelengths = np.arange(0.0, 11.0)
        absorbance = np.asarray([0.0, 0.6, 1.0, 0.6, 0.0, 0.0, 0.0, 0.55, 0.7, 0.55, 0.0])
        summary = summarize_uvvis_record(
            UVVisRecord("two_peaks.csv", wavelengths, absorbance, {"sample_name": "two peaks"})
        )
        self.assertAlmostEqual(summary.fwhm, 7.0 / 3.0)

    def test_empty_spectral_file_is_rejected_and_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            empty = root / "empty.asc"
            good = root / "good.asc"
            empty.write_text("header only\n", encoding="utf-8")
            good.write_text("2200 10\n2201 11\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_spectral_record(str(empty))
            admission = load_spectral_data(str(root))
            self.assertEqual(
                [Path(record.filepath).name for record in admission.loaded],
                ["good.asc"],
            )
            self.assertEqual(
                [Path(item.filepath).name for item in admission.skipped],
                ["empty.asc"],
            )

    def test_status_badge_escapes_html_message(self) -> None:
        rendered = build_status_badge_html(
            "success", "<img src=x onerror=alert(1)>", preset="report", theme="light"
        )
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;img", rendered)

    def test_asc_parent_scan_limit_counts_non_asc_files(self) -> None:
        module = _load_local_runner_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.txt").write_text("skip", encoding="utf-8")
            (root / "z.asc").write_text("2200 1\n2201 2\n", encoding="utf-8")
            self.assertIsNone(module.find_first_asc_parent(root, max_scan=1))


if __name__ == "__main__":
    unittest.main()
