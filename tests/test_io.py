import tempfile
import unittest
from pathlib import Path

from sers_core.io import extract_voltage_info, load_spectral_data, load_spectral_record, parse_voltage


class IOTests(unittest.TestCase):
    def test_parse_voltage_patterns(self) -> None:
        self.assertEqual(parse_voltage("0V"), (0.0, 0))
        self.assertEqual(parse_voltage("-0_25V"), (-0.25, 0))
        self.assertEqual(parse_voltage("0.0 V"), (0.0, 0))
        self.assertEqual(parse_voltage("0_10V2"), (0.1, 2))
        self.assertEqual(parse_voltage("OCV"), (0.0, 0))
        self.assertEqual(parse_voltage("bad-token"), (0.0, 0))

    def test_extract_voltage_info_kinds(self) -> None:
        self.assertEqual(extract_voltage_info("PPN EG 2200 0_00V_sig.asc")[2], "applied")
        self.assertEqual(extract_voltage_info("sample OCV.asc")[2], "ocv")
        self.assertEqual(extract_voltage_info("sample_OCV_sig.asc")[2], "ocv")
        self.assertFalse(extract_voltage_info("sample_OCV_sig.asc")[4])
        self.assertEqual(extract_voltage_info("CuSAc 633nm plate 1200.asc")[2], "none")

    def test_load_spectral_data_parses_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            spot_dir = base / "SPOT A1"
            spot_dir.mkdir(parents=True, exist_ok=True)
            asc_path = spot_dir / "sample -0_25V2 633nm 100um plate.asc"
            asc_path.write_text(
                "\n".join(
                    [
                        "Date and Time: Thu Sep 12 14:10:11.123 2024",
                        "bad line",
                        "2200 10",
                        "2201 11.5",
                        "2202 14",
                    ]
                ),
                encoding="utf-8",
            )

            admission = load_spectral_data(str(base))
            records = admission.records
            self.assertEqual(len(records), 1)

            record = records[0]
            self.assertEqual(record.spot_letter, "A")
            self.assertAlmostEqual(record.voltage, -0.25, places=6)
            self.assertEqual(record.suffix, 2)
            self.assertEqual(record.metadata["nm_value"], "633")
            self.assertEqual(record.metadata["um_value"], "100um")
            self.assertEqual(record.metadata["method"], "plate")
            self.assertEqual(record.metadata["voltage_kind"], "applied")
            self.assertEqual(record.wavenumbers.size, 3)

    def test_non_asc_files_are_not_loaded_as_spectra(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "SPOT A1"
            base.mkdir(parents=True, exist_ok=True)
            (base / "sample.asc").write_text("2200 10\n2201 11\n", encoding="utf-8")
            sif_path = base / "sample.sif"
            sif_path.write_text("2200 999\n2201 999\n", encoding="utf-8")

            admission = load_spectral_data(str(base.parent))
            records = admission.records

            self.assertEqual(len(records), 1)
            self.assertEqual(Path(records[0].filepath).suffix.lower(), ".asc")
            with self.assertRaises(ValueError):
                load_spectral_record(str(sif_path))

    def test_load_spectral_record_skips_non_finite_numeric_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.asc"
            path.write_text("2200 10\n2201 nan\n2202 inf\n2203 13\n", encoding="utf-8")

            record = load_spectral_record(str(path))

            self.assertEqual(record.wavenumbers.tolist(), [2200.0, 2203.0])
            self.assertEqual(record.intensities.tolist(), [10.0, 13.0])

    def test_filename_parsing_for_compound_and_wavenumber(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "20250212" / "Au" / "SPOT A1"
            base.mkdir(parents=True, exist_ok=True)

            files = [
                "PPN EG 633nm 20mW 50Xlense 100um grating2 3sx10 cell 2200 0_00V_sig.asc",
                "1 Acetone IrSAc 633nm 70mW 10Xlense 100um grating2 1sx10 cell 1500_01.asc",
                "CuSAc 633nm 10mW 50Xlense 100um grating2 2sx30 plate 1200.asc",
            ]
            for idx, name in enumerate(files):
                (base / name).write_text(
                    "\n".join(
                        [
                            "Date and Time: Thu Sep 12 14:10:11.123 2024",
                            f"{2200+idx} 10",
                            f"{2201+idx} 12",
                            f"{2202+idx} 11",
                        ]
                    ),
                    encoding="utf-8",
                )

            admission = load_spectral_data(str(base.parent.parent))
            records = admission.records
            self.assertEqual(len(records), 3)

            by_name = {Path(record.filepath).name: record for record in records}

            r1 = by_name[files[0]]
            self.assertEqual(r1.metadata["sam_compound"], "PPN EG")
            self.assertEqual(r1.metadata["reference_wavenumber_cm1"], 2200)
            self.assertTrue(r1.metadata["is_voltage_applied"])

            r2 = by_name[files[1]]
            self.assertEqual(r2.metadata["sam_compound"], "IrSAc (Acetone)")
            self.assertEqual(r2.metadata["reference_wavenumber_cm1"], 1500)
            self.assertFalse(r2.metadata["is_voltage_applied"])

            r3 = by_name[files[2]]
            self.assertEqual(r3.metadata["sam_compound"], "CuSAc")
            self.assertEqual(r3.metadata["reference_wavenumber_cm1"], 1200)
            self.assertEqual(r3.metadata["metal_group_path"], "Au")


if __name__ == "__main__":
    unittest.main()
