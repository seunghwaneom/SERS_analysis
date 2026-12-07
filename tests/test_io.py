from copy import deepcopy
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

from sers_core.io import extract_voltage_info, load_spectral_data, load_spectral_record, parse_metadata, parse_voltage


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

    def test_metadata_parser_preserves_existing_call_contract(self) -> None:
        metadata = parse_metadata(
            "C:/fixture/sample 0_10V.asc",
            "sample 0_10V.asc",
            "applied",
            "0.10V",
            True,
        )

        self.assertEqual(metadata["potential_tokens"], ["0_10V"])
        self.assertEqual(metadata["voltage_label"], "0.10V")
        self.assertEqual(metadata["voltage_type"], "V")

    def test_exact_ocv_ancestor_folder_is_case_insensitive_and_not_applied_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for index, marker in enumerate(("OCV", "ocv", " oCv", "sample_oCv_run", "myOCVdata", "OCV2")):
                marker_path = root / str(index) / marker
                folder = marker_path / "nested" / "Spot A"
                folder.mkdir(parents=True)
                path = folder / "sample.asc"
                path.write_text("2200 1\n2201 2\n", encoding="utf-8")
                record = load_spectral_record(str(path))
                marked = marker in ("OCV", "ocv", " oCv")
                self.assertEqual(record.metadata["voltage_kind"], "ocv" if marked else "none")
                self.assertEqual(record.metadata["voltage_label"], "OCV" if marked else "unknown")
                self.assertFalse(record.metadata["is_voltage_applied"])
                self.assertEqual(record.voltage, 0.0)  # Identity sentinel, never applied 0 V.
                self.assertEqual(record.metadata["potential_tokens"], [])
                self.assertEqual(
                    record.metadata.get("ocv_folder_markers"),
                    [str(marker_path)] if marked else None,
                )
                self.assertIsNotNone(record.admission_binding)

    def test_ocv_token_in_project_or_temp_ancestor_does_not_reclassify_applied_records(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sers-browse-ocv-") as tmpdir:
            folder = Path(tmpdir) / "test_ocv_data" / "Spot A"
            folder.mkdir(parents=True)
            path = folder / "sample 0V.asc"
            path.write_text("2200 1\n2201 2\n", encoding="utf-8")
            record = load_spectral_record(str(path))
            self.assertTrue(record.metadata["is_voltage_applied"])
            self.assertEqual(record.metadata["voltage_kind"], "applied")
            self.assertEqual(record.metadata["voltage_label"], "0.00V")
            self.assertNotIn("ocv_folder_markers", record.metadata)

    def test_ocv_folder_keeps_filename_potential_conflicts_and_marker_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / "OCV" / "ocv" / "Spot B"
            folder.mkdir(parents=True)
            for filename, expected in (
                ("sample 0V.asc", "ambiguous"),
                ("sample -0_10V2.asc", "ambiguous"),
                ("sample 0V OCV.asc", "ambiguous"),
                ("sample 0V 1V.asc", "ambiguous"),
                ("sample OCV.asc", "OCV"),
            ):
                path = folder / filename
                path.write_text("2200 1\n2201 2\n", encoding="utf-8")
                record = load_spectral_record(str(path))
                self.assertEqual(record.metadata["voltage_label"], expected)
                self.assertEqual(record.metadata["voltage_kind"], "ocv" if expected == "OCV" else "none")
                self.assertFalse(record.metadata["is_voltage_applied"])
                self.assertEqual(record.voltage, 0.0)
                self.assertEqual(record.suffix, 0)
                self.assertEqual(
                    record.metadata["ocv_folder_markers"],
                    [str(folder.parent.parent), str(folder.parent)],
                )
                self.assertEqual(
                    record.metadata["potential_tokens"],
                    parse_metadata(str(path), filename, "none", expected, False)["potential_tokens"],
                )

    def test_loader_retains_ordered_potential_tokens_and_authoritative_state(self) -> None:
        cases: tuple[tuple[str, list[str], tuple[float, int, str, str, bool]], ...] = (
            ("sample.asc", [], (0.0, 0, "none", "unknown", False)),
            ("sample OCV ocv.asc", ["OCV", "ocv"], (0.0, 0, "ocv", "OCV", False)),
            ("sample OCV -0_10V.asc", ["OCV", "-0_10V"], (0.0, 0, "none", "ambiguous", False)),
            ("sample 0_10V OCV.asc", ["0_10V", "OCV"], (0.0, 0, "none", "ambiguous", False)),
            ("sample 0_10V 0_20V.asc", ["0_10V", "0_20V"], (0.0, 0, "none", "ambiguous", False)),
            ("sample -0_10V1 -0_10V2.asc", ["-0_10V1", "-0_10V2"], (0.0, 0, "none", "ambiguous", False)),
            ("sample -0_10V2 -0.10V2.asc", ["-0_10V2", "-0.10V2"], (-0.1, 2, "applied", "-0.10V", True)),
            ("sample -0V -0_00V.asc", ["-0V", "-0_00V"], (-0.0, 0, "applied", "-0.00V", True)),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for index, (filename, _, _) in enumerate(cases):
                _ = (root / f"{index:02d} {filename}").write_text("2200 1\n2201 2\n", encoding="utf-8")

            records = {Path(record.filepath).name[3:]: record for record in load_spectral_data(str(root)).records}

            for filename, tokens, expected in cases:
                record = records[filename]
                actual = (
                    record.voltage,
                    record.suffix,
                    record.metadata["voltage_kind"],
                    record.metadata["voltage_label"],
                    record.metadata["is_voltage_applied"],
                )
                self.assertEqual(record.metadata["potential_tokens"], tokens)
                self.assertEqual(actual, expected)
                self.assertEqual(
                    record.metadata["voltage_type"],
                    "V" if expected[4] else expected[3],
                )

    def test_changed_potential_categories_invalidate_content_and_archive_identities(self) -> None:
        from sers_core.candidate_discovery import record_content_digests
        from sers_core.nir_publication_identity import acquisition_identity, identity_projection

        cases = (
            ("tokenless.asc", (0.0, 0, "none", "OCV", False), True),
            ("mixed OCV 0_10V.asc", (0.0, 0, "ocv", "OCV", False), True),
            ("different 0_10V 0_20V.asc", (0.1, 0, "applied", "0.10V", True), True),
            ("suffix -0_10V1 -0_10V2.asc", (-0.1, 1, "applied", "-0.10V", True), True),
            ("repeat -0_10V2 -0.10V2.asc", (-0.1, 2, "applied", "-0.10V", True), False),
            ("repeat OCV ocv.asc", (0.0, 0, "ocv", "OCV", False), False),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for filename, _, _ in cases:
                _ = (root / filename).write_text("2200 1\n2201 2\n", encoding="utf-8")
            records = {Path(record.filepath).name: record for record in load_spectral_data(str(root)).records}

            for filename, baseline, changed in cases:
                current = records[filename]
                value, suffix, kind, label, applied = baseline
                old_metadata = deepcopy(current.metadata)
                old_metadata.update(
                    voltage_kind=kind,
                    voltage_label=label,
                    voltage_type="V" if applied else "OCV",
                    is_voltage_applied=applied,
                )
                old_metadata.pop("potential_tokens")
                old = replace(current, voltage=value, suffix=suffix, metadata=old_metadata)
                current_digest = record_content_digests([current])[0].sha256
                old_digest = record_content_digests([old])[0].sha256
                current_identity = identity_projection(acquisition_identity(root, current))
                old_identity = identity_projection(acquisition_identity(root, old))
                self.assertEqual(current_digest != old_digest, changed)
                self.assertEqual(current_identity != old_identity, changed)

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

    def test_voltage_parsing_blocks_date_wavenumber_concat_supports_mv_and_physical_bounds(self) -> None:
        self.assertEqual(extract_voltage_info("PhCN_20260826_0V.asc")[:4], (0.0, 0, "applied", "0.00V"))
        self.assertTrue(extract_voltage_info("PhCN_20260826_0V.asc")[4])
        self.assertEqual(extract_voltage_info("sample_2200_0V.asc")[:4], (0.0, 0, "applied", "0.00V"))
        self.assertTrue(extract_voltage_info("sample_2200_0V.asc")[4])
        self.assertEqual(extract_voltage_info("sample_-0_50V.asc")[:4], (-0.5, 0, "applied", "-0.50V"))
        self.assertEqual(extract_voltage_info("sample_-200mV.asc")[:4], (-0.2, 0, "applied", "-0.20V"))
        self.assertEqual(extract_voltage_info("sample +500 mV.asc")[:4], (0.5, 0, "applied", "0.50V"))
        self.assertEqual(extract_voltage_info("sample_15V.asc"), (0.0, 0, "none", "ambiguous", False))
        self.assertEqual(extract_voltage_info("sample_12_05V.asc"), (0.0, 0, "none", "ambiguous", False))
        self.assertEqual(extract_voltage_info("SPOT_A_-0_005V.asc"), (-0.005, 0, "applied", "-0.005V", True))
        self.assertEqual(extract_voltage_info("SPOT_A_0_025V.asc"), (0.025, 0, "applied", "0.025V", True))
        self.assertEqual(extract_voltage_info("SPOT_1_0V.asc"), (0.0, 0, "applied", "0.00V", True))
        self.assertEqual(extract_voltage_info("SPOT_2_1V.asc"), (1.0, 0, "applied", "1.00V", True))
        self.assertEqual(extract_voltage_info("1500_01_0V.asc"), (0.0, 0, "applied", "0.00V", True))

    def test_spot_parsing_supports_underscores_hyphens_numbers_and_avoids_words(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "flat/SPOT_A_-0_005V.asc": ("A", -0.005, "-0.005V"),
                "flat/SPOT-B_0_025V.asc": ("B", 0.025, "0.025V"),
                "flat/SPOT_1_0V.asc": ("1", 0.0, "0.00V"),
                "flat/SPOT_2_1V.asc": ("2", 1.0, "1.00V"),
                "spotlight/sample_0_10V.asc": (None, 0.1, "0.10V"),
            }
            for rel_path in files:
                target = root / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("2200 10\n2201 11\n", encoding="utf-8")

            records = {
                Path(record.filepath).relative_to(root).as_posix(): record
                for record in load_spectral_data(str(root)).records
            }
            for rel_path, (expected_spot, expected_voltage, expected_label) in files.items():
                record = records[rel_path]
                self.assertEqual(record.spot_letter, expected_spot)
                self.assertAlmostEqual(record.voltage, expected_voltage, places=9)
                self.assertEqual(record.metadata["voltage_label"], expected_label)
                self.assertTrue(record.metadata["is_voltage_applied"])

    def test_asc_parser_supports_comma_semicolon_and_numeric_header(self) -> None:
        from sers_core.io import parse_wavenumber_intensity_with_counts

        for sep in (",", ", ", ";"):
            content = "\n".join([
                "785 nm laser",
                "2200 cm-1 range",
                f"2200{sep}10.5",
                f"2201{sep}12.0",
            ])
            x, y, counts = parse_wavenumber_intensity_with_counts(content)
            self.assertEqual(x.tolist(), [2200.0, 2201.0])
            self.assertEqual(y.tolist(), [10.5, 12.0])
            self.assertEqual(counts.malformed_rows, 0)
            self.assertEqual(counts.valid_points, 2)


if __name__ == "__main__":
    unittest.main()
