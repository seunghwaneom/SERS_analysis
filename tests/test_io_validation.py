"""Actionable rejection of malformed SERS/Raman ``.asc`` spectra.

Valid files must keep parsing byte-for-byte identically; unusable files must
fail with counts the user can act on.
"""

from __future__ import annotations
from concurrent.futures import CancelledError

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sers_core import io as spectral_io
from sers_core.io import (
    InputAdmissionError,
    MIN_SPECTRAL_POINTS,
    MalformedSpectrumError,
    NoReadableSpectraError,
    load_spectral_data,
    load_spectral_record,
    parse_wavenumber_intensity,
    parse_wavenumber_intensity_with_counts,
    read_asc_text,
)
from sers_core.types import (
    ProducerAdmissionBinding,
    SPECTRAL_RECORD_CONTENT_SCHEMA,
    native_record_content_sha256,
    verify_record_admission_binding,
)

_VALID_CONTENT = "\n".join(
    [
        "Date and Time: Thu Sep 12 14:10:11.123 2024",
        "bad line",
        "2200 10",
        "2201 11.5",
        "2202 14",
    ]
)


def _write(directory: Path, name: str, content: str) -> Path:
    path = directory / name
    path.write_text(content, encoding="utf-8")
    return path


def _write_bytes(directory: Path, name: str, content: bytes) -> Path:
    path = directory / name
    path.write_bytes(content)
    return path


class AscCountTests(unittest.TestCase):
    def test_counts_classify_rows(self) -> None:
        content = "\n".join(
            [
                "Date and Time: Thu Sep 12 14:10:11.123 2024",
                "bad line",
                "2200 10",
                "2201 oops",
                "2202",
                "2203 nan",
                "2204 inf",
                "2205 13",
            ]
        )
        wavenumbers, intensities, counts = parse_wavenumber_intensity_with_counts(content)

        self.assertEqual(wavenumbers.tolist(), [2200.0, 2205.0])
        self.assertEqual(intensities.tolist(), [10.0, 13.0])
        self.assertEqual(counts.valid_points, 2)
        self.assertEqual(counts.malformed_rows, 2)
        self.assertEqual(counts.non_finite_rows, 2)
        self.assertEqual(counts.data_rows, 6)

    def test_header_lines_are_not_counted_as_malformed(self) -> None:
        _, _, counts = parse_wavenumber_intensity_with_counts(_VALID_CONTENT)
        self.assertEqual(counts.malformed_rows, 0)
        self.assertEqual(counts.non_finite_rows, 0)
        self.assertEqual(counts.valid_points, 3)

    def test_legacy_parser_output_is_unchanged(self) -> None:
        legacy = parse_wavenumber_intensity(_VALID_CONTENT)
        wavenumbers, intensities, _ = parse_wavenumber_intensity_with_counts(_VALID_CONTENT)
        np.testing.assert_array_equal(legacy[0], wavenumbers)
        np.testing.assert_array_equal(legacy[1], intensities)


class LoadRejectionTests(unittest.TestCase):
    def test_empty_encoding_choices_fail_without_opening_source(self) -> None:
        with patch("builtins.open", side_effect=AssertionError("Unexpected source read")):
            with self.assertRaisesRegex(RuntimeError, "Failed to read file: absent.asc"):
                read_asc_text("absent.asc", encodings=())

    def test_binding_uses_captured_bytes_when_source_changes_during_decode(self) -> None:
        captured = b"2200 10\n2201 11\n"
        replacement = b"2200 90\n2201 91\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_bytes(Path(tmpdir), "sample.asc", captured)
            decode = spectral_io._decode_asc_bytes

            def replace_source(raw_bytes, encodings, *, filepath):
                path.write_bytes(replacement)
                return decode(raw_bytes, encodings, filepath=filepath)

            with patch("sers_core.io._decode_asc_bytes", side_effect=replace_source):
                record = load_spectral_record(str(path))

            self.assertEqual(record.intensities.tolist(), [10.0, 11.0])
            self.assertEqual(path.read_bytes(), replacement)
            assert record.admission_binding is not None
            self.assertEqual(
                record.admission_binding.raw_bytes_sha256,
                hashlib.sha256(captured).hexdigest(),
            )
            verify_record_admission_binding(record)

    def test_loaded_record_binds_exact_source_bytes_and_native_projection(self) -> None:
        raw = (
            b"header\r\n"
            b"2200 10\r\n"
            b"2201 11\r\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_bytes(Path(tmpdir), "sample.asc", raw)
            record = load_spectral_record(str(path))

            binding = record.admission_binding
            self.assertIsInstance(binding, ProducerAdmissionBinding)
            assert binding is not None
            self.assertEqual(binding.record_id, str(path))
            self.assertEqual(binding.raw_bytes_sha256, hashlib.sha256(raw).hexdigest())
            self.assertEqual(binding.raw_byte_length, len(raw))
            self.assertEqual(binding.native_content_schema, SPECTRAL_RECORD_CONTENT_SCHEMA)
            self.assertEqual(binding.native_content_sha256, native_record_content_sha256(record))
            self.assertEqual(path.read_bytes(), raw)
            verify_record_admission_binding(record)

    def test_encoding_fallback_reads_one_byte_buffer_and_keeps_newline_behavior(self) -> None:
        raw = "헤더\r\n2200 10\r\n2201 11\r\n".encode("cp949")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_bytes(Path(tmpdir), "sample.asc", raw)
            real_open = open
            with patch("builtins.open", wraps=real_open) as opened:
                content, encoding = read_asc_text(str(path))

            self.assertEqual(encoding, "cp949")
            self.assertEqual(content, "헤더\n2200 10\n2201 11\n")
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(opened.call_args.args[1], "rb")

    def test_raw_header_and_newline_changes_keep_native_digest_but_change_raw_binding(self) -> None:
        first = b"header A\r\n2200 10\r\n2201 11\r\n"
        second = b"header B\n2200 10\n2201 11\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_bytes(Path(tmpdir), "sample.asc", first)
            before = load_spectral_record(str(path))
            path.write_bytes(second)
            after = load_spectral_record(str(path))

            np.testing.assert_array_equal(before.wavenumbers, after.wavenumbers)
            np.testing.assert_array_equal(before.intensities, after.intensities)
            assert before.admission_binding is not None
            assert after.admission_binding is not None
            self.assertNotEqual(
                before.admission_binding.raw_bytes_sha256,
                after.admission_binding.raw_bytes_sha256,
            )
            self.assertNotEqual(
                before.admission_binding.raw_byte_length,
                after.admission_binding.raw_byte_length,
            )
            self.assertEqual(
                before.admission_binding.native_content_sha256,
                after.admission_binding.native_content_sha256,
            )

    def test_valid_file_still_loads_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", _VALID_CONTENT)
            record = load_spectral_record(str(path))
            self.assertEqual(record.wavenumbers.tolist(), [2200.0, 2201.0, 2202.0])
            self.assertEqual(record.intensities.tolist(), [10.0, 11.5, 14.0])

    def test_minimum_valid_file_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "2200 10\n2201 11\n")
            record = load_spectral_record(str(path))
            self.assertEqual(record.wavenumbers.size, MIN_SPECTRAL_POINTS)

    def test_non_finite_rows_are_still_skipped_when_enough_points_remain(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "2200 10\n2201 nan\n2202 inf\n2203 13\n")
            record = load_spectral_record(str(path))
            self.assertEqual(record.wavenumbers.tolist(), [2200.0, 2203.0])

    def test_rejection_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(MalformedSpectrumError, ValueError))

    def test_all_non_finite_file_is_rejected_with_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "2200 nan\n2201 inf\n2202 -inf\n")
            with self.assertRaises(MalformedSpectrumError) as ctx:
                load_spectral_record(str(path))
            message = str(ctx.exception)
            self.assertIn("non-finite rows: 3", message)
            self.assertIn("usable points: 0", message)
            self.assertIn(f"required: {MIN_SPECTRAL_POINTS}", message)
            self.assertIn("sample.asc", message)

    def test_all_malformed_file_is_rejected_with_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "2200 oops\n2201 x\n2202\n")
            with self.assertRaises(MalformedSpectrumError) as ctx:
                load_spectral_record(str(path))
            message = str(ctx.exception)
            self.assertIn("malformed rows: 3", message)
            self.assertIn("usable points: 0", message)

    def test_insufficient_points_file_is_rejected_with_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "2200 10\n")
            with self.assertRaises(MalformedSpectrumError) as ctx:
                load_spectral_record(str(path))
            self.assertIn("usable points: 1", str(ctx.exception))

    def test_header_only_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write(Path(tmpdir), "sample.asc", "Date and Time: Thu Sep 12 14:10:11.123 2024\n")
            with self.assertRaises(MalformedSpectrumError) as ctx:
                load_spectral_record(str(path))
            message = str(ctx.exception)
            self.assertIn("usable points: 0", message)
            self.assertIn("data rows: 0", message)


class BatchLoadTests(unittest.TestCase):
    def test_duplicate_grid_is_skipped_but_descending_unique_grid_is_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            duplicate = _write(root, "duplicate.asc", "2200 10\n2200 11\n2201 12\n")
            valid = _write(root, "descending.asc", "2202 12\n2201 11\n2200 10\n")
            admission = load_spectral_data(str(root))
            self.assertEqual([record.filepath for record in admission.loaded], [str(valid)])
            self.assertEqual([entry.filepath for entry in admission.skipped], [str(duplicate)])
            self.assertIn("duplicate", admission.skipped[0].reason or "")
            np.testing.assert_array_equal(admission.records[0].intensities, [12.0, 11.0, 10.0])
            with self.assertRaises(InputAdmissionError):
                admission.require_complete()

    def test_malformed_files_are_skipped_and_valid_ones_survive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spot = Path(tmpdir) / "SPOT A1"
            spot.mkdir(parents=True)
            _write(spot, "good.asc", _VALID_CONTENT)
            _write(spot, "bad.asc", "2200 nan\n2201 inf\n")

            admission = load_spectral_data(str(spot))

            self.assertEqual(admission.discovered, tuple(sorted(str(item) for item in spot.glob("*.asc"))))
            self.assertEqual(len(admission.loaded), 1)
            self.assertTrue(admission.loaded[0].filepath.endswith("good.asc"))
            self.assertEqual(len(admission.skipped), 1)
            self.assertTrue(admission.skipped[0].filepath.endswith("bad.asc"))
            self.assertIn("non-finite rows: 2", admission.skipped[0].reason or "")
            with self.assertRaises(InputAdmissionError):
                admission.require_complete()
            self.assertIs(admission.require_complete(acknowledged=True), admission)

    def test_threaded_batch_load_applies_the_same_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spot = Path(tmpdir) / "SPOT A1"
            spot.mkdir(parents=True)
            for index in range(3):
                _write(spot, f"good{index}.asc", _VALID_CONTENT)
            _write(spot, "bad.asc", "2200 oops\n2201 oops\n")

            admission = load_spectral_data(str(spot), max_workers=4)

            self.assertEqual(len(admission.loaded), 3)
            self.assertTrue(
                all(
                    not record.filepath.endswith("bad.asc")
                    for record in admission.loaded
                )
            )
            self.assertEqual(len(admission.skipped), 1)

    def test_empty_and_all_malformed_cohorts_are_distinct_from_peakless_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            empty = load_spectral_data(str(root))
            self.assertEqual(empty.discovered, ())
            with self.assertRaises(NoReadableSpectraError):
                empty.require_readable()

            _write(root, "bad.asc", "2200 nan\n2201 inf\n")
            malformed = load_spectral_data(str(root))
            self.assertEqual(len(malformed.discovered), 1)
            self.assertEqual(len(malformed.skipped), 1)
            with self.assertRaises(NoReadableSpectraError):
                malformed.require_complete(acknowledged=True)

    def test_serial_batch_load_propagates_cancellation_before_later_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spot = Path(tmpdir) / "SPOT A1"
            spot.mkdir(parents=True)
            for index in range(3):
                _write(spot, f"sample{index}.asc", _VALID_CONTENT)
            loaded_paths: list[str] = []

            def load_one(path: str):
                loaded_paths.append(path)
                return object()

            def cancel_after_first() -> None:
                if loaded_paths:
                    raise CancelledError()

            with patch("sers_core.io.load_spectral_record", side_effect=load_one):
                with self.assertRaises(CancelledError):
                    load_spectral_data(
                        str(spot),
                        max_workers=1,
                        cancel_check=cancel_after_first,
                    )

            self.assertEqual(len(loaded_paths), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
