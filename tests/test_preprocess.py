import builtins
import importlib.util
import unittest
import warnings
from datetime import datetime
from unittest.mock import patch

import numpy as np
from scipy.optimize import curve_fit
from scipy.sparse.linalg import MatrixRankWarning

from sers_core.models import gaussian, pseudo_voigt
from sers_core import preprocess
from sers_core.preprocess import (
    extract_roi,
    endpoint_equal_min_max_normalize,
    background_match_normalize_records,
    prepare_analysis_record,
    prepare_analysis_spectrum,
    remove_background_full,
    remove_background_roi,
    remove_background_roi_with_context,
)
from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping


def _baseline_spec(
    method: str,
    parameters: dict[str, object],
) -> BaselineSpec:
    return BaselineSpec(
        method=method,
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=25.0,
        provider="project_endpoint" if method == "endpoint" else "pybaselines",
        provider_version="project-endpoint/v1" if method == "endpoint" else "1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )

class PreprocessTests(unittest.TestCase):
    def test_sparse_baseline_overflow_fails_instead_of_returning_nan(self) -> None:
        for method in (preprocess.als_baseline, preprocess.arpls_baseline):
            with self.subTest(method=method.__name__):
                with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
                    warnings.simplefilter("ignore", MatrixRankWarning)
                    with self.assertRaises(ValueError):
                        method(np.arange(5.0), lam=1e308, niter=1)

    def test_short_roi_does_not_substitute_requested_baseline(self) -> None:
        x = np.asarray([2200.0, 2201.0, 2202.0])
        y = np.asarray([1.0, 4.0, 2.0])
        for method in ("als", "arpls", "poly"):
            with self.subTest(method=method), self.assertRaises(ValueError):
                remove_background_roi(x, y, background_method=method)
        with self.assertRaises(ValueError):
            remove_background_roi(x, y, use_als=True)
        corrected, baseline = remove_background_roi(x, y, background_method="endpoint")
        np.testing.assert_allclose(baseline, [1.0, 1.5, 2.0])
        np.testing.assert_allclose(corrected, [0.0, 2.5, 0.0])

    def test_short_roi_baseline_error_propagates_through_wrappers(self) -> None:
        x = np.asarray([2200.0, 2201.0, 2202.0])
        y = np.asarray([1.0, 4.0, 2.0])
        record = SpectralRecord("short.asc", None, 0.0, 0, "A", "A", x, y, {})
        with self.assertRaises(ValueError):
            remove_background_full(record, background_method="als")
        with self.assertRaises(ValueError):
            remove_background_roi_with_context(
                x, y, (2200.0, 2202.0), background_method="arpls",
            )

    def test_polynomial_baseline_is_stable_under_large_coordinate_offset(self) -> None:
        x = 1e9 + np.linspace(-1.0, 1.0, 101)
        centered = x - 1e9
        y = 2.0 + 0.3 * centered - 0.2 * centered**2 + 0.1 * centered**3
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.RankWarning)
            baseline = preprocess.polynomial_baseline(x, y)
        np.testing.assert_allclose(baseline, y, rtol=0.0, atol=1e-12)

    def test_zero_signal_als_retains_finite_baseline(self) -> None:
        with np.errstate(all="raise"):
            actual = preprocess.als_baseline(np.zeros(4), lam=1.0, niter=3)
        np.testing.assert_array_equal(actual, np.zeros(4))

    def test_minmax_normalizes_extreme_finite_range(self) -> None:
        with np.errstate(all="raise"):
            actual = preprocess.min_max_normalize(np.array([-1e308, 0.0, 1e308]))
        np.testing.assert_array_equal(actual, [0.0, 0.5, 1.0])
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                preprocess.min_max_normalize(np.array([0.0, invalid]))

    def test_noise_estimate_scales_with_intensity_units(self) -> None:
        signal = np.random.default_rng(719).normal(size=101)
        expected = preprocess.first_difference_mad_sigma(signal)
        self.assertAlmostEqual(
            preprocess.first_difference_mad_sigma(signal * 1e-20) / 1e-20,
            expected,
        )
        self.assertGreater(preprocess.first_difference_mad_sigma(np.zeros(4)), 0.0)

    def test_background_match_keeps_native_narrow_peak_shape(self) -> None:
        x = np.linspace(2000.0, 2400.0, 401)
        y = 0.2 + 0.0001 * (x - 2000.0) + gaussian(x, 1.0, 2230.0, 0.65)
        record = SpectralRecord("native.asc", None, 0.0, 0, "SPOT A1", "A", x, y, {})
        actual = background_match_normalize_records([record], retain_full_range=True)[0]
        peak_window = np.abs(x - 2230.0) < 5.0
        np.testing.assert_array_equal(actual.wavenumbers, x)
        np.testing.assert_allclose(
            actual.intensities[peak_window],
            preprocess.min_max_normalize(y)[peak_window],
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_array_equal(record.intensities, y)

    def test_background_match_fallback_preserves_native_observations(self) -> None:
        x = np.linspace(2000.0, 2400.0, 401)
        y = gaussian(x, 1.0, 2230.0, 0.65)
        record = SpectralRecord("fallback.asc", None, 0.0, 0, "SPOT A1", "A", x, y, {})
        with patch("sers_core.preprocess._normalization_is_plausible", return_value=False):
            actual = background_match_normalize_records([record], retain_full_range=True)[0]
        np.testing.assert_array_equal(actual.intensities, preprocess.min_max_normalize(y))

    def test_disjoint_records_use_individual_normalization(self) -> None:
        records = [
            SpectralRecord("left.asc", None, 0.0, 0, "A", "A",
                           np.linspace(2000.0, 2100.0, 21), np.arange(21.0)**2, {}),
            SpectralRecord("right.asc", None, 1.0, 0, "A", "A",
                           np.linspace(2200.0, 2300.0, 21), np.arange(21.0)**0.5, {}),
        ]
        for original, actual in zip(
            records, background_match_normalize_records(records, retain_full_range=True),
            strict=True,
        ):
            np.testing.assert_array_equal(actual.wavenumbers, original.wavenumbers)
            np.testing.assert_array_equal(
                actual.intensities, preprocess.min_max_normalize(original.intensities)
            )

    def test_remove_background_roi_endpoint(self) -> None:
        x = np.linspace(2200.0, 2260.0, 300)
        baseline = np.linspace(100.0, 140.0, x.size)
        y = baseline + gaussian(x, amp=20.0, cen=2230.0, sigma=2.5)

        corrected, _ = remove_background_roi(x, y, use_als=False)
        self.assertLess(abs(corrected[0]), 1e-7)
        self.assertLess(abs(corrected[-1]), 1e-7)
        self.assertGreater(float(np.max(corrected)), 10.0)

    def test_remove_background_full_sorts_wavenumber(self) -> None:
        x = np.linspace(2200.0, 2260.0, 200)
        y = np.linspace(80.0, 95.0, x.size) + gaussian(x, amp=8.0, cen=2235.0, sigma=1.8)
        record = SpectralRecord(
            filepath="dummy.asc",
            datetime=datetime.now(),
            voltage=0.0,
            suffix=0,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x[::-1],
            intensities=y[::-1],
            metadata={},
        )

        x_sorted, y_corrected = remove_background_full(record, use_als=False)
        self.assertTrue(np.all(np.diff(x_sorted) >= 0))
        self.assertEqual(x_sorted.size, y_corrected.size)

    def test_prepare_analysis_spectrum_normalizes_full_range_then_crops(self) -> None:
        x = np.asarray([1980.0, 2000.0, 2100.0, 2400.0, 2420.0])
        y = np.asarray([99.0, 10.0, 80.0, 50.0, 999.0])
        record = SpectralRecord(
            filepath="dummy.asc",
            datetime=datetime.now(),
            voltage=0.0,
            suffix=0,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x,
            intensities=y,
            metadata={},
        )

        x_window, y_normalized = prepare_analysis_spectrum(record)

        np.testing.assert_allclose(x_window, [2000.0, 2100.0, 2400.0])
        expected_full = (y - np.min(y)) / (np.max(y) - np.min(y))
        np.testing.assert_allclose(y_normalized, expected_full[[1, 2, 3]])

    def test_endpoint_equal_min_max_normalize_levels_window_edges(self) -> None:
        x = np.asarray([2000.0, 2200.0, 2400.0])
        y = np.asarray([10.0, 80.0, 50.0])

        normalized = endpoint_equal_min_max_normalize(x, y)

        self.assertAlmostEqual(float(normalized[0]), float(normalized[-1]), places=12)
        self.assertAlmostEqual(float(np.min(normalized)), 0.0, places=12)
        self.assertAlmostEqual(float(np.max(normalized)), 1.0, places=12)

    def test_prepare_analysis_record_adds_processing_metadata(self) -> None:
        x = np.linspace(1900.0, 2500.0, 7)
        y = np.linspace(5.0, 35.0, x.size)
        record = SpectralRecord(
            filepath="dummy.asc",
            datetime=datetime.now(),
            voltage=0.0,
            suffix=0,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x,
            intensities=y,
            metadata={"existing": True},
        )

        processed = prepare_analysis_record(record)

        self.assertTrue(processed.metadata["existing"])
        self.assertEqual(processed.metadata["analysis_wavenumber_range"], (2000.0, 2400.0))
        self.assertEqual(
            processed.metadata["normalization"],
            "minmax_full_wavenumber_range_before_analysis_crop",
        )
        self.assertGreaterEqual(float(np.min(processed.wavenumbers)), 2000.0)
        self.assertLessEqual(float(np.max(processed.wavenumbers)), 2400.0)

    def test_background_match_normalization_excludes_major_peak_and_overlaps_background(self) -> None:
        x = np.linspace(1700.0, 2700.0, 800)
        records = []
        for index, scale in enumerate((1.0, 1.35, 0.75)):
            background = scale * (0.9 - 0.00055 * (x - 1700.0)) + 0.06 * index
            peak = 0.75 * np.exp(-((x - 2225.0) ** 2) / (2.0 * 5.0**2))
            shoulder = 0.16 * np.exp(-((x - 1910.0) ** 2) / (2.0 * 28.0**2))
            records.append(
                SpectralRecord(
                    filepath=f"dummy_{index}.asc",
                    datetime=datetime.now(),
                    voltage=float(index),
                    suffix=index,
                    spot_folder=f"SPOT A{index}",
                    spot_letter="A",
                    wavenumbers=x,
                    intensities=background + peak + shoulder,
                    metadata={},
                )
            )

        minmax_stack = []
        matched = background_match_normalize_records(records, retain_full_range=True, max_peaks=2, peak_pad_cm1=20.0)
        matched_stack = []
        background_mask = (x < 2180.0) | (x > 2270.0)
        for raw, processed in zip(records, matched):
            raw_norm = (raw.intensities - np.min(raw.intensities)) / (np.max(raw.intensities) - np.min(raw.intensities))
            minmax_stack.append(raw_norm[background_mask])
            matched_stack.append(processed.intensities[background_mask])

        minmax_spread = float(np.mean(np.std(np.vstack(minmax_stack), axis=0)))
        matched_spread = float(np.mean(np.std(np.vstack(matched_stack), axis=0)))

        self.assertLess(matched_spread, minmax_spread * 0.65)
        self.assertEqual(matched[0].metadata["normalization"], "background_match_major_peak_excluded_safe")
        self.assertTrue(matched[0].metadata["background_match_peak_intervals"])

    def test_background_match_preserves_excluded_peak_height(self) -> None:
        x = np.linspace(1700.0, 2700.0, 900)
        records = []
        for index, (scale, offset) in enumerate(((1.0, 0.0), (1.45, 0.08), (0.72, -0.03))):
            background = scale * (0.42 - 0.00016 * (x - 1700.0)) + offset
            peak = scale * 1.9 * np.exp(-((x - 2224.0) ** 2) / (2.0 * 5.0**2))
            records.append(
                SpectralRecord(
                    filepath=f"peak_{index}.asc",
                    datetime=datetime.now(),
                    voltage=float(index),
                    suffix=index,
                    spot_folder="SPOT A1",
                    spot_letter="A",
                    wavenumbers=x,
                    intensities=background + peak,
                    metadata={},
                )
            )

        matched = background_match_normalize_records(records, retain_full_range=True, max_peaks=1, peak_pad_cm1=25.0)
        peak_mask = (x >= 2212.0) & (x <= 2236.0)
        background_mask = (x < 2170.0) | (x > 2280.0)

        for processed in matched:
            background_values = processed.intensities[background_mask]
            background_high = float(np.percentile(background_values, 99.0))
            background_span = float(np.percentile(background_values, 99.0) - np.percentile(background_values, 1.0))
            peak_max = float(np.max(processed.intensities[peak_mask]))
            self.assertGreater(peak_max, background_high + 2.5 * background_span)

    def test_background_match_falls_back_when_linear_match_is_implausible(self) -> None:
        x = np.linspace(1650.0, 2700.0, 700)
        records = []
        for index in range(5):
            background = 1.0 - 0.00045 * (x - 1650.0) + 0.04 * index
            peak = 0.55 * np.exp(-((x - 2220.0) ** 2) / (2.0 * 7.0**2))
            if index == 2:
                background = background + 1.8 * np.exp(-((x - 2250.0) ** 2) / (2.0 * 18.0**2))
            records.append(
                SpectralRecord(
                    filepath=f"odd_{index}.asc",
                    datetime=datetime.now(),
                    voltage=float(index),
                    suffix=index,
                    spot_folder="SPOT A1",
                    spot_letter="A",
                    wavenumbers=x,
                    intensities=background + peak,
                    metadata={},
                )
            )

        matched = background_match_normalize_records(records, retain_full_range=True, max_peaks=3, peak_pad_cm1=20.0)
        for record in matched:
            self.assertLess(float(np.max(record.intensities) - np.min(record.intensities)), 8.0)
            self.assertGreater(float(np.min(record.intensities)), -2.0)

    def test_extract_roi_returns_empty_when_range_does_not_overlap(self) -> None:
        x = np.linspace(1000.0, 1020.0, 10)
        y = np.arange(x.size, dtype=float)

        x_roi, y_roi = extract_roi(x, y, (2180.0, 2280.0))

        self.assertEqual(x_roi.size, 0)
        self.assertEqual(y_roi.size, 0)

    def test_context_arpls_reduces_left_edge_bias(self) -> None:
        x_full = np.linspace(2140.0, 2260.0, 800)
        true_center = 2224.0
        roi = (2198.0, 2244.0)
        peak = pseudo_voigt(x_full, 1300.0, true_center, 7.5, 0.35)
        fluorescence = 900.0 * np.exp(-(x_full - 2140.0) / 18.0) + 40.0
        trend = 0.12 * (x_full - 2200.0)
        y_full = peak + fluorescence + trend

        x_roi, y_roi = extract_roi(x_full, y_full, roi)
        endpoint_corrected, _ = remove_background_roi(
            x_roi,
            y_roi,
            use_als=False,
            background_method="endpoint",
        )
        x_ctx, context_corrected, _ = remove_background_roi_with_context(
            x_full,
            y_full,
            roi=roi,
            context_pad_cm1=25.0,
            background_method="arpls",
            arpls_lambda=1e5,
            arpls_ratio=1e-6,
            arpls_niter=50,
        )
        self.assertEqual(x_ctx.size, x_roi.size)

        def _fit_center(x: np.ndarray, y: np.ndarray) -> float:
            amp0 = max(float(np.max(y) - np.min(y)), 1.0)
            cen0 = float(x[int(np.argmax(y))])
            p0 = [amp0, cen0, 6.0, 0.5]
            bounds = ([0.0, roi[0], 0.2, 0.0], [1e6, roi[1], 40.0, 1.0])
            params, _ = curve_fit(pseudo_voigt, x, y, p0=p0, bounds=bounds, maxfev=30000)
            return float(params[1])

        endpoint_error = abs(_fit_center(x_roi, endpoint_corrected) - true_center)
        context_error = abs(_fit_center(x_ctx, context_corrected) - true_center)
        self.assertLess(context_error, endpoint_error)


class ProjectBaselineProviderTests(unittest.TestCase):
    def _provider(self):
        provider_type = getattr(preprocess, "ProjectBaselineProvider", None)
        self.assertIsNotNone(
            provider_type,
            "ProjectBaselineProvider is the required concrete Wave 1A baseline adapter.",
        )
        return provider_type()

    def _require_pybaselines(self):
        self.assertIsNotNone(
            importlib.util.find_spec("pybaselines"),
            "pybaselines==1.2.1 must be installed for provider baseline methods.",
        )
        from pybaselines import Baseline

        return Baseline

    def test_endpoint_estimate_uses_project_adapter_without_pybaselines(self) -> None:
        provider = self._provider()
        x = np.asarray([2200.0, 2201.5, 2203.0, 2204.5], dtype=np.float64)
        y = np.asarray([10.0, 14.0, 16.0, 22.0], dtype=np.float64)
        spec = _baseline_spec("endpoint", {})
        original_import = builtins.__import__

        def reject_pybaselines(name, *args, **kwargs):
            if name == "pybaselines" or name.startswith("pybaselines."):
                raise ModuleNotFoundError("pybaselines deliberately unavailable")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_pybaselines):
            result = provider.estimate(x, y, spec)

        np.testing.assert_allclose(result.baseline, np.interp(x, [x[0], x[-1]], [y[0], y[-1]]))
        np.testing.assert_allclose(result.corrected, y - result.baseline)
        self.assertEqual(dict(result.diagnostics)["provider"], "project_endpoint")
        self.assertEqual(result.converged, None)
        self.assertEqual(result.iterations, None)
        self.assertEqual(result.termination, "endpoint")

        estimate_baseline = getattr(preprocess, "estimate_baseline", None)
        self.assertTrue(
            callable(estimate_baseline),
            "estimate_baseline must delegate to ProjectBaselineProvider.",
        )
        delegated = estimate_baseline(x, y, spec)
        np.testing.assert_allclose(delegated.baseline, result.baseline)

    def test_irregular_endpoint_uses_uniform_grid_without_pybaselines(self) -> None:
        provider = self._provider()
        x = np.asarray([2200.0, 2200.5, 2201.0, 2202.0, 2203.0, 2204.0, 2205.5])
        y = np.asarray([1.0, 1.2, 1.3, 1.8, 1.9, 2.2, 2.8])
        spec = _baseline_spec("endpoint", {})
        original_import = builtins.__import__

        def reject_pybaselines(name, *args, **kwargs):
            if name == "pybaselines" or name.startswith("pybaselines."):
                raise ModuleNotFoundError("pybaselines deliberately unavailable")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_pybaselines):
            result = provider.estimate(x, y, spec)

        median_spacing = float(np.median(np.diff(x)))
        uniform_x = x[0] + median_spacing * np.arange(7, dtype=np.float64)
        uniform_y = np.interp(uniform_x, x, y)
        uniform_endpoint = np.interp(
            uniform_x,
            [uniform_x[0], uniform_x[-1]],
            [uniform_y[0], uniform_y[-1]],
        )
        np.testing.assert_allclose(result.baseline, np.interp(x, uniform_x, uniform_endpoint))
        diagnostics = dict(result.diagnostics)
        self.assertTrue(diagnostics["irregular_grid_interpolated"])
        self.assertEqual(diagnostics["provider_point_count"], uniform_x.size)

    def test_provider_dispatches_pybaselines_methods_with_exact_spec_parameters(self) -> None:
        Baseline = self._require_pybaselines()
        provider = self._provider()
        x = np.linspace(2200.0, 2240.0, 81, dtype=np.float64)
        y = (
            80.0
            + 0.1 * (x - x[0])
            + 18.0 * np.exp(-0.5 * ((x - 2220.0) / 1.8) ** 2)
            + np.random.default_rng(419).normal(0.0, 0.15, x.size)
        )
        cases = (
            (
                "arpls",
                {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
                {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
            ),
            (
                "asls",
                {"lam": 100000.0, "p": 0.001, "tol": 0.0, "max_iter": 10, "diff_order": 2},
                {"lam": 100000.0, "p": 0.001, "tol": 0.0, "max_iter": 10, "diff_order": 2},
            ),
            (
                "iarpls",
                {"lam": 321000.0, "tol": 5e-5, "max_iter": 17, "diff_order": 2},
                {"lam": 321000.0, "tol": 5e-5, "max_iter": 17, "diff_order": 2},
            ),
            (
                "rolling_ball",
                {"half_window_cm1": 4.0, "smooth_half_window_cm1": 1.0},
                {"half_window": 8, "smooth_half_window": 2},
            ),
            (
                "snip",
                {
                    "max_half_window_cm1": 4.0,
                    "decreasing": True,
                    "smooth_half_window_cm1": 1.0,
                    "filter_order": 2,
                },
                {
                    "max_half_window": 8,
                    "decreasing": True,
                    "smooth_half_window": 2,
                    "filter_order": 2,
                },
            ),
        )

        for method, parameters, provider_kwargs in cases:
            with self.subTest(method=method):
                spec = _baseline_spec(method, parameters)
                result = provider.estimate(x, y, spec)
                expected, _ = getattr(Baseline(x_data=x), method)(y, **provider_kwargs)

                np.testing.assert_allclose(result.baseline, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(result.corrected, y - expected, rtol=1e-12, atol=1e-12)
                diagnostics = dict(result.diagnostics)
                self.assertEqual(diagnostics["provider"], "pybaselines")
                self.assertEqual(diagnostics["provider_version"], "1.2.1")
                self.assertEqual(diagnostics["method"], method)
                self.assertEqual(dict(diagnostics["requested_parameters"]), parameters)
                self.assertEqual(dict(diagnostics["effective_parameters"]), provider_kwargs)

    def test_provider_outputs_are_independent_readonly_float64_arrays(self) -> None:
        provider = self._provider()
        x = np.asarray([2200, 2201, 2202, 2203], dtype=np.int32)
        y = np.asarray([10, 13, 18, 25], dtype=np.int32)

        result = provider.estimate(x, y, _baseline_spec("endpoint", {}))

        for array in (result.x, result.baseline, result.corrected):
            self.assertEqual(array.dtype, np.dtype(np.float64))
            self.assertFalse(array.flags.writeable)
        self.assertFalse(np.shares_memory(result.x, x))
        self.assertFalse(np.shares_memory(result.baseline, y))
        self.assertFalse(np.shares_memory(result.corrected, y))
        self.assertFalse(np.shares_memory(result.baseline, result.corrected))
        x[:] = 0
        y[:] = 0
        np.testing.assert_allclose(result.x, [2200.0, 2201.0, 2202.0, 2203.0])
        np.testing.assert_allclose(result.corrected, [0.0, -2.0, -2.0, 0.0])
    def test_provider_rejects_nonfinite_short_mismatched_and_unsorted_inputs(self) -> None:
        provider = self._provider()
        endpoint = _baseline_spec("endpoint", {})
        invalid_cases = (
            (
                np.asarray([2200.0, 2201.0, 2202.0]),
                np.asarray([1.0, np.nan, 3.0]),
                "finite",
            ),
            (
                np.asarray([2200.0, 2201.0, 2202.0]),
                np.asarray([1.0, 2.0]),
                "same length",
            ),
            (
                np.asarray([2200.0, np.nan, 2202.0]),
                np.asarray([1.0, 2.0, 3.0]),
                "finite",
            ),
            (
                np.asarray([[2200.0, 2201.0, 2202.0]]),
                np.asarray([[1.0, 2.0, 3.0]]),
                "one-dimensional",
            ),
            (
                np.asarray([2200.0, 2200.0, 2202.0]),
                np.asarray([1.0, 2.0, 3.0]),
                "strictly increasing",
            ),
            (
                np.asarray([2200.0]),
                np.asarray([1.0]),
                "at least two",
            ),
        )

        for x, y, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    provider.estimate(x, y, endpoint)
        with self.assertRaisesRegex(ValueError, "diff_order"):
            provider.estimate(
                np.asarray([2200.0, 2201.0]),
                np.asarray([1.0, 2.0]),
                _baseline_spec(
                    "arpls",
                    {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
                ),
            )

    def test_irregular_grid_baseline_interpolates_back_to_original_x(self) -> None:
        Baseline = self._require_pybaselines()
        provider = self._provider()
        x = 2200.0 + np.concatenate(([0.0], np.cumsum(np.tile([0.5, 1.5], 40))))
        y = (
            50.0
            + 0.35 * (x - x[0])
            + 7.0 * np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2)
            + np.random.default_rng(541).normal(0.0, 0.15, x.size)
        )
        spec = _baseline_spec(
            "arpls",
            {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
        )

        result = provider.estimate(x, y, spec)
        median_spacing = float(np.median(np.diff(x)))
        uniform_x = float(x[0]) + median_spacing * np.arange(81, dtype=np.float64)
        uniform_y = np.interp(uniform_x, x, y)
        uniform_baseline, _ = Baseline(x_data=uniform_x).arpls(
            uniform_y,
            lam=100000.0,
            tol=1e-6,
            max_iter=50,
            diff_order=2,
        )

        np.testing.assert_array_equal(result.x, x)
        np.testing.assert_allclose(
            result.baseline,
            np.interp(x, uniform_x, uniform_baseline),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_array_equal(result.corrected, y - result.baseline)
        diagnostics = dict(result.diagnostics)
        self.assertEqual(diagnostics["irregular_grid_policy"], "uniform_baseline_interpolation")
        self.assertTrue(diagnostics["irregular_grid_interpolated"])
        self.assertEqual(diagnostics["requested_grid_step_cm1"], median_spacing)
        self.assertEqual(diagnostics["effective_grid_step_cm1"], median_spacing)

    def test_provider_exposes_method_specific_convergence_diagnostics(self) -> None:
        self._require_pybaselines()
        provider = self._provider()
        x = np.linspace(2200.0, 2240.0, 81)
        y = 20.0 + 0.15 * (x - x[0]) + 10.0 * np.exp(-0.5 * ((x - 2220.0) / 2.0) ** 2)
        y += np.random.default_rng(571).normal(0.0, 0.15, x.size)
        iterative = (
            _baseline_spec("arpls", {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2}),
            _baseline_spec("iarpls", {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2}),
        )
        for spec in iterative:
            with self.subTest(method=spec.method):
                result = provider.estimate(x, y, spec)
                history = np.asarray(dict(result.diagnostics)["tol_history"], dtype=np.float64)
                self.assertGreater(history.size, 0)
                self.assertTrue(np.all(np.isfinite(history)))
                self.assertEqual(result.iterations, history.size)
                self.assertTrue(result.converged)
                self.assertEqual(result.termination, "converged")
                np.testing.assert_allclose(
                    result.baseline, 20.0 + 0.15 * (x - x[0]), atol=0.2, rtol=0.0
                )

        asls = provider.estimate(
            x,
            y,
            _baseline_spec(
                "asls",
                {"lam": 100000.0, "p": 0.001, "tol": 0.0, "max_iter": 10, "diff_order": 2},
            ),
        )
        asls_history = np.asarray(dict(asls.diagnostics)["tol_history"], dtype=np.float64)
        self.assertEqual(asls.iterations, asls_history.size)
        self.assertEqual(asls.converged, None)
        self.assertEqual(asls.termination, "fixed_iteration_limit")

        for spec in (
            _baseline_spec("endpoint", {}),
            _baseline_spec(
                "rolling_ball",
                {"half_window_cm1": 4.0, "smooth_half_window_cm1": 1.0},
            ),
            _baseline_spec(
                "snip",
                {
                    "max_half_window_cm1": 4.0,
                    "decreasing": True,
                    "smooth_half_window_cm1": 1.0,
                    "filter_order": 2,
                },
            ),
        ):
            with self.subTest(method=spec.method):
                result = provider.estimate(x, y, spec)
                self.assertEqual(result.converged, None)
                self.assertEqual(result.iterations, None)
                self.assertNotIn("tol_history", dict(result.diagnostics))
                self.assertEqual(result.termination, spec.method)

    def test_zero_signal_reports_weighting_failure_without_claiming_convergence(self) -> None:
        self._require_pybaselines()
        from pybaselines.utils import ParameterWarning

        provider = self._provider()
        x = np.linspace(2200.0, 2240.0, 81)
        y = np.zeros_like(x)
        for method in ("arpls", "iarpls"):
            with self.subTest(method=method):
                spec = _baseline_spec(
                    method,
                    {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
                )
                with self.assertWarns(ParameterWarning):
                    result = provider.estimate(x, y, spec)
                self.assertFalse(result.converged)
                self.assertEqual(result.termination, "insufficient_negative_residuals")
                self.assertEqual(result.iterations, 0)
                self.assertEqual(dict(result.diagnostics)["negative_residual_count"], 0)
                np.testing.assert_array_equal(result.baseline, y)
                np.testing.assert_array_equal(result.corrected, y)

    def test_iteration_limit_is_distinct_from_weighting_failure(self) -> None:
        self._require_pybaselines()
        provider = self._provider()
        x = np.linspace(2200.0, 2240.0, 81)
        y = (
            20.0
            + 10.0 * np.exp(-0.5 * ((x - 2220.0) / 2.0) ** 2)
            + np.random.default_rng(613).normal(0.0, 0.15, x.size)
        )
        for method in ("arpls", "iarpls"):
            with self.subTest(method=method):
                result = provider.estimate(
                    x,
                    y,
                    _baseline_spec(
                        method,
                        {"lam": 100000.0, "tol": 1e-6, "max_iter": 1, "diff_order": 2},
                    ),
                )
                self.assertFalse(result.converged)
                self.assertEqual(result.termination, "iteration_limit")
                self.assertGreaterEqual(
                    dict(result.diagnostics)["negative_residual_count"], 2
                )

    def test_provider_checks_cancellation_before_and_after_a_bounded_call(self) -> None:
        self._require_pybaselines()
        provider = self._provider()
        x = np.linspace(2200.0, 2240.0, 81)
        y = 10.0 + 0.1 * x
        y += np.random.default_rng(626).normal(0.0, 0.15, x.size)
        spec = _baseline_spec("arpls", {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2})

        class Cancelled(RuntimeError):
            pass

        with self.assertRaises(Cancelled):
            provider.estimate(x, y, spec, cancel_check=lambda: (_ for _ in ()).throw(Cancelled()))

        calls = 0

        def cancel_after_provider_call() -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise Cancelled()

        with self.assertRaises(Cancelled):
            provider.estimate(x, y, spec, cancel_check=cancel_after_provider_call)
        self.assertEqual(calls, 2)

    def test_missing_pybaselines_fails_its_methods_without_disabling_endpoint(self) -> None:
        provider = self._provider()
        x = np.asarray([2200.0, 2201.0, 2202.0, 2203.0])
        y = np.asarray([10.0, 12.0, 15.0, 19.0])
        native_import = builtins.__import__

        def reject_pybaselines(name, *args, **kwargs):
            if name == "pybaselines" or name.startswith("pybaselines."):
                raise ModuleNotFoundError("pybaselines deliberately unavailable")
            return native_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_pybaselines):
            endpoint = provider.estimate(x, y, _baseline_spec("endpoint", {}))
            with self.assertRaisesRegex(ImportError, "pybaselines"):
                provider.estimate(
                    x,
                    y,
                    _baseline_spec(
                        "arpls",
                        {"lam": 100000.0, "tol": 1e-6, "max_iter": 50, "diff_order": 2},
                    ),
                )

        np.testing.assert_allclose(endpoint.corrected, [0.0, -1.0, -1.0, 0.0])


if __name__ == "__main__":
    unittest.main()


class IsolatedImpulseTests(unittest.TestCase):
    def test_despike_native_spacing_positive_negative_nonflat_runs(self) -> None:
        x = 1900.0 + np.cumsum(np.resize([0.54, 0.70, 0.63, 0.66], 1024))
        clean = 1000.0 + 0.01 * x + np.random.default_rng(981).normal(0, 2, x.size)
        original_x = x.copy()
        for width, shape in ((1, [200]), (2, [180, 200]), (3, [140, 200, 160])):
            for sign in (-1, 1):
                with self.subTest(width=width, sign=sign):
                    observed = clean.copy()
                    observed[400:400 + width] += sign * np.asarray(shape)
                    original_y = observed.copy()
                    result, audit = preprocess.despike_spectrum(x, observed)
                    self.assertEqual(audit["corrected_indices"], list(range(400, 400 + width)))
                    outside = np.ones(x.size, dtype=bool)
                    outside[400:400 + width] = False
                    np.testing.assert_array_equal(result[outside], observed[outside])
                    np.testing.assert_array_equal(observed, original_y)
                    np.testing.assert_array_equal(x, original_x)
                    self.assertLess(float(np.max(np.abs(result - clean))), 6.0)

    def test_despike_native_spacing_steep_baselines_both_directions(self) -> None:
        x = 1900.0 + np.cumsum(np.resize([0.54, 0.70, 0.63, 0.66], 1024))
        noise = np.random.default_rng(981).normal(0, 2, x.size)
        original_x = x.copy()
        for slope in (-100.0, 100.0):
            clean = 50000.0 + slope * (x - x[0]) + noise
            for width, shape in ((1, [200]), (2, [180, 200]), (3, [140, 200, 160])):
                for sign in (-1, 1):
                    with self.subTest(slope=slope, width=width, sign=sign):
                        observed = clean.copy()
                        observed[400:400 + width] += sign * np.asarray(shape)
                        original_y = observed.copy()
                        result, audit = preprocess.despike_spectrum(x, observed)
                        self.assertEqual(
                            audit["corrected_indices"], list(range(400, 400 + width)),
                        )
                        outside = np.ones(x.size, dtype=bool)
                        outside[400:400 + width] = False
                        np.testing.assert_array_equal(result[outside], observed[outside])
                        np.testing.assert_array_equal(observed, original_y)
                        np.testing.assert_array_equal(x, original_x)
                        self.assertLess(float(np.max(np.abs(result - clean))), 12.0)

    def test_despike_preserves_resolved_narrow_peak_apex_with_noise(self) -> None:
        x = 1900.0 + np.arange(1024) * 0.64
        noise = np.random.default_rng(981).normal(0, 2, x.size)
        for sigma in (0.64, 1.28, 3.0):
            for sign in (-1, 1):
                with self.subTest(sigma=sigma, sign=sign):
                    observed = 1000.0 + 0.01 * x + noise + sign * 900.0 * np.exp(-0.5 * ((x - x[400]) / sigma) ** 2)
                    result, audit = preprocess.despike_spectrum(x, observed)
                    np.testing.assert_array_equal(result, observed)
                    self.assertEqual(audit["corrected_indices"], [])

    def test_despike_uses_noise_not_contaminated_flank_levels(self) -> None:
        x = 1900.0 + np.arange(1024) * 0.6
        clean = 1000.0 + np.random.default_rng(981).normal(0, 1, x.size)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                observed = clean.copy()
                observed[397:401] = 1000.0 + sign * np.asarray([20., 35., 45., 125.])
                before = observed.copy()

                result, audit = preprocess.despike_spectrum(x, observed)

                self.assertIn(400, audit["corrected_indices"])
                expected = np.interp(x[400], x[[399, 401]], before[[399, 401]])
                self.assertAlmostEqual(result[400], expected)
                np.testing.assert_array_equal(observed, before)
                outside = np.ones(x.size, dtype=bool)
                outside[audit["corrected_indices"]] = False
                np.testing.assert_array_equal(result[outside], before[outside])

    def test_despike_audits_contaminated_but_resolved_shoulders(self) -> None:
        x = 1900.0 + np.arange(1024) * 0.6
        clean = 1000.0 + np.random.default_rng(981).normal(0, 1, x.size)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                observed = clean.copy()
                observed[397:405] = 1000.0 + sign * np.asarray(
                    [20., 40., 70., 130., 125., 85., 40., 20.]
                )

                result, audit = preprocess.despike_spectrum(x, observed)

                np.testing.assert_array_equal(result[400:402], observed[400:402])
                proposal = next(
                    item for item in audit["unrepaired_proposals"]
                    if {400, 401}.issubset(item["indices"])
                )
                self.assertEqual(proposal["reason"], "ambiguous_shape")

    def test_despike_leaves_gaussian_measurement_noise_unchanged(self) -> None:
        x = 1900.0 + np.arange(1024) * 0.64
        rng = np.random.default_rng(87002)
        for _ in range(100):
            baseline = np.linspace(1000.0, 2000.0, x.size)
            observed = baseline + rng.normal(size=x.size) * np.sqrt(baseline)
            result, audit = preprocess.despike_spectrum(x, observed)
            np.testing.assert_array_equal(result, observed)
            self.assertEqual(audit["corrected_indices"], [])

    def test_despike_keeps_width_gate_and_does_not_repair_four_samples(self) -> None:
        x = 1900.0 + np.arange(1024) * 0.64
        clean = 1000.0 + np.random.default_rng(981).normal(0, 2, x.size)
        for width, max_width in ((3, 1.0), (4, 5.0)):
            with self.subTest(width=width, max_width=max_width):
                observed = clean.copy()
                observed[400:400 + width] += 200.0
                result, audit = preprocess.despike_spectrum(x, observed, max_width_cm1=max_width)
                np.testing.assert_array_equal(result, observed)
                self.assertEqual(audit["corrected_indices"], [])
                self.assertEqual(audit["rejected_indices"], list(range(400, 400 + width)))

    def test_aggregate_entry_repairs_actual_three_sample_shape_below_edge_threshold(self) -> None:
        # Native SPOTD1 0.10 V samples 1376..1388. The surrounding synthetic
        # noise reproduces a first-difference MAD near the measured value 17.
        native_x = np.asarray([
            2535.3896, 2535.9751, 2536.5608, 2537.1472, 2537.7327,
            2538.3181, 2538.9033, 2539.4897, 2540.0750, 2540.6599,
            2541.2451, 2541.8303, 2542.4150,
        ])
        native_y = np.asarray([
            9497., 9496., 9488., 9499., 9483., 9659., 9791.,
            9633., 9491., 9450., 9503., 9498., 9449.,
        ])
        x = np.concatenate((
            native_x[0] - 0.5856 * np.arange(400, 0, -1), native_x,
            native_x[-1] + 0.5856 * np.arange(1, 612),
        ))
        measured = 9490.0 + np.random.default_rng(981).normal(0.0, 18.0, x.size)
        measured[400:413] = native_y
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                observed = 9490.0 + sign * (measured - 9490.0)
                raw = observed.copy()
                differences = np.diff(observed)
                center = np.median(differences)
                mad = np.median(np.abs(differences - center))
                scores = 0.6745 * np.abs(differences[404:408] - center) / mad
                self.assertTrue(np.all(scores < 8.0))
                result, audit = preprocess.despike_spectrum(x, observed)
                self.assertEqual(audit['threshold'], 8.0)
                self.assertEqual(audit['corrected_indices'], [405, 406, 407])
                proposal = audit['aggregate_candidates'][0]
                self.assertEqual(proposal['indices'], [405, 406, 407])
                self.assertGreater(proposal['left_score'], 8.0)
                self.assertGreater(proposal['right_score'], 8.0)
                expected = raw.copy()
                expected[405:408] = np.interp(x[405:408], x[[404, 408]], raw[[404, 408]])
                np.testing.assert_array_equal(result, expected)
                np.testing.assert_array_equal(observed, raw)
                # The physical-width guard still rejects the same entry.
                too_wide, narrow_audit = preprocess.despike_spectrum(x, observed, max_width_cm1=1.0)
                np.testing.assert_array_equal(too_wide, observed)
                self.assertEqual(narrow_audit['corrected_indices'], [])

    def test_aggregate_entry_preserves_resolved_gaussian_and_broad_peaks(self) -> None:
        x = 1900.0 + np.cumsum(np.resize([0.56, 0.61, 0.58, 0.59], 1024))
        noise = np.random.default_rng(981).normal(0.0, 18.0, x.size)
        for sigma, amplitude in ((0.7, 350.0), (0.8, 400.0), (3.0, 900.0), (12.0, 900.0)):
            for sign in (-1, 1):
                with self.subTest(sigma=sigma, sign=sign):
                    observed = 9490.0 + sign * (noise + amplitude * np.exp(-0.5 * ((x - x[500]) / sigma) ** 2))
                    result, audit = preprocess.despike_spectrum(x, observed)
                    np.testing.assert_array_equal(result, observed)
                    self.assertEqual(audit['corrected_indices'], [])
                    if sigma < 1.0:
                        self.assertTrue(any(item['indices'] == [499, 500, 501] for item in audit['aggregate_candidates']))
                    if sigma == 0.7:
                        proposal = next(
                            item for item in audit["unrepaired_proposals"]
                            if 500 in item["indices"]
                        )
                        self.assertEqual(proposal["reason"], "local_significance")

    def test_aggregate_entry_requires_two_monotone_legs_above_threshold(self) -> None:
        x = np.arange(7) * 0.5
        # A single strong leg, cancelling reversals, and an excursion below
        # threshold cannot turn into an aggregate impulse proposal.
        for differences in ([0., 160., 150., -20., -20., 0.],
                            [0., 180., -20., 160., -140., -160.],
                            [0., 120., 120., -120., -120., 0.]):
            with self.subTest(differences=differences):
                proposals = preprocess._aggregate_despike_components(
                    x, np.asarray(differences), 0.0, 17.0, 8.0, 2.0,
                )
                self.assertEqual(proposals, [])

    def test_despike_exempts_isolated_single_sample_on_coarse_grating_and_supports_mad_window(self) -> None:
        x = 1900.0 + np.arange(200) * 1.6  # coarse spacing > 1.0 cm^-1
        clean = 1000.0 + np.random.default_rng(77).normal(0.0, 2.0, x.size)
        observed = clean.copy()
        observed[90] += 300.0
        repaired, audit = preprocess.despike_spectrum(
            x, observed, max_width_cm1=1.0, local_mad_window_points=4,
        )
        self.assertEqual(audit["corrected_indices"], [90])
        self.assertLess(abs(repaired[90] - clean[90]), 15.0)
        with self.assertRaises(ValueError):
            preprocess.despike_spectrum(x, observed, local_mad_window_points=0)

    def test_whittaker_reference_dx_scales_lambda_and_records_diagnostics(self) -> None:
        from sers_core.types import BaselineSpec, freeze_json_mapping

        x_ref = np.linspace(2180.0, 2280.0, int(round(100.0 / 0.63)) + 1)
        x_fine = np.linspace(2180.0, 2280.0, int(round(100.0 / 0.315)) + 1)
        y_fine = 50.0 + 0.01 * (x_fine - 2180.0) + np.random.default_rng(11).normal(0.0, 0.2, x_fine.size)
        spec = BaselineSpec(
            method="iarpls",
            parameters=freeze_json_mapping({
                "lam": 1e5, "tol": 1e-6, "max_iter": 200, "diff_order": 2, "reference_dx_cm1": 0.63,
            }),
            context_pad_cm1=25.0,
            provider="pybaselines",
            provider_version="1.2.1",
            irregular_grid_policy="uniform_baseline_interpolation",
        )
        captured = {}
        from unittest.mock import patch

        def fake_iarpls(_self, values, **kwargs):
            captured.update(kwargs)
            return np.zeros_like(values), {"tol_history": np.array([1e-7])}

        with patch("pybaselines.Baseline.iarpls", autospec=True, side_effect=fake_iarpls):
            result = preprocess.estimate_baseline(x_fine, y_fine, spec)
        expected_lam = 1e5 * ((0.63 / float(np.median(np.diff(x_fine)))) ** 4)
        self.assertNotIn("reference_dx_cm1", captured)
        self.assertAlmostEqual(captured["lam"], expected_lam, places=3)
        self.assertAlmostEqual(float(dict(result.diagnostics)["scaled_lam"]), expected_lam, places=3)
        self.assertGreater(x_ref.size, 10)
