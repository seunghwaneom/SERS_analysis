from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
import warnings
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np

matplotlib.use("Agg", force=True)

from sers_core.analysis import _linear_fit_with_scores, compute_correlated_slope_inference
from sers_core.config import (
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
    validate_acquisition_profile,
)
from sers_core.models import pseudo_voigt
from sers_core.plotting import (
    _close_figure,
    _gallery_representative_fit,
    build_analysis_gallery_figures,
    build_analysis_gallery_result,
    build_region_scientific_figures,
    build_staged_global_fit_voltage_figures,
    build_staged_center_voltage_figures,
    build_staged_fit_overlay_figures,
    build_staged_voltage_set_summary_figures,
    build_representative_fit_residual_figure,
    export_staged_center_voltage_plots,
    intensity_axis_label,
)
from sers_core.types import (
    AggregateSlopeResult,
    AnalysisResult,
    BaselineChallengeSpec,
    CandidateSet,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    MatrixFitProvenance,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakComponentFit,
    ParameterUncertainty,
    ResidualDiagnostics,
    RegionAnalysisResult,
    SelectedRegion,
    SpotSlopeResult,
    VoltageMatrixQCCell,
    VoltageMatrixRow,
    VoltageSetMatrix,
)
from sers_core.visuals import get_visual_style, resolve_export_theme


class VisualWorkflowTests(unittest.TestCase):
    def _intensity_plan(self, result, provenance):
        plan = result.plan
        return resolve_analysis_plan(build_analysis_plan_draft(
            lifecycle="assessed", acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates, selected_regions=plan.selected_regions,
            recommendations=plan.recommendations, partial_decisions=plan.final_decisions,
            preprocessing_provenance=provenance,
        ))

    def test_intensity_labels_use_recorded_normalization_in_priority_order(self) -> None:
        result = self._scientific_plot_result()
        for normalization, suffix in (
            ("none", ""),
            ("minmax", " (normalized units)"),
            ("background_match", " (normalized units)"),
            ("unrecognized", ""),
            (None, ""),
        ):
            with self.subTest(normalization=normalization):
                changed = replace(result, plan=self._intensity_plan(result, {"normalization": normalization}))
                self.assertEqual(intensity_axis_label(changed), f"Intensity{suffix}")
                self.assertEqual(intensity_axis_label(changed, "Residual"), f"Residual{suffix}")
        draft = build_analysis_plan_draft(
            lifecycle="discovered", acquisition_profile=result.plan.acquisition_profile,
            candidates=result.plan.candidates, preprocessing_provenance={"normalization": "background_match"},
        )
        mixed = replace(result, plan=self._intensity_plan(result, {"normalization": "none"}),
                        diagnostics={"normalization": "minmax"})
        self.assertEqual(intensity_axis_label(mixed), "Intensity")
        drafted = replace(mixed, plan=None, draft=draft, region_results=())
        self.assertEqual(intensity_axis_label(drafted), "Intensity (normalized units)")
        unknown_plan = self._intensity_plan(result, {"normalization": "unrecognized"})
        self.assertEqual(intensity_axis_label(replace(mixed, plan=unknown_plan)), "Intensity")
        absent_plan = self._intensity_plan(result, {})
        self.assertEqual(intensity_axis_label(replace(mixed, plan=absent_plan)), "Intensity (normalized units)")
        self.assertEqual(intensity_axis_label(replace(mixed, plan=absent_plan, diagnostics={})), "Intensity")
        empty_draft = replace(draft, preprocessing_provenance={})
        self.assertEqual(intensity_axis_label(replace(drafted, draft=empty_draft, diagnostics={"normalization": "none"})), "Intensity")

    def test_intensity_labels_preserve_overlay_voltage_and_gallery_numeric_data(self) -> None:
        base = self._scientific_plot_result()
        region = base.region_results[0]
        representative, reason = _gallery_representative_fit(region)
        self.assertIsNone(reason)
        self.assertIsNotNone(representative)
        snapshots = {}
        for normalization, suffix in (("none", ""), ("minmax", " (normalized units)"),
                                      ("background_match", " (normalized units)"), ("unknown", "")):
            with self.subTest(normalization=normalization):
                result = replace(base, plan=self._intensity_plan(base, {"normalization": normalization}))
                overlays = build_staged_fit_overlay_figures(result)
                summaries = build_staged_voltage_set_summary_figures(result)
                gallery = build_analysis_gallery_result(result, max_figures=5)
                figures = (*overlays.values(), *summaries.values(), *gallery.figures.values())
                try:
                    for (_, filepath), figure in overlays.items():
                        fit = next(item for item in region.fits if item.filepath == filepath)
                        overlay, residual = figure.axes
                        self.assertEqual(overlay.get_ylabel(), f"Corrected intensity{suffix}")
                        self.assertEqual(residual.get_ylabel(), f"Residual{suffix}")
                        observed = next(line for line in overlay.lines if line.get_label() == "corrected data")
                        np.testing.assert_array_equal(observed.get_ydata(), fit.y_roi)
                        np.testing.assert_array_equal(residual.lines[0].get_ydata(), fit.y_roi - fit.fitted_y)
                    for key, figure in summaries.items():
                        labels = {axis.get_ylabel() for axis in figure.axes}
                        for quantity in ("Offset corrected intensity", "Height", "Fitted intensity"):
                            self.assertIn(f"{quantity}{suffix}", labels)
                        arrays = [np.asarray(line.get_ydata()).copy() for axis in figure.axes for line in axis.lines]
                        arrays.extend(np.asarray(image.get_array()).copy() for axis in figure.axes for image in axis.images)
                        if key in snapshots:
                            self.assertEqual(len(arrays), len(snapshots[key]))
                            for actual, expected in zip(arrays, snapshots[key]):
                                np.testing.assert_array_equal(actual, expected)
                        else:
                            snapshots[key] = arrays
                    fit_axis, residual_axis = gallery.figures[("region-one", "representative-fit-residual")].axes
                    fit_suffix = suffix or " (units unknown)"
                    self.assertEqual(fit_axis.get_ylabel(), f"Intensity{fit_suffix}")
                    self.assertEqual(residual_axis.get_ylabel(), f"Residual{fit_suffix}")
                    np.testing.assert_array_equal(fit_axis.lines[0].get_ydata(), representative.y_roi)
                    np.testing.assert_array_equal(residual_axis.lines[0].get_ydata(), representative.y_roi - representative.fitted_y)
                finally:
                    for figure in figures:
                        plt.close(figure)
        standalone = build_representative_fit_residual_figure(region, representative)
        try:
            self.assertEqual([axis.get_ylabel() for axis in standalone.axes],
                             ["Intensity (units unknown)", "Residual (units unknown)"])
        finally:
            plt.close(standalone)

    def _gallery_case_legacy_wrapper_returns_result_figures_mapping(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        gallery = build_analysis_gallery_result(result, max_figures=4)
        figures = build_analysis_gallery_figures(result, max_figures=4)
        try:
            self.assertEqual(gallery.status, "complete")
            self.assertIsInstance(figures, dict)
            self.assertEqual(tuple(figures), tuple(gallery.figures))
        finally:
            for figure in (*gallery.figures.values(), *figures.values()):
                plt.close(figure)

    def _gallery_case_budget_boundaries_are_exact_at_4r_minus_1_4r_4r_plus_1_and_6r(self) -> None:
        result = self._scientific_plot_result()
        insufficient = build_analysis_gallery_result(result, max_figures=3)
        mandatory = build_analysis_gallery_result(result, max_figures=4)
        one_optional = build_analysis_gallery_result(result, max_figures=5)
        all_optional = build_analysis_gallery_result(result, max_figures=6)
        try:
            self.assertEqual((insufficient.status, dict(insufficient.figures)), ("gallery_budget_insufficient", {}))
            expected_names = (
                "voltage-matrix-qc",
                "global-model-evidence",
                "spot-slope-small-multiples",
                "aggregate-slope-forest",
                "representative-fit-residual",
                "global-fit-voltage-set",
            )
            self.assertEqual(
                tuple(entry.figure_name for entry in insufficient.ordered_manifest),
                expected_names,
            )
            self.assertEqual(
                tuple(item.figure_name for item in insufficient.omissions),
                expected_names,
            )
            self.assertEqual(len(mandatory.figures), 4)
            self.assertEqual(len(one_optional.figures), 5)
            self.assertEqual(len(all_optional.figures), 6)
            self.assertEqual(
                tuple(all_optional.figures),
                (
                    ("region-one", "voltage-matrix-qc"),
                    ("region-one", "global-model-evidence"),
                    ("region-one", "spot-slope-small-multiples"),
                    ("region-one", "aggregate-slope-forest"),
                    ("region-one", "representative-fit-residual"),
                    ("region-one", "global-fit-voltage-set"),
                ),
            )
            self.assertEqual(
                tuple((entry.region_id, entry.figure_name) for entry in all_optional.ordered_manifest),
                tuple(all_optional.figures),
            )
        finally:
            for gallery in (mandatory, one_optional, all_optional):
                for figure in gallery.figures.values():
                    plt.close(figure)

    def _gallery_case_optional_allocation_skips_unavailable_and_continues_canonical_passes(self) -> None:
        result = self._scientific_plot_result()
        result.region_results[0].recommendation = replace(
            result.region_results[0].recommendation,
            assessment_input_sha256=None,
        )
        gallery = build_analysis_gallery_result(result, max_figures=5)
        try:
            self.assertIn(("region-one", "global-fit-voltage-set"), gallery.figures)
            self.assertTrue(
                any(
                    omission.figure_name == "representative-fit-residual"
                    for omission in gallery.omissions
                )
            )
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

    def test_fit_failed_builders_publish_only_mandatory_status_panels(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(
            region.recommendation,
            status="fit_failed",
            recommendation=None,
            assessments=tuple(
                replace(
                    assessment,
                    eligible=False,
                    rejection_reasons=("unresolved_residual_peak",),
                )
                for assessment in region.recommendation.assessments
            ),
        )

        gallery = build_analysis_gallery_result(result)
        region_figures = build_region_scientific_figures(region)
        try:
            expected = tuple(
                ("region-one", figure_name)
                for figure_name in (
                    "voltage-matrix-qc",
                    "global-model-evidence",
                    "spot-slope-small-multiples",
                    "aggregate-slope-forest",
                )
            )
            self.assertEqual(tuple(gallery.figures), expected)
            self.assertEqual(tuple(region_figures), expected)
            self.assertEqual(
                tuple(item.figure_name for item in gallery.omissions),
                ("representative-fit-residual", "global-fit-voltage-set"),
            )
            self.assertTrue(
                all(item.reason == "fit_failed" for item in gallery.omissions)
            )
            for figure in (*gallery.figures.values(), *region_figures.values()):
                visible = " ".join(
                    (
                        *(axis.get_title() for axis in figure.axes),
                        *(text.get_text() for axis in figure.axes for text in axis.texts),
                    )
                ).lower()
                self.assertEqual(figure.get_gid(), "unavailable:fit_failed")
                self.assertFalse(
                    any(
                        axis.lines or axis.collections or axis.images or axis.patches
                        for axis in figure.axes
                    )
                )
                for forbidden in (
                    "selected",
                    "eligible model evidence",
                    "matrix observations",
                    "spot slope",
                    "aggregate slope",
                    "residual",
                    "rmse",
                    "fitted trend",
                ):
                    self.assertNotIn(forbidden, visible)
        finally:
            for figure in (*gallery.figures.values(), *region_figures.values()):
                plt.close(figure)

    def test_fitted_without_finite_aicc_keeps_scientific_figures(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(region.recommendation,
                                        status="review_required_no_finite_aicc",
                                        recommendation=None)
        gallery = build_analysis_gallery_result(result)
        try:
            figure = gallery.figures[("region-one", "global-model-evidence")]
            assert any(axis.lines or axis.collections or axis.patches for axis in figure.axes)
            assert not any("fit_failed" == item.reason for item in gallery.omissions)
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

    def _gallery_case_global_overview_requests_one_figure_for_one_region(self) -> None:
        result = self._scientific_plot_result()
        with patch(
            "sers_core.plotting.build_staged_global_fit_voltage_figures",
            wraps=build_staged_global_fit_voltage_figures,
        ) as builder:
            gallery = build_analysis_gallery_result(result)
        try:
            self.assertEqual(builder.call_count, 1)
            self.assertEqual(builder.call_args.kwargs["max_figures"], 1)
            self.assertEqual(builder.call_args.kwargs["region_ids"], ("region-one",))
            self.assertIn(("region-one", "global-fit-voltage-set"), gallery.figures)
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

    def _gallery_case_representative_selection_uses_active_count_matrix_id_and_median_voltage_ties(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(
            region.recommendation,
            assessment_input_sha256="e" * 64,
        )
        gallery = build_analysis_gallery_result(result, max_figures=5)
        try:
            self.assertIn(("region-one", "representative-fit-residual"), gallery.figures)
            figure = gallery.figures[("region-one", "representative-fit-residual")]
            self.assertIn("fit quality", figure._suptitle.get_text())
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

        primary = region.voltage_matrices[0]
        secondary_matrix_id = "0" * 64
        secondary_rows = tuple(
            replace(
                row,
                matrix_id=secondary_matrix_id,
                record_id=f"C:/secondary/{row.spot_id}/{row.voltage:+.1f}.asc",
                canonical_filepath=f"C:/secondary/{row.spot_id}/{row.voltage:+.1f}.asc",
            )
            for row in primary.rows
        )
        secondary_cells = tuple(replace(cell, matrix_id=secondary_matrix_id) for cell in primary.qc_cells)
        secondary_mask = np.array(primary.active_mask, copy=True)
        secondary_mask[:2, 1:] = False
        secondary_x = np.array(primary.x, copy=True)
        secondary_y = np.array(primary.y, copy=True)
        secondary_sigma = np.array(primary.sigma, copy=True)
        for values in (secondary_x, secondary_y, secondary_sigma):
            values[~secondary_mask] = np.nan
        secondary = replace(
            primary,
            matrix_id=secondary_matrix_id,
            rows=secondary_rows,
            qc_cells=secondary_cells,
            active_mask=secondary_mask,
            x=secondary_x,
            y=secondary_y,
            sigma=secondary_sigma,
        )
        secondary_fits = tuple(
            replace(
                fit,
                filepath=f"C:/secondary/{fit.spot_letter}/{fit.voltage:+.1f}.asc",
                global_fit_id=secondary_matrix_id,
            )
            for fit in region.fits
        )
        primary_assessment = next(
            assessment
            for assessment in region.recommendation.assessments
            if assessment.choice == region.final_decision.choice
        )
        primary_provenance = primary_assessment.matrix_fit_provenance[0]
        secondary_provenance = replace(
            primary_provenance,
            matrix_id=secondary_matrix_id,
            matrix_input_sha256="f" * 64,
            objective_row_ids=tuple(
                (
                    secondary_matrix_id,
                    fit.spot_letter or "",
                    float(np.float64(fit.voltage)).hex(),
                    fit.filepath,
                )
                for fit in secondary_fits
            ),
        )
        region.recommendation = replace(
            region.recommendation,
            assessments=tuple(
                replace(
                    assessment,
                    matrix_fit_provenance=(primary_provenance, secondary_provenance),
                )
                if assessment.choice == region.final_decision.choice
                else assessment
                for assessment in region.recommendation.assessments
            ),
        )
        region.voltage_matrices = (primary, secondary)
        region.fits = (*region.fits, *secondary_fits)
        representative, reason = _gallery_representative_fit(region)
        self.assertIsNone(reason)
        self.assertIsNotNone(representative)
        self.assertEqual(representative.filepath, "C:/synthetic/A/+0.0.asc")

    def _gallery_case_representative_excludes_ineligible_failed_and_individual_only_rows_or_omits(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(region.recommendation, assessment_input_sha256="e" * 64)
        region.fits = tuple(replace(fit, fit_strategy="individual", global_fit_id=None) for fit in region.fits)
        gallery = build_analysis_gallery_result(result, max_figures=5)
        try:
            self.assertNotIn(("region-one", "representative-fit-residual"), gallery.figures)
            self.assertTrue(any(item.figure_name == "representative-fit-residual" for item in gallery.omissions))
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

    def _gallery_case_empty_and_no_eligible_states_keep_mandatory_status_panels(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),), failed=True)
        gallery = build_analysis_gallery_result(result, max_figures=4)
        try:
            self.assertEqual(tuple(key[1] for key in gallery.figures), (
                "voltage-matrix-qc", "global-model-evidence", "spot-slope-small-multiples", "aggregate-slope-forest",
            ))
            self.assertTrue(all(figure.axes for figure in gallery.figures.values()))
        finally:
            for figure in gallery.figures.values():
                plt.close(figure)

        profile = built_in_acquisition_profile()
        empty_result = AnalysisResult(
            records=[],
            raw_records=[],
            draft=build_analysis_plan_draft(
                lifecycle="needs_discovery",
                acquisition_profile=profile,
                preprocessing_provenance={
                    "profile_sha256": acquisition_profile_sha256(profile),
                    "normalization": "minmax",
                },
            ),
            plan=None,
            region_results=[],
            diagnostics={},
        )
        empty = build_analysis_gallery_result(empty_result)
        try:
            self.assertEqual(empty.status, "empty")
            expected_names = (
                "voltage-matrix-qc",
                "global-model-evidence",
                "spot-slope-small-multiples",
                "aggregate-slope-forest",
                "representative-fit-residual",
                "global-fit-voltage-set",
            )
            self.assertEqual(tuple(key[1] for key in empty.figures), expected_names[:4])
            self.assertEqual(
                tuple(entry.figure_name for entry in empty.ordered_manifest),
                expected_names,
            )
            self.assertEqual(
                tuple(item.figure_name for item in empty.omissions),
                expected_names[4:],
            )
            self.assertTrue(all(figure.axes for figure in empty.figures.values()))
        finally:
            for figure in empty.figures.values():
                plt.close(figure)

    def _gallery_case_closes_created_figures_on_failure_and_cancellation(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        before_failure = set(plt.get_fignums())
        with patch("sers_core.plotting.build_global_model_evidence_figure", side_effect=RuntimeError("injected failure")):
            failed = build_analysis_gallery_result(result, max_figures=4)
        self.assertEqual((failed.status, dict(failed.figures)), ("failed", {}))
        self.assertEqual(set(plt.get_fignums()), before_failure)
        before_cancel = set(plt.get_fignums())
        calls = 0
        def cancel_after_first() -> bool:
            nonlocal calls
            calls += 1
            return calls > 1
        cancelled = build_analysis_gallery_result(result, max_figures=4, cancel_check=cancel_after_first)
        self.assertEqual((cancelled.status, dict(cancelled.figures)), ("cancelled", {}))
        self.assertEqual(set(plt.get_fignums()), before_cancel)
        before_cancelled_error = set(plt.get_fignums())

        def cancel_with_future_error() -> None:
            raise CancelledError("gallery worker cancelled")

        cancelled_error = build_analysis_gallery_result(
            result,
            max_figures=4,
            cancel_check=cancel_with_future_error,
        )
        self.assertEqual((cancelled_error.status, dict(cancelled_error.figures)), ("cancelled", {}))
        self.assertEqual(set(plt.get_fignums()), before_cancelled_error)

    def test_visual_style_forces_paper_export_light(self) -> None:
        style = get_visual_style("paper", "dark", export=True)
        self.assertEqual(style.theme, "light")
        self.assertEqual(resolve_export_theme("paper", "dark"), "light")

    def test_legacy_gallery_characterization_preserves_existing_public_builders(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        figures = build_analysis_gallery_figures(
            result,
            max_fit_figures=0,
            max_figures=1,
        )
        self.assertEqual(figures, {})

































    def _staged_plot_result(
        self,
        regions: tuple[tuple[str, tuple[str, ...]], ...],
        *,
        failed: bool = False,
        challengers_enabled: bool = True,
        with_center_uncertainty: bool = False,
    ) -> AnalysisResult:
        base_profile = built_in_acquisition_profile()
        profile = validate_acquisition_profile(
            replace(
                base_profile,
                discovery=replace(
                    base_profile.discovery,
                    challengers=BaselineChallengeSpec(
                        enabled=challengers_enabled,
                        methods=("iarpls",) if challengers_enabled else (),
                        center_drift_cm1=1.0,
                        width_relative_drift=0.25,
                        count_mismatch_is_sensitive=True,
                    ),
                ),
            )
        )
        selected_regions = []
        candidates = []
        recommendations = []
        decisions = []
        region_results = []
        choices = (
            ModelChoice("pseudo_voigt", 1),
            ModelChoice("asymmetric_pseudo_voigt", 1),
            ModelChoice("pseudo_voigt", 2),
            ModelChoice("asymmetric_pseudo_voigt", 2),
        )
        for region_index, (region_id, component_ids) in enumerate(regions):
            candidate_ids = tuple(f"candidate-{region_id}-{index}" for index, _ in enumerate(component_ids))
            region = SelectedRegion(
                region_id=region_id,
                bounds_cm1=(2200.0 + region_index * 40.0, 2235.0 + region_index * 40.0),
                candidate_ids=candidate_ids,
                selection_origin="cli_plan",
                rationale="Synthetic staged plot region.",
            )
            selected_regions.append(region)
            candidates.extend(
                PeakCandidate(
                    candidate_id=candidate_id,
                    center_cm1=2215.0 + region_index * 40.0 + component_index * 7.0,
                    prominence=20.0,
                    width_cm1=None,
                    support_record_count=2,
                    total_record_count=2,
                    support_fraction=1.0,
                    observations=(),
                    flags=("baseline_sensitive", "width_unavailable"),
                )
                for component_index, candidate_id in enumerate(candidate_ids)
            )
            choice = choices[2 if len(component_ids) == 2 else 0]
            residual = ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=1.0,
                lag1_autocorrelation=0.1,
                max_abs_standardized=2.0,
                unresolved_peak_count=0,
                flags=("white_residuals",),
            )
            assessments = tuple(
                ModelAssessment(
                    choice=option,
                    record_count=2,
                    n_points=81,
                    n_parameters=option.component_count * 4,
                    neg2_log_likelihood=10.0 + option.component_count,
                    aic=20.0 + option.component_count,
                    aicc=20.0 if option == choice else 25.0 + option.component_count,
                    bic=22.0 + option.component_count,
                    covariance_condition=10.0,
                    eligible=True,
                    fit_status="fit_success",
                    rejection_reasons=(),
                    warning_codes=("active_parameter_bound",) if option != choice else (),
                    residuals=(residual,),
                )
                for option in choices
                if option.component_count <= len(component_ids)
            )
            recommendation = ComponentRecommendation(
                region_id=region_id,
                status="recommended",
                recommendation=choice,
                assessments=assessments,
                rationale="Synthetic selected staged model.",
                assessment_input_sha256="e" * 64,
            )
            decision = FinalRegionDecision(
                region_id=region_id,
                choice=choice,
                origin="cli_plan",
                override_reason=None,
                decided_by="test",
                decided_at="2026-08-28T00:00:00Z",
            )
            recommendations.append(recommendation)
            decisions.append(decision)
            fits = []
            for voltage in (-0.5, 0.5):
                x_values = np.linspace(*region.bounds_cm1, 81)
                components = tuple(
                    PeakComponentFit(
                        component_id=component_id,
                        candidate_id=candidate_ids[component_index],
                        height=25.0 - component_index * 3.0,
                        center_cm1=2215.0 + region_index * 40.0 + component_index * 7.0 + voltage,
                        sigma_cm1=2.0,
                        eta=0.4,
                        asymmetry=None,
                        fwhm_cm1=4.0,
                        standard_errors=(
                            ParameterUncertainty(
                                name=f"{component_id}.center_cm1",
                                standard_error=0.25,
                            ),
                        )
                        if with_center_uncertainty
                        else (),
                    )
                    for component_index, component_id in enumerate(component_ids)
                )
                fitted_y = sum(
                    (
                        pseudo_voigt(
                            x_values,
                            component.height,
                            component.center_cm1,
                            component.sigma_cm1,
                            component.eta,
                        )
                        for component in components
                    ),
                    np.zeros_like(x_values),
                )
                fits.append(
                    FitResult(
                        filepath=f"/tmp/staged/{region_id}-{voltage:+.1f}.asc",
                        region_id=region_id,
                        region_bounds_cm1=region.bounds_cm1,
                        model_family="pseudo_voigt",
                        components=components,
                        parameter_order=(),
                        covariance=None,
                        success=not failed,
                        error="synthetic failure" if failed else None,
                        voltage=voltage,
                        x_roi=x_values,
                        y_roi=fitted_y + 0.1,
                        fitted_y=fitted_y,
                        baseline_provenance=(
                            ("method", "arpls"),
                            ("provider", "pybaselines"),
                            ("provider_version", "1.2.1"),
                        ),
                        rmse=0.1,
                    )
                )
            region_results.append(
                RegionAnalysisResult(
                    region=region,
                    recommendation=recommendation,
                    final_decision=decision,
                    fits=fits,
                    summaries={},
                )
            )
        plan = resolve_analysis_plan(
            build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=profile,
                candidates=CandidateSet(
                    search_range_cm1=profile.region_search.search_range_cm1,
                    candidates=tuple(candidates),
                    config=profile.discovery,
                    record_ids=tuple(
                        fit.filepath
                        for region_result in region_results
                        for fit in region_result.fits
                    ),
                ),
                selected_regions=tuple(selected_regions),
                recommendations=tuple(recommendations),
                partial_decisions=tuple(decisions),
                preprocessing_provenance={
                    "profile_sha256": acquisition_profile_sha256(profile),
                    "normalization": "minmax",
                },
            )
        )
        return AnalysisResult(
            records=[],
            raw_records=[],
            draft=None,
            plan=plan,
            region_results=region_results,
            diagnostics={},
        )

    def _scientific_plot_result(self) -> AnalysisResult:
        result = self._staged_plot_result(
            (("region-one", ("component-a", "component-b")),)
        )
        region_result = result.region_results[0]
        matrix_id = "a" * 64
        matrix_rows = tuple(
            VoltageMatrixRow(
                matrix_id=matrix_id,
                spot_id=spot_id,
                voltage=voltage,
                record_id=f"C:/synthetic/{spot_id}/{voltage:+.1f}.asc",
                canonical_filepath=f"C:/synthetic/{spot_id}/{voltage:+.1f}.asc",
                row_status="included_global",
            )
            for voltage in (-1.0, 0.0, 1.0)
            for spot_id in ("A", "B")
        )
        numeric = np.ones((len(matrix_rows), 3), dtype=float)
        primary = VoltageSetMatrix(
            matrix_id=matrix_id,
            matrix_input_sha256="b" * 64,
            region_id="region-one",
            region_bounds_cm1=(2200.0, 2235.0),
            canonical_parent="C:/synthetic",
            selected_candidate_ids=("candidate-region-one-0", "candidate-region-one-1"),
            rows=matrix_rows,
            exclusions=(),
            qc_cells=(
                VoltageMatrixQCCell(matrix_id, "A", -1.0, "observed", ("record-A--1.0",)),
                VoltageMatrixQCCell(matrix_id, "A", 0.0, "duplicate_replicate", ("record-A-0a", "record-A-0b")),
                VoltageMatrixQCCell(matrix_id, "A", 1.0, "observed", ("record-A-+1.0",)),
                VoltageMatrixQCCell(matrix_id, "B", -1.0, "missing_expected_voltage", ()),
                VoltageMatrixQCCell(matrix_id, "B", 0.0, "observed", ("record-B-0.0",)),
                VoltageMatrixQCCell(matrix_id, "B", 1.0, "observed", ("record-B-+1.0",)),
            ),
            status="global_eligible",
            input_errors=(),
            x=numeric,
            y=numeric,
            sigma=numeric,
            active_mask=np.ones_like(numeric, dtype=bool),
        )
        secondary = VoltageSetMatrix(
            matrix_id="c" * 64,
            matrix_input_sha256="d" * 64,
            region_id="region-one",
            region_bounds_cm1=(2200.0, 2235.0),
            canonical_parent="C:/synthetic-ineligible",
            selected_candidate_ids=("candidate-region-one-0",),
            rows=(),
            exclusions=(),
            qc_cells=(
                VoltageMatrixQCCell("c" * 64, "C", 0.0, "missing_expected_voltage", ()),
            ),
            status="global_ineligible_insufficient_voltage",
            input_errors=(),
            x=np.empty((0, 1), dtype=float),
            y=np.empty((0, 1), dtype=float),
            sigma=np.empty((0, 1), dtype=float),
            active_mask=np.empty((0, 1), dtype=bool),
        )

        fitted = []
        template = region_result.fits[0]
        for spot_index, spot_id in enumerate(("A", "B")):
            for voltage in (-1.0, 0.0, 1.0):
                components = tuple(
                    replace(
                        component,
                        center_cm1=(
                            2214.5
                            + component_index * 7.0
                            + spot_index * 0.3
                            + (0.8 - component_index * 0.25) * voltage
                        ),
                    )
                    for component_index, component in enumerate(template.components)
                )
                fitted.append(
                    replace(
                        template,
                        filepath=f"C:/synthetic/{spot_id}/{voltage:+.1f}.asc",
                        voltage=voltage,
                        spot_folder=f"spot-{spot_id}",
                        spot_letter=spot_id,
                        components=components,
                        fit_strategy="global_voltage_set",
                        global_fit_id=matrix_id,
                    )
                )

        interval_type = "local-linear correlated-covariance 95% interval"
        spot_slopes = (
            SpotSlopeResult("region-one", matrix_id, "pseudo_voigt_2", "candidate-region-one-0", "component-a", "A", "slope_included", "correlated_gls", 3, 0.80, 0.10, (0.604, 0.996), interval_type),
            SpotSlopeResult("region-one", matrix_id, "pseudo_voigt_2", "candidate-region-one-0", "component-a", "B", "slope_included", "correlated_gls", 3, 0.68, 0.12, (0.445, 0.915), interval_type),
            SpotSlopeResult("region-one", matrix_id, "pseudo_voigt_2", "candidate-region-one-1", "component-b", "A", "slope_ci_unavailable", "descriptive_ols", 3, 0.55, uncertainty_unavailable_reason="rank_deficient_center_covariance"),
        )
        aggregate_slopes = (
            AggregateSlopeResult("region-one", "candidate-region-one-0", "component-a", "aggregate_slope_available", "correlated_gls", 2, 2, 0.74, 0.08, (0.583, 0.897), interval_type, between_spot_sd=0.085),
            AggregateSlopeResult("region-one", "candidate-region-one-1", "component-b", "aggregate_slope_single_spot", "descriptive_ols", 1, 1, 0.55, uncertainty_unavailable_reason="single_spot_uncertainty_unavailable"),
        )
        provenance = MatrixFitProvenance(
            matrix_id=matrix_id,
            matrix_input_sha256="b" * 64,
            assessment_input_sha256="e" * 64,
            choice_id="pseudo_voigt_2",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=tuple(
                (
                    matrix_id,
                    fit.spot_letter or "",
                    float(np.float64(fit.voltage)).hex(),
                    fit.filepath,
                )
                for fit in fitted
            ),
            center_covariance=None,
            covariance_method=None,
            covariance_source=None,
            used_all_active_native_points=True,
        )
        assessments = tuple(
            replace(
                assessment,
                aicc=94.0 if assessment.choice == region_result.final_decision.choice else 102.0,
                bic=96.0 if assessment.choice == region_result.final_decision.choice else 105.0,
                eligible=assessment.choice == region_result.final_decision.choice,
                fit_status=(
                    "fit_success"
                    if assessment.choice == region_result.final_decision.choice
                    else "fit_failed"
                ),
                rejection_reasons=(
                    ()
                    if assessment.choice == region_result.final_decision.choice
                    else ("fit_failed",)
                ),
                matrix_fit_provenance=(
                    (provenance,)
                    if assessment.choice == region_result.final_decision.choice
                    else ()
                ),
            )
            for assessment in region_result.recommendation.assessments
        )
        region_result.recommendation = replace(
            region_result.recommendation,
            assessments=assessments,
            rationale="Pooled evidence selected the lowest eligible AICc/BIC choice.",
        )
        region_result.fits = tuple(fitted)
        region_result.voltage_matrices = (primary, secondary)
        region_result.spot_slopes = spot_slopes
        region_result.aggregate_slopes = aggregate_slopes
        return result

    def _save_task5_figure(self, figure, name: str) -> Path:
        artifact_dir = os.environ.get("SERS_TEST_ARTIFACT_DIR")
        if artifact_dir is None:
            return Path(name)
        destination = Path(artifact_dir) / name
        figure.savefig(destination, dpi=150, bbox_inches="tight")
        return destination

    def _correlated_scientific_plot_result(self) -> tuple[AnalysisResult, dict]:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        for fit in region.fits:
            if fit.voltage == 0.0:
                fit.components = tuple(
                    replace(component, center_cm1=component.center_cm1 + (0.7 if fit.spot_letter == "A" else -0.3))
                    for component in fit.components
                )
        provenance = next(
            item for assessment in region.recommendation.assessments
            for item in assessment.matrix_fit_provenance
        )
        order = tuple(
            CenterCovarianceOrderEntry(
                provenance.matrix_id, fit.spot_letter, float(fit.voltage).hex(),
                fit.filepath, component.candidate_id, component.component_id,
            )
            for fit in region.fits for component in fit.components
        )
        shared = np.linspace(-0.08, 0.15, len(order))
        values = np.diag(np.linspace(0.02, 0.11, len(order))) + np.outer(shared, shared)
        center_covariance = CenterCovariance(
            values, order, "winning_full_native_grid_weighted_jacobian",
            "dense", float(np.linalg.cond(values)),
        )
        provenance = replace(
            provenance, center_covariance=center_covariance,
            center_covariance_axis_ids=center_covariance.scalar_identity,
            covariance_method="dense",
            covariance_source="winning_full_native_grid_weighted_jacobian",
        )
        region.recommendation = replace(
            region.recommendation,
            assessments=tuple(
                replace(assessment, matrix_fit_provenance=(provenance,))
                if assessment.matrix_fit_provenance else assessment
                for assessment in region.recommendation.assessments
            ),
        )
        diagnostics: dict = {}
        region.spot_slopes, region.slope_covariance, region.aggregate_slopes = compute_correlated_slope_inference(
            region.region.region_id, provenance.choice_id, region.fits, (provenance,),
            diagnostic_collector=diagnostics,
        )
        return result, diagnostics

    def test_matrix_qc_plot_marks_observed_replicate_missing_and_failed_without_color_only_meaning(self) -> None:
        result = self._scientific_plot_result()
        figures = build_region_scientific_figures(result.region_results[0])
        try:
            self.assertEqual(
                tuple(figures),
                (
                    ("region-one", "voltage-matrix-qc"),
                    ("region-one", "global-model-evidence"),
                    ("region-one", "spot-slope-small-multiples"),
                    ("region-one", "aggregate-slope-forest"),
                ),
            )
            figure = figures[("region-one", "voltage-matrix-qc")]
            text = "\n".join(item.get_text() for axis in figure.axes for item in axis.texts)
            legend = " ".join(
                item.get_text()
                for legend in figure.legends
                for item in legend.get_texts()
            )
            for token in ("observed", "duplicate replicate", "missing", "failed", "ineligible"):
                self.assertIn(token, f"{text} {legend}".lower())
            self.assertTrue(any(collection.get_paths() for axis in figure.axes for collection in axis.collections))
            self._save_task5_figure(figure, "task-5-matrix-qc.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

        before = set(plt.get_fignums())
        calls = 0

        def cancel_after_first_figure() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 3

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            build_region_scientific_figures(
                result.region_results[0], cancel_check=cancel_after_first_figure
            )
        self.assertEqual(set(plt.get_fignums()), before)

    def test_global_evidence_plot_labels_delta_aicc_delta_bic_and_eligibility(self) -> None:
        result = self._scientific_plot_result()
        figures = build_region_scientific_figures(result.region_results[0])
        try:
            figure = figures[("region-one", "global-model-evidence")]
            visible = "\n".join(
                [axis.get_title() for axis in figure.axes]
                + [axis.get_xlabel() for axis in figure.axes]
                + [item.get_text() for axis in figure.axes for item in axis.texts]
                + [item.get_text() for axis in figure.axes for item in (axis.get_legend().get_texts() if axis.get_legend() else ())]
            )
            for token in ("ΔAICc", "ΔBIC", "eligible", "selected", "fit_failed"):
                self.assertIn(token, visible)
            self._save_task5_figure(figure, "task-5-model-evidence.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_spot_small_multiples_label_display_only_uncertainty(self) -> None:
        result = self._scientific_plot_result()
        figures = build_region_scientific_figures(result.region_results[0])
        try:
            figure = figures[("region-one", "spot-slope-small-multiples")]
            visible = "\n".join(
                [axis.get_title() for axis in figure.axes]
                + [axis.get_xlabel() for axis in figure.axes]
                + [axis.get_ylabel() for axis in figure.axes]
                + [item.get_text() for axis in figure.axes for item in axis.texts]
                + [item.get_text() for axis in figure.axes for item in (axis.get_legend().get_texts() if axis.get_legend() else ())]
                + [item.get_text() for legend in figure.legends for item in legend.get_texts()]
            )
            self.assertIn("Voltage (V)", visible)
            self.assertIn("Raman center (cm⁻¹)", visible)
            self.assertIn("slope uncertainty: not estimated (display-only)", visible)
            self.assertIn("0 V-fixed OLS", visible)
            self.assertIn("valid voltages: 3", visible)
            self.assertNotIn("0 V reference", visible)
            self.assertFalse(any(line.get_label() == "0 V reference" for axis in figure.axes for line in axis.lines))
            globally_fitted = next(
                line
                for line in figure.axes[0].lines
                if line.get_label() == "globally fitted center"
            )
            np.testing.assert_allclose(globally_fitted.get_xdata(), (-1.0, 0.0, 1.0))
            np.testing.assert_allclose(globally_fitted.get_ydata(), (2213.7, 2214.5, 2215.3))
            self._save_task5_figure(figure, "task-5-spot-slopes.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_scientific_spot_plots_anchor_ols_and_preserve_center_uncertainty(self) -> None:
        result, diagnostics = self._correlated_scientific_plot_result()
        region = result.region_results[0]
        figures = build_region_scientific_figures(region)
        try:
            figure = figures[("region-one", "spot-slope-small-multiples")]
            center_axes = [axis for axis in figure.axes if axis.get_ylabel() == "Raman center (cm⁻¹)"]
            residual_axes = [axis for axis in figure.axes if axis.get_ylabel() == "Center residual (cm⁻¹)"]
            statistics_axes = [
                axis for axis in figure.axes
                if any("center residual RMSE" in annotation.get_text() for annotation in axis.texts)
            ]
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            for legend in figure.legends:
                for axis in statistics_axes:
                    for annotation in axis.texts:
                        box = annotation.get_bbox_patch()
                        bounds = (box if box is not None else annotation).get_window_extent(renderer)
                        self.assertFalse(legend.get_window_extent(renderer).overlaps(bounds))
            slopes = sorted(region.spot_slopes, key=lambda spot: spot.identity)
            self.assertEqual(len(center_axes), len(slopes))
            self.assertEqual(len(residual_axes), len(slopes))
            self.assertEqual(len(statistics_axes), len(slopes))
            for family in (center_axes, residual_axes):
                self.assertEqual(len({axis.get_ylim() for axis in family}), 1)
            for statistics_axis in statistics_axes:
                self.assertNotIn(statistics_axis, (*center_axes, *residual_axes))
                for annotation in statistics_axis.texts:
                    box = annotation.get_bbox_patch()
                    self.assertIsNotNone(box)
                    annotation_bounds = box.get_window_extent(renderer)
                    for data_axis in (*center_axes, *residual_axes):
                        self.assertFalse(annotation_bounds.overlaps(data_axis.get_window_extent(renderer)))
            for axis, residual_axis, spot in zip(center_axes, residual_axes, slopes):
                diagnostic = diagnostics[spot.identity]
                legend = axis.get_legend()
                if legend is not None:
                    legend_bounds = legend.get_window_extent(renderer)
                    for annotation in axis.texts:
                        self.assertFalse(legend_bounds.overlaps(annotation.get_window_extent(renderer)))
                measured = next(line for line in axis.lines if line.get_label() == "globally fitted center")
                self.assertEqual(measured.get_linestyle(), "None")
                np.testing.assert_allclose(measured.get_xdata(), diagnostic["voltages"])
                np.testing.assert_allclose(measured.get_ydata(), diagnostic["centers"])
                trend = next(line for line in axis.lines if line.get_label() == "0 V-fixed OLS (display-only)")
                self.assertEqual(trend.get_linestyle(), "-")
                reference = diagnostic["centers"][diagnostic["voltages"] == 0.0].item()
                expected_slope = np.linalg.lstsq(
                    diagnostic["voltages"][:, None],
                    diagnostic["centers"] - reference, rcond=None,
                )[0].item()
                np.testing.assert_allclose(
                    trend.get_ydata(), reference + expected_slope * np.asarray(trend.get_xdata()),
                    rtol=1e-12, atol=1e-10,
                )
                self.assertEqual(trend.get_ydata()[trend.get_xdata() == 0.0].item(), reference)
                errorbar = next(
                    container for container in axis.containers
                    if isinstance(container, ErrorbarContainer) and container.get_label() == "center uncertainty (±1 SE)"
                )
                segments = errorbar.lines[2][0].get_segments()
                np.testing.assert_allclose(
                    [segment[:, 1] for segment in segments],
                    np.column_stack((diagnostic["centers"] - diagnostic["center_standard_errors"], diagnostic["centers"] + diagnostic["center_standard_errors"])),
                )
                self.assertEqual(residual_axis.get_title(), "")
                residual_points = next(
                    line for line in residual_axis.lines
                    if line.get_marker() not in (None, "None", "", " ")
                    and len(line.get_xdata()) == len(diagnostic["voltages"])
                )
                np.testing.assert_allclose(residual_points.get_xdata(), diagnostic["voltages"])
                expected_residuals = diagnostic["centers"] - (reference + expected_slope * diagnostic["voltages"])
                np.testing.assert_allclose(residual_points.get_ydata(), expected_residuals, atol=1e-10)
                self.assertEqual(residual_points.get_ydata()[diagnostic["voltages"] == 0.0].item(), 0.0)
                stats = statistics_axes[center_axes.index(axis)].texts[0].get_text()
                self.assertIn(f"slope: {expected_slope:.4g}", stats)
                self.assertIn(f"RMSE: {np.sqrt(np.mean(expected_residuals ** 2)):.3g}", stats)
            visible = "\n".join(text.get_text() for axis in figure.axes for text in axis.texts)
            for token in ("RMSE", "0 V-fixed OLS", "descriptive"):
                self.assertIn(token, visible)
            self.assertNotIn("trend Q/dof", visible)
            self._save_task5_figure(figure, "diagnostic-spot-slopes.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_legacy_global_center_plots_reuse_exact_gls_diagnostics_without_joining_observations(self) -> None:
        result, diagnostics = self._correlated_scientific_plot_result()
        figures = build_staged_center_voltage_figures(result)
        try:
            for (region_id, component_id), figure in figures.items():
                axis = figure.axes[0]
                relevant = {
                    identity[5]: diagnostic for identity, diagnostic in diagnostics.items()
                    if identity[0] == region_id and identity[4] == component_id
                }
                trends = [line for line in axis.lines if line.get_label().startswith("GLS trend")]
                self.assertEqual(len(trends), len(relevant))
                for trend in trends:
                    spot_id = trend.get_label().rsplit(" — ", 1)[1]
                    diagnostic = relevant[spot_id]
                    np.testing.assert_allclose(
                        trend.get_ydata(), diagnostic["intercept"] + diagnostic["slope"] * np.asarray(trend.get_xdata()),
                        rtol=1e-12, atol=1e-10,
                    )
                observations = [collection for collection in axis.collections if collection.get_label().startswith("observations — ")]
                self.assertEqual(len(observations), len(relevant))
                for observations_for_spot in observations:
                    diagnostic = relevant[observations_for_spot.get_label().rsplit(" — ", 1)[1]]
                    np.testing.assert_allclose(
                        observations_for_spot.get_offsets(), np.column_stack((diagnostic["voltages"], diagnostic["centers"])),
                    )
                self.assertFalse(any("observations" in line.get_label() for line in axis.lines))
                visible = "\n".join(text.get_text() for text in (*figure.texts, *axis.texts))
                for token in ("full center covariance (GLS)", "fit-center covariance SE=6/6", "RMSE", "trend Q/dof", "descriptive"):
                    self.assertIn(token, visible)
                self._save_task5_figure(figure, f"diagnostic-center-{component_id}.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_final_provenance_drives_gls_and_representative_with_stale_screening_scope(self) -> None:
        result, diagnostics = self._correlated_scientific_plot_result()
        region = result.region_results[0]
        provenance = next(
            item for assessment in region.recommendation.assessments
            for item in assessment.matrix_fit_provenance
        )
        region.final_fit_provenance = (replace(provenance, assessment_input_sha256="f" * 64),)
        stale_provenance = replace(
            provenance, center_covariance=None, center_covariance_axis_ids=(),
            covariance_method=None, covariance_source=None,
        )
        region.recommendation = replace(
            region.recommendation, assessment_input_sha256=provenance.assessment_input_sha256,
            assessments=tuple(
                replace(assessment, matrix_fit_provenance=(stale_provenance,))
                if assessment.matrix_fit_provenance else assessment
                for assessment in region.recommendation.assessments
            ),
        )
        screening_before = region.recommendation
        self.assertNotEqual(region.final_fit_provenance[0].assessment_input_sha256, screening_before.assessment_input_sha256)
        representative, reason = _gallery_representative_fit(region)
        self.assertIsNone(reason)
        self.assertIsNotNone(representative)
        self.assertEqual(representative.filepath, "C:/synthetic/A/+0.0.asc")
        gallery = build_analysis_gallery_result(result, max_figures=5)
        legacy_figures = build_staged_center_voltage_figures(result)
        try:
            representative_figure = gallery.figures[("region-one", "representative-fit-residual")]
            self.assertTrue(any(line.get_label() == "total fit" for axis in representative_figure.axes for line in axis.lines))
            scientific = gallery.figures[("region-one", "spot-slope-small-multiples")]
            axes = [axis for axis in scientific.axes if axis.get_ylabel() == "Raman center (cm⁻¹)"]
            slopes = sorted(region.spot_slopes, key=lambda item: (item.candidate_id, item.component_id, item.spot_id))
            self.assertEqual(len(axes), len(slopes))
            for axis, slope in zip(axes, slopes):
                diagnostic = diagnostics[slope.identity]
                scientific_line = next(
                    line for line in axis.lines
                    if line.get_label() == "0 V-fixed OLS (display-only)"
                )
                reference = diagnostic["centers"][diagnostic["voltages"] == 0.0].item()
                expected_slope = np.linalg.lstsq(
                    diagnostic["voltages"][:, None],
                    diagnostic["centers"] - reference, rcond=None,
                )[0].item()
                np.testing.assert_allclose(
                    scientific_line.get_ydata(),
                    reference + expected_slope * np.asarray(scientific_line.get_xdata()),
                    rtol=1e-12, atol=1e-10,
                )
                errorbar = next(
                    container for container in axis.containers
                    if isinstance(container, ErrorbarContainer)
                    and container.get_label() == "center uncertainty (±1 SE)"
                )
                segments = errorbar.lines[2][0].get_segments()
                np.testing.assert_allclose(
                    [(segment[1, 1] - segment[0, 1]) / 2 for segment in segments],
                    diagnostic["center_standard_errors"], rtol=1e-12, atol=1e-10,
                )
                legacy_axis = legacy_figures[(slope.region_id, slope.component_id)].axes[0]
                legacy_line = next(line for line in legacy_axis.lines if line.get_label() == f"GLS trend — {slope.spot_id}")
                np.testing.assert_allclose(
                    legacy_line.get_ydata(),
                    diagnostic["intercept"] + diagnostic["slope"] * np.asarray(legacy_line.get_xdata()),
                    rtol=1e-12, atol=1e-10,
                )
            self.assertIs(region.recommendation, screening_before)
        finally:
            for figure in (*gallery.figures.values(), *legacy_figures.values()):
                plt.close(figure)

    def _assert_spot_centers_fail_closed(self, result: AnalysisResult) -> None:
        figures = build_region_scientific_figures(result.region_results[0])
        figure = figures[("region-one", "spot-slope-small-multiples")]
        try:
            center_lines = [
                line
                for axis in figure.axes
                for line in axis.lines
                if line.get_label() in ("globally fitted center", "descriptive center trend")
            ]
            visible = "\n".join(
                item.get_text() for axis in figure.axes for item in axis.texts
            )
            self.assertEqual(center_lines, [])
            self.assertIn("No matched globally fitted centers", visible)
        finally:
            for generated in figures.values():
                plt.close(generated)

    def test_spot_centers_reject_individual_fit_scope(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        for fit in region.fits:
            fit.fit_strategy = "individual"
        self._assert_spot_centers_fail_closed(result)

    def test_spot_centers_reject_global_fit_with_mismatched_matrix_id(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        for fit in region.fits:
            fit.global_fit_id = "f" * 64
        self._assert_spot_centers_fail_closed(result)

    def test_spot_centers_reject_global_fit_with_mismatched_selected_choice_id(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(
            region.recommendation,
            assessments=tuple(
                replace(
                    assessment,
                    matrix_fit_provenance=tuple(
                        replace(item, choice_id="asymmetric_pseudo_voigt_2")
                        for item in assessment.matrix_fit_provenance
                    ),
                )
                for assessment in region.recommendation.assessments
            ),
        )
        self._assert_spot_centers_fail_closed(result)

    def test_spot_centers_reject_missing_global_fit_provenance(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        region.recommendation = replace(
            region.recommendation,
            assessments=tuple(
                replace(assessment, matrix_fit_provenance=())
                for assessment in region.recommendation.assessments
            ),
        )
        self._assert_spot_centers_fail_closed(result)

    def test_aggregate_forest_shows_correlated_mean_interval_or_explicit_unavailable_counts_method_and_between_spot_sd(self) -> None:
        result = self._scientific_plot_result()
        figures = build_region_scientific_figures(result.region_results[0])
        try:
            figure = figures[("region-one", "aggregate-slope-forest")]
            visible = "\n".join(
                [axis.get_title() for axis in figure.axes]
                + [axis.get_xlabel() for axis in figure.axes]
                + [item.get_text() for axis in figure.axes for item in axis.texts]
                + [item.get_text() for axis in figure.axes for item in (axis.get_legend().get_texts() if axis.get_legend() else ())]
            )
            for token in (
                "covariance-weighted mean",
                "±1 SE, local-linear correlated covariance",
                "valid/total: 2/2",
                "method: correlated_gls",
                "between-spot SD",
                "single_spot_uncertainty_unavailable",
            ):
                self.assertIn(token, visible)
            self.assertTrue(
                any(line.get_marker() == "D" for axis in figure.axes for line in axis.lines)
            )
            self._save_task5_figure(figure, "task-5-aggregate-forest.png")
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_slope_plot_titles_use_peak_centers_instead_of_generated_identity_hashes(self) -> None:
        result = self._scientific_plot_result()
        region = result.region_results[0]
        candidate_id = "peak-" + "5" * 64
        component_id = "component-0-" + candidate_id
        original_candidate = region.spot_slopes[0].candidate_id
        original_component = region.spot_slopes[0].component_id
        for fit in region.fits:
            fit.components = tuple(
                replace(component, candidate_id=candidate_id, component_id=component_id)
                if component.candidate_id == original_candidate and component.component_id == original_component
                else component
                for component in fit.components
            )
        region.spot_slopes = tuple(
            replace(slope, candidate_id=candidate_id, component_id=component_id)
            if slope.candidate_id == original_candidate and slope.component_id == original_component
            else slope
            for slope in region.spot_slopes
        )
        region.aggregate_slopes = tuple(
            replace(slope, candidate_id=candidate_id, component_id=component_id)
            if slope.candidate_id == original_candidate and slope.component_id == original_component
            else slope
            for slope in region.aggregate_slopes
        )
        figures = build_region_scientific_figures(region)
        figures.update(build_staged_global_fit_voltage_figures(result))
        try:
            for name in ("spot-slope-small-multiples", "aggregate-slope-forest"):
                figure = figures[("region-one", name)]
                figure.canvas.draw()
                titles = [axis.get_title() for axis in figure.axes]
                self.assertTrue(any("Peak ≈" in title and "component 1" in title for title in titles))
                self.assertTrue(all(candidate_id not in title and component_id not in title for title in titles))
                for axis in figure.axes:
                    bounds = axis.title.get_window_extent(figure.canvas.get_renderer())
                    self.assertGreaterEqual(bounds.x0, 0)
                    self.assertLessEqual(bounds.x1, figure.bbox.width)
            overview = figures[("region-one", "global-fit-voltage-set")]
            labels = [line.get_label() for axis in overview.axes for line in axis.lines]
            self.assertTrue(any("P1" in label and "cm⁻¹" in label for label in labels))
            self.assertTrue(all(candidate_id not in label and component_id not in label for label in labels))
            self.assertIn("spots A, B", overview._suptitle.get_text())
            self.assertNotIn(region.spot_slopes[0].matrix_id, overview._suptitle.get_text())
        finally:
            for figure in figures.values():
                plt.close(figure)

    def _staged_center_measurement_result(
        self,
        measurements: tuple[tuple[str, float, float, float | None], ...],
    ) -> AnalysisResult:
        result = self._staged_plot_result(
            (("region-one", ("component-a",)),),
            with_center_uncertainty=True,
        )
        source_fit = result.region_results[0].fits[0]
        source_component = source_fit.components[0]
        fits = []
        for index, (spot, voltage, center, center_standard_error) in enumerate(measurements):
            standard_errors = (
                ParameterUncertainty(
                    name="component-a.center_cm1",
                    standard_error=center_standard_error,
                ),
            ) if center_standard_error is not None else ()
            fits.append(
                replace(
                    source_fit,
                    filepath=f"/tmp/staged/{spot}-{index}.asc",
                    voltage=voltage,
                    spot_folder=spot,
                    components=(
                        replace(
                            source_component,
                            center_cm1=center,
                            standard_errors=standard_errors,
                        ),
                    ),
                )
            )
        result.region_results[0].fits = fits
        return result

    def test_staged_one_component_fit_overlay_labels_component_and_evidence(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        result.region_results[0].fits[0].rmse = "0.1"

        figures = build_staged_fit_overlay_figures(result)
        trend_figures = build_staged_center_voltage_figures(result)
        try:
            self.assertEqual(set(figures), {
                ("region-one", "/tmp/staged/region-one--0.5.asc"),
                ("region-one", "/tmp/staged/region-one-+0.5.asc"),
            })
            overlay = next(iter(figures.values()))
            labels = [line.get_label() for axis in overlay.axes for line in axis.lines]
            self.assertIn("P1", labels)
            self.assertFalse(any("candidate-region-one-0" in label for label in labels))
            self.assertIn("total fit", labels)
            self.assertIn("residual", labels)
            evidence = "\n".join(text.get_text() for text in [*overlay.texts, *overlay.axes[0].texts])
            self.assertIn("Baseline: arpls (pybaselines 1.2.1)", evidence)
            self.assertIn("Sensitivity challengers: iarpls", evidence)
            self.assertIn("Candidate flags: baseline_sensitive, width_unavailable", evidence)
            self.assertIn("Residual flags: white_residuals", evidence)
            self.assertIn("Residual RMSE: 0.1", evidence)
            self.assertEqual(set(trend_figures), {("region-one", "component-a")})
            axis = trend_figures[("region-one", "component-a")].axes[0]
            self.assertIn("region-one / component-a", axis.get_title())
            self.assertEqual(len(axis.collections), 1)
        finally:
            for figure in [*figures.values(), *trend_figures.values()]:
                plt.close(figure)

    def test_voltage_trend_shows_uncertainty_sample_quality_and_regression_without_joining_observations(self) -> None:
        result = self._staged_plot_result(
            (("region-one", ("component-a",)),),
            with_center_uncertainty=True,
        )
        failed = replace(
            result.region_results[0].fits[0],
            filepath="/tmp/staged/region-one-failed.asc",
            success=False,
            error="synthetic failure",
            voltage=0.0,
        )
        result.region_results[0].fits = (*result.region_results[0].fits, failed)

        figures = build_staged_center_voltage_figures(result)
        try:
            axis = figures[("region-one", "component-a")].axes[0]
            self.assertTrue(
                any(isinstance(container, ErrorbarContainer) for container in axis.containers)
            )
            evidence = "\n".join(text.get_text() for text in [*figures[("region-one", "component-a")].texts, *axis.texts])
            self.assertIn("n=2", evidence)
            self.assertIn("failed=1", evidence)
            self.assertIn("weights=1/fit-center covariance SE", evidence)
            self.assertIn("slope=", evidence)
            self.assertIn("R²=", evidence)
            labels = [line.get_label() for line in axis.lines]
            self.assertIn("least-squares trend", labels)
            self.assertFalse(any(label.startswith("_child") for label in labels))
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_global_fit_voltage_figure_summarizes_set_overlay_and_colormap(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a", "component-b")),))
        for fit in result.region_results[0].fits:
            fit.fit_strategy = "global_voltage_set"
            fit.global_fit_id = "region-one:pseudo_voigt:2:2"
            fit.global_shared_parameters = (("component_0.sigma_cm1", 2.0),)
            fit.voltage_label = f"{fit.voltage:+.1f} V"

        figures = build_staged_global_fit_voltage_figures(result)
        try:
            assert set(figures) == {("region-one", "global-fit-voltage-set")}
            figure = figures[("region-one", "global-fit-voltage-set")]
            assert figure._suptitle is not None
            assert "Global voltage-set fit" in figure._suptitle.get_text()
            axis_titles = [axis.get_title() for axis in figure.axes]
            assert any("stacked overlay" in title for title in axis_titles)
            assert any("fitted intensity map" in title for title in axis_titles)
            stack_axis = next(
                axis
                for axis in figure.axes
                if axis.get_title() == "Corrected stacked overlay + fit"
            )
            labels = [text.get_text() for text in stack_axis.get_legend().get_texts()]
            assert labels == ["observed", "fit"]
            voltage_axis = next(axis for axis in figure.axes if axis.get_ylabel() == "Voltage (V)" and axis is not stack_axis and not axis.images)
            np.testing.assert_allclose(voltage_axis.get_ylim(), (-0.5, 0.5))
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_global_fit_voltage_figure_aligns_fit_to_roi_inside_padded_corrected_data(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a", "component-b")),))
        for fit in result.region_results[0].fits:
            fit.fit_strategy = "global_voltage_set"
            fit.global_fit_id = "region-one:pseudo_voigt:2:2"
            assert fit.x_roi is not None
            assert fit.y_roi is not None
            padded_x = np.linspace(fit.x_roi[0] - 5.0, fit.x_roi[-1] + 5.0, 101)
            fit.x_corrected = padded_x
            fit.y_corrected = np.interp(padded_x, fit.x_roi, fit.y_roi)
            fit.fit_mask = (padded_x >= fit.x_roi[0]) & (padded_x <= fit.x_roi[-1])

        figures = build_staged_global_fit_voltage_figures(result)
        try:
            figure = figures[("region-one", "global-fit-voltage-set")]
            stack_axis = next(
                axis
                for axis in figure.axes
                if axis.get_title() == "Corrected stacked overlay + fit"
            )
            fitted_lines = [line for line in stack_axis.lines if line.get_gid() == "fit"]
            assert len(fitted_lines) == 2
            for line, fit in zip(fitted_lines, result.region_results[0].fits):
                np.testing.assert_array_equal(line.get_xdata(), fit.x_roi)
                np.testing.assert_allclose(np.diff(line.get_ydata()), np.diff(fit.fitted_y))
            assert any(axis.get_title() == "fitted intensity map" for axis in figure.axes)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_global_fit_voltage_figure_uses_string_voltage_labels(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a", "component-b")),))
        for fit in result.region_results[0].fits:
            fit.fit_strategy = "global_voltage_set"
            fit.global_fit_id = "region-one:pseudo_voigt:2:2"
            fit.voltage_label = f"{fit.voltage:+.1f} V"

        figures = build_staged_global_fit_voltage_figures(result)
        try:
            figure = figures[("region-one", "global-fit-voltage-set")]
            stack_axis = next(
                axis
                for axis in figure.axes
                if axis.get_title() == "Corrected stacked overlay + fit"
            )
            labels = [text.get_text() for text in stack_axis.get_legend().get_texts()]
            assert labels == ["observed", "fit"]
            observed = [line for line in stack_axis.lines if line.get_gid() == "observed"]
            assert len(observed) == 2
            assert observed[0].get_color() != observed[1].get_color()
            voltage_axis = next(axis for axis in figure.axes if axis.get_ylabel() == "Voltage (V)" and not axis.images)
            np.testing.assert_allclose(voltage_axis.get_ylim(), (-0.5, 0.5))
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_analysis_gallery_includes_global_fit_voltage_figure(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a", "component-b")),))
        for fit in result.region_results[0].fits:
            fit.fit_strategy = "global_voltage_set"
            fit.global_fit_id = "region-one:pseudo_voigt:2:2"

        figures = build_analysis_gallery_figures(result)
        try:
            assert ("region-one", "global-fit-voltage-set") in figures
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_analysis_gallery_limits_only_detailed_fit_overlays(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))

        figures = build_analysis_gallery_figures(
            result,
            max_fit_figures=0,
            max_figures=4,
        )
        try:
            self.assertEqual(len(figures), 4)
            self.assertNotIn(("region-one", "representative-fit-residual"), figures)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_analysis_gallery_respects_total_figure_budget(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a", "component-b")),))

        figures = build_analysis_gallery_figures(result, max_figures=2)
        self.assertEqual(figures, {})

    def test_analysis_gallery_returns_empty_when_total_budget_is_zero(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))

        figures = build_analysis_gallery_figures(result, max_figures=0)

        self.assertEqual(figures, {})

    def test_analysis_gallery_closes_prior_figures_when_later_builder_fails(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        before = set(plt.get_fignums())
        with patch(
            "sers_core.plotting.build_global_model_evidence_figure",
            side_effect=RuntimeError("evidence rendering failed"),
        ):
            gallery = build_analysis_gallery_result(result, max_figures=4)
        self.assertEqual((gallery.status, dict(gallery.figures)), ("failed", {}))
        self.assertEqual(set(plt.get_fignums()), before)

    def test_voltage_trends_are_fit_within_spot_not_as_a_pooled_spot_offset(self) -> None:
        result = self._staged_center_measurement_result(
            (
                ("spot-a", -1.0, 100.0, 0.25),
                ("spot-a", -0.5, 100.0, 0.25),
                ("spot-b", 0.5, 110.0, 0.25),
                ("spot-b", 1.0, 110.0, 0.25),
            )
        )

        figures = build_staged_center_voltage_figures(result)
        try:
            figure = figures[("region-one", "component-a")]
            axis = figure.axes[0]
            trend_lines = [line for line in axis.lines if line.get_linestyle() == "--"]
            self.assertEqual(len(trend_lines), 2)
            self.assertTrue(
                all(np.ptp(line.get_ydata()) < 1e-10 for line in trend_lines),
                "each within-spot fit is flat; no pooled line may turn spot offsets into a voltage slope",
            )
            evidence = "\n".join(text.get_text() for text in [*figure.texts, *axis.texts])
            self.assertNotIn("pooled", evidence.casefold())
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_voltage_trends_are_fit_independently_per_group(self) -> None:
        result = self._staged_center_measurement_result(
            (
                ("spot-a", -1.0, 100.0, 0.25),
                ("spot-a", 0.5, 101.0, 0.25),
                ("spot-b", -1.0, 110.0, 0.25),
                ("spot-b", 0.5, 111.0, 0.25),
            )
        )

        figures = build_staged_center_voltage_figures(result)
        try:
            figure = figures[("region-one", "component-a")]
            axis = figure.axes[0]
            labels = [line.get_label() for line in axis.lines]
            self.assertIn("least-squares trend — spot-a", labels)
            self.assertIn("least-squares trend — spot-b", labels)
            self.assertFalse(any("pooled" in label.casefold() for label in labels))
            evidence = "\n".join(text.get_text() for text in [*figure.texts, *axis.texts])
            self.assertIn("spot-a: n=2", evidence)
            self.assertIn("spot-b: n=2", evidence)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_voltage_export_keeps_group_evidence_within_a_readable_canvas(self) -> None:
        result = self._staged_center_measurement_result(
            (
                ("spot-a", -1.0, 100.0, 0.25),
                ("spot-a", -0.5, 100.0, 0.25),
                ("spot-b", 0.5, 110.0, None),
                ("spot-b", 1.0, 110.0, None),
            )
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_paths = export_staged_center_voltage_plots(result, Path(tmp_dir) / "plots")
            pixels = plt.imread(next(iter(output_paths.values())))
            height, width = pixels.shape[:2]

            self.assertLess(width / height, 2.0)

    def test_voltage_trend_uses_inverse_center_standard_error_weights_when_complete(self) -> None:
        measurements = (
            ("spot-a", -1.0, 0.0, 0.1),
            ("spot-a", 0.0, 0.0, 0.1),
            ("spot-a", 1.0, 10.0, 10.0),
        )
        result = self._staged_center_measurement_result(measurements)

        figures = build_staged_center_voltage_figures(result)
        try:
            figure = figures[("region-one", "component-a")]
            axis = figure.axes[0]
            trend_line = next(line for line in axis.lines if line.get_linestyle() == "--")
            observed_slope = np.diff(trend_line.get_ydata())[-1] / np.diff(trend_line.get_xdata())[-1]
            expected_slope = _linear_fit_with_scores(
                np.asarray([-1.0, 0.0, 1.0]),
                np.asarray([0.0, 0.0, 10.0]),
                weights=np.asarray([10.0, 10.0, 0.1]),
            )["slope"]
            self.assertAlmostEqual(observed_slope, expected_slope, places=10)
            evidence = "\n".join(
                text.get_text() for text in [*figure.texts, *axis.texts]
            )
            self.assertIn("fit-center covariance SE=3/3", evidence)
            self.assertIn("weights=1/fit-center covariance SE", evidence)
            self.assertNotIn("replicate SEM", evidence)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_voltage_trend_discloses_unweighted_fit_when_any_center_standard_error_is_missing_or_zero(self) -> None:
        measurements = (
            ("spot-a", -1.0, 0.0, 0.1),
            ("spot-a", 0.0, 0.0, 0.0),
            ("spot-a", 1.0, 10.0, None),
        )
        result = self._staged_center_measurement_result(measurements)

        figures = build_staged_center_voltage_figures(result)
        try:
            figure = figures[("region-one", "component-a")]
            axis = figure.axes[0]
            trend_line = next(line for line in axis.lines if line.get_linestyle() == "--")
            observed_slope = np.diff(trend_line.get_ydata())[-1] / np.diff(trend_line.get_xdata())[-1]
            expected_slope = _linear_fit_with_scores(
                np.asarray([-1.0, 0.0, 1.0]),
                np.asarray([0.0, 0.0, 10.0]),
            )["slope"]
            self.assertAlmostEqual(observed_slope, expected_slope, places=10)
            evidence = "\n".join(text.get_text() for text in [*figure.texts, *axis.texts])
            self.assertIn("weights=none (unweighted)", evidence)
            self.assertIn("fit-center covariance SE=2/3", evidence)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_all_failed_or_excluded_region_emits_a_status_figure(self) -> None:
        result = self._staged_plot_result(
            (("region-one", ("component-a",)),),
            failed=True,
        )

        figures = build_staged_center_voltage_figures(result)
        try:
            self.assertEqual(set(figures), {("status", "no-plottable")})
            figure = figures[("status", "no-plottable")]
            status_text = "\n".join(
                text.get_text() for text in [*figure.texts, *figure.axes[0].texts]
            )
            self.assertIn("No plottable applied-voltage centers were found.", status_text)
            self.assertIn("failed=2", status_text)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_failed_region_remains_visible_beside_a_plottable_region(self) -> None:
        result = self._staged_plot_result(
            (
                ("region-one", ("component-a",)),
                ("region-two", ("component-b",)),
            )
        )
        result.region_results[1].fits = [
            replace(fit, success=False, error="synthetic failure")
            for fit in result.region_results[1].fits
        ]

        figures = build_staged_center_voltage_figures(result)
        try:
            self.assertIn(("region-one", "component-a"), figures)
            self.assertIn(("region-two", "status"), figures)
            status = figures[("region-two", "status")]
            status_text = "\n".join(
                text.get_text() for text in [*status.texts, *status.axes[0].texts]
            )
            self.assertIn("No plottable applied-voltage centers", status_text)
            self.assertIn("region-two: failed=2", status_text)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_staged_evidence_uses_plan_challengers_not_stale_fit_provenance(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        result.region_results[0].fits[0].baseline_provenance = (
            ("provider", "stale-provider"),
            ("provider_version", "9.9.9"),
            ("challengers", ("snip",)),
        )
        figures = build_staged_fit_overlay_figures(result)
        try:
            figure = next(iter(figures.values()))
            evidence = "\n".join(
                text.get_text() for text in [*figure.texts, *figure.axes[0].texts]
            )
            self.assertIn("Sensitivity challengers: iarpls", evidence)
            self.assertNotIn("snip", evidence)
        finally:
            for figure in figures.values():
                plt.close(figure)

        disabled = self._staged_plot_result(
            (("region-one", ("component-a",)),),
            challengers_enabled=False,
        )
        figures = build_staged_fit_overlay_figures(disabled)
        try:
            figure = next(iter(figures.values()))
            evidence = "\n".join(
                text.get_text() for text in [*figure.texts, *figure.axes[0].texts]
            )
            self.assertIn("Sensitivity challengers: no challengers", evidence)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_staged_two_component_export_uses_stable_safe_component_filenames(self) -> None:
        result = self._staged_plot_result(
            (("region one", ("component-a", "component/b")),)
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_paths = export_staged_center_voltage_plots(
                result, tmp_dir, group="SPOT A/1"
            )
            self.assertEqual(
                {path.name for path in output_paths.values()},
                {
                    "SPOT_A_1_region_one_component-a_voltage.png",
                    "SPOT_A_1_region_one_component_b_voltage.png",
                },
            )
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in output_paths.values()))

    def test_staged_mixed_regions_keep_region_component_keys_distinct(self) -> None:
        result = self._staged_plot_result(
            (
                ("region-a", ("component-a",)),
                ("region-b", ("component-a", "component-b")),
            )
        )

        figures = build_staged_center_voltage_figures(result)
        try:
            self.assertEqual(
                set(figures),
                {
                    ("region-a", "component-a"),
                    ("region-b", "component-a"),
                    ("region-b", "component-b"),
                },
            )
        finally:
            for figure in figures.values():
                plt.close(figure)

    def test_staged_plotting_rejects_drafts_nonresolved_and_tampered_plans_before_output(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        profile = built_in_acquisition_profile()
        draft = AnalysisResult(
            records=[],
            raw_records=[],
            draft=build_analysis_plan_draft(
                lifecycle="needs_discovery",
                acquisition_profile=profile,
                preprocessing_provenance={
                    "profile_sha256": acquisition_profile_sha256(profile),
                    "normalization": "minmax",
                },
            ),
            plan=None,
            region_results=[],
            diagnostics={},
        )
        nonresolved = AnalysisResult(
            records=[],
            raw_records=[],
            draft=None,
            plan=SimpleNamespace(selected_regions=result.plan.selected_regions),
            region_results=result.region_results,
            diagnostics={},
        )
        tampered = AnalysisResult(
            records=[],
            raw_records=[],
            draft=None,
            plan=replace(result.plan, content_sha256="0" * 64),
            region_results=result.region_results,
            diagnostics={},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            for invalid in (draft, nonresolved, tampered):
                with self.subTest(invalid=type(invalid.plan).__name__):
                    with self.assertRaisesRegex(ValueError, "resolved|content_sha256"):
                        build_staged_fit_overlay_figures(invalid)
                    with self.assertRaisesRegex(ValueError, "resolved|content_sha256"):
                        build_staged_center_voltage_figures(invalid)
                    destination = Path(tmp_dir) / str(id(invalid))
                    with self.assertRaisesRegex(ValueError, "resolved|content_sha256"):
                        export_staged_center_voltage_plots(invalid, destination)
                    self.assertFalse(destination.exists())

    def test_staged_plot_export_preflights_collisions_and_preserves_existing_destination(self) -> None:
        result = self._staged_plot_result(
            (("region-one", ("component/a", "component_a")),)
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            destination.mkdir()
            sentinel = destination / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with patch("sers_core.plotting._close_figure", wraps=_close_figure) as close:
                with self.assertRaisesRegex(ValueError, "collision"):
                    export_staged_center_voltage_plots(result, destination)
                self.assertEqual(close.call_count, 0)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(destination.glob("*.png")), [])
            self.assertEqual(list(Path(tmp_dir).glob(".plots.staging-*")), [])

    def test_staged_plot_export_preserves_an_unowned_voltage_png(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            destination.mkdir()
            unowned_voltage_png = destination / "obsolete_VOLTAGE.PNG"
            unrelated_png = destination / "reference.png"
            sentinel = destination / "keep.txt"
            unowned_voltage_png.write_bytes(b"unowned")
            unrelated_png.write_bytes(b"reference")
            sentinel.write_text("keep", encoding="utf-8")

            output_paths = export_staged_center_voltage_plots(result, destination)

            self.assertEqual(unowned_voltage_png.read_bytes(), b"unowned")
            self.assertEqual(unrelated_png.read_bytes(), b"reference")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                {path.name for path in output_paths.values()},
                {"all_region-one_component-a_voltage.png"},
            )
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in output_paths.values()))
            self.assertEqual(list(Path(tmp_dir).glob(".plots.staging-*")), [])

    def test_staged_plot_export_removes_only_manifest_owned_hash_unchanged_stale_output(self) -> None:
        first = self._staged_plot_result((("region-one", ("component-a",)),))
        second = self._staged_plot_result((("region-one", ("component-b",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            first_paths = export_staged_center_voltage_plots(first, destination)
            first_output = next(iter(first_paths.values()))
            manifest_path = destination / ".center_voltage_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_paths = {asset["path"] for asset in manifest["assets"]}
            self.assertIn(first_output.name, manifest_paths)

            second_paths = export_staged_center_voltage_plots(second, destination)

            self.assertFalse(first_output.exists())
            self.assertTrue(next(iter(second_paths.values())).is_file())
            updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            updated_paths = {asset["path"] for asset in updated_manifest["assets"]}
            self.assertNotIn(first_output.name, updated_paths)

    def test_staged_plot_export_preserves_user_modified_manifest_owned_stale_output(self) -> None:
        first = self._staged_plot_result((("region-one", ("component-a",)),))
        second = self._staged_plot_result((("region-one", ("component-b",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            first_paths = export_staged_center_voltage_plots(first, destination)
            first_output = next(iter(first_paths.values()))
            first_output.write_bytes(b"user-modified")

            second_paths = export_staged_center_voltage_plots(second, destination)

            self.assertEqual(first_output.read_bytes(), b"user-modified")
            self.assertTrue(next(iter(second_paths.values())).is_file())

    @unittest.skipUnless(os.name == "nt", "Windows read-only directory behavior")
    def test_staged_plot_export_replaces_read_only_destination_without_leaking_backup(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            export_staged_center_voltage_plots(result, destination)
            writable_mode = destination.stat().st_mode
            destination.chmod(stat.S_IREAD)
            try:
                output_paths = export_staged_center_voltage_plots(result, destination)

                self.assertTrue(all(path.is_file() for path in output_paths.values()))
                self.assertEqual(list(destination.parent.glob(".plots.backup-*")), [])
            finally:
                for directory in destination.parent.iterdir():
                    if directory.is_dir():
                        directory.chmod(writable_mode)

    def test_staged_plot_export_refuses_to_overwrite_an_unowned_current_target(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            destination.mkdir()
            target = destination / "ALL_REGION-ONE_COMPONENT-A_VOLTAGE.PNG"
            target.write_bytes(b"unowned-current-target")

            with self.assertRaisesRegex(ValueError, "collision|unowned|overwrite"):
                export_staged_center_voltage_plots(result, destination)

            self.assertEqual(target.read_bytes(), b"unowned-current-target")

    def test_staged_plotting_closes_current_figure_after_render_failure_and_cancellation(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        with patch("sers_core.plotting._close_figure", wraps=_close_figure) as close:
            with patch("sers_core.plotting._legend_unique", side_effect=RuntimeError("render failure")):
                with self.assertRaisesRegex(RuntimeError, "render failure"):
                    build_staged_fit_overlay_figures(result)
            self.assertGreaterEqual(close.call_count, 1)

        calls = 0
        def cancel_after_allocation() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 3

        with patch("sers_core.plotting._close_figure", wraps=_close_figure) as close:
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                build_staged_fit_overlay_figures(
                    result,
                    cancel_check=cancel_after_allocation,
                )
            self.assertGreaterEqual(close.call_count, 1)

        with patch("sers_core.plotting._close_figure", wraps=_close_figure) as close:
            with patch("sers_core.plotting._legend_unique", side_effect=RuntimeError("render failure")):
                with self.assertRaisesRegex(RuntimeError, "render failure"):
                    build_staged_center_voltage_figures(result)
            self.assertGreaterEqual(close.call_count, 1)

        center_calls = 0

        def cancel_center_after_allocation() -> bool:
            nonlocal center_calls
            center_calls += 1
            return center_calls >= 5

        with patch("sers_core.plotting._close_figure", wraps=_close_figure) as close:
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                build_staged_center_voltage_figures(
                    result,
                    cancel_check=cancel_center_after_allocation,
                )
            self.assertGreaterEqual(close.call_count, 1)

    def test_staged_plot_export_rolls_back_staging_on_save_failure_or_final_cancellation(self) -> None:
        result = self._staged_plot_result((("region-one", ("component-a",)),))
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "plots"
            destination.mkdir()
            sentinel = destination / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with patch("matplotlib.figure.Figure.savefig", side_effect=OSError("save failed")):
                with self.assertRaisesRegex(OSError, "save failed"):
                    export_staged_center_voltage_plots(result, destination)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(Path(tmp_dir).glob(".plots.staging-*")), [])

            cancelled = {"value": False}

            def cancel_after_render() -> bool:
                return cancelled["value"]

            with patch(
                "matplotlib.figure.Figure.savefig",
                side_effect=lambda *args, **_kwargs: (
                    Path(args[0]).write_bytes(b"synthetic-png"),
                    cancelled.__setitem__("value", True),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "cancel"):
                    export_staged_center_voltage_plots(
                        result,
                        destination,
                        cancel_check=cancel_after_render,
                    )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(Path(tmp_dir).glob(".plots.staging-*")), [])
            original_replace = os.replace
            replace_calls = 0

            def fail_promotion(source: str | Path, target: str | Path) -> None:
                nonlocal replace_calls
                replace_calls += 1
                if replace_calls == 2:
                    raise OSError("promotion failed")
                original_replace(source, target)

            with patch("sers_core.plotting.os.replace", side_effect=fail_promotion):
                with self.assertRaisesRegex(OSError, "promotion failed"):
                    export_staged_center_voltage_plots(result, destination)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(Path(tmp_dir).glob(".plots.staging-*")), [])
            self.assertEqual(list(Path(tmp_dir).glob(".plots.backup-*")), [])
def test_gallery_legacy_wrapper_returns_result_figures_mapping() -> None:
    VisualWorkflowTests()._gallery_case_legacy_wrapper_returns_result_figures_mapping()


def test_gallery_budget_boundaries_are_exact_at_4r_minus_1_4r_4r_plus_1_and_6r() -> None:
    VisualWorkflowTests()._gallery_case_budget_boundaries_are_exact_at_4r_minus_1_4r_4r_plus_1_and_6r()


def test_gallery_optional_allocation_skips_unavailable_and_continues_canonical_passes() -> None:
    VisualWorkflowTests()._gallery_case_optional_allocation_skips_unavailable_and_continues_canonical_passes()


def test_gallery_global_overview_requests_one_figure_for_one_region() -> None:
    VisualWorkflowTests()._gallery_case_global_overview_requests_one_figure_for_one_region()


def test_gallery_representative_selection_uses_active_count_matrix_id_and_median_voltage_ties() -> None:
    VisualWorkflowTests()._gallery_case_representative_selection_uses_active_count_matrix_id_and_median_voltage_ties()


def test_gallery_representative_excludes_ineligible_failed_and_individual_only_rows_or_omits() -> None:
    VisualWorkflowTests()._gallery_case_representative_excludes_ineligible_failed_and_individual_only_rows_or_omits()


def test_gallery_empty_and_no_eligible_states_keep_mandatory_status_panels() -> None:
    VisualWorkflowTests()._gallery_case_empty_and_no_eligible_states_keep_mandatory_status_panels()


def test_gallery_closes_created_figures_on_failure_and_cancellation() -> None:
    VisualWorkflowTests()._gallery_case_closes_created_figures_on_failure_and_cancellation()


if __name__ == "__main__":
    unittest.main()
