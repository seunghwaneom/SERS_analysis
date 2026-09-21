from __future__ import annotations

from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core.potential_response_observables import _trajectory, spot_summaries
from sers_core.potential_response_plotting import (
    _group_ratio_observations,
    _plot_voltage_trajectories,
    build_potential_response_figures,
    build_selected_potential_response_figure,
)
from sers_core.potential_response_types import BandRole


@pytest.mark.parametrize("truth_key", ["truth", "true", "area"])
def test_reviewed_injection_rejects_unbound_recursive_sidecar(
    monkeypatch: pytest.MonkeyPatch, truth_key: str,
) -> None:
    def denied(*_args, **_kwargs):
        raise AssertionError("Reviewed rendering traversed ordinary injection evidence.")

    monkeypatch.setattr(
        "sers_core.potential_response_plotting._injection_cases", denied,
    )
    monkeypatch.setattr(
        "sers_core.potential_response_plotting._plot_injection_recovery", denied,
    )
    payload = {
        "diagnostics": {
            "nested": {
                "injection_recovery": {
                    "cases": [{
                        "record_id": "unbound-record",
                        truth_key: 0.0,
                        "estimated_area": None,
                        "detected": False,
                        "status": "ok",
                    }],
                },
            },
        },
    }
    with pytest.raises(ValueError, match="Unsupported reviewed figure ID"):
        build_selected_potential_response_figure(
            payload,
            group_id="unbound-group",
            model_id="RS",
            record_id="unbound-record",
            figure_id="injection_recovery",
            figsize=(85 / 25.4, 180 / 25.4),
        )


def _model(
    *,
    cn_slope: float | None,
    band_slope: float | None,
    shifts: tuple[float, ...],
    reference_voltage: float = 0.0,
    converged: bool = True,
):
    centers = {
        "cn": {"role": "CN", "slope_cm1_per_v": cn_slope},
        "weak": {"role": "band_2176", "slope_cm1_per_v": band_slope},
    }
    normalized = [
        {
            "record_id": f"r-{index}",
            "voltage": float(index),
            "status": "available",
            "registration": {
                "status": "available",
                "shift_cm1": float(shift),
            },
        }
        for index, shift in enumerate(shifts)
    ]
    return {
        "optimizer": {"converged": converged},
        "noise": {"converged": converged},
        "parameter_map": {"centers": centers},
        "observables": {
            "counterfactuals": {
                "reference_voltage": reference_voltage,
                "normalized_cc_envelope": normalized,
            },
            # A contradictory raw registration verifies that the slope metric
            # does not fall back to whole-spectrum registration.
            "registration": {
                "series": [
                    {"voltage": float(index), "status": "available", "shift_cm1": 99.0}
                    for index in range(len(shifts))
                ]
            },
            "records": [],
        },
        "flags": [],
    }


def _group(group_id: str, spot_id: str, model: dict) -> dict:
    return {
        "group_id": group_id,
        "identity": {
            "metal": "Au",
            "compound": "CPA",
            "cohort": "cohort-a",
            "electrode_id": "electrode-1",
            "batch_id": "batch-1",
            "source_spot_id": spot_id,
            "sweep_id": group_id,
        },
        "records": [{"voltage": 0.0}, {"voltage": 1.0}],
        "models": model,
    }


def test_cc_slope_uses_normalized_counterfactual_and_keeps_failed_spot():
    groups = [
        _group(
            "g-a",
            "spot-a",
            {"R": _model(cn_slope=1.0, band_slope=2.0, shifts=(0.0, 2.0))},
        ),
        _group(
            "g-b",
            "spot-b",
            {
                "R": _model(
                    cn_slope=3.0,
                    band_slope=4.0,
                    shifts=(0.0, 4.0),
                    converged=False,
                )
            },
        ),
    ]
    summaries = spot_summaries(groups, model_ids=["R"], roles=["CN", "band_2176"])
    cc = next(
        item
        for item in summaries.values()
        if item["quantity"] == "cc_envelope_rigid_shift_slope_cm1_per_v"
    )
    cn = next(
        item
        for item in summaries.values()
        if item["quantity"] == "center_slope_cm1_per_v" and item["role"] == "CN"
    )
    assert cc["units"] == "cm^-1/V"
    assert cc["arithmetic_mean"] == pytest.approx(2.0)
    assert cc["n_used"] == 1 and cc["n_expected"] == 2
    assert cc["sd_ddof1"] is None
    assert cc["missing"] == [{"spot_id": "spot-b", "reason": "model_not_numerically_converged"}]
    assert cn["arithmetic_mean"] == pytest.approx(1.0)


def test_envelope_shift_weights_physical_spots_not_sweeps():
    groups = [
        _group(
            name, spot,
            {"R": _model(cn_slope=1.0, band_slope=2.0, shifts=(0.0, shift))},
        )
        for name, spot, shift in (
            ("a-out", "spot-a", 0.0),
            ("a-back", "spot-a", 4.0),
            ("b-out", "spot-b", 10.0),
        )
    ]
    summaries = spot_summaries(groups, model_ids=["R"], roles=["CN", "band_2176"])
    at_one = next(
        row for row in summaries.values()
        if row["quantity"] == "registration_shift_cm1" and row["voltage"] == 1.0
    )
    assert at_one["arithmetic_mean"] == pytest.approx(6.0)
    assert at_one["n_used"] == at_one["n_expected"] == 2
    figure = build_potential_response_figures(
        {"diagnostics": {"spot_summaries": summaries}}
    )["envelope_shift"]
    means = [
        float(line.get_ydata()[0])
        for line in figure.axes[0].lines
        if line.get_marker() == "D" and list(line.get_xdata()) == [1.0]
    ]
    assert means == [6.0]


def test_envelope_shift_keeps_reference_voltage_strata_separate():
    groups = [
        _group(
            "reference-zero",
            "spot-a",
            {
                "R": _model(
                    cn_slope=1.0,
                    band_slope=2.0,
                    shifts=(0.0, 1.0),
                    reference_voltage=0.0,
                )
            },
        ),
        _group(
            "reference-one",
            "spot-b",
            {
                "R": _model(
                    cn_slope=1.0,
                    band_slope=2.0,
                    shifts=(1.0, 0.0),
                    reference_voltage=1.0,
                )
            },
        ),
    ]
    summaries = spot_summaries(
        groups, model_ids=["R"], roles=["CN", "band_2176"]
    )
    at_one = [
        row
        for row in summaries.values()
        if row["quantity"] == "registration_shift_cm1"
        and row["voltage"] == 1.0
    ]
    assert sorted(
        (row["reference_voltage"], row["arithmetic_mean"]) for row in at_one
    ) == [(0.0, 1.0), (1.0, 0.0)]

    figure = build_potential_response_figures(
        {"diagnostics": {"spot_summaries": summaries}}
    )["envelope_shift"]
    mean_lines = [
        line
        for line in figure.axes[0].lines
        if line.get_marker() in {"D", "s"}
        and list(line.get_xdata()) == [1.0]
    ]
    assert sorted(float(line.get_ydata()[0]) for line in mean_lines) == [0.0, 1.0]
    assert all(len(line.get_xdata()) == 1 for line in mean_lines)
    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert any("Uref=0 V" in label for label in legend)
    assert any("Uref=1 V" in label for label in legend)


def test_voltage_trajectories_render_actual_quadratic_producer_output():
    bands = (
        BandRole("CN", "cn", (2100.0, 2140.0), "test", center_mode="quadratic"),
        BandRole(
            "band_2176",
            "weak",
            (2160.0, 2190.0),
            "test",
            center_mode="quadratic",
        ),
    )
    settings = SimpleNamespace(
        bands=bands,
        reference_record_id="r0",
        u0=0.0,
    )
    records = [
        {"record_id": "r0", "voltage": 0.0},
        {"record_id": "r1", "voltage": 1.0},
    ]
    record_observables = [
        {
            "components": {
                "CN": {
                    "location_cm1": 2100.0 + 3.0 * voltage,
                    "full_axis_area": 1.0,
                    "observed_fwhm_cm1": 10.0,
                },
                "band_2176": {
                    "location_cm1": 2176.0 - 0.5 * voltage,
                    "full_axis_area": 1.0,
                    "observed_fwhm_cm1": 10.0,
                },
            }
        }
        for voltage in (0.0, 1.0)
    ]
    parameter_centers = {
        "cn": {
            "role": "CN",
            "center_mode": "quadratic",
            "center_ref_cm1": 2100.0,
            "slope_cm1_per_v": 2.0,
            "curvature_q2_cm1_per_v2": 1.0,
        },
        "weak": {
            "role": "band_2176",
            "center_mode": "quadratic",
            "center_ref_cm1": 2176.0,
            "slope_cm1_per_v": -1.0,
            "curvature_q2_cm1_per_v2": 0.5,
        },
    }
    trajectory = _trajectory(
        {"parameter_map": {"centers": parameter_centers, "widths": {}}},
        records,
        settings,
        record_observables,
    )
    figure = _plot_voltage_trajectories(
        {
            "settings": {"bands": [band.to_dict() for band in bands]},
            "groups": [
                {
                    "group_id": "quadratic",
                    "identity": {},
                    "models": {
                        "RS": {
                            "parameter_map": {"centers": parameter_centers},
                            "observables": {"trajectories": trajectory},
                        }
                    },
                }
            ],
        }
    )
    quadratic_lines = [
        line
        for line in figure.axes[0].lines
        if all(word in line.get_label().lower() for word in ("imposed", "quadratic"))
    ]
    for role, expected in {
        "CN": [2100.0, 2103.0],
        "band_2176": [2176.0, 2175.5],
    }.items():
        line = next(line for line in quadratic_lines if role in line.get_label())
        np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0])
        np.testing.assert_allclose(line.get_ydata(), expected)


def test_component_slope_figure_uses_all_quantities_and_models():
    summaries = {
        "r-cn": {
            "quantity": "center_slope_cm1_per_v",
            "role": "CN",
            "model_id": "R",
            "identity": {"metal": "Au", "compound": "CPA", "cohort": "A"},
            "within_source_spot_sweep": {
                "spot-a": {"mean": 1.0},
                "spot-b": {"mean": 3.0},
            },
            "arithmetic_mean": 2.0,
            "sd_ddof1": np.sqrt(2.0),
            "n_used": 2,
            "n_expected": 2,
        },
        "other-cn": {
            "quantity": "center_slope_cm1_per_v",
            "role": "CN",
            "model_id": "other-recorded-model",
            "identity": {"metal": "Ag", "compound": "CPA", "cohort": "B"},
            "within_source_spot_sweep": {"spot-c": {"mean": 5.0}},
            "arithmetic_mean": 5.0,
            "sd_ddof1": None,
            "n_used": 1,
            "n_expected": 2,
        },
        "r-band": {
            "quantity": "center_slope_cm1_per_v",
            "role": "band_2176",
            "model_id": "R",
            "identity": {"metal": "Au", "compound": "CPA", "cohort": "A"},
            "within_source_spot_sweep": {"spot-a": {"mean": 2.0}},
            "arithmetic_mean": 2.0,
            "sd_ddof1": None,
            "n_used": 1,
            "n_expected": 1,
        },
        "r-cc": {
            "quantity": "cc_envelope_rigid_shift_slope_cm1_per_v",
            "role": "CC_envelope",
            "model_id": "R",
            "identity": {"metal": "Au", "compound": "CPA", "cohort": "A"},
            "within_source_spot_sweep": {"spot-a": {"mean": -1.5}},
            "arithmetic_mean": -1.5,
            "sd_ddof1": None,
            "n_used": 1,
            "n_expected": 1,
        },
    }
    figure = build_potential_response_figures(
        {"diagnostics": {"spot_summaries": summaries}}
    )["component_slopes"]
    FigureCanvasAgg(figure).draw()
    assert len(figure.axes) == 3
    assert all(axis.get_ylabel() == "Slope (cm⁻¹/V)" for axis in figure.axes)
    assert [axis.get_title() for axis in figure.axes] == [
        "Integrated CN component slope",
        "Integrated band_2176 component slope",
        "CC envelope rigid-shift slope",
    ]
    tick_text = " ".join(
        label.get_text() for axis in figure.axes for label in axis.get_xticklabels()
    )
    assert "other-recorded-model" in tick_text
    assert "n=1/2" in tick_text
    all_text = " ".join(text.get_text() for text in figure.texts)
    assert "cm⁻¹/V" in all_text
    assert "SD unavailable" in tick_text
    assert "Center (cm⁻¹)" not in all_text


def test_caption_area_is_reserved_for_every_figure_family():
    figures = build_potential_response_figures({})
    for figure in figures.values():
        FigureCanvasAgg(figure).draw()
        renderer = figure.canvas.get_renderer()
        caption = figure.texts[-1]
        caption_box = caption.get_window_extent(renderer).transformed(
            figure.transFigure.inverted()
        )
        assert caption.get_wrap() is True
        assert caption_box.y1 < min(axis.get_position().y0 for axis in figure.axes)
        assert 0 <= caption_box.y0 < caption_box.y1 <= 1
        for axis in figure.axes:
            bounds = axis.get_tightbbox(renderer).transformed(
                figure.transFigure.inverted()
            )
            assert bounds.y0 > caption_box.y1
            assert bounds.y1 <= 1


def test_area_ratio_plot_does_not_fall_back_to_raw_component_areas():
    payload = {
        "groups": [
            {
                "group_id": "g",
                "models": {
                    "R": {
                        "records": [
                            {"voltage": 0.0, "areas": [2.0, 1.0]},
                            {"voltage": 1.0, "areas": [4.0, 2.0]},
                        ],
                        "observables": {},
                    }
                },
            }
        ]
    }
    assert _group_ratio_observations(payload, "R") == []
    model = payload["groups"][0]["models"]["R"]
    model["observables"]["ratios"] = {
        "CC_high/CC_low": {"series": [{"voltage": 0.0, "value": 9.0, "status": "available"}]},
        "band_2176/CN": {"series": [{"voltage": 0.0, "value": None, "status": "unavailable"}]},
        "band_2176/CC_total": {"series": [{"voltage": 0.0, "value": 0.25, "status": "available"}]},
    }
    assert _group_ratio_observations(payload, "R") == []
    series = _group_ratio_observations(payload, "R", "band_2176/CC_total")
    assert series[0][2].tolist() == [0.25]
