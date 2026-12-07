import math

import pytest

from sers_core.display_formatting import (
    format_measurement,
    format_millivolt,
    format_wavenumber,
    voltage_colour_position,
    voltage_domain,
    voltage_palette_index,
    VOLTAGE_PALETTE_MV,
)


@pytest.mark.parametrize("value,error,expected", [
    (2240.123456, 0.000123, ("2240.12346", "0.00012")),
    (0.234567, 0.000234, ("0.23457", "0.00023")),
    (1234.567, 0.001, ("1234.5670", "0.0010")),
    (12.345, 0.0999, ("12.34", "0.10")),
    (12.346, 0.0999, ("12.35", "0.10")),
    (1234.567, 123.4, ("1230", "120")),
    (-0.0001, 0.12, ("0.00", "0.12")),
    (12.345, 0.0, ("12.3", "0")),
    (-0.0, None, ("0", "unavailable")),
    (None, 0.123, ("unavailable", "0.12")),
    (math.nan, 0.123, ("unavailable", "0.12")),
])
def test_measurement_display_retains_uncertainty_resolution(value, error, expected):
    assert format_measurement(value, error) == expected


@pytest.mark.parametrize("error", [None, math.nan, math.inf, -0.1])
def test_unavailable_uncertainty_is_not_displayed_as_zero(error):
    assert format_measurement(0.000123456, error) == ("0.000123", "unavailable")


@pytest.mark.parametrize("value,expected", [
    (2226.351, "2226.4"),
    (1000.0, "1000.0"),
    (-12.36, "-12.4"),
    (0.04, "0.0"),
    (-0.04, "0.0"),
    (None, "unavailable"),
    (math.nan, "unavailable"),
    (math.inf, "unavailable"),
])
def test_wavenumber_labels_use_one_decimal_without_negative_zero(value, expected):
    assert format_wavenumber(value) == expected


@pytest.mark.parametrize("volts,expected", [
    (0.1, "100 mV"),
    (-0.2, "-200 mV"),
    (0.0, "0 mV"),
    (-0.0, "0 mV"),
    (-0.0004, "0 mV"),
    (0.30000000000000004, "300 mV"),
    (None, "unavailable"),
    (math.nan, "unavailable"),
    (math.inf, "unavailable"),
])
def test_millivolt_labels_are_whole_numbers_with_unit(volts, expected):
    assert format_millivolt(volts) == expected


def test_millivolt_number_can_omit_the_unit_for_axes_that_state_it():
    assert format_millivolt(0.30000000000000004, unit=False) == "300"
    assert format_millivolt(None, unit=False) == "unavailable"


def test_voltage_domain_spans_finite_potentials_and_leaves_input_alone():
    potentials = [0.1, -0.2, 0.0]

    assert voltage_domain(potentials) == (-0.2, 0.1)
    assert potentials == [0.1, -0.2, 0.0]
    assert voltage_domain([0.3, math.nan, math.inf, -math.inf]) == (0.3, 0.3)
    assert voltage_domain(value for value in (0.1, 0.4)) == (0.1, 0.4)


@pytest.mark.parametrize("potentials", [[], [math.nan], [math.inf, -math.inf]])
def test_voltage_domain_refuses_input_without_a_finite_potential(potentials):
    with pytest.raises(ValueError):
        voltage_domain(potentials)


def test_colour_position_depends_on_the_voltage_value_only():
    domain = (-0.4, 0.4)

    assert voltage_colour_position(0.0, domain) == voltage_colour_position(0.0, domain)
    assert voltage_colour_position(-0.4, domain) == 0.0
    assert voltage_colour_position(0.4, domain) == pytest.approx(0.85)
    assert voltage_colour_position(0.0, domain) == pytest.approx(0.425)
    assert voltage_colour_position(0.4, domain, span=1.0) == pytest.approx(1.0)
    positions = [voltage_colour_position(value, domain) for value in (-0.4, -0.1, 0.0, 0.2, 0.4)]
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)


def test_colour_position_of_a_single_potential_domain_is_the_start_of_the_scale():
    assert voltage_colour_position(0.2, (0.2, 0.2)) == 0.0


@pytest.mark.parametrize("volts,domain", [
    (0.5, (-0.4, 0.4)),
    (-0.5, (-0.4, 0.4)),
    (math.nan, (-0.4, 0.4)),
    (math.inf, (-0.4, 0.4)),
    (0.0, (0.4, -0.4)),
    (0.0, (math.nan, 0.4)),
])
def test_colour_position_refuses_rather_than_clamps(volts, domain):
    with pytest.raises(ValueError):
        voltage_colour_position(volts, domain)


def test_fixed_voltage_palette_has_41_distinct_colours_independent_of_measured_range():
    from sers_core.plotting import voltage_colour

    volts = [mv / 1000 for mv in VOLTAGE_PALETTE_MV]
    assert volts[0] == -1 and volts[-1] == 1 and len(volts) == 41
    assert [voltage_palette_index(v) for v in volts] == list(range(41))
    colours = [voltage_colour(v) for v in volts]
    assert len(set(colours)) == 41
    # Adjacent voltage steps follow a smooth ramp, not unrelated qualitative hues.
    assert max(math.dist(a[:3], b[:3]) for a, b in zip(colours, colours[1:])) < 0.25
    for v, colour in zip(volts, colours, strict=True):
        assert voltage_colour(v, (v, v)) == colour
        assert voltage_colour(v, (-2, 2)) == colour


@pytest.mark.parametrize("volts,index", [
    (-0.02501, 19), (-0.025, 20), (0.02499, 20), (0.025, 21),
    (0.30000000000000004, 26), (-1.001, None), (1.001, None),
])
def test_voltage_palette_bins_keep_midpoint_and_outside_range_policy_explicit(volts, index):
    assert voltage_palette_index(volts) == index


def test_voltage_outside_fixed_palette_uses_grey_and_nonfinite_values_are_refused():
    from sers_core.plotting import voltage_colour

    assert voltage_colour(-1.1) == voltage_colour(1.1) == (0.5, 0.5, 0.5, 1)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            voltage_colour(value)
