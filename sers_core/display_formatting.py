"""Display precision for estimates and their stated uncertainty, without data rounding."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, ROUND_FLOOR, localcontext
from math import isfinite


VOLTAGE_PALETTE_MV = tuple(range(-1000, 1001, 50))


def voltage_palette_index(volts: float) -> int | None:
    """Nearest fixed 50 mV colour slot; coordinates themselves are never rounded.

    Midpoints use the higher slot. Finite values outside -1..1 V have no slot
    and are displayed in neutral grey, rather than changing the palette.
    """
    if not isfinite(volts):
        raise ValueError("A voltage colour needs a finite potential.")
    if not -1.0 <= volts <= 1.0:
        return None
    position = (Decimal(str(volts)) * 1000 + 1025) / 50
    return int(position.to_integral_value(rounding=ROUND_FLOOR))


def voltage_axis_limits(domain: tuple[float, float]) -> tuple[float, float]:
    """The complete measured range with common display margins, in native volts."""
    low, high = domain
    voltage_colour_position(low, domain)
    padding = max((high - low) * 0.05, 0.001)
    return low - padding, high + padding


def format_measurement(
    value: float | None, uncertainty: float | None,
) -> tuple[str, str]:
    """Use two uncertainty digits and the same decimal place for the estimate.

    The supplied SD, SE or interval half-width retains its caller-defined meaning.
    Missing uncertainty is not zero. With no positive uncertainty, three significant
    digits are a display fallback, not a statement of measurement accuracy.
    """
    value_text = "unavailable" if value is None or not isfinite(value) else f"{value:z.3g}"
    if uncertainty is None or not isfinite(uncertainty) or uncertainty < 0:
        return value_text, "unavailable"
    if uncertainty == 0:
        return value_text, "0"
    error = Decimal(str(uncertainty))
    number = None if value is None or not isfinite(value) else Decimal(str(value))
    with localcontext() as context:
        context.prec = max(28, (number.adjusted() - error.adjusted() + 6) if number else 28)
        quantum = Decimal(1).scaleb(error.adjusted() - 1)
        rounded_error = error.quantize(quantum)
        # Rounding 0.0999 to two digits carries into 0.10.
        quantum = Decimal(1).scaleb(rounded_error.adjusted() - 1)
        error_text = format(error.quantize(quantum), "f")
        if number is not None:
            rounded = number.quantize(quantum)
            value_text = format(abs(rounded) if rounded == 0 else rounded, "f")
    return value_text, error_text


def format_wavenumber(value: float | None) -> str:
    """One decimal in cm-1 for labels only; the caller's value is never rounded."""
    return "unavailable" if value is None or not isfinite(value) else f"{value:z.1f}"


def format_millivolt(volts: float | None, *, unit: bool = True) -> str:
    """Whole millivolts for labels only; machine values stay in volts."""
    if volts is None or not isfinite(volts):
        return "unavailable"
    text = str(round(volts * 1000))
    return f"{text} mV" if unit else text


def voltage_domain(potentials: Iterable[float]) -> tuple[float, float]:
    """Lowest and highest finite potential, in volts, of one complete comparison."""
    finite = [float(value) for value in potentials if value is not None and isfinite(value)]
    if not finite:
        raise ValueError("A voltage domain needs at least one finite potential.")
    return min(finite), max(finite)


def voltage_colour_position(
    volts: float, domain: tuple[float, float], *, span: float = 0.85,
) -> float:
    """Colour-scale position from the voltage value alone, never from curve rank.

    Equal voltages get equal positions wherever they are drawn. A voltage outside
    the supplied domain is an error rather than a silently clamped colour.
    """
    low, high = domain
    if not (isfinite(low) and isfinite(high)) or low > high:
        raise ValueError(f"Invalid voltage domain: {domain!r}.")
    if not isfinite(volts) or not low <= volts <= high:
        raise ValueError(f"Voltage {volts!r} V is outside the domain {domain!r}.")
    return 0.0 if low == high else span * (volts - low) / (high - low)
