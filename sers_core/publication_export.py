"""Fixed-page, transactional vector/raster publication export."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite, nextafter
from numbers import Real
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal, Sequence

from matplotlib.figure import Figure

from .visuals import PublicationStyle, publication_rc_context


_FIXED_PAGE_DPI = 600
_MILLIMETRES_PER_INCH = 25.4
_PNG_DENSITY_UNIT = 0.0254
_SUPPORTED_FORMATS = frozenset(("pdf", "png", "svg"))


def _positive_finite_dimension(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        message = f"Fixed-page {name} must be a positive finite real number."
        raise ValueError(message)
    result = float(value)
    if not isfinite(result) or result <= 0:
        message = f"Fixed-page {name} must be a positive finite real number."
        raise ValueError(message)
    return result


def _rounded_pixel_axis(name: str, millimetres: float) -> int:
    """Return one half-up pixel axis, rejecting non-renderable geometry."""
    pixels = millimetres / _MILLIMETRES_PER_INCH * _FIXED_PAGE_DPI
    if not isfinite(pixels):
        message = (
            f"Fixed-page {name} produces a non-finite pixel axis at "
            f"{_FIXED_PAGE_DPI} dpi."
        )
        raise ValueError(message)
    rounded = pixels + 0.5
    if not isfinite(rounded):
        message = (
            f"Fixed-page {name} produces a non-finite rounded pixel axis at "
            f"{_FIXED_PAGE_DPI} dpi."
        )
        raise ValueError(message)
    result = floor(rounded)
    if result < 1:
        message = (
            f"Fixed-page {name} is too small for one output pixel at "
            f"{_FIXED_PAGE_DPI} dpi."
        )
        raise ValueError(message)
    return result


def _upward_canvas_inches(pixels: int, dpi: int) -> float:
    """Make Agg's float-to-int canvas conversion retain ``pixels``."""
    inches = pixels / dpi
    if not isfinite(inches):
        message = "Fixed-page raster canvas geometry is non-finite."
        raise ValueError(message)
    upward = nextafter(inches, float("inf"))
    while True:
        if not isfinite(upward):
            message = "Fixed-page raster canvas geometry is non-finite."
            raise ValueError(message)
        # Matplotlib's Agg canvas truncates this product to an integer.  The
        # loop handles a rounded product that still lands one below ``pixels``
        # after the first nextafter step.
        product = upward * dpi
        if not isfinite(product):
            message = "Fixed-page raster canvas geometry is non-finite."
            raise ValueError(message)
        if product >= pixels:
            return upward
        upward = nextafter(upward, float("inf"))


def _fixed_formats(formats: Sequence[str]) -> tuple[str, ...]:
    if isinstance(formats, (str, bytes)):
        message = "Fixed-page formats must be a unique subset of pdf, png, svg."
        raise ValueError(message)
    try:
        normalized = tuple(formats)
    except TypeError as error:
        message = "Fixed-page formats must be a unique subset of pdf, png, svg."
        raise ValueError(message) from error
    if not all(isinstance(extension, str) for extension in normalized):
        message = (
            "Fixed-page formats must include unique pdf and png entries; "
            "svg is optional."
        )
        raise ValueError(message)
    if (
        len(normalized) != len(set(normalized))
        or not {"pdf", "png"} <= set(normalized)
        or set(normalized) - _SUPPORTED_FORMATS
    ):
        message = (
            "Fixed-page formats must include unique pdf and png entries; "
            "svg is optional."
        )
        raise ValueError(message)
    return normalized


@dataclass(frozen=True, slots=True)
class FixedPageSpec:
    """Immutable physical-page geometry for private fixed-size staging.

    ``width_mm`` and ``height_mm`` are required because a physical page cannot
    safely infer an approved height from a column width.  The fixed adapter
    deliberately uses a nominal 600 dpi raster policy: pixel dimensions use
    half-up rounding and PNG density metadata uses the next integer pixel per
    metre.  This specification is a builder/layout aid and does not authorize
    final immutable publication or review.
    """

    width_mm: float
    height_mm: float
    dpi: int = _FIXED_PAGE_DPI
    formats: tuple[str, ...] = ("pdf", "png")

    def __post_init__(self) -> None:
        width_mm = _positive_finite_dimension("width_mm", self.width_mm)
        height_mm = _positive_finite_dimension("height_mm", self.height_mm)
        if isinstance(self.dpi, bool) or not isinstance(self.dpi, Real):
            message = "Fixed-page dpi must be the nominal 600 dpi."
            raise ValueError(message)
        dpi = float(self.dpi)
        if not isfinite(dpi) or dpi != _FIXED_PAGE_DPI:
            message = "Fixed-page dpi must be the nominal 600 dpi."
            raise ValueError(message)
        formats = _fixed_formats(self.formats)
        _rounded_pixel_axis("width_mm", width_mm)
        _rounded_pixel_axis("height_mm", height_mm)
        object.__setattr__(self, "width_mm", width_mm)
        object.__setattr__(self, "height_mm", height_mm)
        object.__setattr__(self, "dpi", _FIXED_PAGE_DPI)
        object.__setattr__(self, "formats", formats)

    @property
    def figsize(self) -> tuple[float, float]:
        """Final builder/layout size in inches (width, height)."""
        return (
            self.width_mm / _MILLIMETRES_PER_INCH,
            self.height_mm / _MILLIMETRES_PER_INCH,
        )

    @property
    def pixel_width(self) -> int:
        """Rounded PNG width at the nominal raster resolution."""
        return _rounded_pixel_axis("width_mm", self.width_mm)

    @property
    def pixel_height(self) -> int:
        """Rounded PNG height at the nominal raster resolution."""
        return _rounded_pixel_axis("height_mm", self.height_mm)

    @property
    def pixel_size(self) -> tuple[int, int]:
        return (self.pixel_width, self.pixel_height)

    @property
    def raster_figsize(self) -> tuple[float, float]:
        """Figure inches that make Agg emit the declared integer pixel size."""
        return (
            _upward_canvas_inches(self.pixel_width, self.dpi),
            _upward_canvas_inches(self.pixel_height, self.dpi),
        )

    @property
    def png_density_ppm(self) -> int:
        """Upward pHYs density in integer pixels per metre."""
        return ceil(self.dpi / _PNG_DENSITY_UNIT)

    @property
    def png_density_dpi(self) -> float:
        """Nominal dpi represented by ``png_density_ppm``."""
        return self.png_density_ppm * _PNG_DENSITY_UNIT


def _validate_formats(formats: tuple[str, ...]) -> None:
    if (
        not formats
        or len(set(formats)) != len(formats)
        or set(formats) - _SUPPORTED_FORMATS
    ):
        message = "Publication formats must be a nonempty unique subset of pdf, png, svg."
        raise ValueError(message)


def _export_figure(
    figure: Figure,
    stem: Path,
    *,
    formats: tuple[str, ...],
    dpi: int | float,
    style: PublicationStyle,
    figsize: tuple[float, float] | None = None,
    raster_figsize: tuple[float, float] | None = None,
    png_density_dpi: float | None = None,
) -> dict[str, Path]:
    """Render and promote companions transactionally under publication settings."""
    paths = {extension: stem.parent / f"{stem.name}.{extension}" for extension in formats}
    stem.parent.mkdir(parents=True, exist_ok=True)
    with publication_rc_context(style), TemporaryDirectory(
        prefix=f".{stem.name}.export-", dir=stem.parent,
    ) as temporary:
        stage = Path(temporary)
        page_figsize = style.figsize if figsize is None else figsize
        metadata_dpi = (
            png_density_dpi
            if png_density_dpi is not None
            else ceil(dpi / _PNG_DENSITY_UNIT) * _PNG_DENSITY_UNIT
        )
        save_options = {
            "png": {"pil_kwargs": {"dpi": (metadata_dpi, metadata_dpi)}},
            "pdf": {},
            "svg": {},
        }
        try:
            figure.set_size_inches(*page_figsize, forward=False)
            # PNG stores integer pixels/metre.  A fixed page uses an upward
            # pixel-aligned float canvas so Agg truncation cannot choose the
            # output geometry.
            for extension, destination in paths.items():
                if extension == "png" and raster_figsize is not None:
                    figure.set_size_inches(*raster_figsize, forward=False)
                else:
                    figure.set_size_inches(*page_figsize, forward=False)
                figure.savefig(
                    stage / destination.name, format=extension,
                    dpi=dpi, bbox_inches=None, facecolor=style.background,
                    edgecolor=style.background, transparent=False,
                    **save_options[extension],
                )
        finally:
            # Keep the caller's Figure at builder-facing page geometry even
            # when a companion renderer raises after changing to raster size.
            figure.set_size_inches(*page_figsize, forward=False)
        backups: dict[Path, Path] = {}
        promoted: list[Path] = []
        complete = False
        try:
            for destination in paths.values():
                if destination.exists():
                    backup = stage / f"{destination.name}.previous"
                    shutil.copy2(destination, backup)
                    backups[destination] = backup
                (stage / destination.name).replace(destination)
                promoted.append(destination)
            complete = True
        finally:
            if not complete:
                for destination in reversed(promoted):
                    if destination in backups:
                        backups[destination].replace(destination)
                    else:
                        destination.unlink()
    return paths


def export_publication_figure(
    figure: Figure,
    stem: Path,
    *,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 300,
    column: Literal["single", "double"] = "single",
) -> dict[str, Path]:
    """Save every companion or restore prior outputs; caller retains ownership.

    The requested public API keeps independent format/dpi/column keyword options.
    The figure is resized in place, never closed or rebound to a GUI canvas.
    Existing artists are not restyled: builders own publication presentation.
    """
    if dpi < 300:
        message = "Publication raster resolution must be at least 300 dpi."
        raise ValueError(message)
    _validate_formats(formats)
    style = PublicationStyle(column=column)
    return _export_figure(
        figure,
        stem,
        formats=formats,
        dpi=dpi,
        style=style,
    )


def export_fixed_page_figure(
    figure: Figure,
    stem: Path,
    spec: FixedPageSpec,
) -> dict[str, Path]:
    """Render a fixed-size PDF/PNG companion set into private caller staging.

    This adapter intentionally reuses the ordinary transactional renderer and
    publication context.  It is not a final immutable package commit, review
    authority, or replacement for a future reviewed wrapper.
    """
    if not isinstance(figure, Figure):
        message = "Fixed-page export requires a Matplotlib Figure."
        raise TypeError(message)
    if not isinstance(spec, FixedPageSpec):
        message = "Fixed-page export requires a FixedPageSpec."
        raise TypeError(message)
    style = PublicationStyle()
    return _export_figure(
        figure,
        stem,
        formats=spec.formats,
        dpi=spec.dpi,
        style=style,
        figsize=spec.figsize,
        raster_figsize=spec.raster_figsize,
        png_density_dpi=spec.png_density_dpi,
    )
