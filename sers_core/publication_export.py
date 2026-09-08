"""Fixed-page, transactional vector/raster publication export."""
from __future__ import annotations

from math import ceil
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal

from matplotlib.figure import Figure

from .visuals import PublicationStyle, publication_rc_context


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
    if not formats or len(set(formats)) != len(formats) or set(formats) - {"pdf", "png", "svg"}:
        message = "Publication formats must be a nonempty unique subset of pdf, png, svg."
        raise ValueError(message)
    style = PublicationStyle(column=column)
    paths = {extension: stem.parent / f"{stem.name}.{extension}" for extension in formats}
    stem.parent.mkdir(parents=True, exist_ok=True)
    with publication_rc_context(style), TemporaryDirectory(
        prefix=f".{stem.name}.export-", dir=stem.parent,
    ) as temporary:
        stage = Path(temporary)
        figure.set_size_inches(*style.figsize, forward=False)
        # PNG stores integer pixels/metre; round upward without changing pixels.
        metadata_dpi = ceil(dpi / 0.0254) * 0.0254
        save_options = {
            "png": {"pil_kwargs": {"dpi": (metadata_dpi, metadata_dpi)}},
            "pdf": {}, "svg": {},
        }
        for extension, destination in paths.items():
            figure.savefig(
                stage / destination.name, format=extension, dpi=dpi,
                bbox_inches=None, facecolor=style.background,
                edgecolor=style.background, transparent=False,
                **save_options[extension],
            )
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
