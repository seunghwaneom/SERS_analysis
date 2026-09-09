"""Small rendering adapter shared by future native and notebook SPOT-summary UIs."""
from __future__ import annotations

from io import BytesIO

from .spot_summary import SpotSummary, build_spot_mean_figure
from .visuals import PublicationStyle, publication_rc_context


def summary_preview_png(summary: SpotSummary) -> bytes:
    """Render the exact summary figure as a PNG preview."""
    with publication_rc_context(PublicationStyle(column="double")):
        figure = build_spot_mean_figure(summary)
        try:
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=160, facecolor="white")
            return buffer.getvalue()
        finally:
            figure.clear()
