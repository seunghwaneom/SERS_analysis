"""Keep declared manual-gallery keys supported by their fixture renderer."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt
import pytest

from sers_core.plotting import _draw_manual_qa_fixture_family
from sers_core.types import (
    MANDATORY_GALLERY_FIGURE_NAMES,
    OPTIONAL_GALLERY_FIGURE_NAMES,
)


@pytest.mark.parametrize(
    "figure_key", MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES,
)
def test_declared_manual_gallery_key_renders_data(figure_key, tmp_path):
    figure, axis = plt.subplots(figsize=(6, 3))
    try:
        _draw_manual_qa_fixture_family(axis, figure_key)
        figure.canvas.draw()
        assert any(panel.has_data() for panel in (axis, *axis.child_axes))
        output = tmp_path / f"{figure_key}.png"
        figure.savefig(output, dpi=140, bbox_inches="tight")
        print(f"RENDERED_FIXTURE {output}")
    finally:
        plt.close(figure)
