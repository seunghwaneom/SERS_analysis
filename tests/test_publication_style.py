from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Literal

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text
import pytest

from sers_core import visuals


@pytest.mark.parametrize("column,width", [("single", 3.3), ("double", 7.0)])
def test_final_column_geometry_and_text_floor(column: Literal["single", "double"], width: float) -> None:
    # Given an explicit publication preset.
    style = visuals.PublicationStyle(column=column)
    # When constructing and drawing at the final column size.
    with visuals.publication_rc_context(style):
        figure = Figure()
        axis = figure.subplots()
        image = axis.imshow([[0, 1], [2, 3]])
        figure.colorbar(image)
        axis.set_xlabel("Shift")
        axis.set_ylabel("Intensity")
        axis.plot([0, 1], [0, 1], label="P1")
        figure.legend(loc="outside upper center")
        FigureCanvasAgg(figure).draw()
    # Then geometry, available typography and a reserved legend are explicit.
    assert figure.get_figwidth() == width
    assert all(text.get_fontsize() >= 7 for text in figure.findobj(Text) if text.get_visible())
    assert findfont(FontProperties(family=style.font_family), fallback_to_default=False)
    assert figure.get_facecolor() == (1, 1, 1, 1)
    assert style.legend_location == "outside upper center"
    with pytest.raises(FrozenInstanceError):
        setattr(style, "font_size", 6)


@pytest.mark.parametrize("raises", [False, True])
def test_rc_context_isolated_on_success_and_failure(raises: bool) -> None:
    # Given deliberately incompatible ambient settings.
    with mpl.rc_context({"font.size": 5, "xtick.direction": "in", "savefig.bbox": "tight"}):
        before = dict(mpl.rcParams)
        # When the scoped body completes or raises.
        try:
            with visuals.publication_rc_context():
                assert mpl.rcParams["font.size"] >= 7
                assert mpl.rcParams["savefig.bbox"] is None
                if raises:
                    raise RuntimeError("injected body failure")
        except RuntimeError:
            assert raises
        # Then every ambient setting is restored.
        assert dict(mpl.rcParams) == before
