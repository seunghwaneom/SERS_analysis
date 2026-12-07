"""Font selection and rendering regressions; no experimental data or fits."""

from __future__ import annotations

from io import BytesIO
import logging
import warnings

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontEntry
import pytest

from sers_core.comparison_plotting import _figure_context
from sers_core.preview_views import _png
from sers_core.visuals import installed_cjk_fallback_fonts


@pytest.fixture(autouse=True)
def clear_font_selection_cache():
    installed_cjk_fallback_fonts.cache_clear()
    yield
    installed_cjk_fallback_fonts.cache_clear()


@pytest.mark.parametrize("entries,expected", [
    ([('Noto Sans KR', 100), ('NanumGothic', 400),
      ('Malgun Gothic', 400), ('Malgun Gothic', 700)], ('Malgun Gothic',)),
    ([('Malgun Gothic', 300), ('NanumGothic', 400),
      ('Noto Sans CJK KR', 400), ('Noto Sans CJK KR', 700)], ('Noto Sans CJK KR',)),
    ([('Malgun Gothic', 100), ('NanumGothic', 'normal')], ('NanumGothic',)),
    ([('Malgun Gothic', 'normal'), ('Malgun Gothic', 'bold')], ('Malgun Gothic',)),
    ([('Noto Sans KR', 100)], ('Noto Sans KR',)),
    ([('Unrelated font', 400)], ()),
    ([], ()),
])
def test_fallback_prefers_complete_faces_then_regular_without_dropping_hangul(
    monkeypatch, entries, expected,
):
    fonts = [FontEntry(fname=f'{name}-{weight}.ttf', name=name, weight=weight)
             for name, weight in entries]
    monkeypatch.setattr(font_manager.fontManager, 'ttflist', fonts)
    assert installed_cjk_fallback_fonts() == expected


def test_italic_only_bold_face_does_not_count_as_regular_bold_support(monkeypatch):
    fonts = [
        FontEntry(fname='regular.ttf', name='Malgun Gothic', weight=400),
        FontEntry(fname='italic.ttf', name='Malgun Gothic', weight=700, style='italic'),
        FontEntry(fname='other-regular.ttf', name='NanumGothic', weight=400),
        FontEntry(fname='other-bold.ttf', name='NanumGothic', weight=700),
    ]
    monkeypatch.setattr(font_manager.fontManager, 'ttflist', fonts)
    assert installed_cjk_fallback_fonts() == ('NanumGothic',)


@pytest.mark.parametrize('raise_inside', [False, True])
def test_comparison_font_context_keeps_custom_family_and_restores_settings(raise_inside):
    with mpl.rc_context({'font.family': ['DejaVu Serif']}):
        before = dict(mpl.rcParams)
        try:
            with _figure_context():
                assert mpl.rcParams['font.family'] == [
                    'DejaVu Serif', *installed_cjk_fallback_fonts(),
                ]
                if raise_inside:
                    raise RuntimeError('injected rendering failure')
        except RuntimeError:
            assert raise_inside
        assert dict(mpl.rcParams) == before


@pytest.mark.parametrize('surface', ['comparison', 'preview'])
def test_normal_and_bold_hangul_render_without_font_fallback_warnings(surface, caplog):
    families = installed_cjk_fallback_fonts()
    weights = {font_manager.weight_dict.get(font.weight, font.weight)
               for font in font_manager.fontManager.ttflist
               if font.name in families and font.style == 'normal'}
    if not {400, 700} <= weights:
        pytest.skip('Requires an installed Korean family with regular and bold faces.')
    # A prior draw must not hide a regression behind Matplotlib's lookup cache.
    font_manager.fontManager._findfont_cached.cache_clear()
    caplog.set_level(logging.WARNING, logger='matplotlib.font_manager')
    before = dict(mpl.rcParams)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with _figure_context() if surface == 'comparison' else mpl.rc_context():
            figure = Figure(figsize=(5, 2))
            figure.text(.1, .7, '일반체 Raman −50 mV / cm⁻¹', weight='normal')
            figure.text(.1, .3, '굵은체 Au/Ag 피크', weight='bold')
        try:
            if surface == 'preview':
                payload = _png(figure)
            else:
                stream = BytesIO()
                FigureCanvasAgg(figure).print_png(stream)
                payload = stream.getvalue()
        finally:
            figure.clear()
    assert payload.startswith(b'\x89PNG\r\n\x1a\n')
    assert not [record for record in caplog.records if record.name == 'matplotlib.font_manager']
    assert not [warning for warning in caught if 'missing from font' in str(warning.message)]
    assert dict(mpl.rcParams) == before
