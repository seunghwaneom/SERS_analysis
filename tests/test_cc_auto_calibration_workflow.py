from pathlib import Path
import sys
import tkinter as tk

import numpy as np
import pytest

from sers_core.cc_mechanism import _admit
from sers_local_gui.app import SersGuiApp
from sers_local_gui.cc_comparison import build_cc_fit_settings, build_cc_peak_selection
from tests.test_cc_gui_integration import _selected_peak_draft, _assignments
from tests.test_cc_mechanism import settings, records


@pytest.mark.parametrize('text', ('', ' auto ', 'AUTO'))
def test_auto_noise_sets_conditional_basis_without_changing_manual_override(text):
    peaks = build_cc_peak_selection(_selected_peak_draft(), _assignments())
    config = build_cc_fit_settings(peaks, instrument_sigma_text='1.5',
                                  noise_sigma_text=text, advanced_json='{}',
                                  estimated_noise_sigma=2.75)
    assert config.noise_sigma_counts == 2.75
    assert config.noise_sigma_basis == 'estimated'
    manual = build_cc_fit_settings(peaks, instrument_sigma_text='1.5',
                                  noise_sigma_text='4', advanced_json='{}',
                                  estimated_noise_sigma=2.75)
    assert manual.noise_sigma_counts == 4
    assert manual.noise_sigma_basis == 'known'


def test_auto_noise_cannot_supply_missing_instrument_calibration():
    peaks = build_cc_peak_selection(_selected_peak_draft(), _assignments())
    with pytest.raises(ValueError, match='requires a calibrated value'):
        build_cc_fit_settings(peaks, instrument_sigma_text='', noise_sigma_text='',
                              advanced_json='{}', estimated_noise_sigma=2.75)
    with pytest.raises(ValueError, match='unavailable'):
        build_cc_fit_settings(peaks, instrument_sigma_text='1.5', noise_sigma_text='',
                              advanced_json='{}')
    with pytest.raises(ValueError, match='dedicated calibration'):
        build_cc_fit_settings(peaks, instrument_sigma_text='1.5', noise_sigma_text='',
                              advanced_json='{"noise_sigma_basis":"known"}',
                              estimated_noise_sigma=2.75)


def test_estimated_noise_provenance_preserves_native_observations():
    raw = records()
    known, known_audit = _admit(raw, settings(), lambda: None)
    estimated, estimate_audit = _admit(raw, settings(noise_sigma_basis='estimated'), lambda: None)
    assert estimate_audit['noise_sigma_basis'] == 'estimated'
    assert 'known_sigma' not in estimate_audit['noise_model']
    assert 'estimated' in ' '.join(estimate_audit['assumptions']).lower()
    assert known_audit['noise_sigma_basis'] == 'known'
    for left, right in zip(known, estimated, strict=True):
        np.testing.assert_array_equal(left.x, right.x)
        np.testing.assert_array_equal(left.y, right.y)
    with pytest.raises(ValueError, match='Noise sigma basis'):
        settings(noise_sigma_basis='guessed')


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows path separator regression')
def test_gui_source_normalizes_equivalent_windows_path_spellings():
    app = object.__new__(SersGuiApp)
    from types import SimpleNamespace
    value = tk.StringVar(tk.Tcl(), ' D:/data/CPA/SPOTA1 ')
    app.state = SimpleNamespace(base_dir_var=value)
    normalized = app._source()
    value.set(str(Path('D:/data/CPA/SPOTA1')))
    assert app._source() == normalized
    assert normalized == str(Path('D:/data/CPA/SPOTA1'))
