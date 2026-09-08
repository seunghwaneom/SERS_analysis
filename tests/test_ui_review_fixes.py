import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch, sentinel

from sers_core import explorer_redesign
from sers_core import gui as gui_module
from sers_core.explorer_redesign import build_comparison_table_html, build_results_context_html
from sers_local_gui.app import SersGuiApp


class ExplorerHtmlSafetyTests(unittest.TestCase):
    def test_comparison_table_escapes_data_cells(self) -> None:
        # Given
        row = {
            "scenario": "<img src=x onerror=alert(1)>",
            "metal": "Au",
            "level": "group",
            "peak": "single",
            "background": "arpls",
            "roi": "2180-2280",
            "aic": "1",
            "bic": "2",
            "reduced_chi2": "1",
            "winner": "<script>alert(1)</script>",
            "candidates": "2",
            "duration": "10 ms",
        }

        # When
        rendered = build_comparison_table_html([row], preset="report", theme="light")

        # Then
        self.assertNotIn("<img", rendered)
        self.assertNotIn("<script", rendered)
        self.assertIn("&lt;img", rendered)

    def test_results_context_escapes_workspace_and_export_values(self) -> None:
        # Given
        items = [("Workspace", "<svg onload=alert(1)>")]

        # When
        rendered = build_results_context_html(
            items,
            preset="report",
            theme="light",
            export_summary={"Path": "<b>unsafe</b>"},
        )

        # Then
        self.assertNotIn("<svg", rendered)
        self.assertNotIn("<b>unsafe", rendered)
        self.assertIn("&lt;svg", rendered)


class ModernExplorerWrapperDelegationTests(unittest.TestCase):
    def test_explorer_and_selector_wrappers_delegate_to_build_explorer_gui(self) -> None:
        with patch.object(
            explorer_redesign,
            "build_explorer_gui",
            return_value=sentinel.explorer,
        ) as build_explorer_gui:
            explorer = gui_module.launch_nir_explorer_gui(base_root="/staged/root")
            selector = gui_module.launch_nir_selector_gui(base_root="/staged/selector")

        self.assertIs(explorer, sentinel.explorer)
        self.assertIs(selector, sentinel.explorer)
        self.assertEqual(
            build_explorer_gui.call_args_list,
            [
                call(base_root="/staged/root"),
                call(base_root="/staged/selector"),
            ],
        )

if __name__ == "__main__":
    unittest.main()
