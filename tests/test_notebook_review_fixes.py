from __future__ import annotations

import re
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
UVVIS_NOTEBOOK = ROOT / "SERS UV Vis.ipynb"
COLAB_NOTEBOOK = ROOT / "SERS data analysis.ipynb"
LOCAL_NOTEBOOK = ROOT / "SERS data analysis local.ipynb"


def _read_notebook(path: Path):
    return nbformat.read(path, as_version=4)


def test_uvvis_experiments_are_explicitly_selected() -> None:
    notebook = _read_notebook(UVVIS_NOTEBOOK)
    sources = [cell.source for cell in notebook.cells if cell.cell_type == "code"]

    assert "RUN_EXPERIMENT_CELL = None" in notebook.cells[0].source
    assert not any(re.search(r"if\s+__name__\s*==\s*[\"']__main__[\"']", source) for source in sources)
    assert sum('globals().get("RUN_EXPERIMENT_CELL") ==' in source for source in sources) >= 30
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in notebook.cells
        if cell.cell_type == "code"
    )


def test_uvvis_fit_parameters_and_imports_are_cell_local() -> None:
    notebook = _read_notebook(UVVIS_NOTEBOOK)

    assert "amplitudes = [r[6][0] for r in results]" in notebook.cells[35].source
    assert "amplitudes = [r[6][0] for r in results]" in notebook.cells[36].source
    assert "amplitudes = [r[5][0] for r in results]" in notebook.cells[37].source
    assert "from scipy.optimize import minimize" in notebook.cells[17].source
    assert re.search(
        r"from scipy\.signal import [^\n]*\bfind_peaks\b",
        notebook.cells[121].source,
    )


def test_uvvis_edge_cases_and_model_selection_are_guarded() -> None:
    notebook = _read_notebook(UVVIS_NOTEBOOK)

    for index in (118, 119):
        source = notebook.cells[index].source
        assert "if x_data.size < 4:" in source
        assert "if x_data_filtered.size < 4:" in source
        assert "except (RuntimeError, ValueError, TypeError)" in source

    model_source = notebook.cells[120].source
    assert "def aic_score(" in model_source
    assert "model_candidates = []" in model_source
    assert "def chi_square(" not in model_source
    assert "if not model_candidates:" in model_source

    multipeak_source = notebook.cells[121].source
    assert "if wavenumber_focus.size < 4:" in multipeak_source
    assert "if peaks.size == 0:" in multipeak_source
    assert "except (RuntimeError, ValueError, TypeError)" in multipeak_source


def test_notebook_uses_canonical_pinned_lock_for_each_setup_path() -> None:
    lock_lines = {
        line.strip()
        for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    lock_pins = {
        package: version
        for package, version in (line.split("==", maxsplit=1) for line in lock_lines)
    }
    expected_direct_dependencies = {
        "numpy",
        "scipy",
        "matplotlib",
        "ipywidgets",
        "jupyterlab_widgets",
        "nbformat",
        "pybaselines",
        # Direct requirement since f529d59: reviewed PDF page checks read with pypdf.
        "pypdf",
    }

    assert set(lock_pins) == expected_direct_dependencies
    assert lock_pins["pybaselines"] == "1.2.1"
    assert all(version and re.fullmatch(r"\d+(?:\.\d+)+(?:[A-Za-z0-9.+-]*)?", version) for version in lock_pins.values())

    for notebook_path, setup_cell_index in (
        (COLAB_NOTEBOOK, 2),
        (LOCAL_NOTEBOOK, 1),
    ):
        setup_source = _read_notebook(notebook_path).cells[setup_cell_index].source
        assert "requirements-lock.txt" in setup_source
        assert "lock_file.read_text" in setup_source
        assert "install_reqs" in setup_source
        assert "subprocess.check_call" in setup_source
        assert "sys.executable" in setup_source




def test_nir_notebook_staged_api_cells_use_no_scalar_symbols_or_gui_wrappers() -> None:
    forbidden = re.compile(
        r"\b(?:PEAK_MODE|peak_mode|resolved_peak_mode|selected_roi|"
        r"launch_nir_explorer_gui|launch_nir_selector_gui)\b"
    )
    for notebook_path, setup_cell_index in (
        (COLAB_NOTEBOOK, 2),
        (LOCAL_NOTEBOOK, 1),
    ):
        notebook = _read_notebook(notebook_path)
        staged_cells = [
            cell.source
            for index, cell in enumerate(notebook.cells)
            if cell.cell_type == "code"
            and index != setup_cell_index
            and "build_staged_explorer_controller" in cell.source
        ]

        assert staged_cells, f"{notebook_path.name} must prepare a staged Explorer API/example cell."
        assert any("preview(" in source and "assess(" in source for source in staged_cells)
        assert all(not forbidden.search(source) for source in staged_cells)
        assert all(
            not re.search(r"\b(?:single|dual)\b", source, flags=re.IGNORECASE)
            for source in staged_cells
        )


def test_notebook_discovery_routes_through_pipeline_preparation() -> None:
    for notebook_path in (COLAB_NOTEBOOK, LOCAL_NOTEBOOK):
        notebook = _read_notebook(notebook_path)
        discovery_cells = [
            cell.source
            for cell in notebook.cells
            if cell.cell_type == "code" and "def _discover" in cell.source
        ]

        assert len(discovery_cells) == 1
        source = discovery_cells[0]
        assert "run_analysis_on_records" in source
        assert "discover_peak_candidates" not in source
        assert "result.draft.candidates" in source


def test_notebooks_call_public_peak_first_global_entrypoints_without_embedded_fit_logic() -> None:
    forbidden = (
        "from scipy.optimize",
        "scipy.optimize",
        "least_squares(",
        "minimize(",
        "curve_fit(",
        "find_peaks(",
        "discover_peak_candidates(",
    )
    for notebook_path in (COLAB_NOTEBOOK, LOCAL_NOTEBOOK):
        notebook = _read_notebook(notebook_path)
        source = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )
        assert "from sers_core.pipeline import run_analysis_on_records" in source
        assert "def _discover(" in source
        assert "def _assess(" in source
        assert source.count("run_analysis_on_records(") >= 2
        assert "assessment_only=True" in source
        assert not any(token in source for token in forbidden)

def test_all_notebooks_conform_to_nbformat_schema() -> None:
    for path in (LOCAL_NOTEBOOK, COLAB_NOTEBOOK, UVVIS_NOTEBOOK):
        notebook = _read_notebook(path)
        nbformat.validate(notebook)
