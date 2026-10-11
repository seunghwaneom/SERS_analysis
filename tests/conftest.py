"""Conservative, module-level test tiers and headless-safe plotting defaults."""
from __future__ import annotations

import ast
from functools import cache
import os
from pathlib import Path
import re
import subprocess
import sys
import tokenize

import pytest

# Establish the default before test modules import pyplot. Native tests may still
# explicitly select TkAgg or construct FigureCanvasTkAgg; do not reset per test.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib

matplotlib.use("Agg", force=True)

_TESTS_DIR = Path(__file__).resolve().parent
_TK_MODULES = (
    "tkinter", "_tkinter", "matplotlib.backends._backend_tk",
    "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_tkcairo",
)
_EMBEDDED_TK_IMPORT = re.compile(
    r"(?:^|[;\n])\s*(?:from|import)\s+(?:tkinter|_tkinter|matplotlib\.backends\.(?:_backend_tk|backend_tkagg|backend_tkcairo))\b"
)
_GUI_SKIP_REASON = pytest.StashKey[str | None]()
# Every case in this module generates the full confirmatory corpus on disk.
_SLOW_TEST_MODULES = frozenset({"test_general_sers_corpus_matrix.py"})
_SLOW_TEST_IDS = frozenset({
    "test_fitters.py::test_region_fitter_fits_voltage_set_with_shared_shape_parameters",
    "test_fitters.py::test_voltage_set_fitter_preserves_full_native_grid_fit_arrays",
    "test_fitters.py::test_voltage_set_fitter_keeps_ocv_record_individual",
    "test_fitters.py::test_model_assessment_fit_remains_recordwise",
    "test_fit_performance_accuracy.py::test_challenging_peak_fits_preserve_numerical_reference[overlap-asymmetric_pseudo_voigt]",
    "test_analysis.py::StagedAnalysisPipelineTests::test_migrated_v1_v2_drafts_reach_pipeline_with_config_aligned_provenance",
    "test_analysis.py::StagedAnalysisPipelineTests::test_migrated_fixed_region_and_requested_count_wait_for_eligible_assessment",
    "test_analysis.py::StagedAnalysisPipelineTests::test_migrated_fixed_roi_with_zero_candidates_reaches_no_eligible_assessment",
    # These share a fixture that reruns the entire development/calibration corpus.
    "test_general_sers_uncertainty.py::test_runner_executes_every_development_and_calibration_record",
    "test_general_sers_uncertainty.py::test_completed_repair_rejects_config_and_artifact_mutation",
})


@cache
def _module_features(path: Path) -> tuple[bool, bool, frozenset[Path]]:
    with tokenize.open(path) as source:
        tree = ast.parse(source.read(), filename=str(path))
    imports: set[str] = set()
    embedded_tk = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
            imports.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Python passed to a child process is a string, not an Import node.
            embedded_tk |= _EMBEDDED_TK_IMPORT.search(node.value) is not None
    uses_subprocess = any(name.split(".")[0] == "subprocess" for name in imports)
    uses_tk = any(
        name == module or name.startswith(module + ".")
        for name in imports for module in _TK_MODULES
    ) or (uses_subprocess and embedded_tk)
    helpers: set[Path] = set()
    for name in imports:
        relative_name = name.removeprefix("tests.")
        helper = _TESTS_DIR.joinpath(*relative_name.split(".")).with_suffix(".py")
        if helper.is_file():
            helpers.add(helper)
    return uses_tk, uses_subprocess, frozenset(helpers)


@cache
def _module_tier(path: Path) -> str:
    # Follow local test helpers too: importing a Tk fixture must not accidentally
    # place a caller in the headless lane. Cycles among fixture modules are legal.
    pending = [path]
    visited: set[Path] = set()
    uses_subprocess = False
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        uses_tk, child_processes, helpers = _module_features(current)
        if uses_tk:
            return "gui"
        uses_subprocess |= child_processes
        pending.extend(helpers - visited)
    return "integration" if uses_subprocess else "unit"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # Run before pytest's -m filtering so the generated tiers are selectable.
    for item in items:
        path = Path(item.path).resolve()
        tier = _module_tier(path)
        if item.get_closest_marker(tier) is None:
            item.add_marker(getattr(pytest.mark, tier))
        test_id = "::".join((path.relative_to(_TESTS_DIR).as_posix(), *item.nodeid.split("::")[1:]))
        if path.name in _SLOW_TEST_MODULES or test_id in _SLOW_TEST_IDS:
            item.add_marker(pytest.mark.slow)


def _probe_gui() -> str | None:
    # Never create a probe root in pytest itself: a destroyed extra Tk root can
    # poison later native tests on Windows. Only TclError means unavailable Tk;
    # missing dependencies, a crash, or a timeout must remain visible failures.
    probe = """import sys
import tkinter as tk
try:
    root = tk.Tk()
except tk.TclError as error:
    print(error, file=sys.stderr)
    raise SystemExit(77)
root.withdraw()
root.update_idletasks()
root.destroy()
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if completed.returncode == 0:
        return None
    detail = (completed.stderr or completed.stdout).strip()
    if completed.returncode == 77:
        return f"Tk display unavailable: {detail}"
    pytest.fail(f"Tk availability probe failed ({completed.returncode}): {detail}", pytrace=False)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("gui") is None:
        return
    # This hook precedes fixture setup, including module-scoped native roots.
    # The stash belongs to this pytest session; non-GUI runs never probe Tk.
    if _GUI_SKIP_REASON not in item.config.stash:
        item.config.stash[_GUI_SKIP_REASON] = _probe_gui()
    reason = item.config.stash[_GUI_SKIP_REASON]
    if reason is not None:
        pytest.skip(reason)


@pytest.fixture(autouse=True)
def _english_interface():
    """Every test starts in the default English interface and leaves it so.

    A ``SERS_UI_LANGUAGE`` set in the developer's shell must not change which
    wording the tests see; a test about Korean text selects it explicitly.
    """
    from sers_core.ui_text import set_language

    set_language("en")
    yield
    set_language("en")


@pytest.fixture
def korean_interface():
    """Select the Korean interface for one test."""
    from sers_core.ui_text import set_language

    set_language("ko")
    yield
    set_language("en")
