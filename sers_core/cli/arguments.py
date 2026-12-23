"""Construct the CLI parser in display order."""
from __future__ import annotations

import argparse

from pathlib import Path

from .fit_arguments import add_fit_options, add_search_options


def parser_for_root(data_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run staged SERS NIR, opt-in observed potential-response, or isolated UV/Vis analysis."
    )
    parser.add_argument(
        "--base-dir", default=None, metavar="DIRECTORY",
        help="Input cohort directory containing .asc (or fallback .sif) files.",
    )
    parser.add_argument(
        "--data-root", default=str(data_root), metavar="DIRECTORY",
        help="Default root folder used when --base-dir is omitted.",
    )
    parser.add_argument(
        "--task", choices=("staged", "potential_response"), default="staged",
        help="Select the opt-in direct task; the default keeps the staged NIR path.",
    )
    parser.add_argument(
        "--potential-settings", default=None, metavar="JSON",
        help="Frozen potential-response settings JSON file or inline object.",
    )
    parser.add_argument(
        "--potential-review-output", default=None, metavar="NEWFILE",
        help="Write the source/candidate review to a new JSON file.",
    )
    parser.add_argument(
        "--potential-metadata", default=None, metavar="JSON",
        help="Optional metadata override JSON file or inline object for raw sources.",
    )
    parser.add_argument(
        "--potential-bootstrap", type=int, default=0, metavar="N",
        help="Optional moving-block validation replicates (default: 0; opt in explicitly).",
    )
    parser.add_argument(
        "--potential-bootstrap-block-size", type=int, default=8, metavar="N",
        help="Moving-block bootstrap block size (used only with --potential-bootstrap).",
    )
    parser.add_argument(
        "--potential-bootstrap-seed", type=int, default=None, metavar="N",
        help="Optional deterministic bootstrap seed.",
    )
    parser.add_argument(
        "--potential-bootstrap-model", choices=("R", "S", "RS", "R_W", "RS_W", "E3"),
        default=None, metavar="MODEL",
        help="Model ID to validate; required when fitting multiple models.",
    )
    parser.add_argument(
        "--potential-bootstrap-shared", action="store_true", default=False,
        help="Share native-grid residual blocks across voltages (requires compatible grids).",
    )
    parser.add_argument(
        "--analysis-type",
        choices=("nir", "sers", "uvvis", "uv-vis", "uv/vis"),
        default="nir",
        help="Spectral modality workflow: nir/sers (default) or uvvis.",
    )
    parser.add_argument(
        "--analysis-plan", default=None, metavar="JSON",
        help="Existing staged analysis plan JSON to review, decide, or run.",
    )
    parser.add_argument(
        "--write-analysis-plan", default=None, metavar="NEWFILE",
        help="Write a staged draft or resolved analysis plan to a new JSON path.",
    )
    parser.add_argument(
        "--extra-search", type=int, default=None, metavar="FACTOR",
        help=(
            "Opt in to re-assessing the plan's regions with FACTOR x starts and "
            "FACTOR x evaluation budget under otherwise identical conditions. "
            "Never modifies the input plan; writes "
            "<write-analysis-plan stem>.extra-search.json."
        ),
    )
    parser.add_argument(
        "--report-output", default=None, metavar="DIRECTORY",
        help="Write a resolved staged-analysis report to a new directory.",
    )
    parser.add_argument(
        "--publication-phase",
        choices=("diagnose", "freeze", "prepare-validation"),
        default=None,
        help="Run publication diagnosis, freeze a protocol, or prepare its validation corpus.",
    )
    parser.add_argument(
        "--publication-output",
        default=None,
        metavar="DIRECTORY",
        help="Output directory for --publication-phase artifacts.",
    )
    parser.add_argument(
        "--protocol-input", default=None, metavar="JSON",
        help="Candidate publication protocol JSON input for freeze/prepare-validation.",
    )
    parser.add_argument(
        "--frozen-protocol", default=None, metavar="JSON",
        help="Frozen publication protocol JSON file.",
    )
    parser.add_argument(
        "--discover-only", action="store_true",
        help="Discover candidates and save an undecided draft plan without final fitting.",
    )
    parser.add_argument(
        "--decide", nargs=3, action="append", default=None,
        metavar=("REGION_ID", "FAMILY", "COMPONENT_COUNT"),
        help="Select a fitted model from a saved assessment; repeat per region.",
    )
    parser.add_argument(
        "--decision-reason", default=None, metavar="TEXT",
        help="Analyst rationale recorded with --decide overrides.",
    )
    parser.add_argument(
        "--decided-by", default=None, metavar="NAME",
        help="Analyst identifier recorded on explicit --decide selections.",
    )
    add_search_options(parser)
    add_fit_options(parser)
    parser.add_argument(
        "--uvvis-wavelength-range",
        nargs=2,
        type=float,
        metavar=("START_NM", "END_NM"),
        default=(300.0, 900.0),
        help="Wavelength range in nm for UV/Vis analysis (default: 300 900).",
    )
    parser.add_argument(
        "--uvvis-normalize",
        action="store_true",
        help=(
            "Normalize UV/Vis plot traces only; summaries and diagnostics metrics "
            "remain on the raw input scale."
        ),
    )
    parser.add_argument(
        "--plot-scope",
        choices=("dashboard", "core", "extended", "none"),
        default="none",
        help="Legacy plot-generation scope for CLI batch exports (default: none).",
    )
    parser.add_argument(
        "--save-diagnostics", default=None, metavar="DIRECTORY",
        help="Write auxiliary CLI diagnostics bundle to a new directory.",
    )
    parser.add_argument(
        "--matplotlib-backend", default=None, metavar="BACKEND",
        help="Explicit Matplotlib backend name (TkAgg required for --gui --legacy-tk).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the active interactive UI (Panel browser console by default).",
    )
    parser.add_argument(
        "--legacy-tk",
        action="store_true",
        help="Use the frozen legacy Tk desktop GUI instead of Panel when launching --gui.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        metavar="PORT",
        help="Loopback port forwarded to the Panel browser console (--gui only).",
    )
    parser.add_argument(
        "--lang",
        default=None,
        metavar="LANG",
        help="UI language (en or ko) forwarded to the Panel browser console (--gui only).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Serve the Panel browser console without opening a browser tab (--gui only).",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Show a traceback for unexpected runtime failures.",
    )
    return parser
