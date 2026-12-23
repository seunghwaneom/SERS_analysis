"""NIR search, fit and preprocessing arguments."""
from __future__ import annotations

import argparse

from .contracts import NIR_SPEED_PROFILES


def add_search_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--region",
        nargs=2,
        type=float,
        action="append",
        metavar=("START_CM1", "END_CM1"),
        default=[],
        help="Explicit fitting region bounds in cm^-1; may be repeated.",
    )
    parser.add_argument(
        "--acquisition-profile",
        default="nir-cn-iarpls-v3",
        metavar="ID_OR_JSON",
        help=(
            "Built-in acquisition profile ID (nir-cn-iarpls-v3 [default], "
            "nir-cn-stable-v2, nir-cn-v1) or JSON path."
        ),
    )
    parser.add_argument(
        "--search-range",
        nargs=2,
        type=float,
        metavar=("START_CM1", "END_CM1"),
        default=None,
        help="Keep candidate centers in this interval after full-range discovery; does not crop spectra.",
    )
    parser.add_argument(
        "--fallback-region",
        nargs=2,
        type=float,
        metavar=("START_CM1", "END_CM1"),
        default=None,
        help="Fallback region bounds in cm^-1 when no candidate-backed region is supplied.",
    )
    parser.add_argument(
        "--region-width", type=float, default=None, metavar="CM1",
        help="Override default single-candidate region width (cm^-1).",
    )
    parser.add_argument(
        "--roi-step", type=float, default=None, metavar="CM1",
        help="Override candidate aggregation step/padding width (cm^-1).",
    )
    parser.add_argument(
        "--minimum-relative-prominence", type=float, default=None, metavar="FRACTION",
        help="Minimum peak prominence relative to local dynamic range (0..1).",
    )
    parser.add_argument(
        "--minimum-separation-cm1", type=float, default=None, metavar="CM1",
        help="Minimum wavenumber separation between adjacent candidates (cm^-1).",
    )
    parser.add_argument(
        "--minimum-width-cm1", type=float, default=None, metavar="CM1",
        help="Minimum allowed candidate FWHM during discovery (cm^-1).",
    )
    parser.add_argument(
        "--maximum-width-cm1", type=float, default=None, metavar="CM1",
        help="Maximum allowed candidate FWHM during discovery (cm^-1).",
    )
    parser.add_argument(
        "--aggregation-tolerance-cm1", type=float, default=None, metavar="CM1",
        help="Tolerance for matching candidate centers across records (cm^-1).",
    )
    parser.add_argument(
        "--minimum-support-fraction", type=float, default=None, metavar="FRACTION",
        help="Minimum fraction of admitted records supporting a candidate (0..1).",
    )
    parser.add_argument(
        "--minimum-support-records", type=int, default=None, metavar="N",
        help="Minimum absolute count of records supporting a candidate.",
    )
    parser.add_argument(
        "--smoothing-window-cm1", type=float, default=None, metavar="CM1",
        help="Savitzky-Golay smoothing window used only for discovery/masking (cm^-1).",
    )
    parser.add_argument(
        "--baseline-method",
        choices=("iarpls", "arpls", "endpoint"),
        default=None,
        help="Override the acquisition profile baseline method (iarpls, arpls, endpoint).",
    )
    parser.add_argument(
        "--baseline-challengers",
        default=None,
        metavar="METHODS",
        help="Comma-separated subset of iarpls,rolling_ball,snip.",
    )


def add_fit_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--speed-profile",
        choices=tuple(NIR_SPEED_PROFILES),
        default="balanced",
        help="Optimization budget preset (fast, balanced [default], thorough).",
    )
    parser.add_argument(
        "--fit-attempts", type=int, default=None, metavar="N",
        help="Override number of multi-start optimizer attempts.",
    )
    parser.add_argument(
        "--fit-maxfev", type=int, default=None, metavar="N",
        help="Override maximum function evaluations per optimizer start.",
    )
    parser.add_argument(
        "--voltage-solver",
        choices=("lsmr", "dense-exact"),
        default="dense-exact",
        help=(
            "Voltage-set least-squares solver; dense-exact is the CLI default "
            "and recorded in diagnostics, while lsmr selects the legacy Krylov "
            "solver (default: dense-exact)."
        ),
    )
    parser.add_argument(
        "--covariance-conditioning",
        choices=("raw", "column-scaled"),
        default="column-scaled",
        help=(
            "Covariance conditioning; column-scaled is the CLI default, judges "
            "covariance rank/condition on column-normalized parameters, and is "
            "recorded in the audit; raw selects legacy unscaled conditioning "
            "(default: column-scaled)."
        ),
    )
    parser.add_argument(
        "--noise-model",
        choices=("roi-first-diff-mad", "flank-ar1-profile"),
        default="roi-first-diff-mad",
        help=(
            "Noise and IC model for staged fitting; flank-ar1-profile uses "
            "flank AR(1) noise and profile-QAICc (default: roi-first-diff-mad)."
        ),
    )
    parser.add_argument(
        "--width-parametrization",
        choices=("sigma", "fwhm"),
        default="sigma",
        help=(
            "Width parametrization; fwhm is opt-in, makes the optimizer vary the "
            "true component FWHM within the profile's exact width range, and is "
            "recorded in the audit (default: sigma)."
        ),
    )
    parser.add_argument(
        "--random-seed", type=int, default=None, metavar="N",
        help="Deterministic random seed for optimizer start generation.",
    )
    parser.add_argument(
        "--refinement-iterations", type=int, default=None, metavar="N",
        help="Override maximum iterative noise-refinement rounds.",
    )
    parser.add_argument(
        "--normalization",
        choices=("none", "minmax", "background_match"),
        default="none",
        help="Intensity processing: none preserves native detector counts (default).",
    )
    parser.add_argument(
        "--io-workers", type=int, default=4, metavar="N",
        help="Worker threads for reading spectral files (default: 4).",
    )
    parser.add_argument(
        "--despike",
        dest="despike_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove isolated spikes before baseline correction (default: on).",
    )
    parser.add_argument(
        "--despike-threshold", type=float, default=8.0, metavar="Z",
        help="Modified-Z spike detection threshold (default: 8.0).",
    )
    parser.add_argument(
        "--despike-max-passes", type=int, default=3, metavar="N",
        help="Maximum despike passes per spectrum (default: 3).",
    )
    parser.add_argument(
        "--despike-max-width-cm1", type=float, default=2.0, metavar="CM1",
        help="Maximum spike width treated as cosmic ray / artifact (default: 2.0 cm^-1).",
    )
    parser.add_argument(
        "--endpoint-leveling",
        dest="endpoint_leveling_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Level full-range edge tilt after despiking (default: on).",
    )
    parser.add_argument(
        "--endpoint-leveling-fraction",
        type=float,
        default=0.02,
        help="Fraction of samples at each full-range edge; > 0 and <= 0.25 (default: 0.02).",
    )
