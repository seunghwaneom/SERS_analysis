"""Render descriptive comparison PNGs from a checked, read-only comparison store."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sers_core.comparison_plotting import render_multicohort_figures
from sers_core.multicohort_store import load_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    comparison = load_comparison(args.comparison)
    ledger = render_multicohort_figures(comparison, args.output)
    print(f"Rendered {len(ledger['figures'])} figures; series ledger: {args.output / 'figures.json'}")


if __name__ == "__main__":
    main()
