"""Run a descriptive comparison into a new, immutable destination."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sers_core.multicohort import config_from_plan, run_comparison  # noqa: E402
from sers_core.multicohort_types import ComparisonRequest  # noqa: E402
from sers_core.scenarios import load_analysis_plan  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--profile-plan", type=Path)
    args = parser.parse_args()
    request = ComparisonRequest.from_json(args.request.read_bytes())
    if args.workers is not None:
        request = replace(request, workers=args.workers)
    profile_plan = args.profile_plan or args.request.with_name(args.request.name + ".profile-plan.json")
    config = config_from_plan(load_analysis_plan(profile_plan), ".") if profile_plan.exists() else None
    result = run_comparison(
        request, args.output, config=config,
        progress=lambda status: print(f"ITEM {status.item_id}: {status.state} {'; '.join(status.reasons)}", flush=True),
    )
    unresolved = sum(item.state == "needs_analyst_decision" for item in result.stored.statuses)
    print(f"COMPARISON COMPLETE: {len(result.stored.statuses)} terminal; needs_analyst_decision={unresolved}")
    gate = result.compatibility
    print(f"CA POLICY: {gate.policy}")
    for item_id, reasons in gate.window_conflicts.items():
        audit = gate.comparison_windows.get(item_id)
        bounds = audit["common_bounds_cm1"] if audit is not None else gate.region_windows.get(item_id, ())
        print(f"CA COMPARISON {item_id}: n/a {'; '.join(reasons)}; descriptor_bounds_cm1={bounds}")
    return int(any(item.state in ("failed", "membership_mismatch", "cancelled") for item in result.stored.statuses))


if __name__ == "__main__":
    raise SystemExit(main())
