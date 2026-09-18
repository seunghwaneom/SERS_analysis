#!/usr/bin/env python3
"""Compare two staged report manifests and say whether the science agrees.

Use this to check a surface against another surface, or against an archived
result, on the same acquisition folder.

What it compares and why:

* The fitted numbers -- region bounds, component centers, widths, amplitudes
  and the slope analysis. These come from engine modules that no surface can
  reach past, so they must agree exactly. A difference here means the two runs
  were given different inputs.
* The record identities and their source digests, so "the same data" is
  checked rather than assumed.
* The plan digest, reported separately because it is expected to differ across
  the 2026-09-18 provenance rename. A plan-digest difference with identical
  numbers is that rename, not a reproducibility failure.

What it ignores: the generation timestamp, wall-clock execution timings, the
recorded interpreter and machine identity, and absolute output paths. None of
those are results, and all of them differ between any two runs.

    python scripts/compare_report_manifests.py A/summary_manifest.json B/...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

IGNORED_TOP_LEVEL = {"generated_at", "assets", "plot_manifest"}

#: Diagnostic keys that differ between any two runs of the same analysis.
INCIDENTAL_DIAGNOSTICS = ("runtime_provenance", "execution_timing_seconds")


def _incidental(key: str) -> bool:
    return any(marker in key for marker in INCIDENTAL_DIAGNOSTICS)


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def walk(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten to leaf paths so a difference can be named precisely."""
    flat: dict[str, Any] = {}
    if isinstance(value, dict):
        for key in sorted(value):
            flat.update(walk(value[key], f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            flat.update(walk(item, f"{prefix}[{index}]"))
    else:
        flat[prefix] = value
    return flat


def differences(left: dict[str, Any], right: dict[str, Any], *,
                tolerance: float) -> list[str]:
    report: list[str] = []
    for key in sorted(set(left) | set(right)):
        if key not in left:
            report.append(f"  only in B: {key} = {right[key]!r}")
            continue
        if key not in right:
            report.append(f"  only in A: {key} = {left[key]!r}")
            continue
        a, b = left[key], right[key]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                and not isinstance(a, bool) and not isinstance(b, bool):
            if a == b or (math.isfinite(a) and math.isfinite(b)
                          and abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))):
                continue
            report.append(f"  {key}: A={a!r} B={b!r}")
        elif a != b:
            report.append(f"  {key}: A={a!r} B={b!r}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="first summary_manifest.json")
    parser.add_argument("b", type=Path, help="second summary_manifest.json")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="relative tolerance for numbers (default 0: exact)")
    args = parser.parse_args(argv)

    a, b = load(args.a), load(args.b)

    plan_a = (a.get("plan") or {}).get("content_sha256")
    plan_b = (b.get("plan") or {}).get("content_sha256")
    print(f"plan digest A: {plan_a}")
    print(f"plan digest B: {plan_b}")
    if plan_a != plan_b:
        print("  -> plan digests differ. Across the 2026-09-18 provenance rename")
        print("     this is expected; the numbers below are what decides.")
    print()

    failed = False
    for section in ("records", "regions", "diagnostics", "plan"):
        left = walk(a.get(section), section)
        right = walk(b.get(section), section)
        if section == "diagnostics":
            # Machine identity and wall-clock timings are not results. Timings
            # differ between any two runs of the same analysis, so comparing
            # them would report every comparison as a disagreement.
            left = {k: v for k, v in left.items() if not _incidental(k)}
            right = {k: v for k, v in right.items() if not _incidental(k)}
        if section == "plan":
            left = {k: v for k, v in left.items() if not k.endswith("content_sha256")}
            right = {k: v for k, v in right.items() if not k.endswith("content_sha256")}
        report = differences(left, right, tolerance=args.tolerance)
        if report:
            failed = True
            print(f"{section}: {len(report)} difference(s)")
            for line in report[:40]:
                print(line)
            if len(report) > 40:
                print(f"  ... and {len(report) - 40} more")
        else:
            print(f"{section}: identical")

    extra = (set(a) | set(b)) - set(("records", "regions", "diagnostics", "plan")) - IGNORED_TOP_LEVEL
    for key in sorted(extra):
        if a.get(key) != b.get(key):
            failed = True
            print(f"{key}: differs")

    print()
    print("VERDICT: the two runs disagree" if failed
          else "VERDICT: the science is identical")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
