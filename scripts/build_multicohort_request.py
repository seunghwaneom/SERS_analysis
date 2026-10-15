"""Build the fixed demo request from the frozen cohort map and inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sers_core.multicohort_types import CohortEntry, ComparisonRequest, ReferenceEntry  # noqa: E402
from sers_core.scenarios import load_analysis_plan  # noqa: E402

DEMO = (
    ("20250911", "Au", "BN EG"), ("20260507", "Au", "BN EG"), ("20260804", "Au", "BN EG"),
    ("20250911", "Ag", "BN EG"), ("20260225", "Ag", "BN EG"),
    ("20250911", "Au", "CPA EG"), ("20260507", "Au", "CPA EG"), ("20250911", "Ag", "CPA EG"),
    ("20260826", "Ag", "4AB EG"), ("20260826", "Au", "4AB EG"),
)


def build_request(r1_path: Path, profile_plan: Path) -> ComparisonRequest:
    r1 = json.loads(r1_path.read_bytes())
    inventory = json.loads((ROOT / r1["source_inventory"]).read_bytes())
    profile_id = load_analysis_plan(profile_plan).acquisition_profile.profile_id
    cohorts = []
    references = []
    for date, metal, molecule in (*DEMO, ("20260828", "Au", "4AB EG"), ("20260828", "Ag", "4AB EG")):
        cohort = next(c for c in r1["cohorts"] if (
            c["date"], c["metal_folder_literal_unconfirmed"], c["compound"]
        ) == (date, metal, molecule))
        members = tuple(sorted(str(Path(row["path"])) for row in inventory if (
            row["date"], row["metal"], row["compound"]
        ) == (date, metal, molecule)))
        if len(members) != cohort["record_count"]:
            raise ValueError(f"Inventory membership count differs for {cohort['cohort_id']}.")
        source = os.path.commonpath([str(Path(path).parent) for path in members])
        # One-SPOT reference sets still use their cohort folder, so new files
        # in a sibling SPOT cannot evade membership validation.
        if Path(source).name.upper().startswith("SPOT"):
            source = str(Path(source).parent)
        item_id = cohort["cohort_id"]
        if date == "20260828":
            references.append(ReferenceEntry(
                item_id, molecule, metal, date, source, members, ("none",) * len(members),
            ))
            continue
        decided = ROOT / ".omc/state/spot-mean-slope-check-20261015/decided-plan.json"
        use_decided = (date, metal, molecule) == ("20260826", "Ag", "4AB EG")
        cohorts.append(CohortEntry(
            item_id, molecule, metal, date, source, members,
            "decided_file" if use_decided else "automatic",
            str(decided) if use_decided else None,
            hashlib.sha256(decided.read_bytes()).hexdigest() if use_decided else None,
        ))
        reference_members = tuple(
            str(Path(row["path"])) for row in inventory
            if str(Path(row["path"])) in members and row["kind"] != "applied"
        )
        if reference_members:
            kinds = {str(Path(row["path"])): row["kind"] for row in inventory}
            references.append(ReferenceEntry(
                item_id + "|references", molecule, metal, date, source, reference_members,
                tuple(kinds[path] for path in reference_members), in_cohort_id=item_id,
            ))
    return ComparisonRequest("demo-D", profile_id, tuple(cohorts), tuple(references),
                             auto_policy="cli_auto_unambiguous")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--set", choices=("D",), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-plan", type=Path, default=(
        ROOT / ".omc/state/multidata-20261015/waves/p1/r3/au_bn_mixed-fresh-plan.json"
    ))
    args = parser.parse_args()
    request = build_request(args.r1, args.profile_plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    companion = args.output.with_name(args.output.name + ".profile-plan.json")
    if args.output.exists() or companion.exists():
        raise FileExistsError("Request output or its profile-plan companion already exists.")
    with companion.open("xb") as stream:
        stream.write(args.profile_plan.read_bytes())
    with args.output.open("xb") as stream:
        stream.write(request.canonical_json())
    print(f"REQUEST {len(request.cohorts)} cohorts; {len(request.references)} reference sets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
