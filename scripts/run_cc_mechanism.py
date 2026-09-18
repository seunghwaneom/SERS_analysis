"""Run the independent CC mechanism comparison on an explicit ASC manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

# Match the repository's directly executable validation scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sers_core.cc_mechanism import CCFitSettings, compare_cc_models
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
from sers_core.io import load_spectral_record
from sers_core.types import SpectralRecord


def load_cc_manifest(path: str | Path) -> tuple[list[SpectralRecord], CCFitSettings]:
    source = Path(path).resolve()
    with source.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "sers-cc-input/v1":
        raise ValueError("Manifest schema_version must be sers-cc-input/v1.")
    unknown = set(manifest) - {"schema_version", "settings", "files"}
    if unknown:
        raise ValueError(f"Unknown CC manifest fields: {', '.join(sorted(unknown))}")
    if not isinstance(manifest.get("settings"), dict):
        raise ValueError("The manifest requires explicit physical and numerical settings.")
    settings = CCFitSettings(**manifest["settings"])
    files = manifest.get("files")
    if not isinstance(files, list) or not files or any(not isinstance(item, str) or not item.strip() for item in files):
        raise ValueError("The manifest requires a nonempty files list of ASC paths.")
    paths = [(source.parent / name).resolve() for name in files]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate source paths are not independent spectral records.")
    # Use the same parser and applied-voltage metadata contract as other workflows.
    # No malformed file is silently skipped, and the manifest cannot relabel OCV.
    records = [load_spectral_record(str(item)) for item in paths]
    return records, settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Explicit sers-cc-input/v1 JSON; paths are relative to this file.")
    parser.add_argument("--output", type=Path, required=True, help="New report directory; existing paths are never overwritten.")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"CC report destination already exists: {args.output}")
        records, settings = load_cc_manifest(args.manifest)
        comparison = compare_cc_models(records, settings)
        output = save_cc_mechanism_report(comparison, args.output)
        payload = comparison.to_payload()
        print(json.dumps({
            "report": str(output),
            "status": payload["status"],
            "preferred_model": payload.get("preferred_model"),
            "scientific_scope": "Declared-model comparison; not mechanism confirmation.",
            "profile_status": payload.get("profile", {}).get("status"),
        }, ensure_ascii=False, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        print(json.dumps({"error": "Analysis cancelled; no completed result is claimed."}), file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        print(json.dumps({"error": str(error), "error_type": type(error).__name__}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
