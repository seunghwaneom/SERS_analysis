"""Run or independently validate the frozen general-SERS validation package."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sers_core.general_sers_validation import run_general_sers_validation


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    try: summary=run_general_sers_validation(args.output)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f"General SERS validation failed: {exc}",file=sys.stderr); return 2
    print(json.dumps(summary,sort_keys=True)); return 0 if summary["status"]=="passed" else 1


if __name__=="__main__": raise SystemExit(main())
