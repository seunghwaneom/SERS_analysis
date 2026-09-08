"""Reproduce a frozen native-grid SERS publication characterization package."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sers_core.stark_publication_run import run_stark_publication


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--input-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('characterize', 'validate'), required=True)
    args = parser.parse_args(argv)
    try:
        package = run_stark_publication(args.protocol, args.input_manifest, args.output_dir,
                                        mode=args.mode,
                                        progress_callback=lambda message, done, total:
                                            print(f'[{done}/{total}] {message}', flush=True))
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f'Publication package not published: {error}', file=sys.stderr)
        return 2
    print(f'{package.manifest["status"]}: {package.output_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
