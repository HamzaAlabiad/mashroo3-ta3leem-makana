"""Rebuild the frozen Milestone 2 ADR model artifact from development data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.regression.build_milestone2_artifact import build_final_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional artifact path; defaults to the ignored outputs/artifacts folder.",
    )
    args = parser.parse_args()
    kwargs = {"artifact_path": args.output} if args.output else {}
    print(json.dumps(build_final_artifact(**kwargs), indent=2))


if __name__ == "__main__":
    main()
