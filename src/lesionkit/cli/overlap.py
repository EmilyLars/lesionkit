"""Command-line interface for `lesionkit.overlap`.

Usage:
    lesionkit-overlap --subjects subjects.csv --output cohort_overlap.nii.gz
    lesionkit-overlap --subjects subjects.csv --output cohort.nii.gz \\
                     --group-by injury_type --output-dir overlaps/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lesionkit.io import load_subjects
from lesionkit.overlap import overlap_by_group, overlap_map


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute a cohort lesion overlap map.",
    )
    parser.add_argument(
        "--subjects", required=True, type=Path, help="CSV/TSV/XLSX file with a lesion_file column"
    )
    parser.add_argument("--output", type=Path, help="Output NIfTI path (single-group mode)")
    parser.add_argument("--output-dir", type=Path, help="Output directory (grouped mode)")
    parser.add_argument("--group-by", type=str, default=None, help="Column to split the cohort by")
    parser.add_argument("--id-column", type=str, default=None)
    parser.add_argument("--lesion-column", type=str, default=None)
    parser.add_argument(
        "--no-validate", action="store_true", help="Skip shape/affine validation (faster, riskier)"
    )
    args = parser.parse_args(argv)

    df = load_subjects(args.subjects, id_column=args.id_column, lesion_column=args.lesion_column)

    if "lesion_file" not in df.columns:
        print("ERROR: subjects table has no lesion_file column", file=sys.stderr)
        return 1

    if args.group_by is not None:
        if args.output_dir is None:
            print("ERROR: --output-dir required with --group-by", file=sys.stderr)
            return 1
        if args.group_by not in df.columns:
            print(f"ERROR: --group-by column {args.group_by!r} not in table", file=sys.stderr)
            return 1
        results = overlap_by_group(
            df["lesion_file"].tolist(),
            df[args.group_by].tolist(),
            output_dir=args.output_dir,
            validate=not args.no_validate,
        )
        for group, res in results.items():
            print(f"\n=== Group: {group} ===")
            print(res.summary())
    else:
        if args.output is None:
            print("ERROR: --output required (or use --group-by + --output-dir)", file=sys.stderr)
            return 1
        res = overlap_map(
            df["lesion_file"].tolist(),
            output=args.output,
            validate=not args.no_validate,
        )
        print(res.summary())

    return 0


if __name__ == "__main__":
    sys.exit(main())
