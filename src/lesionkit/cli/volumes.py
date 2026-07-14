"""Command-line interface for `lesionkit.volumes`.

Usage:
    # Just compute volumes and write them back to the CSV
    lesionkit-volumes compute --subjects subjects.csv --output subjects_with_vols.csv

    # Run a regression against an outcome
    lesionkit-volumes regress --subjects subjects.csv \\
        --outcome dkefs_trails4_s --covariates age sex time_since_injury
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lesionkit.io import load_subjects
from lesionkit.volumes import compute_volumes, volume_regression


def cmd_compute(args) -> int:
    df = load_subjects(args.subjects, id_column=args.id_column, lesion_column=args.lesion_column)
    if "lesion_file" not in df.columns:
        print("ERROR: subjects table has no lesion_file column", file=sys.stderr)
        return 1
    df["lesion_volume_mm3"] = compute_volumes(df["lesion_file"], threshold=args.threshold)

    print(df[["subject_id", "lesion_volume_mm3"]].describe())

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        if str(args.output).lower().endswith((".xlsx", ".xls")):
            df.to_excel(args.output, index=False)
        else:
            df.to_csv(args.output, index=False)
        print(f"\nWrote {args.output}")
    return 0


def cmd_regress(args) -> int:
    df = load_subjects(args.subjects, id_column=args.id_column, lesion_column=args.lesion_column)

    if "lesion_volume_mm3" not in df.columns:
        if "lesion_file" not in df.columns:
            print("ERROR: table has neither lesion_volume_mm3 nor lesion_file", file=sys.stderr)
            return 1
        print("[regress] Computing lesion volumes from lesion_file column")
        df["lesion_volume_mm3"] = compute_volumes(df["lesion_file"])

    result = volume_regression(
        df=df,
        outcome=args.outcome,
        covariates=args.covariates,
        log_transform_volume=not args.no_log,
    )
    print(result)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        result.coefficients.to_csv(args.output, index=False)
        print(f"\nCoefficients written to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lesion volume commands.")
    parser.add_argument("--id-column", type=str, default=None)
    parser.add_argument("--lesion-column", type=str, default=None)

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_compute = sub.add_parser("compute", help="Compute lesion volumes")
    p_compute.add_argument("--subjects", required=True, type=Path)
    p_compute.add_argument("--output", type=Path)
    p_compute.add_argument("--threshold", type=float, default=0.5)
    p_compute.set_defaults(func=cmd_compute)

    p_regress = sub.add_parser("regress", help="Regress outcome on lesion volume")
    p_regress.add_argument("--subjects", required=True, type=Path)
    p_regress.add_argument("--outcome", required=True, type=str)
    p_regress.add_argument("--covariates", nargs="*", default=[])
    p_regress.add_argument("--no-log", action="store_true", help="Don't log-transform volume")
    p_regress.add_argument("--output", type=Path, help="Write coefficients table here")
    p_regress.set_defaults(func=cmd_regress)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
