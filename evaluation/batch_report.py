"""Create one summary report from multiple CARLA scenario runs.

Usage:
    python -m evaluation.batch_report results\\runs
"""

import argparse
from pathlib import Path

import pandas as pd

from evaluation.metrics import load_runs, summarize_run, summarize_scenarios


def build_batch_report(folder: Path) -> pd.DataFrame:
    """Summarize every non-empty run CSV in a folder."""
    run_frames = load_runs(folder)
    summaries = [
        summarize_run(frame)
        for frame in run_frames
        if not frame.empty
    ]

    if not summaries:
        raise ValueError(f"No usable run CSVs found in {folder}")

    return summarize_scenarios(summaries)


def main() -> None:
    """Create and save a combined scenario evaluation report."""
    parser = argparse.ArgumentParser(
        description="Summarize multiple CARLA scenario runs."
    )
    parser.add_argument(
        "runs_folder",
        type=Path,
        help="Folder containing scenario run CSV files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output CSV path",
    )

    args = parser.parse_args()

    if not args.runs_folder.is_dir():
        raise SystemExit(f"Run folder does not exist: {args.runs_folder}")

    try:
        report = build_batch_report(args.runs_folder)
    except ValueError as error:
        raise SystemExit(str(error))

    output_path = args.output or args.runs_folder / "batch_summary.csv"
    report.to_csv(output_path, index=False)

    print(report.to_string(index=False))
    print(f"\nSaved batch report to {output_path}")


if __name__ == "__main__":
    main()