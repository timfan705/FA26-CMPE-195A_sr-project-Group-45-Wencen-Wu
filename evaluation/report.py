r"""Summarize a folder of run CSVs.

Usage (from repo root): python -m evaluation.report results\runs
Prints per-run and per-scenario results and writes summary.csv in that folder.
"""

import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from evaluation.metrics import load_runs, summarize_run, summarize_scenarios


def main() -> None:
    """Create a readable summary from scenario run CSV files."""
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m evaluation.report path\\to\\runs_folder")

    folder = Path(sys.argv[1])

    if not folder.is_dir():
        sys.exit(f"Run folder does not exist: {folder}")

    runs = [summarize_run(df) for df in load_runs(folder) if len(df)]
    if not runs:
        sys.exit(f"No run CSVs found in {folder}")

    per_run = (
        pd.DataFrame([asdict(r) for r in runs])
        .sort_values(["scenario", "run_id"])
        .reset_index(drop=True)
    )
    per_scenario = summarize_scenarios(runs)

    with pd.option_context("display.width", 120, "display.max_columns", 20):
        print("Per run:")
        print(per_run.to_string(index=False))
        print("\nPer scenario:")
        print(per_scenario.to_string(index=False))

    out = folder / "summary.csv"
    per_scenario.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
