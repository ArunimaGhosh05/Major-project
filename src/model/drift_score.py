
import json
from pathlib import Path

import pandas as pd
import numpy as np


# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Input folder containing detector reports
REPORT_DIR = ROOT / "outputs" / "reports"

# Output folder for drift scores
OUTPUT_DIR = ROOT / "outputs"


def load_reports():
    """Read all detector report JSON files."""

    reports = []

    for file_path in REPORT_DIR.glob("*.json"):

        # Skip diagnostic files
        if file_path.name == "run_check.json":
            continue

        with open(file_path, "r", encoding="utf-8") as file:
            batch_reports = json.load(file)

        for batch_report in batch_reports:
            batch_report["source_file"] = file_path.name
            reports.append(batch_report)

    return reports
def main():

    reports = load_reports()

    drift_df = pd.DataFrame(reports)

    print("Drift data:")
    print(drift_df.head())

    print("\nDrift columns:")
    print(drift_df.columns.tolist())


if __name__ == "__main__":