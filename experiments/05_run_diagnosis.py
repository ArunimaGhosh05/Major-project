
"""
05: Run the root-cause diagnosis experiment.

Uses only the verified reporting grid (seeds 0-9).
Ground-truth metadata is accessed only after diagnosis.
Gemini calls are not made by this script.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.diagnosis.evidence import build_run_evidence
from src.diagnosis.rule_baseline import diagnose_evidence


CONFIG_PATH = PROJECT_DIR / "config/experiment.yaml"
RUN_DIR = PROJECT_DIR / "outputs/runs"
REPORT_DIR = PROJECT_DIR / "outputs/reports"
OUTPUT_DIR = PROJECT_DIR / "outputs/diagnoses"

OUTPUT_PATH = OUTPUT_DIR / "rule_baseline_results.csv"

REPORTING_SEEDS = set(range(10))

# Exact naming convention used by experiments/02_main_grid.py.
RUN_PATTERN = re.compile(
    r"^(?:"
    r"(?:dq|cov|seg)-(?:high|low)sev-(?:high|low)tier_s\d+_(?:ctl|inj)"
    r"|"
    r"con-(?:high|low)sev_s\d+_(?:ctl|inj)"
    r")$"
)


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def discover_reporting_runs():
    selected = []

    for path in sorted(RUN_DIR.glob("run_*.json")):
        metadata = load_json(path)
        run_id = metadata["run_id"]

        if not RUN_PATTERN.fullmatch(run_id):
            continue

        if metadata["seed"] not in REPORTING_SEEDS:
            continue

        selected.append((run_id, metadata))

    return selected


def diagnose_one(run_id, onset):
    report_path = REPORT_DIR / f"run_{run_id}.json"

    if not report_path.exists():
        raise FileNotFoundError(
            f"Missing detector report: {report_path}"
        )

    reports = load_json(report_path)

    if len(reports) <= onset:
        raise ValueError(
            f"Not enough batch reports for {run_id}"
        )

    # Only detector reports enter the evidence builder.
    evidence = build_run_evidence(reports, onset)

    # The run ID and ground truth are not passed to diagnosis.
    prediction = diagnose_evidence(evidence)

    return prediction, evidence


def main():
    config = load_config()
    onset = config["onset"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = discover_reporting_runs()

    if len(runs) != 280:
        raise ValueError(
            f"Expected 280 reporting runs, found {len(runs)}. "
            "Check the reporting grid before continuing."
        )

    results = []

    for index, (run_id, metadata) in enumerate(runs, start=1):
        prediction, evidence = diagnose_one(run_id, onset)

        # Ground truth is accessed only after prediction is produced.
        results.append({
            "run_id": run_id,
            "seed": metadata["seed"],
            "true_cause": metadata["cause"],
            "is_control": metadata["is_control"],
            "severity": metadata["severity"],
            "predicted_cause": prediction["possible_cause"],
            "diagnosis_status": prediction["diagnosis_status"],
            "distribution_drift_detected": (
                evidence["distribution_drift_detected"]
            ),
            "missing_values_detected": (
                evidence["missing_values_detected"]
            ),
            "flagged_features": json.dumps(
                prediction["flagged_features"]
            ),
            "missing_evidence": json.dumps(
                prediction["missing_evidence"]
            ),
        })

        if index % 20 == 0 or index == len(runs):
            print(f"Processed {index}/{len(runs)} runs", flush=True)

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nDiagnosis experiment completed.")
    print("Total runs:", len(df))
    print("\nGround-truth distribution:")
    print(df["true_cause"].value_counts().to_string())

    print("\nRule-based predictions:")
    print(df["predicted_cause"].value_counts().to_string())

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

