
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.diagnosis.evidence import build_run_evidence

SAMPLE_PATH = PROJECT_DIR / "outputs/diagnoses/llm_evaluation_sample_v1.csv"
REPORT_DIR = PROJECT_DIR / "outputs/reports"
CONFIG_PATH = PROJECT_DIR / "config/experiment.yaml"


def main():
    sample = pd.read_csv(SAMPLE_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    onset = config["onset"]

    errors = []
    feature_counts = []

    for run_id in sample["run_id"].astype(str):
        try:
            report_path = REPORT_DIR / f"run_{run_id}.json"

            with open(report_path, "r", encoding="utf-8") as file:
                reports = json.load(file)

            evidence = build_run_evidence(reports, onset)
            feature_counts.append(len(evidence["features"]))

        except Exception as exc:
            errors.append((run_id, str(exc)))

    print("Cases checked:", len(sample))
    print("Evidence errors:", len(errors))
    print("Feature counts:", feature_counts)
    print("Errors:", errors)

    if len(sample) != 50 or errors:
        raise SystemExit("Validation failed.")

    print("\nAll 50 cases passed validation.")


if __name__ == "__main__":
    main()
