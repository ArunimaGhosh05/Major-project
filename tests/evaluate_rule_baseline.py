import json
from pathlib import Path
import pandas as pd

from src.diagnosis.rule_baseline import diagnose_run

RUNS_DIR = Path("outputs/runs")
REPORTS_DIR = Path("outputs/reports")
OUTPUT_DIR = Path("outputs/diagnoses")

ONSET = 15


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for metadata_path in sorted(RUNS_DIR.glob("*_inj.json")):
        run_id = metadata_path.stem.replace("run_", "")
        report_path = REPORTS_DIR / f"run_{run_id}.json"

        if not report_path.exists():
            continue

        with open(metadata_path) as file:
            metadata = json.load(file)

        with open(report_path) as file:
            reports = json.load(file)

        post_onset_reports = reports[ONSET:]

        if not post_onset_reports:
            continue

        # Aggregate observed evidence without using ground truth.
        all_features = [
            feature
            for batch in post_onset_reports
            for feature in batch.get("features", [])
        ]

        flagged_features = sorted({
            feature
            for batch in post_onset_reports
            for feature in batch.get("flagged_features", [])
        })

        aggregated_report = {
            "run_id": run_id,
            "batch": "post_onset",
            "features": all_features,
            "flagged_features": flagged_features
        }

        diagnosis = diagnose_run([aggregated_report])[0]

        results.append({
            "run_id": run_id,
            "true_cause": metadata.get("cause"),
            "predicted_cause": diagnosis["possible_cause"],
            "diagnosis_status": diagnosis["diagnosis_status"],
            "flagged_features": ",".join(flagged_features)
        })

    df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "rule_baseline_results.csv"
    df.to_csv(output_path, index=False)

    print("\nRULE-BASED EVALUATION")
    print("---------------------")
    print("Evaluated runs:", len(df))

    print("\nPredicted causes:")
    print(df["predicted_cause"].value_counts())

    print("\nGround-truth cause distribution:")
    print(df["true_cause"].value_counts())

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()