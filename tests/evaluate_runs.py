
import json
from pathlib import Path
from collections import Counter


RUNS_DIR = Path("outputs/runs")
REPORTS_DIR = Path("outputs/reports")


def main():
    results = []

    for metadata_path in RUNS_DIR.glob("*_inj.json"):
        run_id = metadata_path.stem.replace("run_", "")

        report_path = REPORTS_DIR / f"run_{run_id}.json"

        if not report_path.exists():
            continue

        with open(metadata_path, "r") as file:
            metadata = json.load(file)

        with open(report_path, "r") as file:
            reports = json.load(file)

        true_cause = metadata.get("cause")

        if true_cause not in {
            "covariate", "data_quality", "segment", "concept"
        }:
            continue

        detected_batches = sum(
            bool(batch.get("flagged_features"))
            for batch in reports
        )

        results.append({
            "run_id": run_id,
            "true_cause": true_cause,
            "severity": metadata.get("severity"),
            "injected_features": metadata.get("features", []),
            "detected_batches": detected_batches,
            "total_batches": len(reports)
        })

    print("\nTOTAL INJECTION RUNS:", len(results))

    print("\nCAUSE DISTRIBUTION:")
    for cause, count in Counter(
        item["true_cause"] for item in results
    ).items():
        print(cause, ":", count)

    print("\nRUN SUMMARY:")
    for item in results:
        print(item)


if __name__ == "__main__":
    main()
