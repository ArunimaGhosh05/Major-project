
import json
from pathlib import Path


RUNS_DIR = Path("outputs/runs")
REPORTS_DIR = Path("outputs/reports")


def load_run_metadata(run_id):
    path = RUNS_DIR / f"run_{run_id}.json"

    with open(path, "r") as file:
        return json.load(file)


def load_detector_report(run_id):
    path = REPORTS_DIR / f"run_{run_id}.json"

    with open(path, "r") as file:
        return json.load(file)


def main():
    run_id = "cov-highsev-hightier_s0_inj"

    metadata = load_run_metadata(run_id)
    reports = load_detector_report(run_id)

    print("\nGROUND TRUTH:")
    print("Cause:", metadata["cause"])
    print("Severity:", metadata["severity"])
    print("Features:", metadata["features"])

    print("\nDETECTOR REPORT:")
    print("Total batches:", len(reports))

    for batch in reports:
        if batch.get("flagged_features"):
            print(
                "Batch:", batch["batch"],
                "Flagged:", batch["flagged_features"]
            )


if __name__ == "__main__":
    main()
