
import json
import time
from pathlib import Path
from collections import defaultdict

import pandas as pd
import yaml

from src.diagnosis.llm_diagnosis import diagnose_with_llm


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

SAMPLE_PATH = PROJECT_DIR / "outputs/diagnoses/llm_evaluation_sample.csv"
REPORT_DIR = PROJECT_DIR / "outputs/reports"
OUTPUT_DIR = PROJECT_DIR / "outputs/diagnoses"

OUTPUT_PATH = OUTPUT_DIR / "llm_diagnosis_results.csv"
CONFIG_PATH = PROJECT_DIR / "config/experiment.yaml"

# Rate-limit protection
REQUEST_DELAY = 60


def load_onset():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["onset"]


def load_run_reports(run_id):
    report_path = REPORT_DIR / f"run_{run_id}.json"

    with open(report_path, "r", encoding="utf-8") as file:
        reports = json.load(file)

    return reports


def build_evidence(run_reports, onset):
    """
    Aggregate post-onset detector reports into compact evidence.

    Ground-truth cause and injection metadata are not passed to Gemini.
    """

    post_onset_reports = run_reports[onset:]

    feature_data = defaultdict(
        lambda: {
            "methods": set(),
            "drifted_batches": 0,
            "max_missing_fraction": 0.0,
            "max_scores": {},
            "min_p_values": {}
        }
    )

    flagged_features = set()
    distribution_detected = False
    missing_detected = False

    for batch in post_onset_reports:
        flagged_features.update(batch.get("flagged_features", []))

        for item in batch.get("features", []):
            feature = item.get("feature", "unknown")
            method = item.get("method", "unknown")

            data = feature_data[feature]

            data["methods"].add(method)

            missing_frac = item.get("missing_frac") or 0
            data["max_missing_fraction"] = max(
                data["max_missing_fraction"],
                missing_frac
            )

            if missing_frac >= 0.05:
                missing_detected = True

            if item.get("drift_detected", False):
                data["drifted_batches"] += 1
                distribution_detected = True

            score = item.get("score")
            if score is not None:
                previous = data["max_scores"].get(method)
                if previous is None or score > previous:
                    data["max_scores"][method] = score

            p_value = item.get("p_value")
            if p_value is not None:
                previous = data["min_p_values"].get(method)
                if previous is None or p_value < previous:
                    data["min_p_values"][method] = p_value

    compact_features = []

    for feature, data in feature_data.items():
        compact_features.append({
            "feature": feature,
            "methods": sorted(data["methods"]),
            "drifted_batches": data["drifted_batches"],
            "max_missing_fraction": round(
                data["max_missing_fraction"], 5
            ),
            "max_scores": data["max_scores"],
            "min_p_values": data["min_p_values"]
        })

    evidence = {
        "total_post_onset_batches": len(post_onset_reports),
        "distribution_drift_detected": distribution_detected,
        "missing_values_detected": missing_detected,

        # Global detector reports do not establish these.
        "segment_drift_detected": False,
        "performance_degradation_detected": False,
        "target_relationship_evidence_available": False,

        "auc_drop": None,
        "flagged_features": sorted(flagged_features),
        "features": compact_features
    }

    return evidence


def save_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_PATH, index=False)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation sample not found: {SAMPLE_PATH}"
        )

    sample = pd.read_csv(SAMPLE_PATH)
    onset = load_onset()

    # Keep previous successful results only.
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)

        successful = existing[existing["error"].isna()].copy()
        results = successful.to_dict("records")

        completed_ids = set(successful["run_id"].astype(str))
    else:
        results = []
        completed_ids = set()

    pending = sample[
        ~sample["run_id"].astype(str).isin(completed_ids)
    ]

    print(f"Total sample runs: {len(sample)}")
    print(f"Previously successful: {len(completed_ids)}")
    print(f"Runs remaining: {len(pending)}")

    for index, (_, row) in enumerate(pending.iterrows(), start=1):
        run_id = str(row["run_id"])

        print(f"\nProcessing {index}/{len(pending)}: {run_id}")

        try:
            run_reports = load_run_reports(run_id)

            evidence = build_evidence(
                run_reports,
                onset
            )

            diagnosis = diagnose_with_llm(evidence)

            result = {
                "run_id": run_id,
                "predicted_cause": diagnosis["possible_cause"],
                "explanation": diagnosis["explanation"],
                "supporting_evidence": json.dumps(
                    diagnosis["supporting_evidence"]
                ),
                "uncertainties": json.dumps(
                    diagnosis["uncertainties"]
                ),
                "recommended_action": diagnosis["recommended_action"],
                "error": None
            }

            print(
                "Predicted cause:",
                diagnosis["possible_cause"]
            )

        except Exception as exc:
            result = {
                "run_id": run_id,
                "predicted_cause": "evaluation_error",
                "explanation": "",
                "supporting_evidence": "[]",
                "uncertainties": "[]",
                "recommended_action": "",
                "error": str(exc)
            }

            print("Request failed:", str(exc))

        results.append(result)

        # Save after every request so completed work is retained.
        save_results(results)

        print(f"Results saved to: {OUTPUT_PATH}")

        # Allow the API quota window to recover.
        if index < len(pending):
            print(f"Waiting {REQUEST_DELAY} seconds...")
            time.sleep(REQUEST_DELAY)

    successful_count = sum(
        result["error"] is None for result in results
    )

    failed_count = len(results) - successful_count

    print("\nEvaluation completed.")
    print("Successful:", successful_count)
    print("Failed:", failed_count)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
