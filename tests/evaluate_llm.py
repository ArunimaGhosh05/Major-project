
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

# Add project root to Python import path.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.diagnosis.llm_diagnosis import (
    diagnose_with_llm,
    PROMPT_VERSION,
    DEFAULT_MODEL
)
from src.diagnosis.evidence import build_run_evidence


# Project paths
SAMPLE_PATH = (
    PROJECT_DIR / "outputs/diagnoses/llm_evaluation_sample_v1.csv"
)

REPORT_DIR = PROJECT_DIR / "outputs/reports"
OUTPUT_DIR = PROJECT_DIR / "outputs/diagnoses"

OUTPUT_PATH = (
    OUTPUT_DIR / "llm_diagnosis_results_v1.csv"
)

CONFIG_PATH = PROJECT_DIR / "config/experiment.yaml"

REQUEST_DELAY = 60



def load_onset():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["onset"]


def load_run_reports(run_id):
    report_path = REPORT_DIR / f"run_{run_id}.json"

    with open(report_path, "r", encoding="utf-8") as file:
        return json.load(file)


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

    model_name = os.getenv(
        "GEMINI_MODEL",
        DEFAULT_MODEL
    )

    # Keep only previous successful results from this evaluation.
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)

        successful = existing[
            existing["error"].isna()
        ].copy()

        results = successful.to_dict("records")

        completed_ids = set(
            successful["run_id"].astype(str)
        )

    else:
        results = []
        completed_ids = set()

    pending = sample[
        ~sample["run_id"].astype(str).isin(completed_ids)
    ]

    print("Prompt version:", PROMPT_VERSION)
    print("Model:", model_name)
    print("Total sample runs:", len(sample))
    print("Previously successful:", len(completed_ids))
    print("Runs remaining:", len(pending))

    for index, (_, row) in enumerate(
        pending.iterrows(), start=1
    ):
        run_id = str(row["run_id"])

        print(
            f"\nProcessing {index}/{len(pending)}: {run_id}"
        )

        try:
            run_reports = load_run_reports(run_id)

            # Same evidence builder used by the rule baseline.
            evidence = build_run_evidence(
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
                "recommended_action": diagnosis[
                    "recommended_action"
                ],
                "prompt_version": PROMPT_VERSION,
                "model": model_name,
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
                "prompt_version": PROMPT_VERSION,
                "model": model_name,
                "error": str(exc)
            }

            print("Request failed:", str(exc))

        results.append(result)

        # Save after every request.
        save_results(results)

        print(f"Results saved to: {OUTPUT_PATH}")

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
    print("Prompt version:", PROMPT_VERSION)
    print("Model:", model_name)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
