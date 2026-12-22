import json
from pathlib import Path

from src.diagnosis.llm_diagnosis import diagnose_with_llm


def main():
    run_id = "con-highsev_s0_inj"

    report_path = Path(
        f"outputs/reports/run_{run_id}.json"
    )

    with open(report_path) as file:
        reports = json.load(file)

    post_onset = reports[15:]

    features = [
        item
        for batch in post_onset
        for item in batch.get("features", [])
    ]

    flagged = sorted({
        feature
        for batch in post_onset
        for feature in batch.get("flagged_features", [])
    })

    evidence = {
        "features": features,
        "flagged_features": flagged,
        "distribution_drift_detected": bool(flagged),
        "missing_values_detected": any(
            (item.get("missing_frac") or 0) >= 0.05
            for item in features
        ),
        "segment_evidence_available": False,
        "target_relationship_evidence_available": False,
        "auc_drop": None
    }

    result = diagnose_with_llm(evidence)

    print("\nGEMINI REAL-RUN TEST")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
    