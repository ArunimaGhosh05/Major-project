from src.diagnosis.diagnosis_pipeline import run_diagnosis_pipeline


def main():
    batch_report = {
        "run_id": "test_run",
        "batch": 20,
        "features": [
            {
                "feature": "tech_support",
                "type": "categorical",
                "method": "chi2",
                "score": 0.15,
                "threshold": 0.0026,
                "p_value": 0.01,
                "missing_frac": 0,
                "drift_detected": True
            }
        ],
        "flagged_features": ["tech_support"]
    }

    result = run_diagnosis_pipeline(
        batch_report,
        auc_drop=None
    )

    print("\n===== DIAGNOSIS PIPELINE OUTPUT =====")

    for section, output in result.items():
        print(f"\n{section.upper()}:")
        print(output)


if __name__ == "__main__":
    main()