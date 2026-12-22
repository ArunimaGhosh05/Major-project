from src.diagnosis.rule_baseline import diagnose_batch


def main():
    batch_report = {
        "run_id": "test_run",
        "batch": 20,
        "features": [
            {
                "feature": "tech_support",
                "method": "chi2",
                "score": 0.15,
                "p_value": 0.01,
                "missing_frac": 0,
                "drift_detected": True
            }
        ],
        "flagged_features": ["tech_support"]
    }

    result = diagnose_batch(
        batch_report,
        shap_importance={"tech_support": 0.85}
    )

    print("\nRule-based diagnosis:")
    print(result)


if __name__ == "__main__":
    main()