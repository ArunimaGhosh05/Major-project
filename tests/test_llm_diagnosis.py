
from src.diagnosis.llm_diagnosis import diagnose_with_llm


def main():
    evidence = {
        "run_id": "test_run",
        "batch": 20,
        "detected_drift": True,
        "affected_features": ["tech_support"],
        "drift_method": "chi2",
        "missing_values_detected": False,
        "auc_drop": None,
        "auc_drop_threshold": 0.02,
        "note": (
            "A feature distribution change was detected. "
            "The real-world cause and model impact are not established."
        )
    }

    result = diagnose_with_llm(evidence)

    print("\nGemini diagnosis:")
    print(result)


if __name__ == "__main__":
    main()
