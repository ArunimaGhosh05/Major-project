from src.diagnosis.action_label import recommend_action


def main():
    cases = [
        {
            "name": "No drift",
            "diagnosis": {"diagnosis_status": "no_drift_evidence"},
            "auc_drop": None
        },
        {
            "name": "Drift, performance unknown",
            "diagnosis": {"diagnosis_status": "distribution_change_detected"},
            "auc_drop": None
        },
        {
            "name": "Performance degradation above threshold",
            "diagnosis": {"diagnosis_status": "distribution_change_detected"},
            "auc_drop": 0.05
        },
        {
            "name": "Performance degradation below threshold",
            "diagnosis": {"diagnosis_status": "distribution_change_detected"},
            "auc_drop": 0.01
        }
    ]

    for case in cases:
        result = recommend_action(
            case["diagnosis"],
            case["auc_drop"]
        )

        print(f"\n{case['name']}:")
        print(result)


if __name__ == "__main__":
    main()