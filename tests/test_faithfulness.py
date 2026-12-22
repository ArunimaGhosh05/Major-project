from src.diagnosis.faithfulness import check_faithfulness


def main():
    diagnosis = {
        "possible_cause": "covariate"
    }

    evidence = {
        "distribution_drift_detected": True,
        "missing_values_detected": False,
        "segment_drift_detected": False,
        "performance_degradation_detected": False
    }

    result = check_faithfulness(diagnosis, evidence)

    print("\nFaithfulness evaluation:")
    print(result)


if __name__ == "__main__":
    main()