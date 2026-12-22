from src.evaluation.diagnosis_metrics import (
    compare_diagnosis_methods
)


def main():
    true_causes = [
        "covariate",
        "data_quality",
        "segment",
        "concept",
        "covariate"
    ]

    rule_predictions = [
        "covariate",
        "insufficient_evidence",
        "insufficient_evidence",
        "insufficient_evidence",
        "covariate"
    ]

    llm_predictions = [
        "covariate",
        "data_quality",
        "segment",
        "insufficient_evidence",
        "insufficient_evidence"
    ]

    results = compare_diagnosis_methods(
        true_causes,
        rule_predictions,
        llm_predictions
    )

    print("\nDIAGNOSIS METRICS TEST")
    for metric, value in results.items():
        print(f"{metric}: {value:.3f}")


if __name__ == "__main__":
    main()