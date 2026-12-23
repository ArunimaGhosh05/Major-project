import pandas as pd

from src.evaluation.diagnosis_metrics import (
    compare_diagnosis_methods
)


def main():
    df = pd.read_csv(
        "outputs/diagnoses/rule_baseline_results.csv"
    )

    true_causes = df["true_cause"].tolist()
    rule_predictions = df["predicted_cause"].tolist()

    results = compare_diagnosis_methods(
        true_causes,
        rule_predictions,
        rule_predictions
    )

    print("\nRULE-BASED BASELINE METRICS")
    print("---------------------------")

    print(
        "Overall accuracy:",
        round(results["rule_based_accuracy"], 4)
    )

    print(
        "Coverage:",
        round(results["rule_based_coverage"], 4)
    )

    print(
        "Accuracy when diagnosed:",
        round(results["rule_based_conditional_accuracy"], 4)
    )

    print("\nConfusion table:")
    print(pd.crosstab(
        df["true_cause"],
        df["predicted_cause"]
    ))


if __name__ == "__main__":
    main()
    