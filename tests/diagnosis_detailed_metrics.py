
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

OUTPUT_DIR = Path("outputs/diagnoses")

df = pd.read_csv(
    OUTPUT_DIR / "paired_diagnosis_results.csv"
)

labels = [
    "covariate",
    "data_quality",
    "segment",
    "concept",
    "insufficient_evidence"
]

methods = {
    "rule_based": "rule_prediction",
    "llm_based": "llm_prediction"
}

for method, column in methods.items():
    print(f"\n{'=' * 55}")
    print(method.upper())
    print("=" * 55)

    y_true = df["true_cause"]
    y_pred = df[column]

    print("\nClassification report:")
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        OUTPUT_DIR / f"{method}_classification_report.csv"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=labels,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_df.to_csv(
        OUTPUT_DIR / f"{method}_confusion_matrix.csv"
    )

    print("\nConfusion matrix:")
    print(matrix_df)

print("\nDetailed metrics saved successfully.")
