
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support

PROJECT_DIR = Path(__file__).resolve().parents[1]

SAMPLE_PATH = PROJECT_DIR / "outputs/diagnoses/llm_evaluation_sample_v1.csv"
RULE_PATH = PROJECT_DIR / "outputs/diagnoses/rule_baseline_results.csv"
LLM_PATH = PROJECT_DIR / "outputs/diagnoses/llm_diagnosis_results_v1.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs/results"

CLASSES = [
    "none",
    "covariate",
    "data_quality",
    "segment",
    "concept"
]

ABSTENTION = "insufficient_evidence"


def normalize_label(label):
    if label == "no_drift":
        return "none"
    return label


def calculate_metrics(true, predicted, method):
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            true,
            predicted,
            labels=CLASSES,
            zero_division=0
        )
    )

    class_metrics = pd.DataFrame({
        "method": method,
        "class": CLASSES,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support
    })

    total = len(true)

    correct = sum(
        actual == prediction
        for actual, prediction in zip(true, predicted)
    )

    diagnosed = [
        (actual, prediction)
        for actual, prediction in zip(true, predicted)
        if prediction != ABSTENTION
    ]

    coverage = len(diagnosed) / total if total else 0

    conditional_accuracy = (
        sum(a == p for a, p in diagnosed) / len(diagnosed)
        if diagnosed else 0
    )

    overall_accuracy = correct / total if total else 0

    summary = {
        "method": method,
        "total_cases": total,
        "correct_predictions": correct,
        "overall_accuracy": overall_accuracy,
        "coverage": coverage,
        "conditional_accuracy": conditional_accuracy,
        "abstentions": predicted.count(ABSTENTION),
        "macro_f1": f1.mean()
    }

    return class_metrics, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(SAMPLE_PATH)
    rules = pd.read_csv(RULE_PATH)
    llm = pd.read_csv(LLM_PATH)

    if len(llm) != 50 or llm["error"].notna().any():
        raise ValueError(
            "LLM evaluation must contain 50 successful results."
        )

    # Select exactly the same 50 cases for both methods.
    comparison = sample[
        ["run_id", "true_cause", "severity"]
    ].merge(
        rules[["run_id", "predicted_cause"]],
        on="run_id",
        how="left"
    )

    comparison = comparison.rename(
        columns={"predicted_cause": "rule_prediction"}
    )

    comparison = comparison.merge(
        llm[["run_id", "predicted_cause"]],
        on="run_id",
        how="left",
        validate="one_to_one"
    )

    comparison = comparison.rename(
        columns={"predicted_cause": "llm_prediction"}
    )

    if len(comparison) != 50:
        raise ValueError("Comparison does not contain 50 cases.")

    if comparison[
        ["rule_prediction", "llm_prediction"]
    ].isna().any().any():
        raise ValueError("Missing predictions detected.")

    # Normalize labels to match ground truth.
    comparison["true_cause"] = comparison[
        "true_cause"
    ].map(normalize_label)

    comparison["rule_prediction"] = comparison[
        "rule_prediction"
    ].map(normalize_label)

    comparison["llm_prediction"] = comparison[
        "llm_prediction"
    ].map(normalize_label)

    true = comparison["true_cause"].tolist()
    rule_pred = comparison["rule_prediction"].tolist()
    llm_pred = comparison["llm_prediction"].tolist()

    # Calculate metrics.
    rule_classes, rule_summary = calculate_metrics(
        true, rule_pred, "Rule-based"
    )

    llm_classes, llm_summary = calculate_metrics(
        true, llm_pred, "Gemini LLM"
    )

    class_results = pd.concat(
        [rule_classes, llm_classes],
        ignore_index=True
    )

    summary = pd.DataFrame(
        [rule_summary, llm_summary]
    )

    # Confusion matrices include abstentions as a separate column.
    prediction_labels = CLASSES + [ABSTENTION]

    for method, predictions in [
        ("rule", rule_pred),
        ("llm", llm_pred)
    ]:
        matrix = pd.crosstab(
            pd.Categorical(
                true,
                categories=CLASSES
            ),
            pd.Categorical(
                predictions,
                categories=prediction_labels
            ),
            rownames=["true_cause"],
            colnames=["predicted_cause"],
            dropna=False
        )

        matrix.to_csv(
            OUTPUT_DIR / f"{method}_confusion_matrix_50.csv"
        )

    # Save paired predictions and all metrics.
    comparison["methods_agree"] = (
        comparison["rule_prediction"]
        == comparison["llm_prediction"]
    )

    comparison.to_csv(
        OUTPUT_DIR / "diagnosis_paired_comparison_50.csv",
        index=False
    )

    class_results.to_csv(
        OUTPUT_DIR / "diagnosis_class_metrics_50.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "diagnosis_summary_metrics_50.csv",
        index=False
    )

    print("\nOVERALL COMPARISON")
    print("=" * 65)
    print(summary.round(3).to_string(index=False))

    print("\nPER-CLASS METRICS")
    print("=" * 65)
    print(class_results.round(3).to_string(index=False))

    print("\nMETHOD AGREEMENT")
    print(
        comparison["methods_agree"].sum(),
        "out of",
        len(comparison)
    )

    print("\nAll comparison files saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
