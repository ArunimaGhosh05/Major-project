
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

PATH = "outputs/diagnoses/rule_baseline_results.csv"

df = pd.read_csv(PATH)

true = df["true_cause"].tolist()
pred = df["predicted_cause"].tolist()

# Align the prediction label with the ground-truth label.
pred_eval = ["none" if p == "no_drift" else p for p in pred]

classes = ["none", "covariate", "data_quality", "segment", "concept"]

precision, recall, f1, support = precision_recall_fscore_support(
    true,
    pred_eval,
    labels=classes,
    zero_division=0
)

metrics = pd.DataFrame({
    "class": classes,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "support": support
})

print("RULE-BASED DIAGNOSIS METRICS")
print("=" * 55)
print(metrics.round(3).to_string(index=False))

accuracy = sum(
    actual == predicted
    for actual, predicted in zip(true, pred_eval)
) / len(true)

coverage = sum(
    p != "insufficient_evidence" for p in pred_eval
) / len(pred_eval)

diagnosed = [
    (actual, predicted)
    for actual, predicted in zip(true, pred_eval)
    if predicted != "insufficient_evidence"
]

conditional_accuracy = (
    sum(a == p for a, p in diagnosed) / len(diagnosed)
    if diagnosed else 0
)

print("\nOverall metrics")
print("Total cases:", len(df))
print("Accuracy:", round(accuracy, 3))
print("Coverage:", round(coverage, 3))
print("Conditional accuracy:", round(conditional_accuracy, 3))
print("Abstentions:", pred_eval.count("insufficient_evidence"))

metrics.to_csv(
    "outputs/diagnoses/rule_baseline_class_metrics.csv",
    index=False
)
