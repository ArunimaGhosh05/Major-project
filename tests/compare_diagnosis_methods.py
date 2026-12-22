
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("outputs/diagnoses")

rule = pd.read_csv(
    OUTPUT_DIR / "rule_baseline_results.csv"
)

llm = pd.read_csv(
    OUTPUT_DIR / "llm_diagnosis_results.csv"
)

# Keep only successful LLM predictions.
llm = llm[llm["error"].isna()].copy()

# Compare both methods on identical runs.
df = rule.merge(
    llm[["run_id", "predicted_cause"]],
    on="run_id",
    how="inner",
    suffixes=("_rule", "_llm")
)

df = df.rename(columns={
    "predicted_cause_rule": "rule_prediction",
    "predicted_cause_llm": "llm_prediction"
})

def calculate_metrics(true, predicted):
    total = len(true)

    correct = sum(
        actual == prediction
        for actual, prediction in zip(true, predicted)
    )

    diagnosed = [
        (actual, prediction)
        for actual, prediction in zip(true, predicted)
        if prediction != "insufficient_evidence"
    ]

    coverage = len(diagnosed) / total if total else 0

    conditional_accuracy = (
        sum(actual == prediction for actual, prediction in diagnosed)
        / len(diagnosed)
        if diagnosed else 0
    )

    return {
        "accuracy": correct / total if total else 0,
        "coverage": coverage,
        "conditional_accuracy": conditional_accuracy
    }

true = df["true_cause"].tolist()

rule_metrics = calculate_metrics(
    true,
    df["rule_prediction"].tolist()
)

llm_metrics = calculate_metrics(
    true,
    df["llm_prediction"].tolist()
)

comparison = pd.DataFrame([
    {"method": "Rule-based", **rule_metrics},
    {"method": "LLM-based", **llm_metrics}
])

comparison.to_csv(
    OUTPUT_DIR / "method_comparison.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "paired_diagnosis_results.csv",
    index=False
)

print("Runs compared:", len(df))
print("\nMethod comparison:")
print(comparison.to_string(index=False))

print("\nRule-based predictions:")
print(df["rule_prediction"].value_counts())

print("\nLLM predictions:")
print(df["llm_prediction"].value_counts())

print("\nSaved:")
print(OUTPUT_DIR / "method_comparison.csv")
print(OUTPUT_DIR / "paired_diagnosis_results.csv")
