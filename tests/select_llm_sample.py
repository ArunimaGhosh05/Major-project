import pandas as pd

df = pd.read_csv(
    "outputs/diagnoses/rule_baseline_results.csv"
)

harm = pd.read_csv(
    "outputs/results/harm.csv"
)

df = df.merge(
    harm[["run_id", "severity"]],
    on="run_id",
    how="inner"
)

sample = (
    df.groupby(
        ["true_cause", "severity"],
        group_keys=False
    )
    .sample(n=5, random_state=42)
    .reset_index(drop=True)
)

sample_path = "outputs/diagnoses/llm_evaluation_sample.csv"

sample.to_csv(sample_path, index=False)

print("Selected runs:", len(sample))
print("\nSample distribution:")
print(sample.groupby(["true_cause", "severity"]).size())

print("\nSaved:", sample_path)
