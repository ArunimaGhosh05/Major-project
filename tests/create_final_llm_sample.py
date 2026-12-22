
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_DIR / "outputs/diagnoses/rule_baseline_results.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs/diagnoses/llm_evaluation_sample_v1.csv"

df = pd.read_csv(INPUT_PATH)

selected = []

# Select 5 high- and 5 low-severity cases per injected cause.
causes = ["covariate", "data_quality", "segment", "concept"]

for cause in causes:
    cause_data = df[df["true_cause"] == cause]

    for severity in ["high", "low"]:
        group = cause_data[cause_data["severity"] == severity]

        if len(group) < 5:
            raise ValueError(
                f"Not enough {severity}-severity cases for {cause}."
            )

        chosen = group.sample(n=5, random_state=42)
        selected.append(chosen)

# Select 5 controls from each severity configuration.
controls = df[df["true_cause"] == "none"].copy()

controls["control_severity"] = controls["run_id"].apply(
    lambda x: "high" if "highsev" in x else "low"
)

for severity in ["high", "low"]:
    group = controls[
        controls["control_severity"] == severity
    ]

    if len(group) < 5:
        raise ValueError(
            f"Not enough {severity}-configuration controls."
        )

    chosen = group.sample(n=5, random_state=42).copy()
    chosen["severity"] = severity
    selected.append(chosen)

# Combine selected cases.
sample = pd.concat(selected, ignore_index=True)

# Keep only the fields needed for evaluation and later scoring.
sample = sample[["run_id", "true_cause", "severity"]]

sample = sample.sort_values(
    ["true_cause", "severity", "run_id"]
).reset_index(drop=True)

if len(sample) != 50:
    raise ValueError(f"Expected 50 cases, got {len(sample)}.")

if sample["run_id"].duplicated().any():
    raise ValueError("Duplicate run IDs found.")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(OUTPUT_PATH, index=False)

print("Final LLM evaluation sample created.")
print("Total cases:", len(sample))
print("\nCause distribution:")
print(sample["true_cause"].value_counts().to_string())

print("\nSeverity distribution:")
print(sample.groupby(
    ["true_cause", "severity"]
).size().to_string())

print("\nSaved to:", OUTPUT_PATH)

