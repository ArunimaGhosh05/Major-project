
import pandas as pd
from pathlib import Path

from tests.evaluate_llm import load_run_reports, build_evidence, load_onset
from src.diagnosis.faithfulness import check_faithfulness

OUTPUT_DIR = Path("outputs/diagnoses")
INPUT_PATH = OUTPUT_DIR / "llm_diagnosis_results.csv"

df = pd.read_csv(INPUT_PATH)
df = df[df["error"].isna()].copy()

onset = load_onset()

results = []

for _, row in df.iterrows():
    run_id = row["run_id"]

    reports = load_run_reports(run_id)
    evidence = build_evidence(reports, onset)

    diagnosis = {
        "possible_cause": row["predicted_cause"]
    }

    faithfulness = check_faithfulness(
        diagnosis,
        evidence
    )

    results.append({
        "run_id": run_id,
        "predicted_cause": row["predicted_cause"],
        "faithfulness_score": faithfulness["faithfulness_score"],
        "supported_claims": str(faithfulness["supported_claims"]),
        "unsupported_claims": str(faithfulness["unsupported_claims"]),
        "unverifiable_claims": str(faithfulness["unverifiable_claims"])
    })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "faithfulness_evaluation.csv",
    index=False
)

print("FAITHFULNESS EVALUATION")
print("-----------------------")
print("Runs evaluated:", len(result_df))
print(
    "Mean faithfulness score:",
    round(result_df["faithfulness_score"].mean(), 4)
)
print("\nSaved:", OUTPUT_DIR / "faithfulness_evaluation.csv")
