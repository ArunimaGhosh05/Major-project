import pandas as pd
from pathlib import Path

from src.diagnosis.action_label import recommend_action


def main():
    path = Path("outputs/results/harm.csv")
    df = pd.read_csv(path)

    results = []

    for _, row in df.iterrows():
        auc_drop = float(row["delta_auc"])

        diagnosis = {
            "diagnosis_status": (
                "distribution_change_detected"
                if row["harmful"]
                else "no_drift_evidence"
            )
        }

        prediction = recommend_action(
            diagnosis,
            auc_drop=auc_drop
        )

        actual_action = (
            "retrain" if row["harmful"] else "ignore"
        )

        results.append({
            "run_id": row["run_id"],
            "cause": row["cause"],
            "severity": row["severity"],
            "auc_drop": auc_drop,
            "actual_action": actual_action,
            "predicted_action": prediction["action"],
            "correct": prediction["action"] == actual_action
        })

    results_df = pd.DataFrame(results)

    accuracy = results_df["correct"].mean()

    print("\nACTION EVALUATION")
    print("-----------------")
    print("Total runs:", len(results_df))
    print("Correct recommendations:", results_df["correct"].sum())
    print("Action accuracy:", round(accuracy, 4))

    print("\nPredicted action distribution:")
    print(results_df["predicted_action"].value_counts())

    print("\nResults by cause:")
    print(
        results_df.groupby("cause")["correct"]
        .mean()
        .round(3)
    )

    output_path = Path("outputs/results/action_evaluation.csv")
    results_df.to_csv(output_path, index=False)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()