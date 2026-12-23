
import pandas as pd
import json

PATH = "outputs/diagnoses/llm_diagnosis_results_v1.csv"

df = pd.read_csv(PATH)

print("EXPLANATION QUALITY REVIEW")
print("=" * 70)

for _, row in df.iterrows():
    evidence = json.loads(row["supporting_evidence"])
    uncertainties = json.loads(row["uncertainties"])

    print("\nRun:", row["run_id"])
    print("Prediction:", row["predicted_cause"])
    print("Explanation:", row["explanation"])
    print("Supporting evidence:", evidence)
    print("Uncertainties:", uncertainties)
