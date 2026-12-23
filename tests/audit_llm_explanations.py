
import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

LLM_PATH = PROJECT_DIR / "outputs/diagnoses/llm_diagnosis_results_v1.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs/results/llm_explanation_audit.csv"

df = pd.read_csv(LLM_PATH)

audit_rows = []

for _, row in df.iterrows():
    supporting = json.loads(row["supporting_evidence"])
    uncertainties = json.loads(row["uncertainties"])

    explanation = str(row["explanation"]).lower()
    supporting_text = " ".join(
        str(item) for item in supporting
    ).lower()

    # Check whether explanation refers to evidence returned
    # in its own supporting_evidence field.
    evidence_reference = any(
        item.lower() in explanation
        for item in map(str, supporting)
        if len(item) >= 12
    )

    # Check whether abstentions acknowledge uncertainty.
    uncertainty_acknowledged = (
        len(uncertainties) > 0
        if row["predicted_cause"] == "insufficient_evidence"
        else True
    )

    audit_rows.append({
        "run_id": row["run_id"],
        "predicted_cause": row["predicted_cause"],
        "supporting_evidence_count": len(supporting),
        "uncertainty_count": len(uncertainties),
        "evidence_reference_present": evidence_reference,
        "uncertainty_acknowledged": uncertainty_acknowledged
    })

audit = pd.DataFrame(audit_rows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
audit.to_csv(OUTPUT_PATH, index=False)

print("EXPLANATION AUDIT")
print("=" * 55)
print("Cases audited:", len(audit))
print(
    "Explanations referencing supporting evidence:",
    audit["evidence_reference_present"].sum()
)
print(
    "Abstentions acknowledging uncertainty:",
    audit.loc[
        audit["predicted_cause"] == "insufficient_evidence",
        "uncertainty_acknowledged"
    ].sum()
)
print("\nSaved:", OUTPUT_PATH)
