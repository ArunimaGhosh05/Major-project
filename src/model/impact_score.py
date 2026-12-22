# impact-aware drift score
# Impact-aware feature scoring

import pandas as pd
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]

# Load SHAP importance
shap_file = ROOT / "outputs/shap_tiers.csv"
shap_df = pd.read_csv(shap_file)
print("SHAP CSV columns:", shap_df.columns.tolist())
print(shap_df.head().to_string(index=False))
# Load drift reports
reports_dir = ROOT / "outputs/reports"

reports = []

for file in reports_dir.glob("*.json"):
    with open(file, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        reports.extend(data)
    elif isinstance(data, dict):
        reports.extend(data.get("reports", []))


# Filter injected post-onset reports only
reports = [
    r for r in reports
    if str(r.get("run_id", "")).endswith("_inj")
    and not str(r.get("run_id", "")).startswith("sweep-")
    and pd.to_numeric(r.get("batch"), errors="coerce") >= 15
]

print("\nFiltered reports:", len(reports))

# Check required SHAP column
if "mean_abs_shap" not in shap_df.columns:
    raise ValueError("mean_abs_shap column missing from shap_tiers.csv")

if "feature" not in shap_df.columns:
    raise ValueError("feature column missing from shap_tiers.csv")

# Create feature-level flags using flagged_features
flags = pd.DataFrame([
    {
        "run_id": r["run_id"],
        "feature": feature,
        "flag": feature in (r.get("flagged_features") or [])
    }
    for r in reports
    for feature in shap_df["feature"].dropna().unique()
])

if flags.empty:
    raise ValueError(
        "No eligible reports found. Check run_id and batch filters."
    )

# Calculate drift rate separately for each run and feature
impact_df = (
    flags.groupby(["run_id", "feature"])["flag"]
    .mean()
    .rename("drift_rate")
    .reset_index()
)

# Merge SHAP importance
impact_df = impact_df.merge(
    shap_df[["feature", "mean_abs_shap"]],
    on="feature",
    how="left"
)

# Calculate impact score
impact_df["impact_score"] = (
    impact_df["mean_abs_shap"] * impact_df["drift_rate"]
)

# Rank features separately within each run
impact_df["impact_rank"] = (
    impact_df.groupby("run_id")["impact_score"]
    .rank(method="dense", ascending=False)
    .astype(int)
)

# Sort results
impact_df = impact_df.sort_values(
    ["run_id", "impact_rank"]
).reset_index(drop=True)

# Save output
output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "impact_by_run.csv"
impact_df.to_csv(output_file, index=False)

print("\nFinal run-wise impact scores:")
print(impact_df.to_string(index=False))

print("\nImpact scores saved to:", output_file)
