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

# Convert drift reports into DataFrame
drift_df = pd.DataFrame(reports)
# Extract individual feature-level drift information
print("\nDEBUG: Number of reports:", len(reports))

print("\nDEBUG: First report:")
print(reports[0])

print("\nDEBUG: First report keys:")
print(reports[0].keys())

print("\nDEBUG: Features value:")
print(reports[0].get("features"))

print("\nDEBUG: Features type:")
print(type(reports[0].get("features")))
print("\nDEBUG: Number of reports:")
print(len(reports))

print("\nDEBUG: First report:")
print(reports[0])

print("\nDEBUG: Features:")
print(reports[0].get("features"))

print("\nDEBUG: Flagged features:")
print(reports[0].get("flagged_features"))
feature_rows = []

for report in reports:
    for feature_info in report.get("features", []):

        feature_rows.append({
            "run_id": report.get("run_id"),
            "batch": report.get("batch"),
            "feature": feature_info.get("feature"),
            "method": feature_info.get("method"),
            "score": feature_info.get("score"),
            "threshold": feature_info.get("threshold"),
            "p_value": feature_info.get("p_value"),
            "drift_detected": feature_info.get("drift_detected")
        })

drift_features_df = pd.DataFrame(feature_rows)

print("\nFeature-level drift data:")
print(drift_features_df.head(20))

print("\nFeature-level columns:")
print(drift_features_df.columns.tolist())

print("SHAP data:")
print(shap_df.head())

print("\nDrift data:")
print(drift_df.head())
print("\nDrift columns:")
print(drift_df.columns.tolist())

print("\nComplete drift data:")

print("\nExtracted feature-level data:")
print(drift_features_df.to_string(index=False))

print("\nTotal extracted features:", len(drift_features_df))
print("\nSHAP columns:")
print(shap_df.columns.tolist())

print("\nSHAP sample:")
print(shap_df.head(10))

print("\nDrift feature count:")
print(len(drift_features_df))

print("\nUnique features in drift:")
print(drift_features_df["feature"].nunique())

print("\nDrift detection counts:")
print(drift_features_df["drift_detected"].value_counts())
print("\n========== SHAP INFORMATION ==========")

print("SHAP columns:")
print(shap_df.columns.tolist())

print("\nSHAP first 10 rows:")
print(shap_df.head(10).to_string(index=False))

print("\nSHAP feature count:")
print(shap_df.shape)
print("\nSHAP column names:")
print(shap_df.columns.tolist())

print("\nDrift feature sample:")
print(drift_features_df.head())
print("\nSHAP sample:")
print(shap_df.head(19).to_string())

print("\nDrift feature columns:")
print(drift_features_df.columns.tolist())

print("\nDrift methods:")
print(drift_features_df["method"].value_counts())
# Aggregate drift detection by feature and batch

batch_drift = (
    drift_features_df
    .groupby(["run_id", "batch", "feature"])["drift_detected"]
    .any()
    .reset_index()
)

# Calculate drift frequency for each feature

drift_summary = (
    batch_drift
    .groupby("feature")["drift_detected"]
    .mean()
    .reset_index()
)

drift_summary.rename(
    columns={"drift_detected": "drift_rate"},
    inplace=True
)

print("\nDrift summary:")
print(drift_summary.head(20))

# Merge SHAP importance with drift frequency

impact_df = pd.merge(
    shap_df,
    drift_summary,
    on="feature",
    how="inner"
)

print("\nMerged SHAP and Drift Data:")
print(impact_df.head(20))

# Calculate impact score
impact_df["impact_score"] = (
    impact_df["mean_abs_shap"] * impact_df["drift_rate"]
)

# Rank features by impact score
impact_df = impact_df.sort_values(
    by="impact_score",
    ascending=False
).reset_index(drop=True)

impact_df["impact_rank"] = (
    impact_df.index + 1
)

# Divide features into High, Medium and Low
impact_df["impact_tier"] = pd.qcut(
    impact_df["impact_score"].rank(method="first"),
    q=3,
    labels=["Low", "Medium", "High"]
)

print("\nFinal Impact Ranking:")
print(impact_df.to_string(index=False))

# Save final results
output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

impact_df.to_csv(
    output_dir / "impact_ranking.csv",
    index=False
)

print("\nImpact ranking saved successfully!")
print("\nSHAP columns:")
print(shap_df.columns.tolist())

print("\nSHAP first 5 rows:")
print(shap_df.head(5).to_string(index=False))