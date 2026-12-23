"""
Recommend an action based on diagnosis and model performance.
"""


def recommend_action(
    diagnosis,
    auc_drop=None,
    auc_drop_threshold=0.02
):
    status = diagnosis.get("diagnosis_status")

    if status == "no_drift_evidence":
        return {
            "action": "ignore",
            "reason": "No significant drift or data-quality evidence detected."
        }

    if auc_drop is None:
        return {
            "action": "investigate",
            "reason": "Potential issue detected, but model performance impact is unavailable."
        }

    if auc_drop >= auc_drop_threshold:
        return {
            "action": "retrain",
            "reason": (
                f"AUC decreased by {auc_drop:.4f}, "
                "meeting or exceeding the configured harm threshold."
            )
        }

    return {
        "action": "investigate",
        "reason": (
            "Potential issue detected, but the measured AUC "
            "reduction is below the retraining threshold."
        )
    }