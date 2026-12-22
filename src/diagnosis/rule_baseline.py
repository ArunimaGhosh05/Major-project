
"""
Rule-based root-cause diagnosis baseline.

Uses anonymized, aggregated monitoring evidence only.
Does not access ground-truth injection metadata.
"""


def diagnose_evidence(evidence):
    missing_evidence = []
    distribution_evidence = []

    for item in evidence.get("features", []):
        feature = item.get("feature", "unknown")
        missing_frac = item.get("max_missing_fraction", 0) or 0

        if missing_frac >= 0.05:
            missing_evidence.append({
                "feature": feature,
                "missing_frac": missing_frac
            })

        if item.get("drifted_batches", 0) > 0:
            distribution_evidence.append({
                "feature": feature,
                "drifted_batches": item["drifted_batches"],
                "methods": item.get("methods", [])
            })

    if missing_evidence:
        cause = "data_quality"
        status = "candidate_cause_identified"

    elif distribution_evidence:
        cause = "insufficient_evidence"
        status = "distribution_change_detected"

    else:
        cause = "no_drift"
        status = "no_drift_evidence"

    return {
        "possible_cause": cause,
        "diagnosis_status": status,
        "missing_evidence": missing_evidence,
        "distribution_evidence": distribution_evidence,
        "flagged_features": evidence.get("flagged_features", [])
    }


def diagnose_batch(batch_report, shap_importance=None):
    features = batch_report.get("features", [])
    flagged = set(batch_report.get("flagged_features", []))

    missing_evidence = []
    distribution_evidence = []

    for item in features:
        feature = item.get("feature", "unknown")
        missing_frac = item.get("missing_frac", 0) or 0

        if missing_frac >= 0.05:
            missing_evidence.append({
                "feature": feature,
                "missing_frac": missing_frac
            })

        if item.get("drift_detected", False):
            distribution_evidence.append({
                "feature": feature,
                "method": item.get("method"),
                "score": item.get("score"),
                "p_value": item.get("p_value")
            })

    if missing_evidence:
        cause = "data_quality"
        status = "candidate_cause_identified"
    elif distribution_evidence:
        cause = "insufficient_evidence"
        status = "distribution_change_detected"
    else:
        cause = "insufficient_evidence"
        status = "no_drift_evidence"

    importance = shap_importance or {}
    ranked_features = sorted(
        flagged,
        key=lambda f: importance.get(f, 0),
        reverse=True
    )

    return {
        "run_id": batch_report.get("run_id"),
        "batch": batch_report.get("batch"),
        "possible_cause": cause,
        "diagnosis_status": status,
        "missing_evidence": missing_evidence,
        "distribution_evidence": distribution_evidence,
        "flagged_features": sorted(flagged),
        "ranked_features": ranked_features
    }


def diagnose_run(run_report, shap_importance=None):
    return [
        diagnose_batch(batch, shap_importance)
        for batch in run_report
    ]
