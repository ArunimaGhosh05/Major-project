
from collections import defaultdict


MISSING_THRESHOLD = 0.05


def build_run_evidence(run_reports, onset):
    """Build anonymized, run-level evidence from post-onset reports."""

    post_onset = run_reports[onset:]

    feature_data = defaultdict(
        lambda: {
            "methods": set(),
            "drifted_batches": 0,
            "max_missing_fraction": 0.0,
            "max_scores": {},
            "min_p_values": {},
        }
    )

    flagged_features = set()
    distribution_detected = False
    missing_detected = False

    for batch in post_onset:
        flagged_features.update(batch.get("flagged_features", []))

        for item in batch.get("features", []):
            feature = item.get("feature", "unknown")
            method = item.get("method", "unknown")
            data = feature_data[feature]

            data["methods"].add(method)

            missing = item.get("missing_frac") or 0
            data["max_missing_fraction"] = max(
                data["max_missing_fraction"], missing
            )

            if missing >= MISSING_THRESHOLD:
                missing_detected = True

            if item.get("drift_detected", False):
                data["drifted_batches"] += 1
                distribution_detected = True

            score = item.get("score")
            if score is not None:
                previous = data["max_scores"].get(method)
                if previous is None or score > previous:
                    data["max_scores"][method] = score

            p_value = item.get("p_value")
            if p_value is not None:
                previous = data["min_p_values"].get(method)
                if previous is None or p_value < previous:
                    data["min_p_values"][method] = p_value

    features = []

    for feature, data in feature_data.items():
        features.append({
            "feature": feature,
            "methods": sorted(data["methods"]),
            "drifted_batches": data["drifted_batches"],
            "max_missing_fraction": round(
                data["max_missing_fraction"], 5
            ),
            "max_scores": data["max_scores"],
            "min_p_values": data["min_p_values"],
        })

    return {
        "total_post_onset_batches": len(post_onset),
        "distribution_drift_detected": distribution_detected,
        "missing_values_detected": missing_detected,
        "segment_drift_detected": False,
        "performance_degradation_detected": False,
        "target_relationship_evidence_available": False,
        "auc_drop": None,
        "flagged_features": sorted(flagged_features),
        "features": features,
    }
