"""
Evaluate whether diagnosis claims are supported by monitoring evidence.
"""


def check_faithfulness(diagnosis, evidence):
    supported_claims = []
    unsupported_claims = []
    unverifiable_claims = []

    possible_cause = diagnosis.get("possible_cause")

    distribution_detected = evidence.get(
        "distribution_drift_detected", False
    )

    missing_detected = evidence.get(
        "missing_values_detected", False
    )

    segment_evidence = evidence.get(
        "segment_drift_detected", False
    )

    performance_evidence = evidence.get(
        "performance_degradation_detected", False
    )

    if possible_cause == "covariate":
        if distribution_detected:
            supported_claims.append("Covariate drift")
        else:
            unsupported_claims.append("Covariate drift")

    elif possible_cause == "data_quality":
        if missing_detected:
            supported_claims.append("Data quality issue")
        else:
            unsupported_claims.append("Data quality issue")

    elif possible_cause == "segment":
        if segment_evidence:
            supported_claims.append("Segment-specific drift")
        else:
            unsupported_claims.append("Segment-specific drift")

    elif possible_cause == "concept":
        if performance_evidence:
            supported_claims.append("Concept drift")
        else:
            unverifiable_claims.append("Concept drift")

    elif possible_cause == "insufficient_evidence":
        supported_claims.append(
            "Insufficient evidence to identify the root cause"
        )

    else:
        unsupported_claims.append(
            f"Unknown or invalid cause: {possible_cause}"
        )

    total = (
        len(supported_claims)
        + len(unsupported_claims)
        + len(unverifiable_claims)
    )

    score = (
        len(supported_claims) / total
        if total > 0 else None
    )

    return {
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "unverifiable_claims": unverifiable_claims,
        "faithfulness_score": score
    }