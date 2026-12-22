"""
Unified diagnosis pipeline combining rule-based and LLM diagnosis.
"""

from src.diagnosis.rule_baseline import diagnose_batch
from src.diagnosis.llm_diagnosis import diagnose_with_llm
from src.diagnosis.action_label import recommend_action
from src.diagnosis.faithfulness import check_faithfulness


def build_evidence(batch_report, auc_drop=None):
    features = batch_report.get("features", [])

    distribution_detected = any(
        item.get("drift_detected", False)
        for item in features
    )

    missing_detected = any(
        (item.get("missing_frac") or 0) >= 0.05
        for item in features
    )

    return {
        "distribution_drift_detected": distribution_detected,
        "missing_values_detected": missing_detected,
        "segment_drift_detected": False,
        "performance_degradation_detected": (
            auc_drop is not None and auc_drop >= 0.02
        ),
        "auc_drop": auc_drop,
        "flagged_features": batch_report.get(
            "flagged_features", []
        ),
        "features": features
    }


def run_diagnosis_pipeline(batch_report, auc_drop=None):
    evidence = build_evidence(batch_report, auc_drop)

    rule_result = diagnose_batch(batch_report)

    llm_result = diagnose_with_llm(evidence)

    rule_action = recommend_action(
        rule_result,
        auc_drop
    )

    llm_action = recommend_action(
        {
            "diagnosis_status": (
                "no_drift_evidence"
                if llm_result["possible_cause"] == "insufficient_evidence"
                and not evidence["distribution_drift_detected"]
                and not evidence["missing_values_detected"]
                else "distribution_change_detected"
            )
        },
        auc_drop
    )

    faithfulness_result = check_faithfulness(
        llm_result,
        evidence
    )

    return {
        "evidence": evidence,
        "rule_based_diagnosis": rule_result,
        "llm_diagnosis": llm_result,
        "rule_based_action": rule_action,
        "llm_action": llm_action,
        "faithfulness": faithfulness_result
    }