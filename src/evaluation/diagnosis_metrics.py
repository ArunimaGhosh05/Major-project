"""
Evaluation metrics for root-cause diagnosis.
"""


def diagnosis_accuracy(true_causes, predicted_causes):
    if len(true_causes) != len(predicted_causes):
        raise ValueError("Both lists must have equal length.")

    if not true_causes:
        return 0.0

    correct = sum(
        true == predicted
        for true, predicted in zip(true_causes, predicted_causes)
    )

    return correct / len(true_causes)


def diagnosis_coverage(predicted_causes):
    if not predicted_causes:
        return 0.0

    diagnosed = sum(
        cause != "insufficient_evidence"
        for cause in predicted_causes
    )

    return diagnosed / len(predicted_causes)


def accuracy_when_diagnosed(true_causes, predicted_causes):
    if len(true_causes) != len(predicted_causes):
        raise ValueError("Both lists must have equal length.")

    diagnosed_pairs = [
        (true, predicted)
        for true, predicted in zip(true_causes, predicted_causes)
        if predicted != "insufficient_evidence"
    ]

    if not diagnosed_pairs:
        return 0.0

    correct = sum(
        true == predicted
        for true, predicted in diagnosed_pairs
    )

    return correct / len(diagnosed_pairs)


def top_k_accuracy(true_causes, ranked_predictions, k=3):
    if len(true_causes) != len(ranked_predictions):
        raise ValueError("Both lists must have equal length.")

    if not true_causes:
        return 0.0

    correct = sum(
        true in predictions[:k]
        for true, predictions in zip(true_causes, ranked_predictions)
    )

    return correct / len(true_causes)


def action_accuracy(true_actions, predicted_actions):
    return diagnosis_accuracy(true_actions, predicted_actions)


def faithfulness_rate(supported_claims, total_claims):
    if total_claims < 0 or supported_claims < 0:
        raise ValueError("Claim counts cannot be negative.")

    if supported_claims > total_claims:
        raise ValueError("Supported claims cannot exceed total claims.")

    if total_claims == 0:
        return None

    return supported_claims / total_claims


def compare_diagnosis_methods(
    true_causes,
    rule_predictions,
    llm_predictions
):
    return {
        "rule_based_accuracy": diagnosis_accuracy(
            true_causes, rule_predictions
        ),
        "llm_accuracy": diagnosis_accuracy(
            true_causes, llm_predictions
        ),
        "rule_based_coverage": diagnosis_coverage(rule_predictions),
        "llm_coverage": diagnosis_coverage(llm_predictions),
        "rule_based_conditional_accuracy": accuracy_when_diagnosed(
            true_causes, rule_predictions
        ),
        "llm_conditional_accuracy": accuracy_when_diagnosed(
            true_causes, llm_predictions
        ),
    }