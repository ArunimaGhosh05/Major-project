
"""
Cause taxonomy aligned with the project's injection mechanisms.
"""

CAUSE_TAXONOMY = {
    "covariate": {
        "name": "Covariate Drift",
        "description": (
            "A change in the distribution of input features "
            "across the monitoring population."
        ),
        "indicators": [
            "Numerical feature distribution changes",
            "Categorical feature distribution changes",
        ],
        "configured_parameters": [
            "delta_sigma",
            "cat_move_frac",
        ],
    },

    "data_quality": {
        "name": "Data Quality Issue",
        "description": (
            "A change in input data quality caused by missing "
            "values or incorrect feature scaling."
        ),
        "indicators": [
            "Increased missing-value fraction",
            "Unexpected numerical feature scaling",
        ],
        "configured_parameters": [
            "missing_frac",
            "scale_factor",
        ],
    },

    "segment": {
        "name": "Segment-specific Drift",
        "description": (
            "A change in selected input features restricted "
            "to a particular customer segment."
        ),
        "indicators": [
            "Feature distribution changes within a selected segment",
            "Changes associated with a defined segment",
        ],
        "configured_parameters": [
            "delta_sigma",
            "cat_move_frac",
            "segment",
            "size_frac",
        ],
    },

    "concept": {
        "name": "Concept Drift",
        "description": (
            "A change in the target-label relationship, "
            "simulated by flipping selected target labels."
        ),
        "indicators": [
            "Target-label changes",
            "Potential degradation in predictive performance",
        ],
        "configured_parameters": [
            "flip_p",
        ],
    },
}


def get_cause_labels():
    """Return all supported ground-truth cause labels."""
    return list(CAUSE_TAXONOMY.keys())


def get_cause_details(cause_label):
    """Return details for a cause label."""
    return CAUSE_TAXONOMY.get(cause_label)


def get_all_cause_details():
    """Return the complete cause taxonomy."""
    return CAUSE_TAXONOMY.copy()
