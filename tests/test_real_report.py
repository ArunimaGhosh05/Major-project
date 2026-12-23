import json

from src.diagnosis.rule_baseline import diagnose_batch
from src.diagnosis.llm_diagnosis import diagnose_with_llm


def main():
    report_path = "outputs/reports/run_con-highsev_s0_inj.json"

    with open(report_path, "r") as file:
        report = json.load(file)

    batch_report = report[0] if isinstance(report, list) else report

    rule_result = diagnose_batch(batch_report)

    evidence = {
        "run_id": batch_report.get("run_id"),
        "batch": batch_report.get("batch"),
        "features": batch_report.get("features", []),
        "flagged_features": batch_report.get("flagged_features", []),
        "detected_drift": bool(batch_report.get("flagged_features")),
        "missing_values_detected": any(
            item.get("missing_frac", 0) > 0
            for item in batch_report.get("features", [])
        )
    }

    llm_result = diagnose_with_llm(evidence)

    print("\nRULE-BASED RESULT:")
    print(json.dumps(rule_result, indent=2))

    print("\nGEMINI RESULT:")
    print(json.dumps(llm_result, indent=2))


if __name__ == "__main__":
    main()