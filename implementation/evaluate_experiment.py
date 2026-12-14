"""Evaluate all four saved experiment phases; never call a prediction model.

All prediction/verification joins are checked before the first
compatibility gold file is opened or any evaluation output is written.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from data_paths import madi_root, ocsf_root, synthetic_root
from evaluation_core import (CLASSES, _join_madi, _join_synthetic, _madi_gold,
                                 _prediction_inputs, _synthetic_gold, confusion_matrix,
                                 metrics)
from ocsf_cases import ALL_OCSF_IDS, FINAL_OCSF_IDS
from run_pipeline import PHASES, phase_directory, verify_phase_results


def _ocsf_gold(path: Path) -> dict[str, dict]:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {}
    for entry in entries:
        case_id = entry.get("case_id")
        labels = [entry[key] for key in ("gold_class", "compatibility_label") if key in entry]
        if not case_id or case_id in by_id or len(set(labels)) != 1 or labels[0] not in CLASSES:
            raise ValueError(f"Invalid or duplicate OCSF gold entry: {case_id}")
        by_id[case_id] = entry
    if len(entries) != 32 or set(by_id) != ALL_OCSF_IDS:
        raise ValueError("OCSF gold must have exactly the 32 established case IDs")
    return by_id


def _verification_rows(path: Path, predictions: list[dict]) -> dict[str, dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {record.get("case_id"): record for record in records}
    prediction_ids = {row["case_id"] for row in predictions}
    if len(records) != len(by_id) or set(by_id) != prediction_ids:
        raise ValueError("Verifier results are missing, duplicated, or unmatched")
    for row in predictions:
        record = by_id[row["case_id"]]
        if (record.get("compatibility_class") != row["compatibility_class"] or
                record.get("run_id") != row["run_id"] or
                record.get("model") != row["model"] or
                record.get("status") not in ("verified", "needs_review", "rejected")):
            raise ValueError(f"Verifier/prediction mismatch: {row['case_id']}")
    return by_id


def _gate_metrics(cases: list[dict]) -> dict:
    counts = Counter(case["verification_status"] for case in cases)
    verified = [case for case in cases if case["verification_status"] == "verified"]
    return {"verified": counts["verified"], "needs_review": counts["needs_review"],
            "rejected": counts["rejected"],
            "automatic_coverage": len(verified) / len(cases) if cases else 0.0,
            "correct_among_verified": sum(case["correct"] for case in verified),
            "verified_accuracy": (sum(case["correct"] for case in verified) / len(verified)
                                  if verified else 0.0),
            "incorrect_verified_case_ids": [case["case_id"] for case in verified if not case["correct"]],
            "incorrect_rejected_case_ids": [case["case_id"] for case in cases
                                            if case["verification_status"] == "rejected" and not case["correct"]]}


def _report(cases: list[dict], benchmark: str) -> dict:
    report = metrics(cases)
    report["confusion_matrix"] = confusion_matrix(cases)
    report["verification"] = _gate_metrics(cases)
    report["misclassified_cases"] = [
        {"case_id": case["case_id"], "gold_class": case["gold_class"],
         "predicted_class": case["predicted_class"],
         "verification_status": case["verification_status"]}
        for case in cases if not case["correct"]]
    if benchmark == "madi53":
        report["by_subset"] = {subset: _report([case for case in cases if case["subset"] == subset], "subset")
                               for subset in ("original_madi", "synthetic_extension")}
        report["by_source_dataset"] = {source: _report([case for case in cases if case["source_dataset"] == source], "subset")
                                       for source in ("dbpedia", "forbes", "fullcontact")}
    elif benchmark == "ocsf29":
        report["by_source_dataset"] = {source: _report([case for case in cases if case["source_dataset"] == source], "subset")
                                       for source in ("zeek", "suricata", "ipfix")}
    return report


def _write_report(path: Path, cases: list[dict], report: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    columns = ("case_id", "subset", "source_dataset", "source_attribute", "target_attribute",
               "gold_class", "predicted_class", "correct", "verification_status",
               "predicted_mismatch_types", "repair_feasible")
    with (path / "case_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            writer.writerow({column: str(case[column]).lower() if column == "correct" else case.get(column, "")
                             for column in columns})
    with (path / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("gold_class", *CLASSES))
        for gold in CLASSES:
            writer.writerow((gold, *(report["confusion_matrix"][gold][pred] for pred in CLASSES)))
    (path / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_final(project: Path, final_root: Path) -> dict[str, dict]:
    project, final_root = Path(project), Path(final_root)
    for phase in PHASES:
        status = verify_phase_results(phase_directory(final_root, phase), phase)
        expected = 53 if phase.endswith("madi53") else 29
        if status["successful_predictions"] != expected:
            raise ValueError(f"Invalid phase completion: {phase}")
    # Validate every prediction and verifier record before touching gold.
    inputs = {}
    for phase in PHASES:
        base = phase_directory(final_root, phase)
        if phase.endswith("madi53"):
            rows = (_prediction_inputs(base / "synthetic", "synthetic", 32) +
                    _prediction_inputs(base / "madi", "madi", 21))
            verification = _verification_rows(base / "verification" /
                                              "verification_results.jsonl", rows)
        else:
            rows = _prediction_inputs(base / "predictions", "ocsf", 29)
            if {row["case_id"] for row in rows} != FINAL_OCSF_IDS:
                raise ValueError("OCSF predictions differ from fixed 29 IDs")
            verification = _verification_rows(base / "verification" / "verification_results.jsonl", rows)
        inputs[phase] = (rows, verification)
    synthetic_gold = _synthetic_gold(synthetic_root(project))
    madi_gold = _madi_gold(madi_root(project) / "ground_truth.csv")
    ocsf_gold = _ocsf_gold(ocsf_root(project) / "cases" / "compatibility_gold.jsonl")
    reports, outputs = {}, {}
    for phase in PHASES:
        rows, verification = inputs[phase]
        benchmark = "madi53" if phase.endswith("madi53") else "ocsf29"
        if benchmark == "madi53":
            synthetic = _join_synthetic([row for row in rows if row["dataset"] == "synthetic"], synthetic_gold)
            original = _join_madi([row for row in rows if row["dataset"] == "madi"], madi_gold)
            cases = [{**case, "subset": "synthetic_extension"} for case in synthetic] + [
                {**case, "subset": "original_madi"} for case in original]
        else:
            cases = []
            for row in rows:
                entry = ocsf_gold[row["case_id"]]
                label = entry.get("gold_class", entry.get("compatibility_label"))
                cases.append({"case_id": row["case_id"], "subset": "ocsf29",
                              "source_dataset": row["source_dataset"],
                              "source_attribute": row["source_attribute"],
                              "target_attribute": row["target_attribute"],
                              "gold_class": label, "predicted_class": row["compatibility_class"],
                              "correct": label == row["compatibility_class"],
                              "predicted_mismatch_types": row["mismatch_types"],
                              "repair_feasible": row["repair_feasible"]})
        for case in cases:
            case["verification_status"] = verification[case["case_id"]]["status"]
        outputs[phase] = cases
        reports[phase] = _report(cases, benchmark)
    for phase in PHASES:
        _write_report(phase_directory(final_root, phase) / "evaluation",
                      outputs[phase], reports[phase])
    for phase in PHASES:
        verify_phase_results(phase_directory(final_root, phase), phase)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all four saved experiment phases")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    final_root = args.output or args.project / "experiments"
    reports = evaluate_final(args.project, final_root)
    print(json.dumps({phase: {"total": report["total_cases"], "accuracy": report["accuracy"],
                               "verified": report["verification"]["verified"]}
                      for phase, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
