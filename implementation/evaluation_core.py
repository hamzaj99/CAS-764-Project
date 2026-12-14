"""Evaluate saved direct decisions against synthetic and MaDI gold, separately."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from compatibility_decision import CompatibilityDecision
from data_paths import madi_root, synthetic_root

CLASSES = ("Direct", "Repairable", "Incompatible", "Uncertain")
EXPECTED_SYNTHETIC = frozenset(f"case_{number:03d}" for number in range(1, 33))
MADI_SOURCES = ("dbpedia", "forbes", "fullcontact")
IDENTITY_FIELDS = ("source_dataset", "source_attribute", "target_dataset", "target_attribute")
CASE_COLUMNS = (
    "case_id", "dataset", *IDENTITY_FIELDS, "gold_class", "predicted_class",
    "correct", "predicted_mismatch_types", "repair_feasible",
)


def confusion_matrix(cases: list[dict]) -> dict[str, dict[str, int]]:
    matrix = {gold: {predicted: 0 for predicted in CLASSES} for gold in CLASSES}
    for case in cases:
        matrix[case["gold_class"]][case["predicted_class"]] += 1
    return matrix


def metrics(cases: list[dict]) -> dict:
    """Multiclass metrics with deterministic zero-division handling."""
    matrix = confusion_matrix(cases)
    total = len(cases)
    correct = sum(matrix[label][label] for label in CLASSES)
    per_class = {}
    for label in CLASSES:
        true_positive = matrix[label][label]
        gold_count = sum(matrix[label].values())
        predicted_count = sum(matrix[gold][label] for gold in CLASSES)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / gold_count if gold_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
    return {
        "total_cases": total,
        "correct_cases": correct,
        "accuracy": correct / total if total else 0.0,
        "per_class": per_class,
        "macro_precision": sum(per_class[label]["precision"] for label in CLASSES) / len(CLASSES),
        "macro_recall": sum(per_class[label]["recall"] for label in CLASSES) / len(CLASSES),
        "macro_f1": sum(per_class[label]["f1"] for label in CLASSES) / len(CLASSES),
        "predicted_class_counts": {label: sum(matrix[gold][label] for gold in CLASSES) for label in CLASSES},
        "gold_class_counts": {label: sum(matrix[label].values()) for label in CLASSES},
        "abstention_rate": sum(matrix[gold]["Uncertain"] for gold in CLASSES) / total if total else 0.0,
    }


def _prediction_inputs(root: Path, dataset: str, expected_count: int) -> list[dict[str, str]]:
    """Validate CSV rows against exactly matching, parsed structured decisions."""
    with (root / "results.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"case_id", "dataset", *IDENTITY_FIELDS, "inference_status", "compatibility_class",
                    "mismatch_types", "repair_feasible", "error_stage", "run_id", "model", "reasoning_effort"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Prediction columns missing: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} {dataset} predictions, found {len(rows)}")
    by_id = {}
    for row in rows:
        case_id = row["case_id"]
        if not case_id or case_id in by_id:
            raise ValueError(f"Duplicate or empty prediction case ID: {case_id!r}")
        if row["dataset"] != dataset:
            raise ValueError(f"Prediction dataset mismatch for {case_id}")
        if row["inference_status"] != "success" or row["error_stage"]:
            raise ValueError(f"Failed prediction for {case_id}: {row['error_stage'] or row['inference_status']}")
        if row["compatibility_class"] not in CLASSES:
            raise ValueError(f"Invalid predicted class for {case_id}")
        if not row["run_id"] or any(not row[field] for field in IDENTITY_FIELDS):
            raise ValueError(f"Incomplete prediction identity for {case_id}")
        by_id[case_id] = row
    entries = {}
    with (root / "decisions.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            case_id = entry.get("case_id")
            if not case_id or case_id in entries:
                raise ValueError(f"Duplicate or empty decision ID on line {line_number}: {case_id!r}")
            decision = CompatibilityDecision.model_validate(entry["decision"])
            entries[case_id] = (entry, decision)
    if set(entries) != set(by_id):
        raise ValueError(f"Prediction/decision IDs differ: results_only={sorted(set(by_id)-set(entries))}, decisions_only={sorted(set(entries)-set(by_id))}")
    for case_id, row in by_id.items():
        entry, decision = entries[case_id]
        if any(entry.get(key) != row[key] for key in ("dataset", *IDENTITY_FIELDS, "model", "reasoning_effort", "run_id")):
            raise ValueError(f"Prediction/decision metadata mismatch for {case_id}")
        if (decision.mapping.source_attribute != row["source_attribute"] or
                decision.mapping.target_attribute != row["target_attribute"]):
            raise ValueError(f"Decision mapping mismatch for {case_id}")
        feasible = "" if decision.repair.feasible is None else str(decision.repair.feasible).lower()
        if (decision.compatibility_class != row["compatibility_class"] or
                ";".join(decision.mismatch_types) != row["mismatch_types"] or
                feasible != row["repair_feasible"]):
            raise ValueError(f"CSV and structured decision disagree for {case_id}")
    return [by_id[key] for key in sorted(by_id)]


def _synthetic_gold(root: Path) -> dict[str, str]:
    cases = [path for path in root.iterdir() if path.is_dir() and path.name.startswith("case_")]
    ids = {path.name for path in cases}
    if len(cases) != 32 or ids != EXPECTED_SYNTHETIC:
        raise ValueError(f"Synthetic gold cases mismatch: missing={sorted(EXPECTED_SYNTHETIC-ids)}, unexpected={sorted(ids-EXPECTED_SYNTHETIC)}")
    gold = {}
    for case_id in sorted(ids):
        item = json.loads((root / case_id / "gold.json").read_text(encoding="utf-8"))
        if item.get("case_id") != case_id or item.get("compatibility_label") not in CLASSES:
            raise ValueError(f"Invalid synthetic gold for {case_id}")
        gold[case_id] = item["compatibility_label"]
    return gold


def _madi_gold(path: Path) -> dict[tuple[str, str, str], str]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"source_dataset", "source_attribute", "target_attribute", "compatibility_label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"MaDI gold columns missing: {sorted(required-set(reader.fieldnames or []))}")
        rows = list(reader)
    if len(rows) != 21:
        raise ValueError(f"Expected 21 MaDI gold rows, found {len(rows)}")
    gold = {}
    for row in rows:
        key = tuple(row[field] for field in ("source_dataset", "source_attribute", "target_attribute"))
        if any(not part for part in key) or key in gold:
            raise ValueError(f"Duplicate or incomplete MaDI gold mapping: {key}")
        if row["source_dataset"] not in MADI_SOURCES or row["compatibility_label"] not in CLASSES:
            raise ValueError(f"Invalid MaDI gold mapping or class: {key}")
        gold[key] = row["compatibility_label"]
    return gold


def _case_result(row: dict[str, str], gold_class: str) -> dict:
    return {"case_id": row["case_id"], "dataset": row["dataset"],
            **{field: row[field] for field in IDENTITY_FIELDS},
            "gold_class": gold_class, "predicted_class": row["compatibility_class"],
            "correct": gold_class == row["compatibility_class"],
            "predicted_mismatch_types": row["mismatch_types"], "repair_feasible": row["repair_feasible"]}


def _join_synthetic(predictions: list[dict[str, str]], gold: dict[str, str]) -> list[dict]:
    ids = {row["case_id"] for row in predictions}
    if ids != set(gold):
        raise ValueError(f"Synthetic prediction/gold IDs differ: predictions_only={sorted(ids-set(gold))}, gold_only={sorted(set(gold)-ids)}")
    return [_case_result(row, gold[row["case_id"]]) for row in predictions]


def _join_madi(predictions: list[dict[str, str]], gold: dict[tuple[str, str, str], str]) -> list[dict]:
    keyed = {}
    for row in predictions:
        key = tuple(row[field] for field in ("source_dataset", "source_attribute", "target_attribute"))
        if key in keyed:
            raise ValueError(f"Duplicate MaDI prediction mapping: {key}")
        keyed[key] = row
    if set(keyed) != set(gold):
        raise ValueError(f"MaDI prediction/gold mappings differ: predictions_only={sorted(set(keyed)-set(gold))}, gold_only={sorted(set(gold)-set(keyed))}")
    return [_case_result(row, gold[key]) for key, row in sorted(keyed.items())]


def _report(cases: list[dict], dataset: str) -> dict:
    result = metrics(cases)
    result["confusion_matrix"] = confusion_matrix(cases)
    result["misclassified_cases"] = [
        {"case_id": case["case_id"], "gold_class": case["gold_class"], "predicted_class": case["predicted_class"]}
        for case in cases if not case["correct"]]
    if dataset == "madi":
        result["by_source_dataset"] = {
            source: _report([case for case in cases if case["source_dataset"] == source], "subset")
            for source in MADI_SOURCES}
    return result


def _write(output: Path, cases: list[dict], report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "case_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CASE_COLUMNS)
        writer.writeheader()
        for case in cases:
            writer.writerow({**case, "correct": str(case["correct"]).lower()})
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("gold_class", *CLASSES))
        matrix = report["confusion_matrix"]
        for label in CLASSES:
            writer.writerow((label, *(matrix[label][predicted] for predicted in CLASSES)))
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate_experiment(project: Path, experiment: Path) -> dict[str, dict]:
    """Validate both datasets fully before creating either evaluation directory."""
    project, experiment = Path(project), Path(experiment)
    synthetic_rows = _prediction_inputs(experiment / "synthetic", "synthetic", 32)
    synthetic_cases = _join_synthetic(synthetic_rows, _synthetic_gold(synthetic_root(project)))
    madi_rows = _prediction_inputs(experiment / "madi", "madi", 21)
    madi_cases = _join_madi(madi_rows, _madi_gold(madi_root(project) / "ground_truth.csv"))
    reports = {"synthetic": _report(synthetic_cases, "synthetic"),
               "madi": _report(madi_cases, "madi")}
    _write(experiment / "evaluation" / "synthetic", synthetic_cases, reports["synthetic"])
    _write(experiment / "evaluation" / "madi", madi_cases, reports["madi"])
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved synthetic and MaDI decisions")
    project = Path(__file__).resolve().parent.parent
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--experiment", type=Path, default=project / "experiments" / "madi" / "astra")
    args = parser.parse_args()
    try:
        reports = evaluate_experiment(args.project, args.experiment)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(json.dumps({dataset: {key: report[key] for key in ("total_cases", "accuracy", "macro_f1")}
                      for dataset, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
