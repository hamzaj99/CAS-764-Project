"""Downstream repair runner; frozen classification artifacts are read-only inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from api_config import create_client
from compatibility_decision import CompatibilityDecision
from data_paths import madi_root, synthetic_root
from evidence_builder import build_mapping_evidence
from evaluation_core import _prediction_inputs
from repair_executor import execute_plan
from repair_planner import plan_repair
from repair_plan import RepairPlan, validate_plan_context
from repair_sql import UnsupportedSQL, render_sql
from repair_validator import validate_repair
from prediction import _atomic_text, discover_madi, discover_synthetic

def verify_saved_predictions(experiment: Path, dataset: str) -> None:
    """Validate the prediction CSV against every structured decision."""
    _prediction_inputs(Path(experiment) / dataset, dataset,
                       32 if dataset == "synthetic" else 21)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _provenance(row: dict, decision: CompatibilityDecision, item) -> dict:
    canonical = json.dumps(decision.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return {key: row[key] for key in ("case_id", "dataset", "source_dataset", "source_attribute",
                                      "target_dataset", "target_attribute", "model", "reasoning_effort", "run_id")} | {
        "frozen_decision_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "repair_step_types": [step.type for step in decision.repair.steps],
        "source_sha256": _sha(item.source_csv),
        "source_schema_sha256": _sha(item.source_schema),
        "target_schema_sha256": _sha(item.target_schema),
    }


def _load_ledger(path: Path, dataset: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        case_id = record.get("case_id")
        if not case_id or case_id in records or record.get("dataset") != dataset:
            raise ValueError("Invalid or mixed-dataset repair ledger")
        records[case_id] = record
    return records


def _save_ledger(path: Path, records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(path, "".join(json.dumps(records[key], sort_keys=True) + "\n" for key in sorted(records)))


def _complete_repair(record: dict | None, provenance: dict, case_output: Path, decision,
                     evidence: dict, source_csv: Path, target_schema: dict, gold_csv: Path | None) -> bool:
    if not record or record.get("status") != "validated" or record.get("provenance") != provenance:
        return False
    required = ("repair_plan.json", "repaired.csv", "execution.json", "validation.json")
    try:
        if any(not (case_output / name).is_file() for name in required):
            return False
        if not isinstance(record.get("artifact_sha256"), dict) or not set(record["artifact_sha256"]).issubset({*required, "repair.sql"}):
            return False
        if record.get("artifact_sha256") != {name: _sha(case_output / name) for name in record["artifact_sha256"]}:
            return False
        if not set(required).issubset(record["artifact_sha256"]):
            return False
        plan = RepairPlan.model_validate_json((case_output / "repair_plan.json").read_text(encoding="utf-8"))
        validate_plan_context(plan, decision, evidence, evidence["source"]["schema_columns"], evidence["target"]["schema_columns"])
        execution = json.loads((case_output / "execution.json").read_text(encoding="utf-8"))
        validation = json.loads((case_output / "validation.json").read_text(encoding="utf-8"))
        if execution.get("case_id") != provenance["case_id"] or execution.get("execution_status") != "success" or validation.get("structural_status") != "passed":
            return False
        fresh = validate_repair(plan, source_csv, case_output / "repaired.csv", target_schema,
                                gold_csv=gold_csv if gold_csv is not None and gold_csv.is_file() else None)
        return fresh == validation and (fresh["gold_output_validation"] is None or fresh["gold_output_validation"]["status"] == "passed")
    except (KeyError, ValueError, OSError, json.JSONDecodeError):
        return False


def summarize_repair_records(records: list[dict]) -> dict:
    total = len(records)
    counts = Counter(record["status"] for record in records)
    def rate(items):
        return sum(record["status"] == "validated" for record in items) / len(items) if items else 0.0
    types = sorted({name for record in records for name in record.get("repair_types", [])})
    lengths = sorted({record.get("step_count", 0) for record in records})
    return {"predicted_repairable": total, "plans_produced": total - counts["planning_failed"],
            "plans_rejected": counts["planning_failed"], "executions_succeeded": sum(record["status"] in ("validated", "validation_failed") for record in records),
            "executions_failed": counts["execution_failed"], "structural_validations_passed": sum(record.get("structural_passed", False) for record in records),
            "gold_output_validations_passed": sum(record.get("gold_passed", False) for record in records),
            "overall_repair_success_rate": rate(records),
            "success_rate_by_repair_type": {name: rate([record for record in records if name in record.get("repair_types", [])]) for name in types},
            "success_rate_by_step_count": {str(length): rate([record for record in records if record.get("step_count") == length]) for length in lengths}}


def run_repairs(dataset: str, *, project: Path, experiment: Path, output: Path | None = None,
                planner=plan_repair, check_hashes: bool = True, force: bool = False) -> list[dict]:
    if dataset not in ("synthetic", "madi"):
        raise ValueError("dataset must be synthetic or madi")
    project, experiment = Path(project), Path(experiment)
    output = Path(output) if output is not None else experiment / "repairs" / dataset
    if output.resolve().is_relative_to((experiment / "synthetic").resolve()) or output.resolve().is_relative_to((experiment / "madi").resolve()) or output.resolve().is_relative_to((experiment / "evaluation").resolve()):
        raise ValueError("Repair output must be separate from frozen artifacts")
    if check_hashes:
        verify_saved_predictions(experiment, dataset)
    rows = _prediction_inputs(experiment / dataset, dataset, 32 if dataset == "synthetic" else 21)
    items = (discover_synthetic(synthetic_root(project)) if dataset == "synthetic"
             else discover_madi(madi_root(project)))
    by_id = {item.case_id: item for item in items}
    if set(by_id) != {row["case_id"] for row in rows}:
        raise ValueError("Frozen predictions do not match established mappings")
    saved = {entry["case_id"]: entry for entry in (json.loads(line) for line in (experiment / dataset / "decisions.jsonl").read_text().splitlines() if line)}
    ledger_path = output / "repair_results.jsonl"
    ledger = _load_ledger(ledger_path, dataset)
    selected = {row["case_id"] for row in rows if row["compatibility_class"] == "Repairable"}
    if set(ledger) - selected:
        raise ValueError("Repair ledger contains cases outside frozen Repairable predictions")
    api_client = None
    try:
        for row in rows:
            if row["compatibility_class"] != "Repairable":
                continue
            item = by_id[row["case_id"]]
            decision = CompatibilityDecision.model_validate(saved[item.case_id]["decision"])
            case_output = output / item.case_id
            evidence = build_mapping_evidence(source_csv=item.source_csv, source_schema=item.source_schema,
                                              target_schema=item.target_schema, mapping=item.mapping)
            source_schema = json.loads(item.source_schema.read_text(encoding="utf-8"))
            target_schema = json.loads(item.target_schema.read_text(encoding="utf-8"))
            provenance = _provenance(row, decision, item)
            gold = item.source_csv.parent / "gold_target.csv" if dataset == "synthetic" else None
            if not force and _complete_repair(ledger.get(item.case_id), provenance, case_output, decision,
                                               evidence, item.source_csv, target_schema, gold):
                continue
            if planner is plan_repair and api_client is None:
                api_client = create_client()
            record = {"case_id": item.case_id, "dataset": dataset, "status": "planning_failed",
                      "provenance": provenance, "repair_types": [step.type for step in decision.repair.steps],
                      "step_count": len(decision.repair.steps), "structural_passed": False, "gold_passed": False}
            try:
                plan = (planner(decision, evidence, source_schema, target_schema, client=api_client)
                        if planner is plan_repair else
                        planner(decision, evidence, source_schema, target_schema))
                if not isinstance(plan, RepairPlan):
                    raise ValueError("Planner did not return a validated RepairPlan")
                validate_plan_context(plan, decision, evidence, evidence["source"]["schema_columns"], evidence["target"]["schema_columns"])
                case_output.mkdir(parents=True, exist_ok=True)
                (case_output / "repair_plan.json").write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
                record["status"] = "execution_failed"
                (case_output / "repair.sql").unlink(missing_ok=True)
                with item.source_csv.open(newline="", encoding="utf-8-sig") as stream:
                    columns = list(csv.DictReader(stream).fieldnames or [])
                try:
                    sql = render_sql(plan, columns)
                    (case_output / "repair.sql").write_text(sql, encoding="utf-8")
                except UnsupportedSQL as exc:
                    record["sql_renderer_status"] = f"unsupported: {exc}"
                execution = execute_plan(plan, item.source_csv, case_output / "repaired.csv", case_id=item.case_id,
                                         report_path=case_output / "execution.json")
                record["status"] = "validation_failed"
                validation = validate_repair(plan, item.source_csv, case_output / "repaired.csv", target_schema,
                                             gold_csv=gold if gold is not None and gold.is_file() else None,
                                             report_path=case_output / "validation.json")
                record["structural_passed"] = validation["structural_status"] == "passed"
                record["gold_passed"] = validation["gold_output_validation"] is not None and validation["gold_output_validation"]["status"] == "passed"
                if record["structural_passed"] and (validation["gold_output_validation"] is None or record["gold_passed"]):
                    record["status"] = "validated"
                    names = ["repair_plan.json", "repaired.csv", "execution.json", "validation.json"]
                    if (case_output / "repair.sql").is_file():
                        names.append("repair.sql")
                    record["artifact_sha256"] = {name: _sha(case_output / name) for name in names}
                record["execution_rows_after"] = execution["source_rows_after"]
            except Exception as exc:
                record["error"] = str(exc)[:500]
                case_output.mkdir(parents=True, exist_ok=True)
                if record["status"] == "execution_failed":
                    (case_output / "execution.json").write_text(json.dumps({"case_id": item.case_id, "execution_status": "failed", "error": record["error"]}, indent=2) + "\n", encoding="utf-8")
            ledger[item.case_id] = record
            _save_ledger(ledger_path, ledger)
    finally:
        if check_hashes:
            verify_saved_predictions(experiment, dataset)
    return [ledger[key] for key in sorted(selected)]


def run_final_repairs(model: str, *, project: Path, experiments: Path) -> dict[str, list[dict]]:
    """Repair both MaDI subsets from a completed final experiment."""
    from run_pipeline import PHASES, phase_directory, verify_phase_results

    if model not in ("astra", "qwen"):
        raise ValueError("model must be astra or qwen")
    project, experiments = Path(project), Path(experiments)
    for phase in PHASES:
        phase_path = phase_directory(experiments, phase)
        verify_phase_results(phase_path, phase)
        if not (phase_path / "evaluation" / "metrics.json").is_file():
            raise ValueError("Complete final evaluation is required before repair generation")
    experiment = phase_directory(experiments, f"{model}_madi53")
    reports = {}
    for dataset in ("synthetic", "madi"):
        reports[dataset] = run_repairs(dataset, project=project, experiment=experiment,
                                       output=experiment / "repairs" / dataset,
                                       check_hashes=True)
        verify_phase_results(experiment, f"{model}_madi53")
    return reports


def main():
    parser = argparse.ArgumentParser(description="Plan and execute repairs from frozen decisions")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset", choices=("synthetic", "madi"))
    selection.add_argument("--model", choices=("astra", "qwen"),
                           help="Repair both MaDI subsets from the completed final experiment")
    project = Path(__file__).resolve().parent.parent
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--experiment", type=Path, default=project / "experiments" / "madi" / "astra")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true", help="Rerun even completed repair cases")
    args = parser.parse_args()
    if args.model:
        if args.force or args.output:
            parser.error("--force and --output apply only with --dataset")
        reports = run_final_repairs(args.model, project=args.project,
                                    experiments=args.project / "experiments")
        print(json.dumps({dataset: summarize_repair_records(records)
                          for dataset, records in reports.items()}, indent=2))
    else:
        records = run_repairs(args.dataset, project=args.project, experiment=args.experiment,
                              output=args.output, force=args.force)
        print(json.dumps(summarize_repair_records(records), indent=2))


if __name__ == "__main__":
    main()
