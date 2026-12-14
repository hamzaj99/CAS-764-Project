"""Separate Qwen runner using frozen evidence, decision schema, and evaluator format."""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from api_config import create_client
from compatibility_decision import CompatibilityDecision
from data_paths import madi_root, synthetic_root
from decision_inference import InferenceError
from evidence_builder import build_mapping_evidence
from qwen_decision_inference import MODEL, REASONING_EFFORT, infer_qwen_decision
from prediction import (COLUMNS, _atomic_text, _check_unique, _complete as _base_complete, _error_text,
                            _read_existing, _save, _verify_saved_dataset,
                            discover_madi, discover_synthetic)


def _complete(item, row, saved):
    return _base_complete(item, row, saved, model=MODEL, reasoning_effort=REASONING_EFFORT)


def _read_usage(path: Path, dataset: str) -> list[dict]:
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(record.get("dataset") != dataset for record in records):
        raise ValueError("Usage file contains records from another dataset")
    return records


def run_qwen_experiment(dataset: str, output: Path, *, project: Path,
                        force: bool = False,
                        client=None, infer=infer_qwen_decision) -> list[dict]:
    if dataset not in ("synthetic", "madi"):
        raise ValueError("dataset must be synthetic or madi")
    project, output = Path(project), Path(output)
    if output.resolve().is_relative_to((project / "experiments" / "madi" / "astra").resolve()):
        raise ValueError("Qwen output cannot be inside the Astra results")
    items = (discover_synthetic(synthetic_root(project)) if dataset == "synthetic"
             else discover_madi(madi_root(project)))
    _check_unique(items)
    output.mkdir(parents=True, exist_ok=True)
    rows, decisions = _read_existing(output)
    _verify_saved_dataset(dataset, rows, decisions)
    usage_path = output / "usage.jsonl"
    usage = _read_usage(usage_path, dataset)
    pending = [item for item in items if force or not _complete(item, rows.get(item.case_id), decisions.get(item.case_id))]
    if pending and client is None:
        client = create_client()
    processed = []
    for item in pending:
        row = {key: "" for key in COLUMNS}
        row.update({"case_id": item.case_id, "dataset": dataset, **item.identity,
                    "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                    "inference_status": "failed", "run_id": uuid.uuid4().hex})
        diagnostics = {"case_id": item.case_id, "dataset": dataset, "run_id": row["run_id"],
                       "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                       "attempt": 1 + sum(record.get("case_id") == item.case_id for record in usage)}
        saved = None
        try:
            evidence = build_mapping_evidence(source_csv=item.source_csv, source_schema=item.source_schema,
                                              target_schema=item.target_schema, mapping=item.mapping)
            if evidence["mapping"] != item.identity:
                raise ValueError("Evidence mapping identity differs from selected mapping")
            decision = infer(evidence, client, diagnostics=diagnostics)
            if not isinstance(decision, CompatibilityDecision):
                raise TypeError("Qwen adapter did not return a validated CompatibilityDecision")
            if decision.mapping.source_attribute != item.identity["source_attribute"] or decision.mapping.target_attribute != item.identity["target_attribute"]:
                raise ValueError("Qwen decision mapping differs from selected mapping")
            row["inference_status"] = "success"
            row["compatibility_class"] = decision.compatibility_class
            row["mismatch_types"] = ";".join(decision.mismatch_types)
            row["repair_feasible"] = "" if decision.repair.feasible is None else str(decision.repair.feasible).lower()
            saved = {"case_id": item.case_id, "dataset": dataset, **item.identity,
                     "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                     "run_id": row["run_id"], "decision": decision.model_dump(mode="json")}
            print(f"{item.case_id}: {decision.compatibility_class}", flush=True)
        except InferenceError as exc:
            row["error_stage"], row["error_message"] = exc.stage, _error_text(exc)
            diagnostics.setdefault("error_category", exc.stage)
            print(f"{item.case_id}: inference failed ({exc.stage})", flush=True)
        except Exception as exc:
            row["error_stage"], row["error_message"] = "pipeline", type(exc).__name__
            diagnostics.setdefault("error_category", type(exc).__name__)
            print(f"{item.case_id}: pipeline failed ({type(exc).__name__})", flush=True)
        diagnostics["request_status"] = row["inference_status"]
        rows[item.case_id] = row
        if saved is None:
            decisions.pop(item.case_id, None)
        else:
            decisions[item.case_id] = saved
        _save(output, rows, decisions)
        usage.append(diagnostics)
        _atomic_text(usage_path, "".join(json.dumps(record, sort_keys=True) + "\n" for record in usage))
        processed.append(row)
    if not (output / "results.csv").exists():
        _save(output, rows, decisions)
    if not usage_path.exists():
        _atomic_text(usage_path, "")
    return processed


def main():
    parser = argparse.ArgumentParser(description="Run Qwen with the frozen compatibility method")
    parser.add_argument("--dataset", choices=("synthetic", "madi"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_qwen_experiment(args.dataset, args.output, project=Path(__file__).resolve().parent.parent,
                        force=args.force)


if __name__ == "__main__":
    main()
