"""Run the fixed 29 OCSF mappings with Astra or Qwen, without gold access."""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from api_config import create_client
from compatibility_decision import CompatibilityDecision
from decision_inference import InferenceError, MODEL as ASTRA_MODEL, REASONING_EFFORT as ASTRA_EFFORT, infer_decision
from ocsf_cases import FINAL_OCSF_IDS, build_ocsf_evidence, load_ocsf_cases, ocsf_identity
from qwen_decision_inference import MODEL as QWEN_MODEL, REASONING_EFFORT as QWEN_EFFORT, infer_qwen_decision
from prediction import COLUMNS, Item, _atomic_text, _complete as astra_complete, _error_text, _read_existing, _save
from qwen_prediction import _complete as qwen_complete


def run_ocsf_experiment(model: str, output: Path, *, project: Path,
                        astra_infer=infer_decision, qwen_infer=infer_qwen_decision,
                        client=None) -> list[dict[str, str]]:
    if model not in ("astra", "qwen"):
        raise ValueError("model must be astra or qwen")
    project, output = Path(project), Path(output)
    cases = load_ocsf_cases(project)
    if {case["case_id"] for case in cases} != FINAL_OCSF_IDS:
        raise ValueError("OCSF selection is not the fixed 29-case set")
    output.mkdir(parents=True, exist_ok=True)
    rows, entries = _read_existing(output)
    if (set(rows) | set(entries)) - FINAL_OCSF_IDS:
        raise ValueError("Output directory contains an OCSF case outside the fixed 29")
    model_name, effort = ((ASTRA_MODEL, ASTRA_EFFORT) if model == "astra" else
                          (QWEN_MODEL, QWEN_EFFORT))
    if any(record.get("dataset") != "ocsf" or record.get("model") != model_name
           for record in (*rows.values(), *entries.values())):
        raise ValueError("Output directory contains another dataset or model")
    complete = astra_complete if model == "astra" else qwen_complete
    pending = []
    for case in cases:
        case_id, identity = case["case_id"], ocsf_identity(case)
        item = Item(case_id, "ocsf", Path(), Path(), Path(), identity, identity)
        if not complete(item, rows.get(case_id), entries.get(case_id)):
            pending.append(case)
    if pending and client is None:
        client = create_client()
    usage_path = output / "usage.jsonl"
    usage = ([json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()
              if line.strip()] if model == "qwen" and usage_path.exists() else [])
    if any(record.get("dataset") != "ocsf" or record.get("model") != QWEN_MODEL for record in usage):
        raise ValueError("Qwen usage log contains another dataset or model")
    processed = []
    for case in pending:
        case_id, identity = case["case_id"], ocsf_identity(case)
        row = {column: "" for column in COLUMNS}
        row.update({"case_id": case_id, "dataset": "ocsf", **identity,
                    "model": model_name, "reasoning_effort": effort,
                    "inference_status": "failed", "run_id": uuid.uuid4().hex})
        diagnostics = {"case_id": case_id, "dataset": "ocsf", "run_id": row["run_id"],
                       "model": model_name, "reasoning_effort": effort,
                       "attempt": 1 + sum(record.get("case_id") == case_id for record in usage)}
        saved = None
        try:
            evidence = build_ocsf_evidence(case)
            decision = (astra_infer(evidence, client=client, diagnostics=diagnostics) if model == "astra" else
                        qwen_infer(evidence, client, diagnostics=diagnostics))
            if not isinstance(decision, CompatibilityDecision):
                raise TypeError("Inference did not return a validated CompatibilityDecision")
            if (decision.mapping.source_attribute != identity["source_attribute"] or
                    decision.mapping.target_attribute != identity["target_attribute"]):
                raise ValueError("Decision mapping identity changed")
            row.update({"inference_status": "success",
                        "compatibility_class": decision.compatibility_class,
                        "mismatch_types": ";".join(decision.mismatch_types),
                        "repair_feasible": "" if decision.repair.feasible is None
                        else str(decision.repair.feasible).lower()})
            saved = {"case_id": case_id, "dataset": "ocsf", **identity,
                     "model": model_name, "reasoning_effort": effort,
                     "run_id": row["run_id"], "decision": decision.model_dump(mode="json")}
            print(f"{case_id}: {decision.compatibility_class}", flush=True)
        except InferenceError as exc:
            row.update({"error_stage": exc.stage, "error_message": _error_text(exc)})
            diagnostics.setdefault("error_category", exc.stage)
            print(f"{case_id}: inference failed ({exc.stage})", flush=True)
        except Exception as exc:
            row.update({"error_stage": "pipeline", "error_message": _error_text(exc)})
            diagnostics.setdefault("error_category", type(exc).__name__)
            print(f"{case_id}: pipeline failed ({type(exc).__name__})", flush=True)
        rows[case_id] = row
        if saved is None:
            entries.pop(case_id, None)
        else:
            entries[case_id] = saved
        _save(output, rows, entries)
        if model == "qwen":
            diagnostics["request_status"] = row["inference_status"]
            usage.append(diagnostics)
            _atomic_text(usage_path, "".join(json.dumps(record, sort_keys=True) + "\n"
                                               for record in usage))
        processed.append(row)
    if not (output / "results.csv").exists():
        _save(output, rows, entries)
    if model == "qwen" and not usage_path.exists():
        _atomic_text(usage_path, "")
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed OCSF cases without reading gold")
    parser.add_argument("--model", choices=("astra", "qwen"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    run_ocsf_experiment(args.model, args.output, project=args.project)


if __name__ == "__main__":
    main()
