"""Apply the deterministic decision gate to saved Astra/Qwen predictions.

This development runner reads prediction artifacts and raw inputs, never gold.
It does not call a model, plan repairs, or modify frozen prediction files.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from compatibility_decision import CompatibilityDecision
from data_paths import madi_root, synthetic_root
from decision_verifier import verify_decision
from evaluation_core import _prediction_inputs
from evidence_builder import build_mapping_evidence
from ocsf_cases import ALL_OCSF_IDS, FINAL_OCSF_IDS, build_ocsf_evidence, load_ocsf_cases
from prediction import _read_existing, discover_madi, discover_synthetic


def _ocsf_evidence(case: dict) -> dict:
    """Backward-compatible entry point for the shared OCSF adapter."""
    return build_ocsf_evidence(case)


def verify_ocsf(project: Path, predictions: Path, *, expected_accepted: int = 29,
                final_subset: bool = False) -> tuple[list[dict], dict]:
    """Check only accepted OCSF decisions; failed structured outputs remain excluded."""
    cases = load_ocsf_cases(project, final_subset=False)
    by_id = {case["case_id"]: case for case in cases}
    rows, entries = _read_existing(predictions)
    expected_rows = FINAL_OCSF_IDS if final_subset else ALL_OCSF_IDS
    if set(rows) != expected_rows:
        raise ValueError("OCSF prediction rows do not match the fixed case selection")
    success_ids = {case_id for case_id, row in rows.items() if row["inference_status"] == "success"}
    if len(success_ids) != expected_accepted or set(entries) != success_ids:
        raise ValueError("Accepted OCSF decisions do not match successful prediction rows")
    results = []
    for case_id in sorted(success_ids):
        row, entry, case = rows[case_id], entries[case_id], by_id[case_id]
        identity = {key: case[key] for key in ("source_dataset", "source_attribute",
                                              "target_dataset", "target_attribute")}
        decision = CompatibilityDecision.model_validate(entry["decision"])
        feasible = "" if decision.repair.feasible is None else str(decision.repair.feasible).lower()
        if (row["dataset"] != "ocsf" or row["error_stage"] or
                any(row.get(key) != value or entry.get(key) != value for key, value in
                    {"case_id": case_id, "dataset": "ocsf", **identity,
                     "model": row["model"], "reasoning_effort": row["reasoning_effort"],
                     "run_id": row["run_id"]}.items()) or
                decision.compatibility_class != row["compatibility_class"] or
                ";".join(decision.mismatch_types) != row["mismatch_types"] or
                feasible != row["repair_feasible"]):
            raise ValueError(f"OCSF CSV and structured decision disagree: {case_id}")
        evidence = _ocsf_evidence(case)
        verification = verify_decision(decision, evidence,
                                       source_rows=case["representative_records"],
                                       context={"dataset": "ocsf", "case": case})
        results.append({"case_id": case_id, "dataset": "ocsf", "model": row["model"],
                        "run_id": row["run_id"], **verification.as_dict()})
    counts = Counter(record["status"] for record in results)
    summary = {"dataset": "ocsf", "model": results[0]["model"] if results else None,
               "total": len(results), "excluded_invalid_outputs": sorted(set(rows) - success_ids),
               "status_counts": {name: counts[name] for name in
                                 ("verified", "needs_review", "rejected")},
               "by_class": {label: dict(Counter(record["status"] for record in results
                                                  if record["compatibility_class"] == label))
                            for label in ("Direct", "Repairable", "Incompatible", "Uncertain")},
               "note": "Development verification only; no gold labels or inference used."}
    return results, summary


def verify_saved(project: Path, experiment: Path, dataset: str) -> tuple[list[dict], dict]:
    if dataset not in ("synthetic", "madi"):
        raise ValueError("dataset must be synthetic or madi")
    items = (discover_synthetic(synthetic_root(project)) if dataset == "synthetic"
             else discover_madi(madi_root(project)))
    rows = _prediction_inputs(experiment / dataset, dataset, 32 if dataset == "synthetic" else 21)
    by_id = {item.case_id: item for item in items}
    if set(by_id) != {row["case_id"] for row in rows}:
        raise ValueError("Saved predictions differ from current established mappings")
    entries = {}
    with (experiment / dataset / "decisions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                entry = json.loads(line)
                entries[entry["case_id"]] = entry
    context = {}
    if dataset == "madi":
        madi_dir = madi_root(project)
        target_schema = json.loads((madi_dir / "target_schema.json").read_text(encoding="utf-8"))
        with (madi_dir / "CLDR_Country_Taxonomy.csv").open(newline="", encoding="utf-8-sig") as stream:
            country_names = {row["Country Name"] for row in csv.DictReader(stream) if row["Country Name"]}
        context = {"dataset": "madi", "target_schema": target_schema,
                   "country_names": country_names}
    results = []
    for row in rows:
        item = by_id[row["case_id"]]
        evidence = build_mapping_evidence(source_csv=item.source_csv,
                                          source_schema=item.source_schema,
                                          target_schema=item.target_schema,
                                          mapping=item.mapping)
        with item.source_csv.open(newline="", encoding="utf-8-sig") as stream:
            source_rows = list(csv.DictReader(stream))
        decision = CompatibilityDecision.model_validate(entries[item.case_id]["decision"])
        verification = verify_decision(decision, evidence, source_rows=source_rows,
                                       context=context)
        results.append({"case_id": item.case_id, "dataset": dataset,
                        "model": row["model"], "run_id": row["run_id"],
                        "compatibility_class": decision.compatibility_class,
                        **verification.as_dict()})
    counts = Counter(record["status"] for record in results)
    summary = {"dataset": dataset, "model": rows[0]["model"] if rows else None,
               "total": len(results), "status_counts": {name: counts[name]
               for name in ("verified", "needs_review", "rejected")},
               "by_class": {label: dict(Counter(record["status"] for record in results
                                                  if record["compatibility_class"] == label))
                            for label in ("Direct", "Repairable", "Incompatible", "Uncertain")},
               "note": "Development verification only; no gold labels or inference used."}
    return results, summary


def write_verification(output: Path, results: list[dict], summary: dict) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification_results.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in results), encoding="utf-8")
    (output / "verification_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case_id", "model", "compatibility_class",
                                                   "gate_status", "reason"))
        writer.writeheader()
        for record in results:
            if record["status"] != "verified":
                writer.writerow({"case_id": record["case_id"], "model": record["model"],
                                 "compatibility_class": record["compatibility_class"],
                                 "gate_status": record["status"],
                                 "reason": "; ".join(check["detail"] for check in record["checks"]
                                                     if check["status"] != "passed")})


def main() -> None:
    parser = argparse.ArgumentParser(description="Check saved decisions without gold or model calls")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dataset", choices=("synthetic", "madi", "ocsf"), required=True)
    parser.add_argument("--expected-accepted", type=int, default=29,
                        help="For OCSF: required number of accepted decisions (default 29)")
    parser.add_argument("--final-subset", action="store_true",
                        help="For OCSF: require only the fixed 29 IDs in the prediction files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results, summary = (verify_ocsf(args.project, args.experiment,
                                    expected_accepted=args.expected_accepted,
                                    final_subset=args.final_subset)
                        if args.dataset == "ocsf" else
                        verify_saved(args.project, args.experiment, args.dataset))
    write_verification(args.output, results, summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
