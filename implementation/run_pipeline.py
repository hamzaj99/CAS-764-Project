"""Run one compatibility prediction phase and verify its saved decisions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation_core import _prediction_inputs
from ocsf_cases import FINAL_OCSF_IDS
from ocsf_prediction import run_ocsf_experiment
from prediction import run_experiment
from qwen_prediction import run_qwen_experiment
from verification import verify_ocsf, verify_saved, write_verification

PHASES = ("astra_madi53", "qwen_madi53", "astra_ocsf29", "qwen_ocsf29")


def phase_directory(experiments: Path, phase: str) -> Path:
    model, benchmark = phase.split("_", 1)
    dataset = "madi" if benchmark == "madi53" else "ocsf"
    return Path(experiments) / dataset / model


def verify_phase_results(path: Path, phase: str) -> dict:
    """Check prediction/decision agreement and the matching verifier output."""
    from evaluate_experiment import _verification_rows

    path = Path(path)
    if phase.endswith("madi53"):
        rows = (_prediction_inputs(path / "synthetic", "synthetic", 32) +
                _prediction_inputs(path / "madi", "madi", 21))
        if len({row["case_id"] for row in rows}) != 53:
            raise ValueError("MaDI phase has duplicate case IDs")
    elif phase.endswith("ocsf29"):
        rows = _prediction_inputs(path / "predictions", "ocsf", 29)
        if {row["case_id"] for row in rows} != FINAL_OCSF_IDS:
            raise ValueError("OCSF phase differs from the fixed 29-case selection")
    else:
        raise ValueError(f"Unknown phase: {phase}")
    checks = _verification_rows(path / "verification" / "verification_results.jsonl", rows)
    return {"phase": phase, "successful_predictions": len(rows),
            "verification_status_counts": dict(Counter(row["status"] for row in checks.values()))}


def run_final_phase(phase: str, *, project: Path, experiments: Path) -> dict:
    if phase not in PHASES:
        raise ValueError(f"Unknown phase: {phase}")
    project, experiments = Path(project), Path(experiments)
    for earlier in PHASES[:PHASES.index(phase)]:
        verify_phase_results(phase_directory(experiments, earlier), earlier)
    output = phase_directory(experiments, phase)
    if (output / "evaluation").exists():
        return verify_phase_results(output, phase)
    model, benchmark = phase.split("_", 1)
    if benchmark == "madi53":
        for dataset in ("synthetic", "madi"):
            destination = output / dataset
            if model == "astra":
                run_experiment(dataset, destination, project=project)
            else:
                run_qwen_experiment(dataset, destination, project=project)
        _prediction_inputs(output / "synthetic", "synthetic", 32)
        _prediction_inputs(output / "madi", "madi", 21)
        records, summaries = [], {}
        for dataset in ("synthetic", "madi"):
            subset, summary = verify_saved(project, output, dataset)
            records.extend(subset)
            summaries[dataset] = summary
        counts = Counter(record["status"] for record in records)
        write_verification(output / "verification", records,
                           {"dataset": "madi53", "total": 53,
                            "status_counts": {status: counts[status] for status in
                                              ("verified", "needs_review", "rejected")},
                            "by_subset": summaries})
    else:
        destination = output / "predictions"
        run_ocsf_experiment(model, destination, project=project)
        rows = _prediction_inputs(destination, "ocsf", 29)
        if {row["case_id"] for row in rows} != FINAL_OCSF_IDS:
            raise ValueError("OCSF prediction IDs differ from the fixed selection")
        records, summary = verify_ocsf(project, destination,
                                       expected_accepted=29, final_subset=True)
        write_verification(output / "verification", records, summary)
    return verify_phase_results(output, phase)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one prediction and verification phase")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiments = args.output or args.project / "experiments"
    print(json.dumps(run_final_phase(args.phase, project=args.project,
                                     experiments=experiments), indent=2))


if __name__ == "__main__":
    main()
