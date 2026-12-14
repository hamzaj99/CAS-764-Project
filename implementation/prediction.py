"""Run frozen compatibility prediction over synthetic cases or established MaDI mappings.

Gold compatibility labels and evaluation files are never read here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from api_config import create_client
from compatibility_decision import CompatibilityDecision
from data_paths import madi_root, synthetic_root
from decision_inference import InferenceError, MODEL, REASONING_EFFORT, infer_decision
from evidence_builder import build_mapping_evidence

COLUMNS = (
    "case_id", "dataset", "source_dataset", "source_attribute", "target_dataset",
    "target_attribute", "model", "reasoning_effort", "inference_status",
    "compatibility_class", "mismatch_types", "repair_feasible", "error_stage",
    "error_message", "run_id",
)
DECISION_FIELDS = (
    "case_id", "dataset", "source_dataset", "source_attribute", "target_dataset",
    "target_attribute", "model", "reasoning_effort", "run_id", "decision",
)
MADI_SOURCES = frozenset(("dbpedia", "forbes", "fullcontact"))
CASE_RE = re.compile(r"case_(\d{3})\Z")


def discover_cases(synthetic: Path, *, start_case: int | None = None,
                   end_case: int | None = None, case_numbers: set[int] | None = None) -> list[Path]:
    if start_case is not None and end_case is not None and start_case > end_case:
        raise ValueError("start_case must be <= end_case")
    if not synthetic.is_dir():
        raise ValueError(f"Synthetic directory does not exist: {synthetic}")
    found = []
    for child in synthetic.iterdir():
        match = CASE_RE.fullmatch(child.name)
        if not match or not child.is_dir():
            continue
        number = int(match.group(1))
        if ((start_case is None or number >= start_case)
                and (end_case is None or number <= end_case)
                and (case_numbers is None or number in case_numbers)):
            found.append((number, child))
    return [path for _, path in sorted(found)]


def _atomic_text(path: Path, content: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _error_text(exc: Exception, limit: int = 350) -> str:
    return " ".join(str(exc).split())[:limit]


@dataclass(frozen=True)
class Item:
    case_id: str
    dataset: str
    source_csv: Path
    source_schema: Path
    target_schema: Path
    mapping: Path | dict
    identity: dict[str, str]


def _slug(value: str) -> str:
    """Keep readable ASCII identifiers while making punctuation stable."""
    value = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if not value:
        raise ValueError("A mapping attribute cannot form a case ID")
    return value


def madi_case_id(mapping: dict) -> str:
    return (f"madi_{_slug(mapping['source_dataset'])}_"
            f"{_slug(mapping['source_column'])}__{_slug(mapping['target_column'])}")


def discover_synthetic(root: Path, *, start_case: int | None = None,
                       end_case: int | None = None,
                       case_numbers: set[int] | None = None) -> list[Item]:
    items = []
    for case in discover_cases(root, start_case=start_case, end_case=end_case,
                               case_numbers=case_numbers):
        # Reading the mapping is necessary for the stable row identity; no gold file is opened.
        mapping_path = case / "mapping.json"
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        selected = mapping.get("mappings", [mapping])
        if len(selected) != 1:
            raise ValueError(f"Expected one established mapping in {mapping_path}")
        pair = selected[0]
        identity = {
            "source_dataset": mapping.get("source_dataset", pair.get("source_dataset", "")),
            "source_attribute": pair.get("source_attribute") or pair.get("source_column", ""),
            "target_dataset": mapping.get("target_dataset", pair.get("target_dataset", "")),
            "target_attribute": pair.get("target_attribute") or pair.get("target_column", ""),
        }
        if any(not value for value in identity.values()):
            raise ValueError(f"Incomplete mapping identity in {mapping_path}")
        items.append(Item(case.name, "synthetic", case / "source.csv",
                          case / "source_schema.json", case / "target_schema.json",
                          mapping_path, identity))
    return items


def discover_madi(root: Path, *, source_dataset: str | None = None) -> list[Item]:
    if source_dataset is not None and source_dataset not in MADI_SOURCES:
        raise ValueError(f"Unsupported MaDI source dataset: {source_dataset}")
    document = json.loads((root / "sm_mapping_gold.json").read_text(encoding="utf-8"))
    mappings = document.get("mappings")
    if not isinstance(mappings, list):
        raise ValueError("sm_mapping_gold.json must contain a mappings list")
    items = []
    for pair in mappings:
        source = pair["source_dataset"]
        if source_dataset is not None and source != source_dataset:
            continue
        if source not in MADI_SOURCES:
            raise ValueError(f"Unsupported MaDI source dataset: {source}")
        identity = {
            "source_dataset": source,
            "source_attribute": pair["source_column"],
            "target_dataset": pair["target_dataset"],
            "target_attribute": pair["target_column"],
        }
        # Pass only correspondence fields. The schema-matching score/label is not evidence.
        items.append(Item(madi_case_id(pair), "madi", root / f"{source}.csv",
                          root / f"{source}_metadata.json", root / "target_schema.json",
                          identity.copy(), identity))
    return items


def _check_unique(items: list[Item]) -> None:
    seen = set()
    for item in items:
        if item.case_id in seen:
            raise ValueError(f"Duplicate case ID: {item.case_id}")
        seen.add(item.case_id)


def _read_existing(output: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict]]:
    rows, decisions = {}, {}
    results = output / "results.csv"
    if results.exists():
        with results.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(COLUMNS):
                raise ValueError("Existing results.csv has an incompatible header")
            for row in reader:
                case_id = row["case_id"]
                if not case_id or case_id in rows:
                    raise ValueError(f"Duplicate or empty saved case ID: {case_id}")
                rows[case_id] = row
    saved_decisions = output / "decisions.jsonl"
    if saved_decisions.exists():
        with saved_decisions.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                case_id = item.get("case_id")
                if not case_id or case_id in decisions:
                    raise ValueError(f"Duplicate or empty saved decision ID on line {line_number}: {case_id}")
                if not set(DECISION_FIELDS).issubset(item):
                    raise ValueError(f"Incomplete saved decision on line {line_number}")
                CompatibilityDecision.model_validate(item["decision"])
                decisions[case_id] = item
    return rows, decisions


def _verify_saved_dataset(dataset: str, rows: dict[str, dict[str, str]],
                          decisions: dict[str, dict]) -> None:
    """Keep each output directory dedicated to one experiment dataset."""
    for source, records in (("results.csv", rows), ("decisions.jsonl", decisions)):
        for case_id, record in records.items():
            if record.get("dataset") != dataset:
                raise ValueError(
                    f"Existing {source} case {case_id} has dataset {record.get('dataset')!r}; "
                    f"requested {dataset!r}. Use a separate output directory."
                )


def _save(output: Path, rows: dict[str, dict[str, str]], decisions: dict[str, dict]) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for case_id in sorted(rows):
        writer.writerow(rows[case_id])
    lines = "".join(json.dumps(decisions[case_id], ensure_ascii=False, sort_keys=True) + "\n"
                    for case_id in sorted(decisions))
    _atomic_text(output / "decisions.jsonl", lines)
    _atomic_text(output / "results.csv", buffer.getvalue())


def _complete(item: Item, row: dict[str, str] | None, saved: dict | None,
              *, model: str = MODEL, reasoning_effort: str = REASONING_EFFORT) -> bool:
    if not row or not saved or row.get("inference_status") != "success" or not row.get("compatibility_class"):
        return False
    if row.get("error_stage") or not row.get("run_id") or row["run_id"] != saved.get("run_id"):
        return False
    if any(row.get(key) != value or saved.get(key) != value for key, value in
           {"case_id": item.case_id, "dataset": item.dataset, **item.identity,
            "model": model, "reasoning_effort": reasoning_effort}.items()):
        return False
    decision = CompatibilityDecision.model_validate(saved["decision"])
    feasible = "" if decision.repair.feasible is None else str(decision.repair.feasible).lower()
    return (decision.mapping.source_attribute == item.identity["source_attribute"]
            and decision.mapping.target_attribute == item.identity["target_attribute"]
            and decision.compatibility_class == row["compatibility_class"]
            and ";".join(decision.mismatch_types) == row["mismatch_types"]
            and feasible == row["repair_feasible"])


def run_experiment(dataset: str, output: Path | str, *, project: Path | str | None = None,
                   force: bool = False, timeout: int = 180, start_case: int | None = None,
                   end_case: int | None = None, case_numbers: set[int] | None = None,
                   source_dataset: str | None = None, client=None) -> list[dict[str, str]]:
    """Predict selected items, continuing on individual failures and resuming successes."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if dataset not in ("synthetic", "madi"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    if dataset == "madi" and any(value is not None for value in (start_case, end_case, case_numbers)):
        raise ValueError("Synthetic case selectors cannot be used for MaDI")
    if dataset == "synthetic" and source_dataset is not None:
        raise ValueError("--source-dataset applies only to MaDI")
    project = Path(project) if project is not None else Path(__file__).resolve().parent.parent
    output = Path(output)
    items = (discover_synthetic(synthetic_root(project), start_case=start_case,
                                end_case=end_case, case_numbers=case_numbers)
             if dataset == "synthetic" else
             discover_madi(madi_root(project), source_dataset=source_dataset))
    _check_unique(items)
    output.mkdir(parents=True, exist_ok=True)
    rows, decisions = _read_existing(output)
    _verify_saved_dataset(dataset, rows, decisions)
    pending = [item for item in items if force or not _complete(item, rows.get(item.case_id), decisions.get(item.case_id))]
    if pending and client is None:
        client = create_client()
    processed = []
    for item in items:
        if not force and _complete(item, rows.get(item.case_id), decisions.get(item.case_id)):
            print(f"{item.case_id}: skipped completed success", flush=True)
            continue
        row = {key: "" for key in COLUMNS}
        row.update({"case_id": item.case_id, "dataset": item.dataset, **item.identity,
                    "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                    "inference_status": "failed", "run_id": uuid.uuid4().hex})
        saved = None
        try:
            evidence = build_mapping_evidence(source_csv=item.source_csv,
                                              source_schema=item.source_schema,
                                              target_schema=item.target_schema,
                                              mapping=item.mapping)
            if evidence["mapping"] != item.identity:
                raise ValueError("Evidence mapping identity differs from selected mapping")
            decision = infer_decision(evidence, client=client, timeout=timeout)
            if not isinstance(decision, CompatibilityDecision):
                raise TypeError("Decision inference did not return a validated CompatibilityDecision")
            if (decision.mapping.source_attribute != item.identity["source_attribute"] or
                    decision.mapping.target_attribute != item.identity["target_attribute"]):
                raise ValueError("Inferred decision mapping identity differs from selected mapping")
            row["inference_status"] = "success"
            row["compatibility_class"] = decision.compatibility_class
            row["mismatch_types"] = ";".join(decision.mismatch_types)
            row["repair_feasible"] = "" if decision.repair.feasible is None else str(decision.repair.feasible).lower()
            saved = {"case_id": item.case_id, "dataset": item.dataset, **item.identity,
                     "model": MODEL, "reasoning_effort": REASONING_EFFORT,
                     "run_id": row["run_id"], "decision": decision.model_dump(mode="json")}
            print(f"{item.case_id}: {decision.compatibility_class}", flush=True)
        except InferenceError as exc:
            row["error_stage"] = exc.stage
            row["error_message"] = _error_text(exc)
            print(f"{item.case_id}: inference failed ({exc.stage})", flush=True)
        except Exception as exc:
            row["error_stage"] = "pipeline"
            row["error_message"] = _error_text(exc)
            print(f"{item.case_id}: pipeline failed ({type(exc).__name__})", flush=True)
        rows[item.case_id] = row
        if saved is None:
            decisions.pop(item.case_id, None)
        else:
            decisions[item.case_id] = saved
        _save(output, rows, decisions)
        processed.append(row)
    if not (output / "results.csv").exists() or not (output / "decisions.jsonl").exists():
        _save(output, rows, decisions)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict synthetic or MaDI compatibility without reading gold")
    parser.add_argument("--dataset", choices=("synthetic", "madi"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cases", help="Comma-separated synthetic case numbers")
    parser.add_argument("--start-case", type=int)
    parser.add_argument("--end-case", type=int)
    parser.add_argument("--source-dataset", choices=sorted(MADI_SOURCES))
    args = parser.parse_args()
    try:
        case_numbers = {int(value.strip()) for value in args.cases.split(",")} if args.cases else None
        run_experiment(args.dataset, args.output, force=args.force, timeout=args.timeout,
                       case_numbers=case_numbers, start_case=args.start_case,
                       end_case=args.end_case, source_dataset=args.source_dataset)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
