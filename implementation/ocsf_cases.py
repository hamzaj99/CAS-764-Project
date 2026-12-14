"""Frozen 29-case OCSF selection and lossless Evidence Package adapter.

Only cases.jsonl is read. The three cases without accepted decisions in the
previous OCSF study are excluded by a fixed, model-independent ID list.
"""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from data_paths import ocsf_root
from evidence_builder import build_mapping_evidence

EXCLUDED_OCSF_IDS = frozenset({"ocsf_008", "ocsf_026", "ocsf_029"})
ALL_OCSF_IDS = frozenset(f"ocsf_{number:03d}" for number in range(1, 33))
FINAL_OCSF_IDS = ALL_OCSF_IDS - EXCLUDED_OCSF_IDS
IDENTITY_FIELDS = ("source_dataset", "source_attribute", "target_dataset", "target_attribute")


def load_ocsf_cases(project: Path, *, final_subset: bool = True) -> list[dict]:
    path = ocsf_root(project) / "cases" / "cases.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {case["case_id"]: case for case in cases}
    if len(cases) != 32 or set(by_id) != ALL_OCSF_IDS:
        raise ValueError("Expected exactly 32 unique OCSF case inputs")
    selected = FINAL_OCSF_IDS if final_subset else ALL_OCSF_IDS
    return [by_id[case_id] for case_id in sorted(selected)]


def ocsf_identity(case: dict) -> dict[str, str]:
    return {field: case[field] for field in IDENTITY_FIELDS}


def build_ocsf_evidence(case: dict) -> dict:
    """Reproduce the previous adapter's package without importing experiment code."""
    fields = case["controlled_context"]["available_fields"]
    records = case["representative_records"]
    attributes = [case["source_schema"], *case["source_metadata"]["available_supporting_fields"].values()]
    if (not records or fields[0] != case["source_attribute"] or
            set(fields) != {attribute["name"] for attribute in attributes} or
            any(set(record) != set(fields) for record in records)):
        raise ValueError(f"Invalid OCSF case projection: {case['case_id']}")
    identity = ocsf_identity(case)
    with tempfile.TemporaryDirectory(prefix="ocsf-evidence-") as temporary:
        source_csv = Path(temporary) / "source.csv"
        with source_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        source_schema = {
            "dataset": case["source_dataset"],
            "description": "Documented source fields and controlled projection appear in benchmark_case.",
            "attributes": attributes,
        }
        target_schema = {
            "dataset": case["target_dataset"],
            "description": "OCSF Network Activity selected target; official metadata appears in benchmark_case.",
            "attributes": [case["target_schema"]],
        }
        package = build_mapping_evidence(source_csv=source_csv, source_schema=source_schema,
                                         target_schema=target_schema, mapping=identity)
    if package["mapping"] != identity:
        raise ValueError("OCSF evidence mapping identity changed")
    package["source"]["benchmark_case"] = {key: case[key] for key in
        ("source_schema", "source_metadata", "representative_values",
         "representative_records", "controlled_context", "mapping")}
    package["target"]["benchmark_case"] = {key: case[key] for key in
        ("target_schema", "target_metadata")}
    return package
